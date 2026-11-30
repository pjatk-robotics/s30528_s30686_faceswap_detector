import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import os
from tqdm import tqdm
import random
import pywt  # <--- Biblioteka do falek


# ==========================================
# 1. ARCHITEKTURA (Naprawiony ResidualBlock!)
# ==========================================

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.skip = None
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.skip is not None:
            identity = self.skip(identity)
        out += identity
        return self.act(out)


class FrequencyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2)
        )
        self.block1 = ResidualBlock(32, 64, stride=2)
        self.block2 = ResidualBlock(64, 128, stride=2)
        self.block3 = ResidualBlock(128, 256, stride=2)
        self.block4 = ResidualBlock(256, 512, stride=2)

        self.conv1x1 = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.pool_avg = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_max = nn.AdaptiveMaxPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.conv1x1(x)

        avg_x = self.pool_avg(x)
        max_x = self.pool_max(x)

        x = torch.cat([avg_x, max_x], dim=1)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ==========================================
# 2. DATASET I ROZBUDOWANE AUGMENTACJE
# ==========================================

def compute_dwt_stats(folder, sample_size=2000):
    print(f">>> Obliczam statystyki DWT (LH, HL, HH) na próbce {sample_size} zdjęć...")
    values = []
    all_files = []

    for cls in ['fake', 'real']:
        path = os.path.join(folder, cls)
        if not os.path.exists(path): continue
        files = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        all_files.extend(files)

    sampled_files = random.sample(all_files, min(sample_size, len(all_files)))

    for path in tqdm(sampled_files, desc="Analiza DWT"):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        img = cv2.resize(img, (224, 224))
        img_f = np.float32(img) / 255.0

        coeffs = pywt.dwt2(img_f, 'bior1.3')
        LL, (LH, HL, HH) = coeffs

        # Powiększamy wszystkie 3 pasma
        LH_resized = cv2.resize(LH, (224, 224), interpolation=cv2.INTER_CUBIC)
        HL_resized = cv2.resize(HL, (224, 224), interpolation=cv2.INTER_CUBIC)
        HH_resized = cv2.resize(HH, (224, 224), interpolation=cv2.INTER_CUBIC)

        # Sklejamy w 3 kanały
        dwt_stack = np.stack([LH_resized, HL_resized, HH_resized], axis=0)
        values.append(dwt_stack)

    # values = np.stack(values) # To mogłoby zjeść za dużo RAMu przy 2000 zdjęć x 3 kanały
    # Optymalizacja obliczania średniej i odchylenia:
    values = np.array(values)
    mean = values.mean()
    std = values.std()

    return mean, std


class DWTDataset(Dataset):
    def __init__(self, folder_path, dwt_mean, dwt_std, train=True):
        self.samples = []
        self.train = train
        self.dwt_mean = dwt_mean
        self.dwt_std = dwt_std

        for label, cls in enumerate(['fake', 'real']):
            path = os.path.join(folder_path, cls)
            if not os.path.exists(path): continue
            for f in os.listdir(path):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(path, f), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        # --- AUGMENTACJA PRZESTRZENNA ---
        if self.train and np.random.rand() < 0.5:
            img = cv2.flip(img, 1)  # Odbicie lustrzane

        img = cv2.resize(img, (224, 224))

        # 1. Transformata falkowa (DWT)
        img_f = np.float32(img) / 255.0
        coeffs = pywt.dwt2(img_f, 'bior1.3')
        _, (LH, HL, HH) = coeffs

        # 2. Przywrócenie wymiaru
        LH = cv2.resize(LH, (224, 224))
        HL = cv2.resize(HL, (224, 224))
        HH = cv2.resize(HH, (224, 224))

        dwt_stack = np.stack([LH, HL, HH], axis=0)

        # 3. Normalizacja Z-score
        dwt_norm = (dwt_stack - self.dwt_mean) / (self.dwt_std + 1e-6)

        # --- AUGMENTACJE W DOMENIE FALEK (TYLKO TRENING) ---
        if self.train:
            # A) Losowe Wzmocnienie (Gain)
            if np.random.rand() < 0.5:
                gain = np.random.uniform(0.5, 1.5)
                dwt_norm = dwt_norm * gain

            # B) Szum Gaussowski
            if np.random.rand() < 0.5:
                noise = np.random.normal(0, 0.02, dwt_norm.shape).astype(np.float32)
                dwt_norm = np.clip(dwt_norm + noise, -3, 3)

            # C) Multi-Spectral Masking
            if np.random.rand() < 0.6:
                num_masks = np.random.randint(1, 4)
                for _ in range(num_masks):
                    size = np.random.randint(15, 45)
                    x = np.random.randint(0, 224 - size)
                    y = np.random.randint(0, 224 - size)
                    # Maskujemy wszystkie 3 kanały naraz (dlatego [:, y:y+size, x:x+size])
                    dwt_norm[:, y:y + size, x:x + size] = 0

        # NAPRAWIONE: Zwracamy przetworzony i zaugmentowany dwt_norm
        tensor_out = torch.from_numpy(dwt_norm).float()
        return tensor_out, label


# ==========================================
# 3. GŁÓWNA PĘTLA
# ==========================================

def train_solo_dwt():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Trening falek DWT na sprzęcie: {DEVICE}")

    train_dir = "D:\\deepfake_dataset\\train"
    val_dir = "D:\\deepfake_dataset\\val"

    mean_dwt, std_dwt = compute_dwt_stats(train_dir, sample_size=2000)
    print(f"DWT Mean: {mean_dwt:.6f}, Std: {std_dwt:.6f}")

    train_ds = DWTDataset(train_dir, mean_dwt, std_dwt, train=True)
    val_ds = DWTDataset(val_dir, mean_dwt, std_dwt, train=False)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    model = FrequencyNet().to(DEVICE)

    # Optymalizator i nieco mocniejszy Weight Decay dla walki z overfittingiem
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    best_val_loss = float("inf")

    for epoch in range(30):
        # TRAIN
        model.train()
        t_loss, t_corr = 0, 0
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch + 1} [TRAIN]"):
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            t_loss += loss.item()
            t_corr += (output.argmax(1) == target).sum().item()

        train_acc = 100 * t_corr / (len(train_loader) * 128)

        # VAL
        model.eval()
        v_loss, v_corr = 0, 0
        with torch.no_grad():
            for data, target in tqdm(val_loader, desc=f"Epoch {epoch + 1} [VAL]"):
                data, target = data.to(DEVICE), target.to(DEVICE)
                output = model(data)
                loss = criterion(output, target)
                v_loss += loss.item()
                v_corr += (output.argmax(1) == target).sum().item()

        val_acc = 100 * v_corr / len(val_ds)
        val_loss_avg = v_loss / len(val_loader)

        scheduler.step(val_loss_avg)
        current_lr = optimizer.param_groups[0]['lr']

        print(
            f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Val Loss: {val_loss_avg:.4f} | LR: {current_lr:.6f}")

        if val_loss_avg < best_val_loss:
            best_val_loss = val_loss_avg
            torch.save(model.state_dict(), "best_dwt_model.pth")
            print(f">>> Zapisano nowy model DWT (Val Loss: {val_loss_avg:.4f})")


if __name__ == "__main__":
    train_solo_dwt()