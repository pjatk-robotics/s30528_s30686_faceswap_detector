import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
import cv2
import numpy as np
import os
from tqdm import tqdm
import random

# ==========================================
# 1. ARCHITEKTURY (Muszą być identyczne jak w oryginałach)
# ==========================================

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=stride)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.act   = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_ch)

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
            nn.Conv2d(1, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2)  # 224 -> 112
        )

        self.block1 = ResidualBlock(32, 64, stride=2)  # 112 -> 56
        self.block2 = ResidualBlock(64, 128, stride=2)  # 56 -> 28
        self.block3 = ResidualBlock(128, 256, stride=2)  # 28 -> 14

        # NOWY BLOK - redukujemy macierz do 7x7, zwiększamy ilość cech do 512
        self.block4 = ResidualBlock(256, 512, stride=2)  # 14 -> 7

        # Redukujemy 512 kanałów z powrotem na 128, by nie przeciążyć klasyfikatora
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True)
        )

        self.pool_avg = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_max = nn.AdaptiveMaxPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),  # 128 (avg) + 128 (max) = 256
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),  # Zwiększony Dropout jako dodatkowa tarcza
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),  # Drugi Dropout!
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)  # <-- Pamiętaj o dodaniu tego wywołania!
        x = self.conv1x1(x)

        avg_x = self.pool_avg(x)
        max_x = self.pool_max(x)

        x = torch.cat([avg_x, max_x], dim=1)
        x = torch.flatten(x, 1)

        return self.classifier(x)

class DualStreamNet(nn.Module):
    def __init__(self, rgb_model, dct_model):
        super().__init__()
        self.rgb_stream = rgb_model
        self.dct_stream = dct_model

        # 1280 (EfficientNet-b0) + 256 (Twoje DCT) = 1536
        combined_dim = 1280 + 256

        self.fusion_classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 2)
        )

    def forward(self, x_rgb, x_dct):
        # RGB Stream (zamrożony - no_grad oszczędza VRAM)
        with torch.no_grad():
            feat_rgb = self.rgb_stream(x_rgb)

        # DCT Stream (może być zamrożony lub nie)
        feat_dct = self.dct_stream(x_dct)

        # Fuzja
        combined = torch.cat([feat_rgb, feat_dct], dim=1)
        return self.fusion_classifier(combined)


# ==========================================
# 2. DATASET COMBO (Wczytuje raz, produkuje dwa tensory)
# ==========================================

class FusionDataset(Dataset):
    def __init__(self, folder_path, dct_mean, dct_std, train=True):
        self.samples = []  # Lista (path, label)
        self.train = train
        self.dct_mean = dct_mean
        self.dct_std = dct_std

        # Transformacje dla RGB (takie same jak w Twoim treningu RGB)
        self.rgb_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # Logika zbierania plików (identyczna jak wcześniej)
        for label, cls in enumerate(['fake', 'real']):
            path = os.path.join(folder_path, cls)
            for f in os.listdir(path):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(path, f), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img_bgr = cv2.imread(path)

        # --- PATH 1: RGB ---
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor_rgb = self.rgb_transform(img_rgb)

        # --- PATH 2: DCT ---
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        img_gray = cv2.resize(img_gray, (224, 224))

        # Twoja matematyka DCT
        dct = cv2.dct(np.float32(img_gray) / 255.0)
        dct_log = np.log(np.abs(dct) + 1e-6)
        dct_log[0, 0] = 0
        dct_norm = (dct_log - self.dct_mean) / (self.dct_std + 1e-6)

        # Augmentacja DCT (opcjonalnie, jeśli chcesz dalej uczyć DCT)
        if self.train:
            # Tutaj Twój Spectral Masking / Noise
            pass

        tensor_dct = torch.from_numpy(dct_norm).unsqueeze(0).float()

        return tensor_rgb, tensor_dct, label


# ==========================================
# 3. SKRYPT ŁĄCZĄCY (The Bridge)
# ==========================================
def compute_dct_stats(folder, sample_size=2000):
    print(f">>> Obliczam statystyki DCT na próbce {sample_size} zdjęć...")
    values = []
    all_files = []

    # Zbieramy ścieżki do wszystkich plików
    for cls in ['fake', 'real']:
        path = os.path.join(folder, cls)
        if not os.path.exists(path):
            continue
        files = [os.path.join(path, f) for f in os.listdir(path)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        all_files.extend(files)

    if not all_files:
        raise ValueError("Nie znaleziono plików w podanej ścieżce!")

    # Losujemy próbkę, aby nie przepełnić pamięci RAM
    sampled_files = random.sample(all_files, min(sample_size, len(all_files)))

    for path in tqdm(sampled_files, desc="Analiza próbek"):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (224, 224))

        # Obliczanie DCT logarytmicznego
        img_f = np.float32(img) / 255.0
        dct = cv2.dct(img_f)
        dct_log = np.log(np.abs(dct) + 1e-6)
        dct_log[0, 0] = 0
        values.append(dct_log)

    # Konwersja na macierz i obliczenie statystyk
    values = np.stack(values)
    mean = values.mean()
    std = values.std()

    return mean, std


def run_fusion_training():
    DEVICE = torch.device("cuda")

    # 1. PRZYGOTUJ MODELE
    # RGB
    model_rgb = models.efficientnet_b0(weights=None)
    model_rgb.classifier[1] = nn.Identity()  # Odcinamy głowę
    checkpoint_rgb = torch.load("D:\\inz\\archive\\kod\\effi\\90.pth")
    model_rgb.load_state_dict(checkpoint_rgb['model_state_dict'], strict=False)

    for param in model_rgb.parameters():
        param.requires_grad = False  # ZAMRAŻAMY

    # ==========================================
    # DCT
    # ==========================================
    model_dct = FrequencyNet()

    # 1. NAJPIERW wczytujemy wagi (do pełnej sieci, z nienaruszonym klasyfikatorem)
    model_dct.load_state_dict(torch.load("D:\\inz\\archive\\kod\\DTC\\74soloDCT.pth"), strict=False)

    # 2. DOPIERO TERAZ odcinamy głowę
    model_dct.classifier = nn.Identity()

    # 3. Zamrażamy wagi DCT
    for param in model_dct.parameters():
        param.requires_grad = False

    # 2. STWÓRZ FUZJĘ
    model = DualStreamNet(model_rgb, model_dct).to(DEVICE)

    # Optymalizator uczy TYLKO fusion_classifier (bo reszta ma requires_grad=False)
    optimizer = optim.AdamW(model.fusion_classifier.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # ==========================================
    # 3. DANE I LOADERY
    # ==========================================
    print("Liczenie statystyk DCT dla fuzji...")
    mean_dct, std_dct = compute_dct_stats("D:\\deepfake_dataset\\train", sample_size=2000)

    train_ds = FusionDataset("D:\\deepfake_dataset\\train", mean_dct, std_dct, train=True)
    val_ds = FusionDataset("D:\\deepfake_dataset\\val", mean_dct, std_dct, train=False)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    # ==========================================
    # 4. PĘTLA TRENINGOWA FUZJI
    # ==========================================
    best_val_loss = float("inf")

    for epoch in range(10):
        model.train()
        t_loss, t_corr = 0, 0

        # --- TRAIN ---
        for r, d, l in tqdm(train_loader, desc=f"Epoch {epoch + 1} [TRAIN]"):
            r, d, l = r.to(DEVICE), d.to(DEVICE), l.to(DEVICE)

            optimizer.zero_grad()
            output = model(r, d)
            loss = criterion(output, l)
            loss.backward()
            optimizer.step()

            t_loss += loss.item()
            t_corr += (output.argmax(1) == l).sum().item()

        train_acc = 100 * t_corr / len(train_ds)

        # --- WALIDACJA ---
        model.eval()
        v_loss, v_corr = 0, 0
        with torch.no_grad():
            for r, d, l in tqdm(val_loader, desc=f"Epoch {epoch + 1} [VAL]"):
                r, d, l = r.to(DEVICE), d.to(DEVICE), l.to(DEVICE)
                output = model(r, d)
                loss = criterion(output, l)

                v_loss += loss.item()
                v_corr += (output.argmax(1) == l).sum().item()

        val_acc = 100 * v_corr / len(val_ds)
        val_loss_avg = v_loss / len(val_loader)

        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Val Loss: {val_loss_avg:.4f}")

        # --- ZAPIS NAJLEPSZEJ FUZJI (Według Loss) ---
        if val_loss_avg < best_val_loss:  # ZMIANA 2: Szukamy najmniejszego błędu
            best_val_loss = val_loss_avg
            torch.save(model.state_dict(), "best_fusion_model.pth")
            print(f">>> Zapisano nowy najlepszy model fuzji! (Val Loss: {val_loss_avg:.4f} | Val Acc: {val_acc:.2f}%)")


if __name__ == "__main__":
    run_fusion_training()