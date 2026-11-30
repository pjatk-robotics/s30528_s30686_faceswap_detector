import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import cv2
import numpy as np
import os
from tqdm import tqdm


# ==========================================
# 0. LICZENIE MEAN / STD DLA DCT
# ==========================================
import random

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

    print(mean)
    print(std)

    return mean, std


# ==========================================
# 1. ARCHITEKTURA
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


# ==========================================
# 2. EARLY STOPPING
# ==========================================
class EarlyStopping:
    def __init__(self, patience=5):
        self.patience = patience
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def step(self, loss):
        if loss < self.best_loss:
            self.best_loss = loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


# ==========================================
# 3. DATASET Z POPRAWIONĄ NORMALIZACJĄ
# ==========================================
class DCTDataset(Dataset):
    def __init__(self, folder_path, mean, std, train=True):
        self.folder_path = folder_path
        self.train = train
        self.mean = mean
        self.std = std
        self.classes = ['fake', 'real']
        self.samples = []

        for label, cls in enumerate(self.classes):
            path = os.path.join(folder_path, cls)
            if not os.path.exists(path): continue
            for img_name in os.listdir(path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(path, img_name), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (224, 224))

        if self.train:
            # Losowy obrót i odbicie lustrzane
            if np.random.rand() < 0.5:
                img = cv2.flip(img, 1)  # Odbicie poziome
            if np.random.rand() < 0.2:
                img = np.rot90(img)  # Obrót o 90 stopni

        img_f = np.float32(img) / 255.0
        dct = cv2.dct(img_f)
        dct_log = np.log(np.abs(dct) + 1e-6)
        dct_log[0, 0] = 0

        # GLOBALNA NORMALIZACJA
        dct_norm = (dct_log - self.mean) / (self.std + 1e-6)

        # Gaussian Noise TYLKO W TRAIN
        if self.train:
            if np.random.rand() < 0.5:
                # Zwiększyliśmy odchylenie szumu z 0.005 na 0.015
                noise = np.random.normal(0, 0.015, dct_norm.shape).astype(np.float32)
                dct_norm = np.clip(dct_norm + noise, -3, 3)

            if np.random.rand() < 0.5:  # Zwiększ szansę na maskowanie do 50%
                size = np.random.randint(30, 70)  # Większe dziury
                # Losujemy pozycję startową y0, x0
                y0 = np.random.randint(0, dct_norm.shape[0] - size)
                x0 = np.random.randint(0, dct_norm.shape[1] - size)

                # Zerujemy wybrany obszar w znormalizowanej macierzy
                # Ustawienie na 0 w znormalizowanych danych (Z-score) oznacza ustawienie wartości
                # równej globalnej średniej (najbezpieczniejszy sposób maskowania).
                dct_norm[y0:y0 + size, x0:x0 + size] = 0

        return torch.from_numpy(dct_norm).unsqueeze(0).float(), label


# ==========================================
# 4. TRENING
# ==========================================
def train():
    torch.backends.cudnn.benchmark = True

    TRAIN_DIR = "D:\\deepfake_dataset\\train"
    VAL_DIR = "D:\\deepfake_dataset\\val"

    BATCH_SIZE = 128
    EPOCHS = 200
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- LICZENIE MEAN / STD ---
    mean, std = compute_dct_stats(TRAIN_DIR)

    # --- DATASETY ---
    train_ds = DCTDataset(TRAIN_DIR, mean, std, train=True)
    val_ds = DCTDataset(VAL_DIR, mean, std, train=False)

    # --- SAMPLER ---
    train_labels = [s[1] for s in train_ds.samples]
    counts = np.bincount(train_labels)
    weights = 1. / counts
    sample_weights = torch.tensor([weights[l] for l in train_labels])
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    # --- LOADERY ---
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)

    # --- MODEL ---
    model = FrequencyNet().to(DEVICE)
   # optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=5e-3)
    optimizer = optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, weight_decay=5e-3)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    early = EarlyStopping(patience=20)
    best_v_loss = float('inf')

    # --- PĘTLA TRENINGOWA ---
    for epoch in range(EPOCHS):
        model.train()
        t_loss, t_corr = 0, 0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            t_loss += loss.item()
            t_corr += (out.argmax(1) == y).sum().item()

        # --- WALIDACJA ---
        model.eval()
        v_loss, v_corr = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                loss = criterion(out, y)
                v_loss += loss.item()
                v_corr += (out.argmax(1) == y).sum().item()

        v_loss = v_loss / len(val_loader)
        train_acc = 100 * t_corr / len(train_ds)
        val_acc = 100 * v_corr / len(val_ds)

        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Val Loss: {v_loss:.4f}")

        scheduler.step(v_loss)

        if v_loss < best_v_loss:
            best_v_loss = v_loss
            torch.save(model.state_dict(), "best_dct_model.pth")
            print(f"Zapisano najlepszy model (Val Loss: {v_loss:.4f})")

        early.step(v_loss)
        if early.early_stop:
            print("EARLY STOPPING — koniec treningu")
            break


if __name__ == "__main__":
    train()
