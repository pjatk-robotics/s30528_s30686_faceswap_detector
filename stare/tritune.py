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
import pywt  # Biblioteka do falek


# ==========================================
# 1. ARCHITEKTURY SIECI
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
    # NOWOŚĆ: Dodajemy in_channels, aby obsłużyć i 1-kanałowe DCT, i 3-kanałowe DWT!
    def __init__(self, in_channels=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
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


class TriStreamNet(nn.Module):
    def __init__(self, rgb_model, dct_model, dwt_model):
        super().__init__()
        self.rgb_stream = rgb_model
        self.dct_stream = dct_model
        self.dwt_stream = dwt_model

        # 1280 (EfficientNet) + 256 (DCT) + 256 (DWT) = 1792
        combined_dim = 1280 + 256 + 256

        self.fusion_classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.1),
            # Mocny dropout (0.5), by zablokować Sędziego przed ślepym ufaniem tylko falkom
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 2)
        )

    def forward(self, x_rgb, x_dct, x_dwt):
        # ODWILŻ: Brak no_grad()! Gradienty płyną do samych dołów!
        feat_rgb = self.rgb_stream(x_rgb)
        feat_dct = self.dct_stream(x_dct)
        feat_dwt = self.dwt_stream(x_dwt)

        combined = torch.cat([feat_rgb, feat_dct, feat_dwt], dim=1)
        return self.fusion_classifier(combined)


# ==========================================
# 2. DATASET I STATYSTYKI W LOCIE
# ==========================================

def compute_all_stats(folder, sample_size=2000):
    print(f">>> Obliczam statystyki DCT (1 kanał) i DWT (3 kanały, bior1.3) na {sample_size} próbkach...")
    dct_values = []
    dwt_values = []
    all_files = []

    for cls in ['fake', 'real']:
        path = os.path.join(folder, cls)
        if not os.path.exists(path): continue
        files = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        all_files.extend(files)

    sampled_files = random.sample(all_files, min(sample_size, len(all_files)))

    for path in tqdm(sampled_files, desc="Analiza próbek"):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        img = cv2.resize(img, (224, 224))
        img_f = np.float32(img) / 255.0

        # --- DCT ---
        dct = cv2.dct(img_f)
        dct_log = np.log(np.abs(dct) + 1e-6)
        dct_log[0, 0] = 0
        dct_values.append(dct_log)

        # --- DWT (3 Kanały) ---
        coeffs = pywt.dwt2(img_f, 'bior1.3')
        _, (LH, HL, HH) = coeffs

        LH_res = cv2.resize(LH, (224, 224), interpolation=cv2.INTER_CUBIC)
        HL_res = cv2.resize(HL, (224, 224), interpolation=cv2.INTER_CUBIC)
        HH_res = cv2.resize(HH, (224, 224), interpolation=cv2.INTER_CUBIC)

        dwt_stack = np.stack([LH_res, HL_res, HH_res], axis=0)
        dwt_values.append(dwt_stack)

    # DCT Stats
    dct_arr = np.array(dct_values)
    dct_mean, dct_std = dct_arr.mean(), dct_arr.std()

    # DWT Stats
    dwt_arr = np.array(dwt_values)
    dwt_mean, dwt_std = dwt_arr.mean(), dwt_arr.std()

    return dct_mean, dct_std, dwt_mean, dwt_std


class TriFusionDataset(Dataset):
    def __init__(self, folder_path, dct_mean, dct_std, dwt_mean, dwt_std, train=True):
        self.samples = []
        self.train = train
        self.dct_mean = dct_mean
        self.dct_std = dct_std
        self.dwt_mean = dwt_mean
        self.dwt_std = dwt_std

        self.rgb_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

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
        img_bgr = cv2.imread(path)

        # =======================================================
        # TERAPIA SZOKOWA: Augmentacje na poziomie wspólnym (Tylko Trening)
        # =======================================================
        if self.train:
            # 1. Odbicie lustrzane (50% szans) - absolutna podstawa
            if np.random.rand() < 0.5:
                img_bgr = cv2.flip(img_bgr, 1)

            # 2. Losowy Blur (30% szans) - Zmusza DWT do gigantycznego wysiłku,
            # bo krawędzie zlewają się z tłem!
            if np.random.rand() < 0.3:
                k_size = random.choice([3, 5])
                img_bgr = cv2.GaussianBlur(img_bgr, (k_size, k_size), 0)

            # 3. Zmiana Jasności i Kontrastu (30% szans) - Uodparnia RGB na różne oświetlenie
            if np.random.rand() < 0.3:
                alpha = np.random.uniform(0.7, 1.3)  # Kontrast
                beta = np.random.uniform(-30, 30)  # Jasność
                img_bgr = cv2.convertScaleAbs(img_bgr, alpha=alpha, beta=beta)

            # 4. Losowa kompresja JPEG w locie (30% szans) - Zmusza DCT do szukania
            # fałszywych bloków pod jeszcze grubszą warstwą naturalnej kompresji
            if np.random.rand() < 0.3:
                quality = random.randint(60, 90)
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
                _, encimg = cv2.imencode('.jpg', img_bgr, encode_param)
                img_bgr = cv2.imdecode(encimg, 1)
        # =======================================================

        # --- PATH 1: RGB ---
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor_rgb = self.rgb_transform(img_rgb)

        # Skala szarości do DCT i DWT (Zauważ, że jest już po augmentacjach!)
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        img_gray_resized = cv2.resize(img_gray, (224, 224))
        img_f = np.float32(img_gray_resized) / 255.0

        # --- PATH 2: DCT ---
        dct = cv2.dct(img_f)
        dct_log = np.log(np.abs(dct) + 1e-6)
        dct_log[0, 0] = 0
        dct_norm = (dct_log - self.dct_mean) / (self.dct_std + 1e-6)
        tensor_dct = torch.from_numpy(dct_norm).unsqueeze(0).float()

        # --- PATH 3: DWT (3 Kanały, bior1.3) ---
        coeffs = pywt.dwt2(img_f, 'bior1.3')
        _, (LH, HL, HH) = coeffs

        LH_res = cv2.resize(LH, (224, 224), interpolation=cv2.INTER_CUBIC)
        HL_res = cv2.resize(HL, (224, 224), interpolation=cv2.INTER_CUBIC)
        HH_res = cv2.resize(HH, (224, 224), interpolation=cv2.INTER_CUBIC)

        dwt_stack = np.stack([LH_res, HL_res, HH_res], axis=0)
        dwt_norm = (dwt_stack - self.dwt_mean) / (self.dwt_std + 1e-6)
        tensor_dwt = torch.from_numpy(dwt_norm).float()

        return tensor_rgb, tensor_dct, tensor_dwt, label


# ==========================================
# 3. GŁÓWNA PĘTLA
# ==========================================

def run_tri_fusion():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================
    # UPEWNIJ SIĘ, ŻE ŚCIEŻKI DO MODELI SĄ POPRAWNE:
    # =========================================================
    PATH_RGB = "D:\\inz\\archive\\kod\\effi\\90.pth"
    PATH_DCT = "D:\\inz\\archive\\kod\\DTC\\74soloDCT.pth"
    PATH_DWT = "D:\\inz\\archive\\kod\\DWT\\best_dwt_model.pth"

    # 1. ŁADOWANIE RGB
    model_rgb = models.efficientnet_b0(weights=None)
    model_rgb.classifier[1] = nn.Identity()
    model_rgb.load_state_dict(torch.load(PATH_RGB)['model_state_dict'], strict=False)


    # 2. ŁADOWANIE DCT (1 Kanał)
    model_dct = FrequencyNet(in_channels=1)
    model_dct.load_state_dict(torch.load(PATH_DCT), strict=False)
    model_dct.classifier = nn.Identity()


    # 3. ŁADOWANIE DWT (3 Kanały)
    model_dwt = FrequencyNet(in_channels=3)
    model_dwt.load_state_dict(torch.load(PATH_DWT), strict=False)
    model_dwt.classifier = nn.Identity()



    # =========================================================
    # 4. TWORZENIE FUZJI
    # =========================================================
    model = TriStreamNet(model_rgb, model_dct, model_dwt).to(DEVICE)
    model.load_state_dict(torch.load("best_tri_fusion_model.pth"))  # Ładujemy mózg sędziego

    for param in model.parameters():
        param.requires_grad = True

    # Optymalizator uczy TYLKO Sędziego, bo ekstraktory mają requires_grad=False
    # NAPRAWA: Obejmujemy całą sieć (model.parameters())
    optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-2)
    # Dodajemy delikatne Label Smoothing również do fuzji!
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # 5. DANE I LOADERY
    train_dir = "D:\\deepfake_dataset\\train"
    val_dir = "D:\\deepfake_dataset\\val"

    mean_dct, std_dct, mean_dwt, std_dwt = compute_all_stats(train_dir, sample_size=2000)
    print(f"Stats DCT -> Mean: {mean_dct:.6f}, Std: {std_dct:.6f}")
    print(f"Stats DWT -> Mean: {mean_dwt:.6f}, Std: {std_dwt:.6f}")

    train_ds = TriFusionDataset(train_dir, mean_dct, std_dct, mean_dwt, std_dwt, train=True)
    val_ds = TriFusionDataset(val_dir, mean_dct, std_dct, mean_dwt, std_dwt, train=False)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    best_val_loss = float("inf")

    # 6. TRENING SĘDZIEGO
    for epoch in range(6):  # 15 epok zazwyczaj wystarczy dla samej warstwy Linear
        model.train()

        t_loss, t_corr = 0, 0

        # Odbieramy 4 zmienne: r(rgb), d(dct), w(dwt), l(label)
        for r, d, w, l in tqdm(train_loader, desc=f"Epoch {epoch + 1} [TRAIN]"):
            r, d, w, l = r.to(DEVICE), d.to(DEVICE), w.to(DEVICE), l.to(DEVICE)

            optimizer.zero_grad()
            output = model(r, d, w)
            loss = criterion(output, l)
            loss.backward()
            optimizer.step()

            t_loss += loss.item()
            t_corr += (output.argmax(1) == l).sum().item()

        train_acc = 100 * t_corr / (len(train_loader) * 32)

        model.eval()
        v_loss, v_corr = 0, 0
        with torch.no_grad():
            for r, d, w, l in tqdm(val_loader, desc=f"Epoch {epoch + 1} [VAL]"):
                r, d, w, l = r.to(DEVICE), d.to(DEVICE), w.to(DEVICE), l.to(DEVICE)
                output = model(r, d, w)
                loss = criterion(output, l)

                v_loss += loss.item()
                v_corr += (output.argmax(1) == l).sum().item()

        val_acc = 100 * v_corr / len(val_ds)
        val_loss_avg = v_loss / len(val_loader)

        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Val Loss: {val_loss_avg:.4f}")

        if val_loss_avg < best_val_loss:
            best_val_loss = val_loss_avg
            torch.save(model.state_dict(), "fin.pth")
            print(f">>> Zapisano model potrójnej fuzji! (Val Loss: {val_loss_avg:.4f} | Val Acc: {val_acc:.2f}%)")


if __name__ == "__main__":
    run_tri_fusion()