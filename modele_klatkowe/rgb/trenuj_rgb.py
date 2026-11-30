import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import os
import sys

_tu = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, next(os.path.join(d, "wspolne") for d in [_tu, os.path.dirname(_tu), os.path.dirname(os.path.dirname(_tu))]
                        if os.path.isdir(os.path.join(d, "wspolne"))))
import sciezki  # noqa: E402  (wspólne ścieżki danych i wag: wspolne/sciezki.py)
import io
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# LICZBA_WATKOW — procesy wczytujące dane w DataLoaderze (dekodowanie JPEG odbywa się na CPU).
# UZYJ_BF16     — mieszana precyzja: sieć liczy w bfloat16 (szybciej na kartach Ampere), a wagi, gradienty
#                 i strata zostają w float32. False = pełny float32.
LICZBA_WATKOW = 8
UZYJ_BF16 = True
AUTOCAST = dict(device_type="cuda", dtype=torch.bfloat16, enabled=UZYJ_BF16 and torch.cuda.is_available())

# ============================
# 1. KONFIGURACJA
# ============================

DATA_DIR = sciezki.DANE_TWARZE
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-4
# DOTRENOWANIE=1 (zmienna środowiskowa): start z zapisanych wag (sciezki.WAGA_RGB) zamiast z ImageNet,
# mniejszy LR i krótszy trening. Bez zmiennej: trening od wag ImageNet.
DOTRENOWANIE = os.environ.get("DOTRENOWANIE") == "1"
if DOTRENOWANIE:
    EPOCHS, LR = 12, 2e-5
# ROZMYCIE=1: mocniejsza augmentacja rozmyciem (Gauss sigma 1–3 albo rozmycie ruchu 5–15 px, w 50% klatek,
# zamiast Gaussa 5x5 w 30%); wagi zapisywane do osobnego pliku sciezki.WAGA_RGB_ROZMYCIE.
ROZMYCIE = os.environ.get("ROZMYCIE") == "1"
WAGA_WYJSCIE = sciezki.WAGA_RGB_ROZMYCIE if ROZMYCIE else sciezki.WAGA_RGB
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG_DIR = os.path.join(sciezki.WAGI_KLATKOWE, "runs", "rgb_effnet_rozmycie" if ROZMYCIE else "rgb_effnet")


# ============================
# 2. TRANSFORMACJE
# ============================

class JPEGCompression:
    def __init__(self, quality_range=(30, 80)):
        self.quality_range = quality_range

    def __call__(self, img):
        if np.random.random() < 0.5:
            q = np.random.randint(*self.quality_range)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            img = Image.open(buf).convert("RGB")
        return img


class AddGaussianNoise(object):
    def __init__(self, mean=0., std=1.):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        # Dodajemy szum tylko do tensora (po transforms.ToTensor())
        return tensor + torch.randn(tensor.size()) * self.std + self.mean

    def __repr__(self):
        return f"{self.__class__.__name__}(mean={self.mean}, std={self.std})"


class RozmycieGaussLubRuch:

    def __call__(self, img):
        import cv2
        a = np.asarray(img)
        if np.random.random() < 0.5:
            a = cv2.GaussianBlur(a, (0, 0), np.random.uniform(1.0, 3.0))
        else:
            L = np.random.randint(5, 16)
            k = np.zeros((L, L), np.float32)
            k[L // 2, :] = 1
            k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), np.random.uniform(0, 180), 1), (L, L))
            a = cv2.filter2D(a, -1, k / max(k.sum(), 1e-6))
        return Image.fromarray(a)


ROZMYCIE_TF = (transforms.RandomApply([RozmycieGaussLubRuch()], p=0.5) if ROZMYCIE else
               transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3))

train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),

    # 1. Rozmycie — model nie powinien polegać na ostrych krawędziach
    ROZMYCIE_TF,

    # 2. Zmiany jasności, kontrastu i nasycenia
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),

    # 3. Silna kompresja JPEG (jakość 20-60) — symulacja słabej jakości nagrań
    JPEGCompression(quality_range=(20, 60)),

    # 4. Szum gaussowski (po ToTensor) — symuluje szum matrycy przy słabym świetle
    transforms.ToTensor(),
    AddGaussianNoise(0., 0.02),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),

    # 5. RandomErasing — twarz może być częściowo zasłonięta
    transforms.RandomErasing(p=0.3, value=0)
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ============================
# 3. FUNKCJE POMOCNICZE
# ============================

def create_dataloaders():
    train_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, "train"), transform=train_transforms)
    val_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, "val"), transform=val_transforms)

    targets = train_dataset.targets
    class_counts = np.bincount(targets)
    weights = 1.0 / class_counts
    sample_weights = weights[targets]

    sampler = WeightedRandomSampler(
        torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=LICZBA_WATKOW,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=LICZBA_WATKOW,
        pin_memory=True,
        persistent_workers=True
    )

    return train_loader, val_loader, train_dataset.class_to_idx


def plot_confusion(y_true, y_pred, epoch):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Fake", "Real"],
                yticklabels=["Fake", "Real"])
    plt.title(f"Confusion Matrix - Epoch {epoch}")
    plt.savefig(os.path.join(LOG_DIR, f"cm_epoch_{epoch}.png"))
    plt.close()


# ============================
# 4. GŁÓWNA FUNKCJA TRENINGOWA
# ============================

def train():

    train_loader, val_loader, class_to_idx = create_dataloaders()

    # --- Model: EfficientNet-B0 z wagami ImageNet, nowa głowica na 2 klasy ---
    model = models.efficientnet_b0(weights="IMAGENET1K_V1")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    if DOTRENOWANIE:
        model.load_state_dict(torch.load(sciezki.WAGA_RGB, map_location="cpu")["model_state_dict"])
        print(f"[DOTRENOWANIE] start z wag {sciezki.WAGA_RGB}, LR {LR}, max {EPOCHS} epok"
              + (f" | ROZMYCIE -> zapis do {WAGA_WYJSCIE}" if ROZMYCIE else ""))
    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-6)

    writer = SummaryWriter(LOG_DIR)

    best_val_loss = float("inf")
    patience = 4 if DOTRENOWANIE else 15
    trigger = 0

    for epoch in range(EPOCHS):

        # --------------------
        # TRAIN
        # --------------------
        model.train()
        train_loss = 0
        train_correct = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            # autocast (bf16 gdy UZYJ_BF16); wynik rzutowany na float32 przed liczeniem straty
            with torch.autocast(**AUTOCAST):
                outputs = model(images)
            outputs = outputs.float()
            loss = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            train_correct += (outputs.argmax(1) == labels).sum().item()

        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100 * train_correct / len(train_loader.dataset)

        # --------------------
        # VAL
        # --------------------
        model.eval()
        val_loss = 0
        val_correct = 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                # autocast (bf16 gdy UZYJ_BF16); wynik rzutowany na float32 przed liczeniem straty
                with torch.autocast(**AUTOCAST):
                    outputs = model(images)
                outputs = outputs.float()
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                val_correct += (outputs.argmax(1) == labels).sum().item()

                all_preds.extend(outputs.argmax(1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100 * val_correct / len(val_loader.dataset)

        scheduler.step()

        # --------------------
        # LOGGING
        # --------------------
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Val", avg_val_loss, epoch)
        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"  [TRAIN] Loss: {avg_train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"  [VAL]   Loss: {avg_val_loss:.4f} | Acc: {val_acc:.2f}%")
        print(f"  [LR]    {optimizer.param_groups[0]['lr']:.6f}")
        print("-" * 30)

        # --------------------
        # CHECKPOINT
        # --------------------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            trigger = 0

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "class_to_idx": class_to_idx
            }
            torch.save(checkpoint, WAGA_WYJSCIE)
            plot_confusion(all_labels, all_preds, epoch+1)

        else:
            trigger += 1
            if trigger >= patience:
                print("Early stopping")
                break

    writer.close()


# ============================
# 5. MAIN
# ============================

if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    train()
