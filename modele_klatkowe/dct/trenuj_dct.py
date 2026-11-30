import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import cv2
import numpy as np
import os
import sys

_tu = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, next(os.path.join(d, "wspolne") for d in [_tu, os.path.dirname(_tu), os.path.dirname(os.path.dirname(_tu))]
                        if os.path.isdir(os.path.join(d, "wspolne"))))
import sciezki  # noqa: E402  (wspólne ścieżki danych i wag: wspolne/sciezki.py)
# Przetwarzanie DCT blokowego i sieć są w module dct_blokowe.py — ten sam kod przy treningu i ocenie.
import dct_blokowe  # noqa: E402  (modele_klatkowe/dct/dct_blokowe.py)
from tqdm import tqdm
from collections import defaultdict  # grupowanie klatek w filmy
from sklearn.metrics import roc_auc_score, balanced_accuracy_score  # metryki per film

# =====================================================================================================
# TRENING MODELU DCT. Twarz 224x224 w skali szarości -> DCT bloków 8x8 -> 63 kanały częstotliwości
# x mapa 28x28 -> sieć splotowa (szczegóły: dct_blokowe.py). Wynik: sciezki.WAGA_DCT + statystyki normalizacji.
# =====================================================================================================


def lista_obrazow(folder):
    return sorted(os.path.join(k, p) for k, _, pliki in os.walk(folder)
                  for p in pliki if p.lower().endswith(('.png', '.jpg', '.jpeg')))


# LICZBA_WATKOW — procesy wczytujące dane w DataLoaderze (dekodowanie JPEG i DCT liczone są na CPU).
# UZYJ_BF16     — mieszana precyzja bfloat16; wyłączona, bo sygnał DCT to subtelne różnice w widmie,
#                 a bf16 ma tylko ~3 cyfry znaczące (wejście 28x28 jest małe, więc float32 jest szybki).
LICZBA_WATKOW = 8
UZYJ_BF16 = False
AUTOCAST = dict(device_type="cuda", dtype=torch.bfloat16, enabled=UZYJ_BF16 and torch.cuda.is_available())


# ==========================================
# 1. EARLY STOPPING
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
# 2. DATASET — DCT BLOKOWE
# ==========================================
class DCTDataset(Dataset):

    def __init__(self, folder_path, srednia, odchylenie, train=True):
        self.folder_path = folder_path
        self.train = train
        self.srednia = srednia        # [63] — osobno dla każdego kanału częstotliwości
        self.odchylenie = odchylenie  # [63]
        self.classes = ['fake', 'real']
        self.samples = []

        for label, cls in enumerate(self.classes):
            path = os.path.join(folder_path, cls)
            if not os.path.exists(path): continue
            for sciezka_obrazu in lista_obrazow(path):
                self.samples.append((sciezka_obrazu, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if self.train:
            # Odbicie poziome: 224 dzieli się przez 8, więc siatka bloków zostaje ta sama, a moduły
            # współczynników DCT bloku się nie zmieniają (mapa 28x28 jest tylko odbita).
            if np.random.rand() < 0.5:
                img = cv2.flip(img, 1)
            # Bez obrotu o 90 stopni — transponuje widmo i zaciera to, czego model ma się uczyć.

            # Losowa rekompresja JPEG (jakość 60-95, 50% przypadków). Obraz ma 224x224, więc siatka 8x8 nowej kompresji pokrywa się z siatką bloków DCT. Ślady kompresji różnią
            # się między filmami — model nie powinien się uczyć "ten ślad kompresji = FAKE".
            if np.random.rand() < 0.5:
                jakosc = int(np.random.randint(60, 96))
                ok, bufor = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jakosc])
                if ok:
                    img = cv2.imdecode(bufor, cv2.IMREAD_GRAYSCALE)

        # DCT bloków 8x8 -> log|współczynnik| -> normalizacja per kanał.
        dct_norm = dct_blokowe.przygotuj(img, self.srednia, self.odchylenie)  # [63, 28, 28]

        if self.train:
            # Szum gaussowski (odchylenie 0.015 w jednostkach znormalizowanych)
            if np.random.rand() < 0.5:
                dct_norm = dct_norm + np.random.normal(0, 0.015, dct_norm.shape).astype(np.float32)

            # Maskowanie w 20% przypadków: zerujemy fragment mapy twarzy (4-9 bloków na bok = 32-72 piksele)
            # we wszystkich kanałach naraz.
            if np.random.rand() < 0.2:
                bok = np.random.randint(4, 10)
                y0 = np.random.randint(0, dct_blokowe.SIATKA - bok)
                x0 = np.random.randint(0, dct_blokowe.SIATKA - bok)
                dct_norm[:, y0:y0 + bok, x0:x0 + bok] = 0  # 0 po normalizacji = średnia kanału

        return torch.from_numpy(np.ascontiguousarray(dct_norm)).float(), label


def metryki_per_film(probki, p_real):
    filmy = defaultdict(list)
    etykiety = {}
    for (sciezka, etykieta), p in zip(probki, p_real):
        film = os.path.dirname(sciezka)
        filmy[film].append(p)
        etykiety[film] = etykieta
    y = np.array([etykiety[f] for f in filmy])
    p = np.array([np.mean(v) for v in filmy.values()])
    return roc_auc_score(y, p), balanced_accuracy_score(y, p > 0.5)


# ==========================================
# 3. TRENING
# ==========================================
def train():
    torch.backends.cudnn.benchmark = True

    TRAIN_DIR = sciezki.TRAIN_DIR
    VAL_DIR = sciezki.VAL_DIR

    BATCH_SIZE = 128
    EPOCHS = 200
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- STATYSTYKI NORMALIZACJI (63 średnie + 63 odchylenia) ---
    # Liczone na próbce klatek treningowych i zapisywane obok wag (sciezki.WAGA_DCT_STATY); ocena je wczytuje.
    # DOTRENOWANIE=1 (zmienna środowiskowa): start z zapisanych wag i ich statystyk, LR 5x mniejszy, max 40 epok.
    dotrenowanie = os.environ.get("DOTRENOWANIE") == "1"
    if dotrenowanie:
        EPOCHS = 40
        srednia, odchylenie = dct_blokowe.wczytaj_statystyki(sciezki.WAGA_DCT_STATY)
        print(f">>> [DOTRENOWANIE] statystyki DCT z {sciezki.WAGA_DCT_STATY} (bez przeliczania)")
    else:
        print(">>> Obliczam statystyki DCT blokowego (63 kanały) na próbce 2000 klatek...")
        srednia, odchylenie = dct_blokowe.policz_statystyki(TRAIN_DIR, liczba_probek=2000)
        dct_blokowe.zapisz_statystyki(sciezki.WAGA_DCT_STATY, srednia, odchylenie)
        print(f"    średnie kanałów: {srednia.min():.3f} .. {srednia.max():.3f} | "
              f"odchylenia: {odchylenie.min():.3f} .. {odchylenie.max():.3f} | zapisano: {sciezki.WAGA_DCT_STATY}")

    # --- DATASETY ---
    train_ds = DCTDataset(TRAIN_DIR, srednia, odchylenie, train=True)
    val_ds = DCTDataset(VAL_DIR, srednia, odchylenie, train=False)

    # --- SAMPLER ---
    train_labels = [s[1] for s in train_ds.samples]
    counts = np.bincount(train_labels)
    weights = 1. / counts
    sample_weights = torch.tensor([weights[l] for l in train_labels])
    # Sampler wyrównuje klasy; w jednej epoce losujemy 1/3 klatek. Sąsiednie klatki filmu są prawie identyczne,
    # więc pełna epoka to głównie powtórki tych samych filmów (sprzyja zapamiętywaniu), a krótsza epoka
    # oznacza częstsze sprawdzanie walidacji.
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights) // 3)

    # --- LOADERY ---
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=LICZBA_WATKOW, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=LICZBA_WATKOW, pin_memory=True)

    # --- MODEL ---
    # Sieć pod wejście [63, 28, 28] (dct_blokowe.SiecDCTBlokowa).
    model = dct_blokowe.SiecDCTBlokowa().to(DEVICE)
    if dotrenowanie:
        model.load_state_dict(torch.load(sciezki.WAGA_DCT, map_location=DEVICE))
        print(f"[DOTRENOWANIE] start z wag {sciezki.WAGA_DCT}")
    # SGD z momentum, weight_decay 5e-4.
    optimizer = optim.SGD(model.parameters(), lr=2e-3 if dotrenowanie else 1e-2, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Scheduler i early stopping patrzą na AUC per film (mode="max").
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    # Liczy epoki bez poprawy AUC per film.
    early = EarlyStopping(patience=5)
    best_auc = -1.0

    # --- PĘTLA TRENINGOWA ---
    for epoch in range(EPOCHS):
        model.train()
        t_loss, t_corr = 0, 0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            # autocast (bf16 tylko gdy UZYJ_BF16); wynik rzutowany na float32 przed liczeniem straty
            with torch.autocast(**AUTOCAST):
                out = model(x)
            out = out.float()
            loss = criterion(out, y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            t_loss += loss.item()
            t_corr += (out.argmax(1) == y).sum().item()

        # --- WALIDACJA ---
        model.eval()
        v_loss, v_corr = 0, 0
        p_real = []  # P(real) każdej klatki walidacyjnej (kolejność = val_ds.samples)
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                # autocast (bf16 tylko gdy UZYJ_BF16); wynik rzutowany na float32 przed liczeniem straty
                with torch.autocast(**AUTOCAST):
                    out = model(x)
                out = out.float()
                loss = criterion(out, y)
                v_loss += loss.item()
                v_corr += (out.argmax(1) == y).sum().item()
                p_real += torch.softmax(out, 1)[:, 1].cpu().tolist()

        v_loss = v_loss / len(val_loader)
        train_acc = 100 * t_corr / len(sampler)  # epoka = len(sampler) klatek
        val_acc = 100 * v_corr / len(val_ds)

        # Metryki per FILM (średnia P(real) z klatek filmu), jak w ocenie pozostałych modeli.
        # Val ma ~81% klatek FAKE, więc val loss i val acc nagradzają model, który mówi "wszystko FAKE".
        # AUC i balanced accuracy nie zależą od proporcji klas.
        val_auc, val_bacc = metryki_per_film(val_ds.samples, p_real)

        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Val Loss: {v_loss:.4f} | "
              f"Val AUC (film): {val_auc:.4f} | Val bal_acc (film): {val_bacc:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        scheduler.step(val_auc)

        if val_auc > best_auc:  # zapis najlepszego modelu wg AUC per film
            best_auc = val_auc
            torch.save(model.state_dict(), sciezki.WAGA_DCT)
            print(f"Zapisano najlepszy model (Val AUC per film: {val_auc:.4f})")

        early.step(-val_auc)  # EarlyStopping szuka minimum, więc podajemy -AUC
        if early.early_stop:
            print("EARLY STOPPING — koniec treningu")
            break

    print(f"Najlepszy Val AUC per film: {best_auc:.4f} | wagi: {sciezki.WAGA_DCT} | "
          f"statystyki: {sciezki.WAGA_DCT_STATY}")


if __name__ == "__main__":
    train()
