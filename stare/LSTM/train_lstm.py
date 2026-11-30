import os
import sys
import glob
import random

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms
import torchvision.models as models
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix

# Liczba klatek (kroków czasowych) podawana do sieci dla każdego wideo.
# Ta sama wartość musi być używana w treningu, cache'u i w inference (sequence_analyzer.py).
LICZBA_KLATEK = 15

# Normalizacja kanałów RGB zgodna ze statystykami zbioru ImageNet (wymagana przez ResNet18).
IMAGENET_SREDNIA = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Katalog projektu = folder, w którym leży ten plik. Dzięki temu skrypty znajdują
# dataset, cache i wagi niezależnie od tego, z którego katalogu uruchomisz Pythona —
# wystarczy, że folder gotowy_dataset/ leży obok plików .py.
KATALOG_PROJEKTU = os.path.dirname(os.path.abspath(__file__))
SCIEZKA_DATASETU = os.path.join(KATALOG_PROJEKTU, "gotowy_dataset")
SCIEZKA_MODELU = os.path.join(KATALOG_PROJEKTU, "lstm_waga_auto.pth")


def buduj_transformacje():
    """Potok transformacji obrazu dla ResNet: skalowanie, tensor, normalizacja ImageNet."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_SREDNIA, IMAGENET_STD),
    ])


# =========================================================
# 1. WYSZUKIWANIE FILMÓW W ZBIORZE (ścieżka pikselowa)
#    Używane przez budowniczego cache'u cech (ekstrakcja_cech.py).
# =========================================================
def znajdz_filmy(glowny_folder, faza="train"):
    """Skanuje <glowny_folder>/<faza>/<REAL|FAKE> i zwraca listę (folder_filmu, etykieta).
    Pomija filmy z mniej niż LICZBA_KLATEK klatkami. Etykiety: REAL=1.0, FAKE=0.0."""
    pozycje = []
    licznik_klas = {"REAL": 0, "FAKE": 0}
    sciezka_fazy = os.path.join(glowny_folder, faza)
    for etykieta_nazwa, etykieta_kod in [("REAL", 1.0), ("FAKE", 0.0)]:
        folder_klasy = os.path.join(sciezka_fazy, etykieta_nazwa)
        if not os.path.exists(folder_klasy):
            continue
        for f in glob.glob(os.path.join(folder_klasy, "*")):
            if len(glob.glob(os.path.join(f, "*.jpg"))) >= LICZBA_KLATEK:
                pozycje.append((f, etykieta_kod))
                licznik_klas[etykieta_nazwa] += 1

    print(f"📦 [DATASET/{faza}] REAL = {licznik_klas['REAL']}, "
          f"FAKE = {licznik_klas['FAKE']} (Łącznie: {len(pozycje)} wideo)")
    return pozycje


# =========================================================
# 2. GŁOWICA SEKWENCYJNA: dwukierunkowy LSTM + agregacja + MLP
#    Operuje na gotowych cechach [B, T, 512] (z ResNet lub z cache).
# =========================================================
class GlowicaSekwencyjna(nn.Module):
    def __init__(self, input_size=512, hidden_dim=256, num_layers=2, dwukierunkowy=True, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=dwukierunkowy,
        )
        wymiar_lstm = hidden_dim * (2 if dwukierunkowy else 1)
        # mean+max po czasie sklejamy => wejście głowicy ma 2 * wymiar_lstm.
        self.klasyfikator = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(wymiar_lstm * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, cechy):  # cechy: [B, T, 512]
        wyjscie_lstm, _ = self.lstm(cechy)
        srednia = wyjscie_lstm.mean(dim=1)
        maksimum, _ = wyjscie_lstm.max(dim=1)
        reprezentacja = torch.cat([srednia, maksimum], dim=1)
        return self.klasyfikator(reprezentacja)


# =========================================================
# 3. PEŁNY MODEL: zamrożony ResNet18 (ekstraktor) + głowica sekwencyjna
#    forward()  -> piksele [B,T,C,H,W] -> werdykt (używane w inference)
#    glowica()  -> cechy  [B,T,512]    -> werdykt (używane w szybkim treningu)
# =========================================================
class ModelSekwencyjny(nn.Module):
    def __init__(self, hidden_dim=256, num_layers=2, dwukierunkowy=True, dropout=0.5):
        super().__init__()

        self.ekstraktor_twarzy = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.ekstraktor_twarzy.fc = nn.Identity()
        # Zamrażamy ekstraktor — model sekwencyjny uczy się DYNAMIKI ruchu w czasie,
        # nie artefaktów na pojedynczych pikselach. Dzięki temu jego cechy są stałe
        # i można je policzyć raz, a potem trzymać w cache (patrz ekstrakcja_cech.py).
        for param in self.ekstraktor_twarzy.parameters():
            param.requires_grad = False

        self.glowica = GlowicaSekwencyjna(
            input_size=512, hidden_dim=hidden_dim, num_layers=num_layers,
            dwukierunkowy=dwukierunkowy, dropout=dropout)

    def train(self, mode=True):
        # Zamrożony ekstraktor zawsze w trybie eval — stałe statystyki BatchNorm z ImageNet.
        super().train(mode)
        self.ekstraktor_twarzy.eval()
        return self

    def wyodrebnij_cechy(self, x):
        """[B, T, C, H, W] -> [B, T, 512]. Bez gradientu (ekstraktor zamrożony)."""
        batch_size, liczba_klatek, c, h, w = x.size()
        x_klatki = x.view(batch_size * liczba_klatek, c, h, w)
        with torch.no_grad():
            cechy = self.ekstraktor_twarzy(x_klatki)
        return cechy.view(batch_size, liczba_klatek, -1)

    def forward(self, x):
        return self.glowica(self.wyodrebnij_cechy(x))


# =========================================================
# 4. EWALUACJA (metryki na cechach walidacyjnych)
# =========================================================
@torch.no_grad()
def ewaluuj(model, loader_cech, kryterium, device):
    model.eval()
    straty = []
    y_true, y_score = [], []

    for cechy, y_batch in loader_cech:
        cechy, y_batch = cechy.to(device), y_batch.to(device)
        logity = model.glowica(cechy)
        straty.append(kryterium(logity, y_batch).item())
        y_score += torch.sigmoid(logity).cpu().flatten().tolist()
        y_true += y_batch.cpu().flatten().tolist()

    y_pred = [1.0 if s > 0.5 else 0.0 for s in y_score]
    auc = roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else float("nan")
    bacc = balanced_accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0.0, 1.0])
    srednia_strata = sum(straty) / len(straty) if straty else float("nan")
    return srednia_strata, auc, bacc, cm


def podziel_stratyfikowanie(pozycje, frac_val=0.15, seed=42):
    """Dzieli listę (sciezka, etykieta) na train/val z zachowaniem proporcji klas."""
    real = [p for p in pozycje if p[1] == 1.0]
    fake = [p for p in pozycje if p[1] == 0.0]
    rng = random.Random(seed)
    rng.shuffle(real)
    rng.shuffle(fake)

    def tnij(lst):
        n_val = max(1, int(len(lst) * frac_val))
        return lst[n_val:], lst[:n_val]  # (train, val)

    real_tr, real_val = tnij(real)
    fake_tr, fake_val = tnij(fake)

    train_items = real_tr + fake_tr
    val_items = real_val + fake_val
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


# =========================================================
# 5. PĘTLA TRENINGOWA (na CACHE'OWANYCH cechach — szybka)
# =========================================================
if __name__ == "__main__":
    # Import leniwy, by uniknąć cyklicznego importu (ekstrakcja_cech importuje z train_lstm).
    from ekstrakcja_cech import zbuduj_cache, istnieje_cache, DatasetCech, CACHE_DIR

    PLIK_ZAPISU = SCIEZKA_MODELU
    MAX_EPOK = 65
    PATIENCE = 7        # ile epok bez poprawy AUC tolerujemy (early stopping)
    SIGMA_SZUMU = 0.03  # lekka augmentacja w przestrzeni cech (regularyzacja zamiast augmentacji pikseli)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🤖 Inicjalizacja modelu. Urządzenie: {device}")

    # 1) Cache cech — jeśli go nie ma, budujemy RAZ (potem trening jest błyskawiczny).
    if not istnieje_cache(CACHE_DIR, "train"):
        print("📦 Brak cache cech ResNet — buduję jednorazowo (to potrwa, ale tylko teraz)...")
        zbuduj_cache(SCIEZKA_DATASETU, faza="train", device=device)

    # 2) Wczytanie cech i podział train/val (val do early stoppingu).
    #    gotowy_dataset/test pozostaje NIETKNIĘTY do końcowej ewaluacji (masowy_test.py).
    pelny_zbior = DatasetCech(CACHE_DIR, faza="train")
    train_items, val_items = podziel_stratyfikowanie(pelny_zbior.pozycje, frac_val=0.15)

    print("➡️  Zbiór treningowy:")
    dane_treningowe = DatasetCech(pozycje=train_items, sigma_szumu=SIGMA_SZUMU)
    print("➡️  Zbiór walidacyjny:")
    dane_walidacyjne = DatasetCech(pozycje=val_items, sigma_szumu=0.0)

    # Cechy są małe (15x512), więc batch może być duży — trening jest bardzo szybki.
    loader_train = DataLoader(dane_treningowe, batch_size=32, shuffle=True)
    loader_val = DataLoader(dane_walidacyjne, batch_size=64, shuffle=False)

    model = ModelSekwencyjny().to(device)

    # Automatyczne wagi klas: REAL jest klasą mniejszościową (label=1), więc ją wzmacniamy.
    n_fake = max(1, dane_treningowe.licznik_klas["FAKE"])
    n_real = max(1, dane_treningowe.licznik_klas["REAL"])
    pos_weight = torch.tensor([n_fake / n_real]).float().to(device)
    print(f"⚖️ Stosunek FAKE/REAL = {n_fake / n_real:.2f}. Aktywacja wag dla klasy REAL.")

    kryterium = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optymalizator = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0003)
    scheduler = ReduceLROnPlateau(optymalizator, mode="max", factor=0.5, patience=3)

    najlepszy_auc = -1.0
    epok_bez_poprawy = 0

    for epoka in range(MAX_EPOK):
        model.train()
        suma_strat = 0.0
        for cechy, y_batch in loader_train:
            cechy, y_batch = cechy.to(device), y_batch.to(device)

            optymalizator.zero_grad()
            logity = model.glowica(cechy)
            strata = kryterium(logity, y_batch)
            strata.backward()
            optymalizator.step()
            suma_strat += strata.item()

        strata_train = suma_strat / len(loader_train)
        val_loss, val_auc, val_bacc, val_cm = ewaluuj(model, loader_val, kryterium, device)
        scheduler.step(val_auc)

        print(f"\nEpoka [{epoka + 1}/{MAX_EPOK}] "
              f"| strata_train: {strata_train:.4f} | strata_val: {val_loss:.4f} "
              f"| AUC: {val_auc:.3f} | bal_acc: {val_bacc:.3f}")
        print(f"    Macierz pomyłek [FAKE, REAL]:\n    {val_cm.tolist()}")

        if val_auc > najlepszy_auc:
            najlepszy_auc = val_auc
            epok_bez_poprawy = 0
            torch.save(model.state_dict(), PLIK_ZAPISU)
            print(f"    💾 Nowy najlepszy model (AUC={val_auc:.3f}) zapisany do {PLIK_ZAPISU}")
        else:
            epok_bez_poprawy += 1
            if epok_bez_poprawy >= PATIENCE:
                print(f"\n⏹️  Early stopping: {PATIENCE} epok bez poprawy AUC. Przerywam.")
                break

    print(f"\n✅ Trening zakończony. Najlepszy AUC walidacyjny: {najlepszy_auc:.3f}")
    print(f"   Zapisany model: {PLIK_ZAPISU}")
