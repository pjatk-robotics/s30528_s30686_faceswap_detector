import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
import os
import sys
import glob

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
# Ta sama wartość musi być używana w treningu, cache'u i w inference (analiza_sekwencji.py).
# 32 klatki = ~10 s nagrania przy 3 kl./s (wycięte filmy mają medianę ~43 klatek).
# Krótsze filmy są dopełniane powtórzeniem ostatniej klatki.
LICZBA_KLATEK = 32

# Normalizacja kanałów RGB zgodna ze statystykami zbioru ImageNet (wymagana przez ResNet18).
IMAGENET_SREDNIA = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Katalog projektu = folder nadrzędny względem lstm/ (dane, podzial.csv, cache, wyniki); wagi LSTM w lstm/wagi/.
# Dzięki temu skrypty działają niezależnie od tego, z którego katalogu uruchomisz Pythona.
KATALOG_LSTM = os.path.dirname(os.path.abspath(__file__))
KATALOG_PROJEKTU = os.path.dirname(KATALOG_LSTM)
WAGI_LSTM = os.path.join(KATALOG_LSTM, "wagi")
# Wspólny zbiór twarzy dla WSZYSTKICH modeli (LSTM i modele klatkowe), tworzony przez
# wspolne/przygotuj_dane.py wg podzial.csv. Układ: <faza>/<real|fake>/<id_filmu>/face_XXXX.jpg
SCIEZKA_DATASETU = os.path.join(KATALOG_PROJEKTU, "dane_twarze")
SCIEZKA_MODELU = os.path.join(WAGI_LSTM, "lstm_waga_auto.pth")
# ResNet18 dotrenowany na klatkach deepfake (trenuj_ekstraktor.py). Jeśli plik istnieje,
# ModelSekwencyjny bierze cechy z niego zamiast z ResNetu ImageNet. Brak pliku = ResNet18 z ImageNet.
SCIEZKA_EKSTRAKTORA = os.path.join(WAGI_LSTM, "ekstraktor_resnet18.pth")


# Filmy treningowe są dzielone na dwie rozłączne połowy wg GRUP z podzial.csv
# (fałszywka zawsze w tej samej połowie co jej film źródłowy / ta sama osoba):
#   połowa A -> trening ekstraktora (trenuj_ekstraktor.py),
#   połowa B -> trening LSTM (trenuj_lstm.py) na cechach z filmów, których ekstraktor NIE widział.
# Po co: ekstraktor zapamiętuje filmy, na których się uczył, więc ich cechy byłyby dla LSTM "za łatwe"
# (LSTM nie nauczyłby się niczego z przebiegu w czasie i byłby przesadnie pewny). Na połowie B cechy są
# tak samo "niepewne" jak na walidacji i teście. False = ekstraktor i LSTM na całym zbiorze treningowym.
PODZIAL_GRUP = True
SCIEZKA_PODZIALU = os.path.join(KATALOG_PROJEKTU, "podzial.csv")
_grupy_filmow = None


def polowa_treningowa(id_filmu):
    global _grupy_filmow
    if _grupy_filmow is None:
        import csv
        with open(SCIEZKA_PODZIALU, encoding="utf-8") as f:
            _grupy_filmow = {w["id_filmu"]: w["grupa"] for w in csv.DictReader(f)}
    import hashlib
    import re
    # próbka może być pojedynczą osobą z filmu: "<id_filmu>__t<k>" -> grupa filmu
    grupa = _grupy_filmow.get(id_filmu) or _grupy_filmow[re.sub(r"__t\d+$", "", id_filmu)]
    return "A" if int(hashlib.md5(grupa.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "B"


def opis_ekstraktora():
    if not os.path.exists(SCIEZKA_EKSTRAKTORA):
        return "imagenet"
    import hashlib
    with open(SCIEZKA_EKSTRAKTORA, "rb") as f:
        return "dotrenowany_" + hashlib.md5(f.read()).hexdigest()[:8]


def buduj_transformacje():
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
    pozycje = []
    licznik_klas = {"REAL": 0, "FAKE": 0}
    sciezka_fazy = os.path.join(glowny_folder, faza)
    for etykieta_nazwa, etykieta_kod in [("REAL", 1.0), ("FAKE", 0.0)]:
        folder_klasy = os.path.join(sciezka_fazy, etykieta_nazwa.lower())
        if not os.path.exists(folder_klasy):
            continue
        for f in sorted(glob.glob(os.path.join(folder_klasy, "*"))):
            if len(glob.glob(os.path.join(f, "*.jpg"))) >= 1:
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
    def __init__(self, input_size=512, hidden_dim=256, num_layers=2, dwukierunkowy=True, dropout=0.3,
                 roznice=True):
        super().__init__()
        # Do cech każdej klatki doklejamy RÓŻNICĘ względem poprzedniej klatki.
        # Migotanie maski / niespójność ruchu = nagła zmiana cech między sąsiednimi klatkami, więc
        # podajemy ją LSTM-owi wprost, zamiast kazać mu ją samemu wyliczać. Wejście LSTM: 512 -> 1024.
        self.roznice = roznice
        self.lstm = nn.LSTM(
            input_size=input_size * (2 if roznice else 1),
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
        if self.roznice:
            # różnice liczone w locie (cache trzyma tylko surowe cechy [T, 512]).
            # Pierwsza klatka nie ma poprzedniczki -> różnica 0. Dopełnione klatki (kopie ostatniej) też dają 0.
            roznica = cechy[:, 1:] - cechy[:, :-1]
            roznica = torch.cat([torch.zeros_like(cechy[:, :1]), roznica], dim=1)
            cechy = torch.cat([cechy, roznica], dim=2)  # [B, T, 1024]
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
    def __init__(self, hidden_dim=256, num_layers=2, dwukierunkowy=True, dropout=0.3, wczytaj_ekstraktor=True):
        super().__init__()

        self.ekstraktor_twarzy = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.ekstraktor_twarzy.fc = nn.Identity()
        # Wagi ResNetu dotrenowanego na klatkach deepfake (trenuj_ekstraktor.py), jeśli są.
        # ResNet z ImageNet opisuje "co jest na obrazku", a nie ślady manipulacji, dlatego ekstraktor jest
        # dotrenowany na klatkach deepfake. Głowica fc ekstraktora (klasyfikator pojedynczej klatki) jest
        # pomijana — LSTM dostaje 512 cech z warstwy przed nią. Przy ocenie (masowy_test.py, ocen_filmy.py)
        # cały model razem z ekstraktorem wczytywany jest z lstm_waga_auto.pth.
        if wczytaj_ekstraktor and os.path.exists(SCIEZKA_EKSTRAKTORA):
            stan = torch.load(SCIEZKA_EKSTRAKTORA, map_location="cpu", weights_only=True)
            stan = {k: v for k, v in stan.items() if not k.startswith("fc.")}
            self.ekstraktor_twarzy.load_state_dict(stan, strict=True)
        # Zamrażamy ekstraktor — model sekwencyjny uczy się DYNAMIKI w czasie na gotowych cechach.
        # Dzięki temu cechy są stałe i można je policzyć raz, a potem trzymać w cache (ekstrakcja_cech.py).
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


# =========================================================
# 5. PĘTLA TRENINGOWA (na CACHE'OWANYCH cechach — szybka)
# =========================================================
if __name__ == "__main__":
    # Import leniwy, by uniknąć cyklicznego importu (ekstrakcja_cech importuje z trenuj_lstm).
    from ekstrakcja_cech import zbuduj_cache, DatasetCech, CACHE_DIR

    PLIK_ZAPISU = SCIEZKA_MODELU
    MAX_EPOK = 65
    PATIENCE = 7        # ile epok bez poprawy AUC tolerujemy (early stopping)
    # Lekka augmentacja w przestrzeni cech (regularyzacja zamiast augmentacji pikseli).
    SIGMA_SZUMU = 0.01

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🤖 Inicjalizacja modelu. Urządzenie: {device}")
    print(f"🧠 Ekstraktor cech: {opis_ekstraktora()} | klatek na film: {LICZBA_KLATEK} | cache: {CACHE_DIR}")

    # 1) Cache cech ResNet dla train i val. Liczone tylko dla filmów, których jeszcze nie ma
    #    w cache (pierwsze uruchomienie trwa dłużej, kolejne są błyskawiczne).
    # Przy dotrenowanym ekstraktorze LSTM uczy się tylko na połowie B zbioru treningowego
    # (ekstraktor widział połowę A). Przy ResNecie z ImageNet podział nie jest potrzebny — cały train.
    polowa_lstm = "B" if PODZIAL_GRUP and os.path.exists(SCIEZKA_EKSTRAKTORA) else None
    print(f"✂️  Podział grup: {'LSTM uczy się na połowie B (ekstraktor: połowa A)' if polowa_lstm else 'nie — cały train'}")
    zbuduj_cache(SCIEZKA_DATASETU, faza="train", device=device, polowa=polowa_lstm)
    zbuduj_cache(SCIEZKA_DATASETU, faza="val", device=device)

    # 2) Train i val pochodzą ze WSPÓLNEGO podziału (podzial.csv -> dane_twarze/train, /val),
    #    identycznego jak u modeli klatkowych i bez wycieku scen między zbiorami.
    #    dane_twarze/test pozostaje NIETKNIĘTY do końcowej ewaluacji (masowy_test.py).
    print("➡️  Zbiór treningowy:")
    dane_treningowe = DatasetCech(CACHE_DIR, faza="train", sigma_szumu=SIGMA_SZUMU, polowa=polowa_lstm)
    print("➡️  Zbiór walidacyjny:")
    dane_walidacyjne = DatasetCech(CACHE_DIR, faza="val", sigma_szumu=0.0)

    # Cechy są małe (32x512), więc batch może być duży — trening jest bardzo szybki.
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

    # Temperatura i próg decyzji dobierane na walidacji dla NAJLEPSZEGO (zapisanego) modelu
    # -> lstm_kalibracja.json; używane przez masowy_test.py i sedzia/ocen_filmy.py.
    from kalibracja import skalibruj
    model.load_state_dict(torch.load(PLIK_ZAPISU, map_location=device, weights_only=True))
    skalibruj(model, device)
