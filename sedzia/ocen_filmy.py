import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
# Ocena całych filmów: P(real) każdej osoby (toru) od modeli LSTM, RGB, DCT i CLIP -> predykcje_tory_<zbior>.csv.
# Uruchomienie: python sedzia/ocen_filmy.py [--zbiory val,test,dfd]
import os
import sys
import csv
import glob
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from test_zewnetrzny import KATALOG_PROJEKTU, ocen_modeli_klatkowych, klucz_toru  # ustawia sys.path  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from przygotuj_wiele_twarzy import WYJSCIE as DANE_WIELE  # noqa: E402

OKNO = 32        # długość okna LSTM (klatek)
KROK_OKNA = 16   # przesunięcie okien (okna nachodzą na siebie o połowę)
MODELE = ("lstm", "srednia_klatek", "rgb", "dct", "clip")   # kolumny w pliku wynikowym
KLATKOWE = ("rgb", "dct", "clip")                          # modele oceniające pojedyncze klatki


# Ścieżka pliku z wynikami dla zbioru.
def plik_torow(zbior):
    return os.path.join(KATALOG_PROJEKTU, f"predykcje_tory_{zbior}.csv")


# Początki okien OKNO klatek pokrywających cały tor (ostatnie okno dosunięte do końca toru).
def okna(n):
    if n <= OKNO:
        return [0]
    poczatki = list(range(0, n - OKNO + 1, KROK_OKNA))
    if poczatki[-1] != n - OKNO:
        poczatki.append(n - OKNO)
    return poczatki


# Jedna osoba: cechy ResNet18 z klatek -> LSTM na wszystkich oknach -> średni logit -> P(real) po kalibracji T.
# Zwraca też średnią z klasyfikatora pojedynczych klatek (porównanie z LSTM).
@torch.no_grad()
def ocen_lstm_toru(model, fc, T, tf, pliki, device):
    cechy = []
    for s in range(0, len(pliki), 128):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in pliki[s:s + 128]]).to(device)
        cechy.append(model.ekstraktor_twarzy(x))
    cechy = torch.cat(cechy)                                           # [N, 512]
    n = len(cechy)
    if n < OKNO:                                                       # dopełnienie jak w inference
        cechy = torch.cat([cechy, cechy[-1:].repeat(OKNO - n, 1)])
    sekwencje = torch.stack([cechy[s:s + OKNO] for s in okna(len(cechy))])   # [W, 32, 512]
    logit = model.glowica(sekwencje).mean().item()                    # średni logit ze wszystkich okien
    p_lstm = float(1 / (1 + np.exp(-logit / T)))                      # kalibracja temperaturą
    p_klatki = float(torch.sigmoid(fc(cechy[:n])).mean()) if fc is not None else float("nan")
    return p_lstm, p_klatki


# LSTM dla wszystkich osób w zbiorze: {(id_filmu, tor): (P(real) LSTM, P(real) średnia klatek, liczba klatek)}.
@torch.no_grad()
def ocen_lstm_tory(folder_zbioru, device):
    from trenuj_lstm import ModelSekwencyjny, SCIEZKA_MODELU, buduj_transformacje, LICZBA_KLATEK
    import masowy_test as mt
    assert LICZBA_KLATEK == OKNO
    model = ModelSekwencyjny(wczytaj_ekstraktor=False).to(device)
    model.load_state_dict(torch.load(SCIEZKA_MODELU, map_location=device, weights_only=True))
    model.eval()
    fc = mt.glowica_klatkowa(model, device)   # klasyfikator pojedynczej klatki (do porównania)
    T = mt.kalibracja_lstm()["T"]
    tf = buduj_transformacje()
    tory = sorted(glob.glob(os.path.join(folder_zbioru, "*", "*", "t*")))
    wynik = {}
    for i, tor in enumerate(tory, 1):
        pliki = sorted(glob.glob(os.path.join(tor, "*.jpg")))
        if not pliki:
            continue
        p_lstm, p_klatki = ocen_lstm_toru(model, fc, T, tf, pliki, device)
        wynik[klucz_toru(pliki[0])] = (p_lstm, p_klatki, len(pliki))
        if i % 200 == 0 or i == len(tory):
            print(f"      LSTM: {i}/{len(tory)} torów")
    return wynik


# Cały zbiór: LSTM, modele klatkowe i CLIP dla każdej osoby -> jeden plik CSV (wiersz = osoba w filmie).
def ocen_zbior(zbior, device):
    folder = os.path.join(DANE_WIELE, zbior)
    print(f"🔎 [{zbior}] LSTM (okna po całym filmie)...")
    lstm = ocen_lstm_tory(folder, device)
    print(f"🔎 [{zbior}] modele klatkowe (wszystkie klatki)...")
    p_klatkowe = ocen_modeli_klatkowych(device, folder=folder, klucz=klucz_toru)
    print(f"🔎 [{zbior}] CLIP (wszystkie klatki)...")
    from model_clip import p_torow
    p_klatkowe["clip"] = p_torow(zbior)
    klasy = {}   # id filmu -> prawdziwa klasa (z nazwy folderu)
    for klasa in ("real", "fake"):
        for idf in os.listdir(os.path.join(folder, klasa)):
            klasy[idf] = klasa
    with open(plik_torow(zbior), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id_filmu", "tor", "klasa", "klatki"] + [f"p_real_{k}" for k in MODELE])
        for (idf, tor), (pl, pk, n) in sorted(lstm.items()):
            if all((idf, tor) in p_klatkowe[k] for k in KLATKOWE):
                w.writerow([idf, tor, klasy[idf], n, f"{pl:.6f}", f"{pk:.6f}"] +
                           [f"{p_klatkowe[k][(idf, tor)]:.6f}" for k in KLATKOWE])
    filmy_wszystkie = len(klasy)
    filmy_z_twarza = len({idf for idf, _ in lstm})
    print(f"    zapisano {plik_torow(zbior)} | torów: {len(lstm)} | filmów z twarzą: {filmy_z_twarza}/{filmy_wszystkie}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zbiory", default="val,test,dfd")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for zbior in args.zbiory.split(","):
        ocen_zbior(zbior, device)
