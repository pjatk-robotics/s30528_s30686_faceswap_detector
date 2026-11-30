import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
import os
import sys
import csv
import time
import random
import argparse
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

KATALOG_PROJEKTU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # katalog główny projektu
# Moduły wspólne i modeli klatkowych — na poziomie modułu, bo procesy DataLoadera (Windows: spawn) importują je po nazwie.
sys.path[:0] = [KATALOG_PROJEKTU, os.path.join(KATALOG_PROJEKTU, "wspolne"),
                os.path.join(KATALOG_PROJEKTU, "modele_klatkowe", "dct")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from sklearn.metrics import roc_auc_score, balanced_accuracy_score  # noqa: E402

DFD_DOMYSLNY = os.path.join(KATALOG_PROJEKTU, "archive (5)")
WYJSCIE = os.path.join(KATALOG_PROJEKTU, "dane_zewnetrzne", "DFD")
SCIEZKA_CSV = os.path.join(KATALOG_PROJEKTU, "predykcje_dfd.csv")
ZNACZNIK = ".gotowe"
ZIARNO = 42
LICZBA_WATKOW = 8


# =========================================================
# 1. WYBÓR FILMÓW
# =========================================================
def _filmy(folder):
    return sorted(os.path.join(k, p) for k, _, pliki in os.walk(folder) for p in pliki if p.lower().endswith(".mp4"))


def wybierz_filmy(dfd_dir, limit=None):
    real = _filmy(os.path.join(dfd_dir, "DFD_original sequences"))
    fake = _filmy(os.path.join(dfd_dir, "DFD_manipulated_sequences"))
    if not real or not fake:
        raise SystemExit(f"[BŁĄD] Brak filmów w {dfd_dir} (oczekiwane foldery 'DFD_original sequences' "
                         f"i 'DFD_manipulated_sequences').")
    fake = sorted(random.Random(ZIARNO).sample(fake, min(len(real), len(fake))))
    if limit:
        real, fake = real[:limit], fake[:limit]
    id_filmu = lambda p, k: f"dfd_{k}_" + os.path.splitext(os.path.basename(p))[0]
    print(f"📦 DFD: REAL = {len(real)}, FAKE = {len(fake)} (wylosowane z ziarnem {ZIARNO}, wyrównane)")
    return [(p, "real", id_filmu(p, "real")) for p in real] + [(p, "fake", id_filmu(p, "fake")) for p in fake]


# =========================================================
# 2. WYCINANIE TWARZY (wspólny wycinacz, wznawialne)
# =========================================================
def wytnij(filmy):
    from wycinanie_twarzy import WycinaczTwarzy, wytnij_twarze_z_filmu
    do_zrobienia = [f for f in filmy if not os.path.exists(os.path.join(WYJSCIE, f[1], f[2], ZNACZNIK))]
    print(f"✂️  Wycinanie twarzy: {len(do_zrobienia)} / {len(filmy)} filmów do zrobienia (reszta gotowa).")
    if not do_zrobienia:
        return
    wycinacz = WycinaczTwarzy()
    start, bez_twarzy = time.time(), []
    for i, (sciezka, klasa, idf) in enumerate(do_zrobienia, 1):
        folder = os.path.join(WYJSCIE, klasa, idf)
        n = wytnij_twarze_z_filmu(sciezka, folder, wycinacz)
        if n == 0:
            bez_twarzy.append(idf)
        with open(os.path.join(folder, ZNACZNIK), "w", encoding="utf-8") as f:
            f.write(str(n))
        if i % 25 == 0 or i == len(do_zrobienia):
            tempo = (time.time() - start) / i
            print(f"    {i}/{len(do_zrobienia)}  ({tempo:.1f} s/film, zostało ~{tempo * (len(do_zrobienia) - i) / 60:.0f} min)")
    if bez_twarzy:
        print(f"[UWAGA] {len(bez_twarzy)} filmów bez twarzy (pominięte w ocenie), np. {bez_twarzy[:5]}")


# =========================================================
# 3. OCENA
# =========================================================
def raport(nazwa, ety, p, prog=0.5):
    ids = sorted(set(ety) & set(p))
    y = np.array([ety[i] for i in ids])
    s = np.array([p[i] for i in ids])
    auc = roc_auc_score(y, s)
    bacc = balanced_accuracy_score(y, s > prog)
    print(f"  {nazwa:38s} n={len(ids):4d}  AUC={auc:.3f}  bal_acc={bacc:.3f}  próg={prog:.3f}  "
          f"REAL trafne={np.mean(s[y == 1] > prog):6.1%}  FAKE trafne={np.mean(s[y == 0] <= prog):6.1%}")
    return auc, bacc


def ocen_lstm(device):
    from trenuj_lstm import ModelSekwencyjny, SCIEZKA_MODELU
    import masowy_test as mt
    model = ModelSekwencyjny(wczytaj_ekstraktor=False).to(device)
    model.load_state_dict(torch.load(SCIEZKA_MODELU, map_location=device, weights_only=True))
    model.eval()
    fc = mt.glowica_klatkowa(model, device)
    wyn = {"lstm": {}, "srednia_klatek": {}}
    for klasa, kod in (("real", 1.0), ("fake", 0.0)):
        print(f"    LSTM: filmy {klasa.upper()}...")
        _, ys, yk, nz = mt.zbierz_predykcje(os.path.join(WYJSCIE, klasa), kod, model, fc, device)
        wyn["lstm"].update(zip(nz, ys))
        if fc is not None:
            wyn["srednia_klatek"].update(zip(nz, yk))
    return wyn


def klucz_filmu(sciezka):
    return os.path.basename(os.path.dirname(sciezka))


def klucz_toru(sciezka):
    d = os.path.dirname(sciezka)
    return os.path.basename(os.path.dirname(d)), os.path.basename(d)


def przewiduj_klatki(model, ds, device, softmax=True, klucz=klucz_filmu):
    p = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=256, shuffle=False, num_workers=LICZBA_WATKOW, pin_memory=True):
            out = model(x.to(device)).float()
            p += (torch.softmax(out, 1)[:, 1] if softmax else torch.sigmoid(out).flatten()).cpu().tolist()
    filmy = defaultdict(list)
    for (sciezka, _), pi in zip(ds.samples, p):
        filmy[klucz(sciezka)].append(pi)
    return {f: float(np.mean(v)) for f, v in filmy.items()}


def ocen_modeli_klatkowych(device, folder=None, klucz=klucz_filmu):
    import sciezki
    WYJSCIE = folder or globals()["WYJSCIE"]
    wyn = {}
    # --- RGB (EfficientNet-B0): transformacje identyczne jak w modele_klatkowe/rgb/test_rgb.py ---
    from torchvision import datasets, transforms, models
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    ds = datasets.ImageFolder(WYJSCIE, transform=tf)
    assert ds.class_to_idx == {"fake": 0, "real": 1}
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    m.load_state_dict(torch.load(sciezki.WAGA_RGB, map_location=device)["model_state_dict"])
    print("    RGB (EfficientNet)...")
    wyn["rgb"] = przewiduj_klatki(m.to(device).eval(), ds, device, klucz=klucz)

    # --- DCT blokowe: statystyki zapisane przez trenuj_dct.py ---
    import trenuj_dct
    import dct_blokowe
    sr, od = dct_blokowe.wczytaj_statystyki(sciezki.WAGA_DCT_STATY)
    m = dct_blokowe.SiecDCTBlokowa()
    m.load_state_dict(torch.load(sciezki.WAGA_DCT, map_location=device))
    print("    DCT blokowe...")
    wyn["dct"] = przewiduj_klatki(m.to(device).eval(), trenuj_dct.DCTDataset(WYJSCIE, sr, od, train=False), device, klucz=klucz)
    return wyn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test modeli na zewnętrznym zbiorze DFD.")
    parser.add_argument("--dfd", default=DFD_DOMYSLNY, help="folder z 'DFD_original sequences' i 'DFD_manipulated_sequences'")
    parser.add_argument("--limit", type=int, default=None, help="tylko N filmów na klasę (szybka próba)")
    parser.add_argument("--bez-klatkowych", action="store_true", help="tylko LSTM (bez RGB/DCT)")
    args = parser.parse_args()

    filmy = wybierz_filmy(args.dfd, args.limit)
    wytnij(filmy)
    wybrane = {idf for _, _, idf in filmy}
    ety = {idf: (1 if klasa == "real" else 0) for _, klasa, idf in filmy}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🔎 Ocena na {device}...")
    wyniki = ocen_lstm(device)
    if not args.bez_klatkowych:
        wyniki.update(ocen_modeli_klatkowych(device))
    # tylko filmy z bieżącego wyboru (gdyby w dane_zewnetrzne zostały foldery z innego uruchomienia)
    wyniki = {k: {f: p for f, p in v.items() if f in wybrane} for k, v in wyniki.items() if v}

    print(f"\n{'=' * 60}\n📊 DFD — zbiór zewnętrzny (per film; LSTM i średnia z klatek: próg z walidacji, "
          f"modele klatkowe: 0.5)")
    import masowy_test as mt
    kal = mt.kalibracja_lstm()
    progi = {"lstm": kal["prog"], "srednia_klatek": kal["prog_srednia_klatek"]}
    nazwy = {"lstm": "LSTM", "srednia_klatek": "Średnia z klatek (ten sam ekstraktor)",
             "rgb": "RGB EfficientNet", "dct": "DCT blokowe"}
    for k, p in wyniki.items():
        raport(nazwy.get(k, k), ety, p, progi.get(k, 0.5))
    print("=" * 60)

    kolumny = list(wyniki)
    with open(SCIEZKA_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id_filmu", "klasa"] + [f"p_real_{k}" for k in kolumny])
        for idf in sorted(ety):
            w.writerow([idf, "real" if ety[idf] else "fake"] +
                       [f"{wyniki[k][idf]:.6f}" if idf in wyniki[k] else "" for k in kolumny])
    print(f"Zapisano predykcje per film: {SCIEZKA_CSV}")
