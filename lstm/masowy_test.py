import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
import os
import csv
import glob

import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix

from analiza_sekwencji import przygotuj_tensor_wideo
from trenuj_lstm import (ModelSekwencyjny, LICZBA_KLATEK, SCIEZKA_DATASETU, SCIEZKA_MODELU,
                        KATALOG_PROJEKTU, SCIEZKA_EKSTRAKTORA)

import kalibracja  # noqa: E402  temperatura T i próg dobrane na walidacji (lstm_kalibracja.json)

_KALIBRACJA = None


def kalibracja_lstm():
    global _KALIBRACJA
    if _KALIBRACJA is None:
        _KALIBRACJA = kalibracja.wczytaj()
        print(f"🎯 Kalibracja LSTM: T = {_KALIBRACJA['T']:.3f}, próg = {_KALIBRACJA['prog']:.3f} "
              f"(średnia z klatek: próg = {_KALIBRACJA['prog_srednia_klatek']:.3f})")
    return _KALIBRACJA

# Wyniki per film — wejście dla przyszłego "sędziego" łączącego LSTM z modelami klatkowymi.
SCIEZKA_CSV = os.path.join(KATALOG_PROJEKTU, "predykcje_lstm_test.csv")


def glowica_klatkowa(model, device):
    if not os.path.exists(SCIEZKA_EKSTRAKTORA):
        return None
    stan = torch.load(SCIEZKA_EKSTRAKTORA, map_location=device, weights_only=True)
    wlasne = model.ekstraktor_twarzy.state_dict()
    if not all(torch.equal(v, wlasne[k]) for k, v in stan.items() if not k.startswith("fc.")):
        print("[INFO] lstm_waga_auto.pth nie używa ekstraktor_resnet18.pth — pomijam porównanie ze średnią z klatek.")
        return None
    fc = nn.Linear(stan["fc.weight"].shape[1], 1).to(device)
    fc.load_state_dict({"weight": stan["fc.weight"], "bias": stan["fc.bias"]})
    return fc.eval()


def zbierz_predykcje(folder_klasy, prawdziwa_etykieta_kod, model, fc_klatek, device):
    foldery_filmow = sorted(glob.glob(os.path.join(folder_klasy, "*")))
    y_true, y_score, y_klatki, nazwy = [], [], [], []
    kal = kalibracja_lstm()

    for f in foldery_filmow:
        tensor = przygotuj_tensor_wideo(f, max_klatek=LICZBA_KLATEK)
        if tensor is None:
            continue
        with torch.no_grad():
            cechy = model.wyodrebnij_cechy(tensor.to(device))  # [1, T, 512] — liczone raz dla obu wariantów
            # P(real) = sigmoid(logit / T) — wiarygodne prawdopodobieństwo (AUC bez zmian)
            pewnosc_real = torch.sigmoid(model.glowica(cechy) / kal["T"]).item()
            if fc_klatek is not None:
                y_klatki.append(torch.sigmoid(fc_klatek(cechy)).mean().item())

        decyzja = "REAL" if pewnosc_real > kal["prog"] else "FAKE"
        y_true.append(prawdziwa_etykieta_kod)
        y_score.append(pewnosc_real)
        nazwy.append(os.path.basename(f))
        print(f"Oceniam {os.path.basename(f)}: {pewnosc_real * 100:.1f}% REAL -> {decyzja}")

    return y_true, y_score, y_klatki, nazwy


def raport(tytul, y_true, y_score, nazwy, prog=0.5):
    y_pred = [1.0 if s > prog else 0.0 for s in y_score]
    print(f"\n{'=' * 50}\n📊 {tytul} (próg {prog:.3f})")
    for nazwa_klasy, kod in (("REAL", 1.0), ("FAKE", 0.0)):
        idx = [i for i, t in enumerate(y_true) if t == kod]
        if idx:
            traf = sum(1 for i in idx if y_pred[i] == kod)
            print(f"-> {nazwa_klasy}: {traf}/{len(idx)} ({traf / len(idx) * 100:.1f}%)")
    if len(set(y_true)) > 1:
        print(f"-> Balanced accuracy: {balanced_accuracy_score(y_true, y_pred):.3f}")
        print(f"-> ROC-AUC: {roc_auc_score(y_true, y_score):.3f}")
        print(f"-> Macierz pomyłek [FAKE, REAL]:\n{confusion_matrix(y_true, y_pred, labels=[0.0, 1.0])}")
    for zbior in ("celeb", "ffpp"):
        idx = [i for i, n in enumerate(nazwy) if n.startswith(zbior + "_")]
        yt = [y_true[i] for i in idx]
        if len(set(yt)) > 1:
            ys = [y_score[i] for i in idx]
            yp = [y_pred[i] for i in idx]
            print(f"-> [{zbior}] {len(idx)} filmów | balanced acc: {balanced_accuracy_score(yt, yp):.3f}"
                  f" | ROC-AUC: {roc_auc_score(yt, ys):.3f}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Ładowanie modelu na urządzenie: {device}")

    model = ModelSekwencyjny(wczytaj_ekstraktor=False).to(device)  # cały model (z ekstraktorem) jest w pliku wag
    try:
        model.load_state_dict(torch.load(SCIEZKA_MODELU, map_location=device, weights_only=True))
    except RuntimeError:
        raise SystemExit("[BŁĄD] lstm_waga_auto.pth nie pasuje do obecnej architektury. "
                         "Wytrenuj model ponownie: python lstm/trenuj_lstm.py")
    model.eval()
    fc_klatek = glowica_klatkowa(model, device)

    print("\n--- TESTOWANIE FILMÓW REAL (etykieta 1) ---")
    yt_r, ys_r, yk_r, nz_r = zbierz_predykcje(os.path.join(SCIEZKA_DATASETU, "test", "real"), 1.0,
                                              model, fc_klatek, device)

    print("\n--- TESTOWANIE FILMÓW FAKE (etykieta 0) ---")
    yt_f, ys_f, yk_f, nz_f = zbierz_predykcje(os.path.join(SCIEZKA_DATASETU, "test", "fake"), 0.0,
                                              model, fc_klatek, device)

    y_true, y_score, nazwy = yt_r + yt_f, ys_r + ys_f, nz_r + nz_f
    kal = kalibracja_lstm()
    raport("PODSUMOWANIE NA ZBIORZE TESTOWYM — LSTM", y_true, y_score, nazwy, prog=kal["prog"])
    if fc_klatek is not None:
        # Ten sam ekstraktor i te same klatki, ale bez LSTM: średnia z klatek.
        # Jeśli LSTM wypada lepiej, analiza sekwencji w czasie wnosi coś ponad pojedyncze klatki.
        raport("PORÓWNANIE — ŚREDNIA Z KLATEK (ten sam ekstraktor, bez LSTM)", y_true, yk_r + yk_f, nazwy,
               prog=kal["prog_srednia_klatek"])

    # Zapis predykcji per film (film, etykieta, P(REAL)) (wejście dla sędziego).
    with open(SCIEZKA_CSV, "w", newline="", encoding="utf-8") as plik:
        w = csv.writer(plik)
        # Te same kolumny co predykcje_rgb_test.csv modelu RGB -> łączenie po id_filmu.
        # Dodatkowa kolumna p_real_srednia_klatek tylko przy dotrenowanym ekstraktorze (porównanie).
        naglowek = ["id_filmu", "klasa", "p_real_lstm"] + (["p_real_srednia_klatek"] if fc_klatek is not None else [])
        w.writerow(naglowek)
        yk = yk_r + yk_f
        for i, (nazwa, t, sc) in enumerate(zip(nazwy, y_true, y_score)):
            wiersz = [nazwa, "real" if t == 1.0 else "fake", f"{sc:.6f}"]
            if fc_klatek is not None:
                wiersz.append(f"{yk[i]:.6f}")
            w.writerow(wiersz)
    print(f"Zapisano predykcje per film: {SCIEZKA_CSV}")
