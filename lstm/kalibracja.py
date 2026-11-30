import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
import os
import json
import hashlib

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from trenuj_lstm import SCIEZKA_MODELU, WAGI_LSTM

SCIEZKA_KALIBRACJI = os.path.join(WAGI_LSTM, "lstm_kalibracja.json")

# Priorytet projektu: wykrywać fałszywki. Próg samego LSTM dobierany na walidacji tak, żeby model wykrywał
# CO NAJMNIEJ tyle fałszywek (FAKE recall), a przy tym jak najwięcej prawdziwych filmów było poprawnie REAL.
# Wyższy cel = więcej wykrytych fałszywek, ale więcej fałszywych alarmów na prawdziwych filmach.
# None = próg o najwyższej balanced accuracy (wyważony). Próg sędziego ustawia osobno sedzia/sedzia.py.
MIN_TRAFNOSC_FAKE = 0.95
DOMYSLNA = {"T": 1.0, "prog": 0.5, "prog_srednia_klatek": 0.5}


def md5_pliku(sciezka):
    h = hashlib.md5()
    with open(sciezka, "rb") as f:
        for kawalek in iter(lambda: f.read(1 << 20), b""):
            h.update(kawalek)
    return h.hexdigest()


def _nll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def dopasuj_temperature(logity, y):
    siatka = np.exp(np.linspace(np.log(0.05), np.log(50.0), 400))
    straty = [_nll(1 / (1 + np.exp(-logity / t)), y) for t in siatka]
    i = int(np.argmin(straty))
    drobna = np.linspace(siatka[max(i - 1, 0)], siatka[min(i + 1, len(siatka) - 1)], 200)
    straty = [_nll(1 / (1 + np.exp(-logity / t)), y) for t in drobna]
    return float(drobna[int(np.argmin(straty))])


def najlepszy_prog(p, y, min_fake=MIN_TRAFNOSC_FAKE):
    kandydaci = np.unique(np.concatenate([np.linspace(0.001, 0.999, 999), p]))
    if min_fake is None:
        wyniki = [(balanced_accuracy_score(y, p > t), -abs(t - 0.5), t) for t in kandydaci]
        return float(max(wyniki)[2])
    fake = p[y == 0]
    return float(min(t for t in kandydaci if np.mean(fake <= t) >= min_fake))


@torch.no_grad()
def skalibruj(model=None, device=None):
    from torch.utils.data import DataLoader
    from ekstrakcja_cech import DatasetCech, CACHE_DIR
    from trenuj_lstm import ModelSekwencyjny
    import masowy_test as mt

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model is None:
        model = ModelSekwencyjny(wczytaj_ekstraktor=False).to(device)
        model.load_state_dict(torch.load(SCIEZKA_MODELU, map_location=device, weights_only=True))
    model.eval()
    fc = mt.glowica_klatkowa(model, device)

    logity, srednie, y = [], [], []
    for cechy, etykiety in DataLoader(DatasetCech(CACHE_DIR, faza="val"), batch_size=128, shuffle=False):
        cechy = cechy.to(device)
        logity += model.glowica(cechy).flatten().cpu().tolist()
        if fc is not None:
            srednie += torch.sigmoid(fc(cechy)).mean(dim=1).flatten().cpu().tolist()
        y += etykiety.flatten().tolist()
    logity, y = np.array(logity), np.array(y)

    T = dopasuj_temperature(logity, y)
    p_przed = 1 / (1 + np.exp(-logity))
    p_po = 1 / (1 + np.exp(-logity / T))
    prog = najlepszy_prog(p_po, y)
    kal = {"T": T, "prog": prog, "min_trafnosc_fake": MIN_TRAFNOSC_FAKE, "md5_wag": md5_pliku(SCIEZKA_MODELU),
           "walidacja": {"filmy": int(len(y)), "auc": roc_auc_score(y, p_po),
                         "trafnosc_fake_po": float(np.mean(p_po[y == 0] <= prog)),
                         "trafnosc_real_po": float(np.mean(p_po[y == 1] > prog)),
                         "log_loss_przed": _nll(p_przed, y), "log_loss_po": _nll(p_po, y),
                         "bal_acc_prog_0.5_przed": balanced_accuracy_score(y, p_przed > 0.5),
                         "bal_acc_po": balanced_accuracy_score(y, p_po > prog),
                         "skrajne_przed": float(np.mean((p_przed < 0.01) | (p_przed > 0.99))),
                         "skrajne_po": float(np.mean((p_po < 0.01) | (p_po > 0.99)))}}
    if srednie:
        srednie = np.array(srednie)
        kal["prog_srednia_klatek"] = najlepszy_prog(srednie, y)
        kal["walidacja"]["bal_acc_srednia_klatek_po"] = balanced_accuracy_score(y, srednie > kal["prog_srednia_klatek"])
    else:
        kal["prog_srednia_klatek"] = 0.5

    with open(SCIEZKA_KALIBRACJI, "w", encoding="utf-8") as f:
        json.dump(kal, f, indent=2, ensure_ascii=False)
    w = kal["walidacja"]
    print(f"🎯 Kalibracja na walidacji ({w['filmy']} filmów): T = {T:.3f}, próg LSTM = {prog:.3f}, "
          f"próg średniej z klatek = {kal['prog_srednia_klatek']:.3f}")
    print(f"   log-loss {w['log_loss_przed']:.3f} -> {w['log_loss_po']:.3f} | odpowiedzi skrajne (<1%/>99%) "
          f"{w['skrajne_przed']:.0%} -> {w['skrajne_po']:.0%} | bal_acc (próg 0.5 -> dobrany) "
          f"{w['bal_acc_prog_0.5_przed']:.3f} -> {w['bal_acc_po']:.3f} | AUC {w['auc']:.3f} (bez zmian)")
    cel = "wyważony (max balanced accuracy)" if MIN_TRAFNOSC_FAKE is None else f"min. {MIN_TRAFNOSC_FAKE:.0%} wykrytych FAKE"
    print(f"   próg: {cel} -> na walidacji FAKE trafne {w['trafnosc_fake_po']:.1%}, REAL trafne {w['trafnosc_real_po']:.1%}")
    print(f"   zapisano: {SCIEZKA_KALIBRACJI}")
    return kal


def wczytaj():
    if not os.path.exists(SCIEZKA_KALIBRACJI):
        print("[UWAGA] Brak lstm_kalibracja.json — używam T=1 i progu 0.5. Uruchom: python lstm/kalibracja.py")
        return dict(DOMYSLNA)
    with open(SCIEZKA_KALIBRACJI, encoding="utf-8") as f:
        kal = json.load(f)
    if kal.get("md5_wag") != md5_pliku(SCIEZKA_MODELU):
        print("[UWAGA] lstm_kalibracja.json dotyczy innych wag niż obecny lstm_waga_auto.pth — używam T=1 "
              "i progu 0.5. Uruchom ponownie: python lstm/kalibracja.py")
        return dict(DOMYSLNA)
    return kal


if __name__ == "__main__":
    skalibruj()
