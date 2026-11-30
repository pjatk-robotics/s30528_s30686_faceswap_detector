import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
import os
import sys
import csv
import json

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from kalibracja import najlepszy_prog
from trenuj_lstm import KATALOG_PROJEKTU

# Wersja sędziego: średnia (bez parametrów uczonych na walidacji) albo regresja logistyczna.
WERSJA = "srednia"          # "srednia" | "regresja" | None (= wybór walidacją krzyżową)
MIN_TRAFNOSC_FAKE = 0.97    # cel sędziego (min. odsetek wykrytych FAKE na walidacji); LSTM solo: kalibracja.py

# CLIP myli się inaczej niż pozostałe modele (korelacja ocen 0.60–0.65 wobec 0.79–0.83 między nimi)
# i podnosi AUC sędziego na DFD.
MODELE = ("lstm", "rgb", "dct", "clip")                # wejście sędziego
POROWNANIE = ("srednia_klatek",)                      # tylko do tabeli (LSTM bez analizy w czasie)
NAZWY = {"lstm": "LSTM (cały film)", "srednia_klatek": "  średnia z klatek (bez LSTM)",
         "rgb": "RGB EfficientNet", "dct": "DCT blokowe", "clip": "CLIP ViT-L/14",
         "srednia": "SĘDZIA A: średnia", "regresja": "SĘDZIA B: regresja logistyczna"}
SCIEZKA_JSON = os.path.join(KATALOG_PROJEKTU, "sedzia.json")
EPS = 1e-4


class Zbior:

    def __init__(self, zbior, filtr=None, plik=None):
        with open(plik or os.path.join(KATALOG_PROJEKTU, f"predykcje_tory_{zbior}.csv"), encoding="utf-8") as f:
            w = [r for r in csv.DictReader(f) if filtr is None or filtr(r["id_filmu"])]
        self.filmy = sorted({r["id_filmu"] for r in w})
        idx = {f: i for i, f in enumerate(self.filmy)}
        self.film_osoby = np.array([idx[r["id_filmu"]] for r in w])
        self.X = np.array([[float(r[f"p_real_{k}"]) for k in MODELE] for r in w])
        self.porownanie = {k: np.array([float(r[f"p_real_{k}"]) for r in w]) for k in POROWNANIE}
        etykiety = {r["id_filmu"]: int(r["klasa"] == "real") for r in w}
        self.y = np.array([etykiety[f] for f in self.filmy])
        self.liczba_osob = np.bincount(self.film_osoby, minlength=len(self.filmy))
        self.tory = [r["tor"] for r in w]

    def min_po_osobach(self, p_osob):
        wynik = np.ones(len(self.filmy))
        np.minimum.at(wynik, self.film_osoby, p_osob)
        return wynik


def logity(X):
    X = np.clip(X, EPS, 1 - EPS)
    return np.log(X / (1 - X))


def nowa_regresja():
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)


def ucz_regresje(z, maska_filmow):
    jedna = maska_filmow & (z.liczba_osob == 1)
    osoby = jedna[z.film_osoby]
    return nowa_regresja().fit(logity(z.X[osoby]), z.y[z.film_osoby[osoby]])


def grupy(filmy):
    with open(os.path.join(KATALOG_PROJEKTU, "podzial.csv"), encoding="utf-8") as f:
        g = {w["id_filmu"]: w["grupa"] for w in csv.DictReader(f)}
    return np.array([g.get(i, i) for i in filmy])


def oof_regresji(z):
    wynik = np.zeros(len(z.filmy))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, te in cv.split(np.zeros(len(z.filmy)), z.y, grupy(z.filmy)):
        maska = np.zeros(len(z.filmy), bool)
        maska[tr] = True
        reg = ucz_regresje(z, maska)
        p = z.min_po_osobach(reg.predict_proba(logity(z.X))[:, 1])
        wynik[te] = p[te]
    return wynik


def wyniki_filmow(z, regresja):
    p = {k: z.min_po_osobach(z.X[:, i]) for i, k in enumerate(MODELE)}
    p.update({k: z.min_po_osobach(v) for k, v in z.porownanie.items()})
    p["srednia"] = z.min_po_osobach(z.X.mean(1))
    p["regresja"] = z.min_po_osobach(regresja.predict_proba(logity(z.X))[:, 1])
    return p


def wiersz(nazwa, y, p, prog):
    return (f"  {nazwa:34s} AUC={roc_auc_score(y, p):.3f}  bal_acc={balanced_accuracy_score(y, p > prog):.3f}  "
            f"próg={prog:.3f}  FAKE trafne={np.mean(p[y == 0] <= prog):6.1%}  REAL trafne={np.mean(p[y == 1] > prog):6.1%}")


if __name__ == "__main__":
    val = Zbior("val")
    PLIKI = {"TEST": "test", "DFD (zewnętrzny)": "dfd", "DFDC (próbka, zewnętrzny)": "dfdc",
             "TEST Celeb-DF + FF++": "test", "DFD połowa testowa (aktorzy spoza treningu)": "dfd_test", "HiDF (zewnętrzny)": "hidf"}
    if any(i.startswith("dfd_") for i in Zbior("test").filmy):
        # Wariant z DFD w podzial.csv (podział po aktorach): DFD oceniany tylko na części testowej
        # (aktorzy spoza treningu) zamiast pełnego zestawu 726 filmów.
        zbiory = {"TEST Celeb-DF + FF++": Zbior("test", lambda i: not i.startswith("dfd_")),
                  "DFD połowa testowa (aktorzy spoza treningu)": Zbior("test", lambda i: i.startswith("dfd_"))}
    else:
        zbiory = {"TEST": Zbior("test"), "DFD (zewnętrzny)": Zbior("dfd")}
    if os.path.exists(os.path.join(KATALOG_PROJEKTU, "predykcje_tory_dfdc.csv")):
        zbiory["DFDC (próbka, zewnętrzny)"] = Zbior("dfdc")
    if os.path.exists(os.path.join(KATALOG_PROJEKTU, "predykcje_tory_hidf.csv")):
        zbiory["HiDF (zewnętrzny)"] = Zbior("hidf")
    for nazwa, z in [("walidacja", val)] + list(zbiory.items()):
        print(f"📦 {nazwa}: {len(z.filmy)} filmów (REAL {z.y.sum()}, FAKE {len(z.y) - z.y.sum()}), "
              f"osób: {len(z.X)}, filmy z >1 osobą: {(z.liczba_osob > 1).sum()}")

    oof = oof_regresji(val)
    auc_cv = {"srednia": roc_auc_score(val.y, val.min_po_osobach(val.X.mean(1))), "regresja": roc_auc_score(val.y, oof)}
    wybrana = WERSJA or max(auc_cv, key=auc_cv.get)
    print(f"\n🧪 Walidacja krzyżowa (AUC filmów): średnia = {auc_cv['srednia']:.4f}, regresja = {auc_cv['regresja']:.4f}"
          f" -> wybrana: {NAZWY[wybrana]}" + (" (ustawiona w WERSJA)" if WERSJA else ""))
    regresja = ucz_regresje(val, np.ones(len(val.filmy), bool))
    print(f"   wagi regresji (logity): {dict(zip(MODELE, regresja.coef_[0].round(3).tolist()))}, "
          f"wyraz wolny {regresja.intercept_[0]:.3f}")

    p_val = wyniki_filmow(val, regresja)
    p_val["regresja"] = oof
    progi = {k: najlepszy_prog(v, val.y, MIN_TRAFNOSC_FAKE) for k, v in p_val.items()}
    kolejnosc = ("lstm", "srednia_klatek", "rgb", "dct", "clip", "srednia", "regresja")

    cel = "wyważony" if MIN_TRAFNOSC_FAKE is None else f"min. {MIN_TRAFNOSC_FAKE:.0%} wykrytych FAKE na walidacji"
    for nazwa, z in [("WALIDACJA (dobór progów)", val)] + list(zbiory.items()):
        p = p_val if z is val else wyniki_filmow(z, regresja)
        print(f"\n{'=' * 104}\n📊 {nazwa} — {len(z.filmy)} filmów, film FAKE gdy choć jedna osoba FAKE, progi: {cel}")
        for k in kolejnosc:
            if k == "srednia":
                print("  " + "-" * 100)
            print(wiersz(NAZWY[k], z.y, p[k], progi[k]) + ("  <- wybrany" if k == wybrana else ""))
        if z is not val:
            wiele = z.liczba_osob > 1
            if wiele.any() and len(set(z.y[wiele])) > 1:
                print(f"  [filmy z >1 osobą: {wiele.sum()}] sędzia AUC={roc_auc_score(z.y[wiele], p[wybrana][wiele]):.3f}, "
                      f"FAKE trafne={np.mean(p[wybrana][wiele & (z.y == 0)] <= progi[wybrana]):.1%}, "
                      f"REAL trafne={np.mean(p[wybrana][wiele & (z.y == 1)] > progi[wybrana]):.1%}")
            plik = os.path.join(KATALOG_PROJEKTU, f"predykcje_sedzia_{PLIKI[nazwa]}.csv")
            with open(plik, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id_filmu", "klasa", "liczba_osob", "p_real_sedzia", "werdykt"] + [f"p_real_{k}" for k in MODELE])
                for i, idf in enumerate(z.filmy):
                    w.writerow([idf, "real" if z.y[i] else "fake", int(z.liczba_osob[i]), f"{p[wybrana][i]:.6f}",
                                "REAL" if p[wybrana][i] > progi[wybrana] else "FAKE"] + [f"{p[k][i]:.6f}" for k in MODELE])
    print("=" * 104)

    # Informacyjnie: kompromis FAKE/REAL wybranego sędziego dla innych celów (cel wybiera się na walidacji!)
    print(f"\nKompromis dla {NAZWY[wybrana]} przy innych celach wykrywania FAKE (próg zawsze z walidacji):")
    for c in (0.95, 0.97, 0.98):
        t = najlepszy_prog(p_val[wybrana], val.y, c)
        opis = " | ".join(f"{n.split(' ')[0]} FAKE/REAL {np.mean(pp[z.y == 0] <= t):.1%}/{np.mean(pp[z.y == 1] > t):.1%}"
                          for n, z in zbiory.items() for pp in [wyniki_filmow(z, regresja)[wybrana]])
        print(f"  cel {c:.0%} (próg {t:.3f}): {opis}")

    # Progi czułości dla analizuj_film.py / aplikacja.py (wszystkie dobrane na walidacji):
    # standardowa = cel MIN_TRAFNOSC_FAKE, wysoka = min. 99% wykrytych FAKE.
    progi_czulosci = {"standardowa": progi[wybrana],
                      "wysoka": najlepszy_prog(p_val[wybrana], val.y, 0.99)}
    print("Progi czułości (" + NAZWY[wybrana] + "): " + ", ".join(f"{k} {v:.3f}" for k, v in progi_czulosci.items()))

    with open(SCIEZKA_JSON, "w", encoding="utf-8") as f:
        from kalibracja import md5_pliku
        from trenuj_lstm import SCIEZKA_MODELU
        json.dump({"wybrana_wersja": wybrana, "auc_cv_walidacja": auc_cv, "prog": progi[wybrana],
                   "progi_czulosci": progi_czulosci,
                   "md5_lstm": md5_pliku(SCIEZKA_MODELU),
                   "min_trafnosc_fake": MIN_TRAFNOSC_FAKE, "progi_wszystkich": progi,
                   "agregacja_osob": "minimum P(real) po osobach (choć jedna FAKE -> film FAKE)",
                   "regresja": {"modele": list(MODELE), "wagi": regresja.coef_[0].tolist(),
                                "wyraz_wolny": float(regresja.intercept_[0]), "wejscie": "logit P(real) osoby"}},
                  f, indent=2, ensure_ascii=False)
    print(f"\nZapisano: {SCIEZKA_JSON}, " + ", ".join(f"predykcje_sedzia_{PLIKI[n]}.csv" for n in zbiory))
