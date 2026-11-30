import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
# Wycinanie twarzy WSZYSTKICH osób z całych filmów do oceny -> dane_wiele_twarzy/<zbior>/<klasa>/<id_filmu>/t<k>/.
# Uruchomienie: python sedzia/przygotuj_wiele_twarzy.py [--zbiory val,test,dfd] [--limit N]
import os
import sys
import csv
import json
import time
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from test_zewnetrzny import KATALOG_PROJEKTU, DFD_DOMYSLNY, wybierz_filmy  # ustawia sys.path  # noqa: E402

WYJSCIE = os.path.join(KATALOG_PROJEKTU, "dane_wiele_twarzy")
ZNACZNIK = ".gotowe"   # plik oznaczający wycięty film (pozwala przerwać i wznowić)
DFDC_DOMYSLNY = os.path.join(KATALOG_PROJEKTU, "DFDC", "train_sample_videos")
HIDF_DOMYSLNY = os.path.join(KATALOG_PROJEKTU, "HiDF")
# foldery zbiorów filmów w katalogu głównym
KATALOGI = {"celeb": os.path.join(KATALOG_PROJEKTU, "Celeb-DF-v2"),
            "ffpp": os.path.join(KATALOG_PROJEKTU, "FaceForensics++_C23"),
            "dfd": os.path.join(KATALOG_PROJEKTU, "archive (5)")}


# Lista filmów do wycięcia: [(ścieżka filmu, zbiór, klasa, id filmu)] dla wybranych zbiorów.
def lista_filmow(zbiory, dfd_dir):
    filmy = []
    with open(os.path.join(KATALOG_PROJEKTU, "podzial.csv"), encoding="utf-8") as f:
        for w in csv.DictReader(f):
            if w["faza"] in zbiory:   # val / test według podzial.csv
                filmy.append((os.path.join(KATALOGI[w["zbior"]], w["sciezka"]), w["faza"], w["klasa"], w["id_filmu"]))
    if "dfd" in zbiory:
        filmy += [(p, "dfd", k, i) for p, k, i in wybierz_filmy(dfd_dir)]   # 363 REAL + 363 FAKE
    if "dfdc" in zbiory:
        filmy += filmy_dfdc()
    if "hidf" in zbiory:
        filmy += filmy_hidf()
    return filmy


# Dodatkowy zbiór HiDF: pary Real-vid/<film>.mp4 i Fake-vid/<film>_<twarz>.mp4.
def filmy_hidf(folder=HIDF_DOMYSLNY):
    wynik = []
    for klasa, podkat in (("real", "Real-vid"), ("fake", "Fake-vid")):
        for nazwa in sorted(os.listdir(os.path.join(folder, podkat))):
            if nazwa.endswith(".mp4"):
                wynik.append((os.path.join(folder, podkat, nazwa), "hidf", klasa,
                              f"hidf_{klasa}_{os.path.splitext(nazwa)[0]}"))
    return wynik


# Dodatkowy zbiór: próbka DFDC, etykiety z metadata.json.
def filmy_dfdc(folder=DFDC_DOMYSLNY):
    with open(os.path.join(folder, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    wynik = []
    for nazwa, m in sorted(meta.items()):
        klasa = m["label"].lower()
        wynik.append((os.path.join(folder, nazwa), "dfdc", klasa, f"dfdc_{klasa}_{os.path.splitext(nazwa)[0]}"))
    return wynik


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zbiory", default="val,test,dfd")
    parser.add_argument("--dfd", default=DFD_DOMYSLNY)
    parser.add_argument("--limit", type=int, default=None, help="tylko N filmów (próba)")
    args = parser.parse_args()

    filmy = lista_filmow(set(args.zbiory.split(",")), args.dfd)
    if args.limit:
        filmy = filmy[:args.limit]
    # pomijamy filmy już wycięte (mają plik .gotowe)
    do_zrobienia = [f for f in filmy if not os.path.exists(os.path.join(WYJSCIE, f[1], f[2], f[3], ZNACZNIK))]
    print(f"✂️  Wiele twarzy: {len(do_zrobienia)} / {len(filmy)} filmów do wycięcia -> {WYJSCIE}")

    from wycinanie_twarzy import WycinaczTwarzy
    from wycinanie_wielu_twarzy import wytnij_wszystkie_twarze_z_filmu
    wycinacz = WycinaczTwarzy()
    start, puste, wiele = time.time(), [], 0
    for i, (sciezka, zbior, klasa, idf) in enumerate(do_zrobienia, 1):
        folder = os.path.join(WYJSCIE, zbior, klasa, idf)
        tory = wytnij_wszystkie_twarze_z_filmu(sciezka, folder, wycinacz)   # liczba klatek każdej osoby
        puste += [idf] if not tory else []
        wiele += len(tory) > 1
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, ZNACZNIK), "w", encoding="utf-8") as f:
            json.dump({"tory": tory}, f)
        if i % 50 == 0 or i == len(do_zrobienia):
            tempo = (time.time() - start) / i
            print(f"    {i}/{len(do_zrobienia)}  ({tempo:.1f} s/film, zostało ~{tempo * (len(do_zrobienia) - i) / 60:.0f} min)"
                  f" | filmy z >1 osobą: {wiele}")
    if puste:
        print(f"[UWAGA] {len(puste)} filmów bez twarzy, np. {puste[:5]}")
    print("✅ Gotowe.")
