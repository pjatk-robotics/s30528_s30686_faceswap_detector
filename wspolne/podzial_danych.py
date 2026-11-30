import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

ZIARNO = 42

# Domyślne ścieżki liczone od położenia skryptu (projekt/wspolne/ -> projekt/), więc przycisk Run
# w PyCharm działa bez parametrów i bez ustawiania Working directory.
KATALOG_PROJEKTU = Path(__file__).resolve().parent.parent
DOMYSLNY_CELEB = KATALOG_PROJEKTU / "Celeb-DF-v2"
DOMYSLNY_FFPP = KATALOG_PROJEKTU / "FaceForensics++_C23"
DOMYSLNY_PODZIAL = KATALOG_PROJEKTU / "podzial.csv"
CELEB_VAL = 0.15
FFPP_VAL = 0.14     # jak oficjalny podział FF++ 720/140/140
FFPP_TEST = 0.14

ROZSZERZENIA_WIDEO = (".mp4", ".avi", ".mov", ".mkv")
ROZSZERZENIA_OBRAZOW = (".jpg", ".jpeg", ".png")

CELEB_METODY = {"Celeb-real": "real", "YouTube-real": "real", "Celeb-synthesis": "fake"}
FFPP_FAKE = ("Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures", "DeepFakeDetection")
# Oryginały: układ z Kaggle ("original", "DeepFakeDetection_original") albo oficjalny
# ("original_sequences/youtube", "original_sequences/actors").
FFPP_REAL = {"original": "original", "youtube": "original",
             "actors": "DeepFakeDetection_original",
             "DeepFakeDetection_original": "DeepFakeDetection_original"}

KOLUMNY = ["id_filmu", "zbior", "metoda", "klasa", "grupa", "faza", "sciezka"]


# ---------------------------------------------------------------------------
# Losowanie deterministyczne
# ---------------------------------------------------------------------------
def _los(klucz):
    h = hashlib.md5(f"{ZIARNO}:{klucz}".encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0x100000000


def _faza(klucz, frac_val, frac_test):
    r = _los(klucz)
    if r < frac_test:
        return "test"
    return "val" if r < frac_test + frac_val else "train"


# ---------------------------------------------------------------------------
# Celeb-DF-v2
# ---------------------------------------------------------------------------
def _grupa_celeb(stem):
    m = re.match(r"^(id\d+)_", stem)
    return f"celeb_{m.group(1)}" if m else f"celeb_yt_{stem}"


def _scena_celeb(stem):
    m = re.match(r"^(id\d+)_(?:id\d+_)?(\d+)$", stem)
    return m.groups() if m else None


def wiersze_celeb(katalog, czysty_test=False):
    katalog = Path(katalog)
    lista = katalog / "List_of_testing_videos.txt"
    if not lista.exists():
        raise FileNotFoundError(f"Brak oficjalnej listy testowej: {lista}")
    testowe = set()
    for linia in lista.read_text(encoding="utf-8").splitlines():
        czesci = linia.split()
        if len(czesci) >= 2:
            testowe.add(czesci[1].replace("\\", "/"))

    wiersze = []
    for metoda, klasa in CELEB_METODY.items():
        folder = katalog / metoda
        if not folder.is_dir():
            print(f"[UWAGA] Brak folderu {folder}")
            continue
        for plik in sorted(folder.iterdir()):
            if plik.suffix.lower() not in ROZSZERZENIA_WIDEO:
                continue
            wzgl = f"{metoda}/{plik.name}"
            grupa = _grupa_celeb(plik.stem)
            faza = "test" if wzgl in testowe else _faza(grupa, CELEB_VAL, 0.0)
            wiersze.append(dict(id_filmu=f"celeb_{metoda}_{plik.stem}", zbior="celeb",
                                metoda=metoda, klasa=klasa, grupa=grupa, faza=faza, sciezka=wzgl))
    if czysty_test:
        sceny_testu = {_scena_celeb(Path(w["sciezka"]).stem) for w in wiersze if w["faza"] == "test"}
        sceny_testu.discard(None)
        for w in wiersze:
            if w["faza"] != "test" and _scena_celeb(Path(w["sciezka"]).stem) in sceny_testu:
                w["faza"] = "wykluczony"

    brak = testowe - {w["sciezka"] for w in wiersze}
    if brak:
        print(f"[UWAGA] {len(brak)} filmów z listy testowej nie ma na dysku, np. {sorted(brak)[:3]}")
    return wiersze


# ---------------------------------------------------------------------------
# FaceForensics++
# ---------------------------------------------------------------------------
def _metoda_ffpp(sciezka_wzgl):
    czesci = Path(sciezka_wzgl).parts
    for c in czesci:
        if c in FFPP_FAKE:
            return c, "fake"
    for c in czesci:
        if c in FFPP_REAL:
            return FFPP_REAL[c], "real"
    return None, None


class _Grupy:

    def __init__(self):
        self.rodzic = {}

    def znajdz(self, a):
        self.rodzic.setdefault(a, a)
        while self.rodzic[a] != a:
            self.rodzic[a] = self.rodzic[self.rodzic[a]]
            a = self.rodzic[a]
        return a

    def polacz(self, a, b):
        ra, rb = sorted((self.znajdz(a), self.znajdz(b)))
        if ra != rb:
            self.rodzic[rb] = ra


def _oficjalny_podzial_ffpp(katalog_json):
    faza_id = {}
    for faza in ("train", "val", "test"):
        for para in json.loads(Path(katalog_json, f"{faza}.json").read_text(encoding="utf-8")):
            for i in para:
                faza_id[str(i)] = faza
    return faza_id


def wiersze_ffpp(katalog, katalog_json=None):
    katalog = Path(katalog)
    pliki = sorted(p for p in katalog.rglob("*") if p.suffix.lower() in ROZSZERZENIA_WIDEO)
    filmy = []
    for p in pliki:
        wzgl = p.relative_to(katalog).as_posix()
        if "masks" in Path(wzgl).parts:  # oficjalny układ ma też filmy masek — to nie są dane
            continue
        metoda, klasa = _metoda_ffpp(wzgl)
        if metoda is None:
            print(f"[UWAGA] Pomijam (nieznany folder FF++): {wzgl}")
            continue
        filmy.append((p.stem, wzgl, metoda, klasa))

    grupy = _Grupy()
    for stem, _, metoda, _ in filmy:
        m = re.match(r"^(\d+)_(\d+)$", stem)
        if m:
            grupy.polacz(m.group(1), m.group(2))

    faza_oficjalna = _oficjalny_podzial_ffpp(katalog_json) if katalog_json else None

    wiersze = []
    for stem, wzgl, metoda, klasa in filmy:
        m_dfd = re.match(r"^(\d+)_", stem) if metoda.startswith("DeepFakeDetection") else None
        if m_dfd:
            grupa = f"ffpp_dfd{m_dfd.group(1)}"
            faza = _faza(grupa, FFPP_VAL, FFPP_TEST)
        else:
            id_glowne = re.match(r"^(\d+)", stem)
            id_glowne = id_glowne.group(1) if id_glowne else stem
            grupa = f"ffpp_{grupy.znajdz(id_glowne)}"
            if faza_oficjalna and id_glowne in faza_oficjalna:
                faza = faza_oficjalna[id_glowne]
            else:
                faza = _faza(grupa, FFPP_VAL, FFPP_TEST)
        wiersze.append(dict(id_filmu=f"ffpp_{metoda}_{stem}", zbior="ffpp", metoda=metoda,
                            klasa=klasa, grupa=grupa, faza=faza, sciezka=wzgl))
    return wiersze


# ---------------------------------------------------------------------------
# Plik podziału
# ---------------------------------------------------------------------------
def zapisz_podzial(wiersze, sciezka_csv):
    ids = [w["id_filmu"] for w in wiersze]
    if len(ids) != len(set(ids)):
        raise ValueError("Zduplikowane id_filmu — sprawdź strukturę katalogów.")
    # Kontrola wycieku: każda grupa w dokładnie jednej fazie.
    fazy_grupy = {}
    for w in wiersze:
        fazy_grupy.setdefault(w["grupa"], set()).add(w["faza"])
    wyciek = [g for g, f in fazy_grupy.items() if len(f) > 1 and not g.startswith("celeb_")]
    if wyciek:
        print(f"[UWAGA] Grupy FF++ w kilku fazach (oficjalny podział?): {wyciek[:5]}")
    with open(sciezka_csv, "w", newline="", encoding="utf-8") as f:
        zapis = csv.DictWriter(f, fieldnames=KOLUMNY)
        zapis.writeheader()
        zapis.writerows(sorted(wiersze, key=lambda w: w["id_filmu"]))


def wczytaj_podzial(sciezka_csv):
    with open(sciezka_csv, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def podsumuj(wiersze):
    licz = {}
    for w in wiersze:
        k = (w["zbior"], w["faza"], w["klasa"])
        licz[k] = licz.get(k, 0) + 1
    print(f"{'zbiór':6s} {'faza':6s} {'real':>6s} {'fake':>6s}")
    for zbior in ("celeb", "ffpp"):
        for faza in ("train", "val", "test", "wykluczony"):
            r, f = licz.get((zbior, faza, "real"), 0), licz.get((zbior, faza, "fake"), 0)
            if r or f:
                print(f"{zbior:6s} {faza:6s} {r:6d} {f:6d}")


# ---------------------------------------------------------------------------
# Pomocnicze dla skryptów treningowych (układ: <faza>/<klasa>/<id_filmu>/face_XXXX.jpg)
# ---------------------------------------------------------------------------
def lista_obrazow(folder):
    wynik = []
    for korzen, _, pliki in os.walk(folder):
        for p in pliki:
            if p.lower().endswith(ROZSZERZENIA_OBRAZOW):
                wynik.append(os.path.join(korzen, p))
    return sorted(wynik)


def film_ze_sciezki_klatki(sciezka):
    return os.path.basename(os.path.dirname(os.path.abspath(sciezka)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wspólny podział Celeb-DF-v2 + FF++ na train/val/test.")
    parser.add_argument("--celeb", default=str(DOMYSLNY_CELEB) if DOMYSLNY_CELEB.is_dir() else None,
                        help=f"Katalog Celeb-DF-v2 (domyślnie {DOMYSLNY_CELEB}, jeśli istnieje)")
    parser.add_argument("--ffpp", default=str(DOMYSLNY_FFPP) if DOMYSLNY_FFPP.is_dir() else None,
                        help=f"Katalog FaceForensics++ (domyślnie {DOMYSLNY_FFPP}, jeśli istnieje)")
    parser.add_argument("--ffpp-oficjalny-podzial", help="Katalog z train.json/val.json/test.json FF++")
    parser.add_argument("--celeb-czysty-test", action=argparse.BooleanOptionalAction, default=True,
                        help="Wyklucz z train/val filmy z tych samych scen co test Celeb-DF (patrz wiersze_celeb)")
    parser.add_argument("--wyjscie", default=str(DOMYSLNY_PODZIAL))
    args = parser.parse_args()

    if not args.celeb and not args.ffpp:
        parser.error("Podaj co najmniej --celeb albo --ffpp.")

    print(f"Celeb-DF: {args.celeb or '-'}")
    print(f"FF++:     {args.ffpp or '-'}")
    print(f"Czysty test Celeb-DF: {'TAK' if args.celeb_czysty_test else 'NIE'} "
          f"(wyłączenie: --no-celeb-czysty-test)")
    print()
    wiersze = []
    if args.celeb:
        wiersze += wiersze_celeb(args.celeb, czysty_test=args.celeb_czysty_test)
    if args.ffpp:
        wiersze += wiersze_ffpp(args.ffpp, args.ffpp_oficjalny_podzial)

    zapisz_podzial(wiersze, args.wyjscie)
    podsumuj(wiersze)
    print(f"\nZapisano {len(wiersze)} filmów do {args.wyjscie}")
