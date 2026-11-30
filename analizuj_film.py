import os
import sys

KORZEN = os.path.dirname(os.path.abspath(__file__))
for _d in ("wspolne", "lstm", "clip", "sedzia", os.path.join("modele_klatkowe", "dct")):
    if os.path.join(KORZEN, _d) not in sys.path:
        sys.path.insert(0, os.path.join(KORZEN, _d))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import glob  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402

# Czułość = próg sędziego dobrany na walidacji (sedzia/sedzia.py) według innego celu:
#   standardowa  — co najmniej 97% wykrytych FAKE na walidacji (próg użyty w pracy)
#   wysoka       — co najmniej 99% wykrytych FAKE na walidacji: więcej wykrytych FAKE (także nowszych metod),
#                  kosztem większej liczby fałszywych alarmów na prawdziwych filmach
CZULOSCI = ("standardowa", "wysoka")
# Progi dla dołączonych wag. Po ponownym treningu modeli należy uruchomić sedzia/sedzia.py — wtedy progi
# są czytane z sedzia.json ("progi_czulosci").
PROGI_DOMYSLNE = {"standardowa": 0.521, "wysoka": 0.707}
NAZWY = {"lstm": "LSTM", "rgb": "RGB", "dct": "DCT", "clip": "CLIP"}


class KlatkiRGB(Dataset):

    def __init__(self, sciezki):
        from torchvision import transforms
        self.samples = [(s, 0) for s in sciezki]
        self.tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                      transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.tf(Image.open(self.samples[i][0]).convert("RGB")), 0


def wylacz_procesy_pomocnicze():
    import model_clip
    import test_zewnetrzny
    test_zewnetrzny.LICZBA_WATKOW = 0
    model_clip.LICZBA_WATKOW = 0


def progi_sedziego():
    plik = os.path.join(KORZEN, "sedzia.json")
    if os.path.exists(plik):
        with open(plik, encoding="utf-8") as f:
            s = json.load(f)
        if s.get("wybrana_wersja") == "srednia" and "progi_czulosci" in s:
            return s["progi_czulosci"], "sedzia.json"
    return dict(PROGI_DOMYSLNE), "walidacja dołączonych wag"


def prog_sedziego(czulosc="standardowa"):
    progi, zrodlo = progi_sedziego()
    return progi[czulosc], zrodlo


def ocen_lstm(tory, device):
    from trenuj_lstm import ModelSekwencyjny, SCIEZKA_MODELU, buduj_transformacje
    from ocen_filmy import ocen_lstm_toru
    import masowy_test as mt
    model = ModelSekwencyjny(wczytaj_ekstraktor=False).to(device)
    model.load_state_dict(torch.load(SCIEZKA_MODELU, map_location=device, weights_only=True))
    model.eval()
    with contextlib.redirect_stdout(io.StringIO()):     # komunikat o progu samego LSTM — tu nieużywany
        T = mt.kalibracja_lstm()["T"]
    tf = buduj_transformacje()
    return {t: ocen_lstm_toru(model, None, T, tf, pliki, device)[0] for t, pliki in tory.items()}


def ocen_rgb_dct(folder, device):
    import sciezki
    import dct_blokowe
    import trenuj_dct
    from torchvision import models
    from test_zewnetrzny import przewiduj_klatki, klucz_toru
    pliki = sorted(glob.glob(os.path.join(folder, "fake", "film", "t*", "*.jpg")))
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    m.load_state_dict(torch.load(sciezki.WAGA_RGB, map_location=device)["model_state_dict"])
    rgb = przewiduj_klatki(m.to(device).eval(), KlatkiRGB(pliki), device, klucz=klucz_toru)
    sr, od = dct_blokowe.wczytaj_statystyki(sciezki.WAGA_DCT_STATY)
    m = dct_blokowe.SiecDCTBlokowa()
    m.load_state_dict(torch.load(sciezki.WAGA_DCT, map_location=device))
    dct = przewiduj_klatki(m.to(device).eval(), trenuj_dct.DCTDataset(folder, sr, od, train=False), device,
                           klucz=klucz_toru)
    return {t: rgb[("film", t)] for _, t in rgb}, {t: dct[("film", t)] for _, t in dct}


def ocen_clip(tory):
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    import logging   # ostrzeżenie torch na Windows przy imporcie transformers — bez znaczenia dla wyniku
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    from model_clip import p_real_klatek
    wszystkie = [p for pliki in tory.values() for p in pliki]
    p = p_real_klatek(wszystkie)
    wynik, i = {}, 0
    for t, pliki in tory.items():
        wynik[t] = float(np.mean(p[i:i + len(pliki)]))
        i += len(pliki)
    return wynik


def analizuj(sciezka_filmu, folder_twarzy=None, postep=None, czulosc="standardowa"):
    from wycinanie_twarzy import WycinaczTwarzy
    from wycinanie_wielu_twarzy import wytnij_wszystkie_twarze_z_filmu
    from sedzia import MODELE
    if not os.path.isfile(sciezka_filmu):
        print(f"[BŁĄD] Nie ma pliku: {sciezka_filmu}")
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tymczasowy = folder_twarzy is None
    folder = tempfile.mkdtemp(prefix="twarze_") if tymczasowy else os.path.abspath(folder_twarzy)
    # układ <folder>/fake/film/t<k>/ — taki sam jak w dane_wiele_twarzy (klasa nie ma znaczenia dla oceny)
    folder_filmu = os.path.join(folder, "fake", "film")
    if os.path.exists(folder_filmu):
        shutil.rmtree(folder_filmu)
    start = time.time()

    def krok(nr, opis):
        print(f"[{nr}/3] {opis}...")
        if postep:
            postep(nr, opis)

    try:
        print(f"🎬 Film: {sciezka_filmu}  (urządzenie: {device})")
        krok(1, "Wycinanie twarzy wszystkich osób")
        dlugosci = wytnij_wszystkie_twarze_z_filmu(sciezka_filmu, folder_filmu, WycinaczTwarzy(device))
        if not dlugosci:
            print("[BŁĄD] Nie wykryto żadnej twarzy — nie można wydać werdyktu.")
            return None
        tory = {f"t{k}": sorted(glob.glob(os.path.join(folder_filmu, f"t{k}", "*.jpg"))) for k in range(len(dlugosci))}
        print(f"      osób: {len(tory)} (klatek z twarzą: {[len(v) for v in tory.values()]})")

        krok(2, "Ocena modelami LSTM, RGB, DCT, CLIP")
        p = {"lstm": ocen_lstm(tory, device)}
        p["rgb"], p["dct"] = ocen_rgb_dct(folder, device)
        p["clip"] = ocen_clip(tory)

        krok(3, "Sędzia")
        progi, zrodlo = progi_sedziego()
        prog = progi[czulosc]
        sedzia = {t: float(np.mean([p[m][t] for m in MODELE])) for t in tory}
        film = min(sedzia.values())

        print(f"\n{'=' * 78}\n📊 WYNIK (P(real) w %; sędzia = średnia {len(MODELE)} modeli, czułość {czulosc}: "
              f"próg {prog * 100:.1f}% — {zrodlo})")
        print(f"  {'osoba':8s} {'klatek':>6s} " + " ".join(f"{NAZWY[m]:>6s}" for m in MODELE) + f" {'SĘDZIA':>7s}  werdykt")
        for k, t in enumerate(tory):
            print(f"  {k + 1:<8d} {len(tory[t]):6d} " + " ".join(f"{p[m][t] * 100:6.1f}" for m in MODELE)
                  + f" {sedzia[t] * 100:7.1f}  {'REAL' if sedzia[t] > prog else 'FAKE'}")
        print(f"\n  Film (najmniej wiarygodna osoba): {film * 100:.1f}% REAL")
        print("  💡 WERDYKT: " + ("FILM PRAWDZIWY (REAL) ✅" if film > prog else
                                  "MANIPULACJA DEEPFAKE (FAKE) ❌ — co najmniej jedna osoba oceniona jako FAKE"))
        print(f"{'=' * 78}\n  czas analizy: {time.time() - start:.0f} s")
        return {"p_real_filmu": film, "prog": prog, "czulosc": czulosc, "progi": progi, "zrodlo_progu": zrodlo,
                "czas_s": time.time() - start,
                "modele": list(MODELE), "folder_twarzy": None if tymczasowy else folder_filmu,
                "osoby": {t: {**{m: p[m][t] for m in MODELE}, "sedzia": sedzia[t], "klatki": len(tory[t])}
                          for t in tory}}
    finally:
        if tymczasowy:
            shutil.rmtree(folder, ignore_errors=True)
        else:
            print(f"  wycięte twarze: {folder_filmu}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Analiza pojedynczego filmu: wszystkie osoby, 4 modele, sędzia.")
    ap.add_argument("film", help="ścieżka do pliku wideo (np. .mp4)")
    ap.add_argument("--zachowaj-twarze", metavar="FOLDER", default=None,
                    help="zapisz wycięte twarze w podanym folderze (domyślnie folder tymczasowy, usuwany po analizie)")
    ap.add_argument("--czulosc", choices=CZULOSCI, default="standardowa",
                    help="standardowa: próg z pracy; wysoka: więcej wykrytych FAKE kosztem fałszywych alarmów")
    a = ap.parse_args()
    sys.exit(0 if analizuj(a.film, a.zachowaj_twarze, czulosc=a.czulosc) else 1)
