import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
import os
import glob

import torch
from torch.utils.data import Dataset

from trenuj_lstm import (ModelSekwencyjny, znajdz_filmy, opis_ekstraktora, polowa_treningowa,
                        LICZBA_KLATEK, KATALOG_PROJEKTU, SCIEZKA_DATASETU)

# Cache cech dla zbioru dane_twarze/, osobny podfolder dla każdego wariantu: <ekstraktor>_T<liczba klatek>,
# np. cache_dane_twarze/imagenet_T32 albo cache_dane_twarze/dotrenowany_1a2b3c4d_T32.
# Zmiana liczby klatek albo ekstraktora sama tworzy nowy cache — nie trzeba niczego kasować ręcznie.
CACHE_DIR = os.path.join(KATALOG_PROJEKTU, "cache_dane_twarze", f"{opis_ekstraktora()}_T{LICZBA_KLATEK}")


def sciezka_cache(cache_dir, faza, folder_filmu, kod):
    klasa = "real" if kod == 1.0 else "fake"
    nazwa = os.path.basename(os.path.normpath(folder_filmu))
    return os.path.join(cache_dir, faza, klasa, nazwa + ".pt")


def istnieje_cache(cache_dir, faza):
    return len(glob.glob(os.path.join(cache_dir, faza, "*", "*.pt"))) > 0


def _wczytaj_klatki(folder_filmu):
    from analiza_sekwencji import przygotuj_tensor_wideo
    return przygotuj_tensor_wideo(folder_filmu, max_klatek=LICZBA_KLATEK)[0]


@torch.no_grad()
def zbuduj_cache(sciezka_datasetu=SCIEZKA_DATASETU, faza="train",
                 cache_dir=CACHE_DIR, device=None, batch=16, nadpisz=False, polowa=None):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = ModelSekwencyjny().to(device)
    model.eval()

    pozycje = znajdz_filmy(sciezka_datasetu, faza=faza)
    if polowa is not None:
        pozycje = [(f, k) for f, k in pozycje if polowa_treningowa(os.path.basename(os.path.normpath(f))) == polowa]
        print(f"✂️  [{faza}] podział grup: tylko połowa {polowa} -> {len(pozycje)} filmów")
    do_zrobienia = []
    for folder, kod in pozycje:
        wyj = sciezka_cache(cache_dir, faza, folder, kod)
        if nadpisz or not os.path.exists(wyj):
            do_zrobienia.append((folder, kod, wyj))

    print(f"🧮 [{faza}] Do ekstrakcji: {len(do_zrobienia)} / {len(pozycje)} "
          f"(reszta jest już w cache).")

    def zapisz_partie(partia):
        if not partia:
            return
        piksele = torch.stack([p[0] for p in partia]).to(device)  # [N, T, C, H, W]
        cechy = model.wyodrebnij_cechy(piksele).cpu().half()      # [N, T, 512]
        for i, (_, _, wyj) in enumerate(partia):
            os.makedirs(os.path.dirname(wyj), exist_ok=True)
            torch.save(cechy[i].clone(), wyj)

    bufor = []
    zrobione = 0
    for folder, kod, wyj in do_zrobienia:
        bufor.append((_wczytaj_klatki(folder), kod, wyj))
        if len(bufor) >= batch:
            zapisz_partie(bufor)
            zrobione += len(bufor)
            bufor = []
            print(f"    ...{zrobione}/{len(do_zrobienia)}")
    zapisz_partie(bufor)
    zrobione += len(bufor)

    print(f"✅ [{faza}] Cache gotowy: zapisano {zrobione} nowych plików w '{cache_dir}/{faza}'.")


# =========================================================
# DATASET CZYTAJĄCY GOTOWE CECHY Z CACHE (używany w treningu)
# =========================================================
class DatasetCech(Dataset):
    def __init__(self, cache_dir=CACHE_DIR, faza="train", pozycje=None, sigma_szumu=0.0, polowa=None):
        self.sigma_szumu = sigma_szumu
        self.licznik_klas = {"REAL": 0, "FAKE": 0}

        if pozycje is not None:
            self.pozycje = list(pozycje)
        else:
            self.pozycje = []
            for nazwa, kod in [("real", 1.0), ("fake", 0.0)]:
                for p in sorted(glob.glob(os.path.join(cache_dir, faza, nazwa, "*.pt"))):
                    self.pozycje.append((p, kod))
        # tylko filmy z danej połowy zbioru treningowego (nazwa pliku = <id_filmu>.pt)
        if polowa is not None:
            self.pozycje = [(p, k) for p, k in self.pozycje
                            if polowa_treningowa(os.path.splitext(os.path.basename(p))[0]) == polowa]

        for _, kod in self.pozycje:
            self.licznik_klas["REAL" if kod == 1.0 else "FAKE"] += 1

        print(f"📦 [CACHE] REAL = {self.licznik_klas['REAL']}, "
              f"FAKE = {self.licznik_klas['FAKE']} (Łącznie: {len(self.pozycje)} wideo)")

    def __len__(self):
        return len(self.pozycje)

    def __getitem__(self, idx):
        sciezka, etykieta = self.pozycje[idx]
        cechy = torch.load(sciezka).float()  # [T, 512]
        if self.sigma_szumu > 0:
            cechy = cechy + torch.randn_like(cechy) * self.sigma_szumu
        return cechy, torch.tensor([etykieta]).float()


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Ekstrakcja cech. Urządzenie: {device}")
    if device.type == "cpu":
        print("⚠️  Brak GPU — ekstrakcja na CPU potrwa, ale to jednorazowy koszt.")
    # Cache dla train i val (oba są używane w każdej epoce treningu).
    for faza in ("train", "val"):
        zbuduj_cache(faza=faza, device=device)
