import os
import glob

import torch
from torch.utils.data import Dataset
from PIL import Image

from train_lstm import (ModelSekwencyjny, znajdz_filmy, buduj_transformacje,
                        LICZBA_KLATEK, KATALOG_PROJEKTU, SCIEZKA_DATASETU)

CACHE_DIR = os.path.join(KATALOG_PROJEKTU, "cache_cech")


def sciezka_cache(cache_dir, faza, folder_filmu, kod):
    """Ścieżka pliku cache: cache_cech/<faza>/<KLASA>/<nazwa_filmu>.pt"""
    klasa = "REAL" if kod == 1.0 else "FAKE"
    nazwa = os.path.basename(os.path.normpath(folder_filmu))
    return os.path.join(cache_dir, faza, klasa, nazwa + ".pt")


def istnieje_cache(cache_dir, faza):
    """True, jeśli istnieje co najmniej jeden zapisany plik .pt dla danej fazy."""
    return len(glob.glob(os.path.join(cache_dir, faza, "*", "*.pt"))) > 0


def _wczytaj_klatki(folder_filmu, transformacja):
    """Wczytuje pierwsze LICZBA_KLATEK klatek filmu jako tensor [T, C, H, W]."""
    pliki_jpg = sorted(glob.glob(os.path.join(folder_filmu, "*.jpg")))[:LICZBA_KLATEK]
    tensory = [transformacja(Image.open(p).convert('RGB')) for p in pliki_jpg]
    return torch.stack(tensory)


@torch.no_grad()
def zbuduj_cache(sciezka_datasetu=SCIEZKA_DATASETU, faza="train",
                 cache_dir=CACHE_DIR, device=None, batch=16, nadpisz=False):
    """Liczy i zapisuje cechy ResNet [T, 512] (float16) dla każdego filmu danej fazy."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = ModelSekwencyjny().to(device)
    model.eval()
    transformacja = buduj_transformacje()

    pozycje = znajdz_filmy(sciezka_datasetu, faza=faza)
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
        bufor.append((_wczytaj_klatki(folder, transformacja), kod, wyj))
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
    def __init__(self, cache_dir=CACHE_DIR, faza="train", pozycje=None, sigma_szumu=0.0):
        self.sigma_szumu = sigma_szumu
        self.licznik_klas = {"REAL": 0, "FAKE": 0}

        if pozycje is not None:
            self.pozycje = list(pozycje)
        else:
            self.pozycje = []
            for nazwa, kod in [("REAL", 1.0), ("FAKE", 0.0)]:
                for p in sorted(glob.glob(os.path.join(cache_dir, faza, nazwa, "*.pt"))):
                    self.pozycje.append((p, kod))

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
    # Cache budujemy dla zbioru treningowego (to on jest przepuszczany przez sieć w każdej epoce).
    zbuduj_cache(faza="train", device=device)
