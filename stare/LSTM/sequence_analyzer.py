import os
import glob

import torch
from PIL import Image

from train_lstm import buduj_transformacje, LICZBA_KLATEK


def przygotuj_tensor_wideo(folder_twarzy, max_klatek=LICZBA_KLATEK):
    """
    Wczytuje posortowane chronologicznie klatki twarzy z folderu i składa je
    w tensor [1, T, C, H, W] gotowy dla modelu sekwencyjnego.

    Jeśli klatek jest mniej niż max_klatek, krótka sekwencja jest DOPEŁNIANA
    powtórzeniem ostatniej klatki (zamiast całkowitego odrzucenia wideo).
    Zwraca None tylko wtedy, gdy nie ma żadnej klatki.
    """
    pliki = sorted(glob.glob(os.path.join(folder_twarzy, "*.jpg")))
    if not pliki:
        print(f"[BŁĄD] Brak klatek .jpg w folderze: {folder_twarzy}")
        return None

    pliki = pliki[:max_klatek]
    transformacja = buduj_transformacje()
    tensory = [transformacja(Image.open(p).convert('RGB')) for p in pliki]

    # Dopełnienie krótkiej sekwencji powtórzeniem ostatniej klatki.
    if len(tensory) < max_klatek:
        brakujace = max_klatek - len(tensory)
        print(f"[INFO] Znaleziono {len(tensory)} klatek — dopełniam do {max_klatek}.")
        tensory += [tensory[-1]] * brakujace

    wideo_tensor = torch.stack(tensory).unsqueeze(0)  # [1, T, C, H, W]
    return wideo_tensor
