import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
import os
import glob

import torch
from PIL import Image

from trenuj_lstm import buduj_transformacje, LICZBA_KLATEK


def przygotuj_tensor_wideo(folder_twarzy, max_klatek=LICZBA_KLATEK):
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
