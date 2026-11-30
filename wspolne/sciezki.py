import os

KATALOG_PROJEKTU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DANE_TWARZE = os.path.join(KATALOG_PROJEKTU, "dane_twarze")
TRAIN_DIR = os.path.join(DANE_TWARZE, "train")
VAL_DIR = os.path.join(DANE_TWARZE, "val")
TEST_DIR = os.path.join(DANE_TWARZE, "test")

# Wagi modeli klatkowych: modele_klatkowe/wagi/ (gdy nie ma folderu modele_klatkowe — wagi/ w katalogu głównym).
_klatkowe = os.path.join(KATALOG_PROJEKTU, "modele_klatkowe")
WAGI_KLATKOWE = os.path.join(_klatkowe if os.path.isdir(_klatkowe) else KATALOG_PROJEKTU, "wagi")
os.makedirs(WAGI_KLATKOWE, exist_ok=True)

WYNIKI = KATALOG_PROJEKTU

# Nazwy wag modeli klatkowych (zapisywane przez skrypty treningowe, czytane przy ocenie).
WAGA_RGB = os.path.join(WAGI_KLATKOWE, "rgb_effnet.pth")          # rgb/trenuj_rgb.py
WAGA_RGB_ROZMYCIE = os.path.join(WAGI_KLATKOWE, "rgb_effnet_rozmycie.pth")   # trenuj_rgb.py z ROZMYCIE=1 (osobny wariant)
WAGA_DCT = os.path.join(WAGI_KLATKOWE, "dct.pth")                 # dct/trenuj_dct.py

# Statystyki normalizacji DCT blokowego (63 średnie + 63 odchylenia), zapisywane przez
# dct/trenuj_dct.py obok wag i wczytywane przy ocenie — ta sama normalizacja
# w treningu i w ocenie. Przetwarzanie DCT: modele_klatkowe/dct/dct_blokowe.py.
WAGA_DCT_STATY = os.path.join(WAGI_KLATKOWE, "dct_statystyki.npz")    # dct/trenuj_dct.py
