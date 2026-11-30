import os
import random

import numpy as np
import cv2
import torch
import torch.nn as nn

ROZMIAR = 224                     # bok wyciętej twarzy
BLOK = 8                          # bok bloku DCT (jak w JPEG)
SIATKA = ROZMIAR // BLOK          # 28 bloków na bok
KANALY = BLOK * BLOK - 1          # 63 częstotliwości (bez składowej stałej)
EPS = 1e-3                        # ~1/4 kroku jasności (1/255): tłumi szum zaokrągleń pikseli w logarytmie

# Ortonormalna macierz DCT-II 8x8 (ta sama definicja co cv2.dct): C[k, n] = a_k * cos(pi * (2n + 1) * k / 16)
_n = np.arange(BLOK)
_C = np.cos(np.pi * (2 * _n[None, :] + 1) * _n[:, None] / (2 * BLOK))
_C[0] *= np.sqrt(1 / BLOK)
_C[1:] *= np.sqrt(2 / BLOK)
_C = _C.astype(np.float32)


def dct_blokowe_log(img_gray):
    if img_gray.shape != (ROZMIAR, ROZMIAR):
        img_gray = cv2.resize(img_gray, (ROZMIAR, ROZMIAR))
    x = np.float32(img_gray) / 255.0
    bloki = x.reshape(SIATKA, BLOK, SIATKA, BLOK).transpose(0, 2, 1, 3)   # [28, 28, 8, 8]
    wsp = _C @ bloki @ _C.T                                              # DCT każdego bloku
    wsp = wsp.reshape(SIATKA, SIATKA, BLOK * BLOK).transpose(2, 0, 1)    # [64, 28, 28]
    return np.log(np.abs(wsp[1:]) + EPS)                                  # [63, 28, 28]


def normalizuj(dct_log, srednia, odchylenie):
    return ((dct_log - srednia[:, None, None]) / (odchylenie[:, None, None] + 1e-6)).astype(np.float32)


def przygotuj(img_gray, srednia, odchylenie):
    return normalizuj(dct_blokowe_log(img_gray), srednia, odchylenie)


def _lista_obrazow(folder):
    return sorted(os.path.join(k, p) for k, _, pliki in os.walk(folder)
                  for p in pliki if p.lower().endswith(('.png', '.jpg', '.jpeg')))


def policz_statystyki(folder_train, liczba_probek=2000):
    pliki = []
    for klasa in ("fake", "real"):
        sciezka = os.path.join(folder_train, klasa)
        if os.path.isdir(sciezka):
            pliki += _lista_obrazow(sciezka)
    if not pliki:
        raise ValueError(f"Brak klatek w {folder_train}")
    probka = random.Random(42).sample(sorted(pliki), min(liczba_probek, len(pliki)))
    suma = np.zeros(KANALY, np.float64)
    suma_kw = np.zeros(KANALY, np.float64)
    n = 0
    for p in probka:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        d = dct_blokowe_log(img).reshape(KANALY, -1).astype(np.float64)
        suma += d.sum(1)
        suma_kw += (d ** 2).sum(1)
        n += d.shape[1]
    srednia = suma / n
    odchylenie = np.sqrt(np.maximum(suma_kw / n - srednia ** 2, 0))
    return srednia.astype(np.float32), odchylenie.astype(np.float32)


def zapisz_statystyki(sciezka, srednia, odchylenie):
    np.savez(sciezka, srednia=srednia, odchylenie=odchylenie)


def wczytaj_statystyki(sciezka):
    if not os.path.exists(sciezka):
        raise FileNotFoundError(f"Brak {sciezka} — najpierw wytrenuj DCT: modele_klatkowe/dct/trenuj_dct.py "
                                f"(zapisuje statystyki normalizacji razem z wagami).")
    d = np.load(sciezka)
    return d["srednia"].astype(np.float32), d["odchylenie"].astype(np.float32)


# ==========================================
# SIEĆ STRUMIENIA DCT
# ==========================================
class BlokRezydualny(nn.Module):
    def __init__(self, we, wy, krok=1):
        super().__init__()
        self.conv1 = nn.Conv2d(we, wy, kernel_size=3, padding=1, stride=krok)
        self.bn1 = nn.BatchNorm2d(wy)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(wy, wy, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(wy)
        self.skip = None
        if we != wy or krok != 1:
            self.skip = nn.Sequential(nn.Conv2d(we, wy, kernel_size=1, stride=krok), nn.BatchNorm2d(wy))

    def forward(self, x):
        tozsamosc = x if self.skip is None else self.skip(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + tozsamosc)


class SiecDCTBlokowa(nn.Module):
    def __init__(self, kanaly=KANALY):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(kanaly, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
        )                                               # 28 x 28
        self.block1 = BlokRezydualny(128, 128)          # 28 x 28
        self.block2 = BlokRezydualny(128, 256, krok=2)  # 14 x 14
        self.block3 = BlokRezydualny(256, 256, krok=2)  # 7 x 7
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.pool_avg = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_max = nn.AdaptiveMaxPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.block3(self.block2(self.block1(self.stem(x))))
        x = self.conv1x1(x)
        x = torch.flatten(torch.cat([self.pool_avg(x), self.pool_max(x)], dim=1), 1)
        return self.classifier(x)
