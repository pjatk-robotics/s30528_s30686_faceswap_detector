import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
import os
import sys
import time
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from trenuj_lstm import (SCIEZKA_DATASETU, SCIEZKA_EKSTRAKTORA, KATALOG_PROJEKTU,
                        IMAGENET_SREDNIA, IMAGENET_STD, buduj_transformacje,
                        PODZIAL_GRUP, polowa_treningowa)

MAX_EPOK = 10
PATIENCE = 3              # epoki bez poprawy AUC per film na val -> koniec
# Ile klatek treningowych losujemy w jednej epoce (sąsiednie klatki filmu są prawie identyczne, więc pełna
# epoka niewiele wnosi). Bez podziału grup: połowa wszystkich klatek, z podziałem: wszystkie klatki
# połowy A (w obu przypadkach ok. 160 tys.).
CZESC_TRAIN_NA_EPOKE = 1.0 if PODZIAL_GRUP else 0.5
BATCH = 64
LR = 1e-4
LICZBA_WATKOW = 8
AUTOCAST = dict(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available())
SCIEZKA_LOGU = os.path.join(KATALOG_PROJEKTU, "trening_ekstraktora_log.txt")


def transformacje_treningowe():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.95, 1.05))], p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_SREDNIA, IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])


def buduj_ekstraktor():
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def metryki_per_film(probki, p_real, idx_real):
    filmy, ety = defaultdict(list), {}
    for (sciezka, klasa), p in zip(probki, p_real):
        f = os.path.dirname(sciezka)
        filmy[f].append(p)
        ety[f] = 1 if klasa == idx_real else 0
    y = np.array([ety[f] for f in filmy])
    p = np.array([np.mean(v) for v in filmy.values()])
    return roc_auc_score(y, p), balanced_accuracy_score(y, p > 0.5)


@torch.no_grad()
def ewaluuj(model, loader, device):
    model.eval()
    p = []
    for x, _ in loader:
        with torch.autocast(**AUTOCAST):
            logity = model(x.to(device, non_blocking=True))
        p += torch.sigmoid(logity.float()).flatten().cpu().tolist()
    return p


def log(tekst, plik):
    print(tekst)
    plik.write(tekst + "\n")
    plik.flush()


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ImageFolder przechodzi rekurencyjnie: <faza>/<real|fake>/<id_filmu>/face_XXXX.jpg -> klasy fake=0, real=1.
    ds_train = datasets.ImageFolder(os.path.join(SCIEZKA_DATASETU, "train"), transform=transformacje_treningowe())
    ds_val = datasets.ImageFolder(os.path.join(SCIEZKA_DATASETU, "val"), transform=buduj_transformacje())
    idx_real = ds_train.class_to_idx["real"]
    assert ds_val.class_to_idx == ds_train.class_to_idx

    # ekstraktor uczy się TYLKO na filmach z połowy A; połowa B zostaje dla LSTM
    # (trenuj_lstm.py), żeby LSTM dostawał cechy z filmów, których ekstraktor nie widział.
    if PODZIAL_GRUP:
        ds_train.samples = [s for s in ds_train.samples
                            if polowa_treningowa(os.path.basename(os.path.dirname(s[0]))) == "A"]
        ds_train.imgs = ds_train.samples
        ds_train.targets = [s[1] for s in ds_train.samples]

    # Sampler równoważący klasy (FAKE >> REAL), losujący CZESC_TRAIN_NA_EPOKE klatek na epokę.
    etykiety = np.array(ds_train.targets)
    wagi_klas = 1.0 / np.bincount(etykiety)
    sampler = WeightedRandomSampler(torch.tensor(wagi_klas[etykiety], dtype=torch.double),
                                    num_samples=int(len(ds_train) * CZESC_TRAIN_NA_EPOKE), replacement=True)

    loader_train = DataLoader(ds_train, batch_size=BATCH, sampler=sampler, num_workers=LICZBA_WATKOW,
                              pin_memory=True, persistent_workers=True, drop_last=True)
    loader_val = DataLoader(ds_val, batch_size=256, shuffle=False, num_workers=LICZBA_WATKOW,
                            pin_memory=True, persistent_workers=True)

    model = buduj_ekstraktor().to(device)
    kryterium = nn.BCEWithLogitsLoss()
    optymalizator = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optymalizator, T_max=MAX_EPOK)

    najlepszy_auc, bez_poprawy = -1.0, 0
    with open(SCIEZKA_LOGU, "w", encoding="utf-8") as plik_logu:
        log(f"Urządzenie: {device} | podział grup: {'TAK (połowa A)' if PODZIAL_GRUP else 'nie (cały train)'} | "
            f"klatki train: {len(ds_train)} (na epokę: {len(sampler)}) | "
            f"klatki val: {len(ds_val)} | klasy: {ds_train.class_to_idx}", plik_logu)

        for epoka in range(MAX_EPOK):
            model.train()
            t0, suma_strat, trafne, n = time.time(), 0.0, 0, 0
            for i, (x, y) in enumerate(loader_train):
                x = x.to(device, non_blocking=True)
                y = (y == idx_real).float().unsqueeze(1).to(device, non_blocking=True)
                optymalizator.zero_grad(set_to_none=True)
                with torch.autocast(**AUTOCAST):
                    logity = model(x)
                strata = kryterium(logity.float(), y)
                strata.backward()
                optymalizator.step()
                suma_strat += strata.item()
                trafne += ((logity.float() > 0) == (y > 0.5)).sum().item()
                n += len(y)
                if (i + 1) % 500 == 0:
                    print(f"  epoka {epoka + 1} | batch {i + 1}/{len(loader_train)} | "
                          f"strata {suma_strat / (i + 1):.4f} | acc {trafne / n:.3f} | {time.time() - t0:.0f} s")
            scheduler.step()

            p_val = ewaluuj(model, loader_val, device)
            auc, bacc = metryki_per_film(ds_val.samples, p_val, idx_real)
            log(f"Epoka {epoka + 1}/{MAX_EPOK} | strata_train {suma_strat / len(loader_train):.4f} | "
                f"acc_train {trafne / n:.3f} (zbalansowane) | VAL per film: AUC {auc:.4f}, bal_acc {bacc:.4f} | "
                f"{time.time() - t0:.0f} s", plik_logu)

            if auc > najlepszy_auc:
                najlepszy_auc, bez_poprawy = auc, 0
                torch.save(model.state_dict(), SCIEZKA_EKSTRAKTORA)
                log(f"    💾 zapisano {SCIEZKA_EKSTRAKTORA} (AUC per film {auc:.4f})", plik_logu)
            else:
                bez_poprawy += 1
                if bez_poprawy >= PATIENCE:
                    log(f"⏹️  Early stopping: {PATIENCE} epoki bez poprawy AUC.", plik_logu)
                    break

        log(f"✅ Najlepszy AUC per film na val: {najlepszy_auc:.4f}. "
            f"Teraz: python lstm/trenuj_lstm.py (sam użyje {os.path.basename(SCIEZKA_EKSTRAKTORA)}).", plik_logu)
