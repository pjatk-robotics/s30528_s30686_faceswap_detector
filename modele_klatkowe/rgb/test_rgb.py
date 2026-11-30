import csv
import os
import sys
from collections import defaultdict

import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (classification_report, confusion_matrix,
                             balanced_accuracy_score, roc_auc_score)
import seaborn as sns
import matplotlib.pyplot as plt


_tu = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, next(os.path.join(d, "wspolne") for d in [_tu, os.path.dirname(_tu), os.path.dirname(os.path.dirname(_tu))]
                        if os.path.isdir(os.path.join(d, "wspolne"))))
from podzial_danych import film_ze_sciezki_klatki  # noqa: E402
import sciezki  # noqa: E402

# Procesy wczytujące dane w DataLoaderze. Test liczony w pełnym float32 (bez bf16), żeby metryki były dokładne.
LICZBA_WATKOW = 8

# ============================
# 1. KONFIGURACJA
# ============================
# Ocena na zbiorze TESTOWYM (tworzy go extrac.py / 1.0.py). Folder val/ służył do wyboru
# najlepszego checkpointu, więc wynik na nim jest zawyżony i nie może być raportowany jako test.
TEST_DIR = sciezki.TEST_DIR
MODEL_PATH = sciezki.WAGA_RGB
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Wyniki per film — wejście dla sędziego (sedzia.py).
CSV_PATH = os.path.join(sciezki.WYNIKI, "predykcje_rgb_test.csv")

# Transformacje (identyczne jak val_transforms w treningu)
test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def raport(nazwa, y_true, y_pred, y_score, class_names):
    print(f"\n--- {nazwa} ---")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))
    print(f"Balanced accuracy: {balanced_accuracy_score(y_true, y_pred):.3f}")
    if len(set(y_true)) > 1:
        print(f"ROC-AUC:           {roc_auc_score(y_true, y_score):.3f}")


def evaluate_model():
    print(f"Uruchamianie testu na urządzeniu: {DEVICE}")

    # 1. Wczytanie Checkpointu
    if not os.path.exists(MODEL_PATH):
        print(f"BŁĄD: Nie znaleziono pliku {MODEL_PATH}")
        return

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    # 2. Przygotowanie modelu (B0)
    model = models.efficientnet_b0(weights=None)  # Nie pobieramy wag ImageNet, bo mamy własne
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()

    # 3. Przygotowanie danych
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=LICZBA_WATKOW)

    class_names = test_dataset.classes  # ['fake', 'real'] -> fake=0, real=1
    idx_real = test_dataset.class_to_idx["real"]
    print(f"Testowanie na {len(test_dataset)} zdjęciach z klasami: {class_names}")

    # 4. Pętla testowa (shuffle=False -> kolejność zgodna z test_dataset.samples)
    all_preds, all_labels, all_p_real = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            probs = torch.softmax(model(images), dim=1)
            all_p_real.extend(probs[:, idx_real].cpu().tolist())
            all_preds.extend(probs.argmax(1).cpu().tolist())
            all_labels.extend(labels.tolist())

    # 5a. Wyniki na poziomie KLATEK
    raport("WYNIKI PER KLATKA", all_labels, all_preds, all_p_real, class_names)

    # 5b. Wyniki na poziomie FILMÓW: średnie P(real) ze wszystkich klatek filmu.
    #     Tak samo ocenia się LSTM (jeden werdykt na film), więc liczby są porównywalne.
    filmy = defaultdict(list)
    etykieta_filmu = {}
    for (sciezka, etykieta), p in zip(test_dataset.samples, all_p_real):
        film = film_ze_sciezki_klatki(sciezka)  # nazwa podfolderu = id_filmu z podzial.csv
        filmy[film].append(p)
        etykieta_filmu[film] = etykieta

    nazwy = sorted(filmy)
    v_true = [etykieta_filmu[f] for f in nazwy]
    v_score = [sum(filmy[f]) / len(filmy[f]) for f in nazwy]
    v_pred = [idx_real if s > 0.5 else 1 - idx_real for s in v_score]
    raport(f"WYNIKI PER FILM ({len(nazwy)} filmów)", v_true, v_pred, v_score, class_names)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as plik:
        w = csv.writer(plik)
        # Te same kolumny co predykcje_lstm_test.csv -> łączenie po id_filmu.
        w.writerow(["id_filmu", "klasa", "p_real_rgb", "liczba_klatek"])
        for f, t, s in zip(nazwy, v_true, v_score):
            w.writerow([f, class_names[t], f"{s:.6f}", len(filmy[f])])
    print(f"Zapisano predykcje per film: {CSV_PATH}")

    # 6. Macierz Pomyłek (per klatka)
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Przewidziane')
    plt.ylabel('Prawdziwe')
    plt.title('Macierz Pomyłek (klatki) - Zbiór Testowy')
    plt.savefig(os.path.join(sciezki.WYNIKI, "test_results_cm_rgb.png"))
    print("Zapisano macierz pomyłek jako: test_results_cm_rgb.png")
    plt.show()


if __name__ == "__main__":
    evaluate_model()
