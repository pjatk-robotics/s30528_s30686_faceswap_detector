import os
import glob

import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix

from sequence_analyzer import przygotuj_tensor_wideo
from train_lstm import ModelSekwencyjny, LICZBA_KLATEK, SCIEZKA_DATASETU, SCIEZKA_MODELU

PROG_DECYZJI = 0.5


def zbierz_predykcje(folder_klasy, prawdziwa_etykieta_kod, model, device, limit=500):
    """Przepuszcza filmy z folderu przez model. Zwraca listy (y_true, y_score)."""
    foldery_filmow = glob.glob(os.path.join(folder_klasy, "*"))[:limit]
    y_true, y_score = [], []

    for f in foldery_filmow:
        tensor = przygotuj_tensor_wideo(f, max_klatek=LICZBA_KLATEK)
        if tensor is None:
            continue
        with torch.no_grad():
            pewnosc_real = torch.sigmoid(model(tensor.to(device))).item()

        decyzja = "REAL" if pewnosc_real > PROG_DECYZJI else "FAKE"
        y_true.append(prawdziwa_etykieta_kod)
        y_score.append(pewnosc_real)
        print(f"Oceniam {os.path.basename(f)}: {pewnosc_real * 100:.1f}% REAL -> {decyzja}")

    return y_true, y_score


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Ładowanie modelu na urządzenie: {device}")

    model = ModelSekwencyjny().to(device)
    try:
        model.load_state_dict(torch.load(SCIEZKA_MODELU, map_location=device, weights_only=True))
    except RuntimeError:
        raise SystemExit("[BŁĄD] lstm_waga_auto.pth nie pasuje do obecnej architektury. "
                         "Wytrenuj model ponownie: python train_lstm.py")
    model.eval()

    print("\n--- TESTOWANIE FILMÓW REAL (etykieta 1) ---")
    yt_r, ys_r = zbierz_predykcje(os.path.join(SCIEZKA_DATASETU, "test", "REAL"), 1.0, model, device)

    print("\n--- TESTOWANIE FILMÓW FAKE (etykieta 0) ---")
    yt_f, ys_f = zbierz_predykcje(os.path.join(SCIEZKA_DATASETU, "test", "FAKE"), 0.0, model, device)

    y_true = yt_r + yt_f
    y_score = ys_r + ys_f
    y_pred = [1.0 if s > PROG_DECYZJI else 0.0 for s in y_score]

    # Skuteczność per klasa.
    traf_real = sum(1 for t, p in zip(yt_r, [1.0 if s > PROG_DECYZJI else 0.0 for s in ys_r]) if p == t)
    traf_fake = sum(1 for t, p in zip(yt_f, [1.0 if s > PROG_DECYZJI else 0.0 for s in ys_f]) if p == t)

    print(f"\n{'=' * 50}\n📊 PODSUMOWANIE NA ZBIORZE TESTOWYM")
    if yt_r:
        print(f"-> REAL: {traf_real}/{len(yt_r)} ({traf_real / len(yt_r) * 100:.1f}%)")
    if yt_f:
        print(f"-> FAKE: {traf_fake}/{len(yt_f)} ({traf_fake / len(yt_f) * 100:.1f}%)")
    if len(set(y_true)) > 1:
        print(f"-> Balanced accuracy: {balanced_accuracy_score(y_true, y_pred):.3f}")
        print(f"-> ROC-AUC: {roc_auc_score(y_true, y_score):.3f}")
        print(f"-> Macierz pomyłek [FAKE, REAL]:\n{confusion_matrix(y_true, y_pred, labels=[0.0, 1.0])}")
    print(f"{'=' * 50}")
