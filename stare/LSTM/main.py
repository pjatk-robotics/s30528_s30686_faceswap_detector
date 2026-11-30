import os
import shutil

import torch

from face_cropper import process_video_faces
from sequence_analyzer import przygotuj_tensor_wideo
from train_lstm import ModelSekwencyjny, LICZBA_KLATEK, KATALOG_PROJEKTU, SCIEZKA_MODELU

PROG_DECYZJI = 0.5  # sigmoid > próg => REAL


def uruchom_potok_detekcji(plik_wideo, prog=PROG_DECYZJI):
    print("\n🚀 START SYSTEMU DETEKCJI (MODEL SEKWENCYJNY) 🚀")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    folder_twarzy = os.path.join(KATALOG_PROJEKTU, "temp_twarze")

    # 🧹 Czyszczenie katalogu tymczasowego (eliminacja klatek z poprzednich analiz).
    if os.path.exists(folder_twarzy):
        shutil.rmtree(folder_twarzy)
    os.makedirs(folder_twarzy, exist_ok=True)

    # --- KROK 1: EKSTRAKCJA TWARZY Z WIDEO ---
    print(f"[INFO] Skanuję wideo w poszukiwaniu twarzy: {plik_wideo}...")
    process_video_faces(plik_wideo, folder_twarzy, fps_to_extract=3)

    # --- KROK 2: MODEL SEKWENCYJNY (LSTM) ---
    if not os.path.exists(SCIEZKA_MODELU):
        print(f"[BŁĄD KRYTYCZNY] Nie znaleziono pliku wag {SCIEZKA_MODELU}. "
              f"Uruchom najpierw trening: python train_lstm.py")
        return

    model_lstm = ModelSekwencyjny().to(device)
    try:
        model_lstm.load_state_dict(torch.load(SCIEZKA_MODELU, map_location=device, weights_only=True))
    except RuntimeError:
        print(f"[BŁĄD] Plik {SCIEZKA_MODELU} nie pasuje do obecnej architektury modelu.\n"
              f"       Wagi pochodzą ze starej wersji sieci — wytrenuj model ponownie: python train_lstm.py")
        return
    model_lstm.eval()
    print("[INFO] Pomyślnie załadowano model sekwencyjny.")

    wideo_tensor = przygotuj_tensor_wideo(folder_twarzy, max_klatek=LICZBA_KLATEK)
    if wideo_tensor is None:
        print("[BŁĄD] Nie wykryto żadnej twarzy w wideo — nie można wydać werdyktu.")
        return

    with torch.no_grad():
        pewnosc_real = torch.sigmoid(model_lstm(wideo_tensor.to(device))).item()

    # --- KROK 3: WERDYKT ---
    procent_real = pewnosc_real * 100
    print(f"\n{'=' * 40}\n📊 RAPORT KOŃCOWY:")
    print(f"-> Pewność, że wideo jest PRAWDZIWE: {procent_real:.2f}%")

    if pewnosc_real > prog:
        print("💡 WERDYKT: FILM PRAWDZIWY (REAL) ✅")
    else:
        print("💡 WERDYKT: MANIPULACJA DEEPFAKE (FAKE) ❌")
    print(f"{'=' * 40}\n")

    return pewnosc_real


if __name__ == "__main__":
    # Do testów wybieraj filmy ze zbioru testowego lub zupełnie nowe z zewnątrz.
    # Domyślnie wskazujemy przykład ze zbioru Celeb-DF-v2 leżącego obok skryptów.
    sciezka_testowa = os.path.join(KATALOG_PROJEKTU, "Celeb-DF-v2", "Celeb-real", "id35_0008.mp4")
    uruchom_potok_detekcji(sciezka_testowa)
