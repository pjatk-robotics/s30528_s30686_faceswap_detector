import os
import glob
import random
from face_cropper import process_video_faces


def przygotuj_celeb_df(katalog_celeb_df, glowny_folder_wyjsciowy, limit_filmow=None):
    sciezka_txt = os.path.join(katalog_celeb_df, 'List_of_testing_videos.txt')

    if not os.path.exists(sciezka_txt):
        print(f"[BŁĄD] Nie znaleziono pliku List_of_testing_videos.txt w: {katalog_celeb_df}")
        return

    # 1. Wczytujemy oficjalną listę plików testowych
    pliki_testowe = set()
    with open(sciezka_txt, 'r') as f:
        for linia in f:
            linia = linia.strip()
            if not linia:
                continue
            czesci = linia.split()
            if len(czesci) >= 2:
                pliki_testowe.add(czesci[1])

    print(f"[INFO] Wczytano {len(pliki_testowe)} filmów dedykowanych do zbioru TESTOWEGO.")

    # 2. Szukamy wszystkich plików .mp4 w pobranym folderze
    wszystkie_filmy = glob.glob(os.path.join(katalog_celeb_df, "**", "*.mp4"), recursive=True)
    print(f"[INFO] Znaleziono łącznie {len(wszystkie_filmy)} plików wideo na dysku.")

    # 🔥 MIESZANIE: Wymuszamy losowy układ elementów na liście przed pętlą!
    random.seed(42)  # Stała liczba, żeby miks był zawsze taki sam przy każdym uruchomieniu
    random.shuffle(wszystkie_filmy)

    # 3. Mielenie danych
    przetworzone = 0
    for pelna_sciezka in wszystkie_filmy:
        if limit_filmow is not None and przetworzone >= limit_filmow:
            print(f"\n[INFO] Osiągnięto ustawiony limit {limit_filmow} filmów. Przerywam.")
            break

        wzgledna_sciezka = os.path.relpath(pelna_sciezka, katalog_celeb_df).replace("\\", "/")
        nazwa_filmu_bez_ext = os.path.splitext(os.path.basename(pelna_sciezka))[0]

        if "Celeb-synthesis" in wzgledna_sciezka:
            etykieta = "FAKE"
        elif "Celeb-real" in wzgledna_sciezka or "YouTube-real" in wzgledna_sciezka:
            etykieta = "REAL"
        else:
            continue

        faza = "test" if wzgledna_sciezka in pliki_testowe else "train"
        folder_docelowy = os.path.join(glowny_folder_wyjsciowy, faza, etykieta, nazwa_filmu_bez_ext)

        ile_celow = limit_filmow if limit_filmow is not None else len(wszystkie_filmy)
        print(f"\n🎬 [{przetworzone + 1}/{ile_celow}] Przetwarzanie ({faza.upper()} -> {etykieta}): {wzgledna_sciezka}")

        process_video_faces(pelna_sciezka, folder_docelowy, fps_to_extract=3)
        przetworzone += 1


if __name__ == "__main__":
    # Ścieżki kotwiczone do folderu, w którym leży ten skrypt — Celeb-DF-v2/ ma być obok.
    katalog_projektu = os.path.dirname(os.path.abspath(__file__))
    katalog_z_pobrane = os.path.join(katalog_projektu, "Celeb-DF-v2")
    katalog_docelowy = os.path.join(katalog_projektu, "gotowy_dataset")

    # Ustawiamy na 60, żebyś błyskawicznie zobaczył, czy w konsoli pojawia się FAKE!
    przygotuj_dataset_limit = None

    przygotuj_celeb_df(katalog_z_pobrane, katalog_docelowy, limit_filmow=przygotuj_dataset_limit)
    print("\n✅ Krojenie zakończone!")