import os
import cv2
import torch
from facenet_pytorch import MTCNN
from PIL import Image

# 1. Inicjalizacja detektora AI
# Sprawdzamy, czy masz dostępną kartę graficzną (CUDA), jeśli nie, użyje procesora (CPU)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Uruchamiam AI na urządzeniu: {device}")

# Tworzymy model detekcji.
# margin=20 dodaje trochę marginesu wokół twarzy, żebyśmy nie odcinali uszu i brody.
# keep_all=False sprawia, że jeśli w kadrze są dwie osoby, weźmie tylko główną twarz.
mtcnn = MTCNN(keep_all=False, margin=20, device=device)


def process_video_faces(video_path, output_folder, fps_to_extract=3):
    os.makedirs(output_folder, exist_ok=True)
    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        print(f"[BŁĄD] Nie można otworzyć wideo: {video_path}")
        return

    original_fps = int(video.get(cv2.CAP_PROP_FPS))
    frame_interval = max(1, original_fps // fps_to_extract)

    frame_count = 0
    saved_faces = 0

    print(f"[INFO] Skanuję wideo w poszukiwaniu twarzy: {video_path}...")

    while True:
        success, frame = video.read()
        if not success:
            break

        # Pobieramy tylko co n-tą klatkę
        if frame_count % frame_interval == 0:
            # OpenCV czyta kolory w formacie BGR, a nasze AI woli RGB. Musimy to zamienić.
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)

            # Ustawiamy ścieżkę do zapisu np. "face_0001.jpg"
            filename = os.path.join(output_folder, f"face_{saved_faces:04d}.jpg")

            # MAGIA AI: Przekazujemy obraz do modelu.
            # Model sam znajduje twarz, przycina ją i zapisuje na dysku!
            face_tensor = mtcnn(img_pil, save_path=filename)

            # Jeśli model znalazł twarz (zwrócił coś), to zwiększamy licznik
            if face_tensor is not None:
                saved_faces += 1

        frame_count += 1

    video.release()
    print(f"[SUKCES] Wycięto i zapisano {saved_faces} twarzy do folderu '{output_folder}'.")


# --- BLOK WYKONAWCZY ---
if __name__ == "__main__":
    # Wskazujemy na Twój pobrany plik
    plik_wideo = "dataset/fake/test_fake.mp4"

    # Tworzymy folder, do którego wpadną same twarze
    folder_docelowy = "wyciete_twarze/fake"

    if os.path.exists(plik_wideo):
        process_video_faces(plik_wideo, folder_docelowy, fps_to_extract=3)
    else:
        print(f"[BŁĄD] Nie widzę pliku w: {plik_wideo}")