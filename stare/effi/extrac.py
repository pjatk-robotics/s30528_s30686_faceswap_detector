import cv2
import os
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm

# --- KONFIGURACJA ---
FOLDERS_TO_PROCESS = [
 #   {'path': r'D:\inz\archive\FaceForensics++_C23\original', 'label': 'real', 'type': 'ff'},
    {'path': r'D:\inz\archive\FaceForensics++_C23\Deepfakes', 'label': 'fake', 'type': 'ff'},
    {'path': r'D:\inz\archive\FaceForensics++_C23\Face2Face', 'label': 'fake', 'type': 'ff'},
    {'path': r'D:\inz\archive\FaceForensics++_C23\FaceShifter', 'label': 'fake', 'type': 'ff'},
    {'path': r'D:\inz\archive\FaceForensics++_C23\NeuralTextures', 'label': 'fake', 'type': 'ff'},
    {'path': r'D:\inz\archive\archive\Celeb-real', 'label': 'real', 'type': 'celeb'},
    {'path': r'D:\inz\archive\archive\YouTube-real', 'label': 'real', 'type': 'celeb'},
    {'path': r'D:\inz\archive\archive\Celeb-synthesis', 'label': 'fake', 'type': 'celeb'},
]

OUTPUT_BASE = r'D:\deepfake_dataset'
SPLIT_INDEX = 0.8
PADDING = 0.3

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

# --- NOWE, TOLERANCYJNE FILTRY ---
MIN_FACE_SIZE = 80        # Zmniejszamy ze 160 (pomoże przy mniejszych głowach)
CONFIDENCE_THRESHOLD = 0.80 # Zmniejszamy z 0.98 (kluczowe dla filmów C23)

# Inicjalizacja MTCNN z domyślnymi progami (lepiej radzą sobie z szumem)
mtcnn = MTCNN(
    keep_all=False,
    device=device,
    post_process=False,
    thresholds=[0.6, 0.6, 0.7] # Standardowe progi są bardziej elastyczne
)


def get_interval(label, dset_type):
    if label == 'real': return 12
    return 40 if dset_type == 'celeb' else 25


def process_all():
    for folder in FOLDERS_TO_PROCESS:
        path = folder['path']
        if not os.path.exists(path): continue

        label = folder['label']
        dset_type = folder['type']
        interval = get_interval(label, dset_type)

        # DODANE: Pobranie nazwy podfolderu, żeby nazwy plików były unikalne
        subfolder_name = os.path.basename(path)

        videos = sorted([f for f in os.listdir(path) if f.endswith(('.mp4', '.avi'))])
        num_train = int(len(videos) * SPLIT_INDEX)

        for i, v_name in enumerate(tqdm(videos, desc=f"Przetwarzanie {label} ({subfolder_name})")):
            phase = 'train' if i < num_train else 'val'
            save_path = os.path.join(OUTPUT_BASE, phase, label)
            os.makedirs(save_path, exist_ok=True)

            cap = cv2.VideoCapture(os.path.join(path, v_name))
            f_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break

                if f_idx % interval == 0:
                    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img_pil = Image.fromarray(img_rgb)

                    # 1. Detekcja z progiem pewności (prob)
                    boxes, probs = mtcnn.detect(img_pil)

                    if boxes is not None and probs[0] > CONFIDENCE_THRESHOLD:
                        x1, y1, x2, y2 = boxes[0]
                        w, h = x2 - x1, y2 - y1

                        # 2. Filtr rozmiaru - odrzucamy "miniaturki" i tło
                        if w > MIN_FACE_SIZE and h > MIN_FACE_SIZE:

                            # Obliczanie marginesów
                            nx1 = max(0, x1 - w * PADDING)
                            ny1 = max(0, y1 - h * PADDING)
                            nx2 = min(img_pil.size[0], x2 + w * PADDING)
                            ny2 = min(img_pil.size[1], y2 + h * PADDING)

                            face = img_pil.crop((nx1, ny1, nx2, ny2))

                            if face.getbbox():
                                # UNIKALNA NAZWA PLIKU: typ_etykieta_folder_wideo_klatka.jpg
                                f_name = f"{dset_type}_{label}_{subfolder_name}_{v_name.split('.')[0]}_f{f_idx}.jpg"
                                face.save(os.path.join(save_path, f_name), "JPEG", quality=95)

                f_idx += 1
            cap.release()


if __name__ == "__main__":
    with torch.no_grad():  # Wyłączenie gradientów oszczędza VRAM na 5070 Ti
        process_all()