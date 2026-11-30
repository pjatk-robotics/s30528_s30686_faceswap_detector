import torch
import torch.nn as nn
import cv2
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os
import urllib.request
from collections import deque

# ============================
# 1. KONFIGURACJA
# ============================
MODEL_PATH = "90.pth"
# VIDEO_PATH = "D:\\inz\\archive\\FaceForensics++_C23\\test\\d4.mp4"
VIDEO_PATH = "D:\\inz\\archive\\FaceForensics++_C23\\NeuralTextures\\854_747.mp4"
# VIDEO_PATH = "D:\\inz\\archive\\FaceForensics++_C23\\original\\974.mp4"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Parametry stabilizacji wideo
HISTORY_SIZE = 8  # Liczba klatek do uśredniania (zwiększ, jeśli nadal skacze)
results_history = deque(maxlen=HISTORY_SIZE)

# Modele do detekcji twarzy (OpenCV DNN)
PROTO_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
MODEL_URL = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

predict_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

if not os.path.exists("deploy.prototxt"):
    urllib.request.urlretrieve(PROTO_URL, "deploy.prototxt")
if not os.path.exists("res10_300x300_ssd_iter_140000.caffemodel"):
    urllib.request.urlretrieve(MODEL_URL, "res10_300x300_ssd_iter_140000.caffemodel")


def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()
    return model


def run_prediction():
    classifier_model = load_model()
    net = cv2.dnn.readNetFromCaffe("deploy.prototxt", "res10_300x300_ssd_iter_140000.caffemodel")

    cap = cv2.VideoCapture(VIDEO_PATH)
    window_name = 'Deepfake Detection - Stabilized'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        net.setInput(blob)
        detections = net.forward()

        # Konfiguracja paddingu
        pad_y = 0.35
        pad_x = 0.20

        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                face_w = endX - startX
                face_h = endY - startY

                # Padding
                startX = int(startX - pad_x * face_w)
                startY = int(startY - pad_y * face_h)
                endX = int(endX + pad_x * face_w)
                endY = int(endY + pad_y * face_h)

                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w, endX), min(h, endY)

                face_img = frame[startY:endY, startX:endX]
                if face_img.size == 0: continue

                # Przygotowanie do klasyfikacji
                face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(face_rgb)
                input_tensor = predict_transforms(pil_img).unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    outputs = classifier_model(input_tensor)
                    probs = torch.nn.functional.softmax(outputs[0], dim=0)

                    # Logika stabilizacji: zapisujemy prawdopodobieństwo bycia FAKE (klasa 0)
                    prob_fake = probs[0].item()
                    results_history.append(prob_fake)

                # Obliczamy średnią z historii
                avg_fake_prob = sum(results_history) / len(results_history)

                # Finalna decyzja na podstawie średniej
                if avg_fake_prob > 0.5:
                    label = "FAKE"
                    final_conf = avg_fake_prob
                    color = (0, 0, 255)
                else:
                    label = "REAL"
                    final_conf = 1 - avg_fake_prob
                    color = (0, 255, 0)

                cv2.rectangle(frame, (startX, startY), (endX, endY), color, 3)
                cv2.putText(frame, f"{label} {final_conf:.2f}", (startX, startY - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_prediction()