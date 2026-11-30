import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

# ============================
# 1. KONFIGURACJA
# ============================
TEST_DIR = r"D:\deepfake_dataset\val"  # Możesz zmienić na folder 'test'
MODEL_PATH = "90.pth"
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transformacje (identyczne jak val_transforms w treningu)
test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def evaluate_model():
    print(f"Uruchamianie testu na urządzeniu: {DEVICE}")

    # 1. Wczytanie Checkpointu
    if not os.path.exists(MODEL_PATH):
        print(f"BŁĄD: Nie znaleziono pliku {MODEL_PATH}")
        return

    checkpoint = torch.load(MODEL_PATH)

    # 2. Przygotowanie modelu (B0)
    model = models.efficientnet_b0(weights=None)  # Nie pobieramy wag ImageNet, bo mamy własne
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()

    # 3. Przygotowanie danych
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    class_names = test_dataset.classes  # Pobiera nazwy 'Fake', 'Real' z nazw folderów
    print(f"Testowanie na {len(test_dataset)} zdjęciach z klasami: {class_names}")

    # 4. Pętla testowa
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 5. Raport i Wyniki
    print("\n--- RAPORT KLASYFIKACJI ---")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # 6. Macierz Pomyłek
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Przewidziane')
    plt.ylabel('Prawdziwe')
    plt.title('Finalna Macierz Pomyłek - Zbiór Testowy')
    plt.savefig("test_results_cm.png")
    print("Zapisano macierz pomyłek jako: test_results_cm.png")
    plt.show()


if __name__ == "__main__":
    evaluate_model()