# s30528_s30686_faceswap_detector

kod jeszcze nie przeczyszczony

# 3 modele połączone w 1

trenowane na ff++ oraz celebDF

DCT_t.py - DCT - Dyskretna Transformata Kosinusowa trening modelu

DWT.py - DWT - Dyskretna Transformata Falkowa trening modelu

effiTrain.py - RGB - trening modelu

t/t2.py - testowanie modelu RGB

dual.py - łączenie testowe RGB i DCT

tri.py - łączenie 3 modeli

tritune.py - odmrazanie wag

# LSTM
trenowane na Celeb-DF-v2

prepare_celeb.py — przygotowanie datasetu: podział Celeb-DF-v2 na train/test

face_cropper.py — MTCNN - wycinanie twarzy z wideo do klatek .jpg

ekstrakcja_cech.py — cache cech ResNet (liczy raz, zapisuje na dysk) + dataset treningowy

train_lstm.py — definicja modelu sekwencyjnego (ResNet+LSTM) i trening

sequence_analyzer.py — składanie klatek filmu w tensor do predykcji

masowy_test.py — testowanie modelu na całym zbiorze testowym (AUC, accuracy)

main.py — pełna detekcja pojedynczego filmu

# Dalsze plany
planowane na potem połączenie modeli za pomocą sędziego, dodanie obliczania kąta twarzy aby dobrac odpowiedni model, dotrenowanie na nowszym datasecie
