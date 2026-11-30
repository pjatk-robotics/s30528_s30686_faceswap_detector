"# s30528_s30686_faceswap_detector" 

lstm/: model sekwencyjny. ResNet18 zamienia każdą klatkę twarzy na cechy, a LSTM analizuje, jak zmieniają się one w czasie (okna po 32 klatki). Wykrywa niespójności między klatkami, np. migotanie maski. Zawiera trening, kalibrację i test.

modele_klatkowe/: modele oceniające pojedyncze klatki (rgb i dct); wynik osoby to średnia z jej klatek.

rgb/: EfficientNet-B0 na zwykłym obrazie twarzy. Szuka widocznych śladów podmiany (rozmycie, krawędzie, kolory).

dct/: sieć na widmie częstotliwości twarzy (DCT bloków 8×8). Wyłapuje ślady niewidoczne gołym okiem, np. nienaturalne wygładzenie i ślady kompresji.

clip/: gotowy, zamrożony model CLIP opisuje twarz ogólnymi cechami obrazu, a prosta regresja logistyczna ocenia na tej podstawie, czy to fałszywka. Myli się inaczej niż pozostałe modele, dlatego dobrze je uzupełnia.

sedzia/: wycina twarze wszystkich osób z całych filmów, ocenia każdą osobę czterema modelami i łączy wyniki: sędzia uśrednia oceny, a film jest FAKE, jeśli choć jedna osoba jest FAKE. Dobiera też progi na walidacji i liczy wyniki na zbiorach testowych.

wspolne/: wspólne dla wszystkich modeli: wycinanie twarzy detektorem MTCNN (największej twarzy albo wszystkich osób), podział filmów na trening, walidację i test oraz ścieżki do danych i wag.

analizuj_film.py: analiza jednego filmu w konsoli: twarze wszystkich osób, cztery modele, sędzia i werdykt.

aplikacja.py: to samo w przeglądarce (Streamlit): wgranie filmu, werdykt, oceny modeli dla każdej osoby, miniatury twarzy i wybór czułości.
