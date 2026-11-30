import os

import cv2
import torch
from PIL import Image

ROZMIAR = 224            # bok wyjściowego obrazu (wejście ResNet18 i EfficientNet-B0)
MARGINES = 1.3           # bok kwadratu = 1.3 x dłuższy bok ramki twarzy
MIN_PEWNOSC = 0.90       # minimalna pewność detekcji MTCNN
MIN_ROZMIAR_TWARZY = 40  # [px] mniejsze twarze są ignorowane (tło, miniatury)
JAKOSC_JPEG = 95
FPS_DOMYSLNE = 3
WZORZEC_NAZWY = "face_{:04d}.jpg"


class WycinaczTwarzy:
    def __init__(self, device=None):
        from facenet_pytorch import MTCNN
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(keep_all=True, min_face_size=MIN_ROZMIAR_TWARZY,
                           post_process=False, device=self.device)

    # -------------------------------------------------------------- detekcja
    def wykryj(self, klatki_rgb):
        if not klatki_rgb:
            return []
        obrazy = [Image.fromarray(k) for k in klatki_rgb]
        ramki, pewnosci = self.mtcnn.detect(obrazy)
        wynik = []
        for r, p in zip(ramki, pewnosci):
            wynik.append(self._wybierz(r, p))
        return wynik

    @staticmethod
    def _wybierz(ramki, pewnosci):
        if ramki is None or pewnosci is None:
            return None
        najlepsza, najw_pole = None, 0.0
        for r, p in zip(ramki, pewnosci):
            if p is None or p < MIN_PEWNOSC:
                continue
            pole = (r[2] - r[0]) * (r[3] - r[1])
            if pole > najw_pole:
                najlepsza, najw_pole = r, pole
        return najlepsza

    # -------------------------------------------------------------- wycinanie
    @staticmethod
    def wytnij(klatka_rgb, ramka):
        x1, y1, x2, y2 = [float(v) for v in ramka]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bok = max(x2 - x1, y2 - y1) * MARGINES
        lx, gy = int(round(cx - bok / 2)), int(round(cy - bok / 2))
        b = int(round(bok))
        h, w = klatka_rgb.shape[:2]

        # Dopełnienie czarnym tłem tam, gdzie kwadrat wychodzi poza klatkę.
        pad_l, pad_g = max(0, -lx), max(0, -gy)
        pad_p, pad_d = max(0, lx + b - w), max(0, gy + b - h)
        wycinek = klatka_rgb[max(0, gy):min(h, gy + b), max(0, lx):min(w, lx + b)]
        if pad_l or pad_g or pad_p or pad_d:
            wycinek = cv2.copyMakeBorder(wycinek, pad_g, pad_d, pad_l, pad_p,
                                         cv2.BORDER_CONSTANT, value=(0, 0, 0))

        interp = cv2.INTER_AREA if b >= ROZMIAR else cv2.INTER_LINEAR
        return cv2.resize(wycinek, (ROZMIAR, ROZMIAR), interpolation=interp)

    @staticmethod
    def zapisz(twarz_rgb, sciezka):
        cv2.imwrite(sciezka, cv2.cvtColor(twarz_rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, JAKOSC_JPEG])

    def twarz_z_klatki(self, klatka_rgb):
        ramka = self.wykryj([klatka_rgb])[0]
        if ramka is None:
            return None, None
        return self.wytnij(klatka_rgb, ramka), ramka


def indeksy_klatek(liczba_klatek, fps_filmu, fps_docelowe=FPS_DOMYSLNE):
    if not fps_filmu or fps_filmu <= 0:
        fps_filmu = 30.0
    krok = max(1.0, fps_filmu / fps_docelowe)
    indeksy, t = [], 0.0
    while int(round(t)) < liczba_klatek:
        indeksy.append(int(round(t)))
        t += krok
    return indeksy


def wytnij_twarze_z_filmu(sciezka_filmu, folder_wyjsciowy, wycinacz,
                          fps=FPS_DOMYSLNE, max_twarzy=None, partia=16):
    os.makedirs(folder_wyjsciowy, exist_ok=True)
    film = cv2.VideoCapture(sciezka_filmu)
    if not film.isOpened():
        print(f"[BŁĄD] Nie można otworzyć wideo: {sciezka_filmu}")
        return 0

    liczba = int(film.get(cv2.CAP_PROP_FRAME_COUNT))
    wybrane = set(indeksy_klatek(liczba if liczba > 0 else 10 ** 7, film.get(cv2.CAP_PROP_FPS), fps))

    zapisane = 0
    bufor = []

    def oproznij():
        nonlocal zapisane
        if not bufor:
            return
        for klatka, ramka in zip(bufor, wycinacz.wykryj(bufor)):
            if ramka is None:
                continue
            if max_twarzy is not None and zapisane >= max_twarzy:
                break
            wycinacz.zapisz(wycinacz.wytnij(klatka, ramka),
                            os.path.join(folder_wyjsciowy, WZORZEC_NAZWY.format(zapisane)))
            zapisane += 1
        bufor.clear()

    nr = 0
    while True:
        ok, klatka = film.read()
        if not ok:
            break
        if nr in wybrane:
            bufor.append(cv2.cvtColor(klatka, cv2.COLOR_BGR2RGB))
            if len(bufor) >= partia:
                oproznij()
                if max_twarzy is not None and zapisane >= max_twarzy:
                    break
        nr += 1
    oproznij()
    film.release()
    return zapisane
