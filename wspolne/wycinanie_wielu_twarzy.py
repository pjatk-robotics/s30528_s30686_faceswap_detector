import os
import shutil

import cv2
import numpy as np
from PIL import Image

from wycinanie_twarzy import (indeksy_klatek, FPS_DOMYSLNE, MIN_PEWNOSC, WZORZEC_NAZWY)

MIN_IOU = 0.3                 # ramki z kolejnych klatek o IoU >= tyle -> ta sama osoba
MAX_PRZERWA = 6               # tor może nie mieć twarzy przez tyle próbkowanych klatek (~2 s przy 3 kl./s)
MIN_DLUGOSC_TORU = 6          # krótsze tory (< ~2 s) to zwykle błędne detekcje -> odrzucane
MIN_WZGLEDNY_ROZMIAR = 0.35   # tor, którego twarz jest < 35% boku głównej twarzy (tło), jest odrzucany
MAX_TOROW = 6                 # najwyżej tyle osób na film (największe)
# Sprawdzenie, czy tor to naprawdę twarz (MTCNN potrafi z pewnością >0.9 wykryć np. splecione dłonie):
# na kilku wycinkach toru detektor uruchamiany jest ponownie — twarz musi zostać znaleziona w większości z nich.
PROBKI_KONTROLI = 5
MIN_UDZIAL_TWARZY = 0.6
# Łączenie fragmentów tej samej osoby (twarz zgubiona na dłużej -> kilka torów): tory, które NIE występują
# w tym samym czasie i wyglądają podobnie (cechy ResNet18 z ImageNet, podobieństwo cosinusowe), są łączone.
# Różne osoby są zwykle w kadrze jednocześnie, więc nie zostaną połączone. Pomiar na DFD: ta sama osoba
# 0.86-0.99, różne osoby ~0.84, dłonie ~0.66.
MIN_PODOBIENSTWO = 0.88


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    pa = (a[2] - a[0]) * (a[3] - a[1])
    pb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (pa + pb - inter + 1e-9)


def _blisko(a, b):
    ca = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2])
    cb = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    bok = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return np.linalg.norm(ca - cb) < 0.5 * bok


def wykryj_wszystkie(wycinacz, klatki_rgb):
    if not klatki_rgb:
        return []
    ramki, pewnosci = wycinacz.mtcnn.detect([Image.fromarray(k) for k in klatki_rgb])
    wynik = []
    for r, p in zip(ramki, pewnosci):
        if r is None or p is None:
            wynik.append([])
        else:
            wynik.append([rr for rr, pp in zip(r, p) if pp is not None and pp >= MIN_PEWNOSC])
    return wynik


def _to_twarz(wycinacz, tor):
    twarze = tor["twarze"]
    probki = [twarze[i] for i in np.linspace(0, len(twarze) - 1, min(PROBKI_KONTROLI, len(twarze))).astype(int)]
    ramki, pewnosci = wycinacz.mtcnn.detect([Image.fromarray(p) for p in probki])
    bok_wycinka = probki[0].shape[0]
    znalezione = 0
    for rr, pp in zip(ramki, pewnosci):
        if rr is None:
            continue
        for r, p in zip(rr, pp):
            cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            bok = max(r[2] - r[0], r[3] - r[1])
            if (p is not None and p >= 0.95 and abs(cx - bok_wycinka / 2) < 0.2 * bok_wycinka
                    and abs(cy - bok_wycinka / 2) < 0.2 * bok_wycinka and bok >= 0.4 * bok_wycinka):
                znalezione += 1
                break
    return znalezione / len(probki) >= MIN_UDZIAL_TWARZY


_SIEC_WYGLADU = None


def _wyglad(tor):
    global _SIEC_WYGLADU
    import torch
    import torchvision.models as models
    import torchvision.transforms as T
    if _SIEC_WYGLADU is None:
        siec = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        siec.fc = torch.nn.Identity()
        _SIEC_WYGLADU = (siec.eval(), T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406],
                                                                            [0.229, 0.224, 0.225])]))
    siec, tf = _SIEC_WYGLADU
    twarze = tor["twarze"][::max(1, len(tor["twarze"]) // 8)]
    with torch.no_grad():
        e = siec(torch.stack([tf(t) for t in twarze])).mean(0)
    return (e / e.norm()).numpy()


def _polacz_fragmenty(tory):
    if len(tory) < 2:
        return tory
    cechy = [_wyglad(t) for t in tory]
    grupa = list(range(len(tory)))

    def korzen(i):
        while grupa[i] != i:
            i = grupa[i]
        return i

    pary = sorted(((float(cechy[i] @ cechy[j]), i, j) for i in range(len(tory)) for j in range(i + 1, len(tory))),
                  reverse=True)
    chwile = {i: set(t["chwile"]) for i, t in enumerate(tory)}
    for pod, i, j in pary:
        a, b = korzen(i), korzen(j)
        if a == b or pod < MIN_PODOBIENSTWO:
            continue
        if chwile[a] & chwile[b]:   # w kadrze jednocześnie -> różne osoby
            continue
        grupa[b] = a
        chwile[a] |= chwile[b]
    wynik = {}
    for i, t in enumerate(tory):
        wynik.setdefault(korzen(i), []).append(t)
    polaczone = []
    for czesci in wynik.values():
        elementy = sorted(((c, tw, b, r) for t in czesci
                           for c, tw, b, r in zip(t["chwile"], t["twarze"], t["boki"], t["ramki"])),
                          key=lambda e: e[0])
        polaczone.append({"chwile": [e[0] for e in elementy], "twarze": [e[1] for e in elementy],
                          "boki": [e[2] for e in elementy], "ramki": [e[3] for e in elementy]})
    return polaczone


def wytnij_wszystkie_twarze_z_filmu(sciezka_filmu, folder_wyjsciowy, wycinacz, fps=FPS_DOMYSLNE, partia=16,
                                    metadane=False):
    os.makedirs(folder_wyjsciowy, exist_ok=True)
    film = cv2.VideoCapture(sciezka_filmu)
    if not film.isOpened():
        print(f"[BŁĄD] Nie można otworzyć wideo: {sciezka_filmu}")
        return ([], []) if metadane else []
    liczba = int(film.get(cv2.CAP_PROP_FRAME_COUNT))
    wybrane = set(indeksy_klatek(liczba if liczba > 0 else 10 ** 7, film.get(cv2.CAP_PROP_FPS), fps))

    tory = []      # {"ramka": ostatnia ramka, "ostatnia": nr próbki, "twarze": [(nr próbki, wycinek)], "boki": []}
    bufor = []
    nr_probki = 0

    def oproznij():
        nonlocal nr_probki
        for klatka, ramki in zip(bufor, wykryj_wszystkie(wycinacz, bufor)):
            aktywne = [t for t in tory if nr_probki - t["ostatnia"] <= MAX_PRZERWA]
            pary = sorted(((_iou(t["ramka"], r), i, j) for i, t in enumerate(aktywne) for j, r in enumerate(ramki)),
                          reverse=True)
            uzyte_t, uzyte_r = set(), set()
            for iou, i, j in pary:
                if i in uzyte_t or j in uzyte_r:
                    continue
                if iou >= MIN_IOU or _blisko(aktywne[i]["ramka"], ramki[j]):
                    uzyte_t.add(i)
                    uzyte_r.add(j)
                    t = aktywne[i]
                    t.update(ramka=ramki[j], ostatnia=nr_probki)
                    t["chwile"].append(nr_probki)
                    t["twarze"].append(wycinacz.wytnij(klatka, ramki[j]))
                    t["boki"].append(max(ramki[j][2] - ramki[j][0], ramki[j][3] - ramki[j][1]))
                    t["ramki"].append(tuple(float(v) for v in ramki[j]))
            for j, r in enumerate(ramki):
                if j not in uzyte_r:
                    tory.append({"ramka": r, "ostatnia": nr_probki, "chwile": [nr_probki],
                                 "twarze": [wycinacz.wytnij(klatka, r)], "boki": [max(r[2] - r[0], r[3] - r[1])],
                                 "ramki": [tuple(float(v) for v in r)]})
            nr_probki += 1
        bufor.clear()

    nr = 0
    nr_klatek = []   # numer klatki filmu dla każdej próbki (chwili)
    while True:
        ok, klatka = film.read()
        if not ok:
            break
        if nr in wybrane:
            nr_klatek.append(nr)
            bufor.append(cv2.cvtColor(klatka, cv2.COLOR_BGR2RGB))
            if len(bufor) >= partia:
                oproznij()
        nr += 1
    oproznij()
    film.release()

    if not tory:
        return ([], []) if metadane else []
    # 1) odrzucenie torów, które nie są twarzami (fałszywe detekcje) — tylko gdy zostaje choć jeden tor
    twarzowe = [t for t in tory if len(t["twarze"]) < MIN_DLUGOSC_TORU or _to_twarz(wycinacz, t)]
    tory = twarzowe or tory
    # 2) połączenie fragmentów tej samej osoby
    tory = _polacz_fragmenty([t for t in tory if len(t["twarze"]) >= 2] or tory)
    for t in tory:
        t["bok"] = float(np.median(t["boki"]))
    glowny = max(tory, key=lambda t: (len(t["twarze"]), t["bok"]))
    zostaja = [t for t in tory if len(t["twarze"]) >= MIN_DLUGOSC_TORU and t["bok"] >= MIN_WZGLEDNY_ROZMIAR * glowny["bok"]]
    if not zostaja:  # same krótkie tory (np. krótki film) -> zostaw najdłuższy, żeby film nie był pusty
        zostaja = [glowny]
    zostaja = sorted(zostaja, key=lambda t: -t["bok"])[:MAX_TOROW]

    for k, t in enumerate(zostaja):
        folder = os.path.join(folder_wyjsciowy, f"t{k}")
        if os.path.isdir(folder):
            shutil.rmtree(folder)
        os.makedirs(folder)
        for i, twarz in enumerate(t["twarze"]):
            wycinacz.zapisz(twarz, os.path.join(folder, WZORZEC_NAZWY.format(i)))
    dlugosci = [len(t["twarze"]) for t in zostaja]
    if metadane:
        return dlugosci, [{"klatki": [nr_klatek[c] for c in t["chwile"]], "ramki": t["ramki"]} for t in zostaja]
    return dlugosci
