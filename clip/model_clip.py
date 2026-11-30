import os as _os
import sys as _sys

_KORZEN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("wspolne", "lstm", "clip", "sedzia", _os.path.join("modele_klatkowe", "dct")):
    if _os.path.join(_KORZEN, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_KORZEN, _d))
# Model CLIP: zamrożony CLIP ViT-L/14 + głowica (regresja logistyczna) na cechach obrazu twarzy.
# Uruchomienie: python clip/model_clip.py trenuj | ocen
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

KAT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # katalog główny projektu (dane, cache, wyniki)
MODEL_CLIP = "openai/clip-vit-large-patch14"   # gotowy model z Hugging Face (pobierany przy pierwszym użyciu)
CACHE = os.path.join(KAT, "cache_clip")          # zapisane cechy klatek (żeby nie liczyć ich ponownie)
# wytrenowana głowica (regresja logistyczna)
GLOWICA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wagi", "clip_glowica.joblib")
KLATEK_NA_FILM = 24   # tyle klatek z każdego filmu treningowego (równomiernie w czasie)
LICZBA_WATKOW = 6   # procesy wczytujące klatki w DataLoaderze
# normalizacja obrazu wymagana przez CLIP (średnia i odchylenie kanałów RGB)
SREDNIA = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
ODCH = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)


# Zbiór klatek dla CLIP: obraz 224x224 -> tensor znormalizowany jak w CLIP.
class Klatki(Dataset):

    def __init__(self, sciezki):
        self.sciezki = sciezki

    def __len__(self):
        return len(self.sciezki)

    def __getitem__(self, i):
        img = Image.open(self.sciezki[i]).convert("RGB")
        if img.size != (224, 224):
            img = img.resize((224, 224), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255
        return (x - SREDNIA) / ODCH


# Cechy CLIP (768 liczb na klatkę, znormalizowane do długości 1) dla listy klatek.
# nazwa = zapis/odczyt z cache_clip/<nazwa>.npz; nazwa=None -> bez cache (np. pojedynczy film w aplikacji).
def cechy(sciezki, nazwa=None):
    plik = os.path.join(CACHE, f"{nazwa}.npz") if nazwa else None
    if plik and os.path.exists(plik):
        d = np.load(plik, allow_pickle=True)
        if list(d["sciezki"]) == sciezki:
            return d["X"]
    try:
        import truststore   # antywirus podmienia certyfikaty SSL
        truststore.inject_into_ssl()
    except ImportError:
        pass
    from transformers import CLIPVisionModelWithProjection
    # na karcie graficznej w float16 (szybciej), na procesorze w float32
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    typ = torch.float16 if dev.type == "cuda" else torch.float32
    m = CLIPVisionModelWithProjection.from_pretrained(MODEL_CLIP, torch_dtype=typ).to(dev).eval()
    wyn = []
    with torch.no_grad():
        for i, x in enumerate(DataLoader(Klatki(sciezki), batch_size=256, num_workers=LICZBA_WATKOW, pin_memory=True)):
            e = m(pixel_values=x.to(dev, typ)).image_embeds.float()
            wyn.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
            if nazwa and i % 100 == 0:
                print(f"    {nazwa}: {min((i + 1) * 256, len(sciezki))}/{len(sciezki)}", flush=True)
    X = np.concatenate(wyn).astype(np.float16)
    if plik:
        os.makedirs(CACHE, exist_ok=True)
        np.savez(plik, X=X, sciezki=np.array(sciezki, dtype=object))
    return X


# P(real) każdej klatki z listy — używa analizuj_film.py (bez cache).
def p_real_klatek(sciezki):
    import joblib
    return joblib.load(GLOWICA)["model"].predict_proba(cechy(sciezki).astype(np.float32))[:, 1]


# Klatki z dane_twarze/<faza>/: (ścieżki, etykieta 1=real/0=fake, id filmu), do KLATEK_NA_FILM na film.
def klatki_filmow(faza):
    sc, y, f = [], [], []
    for klasa in ("real", "fake"):
        for film in sorted(os.listdir(os.path.join(KAT, "dane_twarze", faza, klasa))):
            k = sorted(glob.glob(os.path.join(KAT, "dane_twarze", faza, klasa, film, "*.jpg")))
            if len(k) > KLATEK_NA_FILM:
                k = [k[int(j)] for j in np.linspace(0, len(k) - 1, KLATEK_NA_FILM)]
            sc += k
            y += [int(klasa == "real")] * len(k)
            f += [film] * len(k)
    return sc, np.array(y), np.array(f)


# AUC na poziomie filmów: wynik filmu = średnia P(real) jego klatek.
def auc_filmow(p, y, f):
    from sklearn.metrics import roc_auc_score
    filmy = defaultdict(list)
    for pi, yi, fi in zip(p, y, f):
        filmy[fi].append((pi, yi))
    return roc_auc_score([v[0][1] for v in filmy.values()], [np.mean([a for a, _ in v]) for v in filmy.values()])


# Trening głowicy: cechy train i val, regresja logistyczna dla kilku C, wybór C wg AUC filmów na walidacji.
def trenuj():
    import joblib
    from sklearn.linear_model import LogisticRegression
    dane = {}
    for faza in ("train", "val"):
        sc, y, f = klatki_filmow(faza)
        print(f"📦 {faza}: {len(sc)} klatek, filmów {len(set(f))} (REAL {len(set(f[y == 1]))}, FAKE {len(set(f[y == 0]))})")
        dane[faza] = (cechy(sc, f"dane_twarze_{faza}").astype(np.float32), y, f)
    Xt, yt, _ = dane["train"]
    Xv, yv, fv = dane["val"]
    najlepszy = None
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):   # siła regularyzacji (mniejsze C = mocniejsza)
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xt, yt)
        auc = auc_filmow(m.predict_proba(Xv)[:, 1], yv, fv)
        print(f"   C={C:<5} AUC per film na val: {auc:.4f}", flush=True)
        if najlepszy is None or auc > najlepszy[0]:
            najlepszy = (auc, C, m)
    joblib.dump({"model": najlepszy[2], "C": najlepszy[1], "auc_val": najlepszy[0], "clip": MODEL_CLIP}, GLOWICA)
    print(f"✅ Głowica CLIP: C={najlepszy[1]}, AUC per film na val {najlepszy[0]:.4f} -> {GLOWICA}")


# P(real) każdej osoby (toru) z dane_wiele_twarzy/<zbior>/ = średnia z jej klatek; używa ocen_filmy.py.
def p_torow(zbior):
    import joblib
    glowica = joblib.load(GLOWICA)["model"]
    sc = sorted(glob.glob(os.path.join(KAT, "dane_wiele_twarzy", zbior, "*", "*", "t*", "*.jpg")))
    print(f"    CLIP: {len(sc)} klatek")
    p = glowica.predict_proba(cechy(sc, f"wiele_twarzy_{zbior}").astype(np.float32))[:, 1]
    tory = defaultdict(list)
    for s, pi in zip(sc, p):
        d = os.path.dirname(s)
        tory[(os.path.basename(os.path.dirname(d)), os.path.basename(d))].append(pi)
    return {k: float(np.mean(v)) for k, v in tory.items()}


# Ocena samego CLIP: zapis predykcje_tory_<zbior>_clip.csv dla podanych zbiorów.
def ocen(zbiory):
    for zbior in zbiory:
        print(f"🔎 {zbior}")
        tory = p_torow(zbior)
        plik = os.path.join(KAT, f"predykcje_tory_{zbior}_clip.csv")
        with open(plik, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id_filmu", "tor", "p_real_clip"])
            for (idf, tor), v in sorted(tory.items()):
                w.writerow([idf, tor, f"{v:.6f}"])
        print(f"    zapisano {plik} | torów: {len(tory)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("krok", choices=["trenuj", "ocen"])
    ap.add_argument("--zbiory", default="val,test,dfd")
    a = ap.parse_args()
    trenuj() if a.krok == "trenuj" else ocen(a.zbiory.split(","))
