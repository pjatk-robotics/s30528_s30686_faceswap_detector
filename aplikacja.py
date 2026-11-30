import glob
import os
import shutil
import sys
import tempfile

import pandas as pd
import streamlit as st

KORZEN = os.path.dirname(os.path.abspath(__file__))
if KORZEN not in sys.path:
    sys.path.insert(0, KORZEN)
import analizuj_film as af  # noqa: E402  (dodaje też foldery modeli do sys.path)

af.wylacz_procesy_pomocnicze()

NAZWY = {"lstm": "LSTM", "rgb": "RGB", "dct": "DCT", "clip": "CLIP"}
OPISY = {
    "lstm": "model sekwencyjny: zmiany twarzy w czasie (okna 32 klatek)",
    "rgb": "EfficientNet-B0 na pojedynczych klatkach",
    "dct": "widmo częstotliwości bloków 8×8 (ślady kompresji i wygładzenia)",
    "clip": "ogólne cechy obrazu CLIP ViT-L/14",
}
OPISY_CZULOSCI = {
    "standardowa": "próg użyty w pracy: co najmniej 97% wykrytych fałszywek na walidacji.",
    "wysoka": "co najmniej 99% wykrytych fałszywek na walidacji; lepiej łapie nowsze metody fałszowania, "
              "ale częściej oznacza prawdziwe filmy jako FAKE.",
}
ROZSZERZENIA = ["mp4", "avi", "mov", "mkv", "webm"]
MINIATUR = 8

st.set_page_config(page_title="Detektor deepfake", page_icon=":material/face_retouching_off:", layout="wide")
st.session_state.setdefault("wynik", None)
st.session_state.setdefault("folder_twarzy", None)
st.session_state.setdefault("wgrany", None)   # (id pliku, ścieżka tymczasowa)


def zapisz_wgrany(plik):
    if st.session_state.wgrany and st.session_state.wgrany[0] == plik.file_id:
        return st.session_state.wgrany[1]
    if st.session_state.wgrany:   # poprzednio wgrany film nie jest już potrzebny
        try:
            os.remove(st.session_state.wgrany[1])
        except OSError:
            pass
    rozszerzenie = os.path.splitext(plik.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=rozszerzenie, delete=False, prefix="film_") as f:
        f.write(plik.getbuffer())
    st.session_state.wgrany = (plik.file_id, f.name)
    return f.name


def miniatury(folder, tor, ile=MINIATUR):
    pliki = sorted(glob.glob(os.path.join(folder, tor, "*.jpg")))
    if len(pliki) <= ile:
        return pliki
    return [pliki[round(i * (len(pliki) - 1) / (ile - 1))] for i in range(ile)]


# ---------------- wybór filmu ----------------
st.title("Detektor deepfake")
st.caption("Wgraj film — system znajdzie twarze wszystkich osób, oceni każdą czterema modelami i wyda werdykt.")

zrodlo = st.segmented_control("Źródło filmu", ["Wgraj plik", "Ścieżka na dysku"], default="Wgraj plik",
                              required=True, key="zrodlo")
sciezka_filmu = None
if zrodlo == "Wgraj plik":
    plik = st.file_uploader("Film", type=ROZSZERZENIA, key="plik")
    if plik is not None:
        sciezka_filmu = zapisz_wgrany(plik)
else:
    podana = st.text_input("Ścieżka do filmu", key="sciezka", placeholder=r"C:\filmy\nagranie.mp4").strip().strip('"')
    if podana:
        if os.path.isfile(podana):
            sciezka_filmu = podana
        else:
            st.warning("Nie ma takiego pliku.", icon=":material/error:")

if sciezka_filmu:
    podglad, akcja = st.columns([3, 2], vertical_alignment="center")
    with podglad:
        st.video(sciezka_filmu, alt="Podgląd analizowanego filmu")
    with akcja:
        st.markdown(f"**{os.path.basename(sciezka_filmu)}**")
        st.caption("Analiza trwa zwykle kilkanaście–kilkadziesiąt sekund (dłużej przy pierwszym uruchomieniu, "
                   "długich filmach i bez karty graficznej).")
        analizuj = st.button("Analizuj film", type="primary", icon=":material/search:", width="stretch",
                             key="analizuj")
    if analizuj:
        if st.session_state.folder_twarzy:
            shutil.rmtree(st.session_state.folder_twarzy, ignore_errors=True)
        folder = tempfile.mkdtemp(prefix="twarze_aplikacja_")
        st.session_state.folder_twarzy = folder
        with st.status("Analiza filmu…", expanded=True) as status:
            def postep(nr, opis):
                status.update(label=f"Krok {nr}/3: {opis}…")
                st.write(f"{nr}. {opis}")
            wynik = af.analizuj(sciezka_filmu, folder, postep)
            if wynik is None:
                status.update(label="Nie wykryto żadnej twarzy", state="error", expanded=False)
            else:
                status.update(label=f"Analiza zakończona ({wynik['czas_s']:.0f} s)", state="complete", expanded=False)
        st.session_state.wynik = None if wynik is None else {**wynik, "film": os.path.basename(sciezka_filmu)}
        if wynik is None:
            st.error("W filmie nie znaleziono twarzy — nie można wydać werdyktu.", icon=":material/no_photography:")

# ---------------- wynik ----------------
wynik = st.session_state.wynik
if wynik:
    st.divider()
    czulosc = st.segmented_control(
        "Czułość wykrywania", af.CZULOSCI, default="standardowa", required=True, format_func=str.capitalize,
        key="czulosc", help="Próg sędziego dobrany na walidacji. Zmiana przelicza werdykt bez ponownej analizy.")
    prog = wynik["progi"][czulosc]
    st.caption(f"Próg {prog * 100:.1f}% REAL — {OPISY_CZULOSCI[czulosc]}")

    fake = wynik["p_real_filmu"] <= prog
    osoby = wynik["osoby"]
    podejrzane = [t for t, o in osoby.items() if o["sedzia"] <= prog]
    if fake:
        st.error(f"Co najmniej jedna osoba oceniona jako FAKE ({len(podejrzane)} z {len(osoby)}). "
                 f"Najmniej wiarygodna osoba: {wynik['p_real_filmu'] * 100:.1f}% REAL przy progu "
                 f"{prog * 100:.1f}%.", title="Manipulacja deepfake (FAKE)", icon=":material/gpp_bad:")
    else:
        st.success(f"Wszystkie osoby ocenione jako prawdziwe. Najmniej wiarygodna osoba: "
                   f"{wynik['p_real_filmu'] * 100:.1f}% REAL przy progu {prog * 100:.1f}%.",
                   title="Film prawdziwy (REAL)", icon=":material/verified_user:")

    with st.container(horizontal=True):
        st.metric("Osoby w filmie", len(osoby), border=True)
        st.metric("P(real) filmu", f"{wynik['p_real_filmu'] * 100:.1f}%", border=True,
                  help="Ocena najmniej wiarygodnej osoby (minimum po osobach).")
        st.metric("Próg sędziego", f"{prog * 100:.1f}%", border=True, help=f"Czułość: {czulosc}.")
        st.metric("Czas analizy", f"{wynik['czas_s']:.0f} s", border=True)

    st.subheader("Oceny modeli")
    tabela = pd.DataFrame([{"Osoba": f"Osoba {k + 1}", "Klatek": o["klatki"],
                            **{NAZWY[m]: o[m] for m in wynik["modele"]}, "Sędzia": o["sedzia"],
                            "Werdykt": "FAKE" if o["sedzia"] <= prog else "REAL"}
                           for k, o in enumerate(osoby.values())])
    procent = {NAZWY[m]: st.column_config.ProgressColumn(NAZWY[m], format="percent", min_value=0.0, max_value=1.0,
                                                         help=OPISY[m]) for m in wynik["modele"]}
    st.dataframe(tabela, hide_index=True, alt="P(real) każdej osoby według czterech modeli i sędziego",
                 column_config={**procent, "Sędzia": st.column_config.ProgressColumn(
                     "Sędzia", format="percent", min_value=0.0, max_value=1.0, help="Średnia czterech modeli")})
    st.caption("Wartości to P(real): im bliżej 100%, tym bardziej twarz wygląda na prawdziwą.")

    if wynik.get("folder_twarzy") and os.path.isdir(wynik["folder_twarzy"]):
        st.subheader("Osoby w filmie")
        for k, (tor, o) in enumerate(osoby.items()):
            jest_fake = o["sedzia"] <= prog
            with st.container(border=True):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"**Osoba {k + 1}** · {o['klatki']} klatek z twarzą · sędzia "
                                f"{o['sedzia'] * 100:.1f}% REAL")
                    st.badge("FAKE" if jest_fake else "REAL", color="red" if jest_fake else "green",
                             icon=":material/gpp_bad:" if jest_fake else ":material/verified_user:")
                klatki = miniatury(wynik["folder_twarzy"], tor)
                st.image(klatki, width=96, alt=[f"Osoba {k + 1}, klatka {i + 1}" for i in range(len(klatki))])
                st.caption(" · ".join(f"{NAZWY[m]} {o[m] * 100:.0f}%" for m in wynik["modele"]))
