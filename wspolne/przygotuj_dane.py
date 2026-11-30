import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from podzial_danych import wczytaj_podzial  # noqa: E402
from wycinanie_twarzy import WycinaczTwarzy, wytnij_twarze_z_filmu, FPS_DOMYSLNE  # noqa: E402

ZNACZNIK = ".gotowe"

# Domyślne ścieżki liczone od położenia skryptu (projekt/wspolne/ -> projekt/), więc przycisk Run
# w PyCharm działa bez parametrów i bez ustawiania Working directory.
KATALOG_PROJEKTU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _jesli_istnieje(nazwa):
    sciezka = os.path.join(KATALOG_PROJEKTU, nazwa)
    return sciezka if os.path.isdir(sciezka) else None


def main():
    parser = argparse.ArgumentParser(description="Wycina twarze wg wspólnego podziału.")
    parser.add_argument("--podzial", default=os.path.join(KATALOG_PROJEKTU, "podzial.csv"))
    parser.add_argument("--celeb", default=_jesli_istnieje("Celeb-DF-v2"),
                        help="Katalog Celeb-DF-v2 (ten sam, co przy tworzeniu podziału)")
    parser.add_argument("--ffpp", default=_jesli_istnieje("FaceForensics++_C23"),
                        help="Katalog FaceForensics++ (ten sam, co przy tworzeniu podziału)")
    parser.add_argument("--wyjscie", default=os.path.join(KATALOG_PROJEKTU, "dane_twarze"))
    parser.add_argument("--fps", type=float, default=FPS_DOMYSLNE)
    parser.add_argument("--fazy", default="train,val,test", help="np. 'test' żeby wyciąć tylko test")
    parser.add_argument("--limit", type=int, help="Tylko N pierwszych filmów (do testów)")
    args = parser.parse_args()

    katalogi = {"celeb": args.celeb, "ffpp": args.ffpp}
    print(f"Podział:  {args.podzial}")
    print(f"Celeb-DF: {args.celeb or '-'}")
    print(f"FF++:     {args.ffpp or '-'}")
    print(f"Wyjście:  {args.wyjscie}")
    fazy = set(args.fazy.split(","))
    wiersze = [w for w in wczytaj_podzial(args.podzial) if w["faza"] in fazy]

    brakujace = {w["zbior"] for w in wiersze if not katalogi.get(w["zbior"])}
    if brakujace:
        print(f"[INFO] Pomijam zbiory bez podanego katalogu: {sorted(brakujace)}")
        wiersze = [w for w in wiersze if w["zbior"] not in brakujace]
    if args.limit:
        wiersze = wiersze[:args.limit]

    wycinacz = WycinaczTwarzy()
    print(f"[INFO] Urządzenie: {wycinacz.device}. Filmów do sprawdzenia: {len(wiersze)}")

    start, zrobione, bez_twarzy = time.time(), 0, []
    for i, w in enumerate(wiersze, 1):
        folder = os.path.join(args.wyjscie, w["faza"], w["klasa"], w["id_filmu"])
        if os.path.exists(os.path.join(folder, ZNACZNIK)):
            continue
        film = os.path.join(katalogi[w["zbior"]], w["sciezka"])
        n = wytnij_twarze_z_filmu(film, folder, wycinacz, fps=args.fps)
        if n == 0:
            bez_twarzy.append(w["id_filmu"])
        with open(os.path.join(folder, ZNACZNIK), "w", encoding="utf-8") as f:
            f.write(str(n))
        zrobione += 1
        if zrobione % 25 == 0 or i == len(wiersze):
            tempo = (time.time() - start) / zrobione
            print(f"  {i}/{len(wiersze)}  ({tempo:.2f} s/film, zostało ~{tempo * (len(wiersze) - i) / 60:.0f} min)")

    print(f"\n✅ Gotowe: wycięto {zrobione} nowych filmów do '{args.wyjscie}'.")
    if bez_twarzy:
        print(f"[UWAGA] {len(bez_twarzy)} filmów bez żadnej twarzy (puste foldery), np. {bez_twarzy[:5]}")


if __name__ == "__main__":
    main()
