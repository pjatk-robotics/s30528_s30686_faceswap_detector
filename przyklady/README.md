# Przykładowe filmy

> **Same filmy nie są w repozytorium** — zbiory Celeb-DF, FaceForensics++, DFD i DFDC mają licencje zabraniające publicznego rozpowszechniania. Filmy są przekazywane osobno; wystarczy wgrać je do folderów `przyklady/<zbiór>/` pod nazwami z tabel poniżej.

56 filmów z pięciu zbiorów. Każdy ma podany wynik przy obu czułościach aplikacji: **standardowej** (próg sędziego 52.1% REAL, użyty w pracy) i **wysokiej** (próg 70.7% REAL).

- **Celeb-DF, FaceForensics++** — części testowe (osoby i filmy, których modele nie widziały w treningu); **DFD** — zbiór testowy pracy.
- **DFDC, HiDF** — dodatkowe zbiory zewnętrzne z innymi i nowszymi metodami fałszowania, nieużywane ani w treningu, ani przy doborze progów. Na nich najlepiej widać sens wysokiej czułości: standardowa przepuszcza tam ponad połowę fałszywek.

Kategorie: **p/p** — prawdziwy uznany za prawdziwy, **p/f** — prawdziwy uznany za fałszywkę (fałszywy alarm), **f/p** — fałszywka uznana za prawdziwą (przeoczona), **f/f** — fałszywka wykryta. Prefiks nazwy pliku (np. `p-f_1__`) oznacza kategorię przy czułości standardowej.

Wyniki sprawdzono programem `analizuj_film.py` — są identyczne z ewaluacją w pracy.

Sprawdzenie: `streamlit run aplikacja.py`, wskazanie filmu i przełączanie czułości (albo `python analizuj_film.py przyklady/DFDC/<plik>.mp4 --czulosc wysoka`).

## Liczba przykładów

| Zbiór | Czułość | p/p | p/f | f/p | f/f |
|---|---|---|---|---|---|
| Celeb-DF | standardowa | 4 | 2 | 1 | 2 |
| Celeb-DF | wysoka | 2 | 4 | 0 | 3 |
| FaceForensics++ | standardowa | 4 | 2 | 3 | 2 |
| FaceForensics++ | wysoka | 2 | 4 | 2 | 3 |
| DFD | standardowa | 4 | 2 | 4 | 2 |
| DFD | wysoka | 2 | 4 | 2 | 4 |
| DFDC | standardowa | 4 | 2 | 4 | 2 |
| DFDC | wysoka | 2 | 4 | 2 | 4 |
| HiDF | standardowa | 4 | 2 | 4 | 2 |
| HiDF | wysoka | 2 | 4 | 2 | 4 |

Jedyny brak wynika z danych, a nie z doboru: w Celeb-DF wśród 477 fałszywek, których modele nie widziały w treningu (test i walidacja), przy czułości standardowej przeoczona jest tylko jedna, a przy wysokiej — żadna.

Filmy oznaczone „← zmiana” zmieniają werdykt po przełączeniu czułości: przy wysokiej czułości przeoczone fałszywki (f/p → f/f) zostają wykryte, ale część prawdziwych filmów (p/p → p/f) zostaje oznaczona jako FAKE.

## Celeb-DF

| Plik | Osób | Sędzia P(real) | LSTM | RGB | DCT | CLIP | Czułość standardowa | Czułość wysoka |
|---|---|---|---|---|---|---|---|---|
| `f-f_1__id28_id26_0000.mp4` | 2 | **7.3%** | 1% | 6% | 14% | 8% | f/f FAKE ✔ | f/f FAKE ✔ |
| `f-f_2__id21_id2_0002.mp4` | 1 | **8.5%** | 1% | 7% | 13% | 12% | f/f FAKE ✔ | f/f FAKE ✔ |
| `f-p_1__id17_id1_0000.mp4` | 1 | **54.1%** | 8% | 65% | 71% | 73% | f/p REAL ✘ (przeoczona) | f/f FAKE ✔ **← zmiana** |
| `p-f_1__00281.mp4` | 1 | **45.3%** | 5% | 52% | 47% | 77% | p/f FAKE ✘ (fałszywy alarm) | p/f FAKE ✘ (fałszywy alarm) |
| `p-f_2__00048.mp4` | 1 | **43.9%** | 12% | 14% | 81% | 69% | p/f FAKE ✘ (fałszywy alarm) | p/f FAKE ✘ (fałszywy alarm) |
| `p-p_1__id2_0002.mp4` | 1 | **94.1%** | 96% | 95% | 96% | 89% | p/p REAL ✔ | p/p REAL ✔ |
| `p-p_2__id13_0011.mp4` | 1 | **87.9%** | 96% | 68% | 93% | 94% | p/p REAL ✔ | p/p REAL ✔ |
| `p-p_3__id32_0006.mp4` | 1 | **68.5%** | 98% | 35% | 62% | 78% | p/p REAL ✔ | p/f FAKE ✘ (fałszywy alarm) **← zmiana** |
| `p-p_4__id23_0001.mp4` | 1 | **69.1%** | 99% | 49% | 74% | 55% | p/p REAL ✔ | p/f FAKE ✘ (fałszywy alarm) **← zmiana** |

## FaceForensics++

| Plik | Osób | Sędzia P(real) | LSTM | RGB | DCT | CLIP | Czułość standardowa | Czułość wysoka |
|---|---|---|---|---|---|---|---|---|
| `f-f_1__Face2Face_253_183.mp4` | 1 | **20.7%** | 1% | 7% | 22% | 53% | f/f FAKE ✔ | f/f FAKE ✔ |
| `f-f_2__FaceShifter_625_650.mp4` | 1 | **14.7%** | 2% | 7% | 4% | 46% | f/f FAKE ✔ | f/f FAKE ✔ |
| `f-p_1__NeuralTextures_227_169.mp4` | 1 | **75.0%** | 81% | 75% | 62% | 81% | f/p REAL ✘ (przeoczona) | f/p REAL ✘ (przeoczona) |
| `f-p_2__FaceSwap_818_820.mp4` | 1 | **55.8%** | 91% | 27% | 70% | 36% | f/p REAL ✘ (przeoczona) | f/f FAKE ✔ **← zmiana** |
| `f-p_3__NeuralTextures_592_500.mp4` | 1 | **77.2%** | 96% | 89% | 67% | 57% | f/p REAL ✘ (przeoczona) | f/p REAL ✘ (przeoczona) |
| `p-f_1__original_922.mp4` | 2 | **47.5%** | 82% | 53% | 17% | 38% | p/f FAKE ✘ (fałszywy alarm) | p/f FAKE ✘ (fałszywy alarm) |
| `p-f_2__original_734.mp4` | 1 | **27.2%** | 36% | 36% | 7% | 30% | p/f FAKE ✘ (fałszywy alarm) | p/f FAKE ✘ (fałszywy alarm) |
| `p-p_1__original_966.mp4` | 1 | **91.7%** | 96% | 95% | 95% | 80% | p/p REAL ✔ | p/p REAL ✔ |
| `p-p_2__original_143.mp4` | 1 | **90.9%** | 96% | 89% | 96% | 82% | p/p REAL ✔ | p/p REAL ✔ |
| `p-p_3__original_699.mp4` | 1 | **54.5%** | 94% | 20% | 47% | 57% | p/p REAL ✔ | p/f FAKE ✘ (fałszywy alarm) **← zmiana** |
| `p-p_4__original_043.mp4` | 1 | **53.2%** | 52% | 33% | 37% | 90% | p/p REAL ✔ | p/f FAKE ✘ (fałszywy alarm) **← zmiana** |

## DFD

| Plik | Osób | Sędzia P(real) | LSTM | RGB | DCT | CLIP | Czułość standardowa | Czułość wysoka |
|---|---|---|---|---|---|---|---|---|
| `f-f_1__26_12__kitchen_pan__BFBNM8FR.mp4` | 1 | **7.1%** | 7% | 8% | 11% | 2% | f/f FAKE ✔ | f/f FAKE ✔ |
| `f-f_2__02_27__walking_and_outside_surprised__UGO2181S.mp4` | 3 | **10.8%** | 5% | 7% | 15% | 16% | f/f FAKE ✔ | f/f FAKE ✔ |
| `f-p_1__21_09__hugging_happy__Z8H2TRCI.mp4` | 2 | **56.1%** | 58% | 85% | 48% | 33% | f/p REAL ✘ (przeoczona) | f/f FAKE ✔ **← zmiana** |
| `f-p_2__26_12__outside_talking_still_laughing__LI63E4TS.mp4` | 1 | **64.5%** | 65% | 43% | 90% | 60% | f/p REAL ✘ (przeoczona) | f/f FAKE ✔ **← zmiana** |
| `f-p_3__03_06__kitchen_pan__2XWC5JED.mp4` | 1 | **76.4%** | 93% | 77% | 62% | 74% | f/p REAL ✘ (przeoczona) | f/p REAL ✘ (przeoczona) |
| `f-p_4__25_21__walking_outside_cafe_disgusted__2R46UX3R.mp4` | 1 | **83.6%** | 85% | 87% | 76% | 86% | f/p REAL ✘ (przeoczona) | f/p REAL ✘ (przeoczona) |
| `p-f_1__20__secret_conversation.mp4` | 2 | **49.2%** | 14% | 68% | 23% | 91% | p/f FAKE ✘ (fałszywy alarm) | p/f FAKE ✘ (fałszywy alarm) |
| `p-f_2__11__walk_down_hall_angry.mp4` | 1 | **41.4%** | 9% | 42% | 58% | 56% | p/f FAKE ✘ (fałszywy alarm) | p/f FAKE ✘ (fałszywy alarm) |
| `p-p_1__22__kitchen_pan.mp4` | 1 | **87.5%** | 98% | 88% | 76% | 88% | p/p REAL ✔ | p/p REAL ✔ |
| `p-p_2__12__outside_talking_pan_laughing.mp4` | 1 | **95.0%** | 97% | 95% | 95% | 93% | p/p REAL ✔ | p/p REAL ✔ |
| `p-p_3__04__talking_angry_couch.mp4` | 1 | **59.4%** | 65% | 73% | 31% | 69% | p/p REAL ✔ | p/f FAKE ✘ (fałszywy alarm) **← zmiana** |
| `p-p_4__16__talking_against_wall.mp4` | 1 | **57.8%** | 67% | 18% | 75% | 70% | p/p REAL ✔ | p/f FAKE ✘ (fałszywy alarm) **← zmiana** |

## DFDC

| Plik | Osób | Sędzia P(real) | LSTM | RGB | DCT | CLIP | Czułość standardowa | Czułość wysoka |
|---|---|---|---|---|---|---|---|---|
| `f-f_1__bnbuonyoje.mp4` | 1 | **26.8%** | 16% | 14% | 45% | 31% | f/f FAKE ✔ | f/f FAKE ✔ |
| `f-f_2__eiwopxzjfn.mp4` | 1 | **42.8%** | 8% | 42% | 27% | 94% | f/f FAKE ✔ | f/f FAKE ✔ |
| `f-p_1__cyclgfjdrv.mp4` | 1 | **63.6%** | 68% | 94% | 68% | 25% | f/p REAL ✘ (przeoczona) | f/f FAKE ✔ **← zmiana** |
| `f-p_2__dqswpjoepo.mp4` | 1 | **65.2%** | 97% | 48% | 25% | 90% | f/p REAL ✘ (przeoczona) | f/f FAKE ✔ **← zmiana** |
| `f-p_3__ehdkmxgtxh.mp4` | 2 | **72.2%** | 62% | 92% | 52% | 83% | f/p REAL ✘ (przeoczona) | f/p REAL ✘ (przeoczona) |
| `f-p_4__brhalypwoo.mp4` | 1 | **78.1%** | 89% | 65% | 74% | 84% | f/p REAL ✘ (przeoczona) | f/p REAL ✘ (przeoczona) |
| `p-f_1__dzyuwjkjui.mp4` | 1 | **43.3%** | 18% | 23% | 38% | 95% | p/f FAKE ✘ (fałszywy alarm) | p/f FAKE ✘ (fałszywy alarm) |
| `p-f_2__ehccixxzoe.mp4` | 3 | **49.6%** | 12% | 51% | 53% | 82% | p/f FAKE ✘ (fałszywy alarm) | p/f FAKE ✘ (fałszywy alarm) |
| `p-p_1__dbtbbhakdv.mp4` | 1 | **58.0%** | 21% | 91% | 49% | 71% | p/p REAL ✔ | p/f FAKE ✘ (fałszywy alarm) **← zmiana** |
| `p-p_2__dhxctgyoqj.mp4` | 2 | **62.9%** | 22% | 68% | 69% | 93% | p/p REAL ✔ | p/f FAKE ✘ (fałszywy alarm) **← zmiana** |
| `p-p_3__dhcndnuwta.mp4` | 2 | **72.4%** | 98% | 69% | 43% | 79% | p/p REAL ✔ | p/p REAL ✔ |
| `p-p_4__bddjdhzfze.mp4` | 1 | **86.1%** | 94% | 79% | 83% | 88% | p/p REAL ✔ | p/p REAL ✔ |

## HiDF

| Plik | Osób | Sędzia P(real) | LSTM | RGB | DCT | CLIP | Czułość standardowa | Czułość wysoka |
|---|---|---|---|---|---|---|---|---|
| `f-f_1__f219_f39695.mp4` | 1 | **39.2%** | 3% | 66% | 58% | 30% | f/f FAKE ✔ | f/f FAKE ✔ |
| `f-f_2__c14554_f33353.mp4` | 1 | **21.8%** | 1% | 9% | 15% | 62% | f/f FAKE ✔ | f/f FAKE ✔ |
| `f-p_1__c01124_c20141.mp4` | 1 | **65.2%** | 98% | 56% | 46% | 61% | f/p REAL ✘ (przeoczona) | f/f FAKE ✔ **← zmiana** |
| `f-p_2__f239_f00478.mp4` | 1 | **61.7%** | 11% | 93% | 92% | 51% | f/p REAL ✘ (przeoczona) | f/f FAKE ✔ **← zmiana** |
| `f-p_3__c13818_c23448.mp4` | 1 | **76.0%** | 97% | 82% | 43% | 82% | f/p REAL ✘ (przeoczona) | f/p REAL ✘ (przeoczona) |
| `f-p_4__c16048_f26205.mp4` | 1 | **72.8%** | 95% | 95% | 64% | 36% | f/p REAL ✘ (przeoczona) | f/p REAL ✘ (przeoczona) |
| `p-f_1__c01878.mp4` | 1 | **50.7%** | 4% | 74% | 59% | 65% | p/f FAKE ✘ (fałszywy alarm) | p/f FAKE ✘ (fałszywy alarm) |
| `p-f_2__c07950.mp4` | 1 | **50.5%** | 89% | 22% | 49% | 42% | p/f FAKE ✘ (fałszywy alarm) | p/f FAKE ✘ (fałszywy alarm) |
| `p-p_1__c06880.mp4` | 1 | **59.3%** | 45% | 38% | 74% | 80% | p/p REAL ✔ | p/f FAKE ✘ (fałszywy alarm) **← zmiana** |
| `p-p_2__c02864.mp4` | 1 | **67.8%** | 84% | 81% | 19% | 87% | p/p REAL ✔ | p/f FAKE ✘ (fałszywy alarm) **← zmiana** |
| `p-p_3__c01867.mp4` | 1 | **87.5%** | 95% | 94% | 95% | 67% | p/p REAL ✔ | p/p REAL ✔ |
| `p-p_4__c13040.mp4` | 1 | **75.3%** | 92% | 42% | 78% | 89% | p/p REAL ✔ | p/p REAL ✔ |

Oceny modeli dotyczą osoby z najniższą oceną sędziego (to ona decyduje o werdykcie filmu). Źródła: Celeb-DF v2, FaceForensics++ (C23), DeepFakeDetection, próbka DFDC (Deepfake Detection Challenge) — zbiory badawcze, tylko do celów naukowych; HiDF (KDD 2025, licencja CC BY-NC 4.0).
