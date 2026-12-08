# CelLab

Aplicație care primește descrierea unui automat celular în limbaj natural, o validează, simulează generațiile următoare și răspunde la întrebări despre evoluția lumii.

> Stadiu: Deliverable 1 – echipa și direcția tehnică.

## Echipa

| Membru | Arie | Responsabilități |
| --- | --- | --- |
| Fichioș Alexia | Motor + analiză | simulator, interpretorul de reguli, cele 5 întrebări |
| Căprariu Ioana | Parsare NL + validare | schema spec-ului, LLM, validare, mesaje de eroare |
| Basarab Roxana-Ioana | GUI + stocare | Streamlit, vizualizare, salvare / încărcare experimente |
| Rendiuc Ioana | Lumi inițiale + automate 1D + ML | generarea lumii inițiale, Rule 30, dataset, rețeaua neuronală |

**De ce așa:** fiecare arie corespunde unei componente separate din arhitectură, deci putem lucra în paralel fără să ne blocăm una pe alta.

## Arhitectură

```
descriere text ──▶ [Parser NL] ──▶ spec JSON ──┐
                                               ├──▶ [Motor] ──▶ generații ──▶ [Analiză] ──▶ răspunsuri
lume inițială (manuală / aleatoare) ───────────┘
                         [Interfață + Stocare] leagă totul și salvează experimentele
```

Componentele comunică doar prin **spec-ul JSON** (descrierea automatului), **lumea inițială** și **lista de generații**.

**De ce așa:** fiecare componentă poate fi scrisă și testată separat. De exemplu, motorul poate fi testat cu un spec scris de mână înainte să existe parserul.

## Decizii tehnice

### Limbaj: Python 3.11+

**De ce:** are cele mai bune biblioteci pentru tot ce ne trebuie (calcul numeric, interfață, rețele neuronale).

### Grila: matrice `numpy`

- Fiecare tip de celulă primește un cod întreg (de ex. `0 = DEAD`, `1 = ALIVE`).
- Lumea este mereu o matrice 2D. Un automat 1D (Rule 30) este o matrice cu un singur rând (1 × W); istoricul generațiilor, pus rând sub rând, formează imaginea 2D afișată.

**De ce:** operațiile pe toată matricea deodată sunt mult mai rapide decât buclele Python, ceea ce contează când generăm multe generații pentru dataset. Numărarea celulelor de un tip devine o singură linie: `np.count_nonzero(grid == X)`. Tratând 1D ca un caz particular de 2D, motorul, stocarea și analiza rămân aceleași.

### Lumea inițială

Utilizatorul alege una din variante:

- **manuală**: desenată în interfață, lipită ca text (un caracter per celulă) sau încărcată dintr-un fișier;
- **aleatoare**: o densitate pentru fiecare tip de celulă și un seed (de ex. 30% `ALIVE`, restul `DEAD`, seed 42);
- **predefinită**: tipare simple, de exemplu o singură celulă în centru (Crystal Growth, Rule 30).

**De ce:** enunțul cere ca lumea inițială să poată fi „setată sau generată după reguli”. Seed-ul face ca o lume aleatoare să poată fi regenerată identic, deci un experiment salvat se poate repeta exact.

### Descrierea automatului: spec JSON

Un automat este descris prin stări, vecinătate, comportament la margine și reguli. Exemplu pentru Game of Life:

```json
{
  "name": "Game of Life",
  "kind": "neighbour_count",
  "grid": { "rows": 50, "cols": 50, "boundary": "toroidal" },
  "states": ["DEAD", "ALIVE"],
  "neighborhood": "moore",
  "rules": [
    { "from": "DEAD",  "to": "ALIVE", "if": { "count": "ALIVE", "in": [3] } },
    { "from": "ALIVE", "to": "DEAD",  "if": { "count": "ALIVE", "not_in": [2, 3] } }
  ],
  "otherwise": "unchanged"
}
```

Câmpul `kind` spune ce tip de reguli are automatul. Fiecare tip are propriul format de reguli, verificat separat:

| `kind` | Automate | Ce conțin regulile |
| --- | --- | --- |
| `neighbour_count` | Game of Life, Brian's Brain, Forest Fire, Cyclic CA, Crystal Growth | „celula de tip X devine Y dacă numărul vecinilor de tip Z este în mulțimea …”, opțional cu o probabilitate |
| `lookup_1d` | Rule 30 și celelalte automate elementare | tabelul celor 8 combinații (stânga, centru, dreapta) → noua valoare |
| `agent` | Langton's Ant (dacă avem timp) | poziția și direcția agentului + ce face pe fiecare culoare de celulă (întoarce, schimbă culoarea, avansează) |

**De ce JSON:** e ușor de citit de om, ușor de validat automat și ușor de salvat. Parserul NL are o „țintă” clară: trebuie doar să producă acest JSON. Pentru un automat nou din aceeași familie nu scriem cod nou, doar un spec nou.

**De ce câmpul `kind`:** un agent cu poziție și direcție nu poate fi exprimat ca „numără vecinii”, iar un tabel 1D nu are nevoie de vecinătate 2D. În loc să forțăm totul într-un singur format, fiecare familie are formatul ei, iar validatorul știe ce să ceară pentru fiecare.

**Automatele cu probabilități** (de ex. Forest Fire cu aprindere aleatoare) rulează cu un **seed fix**, ca o rulare să poată fi repetată exact. Vezi mai jos ce întrebări au sens pentru ele.

### Parsarea limbajului natural: hibrid (LLM local + validare)

| Variantă | Avantaje | Dezavantaje |
| --- | --- | --- |
| Parser pe reguli (regex / gramatică) | determinist, explicabil | acoperă doar formulările prevăzute |
| Doar LLM → JSON | înțelege formulări variate | poate genera JSON greșit, fără verificare |
| **Hibrid (ales)** | LLM-ul generează JSON-ul, iar `pydantic` îl validează; la eroare, utilizatorul primește un mesaj clar | puțin mai mult de implementat |

**Ce LLM:** un model open-source mic, rulat **local** cu [Ollama](https://ollama.com). Modelul exact îl alegem la prototip (L8), comparând câteva modele mici pe exemplele noastre.

**De ce:** un parser doar pe reguli ar eșua la orice formulare la care nu ne-am gândit, iar un LLM singur poate inventa reguli. Validarea cu `pydantic` prinde greșelile și dă mesaje clare (stare necunoscută, regulă lipsă), cerute explicit în enunț. Un model local nu are nevoie de internet, cont sau cheie API, deci demonstrația de la prezentare nu depinde de rețeaua din sală.

### Răspunsul la întrebări

| Întrebare | Cum o rezolvăm |
| --- | --- |
| Starea după N iterații | se rulează N pași |
| Când ajunge într-o stare stabilă | prima generație identică cu cea anterioară |
| Apare o anumită configurație | potrivire exactă cu toată grila sau cu un tipar mai mic căutat în orice poziție (fereastră glisantă) |
| Câte celule de tip X după N iterații | `np.count_nonzero(grid == X)` pe generația N |
| Intră într-un ciclu | salvăm un hash al fiecărei stări; un hash care reapare înseamnă ciclu, iar diferența de generații dă lungimea lui |

Precizări:

- **Ce înseamnă „stare”.** Pentru automatele obișnuite, starea este grila. Pentru `agent`, starea este grila plus poziția și direcția agentului, iar hash-ul le include pe toate. Altfel o grilă identică cu furnica în alt loc ar fi luată greșit drept ciclu.
- **Stabilitate și cicluri doar la automatele deterministe.** La un automat cu probabilități, o grilă care reapare nu garantează un ciclu, pentru că pasul următor folosește alte numere aleatoare. Din același motiv, o generație neschimbată nu garantează stabilitatea. Pentru ele răspundem la întrebările 1, 3 și 4 (pentru seed-ul dat), iar la 2 și 5 aplicația explică de ce nu se pot decide.
- **Automate 1D.** Starea este rândul curent. Stabil = rândul nu se mai schimbă; ciclu = un rând deja văzut reapare. Pe un rând finit (margine fixă sau circulară) numărul de rânduri posibile e finit, deci și aici ciclul apare garantat.
- **Configurații:** căutăm doar potrivire exactă, în orice poziție (translații). Rotirile și oglindirile nu sunt căutate.

**De ce hash-uri:** comparăm un număr scurt în loc de grile întregi, deci detectarea ciclurilor rămâne rapidă și la simulări lungi. Un automat determinist pe o grilă finită are un număr finit de stări posibile, deci ajunge sigur, la un moment dat, într-o stare deja văzută: întrebarea despre ciclu are mereu răspuns.

**De ce fără rotiri:** enunțul întreabă dacă „o anumită configurație” apare, iar o configurație rotită e alta. Căutarea pe translații acoperă cazul util (un tipar care se deplasează pe grilă) fără să complice analiza.

### Stocare: JSON + `.npz` + SQLite

- spec-ul, lumea inițială (sau densitățile + seed-ul) și parametrii simulării: JSON;
- generațiile: un fișier `.npz` comprimat (opțional doar fiecare a k-a generație);
- lista experimentelor (automat, dată, parametri, fișier): SQLite.

**De ce:** `.npz` salvează direct matricile `numpy`, fără conversii, și ocupă puțin. Am renunțat la HDF5 pentru că e mai complicat decât avem nevoie, iar CSV ar fi mare și lent. SQLite e inclus în Python, nu necesită server și ne permite să regăsim experimentele vechi.

### Interfață: Streamlit

| Opțiune | Comentariu |
| --- | --- |
| **Streamlit (ales)** | cea mai rapidă de făcut, scrisă integral în Python |
| PySide6 / PyQt | aplicație desktop, mult mai mult cod pentru layout |
| FastAPI + frontend JS | cel mai frumos rezultat, dar încă un limbaj și un frontend separat |

**De ce:** avem nevoie de o casetă de text, câțiva parametri, o grilă afișată și un slider prin generații, iar Streamlit le oferă gata făcute. Timpul economisit merge în motor și parser, care contează mai mult la notare. Dezavantaj acceptat: animațiile în timp real sunt limitate, așa că navigăm generațiile cu un slider.

### Rețea neuronală (Deliverable 3): PyTorch

Motorul generează un dataset de perechi `(generația t, generația t+1)`, iar o rețea convoluțională mică învață să prezică generația următoare. Începem cu Game of Life.

**De ce:** regula unui automat celular e locală (depinde doar de vecini), exact ce modelează o rețea convoluțională. Game of Life e un punct de pornire bun pentru că se știe că poate fi învățat. PyTorch primește direct array-urile `numpy`, fără pas de conversie.

## Ce construim (scope)

| Prioritate | Automate | De ce |
| --- | --- | --- |
| Obligatoriu | Game of Life, Brian's Brain, Forest Fire (determinist), Cyclic CA, Crystal Growth | toate sunt `neighbour_count`, deci un singur interpretor le acoperă |
| Obligatoriu | Rule 30 și automatele elementare (`lookup_1d`), Forest Fire cu probabilități, Langton's Ant (`agent`) | fiecare cere un tip de spec în plus; le adăugăm după ce baza funcționează |

Pentru toate automatele obligatorii acoperim toate cele 5 întrebări, plus interfața, lumea inițială și salvarea / încărcarea.

## Calendar

| Laborator | Ce avem gata |
| --- | --- |
| L3 | Deliverable 1: echipa, deciziile din acest README, repo-ul |
| L6 | Deliverable 2: spec JSON + validator, motor `neighbour_count`, lume inițială manuală / aleatoare, salvare / încărcare, întrebările 1 și 4 |
| L8 | interfață funcțională, toate cele 5 întrebări, **prototip de parser NL** (LLM local + validare) pentru propoziții simple de tip „numără vecinii” |
| L11 | Deliverable 3: dataset + rețea neuronală; Rule 30 |
| L13 | Deliverable 4: parser complet (formulări variate, mesaje de eroare, testat pe un set de descrieri) |
| L14 | prezentarea finală, documentație completă |

**De ce prototipul de parser la L8:** descrierea în limbaj natural e cerința centrală a proiectului. Dacă am începe-o abia după L11 și ceva ar întârzia, am risca exact partea esențială. Cu un prototip devreme aflăm din timp dacă modelul local e suficient de bun.

## Mod de lucru

- Cod pe GitHub: un branch per sarcină, unite în `main` prin pull request revizuit de altă colegă.
- Toate conversațiile cu asistenții AI se salvează în `ai_conversations/`, cerință obligatorie la predare.

## Structura repository-ului (planificată)

```
cellab/
├── README.md
├── requirements.txt
├── src/
│   ├── engine/        # grila și aplicarea regulilor
│   ├── world/         # lumea inițială: manuală, aleatoare, predefinită
│   ├── analysis/      # cele 5 întrebări
│   ├── parser/        # text → spec JSON (LLM local), validare
│   ├── storage/       # salvare / încărcare experimente
│   └── app/           # interfața Streamlit
├── specs/             # automate predefinite (JSON)
├── ml/                # dataset și rețea neuronală
├── tests/
└── ai_conversations/  # interacțiunile cu asistenții AI
```

## Deliverable 3: rețeaua neuronală pentru Game of Life

### Ce am făcut

O rețea convoluțională mică primește generația `t` a unei table Game of Life (32 × 32, toroidală) și prezice generația `t+1`. Motorul din D2 produce datele și dă răspunsul corect cu care comparăm.

| Fișier | Rol |
| --- | --- |
| `ml/dataset.py` | generează perechi `(t, t+1)` cu motorul; train/val/test împărțite **pe traiectorii** |
| `ml/model.py` | `LifeCNN(hidden)`: rețeaua; `predict`, `save_model`, `load_model` |
| `ml/train.py` | `TrainConfig`, `train()`: antrenarea, cu istoricul pe epoci |
| `ml/evaluate.py` | metrici, baseline-uri, rollout, verificarea pe tipare (fără torch) |
| `run_d3.py` | rulează toate experimentele și scrie rezultatele în `results/<data-ora>/` |

**De ce împărțim pe traiectorii:** două generații vecine din aceeași simulare seamănă foarte mult. Dacă una ar fi în train și cealaltă în test, rețeaua ar fi testată pe ceva aproape văzut.

**De ce baseline-uri:** pe o tablă tipică ~83% din celule sunt moarte, deci un model care prezice „tot mort” are deja ~83% acuratețe pe celule. Baseline-urile arată de la ce valoare încolo un rezultat înseamnă ceva.

### Instalare

Din folderul `cellab/`, într-un mediu virtual:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # varianta CPU
pip install -r requirements.txt
```

**De ce varianta CPU:** rețeaua are cel mult ~1 400 de parametri și se antrenează în cel mult 3-4 minute pe procesor. Pe Linux, `pip install torch` simplu descarcă varianta cu CUDA (câțiva GB) de care nu avem nevoie. Pe Windows și macOS, pachetul implicit este deja fără CUDA.

### Generarea datasetului

```bash
python -c "from ml.dataset import build_dataset, save_dataset; d, m = build_dataset('specs/game_of_life.json', n_traj=600, steps=40, size=32, seed=2026); save_dataset(d, m, 'data/gol_v1.npz')"
python -c "from ml.dataset import build_dataset, save_dataset; d, m = build_dataset('specs/game_of_life.json', n_traj=10, steps=20, size=32, seed=2026); save_dataset(d, m, 'data/gol_tiny.npz')"
```

Rezultă `data/gol_v1.npz` (setul complet, cu metadatele în `data/gol_v1.json`) și `data/gol_tiny.npz` (200 de perechi, pentru teste și demo).

`gol_v1`: 600 de traiectorii × 40 de pași, densitate inițială aleasă între 10% și 50%; după eliminarea duplicatelor (96) și a tablelor goale (36) rămân 19 075 / 2 400 / 2 393 perechi (train / val / test, din 480 / 60 / 60 de traiectorii). În medie ~17% din celule sunt vii.

### Rularea experimentelor

```bash
python run_d3.py            # experimentele complete (~6 minute pe un laptop, CPU)
python run_d3.py --quick    # demo de laborator pe gol_tiny (~30 s)
python run_d3.py --epochs 5 --out results/tmp_proba   # tmp_* nu intră în git
pytest tests/test_run_d3.py
```

Experimente: `hidden` ∈ {2, 8, 32} cu toate datele de antrenare; `hidden` = 32 cu `max_train` ∈ {200, 2000, toate}. Pentru fiecare: antrenare → model salvat în `models/` → metrici pe test → rollout pe 20 de table din test, 30 de pași (rețeaua își primește propria predicție) → tipare (blinker, block, glider după 1 și 4 pași). În `results/<data-ora>/` apar `summary.md` (tabelul de mai jos), `metrics.json`, `history.csv`, `config.json`, `loss.png` și `rollout.png`.

### Rezultate

Rulare finală: `results/2026-12-08_16-45-45/` (modele în `models/2026-12-08_16-45-45_*.pt`; grafice: `loss.png`, `rollout.png`).

Date: `gol_v1`, 19 075 / 2 400 / 2 393 perechi (train / val / test), 20 de epoci, seed 0.

| experiment | parametri | cell_acc | board_acc | alive_f1 | pas mediu de divergență | tipare OK |
|---|---|---|---|---|---|---|
| h2 | hidden=2, n_train=19075, 29 param. | 100.00% | 100.00% | 1.000 | > 30 (nu diverge) | 6/6 |
| h8 | hidden=8, n_train=19075, 161 param. | 100.00% | 100.00% | 1.000 | > 30 (nu diverge) | 6/6 |
| h32 | hidden=32, n_train=19075, 1 409 param. | 100.00% | 100.00% | 1.000 | > 30 (nu diverge) | 6/6 |
| h32_n200 | hidden=32, n_train=200, 1 409 param. | 83.81% | 0.00% | 0.000 | 1.0 | 0/6 |
| h32_n2000 | hidden=32, n_train=2000, 1 409 param. | 100.00% | 100.00% | 1.000 | > 30 (nu diverge) | 6/6 |
| baseline_copy | prezice t+1 = t | 85.48% | 0.00% | 0.558 | 1.0 | 3/6 |
| baseline_dead | prezice tot mort | 83.81% | 0.00% | 0.000 | 1.0 | 0/6 |
| motor (referință) | regula exactă | 100.00% | 100.00% | 1.000 | > 30 (nu diverge) | 6/6 |

**Interpretare.**

- Acuratețea pe celule singură înșală: „tot mort” are deja 83.8%, iar „copiază tabla” 85.5%, fără să prezică corect nicio tablă întreagă. De aceea ne uităm în primul rând la `board_acc` și `alive_f1`.
- Regula Game of Life încape într-o rețea foarte mică: cu toate datele, chiar și `hidden` = 2 (29 de parametri) prezice perfect tot setul de test. Mărimea rețelei schimbă viteza de învățare: după 20 de epoci, `val_loss` e ~7·10⁻³ pentru `h2` și ~3·10⁻⁶ pentru `h32` (`loss.png`). Pe `gol_tiny` (160 de perechi, demo `--quick`), `h2` și `h8` nu mai reușesc: o rețea mică are nevoie de mai multe date.
- Cantitatea de date contează mai mult decât mărimea rețelei: cu 200 de exemple, `h32` învață doar „prezice mort” (rezultate identice cu `baseline_dead`); 2 000 de exemple ajung pentru 100%. La același număr de epoci, 200 de exemple înseamnă și mult mai puțini pași de antrenare, deci efectul vine din ambele.
- Rollout-ul arată că modelele perfecte nu acumulează erori nici după 30 de pași, deci au învățat regula exactă, nu o aproximare. `h32_n200` greșește de la primul pas; curba lui crește ușor mai târziu doar pentru că tablele reale se golesc, nu pentru că predicțiile se îmbunătățesc.
- Modelele perfecte trec și testele pe tipare, inclusiv glider-ul care se deplasează: convoluția aplică aceeași regulă în orice poziție, exact ca motorul.
