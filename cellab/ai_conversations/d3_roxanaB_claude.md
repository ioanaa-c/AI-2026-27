# D3 – conversația cu AI (Roxana B.)

**Asistent:** Claude Code (model Claude Opus 5.5), în extensia VS Code
**Data:** 2026-12-08
**Rolul meu în D3:** scheletul D3, `run_d3.py`, rezultatele, secțiunea D3 din README, `tests/test_run_d3.py`

Scheletul, `run_d3.py`, testul și prima variantă a secțiunii din README au fost făcute anterior (commit-ul
„D3: schelet, run_d3.py, test, secțiunea D3 din README”). Conversația de mai jos este verificarea finală,
după ce s-au unit modulele colegelor (`ml/dataset.py`, `ml/model.py`, `ml/train.py`, `ml/evaluate.py`).

---

## 1. Cererea mea

> CONTEXT COMUN – CelLab, Deliverable 3 (Python 3.11+, numpy, PyTorch CPU, matplotlib, pytest)
> *(contractul comun: formatul datasetului `data/gol_v1.npz`, semnăturile din `ml/dataset.py`,
> `ml/model.py`, `ml/train.py`, `ml/evaluate.py`, `run_d3.py`)*
>
> Sarcina mea: scheletul D3, run_d3.py, rezultatele și secțiunea D3 din README.
> 1. Schelet: ml/__init__.py, foldere data/, models/, results/ (cu .gitkeep), torch și matplotlib în
>    requirements.txt, în .gitignore: results/tmp_*, data/*_tmp*.
> 2. run_d3.py: încarcă gol_v1 (sau gol_tiny cu --quick); experimente hidden în [2, 8, 32] și
>    hidden 32 cu max_train în [200, 2000, toate]; train → save_model → evaluate → rollout → pattern_checks;
>    baseline_copy și baseline_dead; scrie config.json, metrics.json, history.csv, summary.md, loss.png,
>    rollout.png; argumente --quick, --epochs, --out.
> 3. Secțiunea „Deliverable 3” în README.
> 4. tests/test_run_d3.py.
>
> **Poți verifica funcționalitățile de până acum, dacă tot este în regulă, dacă mai e ceva de făcut?**

## 2. Ce a verificat asistentul

| Verificare | Rezultat |
|---|---|
| `ml/__init__.py`, `data/`, `models/`, `results/` cu `.gitkeep` | există |
| `torch`, `matplotlib` în `requirements.txt` (cu nota despre varianta CPU) | da |
| `results/tmp_*`, `data/*_tmp*` în `.gitignore` (cel din rădăcina repo-ului) | da |
| `run_d3.py` folosește modulele reale (nu mai are înlocuitori) | da; înlocuitorii sunt doar în teste |
| `tests/test_run_d3.py` testează și cu modulele reale | da (`test_quick_run_real`) |

**Problemă de mediu:** Python-ul implicit (3.15) nu avea `torch`. Asistentul a creat un mediu virtual
`.venv/` (ignorat de git) și a instalat:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r cellab/requirements.txt
```

(torch 2.15.0+cpu, matplotlib 3.11.2)

**Teste:** `pytest` din `cellab/` → **219 passed** (34 s).

## 3. Rularea experimentelor cu modulele finale

`python run_d3.py` → `results/2026-12-08_16-45-45/` (~6 minute), cu toate cele 6 fișiere
(config.json, metrics.json, history.csv, summary.md, loss.png, rollout.png) și 5 modele în `models/`.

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

`python run_d3.py --quick` (gol_tiny, 150 de epoci) → ~28 s. Aici `h2` (74%) și `h8` (84%) **nu** reușesc,
iar `h32` ajunge la 100%.

Asistentul a verificat vizual și graficele `loss.png` și `rollout.png`.

## 4. Ce era greșit / neactualizat și s-a corectat în README

1. **Comenzile de generare a datasetului** nu corespundeau fișierelor existente: README spunea
   `n_traj=400, steps=25, seed=0`, dar `data/gol_v1.json` arată `n_traj=600, steps=40, seed=2026`
   (iar `gol_tiny`: `n_traj=10, steps=20`). Corectat; adăugată și statistica datasetului
   (19 075 / 2 400 / 2 393 perechi, 96 duplicate și 36 de table goale eliminate, ~17% celule vii).
2. **Tabelul provizoriu** (obținut cu module `ml/` provizorii) → înlocuit cu cel real; nota „PROVIZORIU” eliminată.
3. **Interpretarea** s-a schimbat: varianta veche spunea că `hidden=2` nu are destulă capacitate.
   Cu datele reale, `h2` (29 de parametri) ajunge la 100%. Concluzia nouă: mărimea rețelei schimbă viteza
   de învățare (val_loss ~7·10⁻³ pentru h2 vs ~3·10⁻⁶ pentru h32 la 20 de epoci), iar cantitatea de date
   contează mai mult (200 de exemple → „prezice mort”, 2 000 → 100%).
4. **Cifre mărunte:** ~83% celule moarte (nu ~80%), ~6 minute pentru rularea completă (nu ~2),
   ~30 s pentru `--quick`.

## 5. Cererea a doua

> da, oferă-mi un commit și să îmi dai și un AI usage, adică conversația cu tine de până acum

Asistentul a scris acest fișier și a făcut commit-ul pe ramura `d3/rezultate` (README, rezultatele,
modelele și conversația), fără push.

## Ce am învățat / observații

- Rezultatele provizorii (cu module scrise după contract) pot da concluzii diferite de cele finale:
  e important să refacem rularea și interpretarea după integrare.
- Documentația trebuie verificată față de metadatele reale (`gol_v1.json`), nu față de ce plănuisem.
- Rezultatul cel mai interesant: regula Game of Life poate fi învățată exact de o rețea cu doar
  29 de parametri, dacă are destule date.
