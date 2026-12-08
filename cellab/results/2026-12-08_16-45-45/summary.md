# D3 – rezultate (2026-12-08_16-45-45)

Date: `data\gol_v1.npz` · train 19075 / val 2400 / test 2393 perechi · 20 epoci · seed 0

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

**Legendă.** `cell_acc` = procentul de celule prezise corect pe test; `board_acc` = procentul de
table prezise perfect (toate cele 32×32 celule); `alive_f1` = cât de bine sunt prinse celulele vii
(1 = perfect). Pasul de divergență = primul pas din rollout (pe 20 table din test, 30 pași,
rețeaua primind propria predicție) la care apare o celulă greșită; o tablă care nu greșește
deloc se numără 31. `tipare OK` = verificări reușite din blinker/block/glider după 1 și 4 pași.
Experimentul `h32` este comun celor două serii (hidden 32, toate datele de antrenare).
