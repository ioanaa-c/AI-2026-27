"""Evaluarea predictorilor pentru Game of Life (fără torch).

Un predictor este orice funcție f(grids: (N, H, W) int8) -> (N, H, W) int8.
Toate metricile sunt fracții în intervalul [0, 1].
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from src.engine.simulator import run, step
from src.parser.schema import AutomatonSpec

Predictor = Callable[[np.ndarray], np.ndarray]

ALIVE = 1
GRID_SIZE = 32


def _verifica_lot(arr: np.ndarray, nume: str) -> None:
    """Verifică că arr este un lot (N, H, W) nevid, cu valori 0/1."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{nume} trebuie să fie un np.ndarray, nu {type(arr).__name__}.")
    if arr.ndim != 3:
        raise ValueError(f"{nume} trebuie să aibă forma (N, H, W), dar are forma {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{nume} este gol.")
    if not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{nume} trebuie să conțină doar valorile 0 și 1.")


def _verifica_tabla(grid: np.ndarray, nume: str) -> None:
    """Verifică că grid este o tablă 2D cu valori 0/1."""
    if not isinstance(grid, np.ndarray):
        raise TypeError(f"{nume} trebuie să fie un np.ndarray, nu {type(grid).__name__}.")
    if grid.ndim != 2:
        raise ValueError(f"{nume} trebuie să aibă forma (H, W), dar are forma {grid.shape}.")
    if not np.isin(grid, (0, 1)).all():
        raise ValueError(f"{nume} trebuie să conțină doar valorile 0 și 1.")


def _imparte(numarator: float, numitor: float) -> float:
    """Împărțire care întoarce 0.0 când numitorul este 0."""
    if numitor == 0:
        return 0.0
    return float(numarator / numitor)


def metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Calculează acuratețea pe celule/table și precision, recall, F1 pentru celulele vii."""
    _verifica_lot(pred, "pred")
    _verifica_lot(true, "true")
    if pred.shape != true.shape:
        raise ValueError(
            f"pred și true trebuie să aibă aceeași formă, dar sunt {pred.shape} și {true.shape}."
        )

    corect = pred == true
    cell_accuracy = float(corect.mean())
    board_accuracy = float(corect.all(axis=(1, 2)).mean())

    tp = int(((pred == ALIVE) & (true == ALIVE)).sum())
    fp = int(((pred == ALIVE) & (true != ALIVE)).sum())
    fn = int(((pred != ALIVE) & (true == ALIVE)).sum())

    precision = _imparte(tp, tp + fp)
    recall = _imparte(tp, tp + fn)
    f1 = _imparte(2 * precision * recall, precision + recall)

    return {
        "cell_accuracy": cell_accuracy,
        "board_accuracy": board_accuracy,
        "alive_precision": precision,
        "alive_recall": recall,
        "alive_f1": f1,
    }


def baseline_copy(x: np.ndarray) -> np.ndarray:
    """Baseline: prezice că generația următoare este identică cu cea curentă."""
    return x


def baseline_dead(x: np.ndarray) -> np.ndarray:
    """Baseline: prezice că toate celulele sunt moarte."""
    return np.zeros_like(x)


def engine_predictor(spec: AutomatonSpec) -> Predictor:
    """Predictor perfect: aplică motorul (step) pe fiecare tablă din lot."""

    def predictor(grids: np.ndarray) -> np.ndarray:
        if grids.ndim != 3:
            raise ValueError(f"grids trebuie să aibă forma (N, H, W), dar are forma {grids.shape}.")
        if len(grids) == 0:
            return np.empty_like(grids, dtype=np.int8)
        return np.stack([step(grid, spec) for grid in grids]).astype(np.int8)

    return predictor


def evaluate_predictor(f: Predictor, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Evaluează predictorul f pe perechile (x, y)."""
    _verifica_lot(x, "x")
    return metrics(f(x), y)


def rollout(f: Predictor, grid0: np.ndarray, spec: AutomatonSpec, k: int) -> list[dict]:
    """Rulează f pe k pași, hrănindu-l cu propria predicție, și compară cu motorul.

    Întoarce, pentru fiecare pas 1..k: {"step", "cell_accuracy", "identical"}.
    """
    _verifica_tabla(grid0, "grid0")
    if k < 1:
        raise ValueError(f"k trebuie să fie cel puțin 1, dar este {k}.")

    referinta = run(grid0, spec, k)
    curenta = grid0
    rezultat = []
    for pas in range(1, k + 1):
        prezisa = np.asarray(f(curenta[None]))
        if prezisa.shape != (1,) + curenta.shape:
            raise ValueError(
                f"Predictorul trebuie să întoarcă forma {(1,) + curenta.shape}, dar a întors {prezisa.shape}."
            )
        curenta = prezisa[0].astype(np.int8)
        corect = curenta == referinta[pas]
        rezultat.append(
            {
                "step": pas,
                "cell_accuracy": float(corect.mean()),
                "identical": bool(corect.all()),
            }
        )
    return rezultat


def first_divergence(rollout_result: list[dict]) -> int | None:
    """Primul pas la care tabla prezisă diferă de motor, sau None dacă nu diferă niciodată."""
    for rezultat in rollout_result:
        if not rezultat["identical"]:
            return rezultat["step"]
    return None


def _tabla_cu_celule(celule: list[tuple[int, int]]) -> np.ndarray:
    """Construiește o tablă GRID_SIZE x GRID_SIZE cu celulele date vii."""
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int8)
    for rand, coloana in celule:
        grid[rand, coloana] = ALIVE
    return grid


def _modele() -> dict[str, np.ndarray]:
    """Tablele de test: blinker, block și glider, plasate departe de margini."""
    return {
        "blinker": _tabla_cu_celule([(10, 9), (10, 10), (10, 11)]),
        "block": _tabla_cu_celule([(10, 10), (10, 11), (11, 10), (11, 11)]),
        "glider": _tabla_cu_celule([(10, 11), (11, 12), (12, 10), (12, 11), (12, 12)]),
    }


def pattern_checks(f: Predictor, spec: AutomatonSpec) -> dict[str, bool]:
    """Verifică dacă f reproduce motorul pe blinker, block și glider, după 1 și după 4 pași."""
    rezultate = {}
    for nume, grid in _modele().items():
        pasi = rollout(f, grid, spec, 4)
        rezultate[f"{nume}_1"] = pasi[0]["identical"]
        rezultate[f"{nume}_4"] = pasi[3]["identical"]
    return rezultate
