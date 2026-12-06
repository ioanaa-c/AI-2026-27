from pathlib import Path

import numpy as np
import pytest

from ml.evaluate import (
    _modele,
    baseline_copy,
    baseline_dead,
    engine_predictor,
    evaluate_predictor,
    first_divergence,
    metrics,
    pattern_checks,
    rollout,
)
from src.engine.simulator import run
from src.parser.schema import load_spec
from src.world.initial import random_world

SPEC_PATH = Path(__file__).resolve().parents[1] / "specs" / "game_of_life.json"
N, H, W = 5, 32, 32


@pytest.fixture(scope="module")
def spec():
    return load_spec(SPEC_PATH)


@pytest.fixture(scope="module")
def x(spec):
    return np.stack(
        [random_world(spec, {"ALIVE": 0.3}, seed=s, rows=H, cols=W) for s in range(N)]
    ).astype(np.int8)


@pytest.fixture(scope="module")
def y(spec, x):
    return engine_predictor(spec)(x)


def test_engine_predictor_este_perfect(spec, x, y):
    rezultat = evaluate_predictor(engine_predictor(spec), x, y)
    assert all(valoare == 1.0 for valoare in rezultat.values())


def test_engine_predictor_nu_diverge(spec, x):
    pasi = rollout(engine_predictor(spec), x[0], spec, 10)
    assert len(pasi) == 10
    assert first_divergence(pasi) is None


def test_baseline_dead_are_recall_zero(x, y):
    rezultat = evaluate_predictor(baseline_dead, x, y)
    assert rezultat["alive_recall"] == 0.0
    assert rezultat["alive_precision"] == 0.0
    assert rezultat["alive_f1"] == 0.0
    assert rezultat["cell_accuracy"] < 1.0


def test_baseline_copy_intoarce_intrarea(x):
    assert baseline_copy(x) is x


def test_baseline_copy_diverge_la_primul_pas(spec, x):
    pasi = rollout(baseline_copy, x[0], spec, 5)
    assert first_divergence(pasi) == 1


def test_precision_recall_f1_exemplu_1():
    true = np.array([[[1, 1], [0, 0]]], dtype=np.int8)
    pred = np.array([[[1, 0], [1, 0]]], dtype=np.int8)
    # tp=1, fp=1, fn=1
    rezultat = metrics(pred, true)
    assert rezultat["alive_precision"] == pytest.approx(0.5)
    assert rezultat["alive_recall"] == pytest.approx(0.5)
    assert rezultat["alive_f1"] == pytest.approx(0.5)
    assert rezultat["cell_accuracy"] == pytest.approx(0.5)
    assert rezultat["board_accuracy"] == 0.0


def test_precision_recall_f1_exemplu_2():
    true = np.array([[[1, 1], [1, 0]]], dtype=np.int8)
    pred = np.array([[[1, 0], [0, 0]]], dtype=np.int8)
    # tp=1, fp=0, fn=2
    rezultat = metrics(pred, true)
    assert rezultat["alive_precision"] == pytest.approx(1.0)
    assert rezultat["alive_recall"] == pytest.approx(1 / 3)
    assert rezultat["alive_f1"] == pytest.approx(0.5)


def test_fara_celule_vii_nu_imparte_la_zero():
    gol = np.zeros((2, 4, 4), dtype=np.int8)
    rezultat = metrics(gol, gol)
    assert rezultat["cell_accuracy"] == 1.0
    assert rezultat["alive_precision"] == 0.0
    assert rezultat["alive_recall"] == 0.0
    assert rezultat["alive_f1"] == 0.0


def test_board_accuracy_numara_tablele_perfecte():
    true = np.zeros((4, 3, 3), dtype=np.int8)
    pred = true.copy()
    pred[0, 0, 0] = 1
    assert metrics(pred, true)["board_accuracy"] == pytest.approx(0.75)


def test_o_celula_gresita_scade_cell_accuracy_exact(spec, x, y):
    def predictor_cu_greseala(grids):
        pred = engine_predictor(spec)(grids).copy()
        pred[0, 0, 0] = 1 - pred[0, 0, 0]
        return pred

    rezultat = evaluate_predictor(predictor_cu_greseala, x, y)
    assert rezultat["cell_accuracy"] == pytest.approx(1 - 1 / (N * H * W), abs=1e-12)
    assert rezultat["board_accuracy"] == pytest.approx(1 - 1 / N)


def test_forme_diferite_dau_eroare():
    a = np.zeros((2, 4, 4), dtype=np.int8)
    b = np.zeros((2, 4, 5), dtype=np.int8)
    with pytest.raises(ValueError, match="aceeași formă"):
        metrics(a, b)


def test_forma_2d_da_eroare():
    a = np.zeros((4, 4), dtype=np.int8)
    with pytest.raises(ValueError, match=r"\(N, H, W\)"):
        metrics(a, a)


def test_valori_in_afara_0_1_dau_eroare():
    a = np.zeros((1, 4, 4), dtype=np.int8)
    b = a.copy()
    b[0, 0, 0] = 2
    with pytest.raises(ValueError, match="0 și 1"):
        metrics(b, a)


def test_rollout_cere_k_pozitiv(spec, x):
    with pytest.raises(ValueError, match="k"):
        rollout(engine_predictor(spec), x[0], spec, 0)


def test_pattern_checks_engine_trece_tot(spec):
    rezultat = pattern_checks(engine_predictor(spec), spec)
    assert set(rezultat) == {
        "blinker_1", "blinker_4", "block_1", "block_4", "glider_1", "glider_4",
    }
    assert all(rezultat.values())


def test_pattern_checks_baseline_copy(spec):
    rezultat = pattern_checks(baseline_copy, spec)
    assert rezultat["block_1"] and rezultat["block_4"]
    assert not rezultat["blinker_1"]
    assert not rezultat["glider_1"]


def test_pattern_checks_baseline_dead_pica_tot(spec):
    assert not any(pattern_checks(baseline_dead, spec).values())


# --- Tipare verificate de mână (rezultatul așteptat vine din regulile Game of Life,
# --- nu din motor), ca să prindem greșeli în motor sau în coordonatele tiparelor.

def _celule_vii(grid: np.ndarray) -> set[tuple[int, int]]:
    """Mulțimea coordonatelor (rând, coloană) ale celulelor vii."""
    return {(int(r), int(c)) for r, c in zip(*np.nonzero(grid))}


def test_blinker_dupa_un_pas_verificat_de_mana(spec):
    # orizontal (rândul 10, coloanele 9-11) devine vertical (coloana 10, rândurile 9-11)
    dupa = run(_modele()["blinker"], spec, 1)[1]
    assert _celule_vii(dupa) == {(9, 10), (10, 10), (11, 10)}


def test_block_ramane_neschimbat(spec):
    block = _modele()["block"]
    assert np.array_equal(run(block, spec, 4)[4], block)


def test_glider_dupa_patru_pasi_verificat_de_mana(spec):
    # după 4 pași, glider-ul e același tipar mutat cu 1 rând în jos și 1 coloană la dreapta
    dupa = run(_modele()["glider"], spec, 4)[4]
    assert _celule_vii(dupa) == {(11, 12), (12, 13), (13, 11), (13, 12), (13, 13)}