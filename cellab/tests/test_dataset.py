"""Teste pentru ml/dataset.py. Dataseturile din teste sunt mici și se scriu în tmp_path."""

import json
from pathlib import Path

import numpy as np
import pytest

from ml.dataset import (
    DATA_KEYS,
    SPLITS,
    DatasetError,
    build_dataset,
    load_dataset,
    save_dataset,
)
from src.engine.simulator import step
from src.parser.schema import load_spec

ROOT = Path(__file__).resolve().parent.parent
GOL = ROOT / "specs" / "game_of_life.json"
BRAIN = ROOT / "specs" / "brians_brain.json"
SIZE = 16


def _small(seed=7, n_traj=10, steps=8):
    return build_dataset(GOL, n_traj=n_traj, steps=steps, size=SIZE, seed=seed)


@pytest.fixture(scope="module")
def built():
    return _small()


def _life_next(grid):
    """Regula Game of Life scrisă independent de motor (torus, 8 vecini): B3/S23."""
    g = grid.astype(np.int16)
    n = sum(
        np.roll(np.roll(g, dr, axis=0), dc, axis=1)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr, dc) != (0, 0)
    )
    return ((n == 3) | ((g == 1) & (n == 2))).astype(np.int8)


# ------------------------------------------------------------ format
def test_keys_shapes_and_dtypes(built):
    data, _ = built
    assert tuple(data) == DATA_KEYS
    for s in SPLITS:
        x, y, traj = data[f"x_{s}"], data[f"y_{s}"], data[f"traj_{s}"]
        assert x.dtype == np.int8 and y.dtype == np.int8
        assert traj.dtype == np.int32
        assert x.ndim == 3 and x.shape[1:] == (SIZE, SIZE)
        assert y.shape == x.shape
        assert traj.shape == (len(x),)
        assert len(x) > 0
        assert set(np.unique(x)) <= {0, 1} and set(np.unique(y)) <= {0, 1}


def test_meta_is_consistent_with_data(built):
    data, meta = built
    for key in ("automaton", "spec", "size", "boundary", "n_traj", "steps", "seed",
                "density_range", "pairs", "alive_pct_mean", "duplicates_removed",
                "empty_boards_removed", "date"):
        assert key in meta
    assert meta["automaton"] == "Game of Life"
    assert meta["boundary"] == "toroidal"
    assert meta["size"] == SIZE and meta["n_traj"] == 10 and meta["steps"] == 8
    assert meta["density_range"] == [0.1, 0.5]
    assert meta["pairs"] == {s: len(data[f"x_{s}"]) for s in SPLITS}
    kept = sum(meta["pairs"].values())
    assert kept + meta["duplicates_removed"] + meta["empty_boards_removed"] == meta["pairs_generated"]
    assert meta["pairs_generated"] == 10 * 8
    assert 0 < meta["alive_pct_mean"] < 100
    json.dumps(meta)  # trebuie să se poată scrie ca JSON


# ------------------------------------------------------------ corectitudine
def test_y_is_next_generation_according_to_engine(built):
    data, _ = built
    spec = load_spec(GOL)
    rng = np.random.default_rng(0)
    for s in SPLITS:
        x, y = data[f"x_{s}"], data[f"y_{s}"]
        for i in rng.choice(len(x), size=min(15, len(x)), replace=False):
            assert np.array_equal(step(x[i], spec), y[i]), f"{s}[{i}]: step(x) != y"


def test_y_is_next_generation_according_to_the_rule_itself(built):
    # verificare independentă de motor: B3/S23 pe torus, scrisă aici cu np.roll
    data, _ = built
    for s in SPLITS:
        x, y = data[f"x_{s}"], data[f"y_{s}"]
        for i in range(0, len(x), 7):
            assert np.array_equal(_life_next(x[i]), y[i]), f"{s}[{i}]"


# ------------------------------------------------------------ reproductibilitate
def test_same_seed_gives_identical_dataset():
    (d1, m1), (d2, m2) = _small(seed=11), _small(seed=11)
    assert tuple(d1) == tuple(d2)
    for k in d1:
        assert np.array_equal(d1[k], d2[k]), k
    drop_date = lambda m: {k: v for k, v in m.items() if k != "date"}
    assert drop_date(m1) == drop_date(m2)


def test_different_seed_gives_different_dataset():
    d1, _ = _small(seed=11)
    d2, _ = _small(seed=12)
    assert d1["x_train"].shape != d2["x_train"].shape or not np.array_equal(
        d1["x_train"], d2["x_train"]
    )


# ------------------------------------------------------------ împărțire pe traiectorii
def test_split_is_80_10_10_on_trajectories(built):
    data, meta = built
    assert meta["trajectories"] == {"train": 8, "val": 1, "test": 1}
    for s, n in meta["trajectories"].items():
        assert len(np.unique(data[f"traj_{s}"])) <= n


def test_no_trajectory_in_two_splits(built):
    data, _ = built
    ids = {s: set(data[f"traj_{s}"].tolist()) for s in SPLITS}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    assert set().union(*ids.values()) <= set(range(10))


def test_larger_split_proportions():
    _, meta = build_dataset(GOL, n_traj=50, steps=3, size=SIZE, seed=1)
    assert meta["trajectories"] == {"train": 40, "val": 5, "test": 5}


# ------------------------------------------------------------ duplicate și table goale
def test_no_duplicate_x_anywhere(built):
    data, _ = built
    keys = [row.tobytes() for s in SPLITS for row in data[f"x_{s}"]]
    assert len(keys) == len(set(keys))


def test_empty_boards_at_most_5_percent_and_duplicates_are_removed():
    # densitate mică + multe pași => multe table care se sting și se repetă
    data, meta = build_dataset(GOL, n_traj=30, steps=60, size=8, seed=5)
    n = sum(meta["pairs"].values())
    n_empty = sum(int((~data[f"x_{s}"].any(axis=(1, 2))).sum()) for s in SPLITS)
    assert n_empty <= 0.05 * n
    assert n_empty <= 1  # table goale identice => rămâne cel mult una după dedup
    assert meta["duplicates_removed"] + meta["empty_boards_removed"] > 0
    keys = [row.tobytes() for s in SPLITS for row in data[f"x_{s}"]]
    assert len(keys) == len(set(keys))


# ------------------------------------------------------------ salvare / încărcare
def test_load_of_save_is_identical(built, tmp_path):
    data, meta = built
    path = tmp_path / "sub" / "d.npz"
    save_dataset(data, meta, path)
    assert path.exists() and path.with_suffix(".json").exists()
    loaded = load_dataset(path)
    assert tuple(loaded) == tuple(data)
    for k in data:
        assert loaded[k].dtype == data[k].dtype, k
        assert np.array_equal(loaded[k], data[k]), k
    assert json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) == meta


def test_save_requires_npz_extension(built, tmp_path):
    with pytest.raises(DatasetError, match=".npz"):
        save_dataset(*built, tmp_path / "d.txt")


def test_save_rejects_bad_data(built, tmp_path):
    data, meta = built
    bad = dict(data)
    bad["x_train"] = data["x_train"].astype(np.int16)
    with pytest.raises(DatasetError, match="int8"):
        save_dataset(bad, meta, tmp_path / "d.npz")
    bad = {k: v for k, v in data.items() if k != "traj_test"}
    with pytest.raises(DatasetError, match="traj_test"):
        save_dataset(bad, meta, tmp_path / "d.npz")


def test_load_missing_file(tmp_path):
    with pytest.raises(DatasetError, match="nu există"):
        load_dataset(tmp_path / "nu_exista.npz")


# ------------------------------------------------------------ erori
def test_build_errors():
    with pytest.raises(DatasetError, match="n_traj"):
        build_dataset(GOL, n_traj=2, steps=5, size=SIZE)
    with pytest.raises(DatasetError, match="steps"):
        build_dataset(GOL, n_traj=5, steps=0, size=SIZE)
    with pytest.raises(DatasetError, match="size"):
        build_dataset(GOL, n_traj=5, steps=5, size=2)
    with pytest.raises(DatasetError, match="ALIVE"):
        build_dataset(BRAIN, n_traj=5, steps=5, size=SIZE)


# ------------------------------------------------------------ fișierele livrate (dacă există)
def _check_shipped(path, sample=None):
    data = load_dataset(path)
    spec = load_spec(GOL)
    for s in SPLITS:
        assert data[f"x_{s}"].shape[1:] == (32, 32)
    ids = {s: set(data[f"traj_{s}"].tolist()) for s in SPLITS}
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"])
    rng = np.random.default_rng(0)
    for s in SPLITS:
        x, y = data[f"x_{s}"], data[f"y_{s}"]
        idx = range(len(x)) if sample is None else rng.choice(len(x), min(sample, len(x)), replace=False)
        for i in idx:
            assert np.array_equal(step(x[i], spec), y[i]), f"{path.name} {s}[{i}]"
    return data


def test_shipped_gol_tiny_is_valid():
    path = ROOT / "data" / "gol_tiny.npz"
    if not path.exists():
        pytest.skip("data/gol_tiny.npz nu există încă")
    data = _check_shipped(path)
    assert sum(len(data[f"x_{s}"]) for s in SPLITS) >= 100


def test_shipped_gol_v1_is_valid():
    path = ROOT / "data" / "gol_v1.npz"
    if not path.exists():
        pytest.skip("data/gol_v1.npz nu există încă")
    _check_shipped(path, sample=300)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["seed"] == 2026 and meta["n_traj"] == 600 and meta["size"] == 32