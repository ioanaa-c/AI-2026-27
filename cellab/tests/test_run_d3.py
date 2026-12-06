"""Teste pentru run_d3.py.

- test_quick_run_fake_backend: rulează mereu, cu un train fals și predictor de copiere
  (nu are nevoie de torch sau de modulele colegelor).
- test_quick_run_real: rularea adevărată `--quick --epochs 1`; se sare automat cât timp
  lipsesc ml/*.py, torch sau data/gol_tiny.npz.
"""
from __future__ import annotations

import csv
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # cellab/ pe sys.path
import run_d3  # noqa: E402

EXPECTED_FILES = ["config.json", "metrics.json", "history.csv", "summary.md", "loss.png", "rollout.png"]


# ---------------------------------------------------------------- înlocuitori (doar pentru teste)
def _life_step(g: np.ndarray) -> np.ndarray:
    n = sum(np.roll(np.roll(g, i, -2), j, -1) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0))
    return (((g == 1) & ((n == 2) | (n == 3))) | ((g == 0) & (n == 3))).astype(np.int8)


def _metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    p, t = pred == 1, true == 1
    tp = float((p & t).sum())
    prec, rec = tp / max(p.sum(), 1), tp / max(t.sum(), 1)
    return {"cell_accuracy": float((p == t).mean()),
            "board_accuracy": float((p == t).reshape(len(p), -1).all(1).mean()),
            "alive_precision": prec, "alive_recall": rec,
            "alive_f1": 2 * prec * rec / max(prec + rec, 1e-12)}


@dataclass
class FakeConfig:
    hidden: int = 32
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    seed: int = 0
    max_train: int | None = None


def _fake_train(data: dict, config: FakeConfig):
    hist = [{"epoch": e, "train_loss": 1.0 / e, "val_loss": 1.2 / e, "val_cell_acc": 0.8}
            for e in range(1, config.epochs + 1)]
    return {"hidden": config.hidden}, hist


def _fake_rollout(f, grid0, spec, k):
    cur, truth, out = grid0[None], grid0[None], []
    for i in range(1, k + 1):
        cur, truth = f(cur), _life_step(truth)
        out.append({"step": i, "cell_accuracy": float((cur == truth).mean())})
    return out


def _fake_save(model, path, meta):
    Path(path).write_text(json.dumps(meta), encoding="utf-8")


def fake_backend() -> run_d3.Backend:
    copy = lambda x: np.array(x, dtype=np.int8)  # noqa: E731
    return run_d3.Backend(
        load_dataset=lambda p: dict(np.load(p)),
        load_spec=lambda p: None,
        train=_fake_train,
        make_config=FakeConfig,
        save_model=_fake_save,
        predict=lambda model, g: copy(g),  # predictor fals: copiază generația curentă
        evaluate_predictor=lambda f, x, y: _metrics(f(x), y),
        baseline_copy=copy,
        baseline_dead=lambda x: np.zeros_like(x, dtype=np.int8),
        engine_predictor=lambda spec: _life_step,
        rollout=_fake_rollout,
        pattern_checks=lambda f, spec: {"blinker_1": False, "block_1": True},
    )


def _make_npz(path: Path, n: int = 60, size: int = 32, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    data = {}
    for split, m in (("train", n), ("val", n // 4), ("test", n // 4)):
        x = (rng.random((m, size, size)) < 0.3).astype(np.int8)
        data[f"x_{split}"], data[f"y_{split}"] = x, _life_step(x)
        data[f"traj_{split}"] = (np.arange(m) // 3).astype(np.int32)
    np.savez_compressed(path, **data)
    return path


def _check_outputs(out: Path, epochs: int) -> None:
    for name in EXPECTED_FILES:
        assert (out / name).is_file() and (out / name).stat().st_size > 0, f"lipsește {name}"
    rows = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    names = [r["name"] for r in rows]
    assert {"h2", "h8", "h32", "baseline_copy", "baseline_dead", "motor"} <= set(names)
    motor = rows[names.index("motor")]
    assert motor["test_metrics"]["cell_accuracy"] == pytest.approx(1.0)
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "| experiment | parametri | cell_acc |" in summary
    with (out / "history.csv").open(encoding="utf-8") as fh:
        hist = list(csv.DictReader(fh))
    trained = [r for r in rows if r["kind"] == "model"]
    assert len(hist) == epochs * len(trained)


# ---------------------------------------------------------------- teste
def test_quick_run_fake_backend(tmp_path: Path) -> None:
    data = _make_npz(tmp_path / "gol_fake.npz")
    out = run_d3.main(["--quick", "--epochs", "1", "--data", str(data), "--out", str(tmp_path / "run"),
                       "--models-dir", str(tmp_path / "models"), "--rollout-boards", "4",
                       "--rollout-steps", "5"], backend=fake_backend())
    assert out == tmp_path / "run"
    _check_outputs(out, epochs=1)
    # 60 perechi de antrenare: h32_n200 și h32_n2000 se omit, h32 le acoperă
    rows = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert "h32_n200" not in [r["name"] for r in rows]
    assert len(list((tmp_path / "models").glob("*.pt"))) == 3
    copy_row = next(r for r in rows if r["name"] == "baseline_copy")
    assert len(copy_row["rollout"]["mean_accuracy_per_step"]) == 5


def test_divergence_step() -> None:
    accs = {0: [1.0, 1.0, 0.9], 1: [1.0, 1.0, 1.0]}  # tabla 0 diverge la pasul 3, tabla 1 deloc
    backend = fake_backend()
    backend.rollout = lambda f, b, spec, k: [{"cell_accuracy": a} for a in accs[int(b[0, 0])]]
    boards = np.array([[[0]], [[1]]], dtype=np.int8)
    r = run_d3.run_rollouts(backend, lambda g: g, boards, None, 3)
    assert r["divergence_steps"] == [3, 4]
    assert r["boards_never_diverged"] == 1


def test_pick_rollout_boards_one_per_trajectory() -> None:
    x = np.arange(30, dtype=np.int8).reshape(30, 1, 1)
    traj = np.repeat(np.arange(10), 3).astype(np.int32)
    picked = run_d3.pick_rollout_boards(x, traj, 5, seed=0)
    assert len(picked) == 5
    assert len({int(v) // 3 for v in picked.ravel()}) == 5  # traiectorii diferite
    assert all(int(v) % 3 == 0 for v in picked.ravel())       # starea inițială a traiectoriei


def test_missing_dataset_message(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Nu găsesc datasetul"):
        run_d3.main(["--data", str(tmp_path / "nu_exista.npz"), "--out", str(tmp_path / "r")],
                    backend=fake_backend())


def _real_modules_ready() -> bool:
    mods = ["torch", "ml.dataset", "ml.model", "ml.train", "ml.evaluate", "src.parser.schema"]
    try:
        return all(importlib.util.find_spec(m) is not None for m in mods)
    except ModuleNotFoundError:
        return False


@pytest.mark.skipif(not _real_modules_ready() or not run_d3.DATA_TINY.exists(),
                    reason="lipsesc modulele ml/, torch sau data/gol_tiny.npz")
def test_quick_run_real(tmp_path: Path) -> None:
    out = run_d3.main(["--quick", "--epochs", "1", "--out", str(tmp_path / "run"),
                       "--models-dir", str(tmp_path / "models")])
    _check_outputs(out, epochs=1)
