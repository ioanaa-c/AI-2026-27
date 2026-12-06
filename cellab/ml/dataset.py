"""Datasetul de generații pentru Game of Life (D3): perechi (x = generația t, y = t+1).

Datele se împart PE TRAIECTORII (80/10/10), nu pe perechi, iar perechile duplicate
și tablele complet goale sunt filtrate. Același seed dă mereu exact același dataset.

Folosire din linia de comandă (din folderul cellab/):
    py -m ml.dataset --out data/gol_v1.npz --traj 600 --steps 40 --size 32 --seed 2026
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.engine.simulator import run
from src.parser.schema import load_spec
from src.world.initial import random_world

SPLITS = ("train", "val", "test")
DATA_KEYS = (
    "x_train", "y_train", "x_val", "y_val", "x_test", "y_test",
    "traj_train", "traj_val", "traj_test",
)
DENSITY_RANGE = (0.1, 0.5)   # densitatea inițială de celule vii, aleasă per traiectorie
VAL_FRACTION = 0.1
TEST_FRACTION = 0.1
MAX_EMPTY_FRACTION = 0.05    # cel mult 5% din perechi pot avea x complet gol


class DatasetError(ValueError):
    """Eroare la construirea, salvarea sau încărcarea datasetului."""


def _split_trajectories(n_traj: int, rng: np.random.Generator) -> dict[str, list[int]]:
    """Amestecă id-urile traiectoriilor și le împarte 80/10/10 (fiecare split are măcar una)."""
    order = rng.permutation(n_traj)
    n_val = max(1, int(round(VAL_FRACTION * n_traj)))
    n_test = max(1, int(round(TEST_FRACTION * n_traj)))
    n_train = n_traj - n_val - n_test
    return {
        "train": sorted(int(i) for i in order[:n_train]),
        "val": sorted(int(i) for i in order[n_train:n_train + n_val]),
        "test": sorted(int(i) for i in order[n_train + n_val:]),
    }


def build_dataset(
    spec_path: str | Path, n_traj: int, steps: int, size: int = 32, seed: int = 2026
) -> tuple[dict[str, np.ndarray], dict]:
    """Construiește datasetul: întoarce (data, meta).

    Pentru fiecare traiectorie i: o densitate aleasă din [0.1, 0.5], lumea inițială
    random_world(seed + i), apoi `steps` pași de motor. Fiecare (gen t, gen t+1) e un exemplu.
    """
    if n_traj < 3:
        raise DatasetError(
            f"n_traj este {n_traj}; trebuie să fie cel puțin 3, ca train, val și test "
            "să aibă fiecare măcar o traiectorie."
        )
    if steps < 1:
        raise DatasetError(f"steps este {steps}; trebuie să fie cel puțin 1.")
    if size < 3:
        raise DatasetError(f"size este {size}; trebuie să fie cel puțin 3.")

    spec = load_spec(spec_path)
    if "ALIVE" not in spec.states or len(spec.states) != 2:
        raise DatasetError(
            f"Automatul '{spec.name}' are stările {spec.states}; datasetul cere un automat "
            "cu exact 2 stări, dintre care una se numește ALIVE (valori 0/1)."
        )

    # Ordinea extragerilor din rng e fixă (întâi densitățile, apoi amestecarea), deci
    # același seed => același dataset.
    rng = np.random.default_rng(seed)
    densities = rng.uniform(DENSITY_RANGE[0], DENSITY_RANGE[1], size=n_traj)
    split_ids = _split_trajectories(n_traj, rng)

    # Procesăm întâi traiectoriile de train, apoi val, apoi test, cu un singur set de x-uri
    # văzute. Astfel un x identic apărut în test cu unul din train se elimină din test.
    seen: set[bytes] = set()
    kept: dict[str, list[tuple[int, int, np.ndarray, np.ndarray]]] = {s: [] for s in SPLITS}
    pairs_generated = duplicates_removed = empty_total = 0
    empty_candidate: tuple[str, int, int, np.ndarray, np.ndarray] | None = None

    for split in SPLITS:
        for i in split_ids[split]:
            world = random_world(
                spec, {"ALIVE": float(densities[i])}, seed=seed + i, rows=size, cols=size
            )
            gens = run(world, spec, steps)
            for t in range(steps):
                x, y = gens[t], gens[t + 1]
                pairs_generated += 1
                if not x.any():                      # tablă complet goală
                    empty_total += 1
                    if empty_candidate is None:
                        empty_candidate = (split, i, t, x, y)
                    continue
                key = x.tobytes()
                if key in seen:                      # același x văzut deja
                    duplicates_removed += 1
                    continue
                seen.add(key)
                kept[split].append((i, t, x, y))

    # Cel mult 5% din perechi pot avea x gol. Datorită deduplicării rămâne cel mult o
    # pereche cu x gol (toate tablele goale sunt identice).
    n_nonempty = sum(len(v) for v in kept.values())
    max_empty = int(MAX_EMPTY_FRACTION * n_nonempty / (1 - MAX_EMPTY_FRACTION))
    empty_kept = 0
    if empty_candidate is not None and max_empty >= 1:
        split, i, t, x, y = empty_candidate
        kept[split].append((i, t, x, y))
        empty_kept = 1

    data: dict[str, np.ndarray] = {}
    for split in SPLITS:
        rows = sorted(kept[split], key=lambda r: (r[0], r[1]))
        data[f"x_{split}"] = (np.stack([r[2] for r in rows]).astype(np.int8)
                              if rows else np.zeros((0, size, size), np.int8))
        data[f"y_{split}"] = (np.stack([r[3] for r in rows]).astype(np.int8)
                              if rows else np.zeros((0, size, size), np.int8))
        data[f"traj_{split}"] = np.array([r[0] for r in rows], dtype=np.int32)
    data = {k: data[k] for k in DATA_KEYS}
    _check_data(data)

    n_pairs = {s: int(len(data[f"x_{s}"])) for s in SPLITS}
    total_cells = sum(data[f"x_{s}"].size for s in SPLITS)
    alive_cells = sum(int(data[f"x_{s}"].sum()) for s in SPLITS)
    meta = {
        "automaton": spec.name,
        "spec": Path(spec_path).as_posix(),
        "size": size,
        "boundary": spec.grid.boundary,
        "n_traj": n_traj,
        "steps": steps,
        "seed": seed,
        "density_range": list(DENSITY_RANGE),
        "trajectories": {s: len(split_ids[s]) for s in SPLITS},
        "pairs": n_pairs,
        "pairs_generated": pairs_generated,
        "alive_pct_mean": round(100.0 * alive_cells / total_cells, 2) if total_cells else 0.0,
        "duplicates_removed": duplicates_removed,
        "empty_boards_removed": empty_total - empty_kept,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return data, meta


def _check_data(data: dict[str, np.ndarray]) -> None:
    """Verifică formatul din contract (chei, tipuri, forme, valori 0/1)."""
    missing = [k for k in DATA_KEYS if k not in data]
    if missing:
        raise DatasetError(f"Lipsesc cheile {missing} din dataset.")
    for split in SPLITS:
        x, y, traj = data[f"x_{split}"], data[f"y_{split}"], data[f"traj_{split}"]
        if x.dtype != np.int8 or y.dtype != np.int8:
            raise DatasetError(f"x_{split} și y_{split} trebuie să fie int8.")
        if traj.dtype != np.int32:
            raise DatasetError(f"traj_{split} trebuie să fie int32.")
        if x.ndim != 3 or x.shape != y.shape:
            raise DatasetError(
                f"x_{split} și y_{split} trebuie să aibă aceeași formă (N, H, W); "
                f"am primit {x.shape} și {y.shape}."
            )
        if traj.shape != (x.shape[0],):
            raise DatasetError(f"traj_{split} trebuie să aibă forma ({x.shape[0]},).")
        if x.size and (x.min() < 0 or x.max() > 1 or y.min() < 0 or y.max() > 1):
            raise DatasetError(f"x_{split} și y_{split} trebuie să conțină doar valori 0/1.")


def save_dataset(data: dict[str, np.ndarray], meta: dict, path: str | Path) -> None:
    """Salvează datele în `path` (.npz comprimat) și metadatele în același loc, cu extensia .json."""
    path = Path(path)
    if path.suffix != ".npz":
        raise DatasetError(f"Calea '{path}' trebuie să se termine cu .npz.")
    _check_data(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: data[k] for k in DATA_KEYS})
    with path.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_dataset(path: str | Path) -> dict[str, np.ndarray]:
    """Încarcă un dataset salvat cu save_dataset."""
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"Fișierul '{path}' nu există.")
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    _check_data(data)
    return data


def _summary(meta: dict, path: Path) -> str:
    p = meta["pairs"]
    return "\n".join([
        f"Dataset salvat: {path} ({path.stat().st_size / 1e6:.2f} MB)",
        f"  perechi: train={p['train']}, val={p['val']}, test={p['test']} "
        f"(total {sum(p.values())}, generate {meta['pairs_generated']})",
        f"  traiectorii: {meta['trajectories']}",
        f"  celule vii (medie): {meta['alive_pct_mean']}%",
        f"  eliminate: {meta['duplicates_removed']} duplicate, "
        f"{meta['empty_boards_removed']} table goale",
        f"  metadate: {path.with_suffix('.json')}",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Construiește datasetul Game of Life pentru D3.")
    parser.add_argument("--spec", default="specs/game_of_life.json")
    parser.add_argument("--out", required=True, help="ex. data/gol_v1.npz")
    parser.add_argument("--traj", type=int, required=True, help="numărul de traiectorii")
    parser.add_argument("--steps", type=int, required=True, help="pași pe traiectorie")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    try:
        data, meta = build_dataset(args.spec, args.traj, args.steps, args.size, args.seed)
        save_dataset(data, meta, args.out)
    except Exception as exc:  # SpecError, DatasetError, fișier lipsă
        print(f"Eroare: {exc}", file=sys.stderr)
        return 1
    print(_summary(meta, Path(args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())