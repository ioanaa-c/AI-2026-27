"""Experimentele Deliverable 3: o rețea convoluțională învață regula Game of Life.

Rulare (din folderul cellab/):
    python run_d3.py                  # experimentele complete pe data/gol_v1.npz
    python run_d3.py --quick          # demo de ~1 minut pe data/gol_tiny.npz (150 de epoci)
    python run_d3.py --epochs 5 --out results/tmp_proba

Pentru fiecare experiment: train -> save_model (models/) -> evaluate_predictor pe test
-> rollout pe tablele din test -> pattern_checks. În același tabel apar baseline_copy,
baseline_dead și motorul (referința perfectă).

Ieșire în results/<data-ora>/: config.json, metrics.json, history.csv, summary.md,
loss.png, rollout.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:  # importurile absolute (src., ml.) merg și la rularea din alt folder
    sys.path.insert(0, str(ROOT))

Predictor = Callable[[np.ndarray], np.ndarray]

DATA_FULL = ROOT / "data" / "gol_v1.npz"
DATA_TINY = ROOT / "data" / "gol_tiny.npz"
SPEC_DEFAULT = ROOT / "specs" / "game_of_life.json"
# gol_tiny are câteva sute de perechi: o epocă durează o fracțiune de secundă, așa că demo-ul
# are nevoie de multe epoci ca rețeaua să învețe efectiv regula (~30-60 s pe un laptop).
QUICK_EPOCHS = 150
REQUIRED_KEYS = ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test", "traj_test")

# hidden în [2, 8, 32] cu toate datele; hidden 32 cu max_train în [200, 2000, toate].
# „h32” este punctul comun al celor două serii (hidden 32, toate datele), deci rulează o singură dată.
EXPERIMENTS: list[dict[str, Any]] = [
    {"name": "h2", "hidden": 2, "max_train": None},
    {"name": "h8", "hidden": 8, "max_train": None},
    {"name": "h32", "hidden": 32, "max_train": None},
    {"name": "h32_n200", "hidden": 32, "max_train": 200},
    {"name": "h32_n2000", "hidden": 32, "max_train": 2000},
]

# Culori categoriale în ordine fixă (paleta de referință, mod luminos); referințele sunt gri/negru.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
REFERENCE_STYLE = {
    "baseline_copy": {"color": "#8a8a8a", "linestyle": "--"},
    "baseline_dead": {"color": "#8a8a8a", "linestyle": ":"},
    "motor": {"color": "#191919", "linestyle": (0, (1, 3))},
}


# --------------------------------------------------------------------------------------
# Legătura cu modulele colegelor (injectabilă, ca testele să poată folosi înlocuitori)
# --------------------------------------------------------------------------------------
@dataclass
class Backend:
    """Funcțiile din contract pe care le folosește run_d3; testele pot da înlocuitori."""

    load_dataset: Callable[[str], dict[str, np.ndarray]]
    load_spec: Callable[[str], Any]
    train: Callable[[dict, Any], tuple[Any, list[dict]]]
    make_config: Callable[..., Any]
    save_model: Callable[[Any, str, dict], None]
    predict: Callable[[Any, np.ndarray], np.ndarray]
    evaluate_predictor: Callable[[Predictor, np.ndarray, np.ndarray], dict]
    baseline_copy: Predictor
    baseline_dead: Predictor
    engine_predictor: Callable[[Any], Predictor]
    rollout: Callable[[Predictor, np.ndarray, Any, int], list[dict]]
    pattern_checks: Callable[[Predictor, Any], dict[str, bool]]


def real_backend() -> Backend:
    """Construiește Backend din modulele reale (src/ și ml/)."""
    try:
        from ml.dataset import load_dataset
        from ml.evaluate import (baseline_copy, baseline_dead, engine_predictor,
                                 evaluate_predictor, pattern_checks, rollout)
        from ml.model import predict, save_model
        from ml.train import TrainConfig, train
        from src.parser.schema import load_spec
    except ImportError as exc:
        raise ImportError(
            f"Nu pot importa modulele D3 ({exc}). Verificați că ml/dataset.py, ml/model.py, "
            "ml/train.py și ml/evaluate.py există și că rulați din folderul cellab/."
        ) from exc
    return Backend(
        load_dataset=load_dataset, load_spec=load_spec, train=train, make_config=TrainConfig,
        save_model=save_model, predict=predict, evaluate_predictor=evaluate_predictor,
        baseline_copy=baseline_copy, baseline_dead=baseline_dead,
        engine_predictor=engine_predictor, rollout=rollout, pattern_checks=pattern_checks,
    )


# --------------------------------------------------------------------------------------
# Argumente
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Citește argumentele din linia de comandă."""
    p = argparse.ArgumentParser(description="CelLab D3: CNN care învață Game of Life.")
    p.add_argument("--quick", action="store_true",
                   help="demo de laborator: data/gol_tiny.npz și 150 de epoci (dacă nu se dă --epochs)")
    p.add_argument("--epochs", type=int, default=None, help="epoci de antrenare (implicit 20; 150 cu --quick)")
    p.add_argument("--out", type=Path, default=None, help="folderul rezultatelor (implicit results/<data-ora>)")
    p.add_argument("--data", type=Path, default=None, help="alt fișier .npz decât cel implicit")
    p.add_argument("--spec", type=Path, default=SPEC_DEFAULT, help="specificația automatului")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models", help="unde se salvează modelele")
    p.add_argument("--seed", type=int, default=0, help="seed pentru antrenare și alegerea tablelor")
    p.add_argument("--rollout-boards", type=int, default=20, help="câte table din test pentru rollout")
    p.add_argument("--rollout-steps", type=int, default=30, help="câți pași de rollout")
    args = p.parse_args(argv)
    if args.epochs is not None and args.epochs < 1:
        p.error("--epochs trebuie să fie cel puțin 1")
    if args.rollout_boards < 1 or args.rollout_steps < 1:
        p.error("--rollout-boards și --rollout-steps trebuie să fie cel puțin 1")
    return args


# --------------------------------------------------------------------------------------
# Calcule ajutătoare
# --------------------------------------------------------------------------------------
def _step_accuracy(entry: dict) -> float:
    """Acuratețea pe celule dintr-un element întors de rollout()."""
    for key in ("cell_accuracy", "cell_acc", "accuracy", "acc"):
        if key in entry:
            return float(entry[key])
    raise KeyError(f"rollout() a întors un pas fără acuratețe pe celule (chei găsite: {sorted(entry)})")


def pick_rollout_boards(x_test: np.ndarray, traj_test: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Alege n table de start din test, câte una per traiectorie (prima pereche a ei)."""
    _, first_idx = np.unique(traj_test, return_index=True)
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(np.sort(first_idx))[:n]
    if len(chosen) < n:  # mai puține traiectorii decât table cerute: completăm cu alte perechi
        rest = np.setdiff1d(np.arange(len(x_test)), chosen)
        chosen = np.concatenate([chosen, rng.permutation(rest)[: n - len(chosen)]])
    return x_test[np.sort(chosen)]


def run_rollouts(backend: Backend, f: Predictor, boards: np.ndarray, spec: Any, k: int) -> dict[str, Any]:
    """Rollout pe fiecare tablă; întoarce acuratețea medie pe pas și pasul de divergență."""
    acc = np.array([[_step_accuracy(e) for e in backend.rollout(f, b, spec, k)] for b in boards])
    if acc.shape != (len(boards), k):
        raise ValueError(f"rollout() trebuia să întoarcă {k} pași per tablă, a întors {acc.shape[1]}")
    diverged = acc < 1.0
    # pasul de divergență = primul pas cu cel puțin o celulă greșită; k+1 dacă nu greșește deloc
    div_step = np.where(diverged.any(axis=1), diverged.argmax(axis=1) + 1, k + 1)
    return {
        "mean_accuracy_per_step": acc.mean(axis=0).round(6).tolist(),
        "divergence_steps": div_step.astype(int).tolist(),
        "mean_divergence_step": float(div_step.mean()),
        "boards_never_diverged": int((~diverged.any(axis=1)).sum()),
    }


def count_params(model: Any) -> int | None:
    """Numărul de parametri antrenabili (None dacă modelul nu e un modul torch)."""
    params = getattr(model, "parameters", None)
    if params is None:
        return None
    return int(sum(p.numel() for p in params() if p.requires_grad))


def _jsonable(obj: Any) -> Any:
    """Transformă obiectele (dataclass, Path, numpy) în ceva serializabil JSON."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _rel(path: Path) -> str:
    """Calea relativă la cellab/ când se poate (mai lizibilă în rapoarte)."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------------------
# Scrierea rezultatelor
# --------------------------------------------------------------------------------------
def _fmt_pct(v: float) -> str:
    return f"{100 * v:.2f}%"


def _fmt_divergence(r: dict[str, Any], k: int, n_boards: int) -> str:
    never = r["boards_never_diverged"]
    if never == n_boards:
        return f"> {k} (nu diverge)"
    text = f"{r['mean_divergence_step']:.1f}"
    return text + (f" ({never}/{n_boards} nu diverg)" if never else "")


def write_summary(path: Path, rows: list[dict[str, Any]], info: dict[str, Any]) -> None:
    """Scrie summary.md cu tabelul principal și legenda coloanelor."""
    k, nb = info["rollout_steps"], info["rollout_boards"]
    lines = [
        f"# D3 – rezultate ({info['run_name']})",
        "",
        f"Date: `{info['data']}` · train {info['n_train']} / val {info['n_val']} / test {info['n_test']} perechi"
        f" · {info['epochs']} epoci · seed {info['seed']}",
        "",
        "| experiment | parametri | cell_acc | board_acc | alive_f1 | pas mediu de divergență | tipare OK |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        m, pats = r["test_metrics"], r["patterns"]
        lines.append(
            f"| {r['label']} | {r['params_text']} | {_fmt_pct(m['cell_accuracy'])} | "
            f"{_fmt_pct(m['board_accuracy'])} | {m['alive_f1']:.3f} | "
            f"{_fmt_divergence(r['rollout'], k, nb)} | {sum(pats.values())}/{len(pats)} |"
        )
    lines += [
        "",
        "**Legendă.** `cell_acc` = procentul de celule prezise corect pe test; `board_acc` = procentul de",
        "table prezise perfect (toate cele 32×32 celule); `alive_f1` = cât de bine sunt prinse celulele vii",
        f"(1 = perfect). Pasul de divergență = primul pas din rollout (pe {nb} table din test, {k} pași,",
        "rețeaua primind propria predicție) la care apare o celulă greșită; o tablă care nu greșește",
        f"deloc se numără {k + 1}. `tipare OK` = verificări reușite din blinker/block/glider după 1 și 4 pași.",
        "Experimentul `h32` este comun celor două serii (hidden 32, toate datele de antrenare).",
    ]
    if info["skipped"]:
        lines += ["", "Experimente omise (max_train ≥ numărul de perechi de antrenare, ar repeta `h32`): "
                  + ", ".join(f"`{s}`" for s in info["skipped"]) + "."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_history(path: Path, histories: dict[str, list[dict]]) -> None:
    """Scrie history.csv: o linie per (experiment, epocă)."""
    cols = ["experiment", "epoch", "train_loss", "val_loss", "val_cell_acc"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for name, hist in histories.items():
            for h in hist:
                w.writerow({"experiment": name, **{c: h[c] for c in cols[1:]}})


def _style_axes(ax: Any) -> None:
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b0b0b0")
    ax.tick_params(colors="#666666")


def plot_loss(path: Path, histories: dict[str, list[dict]]) -> None:
    """loss.png: val_loss pe epoci, câte o linie per experiment."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    positive = True
    for i, (name, hist) in enumerate(histories.items()):
        ep = [h["epoch"] for h in hist]
        vl = [h["val_loss"] for h in hist]
        positive &= all(v > 0 for v in vl)
        ax.plot(ep, vl, color=SERIES_COLORS[i % len(SERIES_COLORS)], linewidth=2,
                marker="o", markersize=4, label=name)
    if positive:
        ax.set_yscale("log")
    ax.set_xlabel("epoca")
    ax.set_ylabel("val_loss (BCE, scară log)" if positive else "val_loss")
    ax.set_title("Eroarea pe validare în timpul antrenării", loc="left", color="#191919")
    ax.xaxis.get_major_locator().set_params(integer=True)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_rollout(path: Path, rows: list[dict[str, Any]]) -> None:
    """rollout.png: acuratețea medie pe celule la fiecare pas de rollout."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    i_series = 0
    for r in rows:
        acc = r["rollout"]["mean_accuracy_per_step"]
        steps = range(1, len(acc) + 1)
        if r["kind"] == "model":
            # markeri diferiți, decalați: liniile suprapuse (ex. toate la 100%) rămân distincte
            style = {"color": SERIES_COLORS[i_series % len(SERIES_COLORS)], "linestyle": "-",
                     "marker": MARKERS[i_series % len(MARKERS)], "markersize": 6,
                     "markevery": (i_series % 5, 5), "zorder": 3}
            i_series += 1
        else:
            # referințele deasupra, subțiri: se vede când un model coincide cu ele
            style = {**REFERENCE_STYLE[r["name"]], "zorder": 4}
        ax.plot(steps, acc, linewidth=2 if r["kind"] == "model" else 1.6, label=r["label"], **style)
    ax.set_xlabel("pasul de rollout (rețeaua își primește propria predicție)")
    ax.set_ylabel("acuratețe medie pe celule")
    ax.set_title("Cât de mult rezistă predicțiile repetate", loc="left", color="#191919")
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.xaxis.get_major_locator().set_params(integer=True)
    _style_axes(ax)
    ax.set_xlim(0.5, max(len(r["rollout"]["mean_accuracy_per_step"]) for r in rows) + 0.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Programul principal
# --------------------------------------------------------------------------------------
def load_checked(backend: Backend, path: Path) -> dict[str, np.ndarray]:
    """Încarcă datasetul și verifică cheile din contract."""
    if not path.exists():
        raise FileNotFoundError(
            f"Nu găsesc datasetul {path}. Generați-l întâi (vezi README, secțiunea Deliverable 3)."
        )
    data = backend.load_dataset(str(path))
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise KeyError(f"Datasetul {path} nu are cheile: {', '.join(missing)}")
    if len(data["x_train"]) == 0 or len(data["x_test"]) == 0:
        raise ValueError(f"Datasetul {path} are train sau test gol.")
    return data


def main(argv: list[str] | None = None, backend: Backend | None = None) -> Path:
    """Rulează toate experimentele D3 și întoarce folderul cu rezultate."""
    args = parse_args(argv)
    backend = backend or real_backend()
    started = datetime.now()

    data_path = args.data or (DATA_TINY if args.quick else DATA_FULL)
    epochs = args.epochs if args.epochs is not None else (QUICK_EPOCHS if args.quick else 20)
    run_name = started.strftime("%Y-%m-%d_%H-%M-%S") + ("_quick" if args.quick else "")
    out = args.out or (ROOT / "results" / run_name)
    if args.out is not None:
        run_name = out.name
    out.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    data = load_checked(backend, data_path)
    spec = backend.load_spec(str(args.spec))
    x_test, y_test = data["x_test"], data["y_test"]
    n_train = len(data["x_train"])
    boards = pick_rollout_boards(x_test, data["traj_test"], args.rollout_boards, args.seed)
    k = args.rollout_steps
    print(f"[D3] date: {_rel(data_path)} (train {n_train}, val {len(data['x_val'])}, test {len(x_test)}); "
          f"{epochs} epoci; rezultate în {_rel(out)}")

    rows: list[dict[str, Any]] = []
    histories: dict[str, list[dict]] = {}
    skipped: list[str] = []

    def evaluate(name: str, label: str, kind: str, f: Predictor, extra: dict[str, Any]) -> None:
        t0 = time.perf_counter()
        row = {"name": name, "label": label, "kind": kind, **extra,
               "test_metrics": {k_: float(v) for k_, v in backend.evaluate_predictor(f, x_test, y_test).items()},
               "rollout": run_rollouts(backend, f, boards, spec, k),
               "patterns": {k_: bool(v) for k_, v in backend.pattern_checks(f, spec).items()}}
        row["eval_seconds"] = round(time.perf_counter() - t0, 2)
        rows.append(row)
        m = row["test_metrics"]
        print(f"[D3]   {label}: cell_acc {_fmt_pct(m['cell_accuracy'])}, board_acc {_fmt_pct(m['board_accuracy'])}")

    for exp in EXPERIMENTS:
        name, hidden, max_train = exp["name"], exp["hidden"], exp["max_train"]
        if max_train is not None and max_train >= n_train:
            skipped.append(name)
            print(f"[D3] omit {name}: max_train={max_train} ≥ {n_train} perechi (ar repeta h32)")
            continue
        used = n_train if max_train is None else max_train
        print(f"[D3] antrenez {name} (hidden={hidden}, n_train={used})")
        config = backend.make_config(hidden=hidden, epochs=epochs, seed=args.seed, max_train=max_train)
        t0 = time.perf_counter()
        model, history = backend.train(data, config)
        train_seconds = round(time.perf_counter() - t0, 2)
        histories[name] = history

        model_path = args.models_dir / f"{run_name}_{name}.pt"
        backend.save_model(model, str(model_path), _jsonable({
            "experiment": name, "run": run_name, "dataset": _rel(data_path),
            "config": config, "final_epoch": history[-1] if history else None,
        }))
        n_params = count_params(model)
        params_text = f"hidden={hidden}, n_train={used}" + (", " + f"{n_params:,}".replace(",", " ") + " param." if n_params else "")
        evaluate(name, name, "model", lambda g, _m=model: backend.predict(_m, g), {
            "hidden": hidden, "max_train": max_train, "n_train_used": used, "n_params": n_params,
            "params_text": params_text, "train_seconds": train_seconds, "model_path": _rel(model_path),
            "config": _jsonable(config),
        })

    evaluate("baseline_copy", "baseline_copy", "reference", backend.baseline_copy,
             {"params_text": "prezice t+1 = t"})
    evaluate("baseline_dead", "baseline_dead", "reference", backend.baseline_dead,
             {"params_text": "prezice tot mort"})
    evaluate("motor", "motor (referință)", "reference", backend.engine_predictor(spec),
             {"params_text": "regula exactă"})

    info = {"run_name": run_name, "data": _rel(data_path), "n_train": n_train,
            "n_val": len(data["x_val"]), "n_test": len(x_test), "epochs": epochs, "seed": args.seed,
            "rollout_boards": len(boards), "rollout_steps": k, "skipped": skipped}

    meta_path = data_path.with_suffix(".json")
    dataset_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    config_out = {
        "run_name": run_name, "started": started.isoformat(timespec="seconds"),
        "args": _jsonable(vars(args)), "data": _rel(data_path), "dataset_meta": dataset_meta,
        "epochs": epochs, "experiments": EXPERIMENTS, "skipped": skipped,
        "rollout": {"boards": len(boards), "steps": k},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     **_torch_version()},
    }
    (out / "config.json").write_text(json.dumps(_jsonable(config_out), indent=2, ensure_ascii=False), "utf-8")
    (out / "metrics.json").write_text(json.dumps(_jsonable(rows), indent=2, ensure_ascii=False), "utf-8")
    write_history(out / "history.csv", histories)
    write_summary(out / "summary.md", rows, info)
    plot_loss(out / "loss.png", histories)
    plot_rollout(out / "rollout.png", rows)
    elapsed = (datetime.now() - started).total_seconds()
    print(f"[D3] gata în {elapsed:.0f} s -> {_rel(out / 'summary.md')}")
    return out


def _torch_version() -> dict[str, str]:
    try:
        import torch
        return {"torch": torch.__version__}
    except ImportError:
        return {}


if __name__ == "__main__":
    main()
