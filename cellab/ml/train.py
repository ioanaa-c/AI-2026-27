"""Antrenarea LifeCNN pe perechi (generația t, generația t+1).

Folosire din linia de comandă (din folderul cellab/):
    py -m ml.train --data data/gol_v1.npz --hidden 32 --epochs 20 --out models/gol_h32.pt
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.model import LifeCNN, save_model

EVAL_CHUNK = 512  # câte table odată la calculul pierderii pe validare


@dataclass
class TrainConfig:
    """Setările antrenării. max_train = câte perechi din train se folosesc (None = toate)."""

    hidden: int = 32
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    seed: int = 0
    max_train: int | None = None


def _check_config(config: TrainConfig) -> None:
    """Oprește devreme cu un mesaj clar dacă setările nu au sens."""
    if config.hidden < 1:
        raise ValueError(f"hidden este {config.hidden}; trebuie să fie cel puțin 1.")
    if config.epochs < 1:
        raise ValueError(f"epochs este {config.epochs}; trebuie să fie cel puțin 1.")
    if config.batch_size < 1:
        raise ValueError(f"batch_size este {config.batch_size}; trebuie să fie cel puțin 1.")
    if not config.lr > 0:
        raise ValueError(f"lr este {config.lr}; trebuie să fie pozitiv.")
    if config.max_train is not None and config.max_train < 1:
        raise ValueError(f"max_train este {config.max_train}; trebuie să fie None sau cel puțin 1.")


def _pairs(data: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Scoate (x, y) pentru un split și verifică formele."""
    try:
        x, y = np.asarray(data[f"x_{split}"]), np.asarray(data[f"y_{split}"])
    except KeyError as exc:
        raise KeyError(f"Datasetul nu are cheia {exc}; vezi formatul din ml/dataset.py.") from None
    if x.ndim != 3 or x.shape != y.shape:
        raise ValueError(
            f"x_{split} și y_{split} trebuie să aibă aceeași formă (N, H, W); "
            f"am primit {x.shape} și {y.shape}."
        )
    if len(x) == 0:
        raise ValueError(f"Splitul '{split}' este gol; antrenarea are nevoie de perechi în el.")
    return x, y


def _to_tensor(a: np.ndarray) -> torch.Tensor:
    """(N, H, W) 0/1 -> tensor float (N, 1, H, W)."""
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(1)


def _evaluate(model: LifeCNN, x: np.ndarray, y: np.ndarray, loss_fn: nn.Module) -> tuple[float, float]:
    """Pierderea medie pe celulă și acuratețea pe celule pe un split, fără a modifica modelul."""
    model.eval()
    total_loss, correct, cells = 0.0, 0, 0
    with torch.no_grad():
        for start in range(0, len(x), EVAL_CHUNK):
            xb = _to_tensor(x[start:start + EVAL_CHUNK])
            yb = _to_tensor(y[start:start + EVAL_CHUNK])
            logits = model(xb)
            total_loss += loss_fn(logits, yb).item() * yb.numel()
            correct += ((logits > 0).float() == yb).sum().item()   # logit > 0 <=> sigmoid > 0.5
            cells += yb.numel()
    return total_loss / cells, correct / cells


def train(data: dict, config: TrainConfig) -> tuple[LifeCNN, list[dict]]:
    """Antrenează LifeCNN pe data['x_train'] -> data['y_train'] și urmărește validarea.

    Întoarce (modelul în modul eval, history), unde history[i] are cheile
    epoch, train_loss, val_loss, val_cell_acc. Același config.seed => același rezultat.
    """
    _check_config(config)
    x_train, y_train = _pairs(data, "train")
    x_val, y_val = _pairs(data, "val")

    # Totul aleator pornește din seed: alegerea subsetului, ponderile inițiale, amestecarea.
    torch.manual_seed(config.seed)
    if config.max_train is not None and config.max_train < len(x_train):
        # Un subset aleator (nu primele perechi), ca să nu vină toate din câteva traiectorii.
        idx = np.sort(np.random.default_rng(config.seed).permutation(len(x_train))[:config.max_train])
        x_train, y_train = x_train[idx], y_train[idx]

    xt, yt = _to_tensor(x_train), _to_tensor(y_train)
    model = LifeCNN(hidden=config.hidden)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    shuffle = torch.Generator().manual_seed(config.seed)

    n = len(xt)
    history: list[dict] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(n, generator=shuffle)          # altă ordine la fiecare epocă
        running, seen = 0.0, 0
        for start in range(0, n, config.batch_size):
            batch = order[start:start + config.batch_size]
            xb, yb = xt[batch], yt[batch]
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)                     # cât de greșit e lotul acesta
            loss.backward()                                   # în ce direcție să corectăm
            optimizer.step()                                  # un pas mic în direcția aceea
            running += loss.item() * len(batch)
            seen += len(batch)

        train_loss = running / seen
        val_loss, val_acc = _evaluate(model, x_val, y_val, loss_fn)
        if not math.isfinite(train_loss):
            raise FloatingPointError(
                f"Pierderea a devenit {train_loss} la epoca {epoch}; încercați un lr mai mic."
            )
        history.append({"epoch": epoch, "train_loss": float(train_loss),
                        "val_loss": float(val_loss), "val_cell_acc": float(val_acc)})
        print(f"epoca {epoch:>3}/{config.epochs}  train_loss {train_loss:.5f}  "
              f"val_loss {val_loss:.5f}  val_cell_acc {100 * val_acc:.2f}%", flush=True)

    model.eval()
    return model, history


def main(argv: list[str] | None = None) -> int:
    """CLI: antrenează un model și îl salvează în --out."""
    p = argparse.ArgumentParser(description="Antrenează LifeCNN pe un dataset Game of Life.")
    p.add_argument("--data", default="data/gol_v1.npz", help="fișierul .npz (ml/dataset.py)")
    p.add_argument("--out", required=True, help="unde se salvează modelul, ex. models/gol_h32.pt")
    defaults = TrainConfig()
    p.add_argument("--hidden", type=int, default=defaults.hidden)
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--max-train", type=int, default=None, help="câte perechi din train (implicit toate)")
    args = p.parse_args(argv)

    config = TrainConfig(hidden=args.hidden, epochs=args.epochs, batch_size=args.batch_size,
                         lr=args.lr, seed=args.seed, max_train=args.max_train)
    try:
        from ml.dataset import load_dataset
        data = load_dataset(args.data)
        print(f"Date: {args.data} (train {len(data['x_train'])}, val {len(data['x_val'])}); "
              f"config: {asdict(config)}")
        model, history = train(data, config)
        save_model(model, args.out, {
            "config": asdict(config),
            "dataset": Path(args.data).as_posix(),
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "history": history,
        })
    except Exception as exc:  # fișier lipsă, date greșite, setări greșite
        print(f"Eroare: {exc}", file=sys.stderr)
        return 1
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model salvat: {args.out} ({n_params} parametri); "
          f"val_cell_acc final {100 * history[-1]['val_cell_acc']:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
