"""Rețeaua convoluțională LifeCNN pentru D3: primește generația t, prezice generația t+1.

Arhitectura (toate straturile lucrează pe fiecare celulă, nu pe tabla întreagă):
    Conv2d(1 -> hidden, 3x3, padding circular)  # „privește” celula și cei 8 vecini
    -> ReLU
    -> Conv2d(hidden -> hidden, 1x1)            # combină trăsăturile aceleiași celule
    -> ReLU
    -> Conv2d(hidden -> 1, 1x1)                 # un singur număr per celulă: logit-ul

Padding-ul circular „lipește” marginile tablei, exact ca grila toroidală din spec.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

PREDICT_CHUNK = 512  # câte table trec odată prin rețea în predict (memorie mică și pe N mare)
FORMAT = "cellab-lifecnn-v1"


class LifeCNN(nn.Module):
    """CNN mic care învață regula Game of Life; forward întoarce logits (fără sigmoid)."""

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < 1:
            raise ValueError(f"hidden este {hidden!r}; trebuie să fie un întreg cel puțin 1.")
        self.hidden = hidden
        self.conv1 = nn.Conv2d(1, hidden, kernel_size=3, padding=1, padding_mode="circular")
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=1)
        self.conv3 = nn.Conv2d(hidden, 1, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: tensor float (B, 1, H, W) cu 0/1 -> logits (B, 1, H, W)."""
        if x.dim() != 4 or x.shape[1] != 1:
            raise ValueError(
                f"forward așteaptă un tensor de forma (B, 1, H, W); am primit {tuple(x.shape)}."
            )
        h = self.relu(self.conv1(x))
        h = self.relu(self.conv2(h))
        return self.conv3(h)


def _as_batch(grids: np.ndarray) -> tuple[np.ndarray, bool]:
    """Transformă (H, W) sau (N, H, W) în (N, H, W); al doilea rezultat spune dacă era o tablă."""
    grids = np.asarray(grids)
    if grids.ndim == 2:
        return grids[None], True
    if grids.ndim == 3:
        return grids, False
    raise ValueError(
        f"predict așteaptă o tablă (H, W) sau un lot (N, H, W); am primit forma {grids.shape}."
    )


def predict(model: LifeCNN, grids: np.ndarray) -> np.ndarray:
    """Prezice generația următoare: sigmoid(logits) > 0.5 -> 1, altfel 0.

    Acceptă (H, W) sau (N, H, W) cu valori 0/1 și întoarce int8 de aceeași formă.
    Rulează pe CPU, în torch.no_grad(), cu modelul în modul eval.
    """
    batch, single = _as_batch(grids)
    if batch.size and (batch.min() < 0 or batch.max() > 1):
        raise ValueError("predict așteaptă table cu valori 0/1 (DEAD=0, ALIVE=1).")

    was_training = model.training
    model.eval()
    model.cpu()
    out = np.empty(batch.shape, dtype=np.int8)
    try:
        with torch.no_grad():
            for start in range(0, len(batch), PREDICT_CHUNK):
                part = batch[start:start + PREDICT_CHUNK]
                x = torch.from_numpy(np.ascontiguousarray(part, dtype=np.float32)).unsqueeze(1)
                prob = torch.sigmoid(model(x))            # probabilitatea „ALIVE”, între 0 și 1
                out[start:start + len(part)] = (prob > 0.5).squeeze(1).numpy().astype(np.int8)
    finally:
        model.train(was_training)
    return out[0] if single else out


def _plain(obj: Any) -> Any:
    """Transformă meta în tipuri simple (dict/list/str/număr/bool/None), ca torch.load să fie sigur."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _plain(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def save_model(model: LifeCNN, path: str | Path, meta: dict) -> None:
    """Salvează state_dict, hidden și meta (config, dataset, dată etc.) cu torch.save."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format": FORMAT,
        "hidden": int(model.hidden),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": _plain(meta if meta is not None else {}),
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: str | Path) -> dict:
    """Încarcă tot fișierul salvat (hidden, state_dict, meta)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Modelul '{path}' nu există.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint or "hidden" not in checkpoint:
        raise ValueError(
            f"Fișierul '{path}' nu pare un model LifeCNN salvat cu save_model "
            "(lipsesc cheile 'state_dict' sau 'hidden')."
        )
    return checkpoint


def load_model(path: str | Path) -> LifeCNN:
    """Reconstruiește LifeCNN din fișier; modelul e întors în modul eval, pe CPU."""
    checkpoint = load_checkpoint(path)
    model = LifeCNN(hidden=int(checkpoint["hidden"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model
