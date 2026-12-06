"""Teste rapide pentru ml/model.py și ml/train.py (câteva secunde, pe CPU).

Se sar automat dacă torch nu e instalat. Folosesc data/gol_tiny.npz și date mici generate aici.
"""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.dataset import load_dataset  # noqa: E402
from ml.model import LifeCNN, load_checkpoint, load_model, predict, save_model  # noqa: E402
from ml.train import TrainConfig, train  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TINY = ROOT / "data" / "gol_tiny.npz"


@pytest.fixture(scope="module")
def tiny():
    if not TINY.is_file():
        pytest.skip("lipsește data/gol_tiny.npz")
    return load_dataset(TINY)


def _random_boards(n, h=12, w=12, seed=0):
    return (np.random.default_rng(seed).random((n, h, w)) < 0.3).astype(np.int8)


def _wired_model() -> LifeCNN:
    """O rețea cu greutăți puse de mână care face EXACT regula Game of Life.

    conv1: v = (suma celor 8 vecini) + 0.5 * celula; 4 canale = ReLU(v - 2), ReLU(v - 2.5),
    ReLU(v - 3.5), ReLU(v - 4). Combinația h0 - h1 - h2 + h3 este 0.5 exact când v e 2.5, 3
    sau 3.5 (adică vie cu 2-3 vecini sau moartă cu 3 vecini) și 0 altfel.
    """
    m = LifeCNN(hidden=4)
    with torch.no_grad():
        kernel = torch.ones(3, 3)
        kernel[1, 1] = 0.5
        m.conv1.weight.copy_(kernel.expand(4, 1, 3, 3))
        m.conv1.bias.copy_(torch.tensor([-2.0, -2.5, -3.5, -4.0]))
        m.conv2.weight.zero_()
        m.conv2.bias.zero_()
        m.conv2.weight[0, :, 0, 0] = torch.tensor([2.0, -2.0, -2.0, 2.0])
        m.conv3.weight.zero_()
        m.conv3.weight[0, 0, 0, 0] = 20.0
        m.conv3.bias.fill_(-10.0)
    return m.eval()


# ---------------------------------------------------------------- forma ieșirilor
@pytest.mark.parametrize("shape", [(2, 1, 32, 32), (1, 1, 7, 9)])
def test_forward_shape(shape):
    model = LifeCNN(hidden=8)
    out = model(torch.zeros(shape))
    assert out.shape == shape
    assert out.dtype == torch.float32


def test_forward_rejects_wrong_shape():
    with pytest.raises(ValueError, match="B, 1, H, W"):
        LifeCNN(hidden=4)(torch.zeros(2, 32, 32))


def test_predict_shapes_and_values():
    model = LifeCNN(hidden=8)
    boards = _random_boards(5, 10, 14)
    out = predict(model, boards)
    assert out.shape == boards.shape and out.dtype == np.int8
    assert set(np.unique(out)) <= {0, 1}
    single = predict(model, boards[0])
    assert single.shape == (10, 14) and single.dtype == np.int8
    np.testing.assert_array_equal(single, out[0])  # aceeași tablă, singură sau în lot


def test_predict_rejects_bad_input():
    model = LifeCNN(hidden=4)
    with pytest.raises(ValueError, match="forma"):
        predict(model, np.zeros((1, 1, 4, 4), np.int8))
    with pytest.raises(ValueError, match="0/1"):
        predict(model, np.full((4, 4), 2, np.int8))


def test_hidden_must_be_positive():
    with pytest.raises(ValueError, match="hidden"):
        LifeCNN(hidden=0)


# ---------------------------------------------------------------- arhitectura poate învăța regula
def test_wired_network_equals_engine(tiny):
    """Dovada că arhitectura (cu padding circular) poate reprezenta exact Game of Life."""
    model = _wired_model()
    for split in ("train", "val", "test"):
        np.testing.assert_array_equal(predict(model, tiny[f"x_{split}"]), tiny[f"y_{split}"])


def test_wired_network_glider_wraps_around():
    """Un glider care trece peste margine trebuie să reapară pe partea cealaltă (torus)."""
    board = np.zeros((6, 6), np.int8)
    for r, c in [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]:
        board[r, c] = 1
    g = board
    model = _wired_model()
    for _ in range(4 * 6):          # 24 de pași = glider-ul face ocolul complet al tablei 6x6
        g = predict(model, g)
    np.testing.assert_array_equal(g, board)


# ---------------------------------------------------------------- salvare / încărcare
def test_save_load_same_predictions(tmp_path):
    torch.manual_seed(3)
    model = LifeCNN(hidden=6)
    boards = _random_boards(4, 16, 16, seed=1)
    path = tmp_path / "sub" / "m.pt"
    save_model(model, path, {"config": TrainConfig(hidden=6), "dataset": Path("data/x.npz")})
    loaded = load_model(path)
    assert loaded.hidden == 6 and not loaded.training
    np.testing.assert_array_equal(predict(loaded, boards), predict(model, boards))
    meta = load_checkpoint(path)["meta"]
    assert meta["config"]["hidden"] == 6 and meta["dataset"] == "data/x.npz"


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nu există"):
        load_model(tmp_path / "lipsa.pt")


# ---------------------------------------------------------------- antrenare
def test_same_seed_same_history(tiny):
    cfg = TrainConfig(hidden=4, epochs=2, batch_size=32, seed=7, max_train=64)
    _, h1 = train(tiny, cfg)
    _, h2 = train(tiny, cfg)
    assert [h["epoch"] for h in h1] == [1, 2]
    for a, b in zip(h1, h2):
        assert set(a) == {"epoch", "train_loss", "val_loss", "val_cell_acc"}
        for key in ("train_loss", "val_loss", "val_cell_acc"):
            assert a[key] == pytest.approx(b[key], rel=1e-6, abs=1e-9)


def test_different_seed_different_history(tiny):
    _, h1 = train(tiny, TrainConfig(hidden=4, epochs=1, seed=1, max_train=64))
    _, h2 = train(tiny, TrainConfig(hidden=4, epochs=1, seed=2, max_train=64))
    assert h1[0]["val_loss"] != h2[0]["val_loss"]


def test_val_loss_decreases(tiny):
    model, history = train(tiny, TrainConfig(hidden=16, epochs=6, batch_size=32, lr=1e-2, seed=0))
    assert history[-1]["val_loss"] < history[0]["val_loss"]
    assert not model.training                       # train() întoarce modelul în modul eval
    assert 0.0 <= history[-1]["val_cell_acc"] <= 1.0


def test_max_train_and_bad_config(tiny):
    # max_train mai mare decât setul înseamnă „toate”; nu e eroare
    _, history = train(tiny, TrainConfig(hidden=2, epochs=1, max_train=10**6))
    assert len(history) == 1
    with pytest.raises(ValueError, match="epochs"):
        train(tiny, TrainConfig(epochs=0))
    with pytest.raises(ValueError, match="max_train"):
        train(tiny, TrainConfig(max_train=0))


def test_train_on_generated_data():
    """Funcționează și pe un dict construit de mână (nu doar pe fișierul .npz)."""
    x = _random_boards(40, 8, 8, seed=5)
    data = {"x_train": x[:32], "y_train": x[:32], "x_val": x[32:], "y_val": x[32:]}
    _, history = train(data, TrainConfig(hidden=4, epochs=2, batch_size=8))
    assert len(history) == 2


def test_cli_trains_and_saves(tmp_path, tiny):
    from ml.train import main
    out = tmp_path / "cli.pt"
    assert main(["--data", str(TINY), "--hidden", "4", "--epochs", "1", "--out", str(out)]) == 0
    meta = load_checkpoint(out)["meta"]
    assert meta["config"]["hidden"] == 4 and len(meta["history"]) == 1
    assert load_model(out).hidden == 4
