"""The training of the perception network of the hardware experiment, on its images."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

for package in ("torch", "omegaconf", "tqdm", "sympy"):
    pytest.importorskip(package)

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from vision_sls.perception_utils import train  # noqa: E402
from vision_sls.perception_utils.datasets import CustomDataset  # noqa: E402
from vision_sls.perception_utils.networks import SupervisedDinoObservability  # noqa: E402

HARDWARE = Path(__file__).parents[1] / "expe/hardware"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("train_observability", HARDWARE / "train_observability.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def params(tmp_path):
    params = OmegaConf.load(HARDWARE / "config/learn_model.yaml")
    params.train.epochs = 4
    params.train.save_ckpt_train, params.train.save_ckpt_val = str(tmp_path / "train.pt"), str(tmp_path / "val.pt")
    return params


@pytest.fixture
def data(params):
    data = CustomDataset(HARDWARE / params.dataset.load_filename, None, "cpu", params.model.z_dim)
    data.data_x, data.data_z = data.data_x.float(), data.data_z.float()
    return data


class Measurement(torch.nn.Module):
    def __init__(self, C):
        super().__init__()
        self.C = torch.nn.Parameter(torch.tensor(C))


def smallest_singular_value(network):
    return torch.linalg.svdvals(network.C / network.C.norm(dim=1, keepdim=True))[-1].item()


def test_training_reduces_the_loss_and_saves_the_best_network(script, params, data):
    torch.manual_seed(0)
    network = SupervisedDinoObservability(params.model)
    with torch.no_grad():
        before = script.loss_uni(network, data.data_z, data.data_x).item()
    losses = train.train_network(network, script.loss_uni, data, params)
    assert losses.shape == (params.train.epochs,) and np.isfinite(losses).all()

    best = SupervisedDinoObservability(params.model)
    best.load_state_dict(torch.load(params.train.save_ckpt_val))
    with torch.no_grad():
        after = script.loss_uni(best, data.data_z, data.data_x).item()
    assert after < 0.5 * before


def test_learning_rate_decreases_once_over_the_training(script, params, data, monkeypatch):
    """With several batches per epoch, it must not come back up."""
    optimizers, rates = [], []

    class Adam(torch.optim.Adam):
        def __init__(self, *args):
            super().__init__(*args)
            optimizers.append(self)

        def step(self, *args, **kwargs):
            rates.append(self.param_groups[0]["lr"])
            return super().step(*args, **kwargs)

    monkeypatch.setattr(train.optim, "Adam", Adam)
    train.train_network(SupervisedDinoObservability(params.model), script.loss_uni, data, params)
    assert len(rates) > params.train.epochs and rates[0] == pytest.approx(1e-3)
    assert (np.diff(rates) <= 0).all()
    assert optimizers[0].param_groups[0]["lr"] == pytest.approx(0, abs=1e-9)


def test_observability_is_the_smallest_singular_value(script):
    """At rest, only the measurement itself shows the pose; if it shows all of it, nothing is left to gain."""
    rest = torch.zeros(10, 5)
    assert script.loss_gramian(Measurement([[2.0, 0, 0], [0, 0.5, 0], [0, 0, 1]]), rest).item() == pytest.approx(-1)
    partial = Measurement([[1.0, 0, 0], [0, 1, 0], [0.6, 0.8, 0]])  # no heading
    assert script.loss_gramian(partial, rest).item() == pytest.approx(0, abs=1e-6)
    # in motion, the velocity v (cos, sin) and the acceleration v w (-sin, cos) of the position show the heading
    position, v, w = Measurement([[1.0, 0, 0], [0, 1, 0]]), 0.4, 0.8
    turning = torch.tensor([[1.0, 2, heading, v, w] for heading in (0.0, 0.7, -2.0)])
    assert script.loss_gramian(position, turning).item() == pytest.approx(-v * np.sqrt(1 + w**2), abs=1e-6)


def test_observability_loss_conditions_the_measurement_matrix(script, params, data):
    params.train.epochs, params.train.lr = 20, 5e-3
    values = {}
    for weight in (0.0, 1.0):
        params.losses.weight_observability = weight
        torch.manual_seed(0)
        network = SupervisedDinoObservability(params.model)
        train.train_network(network, script.loss_uni, data, params)
        values[weight] = smallest_singular_value(network)
    assert values[1.0] > 0.9 > 0.6 > values[0.0]
