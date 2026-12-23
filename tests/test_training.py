"""The training of the networks and the fit of their noise bound, on the images of the hardware experiment."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

for package in ("torch", "omegaconf", "tqdm", "pydrake", "cvxpy"):
    pytest.importorskip(package)

import cvxpy as cp  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from vision_sls.perception_utils.datasets import CustomDataset  # noqa: E402
from vision_sls.perception_utils.networks import SupervisedDinoObservability  # noqa: E402
from vision_sls.perception_utils.train import train_network  # noqa: E402

HARDWARE = Path(__file__).parents[1] / "expe/hardware"


def script(name):
    spec = importlib.util.spec_from_file_location(name, HARDWARE / f"{name}.py")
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


def test_training_reduces_the_loss_and_saves_the_best_network(params, data):
    torch.manual_seed(0)
    network, loss = SupervisedDinoObservability(params.model), script("train_observability").loss_uni
    with torch.no_grad():
        before = loss(network, data.data_z, data.data_x).item()
    losses = train_network(network, loss, data, params)
    assert losses.shape == (params.train.epochs,) and np.isfinite(losses).all()

    best = SupervisedDinoObservability(params.model)
    best.load_state_dict(torch.load(params.train.save_ckpt_val))
    with torch.no_grad():
        after = loss(best, data.data_z, data.data_x).item()
    assert after < 0.5 * before


def test_the_loss_is_the_distance_to_the_measurement(params, data):
    """Of a network that gives the measurement C x with rows of C of length one, whatever the length in the network."""
    loss, x = script("train_observability").loss_uni, data.data_x[:50]

    class Exact(torch.nn.Module):
        C = torch.tensor([[2.0, 0, 0], [0, 0.5, 0], [3, 0, 4]])

        def forward(self, offset):
            return x @ torch.tensor([[1.0, 0, 0], [0, 1, 0], [0.6, 0, 0.8]]).T + offset

    assert loss(Exact(), torch.zeros(3), x).item() == pytest.approx(0, abs=1e-6)
    assert loss(Exact(), torch.tensor([0.3, 0.0, 0.4]), x).item() == pytest.approx(0.5, abs=1e-5)


@pytest.mark.parametrize("relax_poly", [True, False])
def test_the_bound_holds_for_the_fraction_asked(relax_poly):
    """Errors that grow with |x|, and one that no bound can reach."""
    rng = np.random.default_rng(0)
    x = np.linspace(-1, 1, 30)
    errors = 0.02 + 0.1 * x**2 * rng.uniform(0.5, 1, len(x))
    errors[7] = 5.0
    monomials, keep, bias_max = np.stack([np.ones_like(x), x, x**2]), 0.9, 0.05
    bound_problem = script("train_obs_error_bound").bound_problem
    problem, theta, bias, z, q = bound_problem(monomials, errors, keep, bias_max, relax_poly)
    problem.solve(solver=cp.SCIPY)
    assert problem.status == "optimal"

    bound = np.maximum(theta.value @ monomials, bias.value)
    exempt = q.value > 0.5
    assert exempt[7] and (bound >= errors - 1e-6)[~exempt].all()
    assert exempt.sum() <= (1 - keep) * z.value.sum() + 1e-6
    assert 0 <= bias.value <= bias_max + 1e-9 and np.abs(theta.value).max() <= 0.5 + 1e-9
