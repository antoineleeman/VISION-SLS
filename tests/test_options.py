"""The settings that used to be commented-out lines."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from scipy.linalg import solve_discrete_are

from vision_sls.dyn.LTI import LTI
from vision_sls.dyn.turtlebot_of import Turtlebot_OF
from vision_sls.dyn.unicycle_of_perception import Unicycle_OF
from vision_sls.perception_utils import networks
from vision_sls.perception_utils.losses import compute_cpc_loss, reconstruction_loss
from vision_sls.perception_utils.utils import evaluate_monomials, monomial_exponents
from vision_sls.solver import ocp_of
from vision_sls.util.figures import save


def test_layers_of_the_networks_can_be_chosen():
    params = OmegaConf.create({"z_dim": 6, "y_red_dim": 2, "x_dim": 3, "hidden": [8, 4], "activation": "Mish", "output_activation": "Tanh"})
    network = networks.SupervisedDinoObservability(params)
    assert [type(layer).__name__ for layer in network.net] == ["Linear", "Mish", "Linear", "Mish", "Linear", "Tanh"]
    assert [layer.out_features for layer in network.net if isinstance(layer, torch.nn.Linear)] == [8, 4, 2]
    params.hidden = params.activation = params.output_activation = None
    default = networks.SupervisedDinoObservability(params).net
    assert [layer.out_features for layer in default if isinstance(layer, torch.nn.Linear)] == [512, 512, 512, 2]
    assert isinstance(default[1], torch.nn.GELU) and default[1].approximate == "tanh"


IMAGE_MODELS = {"ContrastiveModel": 1, "ContrastiveModelKnown": 1, "ContrastiveModelKnownCT": 2, "ContrastiveModelNN": 2}


@pytest.mark.parametrize("name, options", [
    ("ContrastiveModel", {"image_size": 16}), ("ContrastiveModel", {"image_size": 64}),
    ("ContrastiveModelKnown", {"image_size": 16}), ("ContrastiveModelKnown", {"image_size": 64}),
    *(("ContrastiveModelKnownCT", {"image_size": size, "convolutions": False}) for size in (16, 24, 32)),
    *(("ContrastiveModelKnownCT", {"image_size": size, "layer_norm": norm}) for size in (16, 24, 48) for norm in (False, True)),
    ("ContrastiveModelNN", {"image_size": 32, "convolutions": False}),
])
def test_image_networks_of_every_size(name, options):
    params = OmegaConf.create({"z_dim": 3, "y_red_dim": 2, "u_dim": 1, "enc_dim": 3, "dt": 0.1, "f_degree": 2, "g_degree": 1,
                               "h_degree": 1, "lim": 1.0, "sc": 1.0, **options})
    network, size = getattr(networks, name)(params), options["image_size"]
    code = network.encode(torch.ones(4, IMAGE_MODELS[name], size, size))
    assert code.shape == (4, 2 if IMAGE_MODELS[name] == 1 else 3)
    image = network.decode(torch.ones(4, 2))
    assert image.reshape(4, -1).shape == (4, size * size) and 0 <= image.min() <= image.max() <= 1


def test_weights_of_the_reconstruction_loss():
    image, prediction = torch.tensor([[0.0, 1.0]]), torch.tensor([[0.5, 0.5]])
    full = reconstruction_loss(prediction, image)
    assert full.item() == pytest.approx(np.log(2))
    assert reconstruction_loss(prediction, image, background=0.1).item() == pytest.approx(np.log(2) * 1.1 / 2)


def test_uniformity_prefers_states_that_are_apart():
    z = torch.eye(4)
    def extra(z_next):
        return (compute_cpc_loss(z, z_next, z_next, uniformity=True) - compute_cpc_loss(z, z_next, z_next)).item()
    assert extra(3 * z) < extra(0.1 * z) < 0


@pytest.mark.parametrize("model", [Unicycle_OF, Turtlebot_OF])
def test_final_state_can_be_limited(model):
    m = model()
    free = np.asarray(m.gf).ravel()
    m.limit_final_state(position=0.3, speed=0.2)
    limited = np.asarray(m.gf).ravel()
    assert limited.shape == free.shape and (limited <= free).all()
    at = np.zeros(m.nx)
    assert (np.asarray(m.Gf) @ at <= limited).all()
    at[0] = -0.31
    assert not (np.asarray(m.Gf) @ at <= limited).all()


def test_lqr_of_a_linear_model():
    model = LTI()
    model.A, model.B = np.array([[1.0, 0.1], [0, 1.0]]), np.array([[0.0], [0.1]])
    K = model.build_controller(np.eye(2), np.eye(1))
    assert K is model.Kf and np.abs(np.linalg.eigvals(model.A - model.B @ K)).max() < 1


def test_kalman_filter_converges_to_the_riccati_solution():
    A, C, Q, R = np.array([[1.0, 0.1], [0, 1.0]]), np.array([[1.0, 0.0]]), 0.01 * np.eye(2), 0.1 * np.eye(1)
    kalman_step = next(vars(c)["kalman_step"].__func__ for c in vars(ocp_of).values() if "kalman_step" in getattr(c, "__dict__", {}))
    S = np.eye(2)
    for _ in range(500):
        L, S = kalman_step(A, C, Q, R, S)
    predicted = solve_discrete_are(A.T, C.T, Q, R)
    np.testing.assert_allclose(A @ S @ A.T + Q, predicted, atol=1e-8)
    np.testing.assert_allclose(L, predicted @ C.T @ np.linalg.inv(C @ predicted @ C.T + R), atol=1e-8)


def test_figures_are_saved_as_pdf_on_request(tmp_path):
    files = []
    figure = SimpleNamespace(savefig=lambda path, **options: files.append(path.name))
    save(figure, tmp_path / "imgs/a.png")
    save(figure, tmp_path / "imgs/b.png", pdf=True)
    assert files == ["a.png", "b.png", "b.pdf"] and (tmp_path / "imgs").is_dir()


@pytest.mark.parametrize("degree, terms", [(0, []), (1, ["a", "b"]), (3, ["a", "b", "a*a", "a*b", "b*b", "a*a*a", "a*a*b", "a*b*b", "b*b*b"])])
def test_monomials_of_the_polynomial_networks(degree, terms):
    """Their order is that of the learned coefficients."""
    exponents = monomial_exponents(2, degree)
    assert ["*".join("a" * i + "b" * j) for i, j in exponents] == terms
    x = torch.randn(5, 2)
    network = networks.PolynomialNetwork(2, 3, degree)
    expected = [x[:, 0] ** i * x[:, 1] ** j for i, j in exponents] or [torch.ones(5)]
    torch.testing.assert_close(network(x), (network.coeffs @ torch.stack(expected)).T)
    if exponents:
        torch.testing.assert_close(evaluate_monomials(x, exponents), torch.stack(expected))
