import numpy as np
import pytest
from scipy.integrate import solve_ivp

from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.dyn.quad_10d import Quad10d
from vision_sls.dyn.unicycle import Unicycle


@pytest.mark.parametrize("model", [Unicycle(), Quad10d()], ids=lambda m: type(m).__name__)
def test_discretisation_matches_accurate_integration(model):
    rng = np.random.default_rng(0)
    x, u, w, h = 0.2 * rng.standard_normal(model.nx), 0.2 * rng.standard_normal(model.nu), np.zeros(model.nw), 0.01

    def rhs(_, state):
        return np.asarray(model.ode(state, u, w)).ravel()

    exact = solve_ivp(rhs, (0, h), x, rtol=1e-12, atol=1e-12).y[:, -1]
    np.testing.assert_allclose(np.asarray(model.ddyn(x, u, w, h)).ravel(), exact, atol=1e-6)


@pytest.mark.parametrize("model", [LightDark_OF(), Unicycle(), Quad10d()], ids=lambda m: type(m).__name__)
def test_constraint_dimensions(model):
    assert np.asarray(model.G).shape == (model.ni, model.nx + model.nu)
    assert np.asarray(model.Gf).shape == (model.ni_f, model.nx)
    assert np.asarray(model.g).size == model.ni
    assert np.asarray(model.gf).size == model.ni_f
