"""The nominal planner (IPOPT) on the robots of the paper: feasible, and locally optimal."""

import casadi as ca
import numpy as np
import pytest

from vision_sls.dyn.light_dark import LightDark
from vision_sls.dyn.quad_10d import Quad10d
from vision_sls.dyn.unicycle import Unicycle
from vision_sls.solver.nlp import NLP

# model, horizon, start, goal
CASES = {
    "light-dark": (LightDark, 20, [0., 2.], [0., 0.]),
    "unicycle": (Unicycle, 30, [-1., -1., 0., 0.], [0., 0., 0., 0.]),
    "quadrotor": (Quad10d, 20, [0.3, -0.2, 0.1] + [0.] * 7, [0.] * 10),
}


@pytest.fixture(scope="module", params=list(CASES), ids=list(CASES))
def plan(request):
    make, N, x0, goal = CASES[request.param]
    m = make()
    Q, R, Qf = np.eye(m.nx), np.eye(m.nu), 10 * np.eye(m.nx)
    sol = NLP(N, Q, R, m, Qf).solve(np.array(x0), np.array(goal))
    assert sol["success"], "IPOPT did not solve the nominal problem"
    return m, N, (Q, R, Qf), np.array(x0), np.array(goal), sol


def rollout(m, x0, u):
    x = [x0]
    for k in range(u.shape[1]):
        x.append(np.ravel(m.ddyn(x[-1], u[:, k], np.zeros(m.nw), h=m.dt)))
    return np.array(x).T


def cost(x, u, goal, Q, R, Qf):
    d = x - goal[:, None]
    return float(np.einsum("ik,ij,jk->", d[:, :-1], Q, d[:, :-1]) + np.einsum("ik,ij,jk->", u, R, u)
                 + d[:, -1] @ Qf @ d[:, -1])


def feasible(m, x, u, tol=0.0):
    z = np.vstack([x[:, :-1], u])
    G, g, Gf, gf = (np.asarray(ca.DM(a)) for a in (m.G, m.g, m.Gf, m.gf))
    return np.all(G @ z <= g.reshape(-1, 1) + tol) and np.all(Gf @ x[:, -1] <= gf.ravel() + tol)


def test_plan_starts_at_x0_and_follows_the_dynamics(plan):
    m, N, _, x0, _, sol = plan
    x, u = sol["primal_x"], sol["primal_u"]
    assert x.shape == (m.nx, N + 1) and u.shape == (m.nu, N)
    np.testing.assert_allclose(x[:, 0], x0, atol=1e-8)
    np.testing.assert_allclose(x, rollout(m, x0, u), atol=1e-6)


def test_plan_satisfies_the_constraints(plan):
    m, _, _, _, _, sol = plan
    assert feasible(m, sol["primal_x"], sol["primal_u"], tol=1e-6)


def test_plan_is_locally_optimal(plan):
    """No small feasible change of the inputs lowers the cost."""
    m, _, weights, x0, goal, sol = plan
    u = sol["primal_u"]
    best = cost(rollout(m, x0, u), u, goal, *weights)
    rng = np.random.default_rng(0)
    tried = 0
    for _ in range(40):
        u_new = u + 1e-3 * rng.standard_normal(u.shape)
        x_new = rollout(m, x0, u_new)
        if feasible(m, x_new, u_new):
            tried += 1
            assert cost(x_new, u_new, goal, *weights) >= best - 1e-6
    assert tried > 0


def test_planner_leaves_the_model_time_step_alone(plan):
    m, *_ = plan
    assert m.dt == type(m)().dt
