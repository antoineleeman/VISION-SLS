import numpy as np

from dyn.light_dark_of import LightDark_OF
from solver.SCP_OF_SLS import SCP_OF_SLS
from solver.parallel_riccati import warmup


def solve(parallel, repeat=1):
    m = LightDark_OF()
    I = np.eye(2)
    solver = SCP_OF_SLS(20, I, np.eye(m.nu), m, 50 * I, Q_reg=1e4 * I, R_reg=1e4 * np.eye(m.nu), Q_reg_f=1e4 * I,
                        H_reg_coef=1e-6, parallel=parallel, verbose=False)
    solver.fast_SLS_solver.verbose = False
    for _ in range(repeat):
        sol = solver.solve(np.array([0., 2.]))
        solver.reset()
    assert sol["success"]
    return m, sol


def test_warmup():
    warmup()


def test_sequential_matches_parallel():
    (_, seq), (_, par) = solve(False), solve(True)
    for key in ("primal_x", "primal_u", "backoff", "backoff_f"):
        np.testing.assert_allclose(seq[key], par[key], atol=1e-4)


def test_reset_allows_resolving():
    (_, once), (_, twice) = solve(True), solve(True, repeat=2)
    np.testing.assert_allclose(once["primal_x"], twice["primal_x"], atol=1e-6)


def test_tightened_constraints_hold():
    m, sol = solve(True)
    z = np.vstack([sol["primal_x"][:, :-1], sol["primal_u"]])
    assert np.all(np.asarray(m.G @ z).T + sol["backoff"] <= np.asarray(m.g).ravel() + 1e-3)
    assert np.all(np.asarray(m.Gf @ sol["primal_x"][:, -1]).ravel() + sol["backoff_f"] <= np.asarray(m.gf).ravel() + 1e-3)
