import numpy as np
from scipy.linalg import block_diag

from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.solver.parallel_riccati import warmup
from vision_sls.solver.SCP_OF_SLS import SCP_OF_SLS


def solve(parallel, repeat=1):
    m = LightDark_OF()
    eye = np.eye(2)
    solver = SCP_OF_SLS(20, eye, np.eye(m.nu), m, 50 * eye, Q_reg=1e4 * eye, R_reg=1e4 * np.eye(m.nu), Q_reg_f=1e4 * eye,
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


def test_responses_satisfy_system_level_constraints():
    m = LightDark_OF()
    N, eye = 20, np.eye(2)
    solver = SCP_OF_SLS(N, eye, np.eye(m.nu), m, 50 * eye, Q_reg=1e4 * eye, R_reg=1e4 * np.eye(m.nu), Q_reg_f=1e4 * eye,
                        H_reg_coef=1e-6, parallel=True, verbose=False)
    solver.fast_SLS_solver.verbose = False
    sol = solver.solve(np.array([0., 2.]))
    fast = solver.fast_SLS_solver
    eye, shift = np.eye(m.nx * (N + 1)), np.eye(N + 1, k=-1)
    ZA = np.kron(shift, np.eye(m.nx)) @ block_diag(*fast.A_list, np.zeros((m.nx, m.nx)))
    ZB = np.kron(shift, np.eye(m.nx)) @ block_diag(*fast.B_list, np.zeros((m.nx, m.nu)))
    Phi_xx, Phi_ux, Phi_xy, Phi_uy = (sol[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy"))
    np.testing.assert_allclose((eye - ZA) @ Phi_xx - ZB @ Phi_ux, eye, atol=1e-8)
    np.testing.assert_allclose((eye - ZA) @ Phi_xy - ZB @ Phi_uy, 0, atol=1e-8)
