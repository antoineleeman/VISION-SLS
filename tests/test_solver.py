import os
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import block_diag

from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.dyn.unicycle_of_perception import Unicycle_OF
from vision_sls.solver.config import SolverConfig
from vision_sls.solver.linearization import Linearizer
from vision_sls.solver.parallel_riccati import warmup
from vision_sls.solver.results import Status
from vision_sls.solver.SCP_OF_SLS import SCP_OF_SLS
from vision_sls.solver.tube import LinearSystem, MosekTube, RiccatiTube, SystemResponse, TubeWeights, tube_cost
from vision_sls.solver.tube_cost import TubeCostModel

MOSEK_LICENCES = [Path(os.environ.get("MOSEKLM_LICENSE_FILE", "")), Path.home() / "mosek" / "mosek.lic"]


X0 = np.array([0., 2.])


def make_solver(N=20, **options):
    m = LightDark_OF()
    eye = np.eye(2)
    options = {"parallel": True, "verbose": False, "H_reg_coef": 1e-6} | options
    return m, SCP_OF_SLS(N, eye, np.eye(m.nu), m, 50 * eye, Q_reg=1e4 * eye, R_reg=1e4 * np.eye(m.nu), Q_reg_f=1e4 * eye,
                         **options)


def solve(parallel, repeat=1):
    m, solver = make_solver(parallel=parallel)
    for _ in range(repeat):
        sol = solver.solve(X0)
        solver.reset()
    assert sol.converged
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
    N = 20
    m, solver = make_solver(N)
    sol = solver.solve(X0)
    fast = solver.fast_SLS_solver
    eye, shift = np.eye(m.nx * (N + 1)), np.eye(N + 1, k=-1)
    ZA = np.kron(shift, np.eye(m.nx)) @ block_diag(*fast.A_list, np.zeros((m.nx, m.nx)))
    ZB = np.kron(shift, np.eye(m.nx)) @ block_diag(*fast.B_list, np.zeros((m.nx, m.nu)))
    Phi_xx, Phi_ux, Phi_xy, Phi_uy = (sol[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy"))
    np.testing.assert_allclose((eye - ZA) @ Phi_xx - ZB @ Phi_ux, eye, atol=1e-8)
    np.testing.assert_allclose((eye - ZA) @ Phi_xy - ZB @ Phi_uy, 0, atol=1e-8)


def test_backend_is_replaceable():
    class Recorder:
        calls = 0

        def solve(self, *args):
            self.calls += 1
            return RiccatiTube(parallel=True).solve(*args)

    recorder = Recorder()
    sol = make_solver(tube=recorder)[1].solve(X0)
    assert recorder.calls > 0
    np.testing.assert_array_equal(sol.primal_x, solve(True)[1].primal_x)


@pytest.mark.slow  # minutes
def test_mosek_matches_riccati():
    if not any(path.is_file() for path in MOSEK_LICENCES):
        pytest.skip("no MOSEK licence")
    pytest.importorskip("mosek")
    _, riccati = solve(True)
    mosek = make_solver(tube=MosekTube())[1].solve(X0)
    assert mosek.converged
    np.testing.assert_allclose(mosek.primal_x, riccati.primal_x, atol=2e-3)
    np.testing.assert_allclose(mosek.backoff, riccati.backoff, atol=2e-3)
    assert mosek.cost == pytest.approx(riccati.cost, rel=1e-4)


def test_iteration_limit_is_reported():
    sol = make_solver(max_iterations=2)[1].solve(X0)
    assert sol.status is Status.MAX_ITERATIONS
    assert sol.success  # the last plan is still there
    assert not sol.converged


def test_infeasible_start_is_reported():
    sol = make_solver()[1].solve(np.array([1e3, 1e3]))
    assert sol.status is Status.NO_INITIAL_TRAJECTORY
    assert not sol["success"]
    assert "primal_x" not in sol


def test_unknown_or_invalid_options_are_rejected():
    with pytest.raises(TypeError, match="delay"):
        make_solver(delay=True)
    with pytest.raises(ValueError, match="tolerance"):
        SolverConfig(tolerance=0)


@pytest.mark.parametrize("option, value", [("qp_solver", "typo"), ("tube", "typo"), ("H_reg_coef", -1.0),
                                           ("H_reg_coef", float("nan")), ("tolerance", "small"),
                                           ("max_iterations", 2.5), ("fast_max_iterations", True)])
def test_the_invalid_option_is_named(option, value):
    with pytest.raises(ValueError, match=option):
        SolverConfig(**{option: value})


@pytest.mark.parametrize("x0, xG, obstacles, message", [
    (np.zeros(3), None, (), "start x0 must have shape"),
    (np.array([np.nan, 2.0]), None, (), "start x0 must be finite"),
    (X0, np.zeros(3), (), "goal xG must have shape"),
    (X0, np.array([0.0, np.inf]), (), "goal xG must be finite"),
    (X0, None, ((np.zeros(3), 1.0),), "center of obstacle 0"),
    (X0, None, ((np.zeros(2), -1.0),), "radius of obstacle 0"),
])
def test_an_invalid_task_is_named(x0, xG, obstacles, message):
    with pytest.raises(ValueError, match=message):
        make_solver()[1].solve(x0, xG, obstacles)


@pytest.mark.parametrize("change, message", [
    ({"N": 0}, "horizon"), ({"N": 2.5}, "horizon"), ({"dt": -0.1}, "time step"), ({"dt": 0.0}, "time step"),
    ({"Q": np.eye(3)}, "Q must have shape"), ({"R": np.nan * np.eye(2)}, "R must be finite"),
    ({"Qf": np.eye(1)}, "Qf must have shape"),
])
def test_an_invalid_problem_is_named(change, message):
    problem = {"N": 10, "Q": np.eye(2), "R": np.eye(2), "Qf": np.eye(2), "dt": 0.2, **change}
    m = LightDark_OF()
    m.dt = problem.pop("dt")
    with pytest.raises(ValueError, match=message):
        SCP_OF_SLS(problem["N"], problem["Q"], problem["R"], m, problem["Qf"])


def test_solution_is_a_mapping():
    _, sol = solve(True)
    assert sol["primal_x"] is sol.primal_x
    assert dict(sol)["status"] is Status.CONVERGED
    assert {"success", "Phi_xx", "Phi_xx_mat", "dual_mu", "it_data"} <= set(sol)


def test_tube_cost_model_matches_finite_differences():
    m, solver = make_solver()
    solver.solve(X0)
    it, model, weights = solver.current_iteration, solver.tube_cost_model, solver.fast_SLS_solver.weights
    x, u, N = it["primal_x"], it["primal_u"], solver.N

    def cost(x, u):
        lists = solver.linearizer.along(x, u)
        system = LinearSystem.stack(*(lists[f"{name}_list"] for name in "ABCEF"), m.G, m.Gf)
        return tube_cost(system, weights, it["response"])

    gradient, hessian = model.quadratize(it["primal_vec"], it["response"])
    rng = np.random.default_rng(0)
    for _ in range(5):
        dx, du, h = rng.standard_normal(x.shape), rng.standard_normal(u.shape), 1e-5
        direction = np.concatenate([np.vstack([dx[:, :N], du]).ravel(order="F"), dx[:, N], np.zeros(m.ni_f)])
        slope = (cost(x + h * dx, u + h * du) - cost(x - h * dx, u - h * du)) / (2 * h)
        assert float(direction @ np.array(gradient).ravel()) == pytest.approx(slope, rel=1e-5, abs=1e-5)
    assert np.linalg.eigvalsh(np.array(hessian)).min() > 0  # the QP solvers need a convex cost


def test_process_noise_is_that_of_the_step_before():
    """E_j is how w moves x_j. That of the car depends on its heading and speed when the step starts."""
    m, N, h, rng = Unicycle_OF(), 4, 1e-6, np.random.default_rng(0)
    x, u = rng.standard_normal((m.nx, N + 1)), rng.standard_normal((m.nu, N))
    E = Linearizer(m).along(x, u)["E_list"]
    for j in range(1, N + 1):
        step = [np.ravel(m.ddyn(x[:, j - 1], u[:, j - 1], sign * h * w)) for w in np.eye(m.nw) for sign in (1, -1)]
        np.testing.assert_allclose(E[j], (np.array(step[::2]) - np.array(step[1::2])).T / (2 * h), atol=1e-8)
    assert np.abs(E[1] - Linearizer(m, delayed_process_noise=False).along(x, u)["E_list"][1]).max() > 1e-4  # the paper


@pytest.mark.parametrize("delayed", [True, False])
def test_gradient_of_the_tube_cost_uses_the_noise_of_the_tube(delayed):
    """For the car, whose process and sensor noise both depend on the plan."""
    m, N, rng = Unicycle_OF(), 4, np.random.default_rng(0)
    linearizer = Linearizer(m, delayed_process_noise=delayed)
    weights = TubeWeights(np.eye(m.nx), np.eye(m.nu), np.eye(m.nx))
    causal = np.tri(N + 1)[:, :, None, None]
    response = SystemResponse(*(causal * rng.standard_normal((N + 1, N + 1, *shape)) for shape in
                                ((m.nx, m.nx), (m.nu, m.nx), (m.nx, m.ny), (m.nu, m.ny))))
    response.ux[N], response.uy[N] = 0, 0  # no input after the last step
    model = TubeCostModel(m, N, weights, linearizer.E_fun, linearizer.F_fun, delayed_process_noise=delayed)
    x, u, h = 0.3 * rng.standard_normal((m.nx, N + 1)), rng.standard_normal((m.nu, N)), 1e-5

    def cost(x, u):
        lists = linearizer.along(x, u)
        return tube_cost(LinearSystem.stack(*(lists[f"{name}_list"] for name in "ABCEF"), m.G, m.Gf), weights, response)

    def stacked(x, u):
        return np.concatenate([np.vstack([x[:, :N], u]).ravel(order="F"), x[:, N], np.zeros(m.ni_f)])

    gradient = np.array(model.quadratize(stacked(x, u), response)[0]).ravel()
    for _ in range(5):
        dx, du = rng.standard_normal(x.shape), rng.standard_normal(u.shape)
        slope = (cost(x + h * dx, u + h * du) - cost(x - h * dx, u - h * du)) / (2 * h)
        assert stacked(dx, du) @ gradient == pytest.approx(slope, rel=1e-6)


@pytest.mark.parametrize("qp_solver", ["qpoases", "osqp"])
def test_infeasible_qp_is_told_from_solver_failure(qp_solver, monkeypatch):
    _, solver = make_solver(qp_solver=qp_solver)
    assert solver.solve(X0).converged
    qp = solver.fast_SLS_solver.solver_forward
    inequalities = np.isinf(np.array(qp.lbg).ravel())
    qp.ubg = np.array(qp.ubg).ravel() - 1e3 * inequalities
    result = qp.solve(np.zeros(2))
    assert not result["success"]
    assert result["infeasible"] or qp_solver == "osqp"  # older OSQP versions only run out of iterations

    class GivesUp:
        def __call__(self, **problem):
            return {}

        def stats(self):
            return {"success": False, "return_status": "maximum iterations reached"}

    monkeypatch.setattr(qp, "solver_qp", GivesUp())
    solver.reset()
    sol = solver.solve(X0)
    assert sol.status is Status.QP_FAILED
    assert not sol.success


@pytest.mark.parametrize("name", ["A_list", "g_list", "E_list", "F_list"])
def test_nan_is_a_failure_not_an_infeasible_problem(name, monkeypatch):
    _, solver = make_solver()
    along = solver.linearizer.along

    def broken(x, u):
        lists = along(x, u)
        lists[name][3] = np.full(np.shape(lists[name][3]), np.nan)
        return lists

    monkeypatch.setattr(solver.linearizer, "along", broken)
    assert solver.solve(X0).status is Status.QP_FAILED
