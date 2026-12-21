"""The components on their own and together: controllers, simulators, perception, evaluator, registry and sweep."""

import csv
import subprocess
import sys

import numpy as np
import pytest

from vision_sls.control import OpenLoopController, SLSController
from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.evaluation import Disturbance, Evaluator
from vision_sls.experiments import ExperimentConfig, main
from vision_sls.experiments import components as registry
from vision_sls.experiments.scenarios import DISTURBANCES, make_scenario, short_hash
from vision_sls.experiments.sweep import main as sweep
from vision_sls.interfaces import Controller, Perception, Plan, Simulator
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator, true_model


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """A light-dark plan."""
    output = tmp_path_factory.mktemp("plan")
    assert main(["light-dark", "ours", "0", "--set", "tolerance=0.002", "--output", str(output)]) == 0
    return output, Plan.load(output / "data/light-dark.npz")


def test_components_follow_the_interfaces():
    m = LightDark_OF()
    assert isinstance(SLSController(m.C), Controller) and isinstance(OpenLoopController(), Controller)
    assert isinstance(ModelSimulator(m), Simulator)
    assert isinstance(ModelSensor(m), Perception)


def test_solver_knows_no_simulator_perception_or_figure():
    code = ("import sys; import vision_sls.solver.SCP_OF_SLS, vision_sls.experiments.scenarios as s; "
            "[s.SCENARIOS[n](0) for n in ('light-dark', 'parking-lot', 'quadrotor')]; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & {'torch', 'pybullet', 'pydrake', 'torchvision'}))")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "[]"


class StillSimulator:
    """Follows the inputs exactly, and records what the controller is asked to see."""

    def __init__(self, model):
        self.inner, self.observed = ModelSimulator(model), []

    def initial_state(self, x0, deviation):
        return self.inner.initial_state(x0, deviation)

    def step(self, state, u, w):
        return self.inner.step(state, u, np.zeros_like(w))

    def observe(self, state):
        self.observed.append(state.copy())
        return state

    def close(self):
        pass


def no_disturbance(m, N, rng, rollout):
    return Disturbance(np.zeros((m.nx, N)), np.zeros((m.ny, N)))


def test_without_disturbance_both_controllers_follow_the_plan(stored):
    _, plan = stored
    m = LightDark_OF()
    simulator = StillSimulator(m)
    result = Evaluator(m, no_disturbance).run(plan, plan.nominal_x[:, 0], simulator, SLSController(m.C), ModelSensor(m),
                                              count=2, seed=0)
    for key in ("rollout_states", "rollout_states_open"):
        np.testing.assert_allclose(result[key], np.broadcast_to(plan.nominal_x, result[key].shape), atol=1e-6)
    assert len(simulator.observed) == 2 * plan.horizon  # the open loop sees nothing
    np.testing.assert_array_equal(simulator.observed[0], simulator.observed[1])  # the first two see the initial state


def test_evaluator_counts_violations():
    m = LightDark_OF()
    evaluator = Evaluator(m, no_disturbance, obstacles=((np.array([5.0, 5.0]), 0.5),))
    inside, outside = np.zeros((m.nx, 3)), np.full((m.nx, 3), 100.0)
    collision = np.tile(np.array([[5.0], [5.0]]), (1, 3))
    rates = evaluator.metrics(np.stack([inside, outside, collision]))
    assert rates == {"success_rate": pytest.approx(1 / 3), "violation_rate": pytest.approx(2 / 3)}


def test_true_model_changes_the_simulated_robot_only():
    m = LightDark_OF()
    true = true_model(m, {"noise*": 2, "dt": 0.5})
    assert true.noise == 2 * m.noise
    assert true.dt == 0.5 and m.dt != 0.5
    assert true_model(m, {}) is m
    for wrong in ({"unknown": 1}, {"ode": 1}, {"E_init": [1.0]}, {"_private": 1}):
        with pytest.raises(ValueError):
            true_model(m, wrong)


def test_true_model_changes_the_rollouts_not_the_plan(stored, tmp_path):
    output, _ = stored
    assert main(["light-dark", "ours", "10", "--true", "noise*=3", "--output", str(output)], simulate_only=True) == 0
    assert main(["light-dark", "ours", "10", "--output", str(output)], simulate_only=True) == 0
    data = sorted(output.glob("data/rollout*.npz"))
    assert [path.name for path in data] == ["rollout.npz", f"rollout_true-{short_hash({'noise*': 3})}.npz"]
    nominal, disturbed = (np.load(path)["rollout_states"] for path in data)
    assert np.abs(nominal - disturbed).max() > 1e-3


def test_open_loop_controller_matches_the_open_loop_rollouts(stored):
    output, _ = stored
    assert main(["light-dark", "ours", "5", "--controller", "open-loop", "--output", str(output)], simulate_only=True) == 0
    assert main(["light-dark", "ours", "5", "--output", str(output)], simulate_only=True) == 0
    open_loop, sls = np.load(output / "data/rollout_open-loop.npz"), np.load(output / "data/rollout.npz")
    # the reference starts without the deviation of the initial state; light-dark integrates, so it stays the same
    shift = open_loop["rollout_states"] - sls["rollout_states_open"]
    np.testing.assert_allclose(shift, np.broadcast_to(shift[:, :, :1], shift.shape), atol=1e-12)
    assert np.abs(shift).max() > 1e-3


@pytest.mark.parametrize(("name", "simulator", "perception"), [("light-dark", "model", "model"),
                                                               ("parking-lot", "pybullet", "dino"),
                                                               ("quadrotor", "pybullet", "dino")])
def test_registry_resolves_the_defaults(name, simulator, perception):
    scenario = make_scenario(ExperimentConfig(name))
    names = registry.resolve(scenario, ExperimentConfig(name))
    assert names == {"controller": "sls", "simulator": simulator, "perception": perception}
    with pytest.raises(ValueError, match="unknown simulator"):
        registry.resolve(scenario, ExperimentConfig(name, simulator="isaac"))


@pytest.mark.parametrize("arguments", [["--simulator", "isaac"], ["--true", "unknown=1"], ["--controller", "mpc"]])
def test_wrong_components_are_rejected(arguments, tmp_path):
    with pytest.raises(SystemExit):
        main(["light-dark", *arguments, "--output", str(tmp_path)])


def test_sweep_solves_each_plan_once(tmp_path):
    arguments = ["light-dark", "ours", "4", "--set", "tolerance=0.002", "--vary", "true.noise*=1,2", "--vary", "seed=1,2",
                 "--output", str(tmp_path)]
    assert sweep(arguments) == 0
    rows = list(csv.DictReader((tmp_path / "sweep.csv").open()))
    assert [(row["true.noise*"], row["seed"]) for row in rows] == [("1", "1"), ("1", "2"), ("2", "1"), ("2", "2")]
    assert len({row["plan"] for row in rows}) == 1 and len({row["rollouts"] for row in rows}) == 4
    plans = list(tmp_path.glob("data/sweep_plan_*.npz"))
    assert len(plans) == 1
    solved = plans[0].stat().st_mtime_ns
    assert sweep(arguments) == 0  # again: the plan is reused
    assert plans[0].stat().st_mtime_ns == solved


@pytest.mark.parametrize("axis", ["rollouts=1,2", "unknown=1", "seed"])
def test_sweep_rejects_wrong_axes(axis, tmp_path):
    with pytest.raises(SystemExit):
        sweep(["light-dark", "--vary", axis, "--output", str(tmp_path)])


@pytest.mark.parametrize("name", ["turtlebot", "parking-lot-sdp"])  # the humanoid needs its compiled dynamics
def test_single_task_experiments(name):
    scenario = make_scenario(ExperimentConfig(name))
    assert scenario.x0.shape == (scenario.model.nx,)
    with pytest.raises(ValueError, match="no task"):
        make_scenario(ExperimentConfig(name, index=1))


def test_turtlebot_plans_as_on_the_robot():
    scenario = make_scenario(ExperimentConfig("turtlebot", "CE"))
    config = scenario.solver_config(ExperimentConfig("turtlebot", "CE"))
    assert config.certainty_equivalent and config.qp_solver == "osqp" and config.H_reg_coef == 2.0
    m = scenario.model
    np.testing.assert_array_equal(np.ravel(m.measurement(np.ones(5), np.ones(3))), m.C @ np.ones(5) + 0.05)


def test_disturbance_models():
    m = LightDark_OF()
    rng = np.random.RandomState(3)
    uniform = DISTURBANCES["uniform"](m, 5, rng, 0)
    np.testing.assert_allclose(np.linalg.norm(uniform.process, axis=0), 1.0)
    assert uniform.initial is None
    down = DISTURBANCES["one-state-down"](m, 5, rng, 1)
    assert (down.process[1] == -1).all() and (down.process[0] == 0).all()
    assert (DISTURBANCES["one-state-down"](m, 5, rng, m.nx).process == 0).all()


def test_disturbance_option_changes_the_rollouts(stored):
    output, _ = stored
    assert main(["light-dark", "ours", "5", "--disturbance", "uniform", "--output", str(output)], simulate_only=True) == 0
    assert np.load(output / "data/rollout_uniform.npz")["rollout_states"].shape[0] == 5
    with pytest.raises(SystemExit):
        main(["light-dark", "--disturbance", "unknown", "--output", str(output)])


def test_solver_config_selects_the_tube():
    from vision_sls.solver.config import SolverConfig

    assert SolverConfig(tube="mosek").tube == "mosek"
    with pytest.raises(ValueError, match="tube"):
        SolverConfig(tube="sdp")
