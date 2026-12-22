"""Solver, controller, simulator and evaluator together, on the nonlinear models: the guarantee of the plan, and failures."""

import numpy as np
import pytest

from vision_sls.control import SLSPolicy
from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.evaluation import Disturbance, Evaluator
from vision_sls.experiments import ExperimentConfig
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.interfaces import Plan
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator


class RecordingPolicy(SLSPolicy):
    """Keeps the inputs, [num_envs, nu, N]."""

    def reset(self, env_ids):
        super().reset(env_ids)
        self.inputs = np.zeros((len(self.t), *self.plan.nominal_u.shape))

    def act(self, observations):
        t, inputs = self.t[0], super().act(observations)
        self.inputs[:, :, t] = inputs
        return inputs


class ClosedLoop:
    """A plan with its feedback, on the robot that it was made for."""

    def __init__(self, name, index):
        self.scenario = scenario = make_scenario(ExperimentConfig(name, index=index))
        self.m = scenario.model
        solver = scenario.make_solver(ExperimentConfig(name, index=index))
        self.solution = solution = solver.solve(scenario.x0, scenario.xG, scenario.obstacles)
        assert solution.converged
        self.response, self.E, self.F = (solver.current_iteration[key] for key in ("response", "E_list", "F_list"))
        self.plan = Plan(solution.primal_x, solution.primal_u,
                         *(solution[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy")))
        self.evaluator = Evaluator(self.m, None, scenario.obstacles, scenario.position_dims)

    def run(self, noise):
        """:param noise: per run, w [N + 1, nw] with the one of the initial state first, and v [N, nv]"""
        policy = RecordingPolicy(self.plan, self.m.C, len(noise))
        starts = [self.scenario.x0 + self.E[0] @ w[0] for w, _ in noise]
        disturbances = [Disturbance(process=w[1:].T, sensor=v.T) for w, v in noise]
        states = self.evaluator.simulate(self.plan.horizon, policy, starts, disturbances, ModelSimulator(self.m),
                                         ModelSensor(self.m))
        return states, policy.inputs

    def worst_noise(self, k, constraint):
        """Of norm 1 at each step: what moves the linearised closed loop furthest towards a constraint of step k."""
        Phi, N, nx = self.response, self.plan.horizon, self.m.nx
        gx, gu = (np.asarray(self.m.Gf)[constraint], None) if k == N else np.split(np.asarray(self.m.G)[constraint], [nx])
        w, v = np.zeros((N + 1, self.m.nw)), np.zeros((N + 1, self.m.nv))
        for j in range(k + 1):
            from_w, from_v = gx @ Phi.xx[k, j], gx @ Phi.xy[k, j]
            if k < N:
                from_w, from_v = from_w + gu @ Phi.ux[k, j], from_v + gu @ Phi.uy[k, j]
            w[j], v[j] = unit(from_w @ self.E[j]), unit(from_v @ self.F[j])
        return w, v[:N]


def unit(rows):
    norm = np.linalg.norm(rows, axis=-1, keepdims=True)
    return np.divide(rows, norm, out=np.zeros_like(rows), where=norm > 1e-12)


@pytest.fixture(scope="module", params=[("light-dark", 0), ("parking-lot", 1)], ids=["light-dark", "parking-lot"])
def loop(request):
    return ClosedLoop(*request.param)


def test_random_noise_violates_no_constraint(loop):
    rng, N, count = np.random.default_rng(0), loop.plan.horizon, 100
    noise = [(unit(rng.normal(size=(N + 1, loop.m.nw))), unit(rng.normal(size=(N, loop.m.nv)))) for _ in range(count)]
    states, _ = loop.run(noise)
    assert loop.evaluator.metrics(states) == {"success_rate": 1.0, "violation_rate": 0.0}


def test_worst_noise_reaches_the_edge_of_the_tube(loop):
    """The tube is neither too small nor needlessly large. Not exactly 1: it comes from the linearised model, and the
    noise of light-dark depends on where the robot is."""
    N, m = loop.plan.horizon, loop.m
    cases = [(k, i) for k in (N // 3, 2 * N // 3, N - 1) for i in range(m.ni)] + [(N, i) for i in range(m.ni_f)]
    states, inputs = loop.run([loop.worst_noise(k, i) for k, i in cases])
    assert loop.evaluator.metrics(states) == {"success_rate": 1.0, "violation_rate": 0.0}

    ratios = []
    for run, (k, i) in enumerate(cases):
        deviation = states[run, :, k] - loop.plan.nominal_x[:, k]
        if k == N:
            moved, tube = np.asarray(m.Gf)[i] @ deviation, loop.solution["backoff_f"][i]
        else:
            deviation = np.concatenate([deviation, inputs[run, :, k] - loop.plan.nominal_u[:, k]])
            moved, tube = np.asarray(m.G)[i] @ deviation, loop.solution["backoff"][k, i]
        ratios.append(moved / tube)
    np.testing.assert_allclose(ratios, 1.0, atol=0.1)


NO_FEEDBACK = {"nominal_x": np.zeros((2, 6)), "nominal_u": np.zeros((2, 5)), "Phi_xx": np.eye(12),
               "Phi_ux": np.zeros((12, 12)), "Phi_xy": np.zeros((12, 12)), "Phi_uy": np.kron(np.tri(6), -0.1 * np.eye(2))}


class FaultySensor(ModelSensor):
    """Gives something else than the measurement, at its fourth call: step 1 of the second of two environments."""

    def __init__(self, model, fault):
        super().__init__(model)
        self.fault, self.calls = fault, 0

    def measure(self, observation, noise):
        self.calls += 1
        return self.fault if self.calls == 4 else super().measure(observation, noise)


@pytest.mark.parametrize("fault, message", [
    (np.array([np.nan, 0.0]), "environment 1 at step 1 is not finite"),
    (np.array([0.0, np.inf]), "environment 1 at step 1 is not finite"),
    (np.zeros(1), "1 values for environment 1 at step 1, expected 2"),
    (np.zeros(3), "3 values for environment 1 at step 1, expected 2"),
    (None, "1 values for environment 1 at step 1, expected 2"),  # a missing frame
], ids=["nan", "inf", "too short", "too long", "missing"])
def test_a_sensor_failure_is_named(fault, message):
    m, plan = LightDark_OF(), Plan(**NO_FEEDBACK)
    still = [Disturbance(np.zeros((2, 5)), np.zeros((2, 5)))] * 2
    with pytest.raises(ValueError, match=message):
        Evaluator(m, None).simulate(5, SLSPolicy(plan, m.C, 2), [np.zeros(2)] * 2, still, ModelSimulator(m),
                                    FaultySensor(m, fault))


def test_the_controller_rejects_an_invalid_measurement_without_a_step():
    """Also without the evaluator, such as on a robot: the same step can be tried again."""
    policy, valid = SLSPolicy(Plan(**NO_FEEDBACK), np.eye(2), 1), {"measurement": np.ones((1, 2))}
    expected = SLSPolicy(Plan(**NO_FEEDBACK), np.eye(2), 1).act(valid)
    for wrong in (np.ones((1, 1)), np.ones(2), np.ones((2, 2)), np.array([[np.nan, 1.0]])):
        with pytest.raises(ValueError, match="measurement"):
            policy.act({"measurement": wrong})
    np.testing.assert_array_equal(policy.act(valid), expected)


class DivergingSimulator(ModelSimulator):
    """A robot that starts with x > 1 leaves the finite numbers at its first step."""

    def step(self, state, u, w):
        return np.full_like(state, np.nan) if state[0] > 1 else super().step(state, u, w)


def test_a_robot_that_diverges_fails_alone():
    m, plan = LightDark_OF(), Plan(**NO_FEEDBACK)
    evaluator, still = Evaluator(m, None), Disturbance(np.zeros((2, 5)), np.zeros((2, 5)))
    good, bad = np.array([0.1, 0.0]), np.array([1.5, 0.0])
    both = evaluator.simulate(5, SLSPolicy(plan, m.C, 2), [bad, good], [still] * 2, DivergingSimulator(m), ModelSensor(m))
    alone = evaluator.simulate(5, SLSPolicy(plan, m.C, 1), [good], [still], DivergingSimulator(m), ModelSensor(m))
    assert np.isnan(both[0, :, 1:]).all()
    np.testing.assert_array_equal(both[1], alone[0])
    assert evaluator.metrics(both) == {"success_rate": 0.5, "violation_rate": 0.5}
