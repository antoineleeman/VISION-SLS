"""Try a plan: run a controller in a simulator through a perception, and measure how it does."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from vision_sls.control import OpenLoopController, measured_step
from vision_sls.interfaces import Controller, Perception, Plan, Simulator

TOLERANCE = 1e-3


@dataclass(frozen=True)
class Disturbance:
    process: np.ndarray  # [nw, N]
    sensor: np.ndarray  # [nv, N]
    initial: np.ndarray | None = None  # [nx], deviation of the initial state


Sampler = Callable[[Any, int, np.random.RandomState, int], Disturbance]  # model, N, generator, rollout
Observer = Callable[[int, int, Any], None]  # rollout, time step, observation


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


class Evaluator:
    """Runs the rollouts of a plan and measures them against the task: constraints, obstacles and goal region."""

    def __init__(self, model: Any, sample: Sampler, obstacles=(), position_dims: int = 2):
        """
        :param model: the planner's model: dimensions and constraints of the task
        :param sample: the disturbances of each rollout
        :param position_dims: states that have to reach the goal region
        """
        self.model, self.sample, self.obstacles, self.position_dims = model, sample, obstacles, position_dims

    def run(self, plan: Plan, x0: np.ndarray, simulator: Simulator, controller: Controller, perception: Perception,
            count: int, seed: int, observer: Observer | None = None) -> dict[str, Any]:
        """count rollouts with the controller, and the same ones open loop, under the same disturbances.

        As in the published results, the open-loop reference starts at the planned initial state, without the deviation
        of the initial state that the controller has to correct.
        """
        N, nx = plan.horizon, self.model.nx
        rng = np.random.RandomState(seed)  # not default_rng: keeps the disturbances of the published results
        closed, opened = np.zeros((count, nx, N + 1)), np.zeros((count, nx, N + 1))
        open_loop = OpenLoopController()
        for rollout in range(count):
            disturbance = self.sample(self.model, N, rng, rollout)
            for states, control, deviation in ((closed[rollout], controller, disturbance.initial),
                                               (opened[rollout], open_loop, None)):
                control.reset(plan)
                states[:, 0] = simulator.initial_state(x0, deviation)
                for t in range(N):
                    measurement = None
                    if control.uses_measurements:
                        observation = simulator.observe(states[:, measured_step(t)])
                        if observer is not None:
                            observer(rollout, t, observation)
                        measurement = perception.measure(observation, disturbance.sensor[:, t])
                    u = control.act(t, measurement)
                    states[:, t + 1] = simulator.step(states[:, t], u, disturbance.process[:, t])

        errors = {name: np.linalg.norm(states[:, :, 1:] - plan.nominal_x[:, 1:], axis=1)
                  for name, states in (("feedback", closed), ("openloop", opened))}
        return {"rollout_states": closed, "rollout_states_open": opened,
                **{f"{name}_error": error.sum() for name, error in errors.items()},
                **{f"{name}_error_terminal": error[:, -1].sum() for name, error in errors.items()}}

    def metrics(self, states: np.ndarray) -> dict[str, float]:
        """Share of the rollouts that reach the goal region without collision, and that violate any constraint."""
        m = self.model
        nx, nu = m.nx, m.nu
        upper, lower = m.g[:nx], -m.g[nx + nu : 2 * nx + nu]
        upper_f, lower_f = m.gf[:nx], -m.gf[nx:]
        path, final = states[:, :, :-1], states[:, :, -1]
        path_ok = ((path >= lower[:, None] - TOLERANCE) & (path <= upper[:, None] + TOLERANCE)).all(axis=(1, 2))
        final_ok = (final >= lower_f - TOLERANCE) & (final <= upper_f + TOLERANCE)
        collides = np.zeros(len(states), dtype=bool)
        for center, radius in self.obstacles:
            distance2 = np.sum((states[:, :2] - np.reshape(center, (1, 2, 1))) ** 2, axis=1)
            collides |= (distance2 <= radius**2 + 1e-4).any(axis=1)
        return {"success_rate": float(np.mean(final_ok[:, :self.position_dims].all(axis=1) & ~collides)),
                "violation_rate": float(np.mean(~path_ok | ~final_ok.all(axis=1) | collides))}
