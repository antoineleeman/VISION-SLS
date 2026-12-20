"""Closed-loop simulation of a plan."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

TOLERANCE = 1e-3


@dataclass(frozen=True)
class Disturbance:
    process: np.ndarray  # [nw, N]
    sensor: np.ndarray  # [nv, N]
    initial: np.ndarray | None = None  # [nx]


Sampler = Callable[[Any, int, np.random.RandomState, int], Disturbance]  # model, N, generator, rollout
Sensor = Callable[[int, int, np.ndarray, np.ndarray], np.ndarray]  # rollout, time step, state, noise


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def feedback_gain(plan: Mapping[str, np.ndarray]) -> np.ndarray:
    return plan["Phi_uy"] - plan["Phi_ux"] @ np.linalg.inv(plan["Phi_xx"]) @ plan["Phi_xy"]


def simulate(m, plan, x0, sense: Sensor, sample: Sampler, count: int, seed: int, offset=0.0) -> dict[str, Any]:
    """Follow the plan with and without feedback.

    :param offset: from the states of the plan to those that the sensor measures
    """
    primal_x, primal_u, gain = plan["nominal_traj"], plan["nominal_input"], feedback_gain(plan)
    N, ny, nu = primal_u.shape[1], m.ny, m.nu
    rng = np.random.RandomState(seed)  # not default_rng: keeps the disturbances of the published results
    # like the solver, the sensor sees the state before; the first measurement is of the initial state
    seen = [max(t - 1, 0) for t in range(N)]
    expected = m.C @ (primal_x[:, seen] + np.reshape(offset, (-1, 1)))

    closed, opened = np.zeros((count, m.nx, N + 1)), np.zeros((count, m.nx, N + 1))
    for rollout in range(count):
        disturbance = sample(m, N, rng, rollout)
        x, x_open, innovation = closed[rollout], opened[rollout], np.zeros((ny, N))
        x[:, 0] = x_open[:, 0] = x0
        if disturbance.initial is not None:
            x[:, 0] += m.E_init @ disturbance.initial
        for t in range(N):
            measurement = sense(rollout, t, x[:, seen[t]], disturbance.sensor[:, t])
            innovation[:, t] = np.ravel(measurement) - expected[:, t]
            feedback = gain[t * nu : (t + 1) * nu, : (t + 1) * ny] @ innovation[:, : t + 1].ravel(order="F")
            w = disturbance.process[:, t]
            x[:, t + 1] = np.ravel(m.ddyn(x[:, t], primal_u[:, t] + feedback, w, m.dt))
            x_open[:, t + 1] = np.ravel(m.ddyn(x_open[:, t], primal_u[:, t], w, m.dt))

    errors = {name: np.linalg.norm(states[:, :, 1:] - primal_x[:, 1:], axis=1)
              for name, states in (("feedback", closed), ("openloop", opened))}
    return {"rollout_states": closed, "rollout_states_open": opened,
            **{f"{name}_error": error.sum() for name, error in errors.items()},
            **{f"{name}_error_terminal": error[:, -1].sum() for name, error in errors.items()}}


def evaluate(m, states: np.ndarray, obstacles=(), position_dims: int = 2) -> dict[str, float]:
    """Share of the rollouts that reach the goal region without collision, and that violate any constraint."""
    nx, nu = m.nx, m.nu
    upper, lower = m.g[:nx], -m.g[nx + nu : 2 * nx + nu]
    upper_f, lower_f = m.gf[:nx], -m.gf[nx:]
    path, final = states[:, :, :-1], states[:, :, -1]
    path_ok = ((path >= lower[:, None] - TOLERANCE) & (path <= upper[:, None] + TOLERANCE)).all(axis=(1, 2))
    final_ok = (final >= lower_f - TOLERANCE) & (final <= upper_f + TOLERANCE)
    collides = np.zeros(len(states), dtype=bool)
    for center, radius in obstacles:
        distance2 = np.sum((states[:, :2] - np.reshape(center, (1, 2, 1))) ** 2, axis=1)
        collides |= (distance2 <= radius**2 + 1e-4).any(axis=1)
    return {"success_rate": float(np.mean(final_ok[:, :position_dims].all(axis=1) & ~collides)),
            "violation_rate": float(np.mean(~path_ok | ~final_ok.all(axis=1) | collides))}
