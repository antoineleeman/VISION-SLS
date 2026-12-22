"""Policies that follow a plan: output feedback from its system responses, or its nominal inputs."""

import numpy as np

from vision_sls.interfaces import Information, Observations, Plan


def measured_step(t: int) -> int:
    """The state measured at time step t. As in the planner, the measurement sees the state before, and the first
    one sees the initial state."""
    return max(t - 1, 0)


class SLSPolicy:
    """u_t = nominal u_t + K_t (measurements so far - their nominal values), with K = Phi_uy - Phi_ux Phi_xx^-1 Phi_xy.

    Every later input depends on each measurement, so a missing or invalid one raises an error instead of an input.
    """

    information = Information(observes=frozenset({"measurement"}), knows=frozenset({"plan", "model"}))

    def __init__(self, plan: Plan, C: np.ndarray, num_envs: int):
        """:param C: measurement matrix of the planner's model, gives the nominal measurements"""
        self.plan, self.C = plan, np.asarray(C)
        self.gain = plan.Phi_uy - plan.Phi_ux @ np.linalg.inv(plan.Phi_xx) @ plan.Phi_xy
        N, ny = plan.horizon, self.C.shape[0]
        self.expected = self.C @ plan.nominal_x[:, [measured_step(t) for t in range(N)]]
        self.innovation = np.zeros((num_envs, ny, N))
        self.t = np.zeros(num_envs, dtype=int)

    def reset(self, env_ids: np.ndarray) -> None:
        self.innovation[env_ids] = 0.0
        self.t[env_ids] = 0

    def act(self, observations: Observations) -> np.ndarray:
        nu, ny = self.plan.nominal_u.shape[0], self.C.shape[0]
        measurements = np.asarray(observations["measurement"], dtype=float)
        if measurements.shape != (len(self.t), ny):
            raise ValueError(f"the measurements must have shape {(len(self.t), ny)}, got {measurements.shape}")
        invalid = np.flatnonzero(~np.isfinite(measurements).all(axis=1))
        if invalid.size:
            env = invalid[0]
            raise ValueError(f"the measurement of environment {env} at step {self.t[env]} is not finite: {measurements[env]}")
        inputs = np.zeros((len(self.t), nu))
        for env, t in enumerate(self.t):  # environments may be at different steps after a partial reset
            history = self.innovation[env]
            history[:, t] = measurements[env] - self.expected[:, t]
            feedback = self.gain[t * nu : (t + 1) * nu, : (t + 1) * ny] @ history[:, : t + 1].ravel(order="F")
            inputs[env] = self.plan.nominal_u[:, t] + feedback
        self.t += 1
        return inputs


class OpenLoopPolicy:
    """The nominal inputs, whatever is measured."""

    information = Information(knows=frozenset({"plan"}))

    def __init__(self, plan: Plan, num_envs: int):
        self.plan = plan
        self.t = np.zeros(num_envs, dtype=int)

    def reset(self, env_ids: np.ndarray) -> None:
        self.t[env_ids] = 0

    def act(self, observations: Observations) -> np.ndarray:
        inputs = self.plan.nominal_u[:, self.t].T
        self.t += 1
        return inputs
