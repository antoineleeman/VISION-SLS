"""Output feedback from the system responses of a plan."""

import numpy as np

from vision_sls.interfaces import Plan


def measured_step(t: int) -> int:
    """The state measured at time step t. As in the planner, the measurement sees the state before, and the first
    one sees the initial state."""
    return max(t - 1, 0)


class SLSController:
    """u_t = nominal u_t + K_t (measurements so far - their nominal values), with K = Phi_uy - Phi_ux Phi_xx^-1 Phi_xy."""

    uses_measurements = True

    def __init__(self, C: np.ndarray):
        """:param C: measurement matrix of the planner's model, gives the nominal measurements"""
        self.C = np.asarray(C)

    def reset(self, plan: Plan) -> None:
        self.plan = plan
        self.gain = plan.Phi_uy - plan.Phi_ux @ np.linalg.inv(plan.Phi_xx) @ plan.Phi_xy
        N = plan.horizon
        self.expected = self.C @ plan.nominal_x[:, [measured_step(t) for t in range(N)]]
        self.innovation = np.zeros((self.C.shape[0], N))

    def act(self, t: int, measurement: np.ndarray | None) -> np.ndarray:
        if measurement is None:
            raise ValueError("the SLS controller needs a measurement at every step")
        nu, ny = self.plan.nominal_u.shape[0], self.C.shape[0]
        self.innovation[:, t] = np.ravel(measurement) - self.expected[:, t]
        feedback = self.gain[t * nu : (t + 1) * nu, : (t + 1) * ny] @ self.innovation[:, : t + 1].ravel(order="F")
        return self.plan.nominal_u[:, t] + feedback


class OpenLoopController:
    """The nominal inputs, whatever is measured."""

    uses_measurements = False

    def reset(self, plan: Plan) -> None:
        self.plan = plan

    def act(self, t: int, measurement: np.ndarray | None) -> np.ndarray:
        return self.plan.nominal_u[:, t]
