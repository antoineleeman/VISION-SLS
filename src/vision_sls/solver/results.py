"""Results of the output-feedback SLS solvers."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any

import numpy as np

Array = np.ndarray | None


class Status(str, Enum):
    CONVERGED = "converged"
    MAX_ITERATIONS = "max_iterations"  # the last plan is returned
    INFEASIBLE = "infeasible"
    QP_FAILED = "qp_failed"  # the QP solver gave up, the problem may still be feasible
    NO_INITIAL_TRAJECTORY = "no_initial_trajectory"


@dataclass(frozen=True)
class SCPSolution(Mapping[str, Any]):
    """Plan and tube. Every entry is also available as solution["name"], if it was computed."""

    status: Status
    iterations: int | None = None

    primal_x: Array = None  # nominal states [nx, N + 1]
    primal_u: Array = None  # nominal inputs [nu, N]
    initial_x: Array = None  # trajectory that the SCP started from
    initial_u: Array = None

    backoff: Array = None  # tightening of the stage constraints [N, ni]
    backoff_x: Array = None  # tube of the states [N + 1, nx]
    backoff_u: Array = None  # tube of the inputs [N, nu]
    backoff_f: Array = None  # tightening of the terminal constraints [ni_f]
    initial_backoff_x: Array = None  # tube after the first iteration

    Phi_xx_mat: Array = None  # closed-loop responses
    Phi_ux_mat: Array = None
    Phi_xy_mat: Array = None
    Phi_uy_mat: Array = None

    cost: float | None = None
    cost_nominal: float | None = None
    cost_tube: float | None = None

    extra: dict[str, Any] = field(default_factory=dict, repr=False)  # duals, linearisation, iteration history

    @property
    def converged(self) -> bool:
        return self.status is Status.CONVERGED

    @property
    def success(self) -> bool:
        """There is a plan, but maybe not a converged one: check `converged`."""
        return self.status in (Status.CONVERGED, Status.MAX_ITERATIONS)

    @classmethod
    def from_iteration(cls, status: Status, iteration: Mapping[str, Any]) -> "SCPSolution":
        names = {f.name for f in fields(cls)} - {"status", "extra"}
        known = {key: value for key, value in iteration.items() if key in names}
        return cls(status, **known, extra={key: value for key, value in iteration.items() if key not in names})

    def _entries(self) -> dict[str, Any]:
        own = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "extra"}
        return {"success": self.success, **{key: value for key, value in own.items() if value is not None}, **self.extra}

    def __getitem__(self, key: str) -> Any:
        return self._entries()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries())

    def __len__(self) -> int:
        return len(self._entries())
