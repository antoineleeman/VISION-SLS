"""The components of an experiment and how they meet.

    plan = planner.solve(x0, goal, obstacles)             # vision_sls.solver: mathematics only
    controller.reset(Plan.from_solution(plan))            # vision_sls.control
    observation = simulator.observe(state)                # vision_sls.simulation: a state, or a camera image
    measurement = perception.measure(observation, noise)  # vision_sls.perception
    state = simulator.step(state, controller.act(t, measurement), disturbance)
    rates = evaluator.metrics(states)                     # vision_sls.evaluation

Each one sees only these interfaces: the solver knows no simulator, network or figure, and a new simulator or
network is one more class that follows them, registered in vision_sls.experiments.components.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Plan:
    """A nominal trajectory and the system responses of its feedback, as the planner stores them."""

    nominal_x: np.ndarray  # [nx, N + 1]
    nominal_u: np.ndarray  # [nu, N]
    Phi_xx: np.ndarray
    Phi_ux: np.ndarray
    Phi_xy: np.ndarray
    Phi_uy: np.ndarray

    @property
    def horizon(self) -> int:
        return self.nominal_u.shape[1]

    @classmethod
    def from_mapping(cls, stored: Mapping[str, np.ndarray]) -> "Plan":
        """From the entries of a stored plan, data/<name>.npz."""
        return cls(stored["nominal_traj"], stored["nominal_input"], stored["Phi_xx"], stored["Phi_ux"],
                   stored["Phi_xy"], stored["Phi_uy"])

    @classmethod
    def load(cls, path: str | Path) -> "Plan":
        with np.load(path) as stored:
            return cls.from_mapping(stored)


@runtime_checkable
class Planner(Protocol):
    """Solves the planning problem: trajectory, feedback and its constraint tightening."""

    def solve(self, x0: np.ndarray, xG: np.ndarray | None, obstacles: Any) -> Any: ...


@runtime_checkable
class Controller(Protocol):
    """Computes the inputs from the measurements, along a plan."""

    uses_measurements: bool  # if False, act gets None and the observations are not computed

    def reset(self, plan: Plan) -> None:
        """Start a new run along this plan."""

    def act(self, t: int, measurement: np.ndarray | None) -> np.ndarray:
        """Input at time step t, given the measurement of this step."""
        ...


@runtime_checkable
class Simulator(Protocol):
    """The robot and its surroundings. Without state of its own: several runs can share one."""

    def initial_state(self, x0: np.ndarray, deviation: np.ndarray | None) -> np.ndarray:
        """Where a run starts: the planned start, moved by a deviation of the initial state."""
        ...

    def step(self, state: np.ndarray, u: np.ndarray, w: np.ndarray) -> np.ndarray:
        """The next state, under input u and process disturbance w."""
        ...

    def observe(self, state: np.ndarray) -> Any:
        """What the sensor gets at a state: the state itself, or a camera image."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class Perception(Protocol):
    """From what the sensor gets to a measurement, in the coordinates of the planner: y = C x + noise."""

    def measure(self, observation: Any, noise: np.ndarray) -> np.ndarray:
        """noise: the sensor noise drawn for this step; a perception that has its own may ignore it."""
        ...
