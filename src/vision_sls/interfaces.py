"""The components of an experiment and how they meet.

    plan = planner.solve(x0, goal, obstacles)                  # vision_sls.solver: mathematics only
    policy.reset(env_ids)                                      # vision_sls.control: a batch of environments
    observation = simulator.observe(state)                     # vision_sls.simulation: a state, or a camera image
    measurement = perception.measure(observation, noise)       # vision_sls.perception
    actions = policy.act({"measurement": ..., "state": ...})   # only what the policy declares it observes
    state = simulator.step(state, action, disturbance)
    rates = evaluator.metrics(states)                          # vision_sls.evaluation

Each one sees only these interfaces: the solver knows no simulator, network or figure, and a new simulator, network
or policy is one more class that follows them, registered in vision_sls.experiments.components.

Policies are Protocols, not base classes: a policy from another library (a PPO or diffusion policy, a network trained
by imitation) fits as it is, without inheriting from anything here.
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
    # Block matrices, lower block triangular: block (k, j) is how the noise of step j moves the state or input of step k
    Phi_xx: np.ndarray  # [(N + 1) nx, (N + 1) nx], state from process noise
    Phi_ux: np.ndarray  # [(N + 1) nu, (N + 1) nx], input from process noise
    Phi_xy: np.ndarray  # [(N + 1) nx, (N + 1) ny], state from measurement noise
    Phi_uy: np.ndarray  # [(N + 1) nu, (N + 1) ny], input from measurement noise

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


OBSERVATIONS = ("measurement", "state", "image")  # what a policy can observe, see Information


@dataclass(frozen=True)
class Information:
    """What a policy is given, so that comparisons between policies can account for it.

    observes: per step, a subset of OBSERVATIONS. "measurement": y_t, of the state before, as the planner assumes,
        through the perception. "state": the true state x_t. "image": what the camera sees, as the measurement does.
    knows: beforehand, such as "plan", "model" (equations, constraints), "noise bound".
    """

    observes: frozenset[str] = frozenset()
    knows: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        unknown = set(self.observes) - set(OBSERVATIONS)
        if unknown:
            raise ValueError(f"cannot observe {sorted(unknown)}, choose from {', '.join(OBSERVATIONS)}")

    def to_dict(self) -> dict[str, list[str]]:
        return {"observes": sorted(self.observes), "knows": sorted(self.knows)}


Observations = dict[str, Any]  # name in OBSERVATIONS -> [num_envs, ...] array, or tensor for a torch policy


@runtime_checkable
class Policy(Protocol):
    """Computes the inputs of a batch of environments, which advance together, one step per call to act.

    A policy written for torch sets an attribute device: it then gets torch tensors on that device, and may return one.
    """

    information: Information

    def reset(self, env_ids: np.ndarray) -> None:
        """Start new runs in these environments, out of range(num_envs)."""

    def act(self, observations: Observations) -> Any:
        """Inputs of all environments, [num_envs, nu], from what they observe at this step."""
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
