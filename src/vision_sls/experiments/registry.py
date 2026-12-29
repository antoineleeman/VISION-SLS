"""The components that a configuration can name, and how to add one from outside this package:

    from vision_sls.experiments.registry import register_controller

    @register_controller("mine", information=MyPolicy.information)
    def my_policy(scenario, plan, num_envs, simulator):
        return MyPolicy(plan, num_envs)

A script registers its components and then calls vision_sls.experiments.main. An installed package names its module as an
entry point instead, and the command line finds it:

    [project.entry-points."vision_sls.components"]
    mine = "my_package.components"

The components of this package are registered in components.py, planners.py and scenarios.py in the same way.
"""

import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import numpy as np

from vision_sls.evaluation import Sampler
from vision_sls.interfaces import Information, Perception, Plan, Policy, Simulator

if TYPE_CHECKING:
    from vision_sls.experiments.config import ExperimentConfig
    from vision_sls.experiments.scenarios import Scenario

ENTRY_POINTS = "vision_sls.components"
Available = Callable[["Scenario"], bool]
F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class Planned:
    """What a planner found. Without a usable plan, arrays is None."""

    status: str
    arrays: Mapping[str, np.ndarray] | None  # of data/<name>.npz, with at least those of Plan.from_mapping
    seconds: float
    reason: str | None = None
    record: Mapping[str, Any] = field(default_factory=dict)  # what else to store about it
    warning: str | None = None
    draw: Callable[[str, Path], None] | None = None  # its figure, from a title and a file


class ExperimentPlanner(Protocol):
    """Makes the plan of an experiment, once, before any rollout."""

    def settings(self) -> dict[str, Any]:
        """All that the plan depends on, besides the problem of the scenario. Must not solve anything."""
        ...

    def solve(self) -> Planned: ...


@dataclass(frozen=True)
class ControllerEntry:
    make: Callable[["Scenario", Plan, int, Simulator], Policy]  # the simulator: for a policy that uses its renderer
    information: Information
    planner: str  # name in PLANNERS
    available: Available


@dataclass(frozen=True)
class SimulatorEntry:
    make: Callable[["Scenario", Any], Simulator]  # from the experiment and the simulated robot's model
    gives: str
    available: Available


@dataclass(frozen=True)
class PerceptionEntry:
    make: Callable[["Scenario", Any], Perception]  # from the experiment and the simulated robot's model
    takes: str
    measures: str
    available: Available


CONTROLLERS: dict[str, ControllerEntry] = {}
SIMULATORS: dict[str, SimulatorEntry] = {}
PERCEPTIONS: dict[str, PerceptionEntry] = {}
PLANNERS: dict[str, Callable[["Scenario", "ExperimentConfig"], ExperimentPlanner]] = {}
SCENARIOS: dict[str, Callable[[int], "Scenario"]] = {}  # from the index of the start and goal
DISTURBANCES: dict[str, Sampler] = {}  # of the rollouts; each scenario has its own default


def always(scenario: "Scenario") -> bool:
    return True


def add(entries: dict[str, Any], kind: str, name: str, entry: Any) -> None:
    if name in entries:
        raise ValueError(f"there is already a {kind} {name!r}")
    entries[name] = entry


def register_controller(name: str, *, information: Information, planner: str = "sls", available: Available = always
                        ) -> Callable[[F], F]:
    """Of a function (scenario, plan, num_envs, simulator) -> Policy.

    :param information: that of the policy, so that a wrong combination is an error before anything is planned
    :param planner: which plan the policy gets, a name in PLANNERS
    :param available: whether a scenario has what the policy needs
    """
    def register(make: F) -> F:
        add(CONTROLLERS, "controller", name, ControllerEntry(make, information, planner, available))
        return make

    return register


def register_simulator(name: str, *, gives: str, available: Available = always) -> Callable[[F], F]:
    """Of a function (scenario, model of the simulated robot) -> Simulator.

    :param gives: what observe returns: "state", "image", "scan", or another name that a perception takes
    """
    def register(make: F) -> F:
        add(SIMULATORS, "simulator", name, SimulatorEntry(make, gives, available))
        return make

    return register


def register_perception(name: str, *, takes: str, measures: str = "output", available: Available = always
                        ) -> Callable[[F], F]:
    """Of a function (scenario, model of the simulated robot) -> Perception.

    :param takes: what the simulator has to give
    :param measures: "output", the C x of the planner's model, or "state", as in Information.measures
    """
    def register(make: F) -> F:
        add(PERCEPTIONS, "perception", name, PerceptionEntry(make, takes, measures, available))
        return make

    return register


def register_planner(name: str) -> Callable[[F], F]:
    """Of a class, or a function, (scenario, config) -> ExperimentPlanner."""
    def register(make: F) -> F:
        add(PLANNERS, "planner", name, make)
        return make

    return register


def register_scenario(name: str) -> Callable[[F], F]:
    """Of a function (index of the start and goal) -> Scenario."""
    def register(make: F) -> F:
        add(SCENARIOS, "scenario", name, make)
        return make

    return register


def register_disturbance(name: str) -> Callable[[F], F]:
    """Of a function (model, N, generator, rollout) -> Disturbance."""
    def register(sample: F) -> F:
        add(DISTURBANCES, "disturbance", name, sample)
        return sample

    return register


@cache
def load_extensions() -> None:
    """Import the modules that installed packages name as entry points, once. One that fails does not stop the others."""
    for point in entry_points(group=ENTRY_POINTS):
        try:
            point.load()
        except Exception as error:
            print(f"warning: the components of {point.value} are missing: {type(error).__name__}: {error}", file=sys.stderr)
