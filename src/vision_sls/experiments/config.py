"""What to run: everything needed to repeat an experiment.

An experiment file, in YAML, groups what the plan and what the rollouts depend on; leave out what keeps its default:

    scenario: parking-lot
    plan:
      variant: ours            # ours, CE or nonrobust
      index: 0                 # start and goal
      solver: {tolerance: 1.0e-4}
    rollouts:
      count: 50
      seed: 42
      controller: sls          # names in vision_sls.experiments.components
      simulator: pybullet
      perception: dino
      disturbance: light-dark  # name in vision_sls.experiments.scenarios.DISTURBANCES
      true_model: {"E*": 2}    # the simulated robot, where it differs from the planner's model

The flat form of the run records (data/*.json) is read too.
"""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

VARIANTS: dict[str, dict[str, Any]] = {
    "ours": {},
    "CE": {"certainty_equivalent": True},
    "nonrobust": {"non_robust": True},
}


@dataclass(frozen=True)
class ExperimentConfig:
    scenario: str
    variant: str = "ours"
    index: int = 0  # which start and goal
    seed: int = 42  # disturbances of the rollouts
    rollouts: int = 50
    solver: dict[str, Any] = field(default_factory=dict)  # fields of SolverConfig that replace those of the scenario
    # the rollouts: names in vision_sls.experiments.components, None for the default of the scenario
    controller: str = "sls"
    simulator: str | None = None
    perception: str | None = None
    disturbance: str | None = None  # name in scenarios.DISTURBANCES
    # coefficients of the simulated robot that differ from the planner's model: "name": value or "name*": factor
    true_model: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}, choose from {', '.join(VARIANTS)}")
        if self.index < 0 or self.rollouts < 0:
            raise ValueError("index and rollouts must not be negative")

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        """Read an experiment file (.yaml, .yml), or the configuration in the record of an earlier run (.json)."""
        text = Path(path).read_text()
        data = yaml.safe_load(text) if Path(path).suffix in (".yaml", ".yml") else json.loads(text)
        if not isinstance(data, Mapping):
            raise ValueError(f"{path}: expected a mapping of settings")
        return cls.from_mapping(data.get("config", data))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        """From the sections plan and rollouts, as in an experiment file, or from the flat fields."""
        flat = {key: value for key, value in data.items() if key not in SECTIONS or not isinstance(value, Mapping)}
        for section, names in SECTIONS.items():
            entries = data.get(section)
            if not isinstance(entries, Mapping):
                continue
            for key, value in entries.items():
                if key not in names:
                    raise ValueError(f"{section} has no setting {key!r}: choose from {', '.join(names)}")
                flat[names[key]] = value
        known = {f.name for f in fields(cls)}
        unknown = set(flat) - known
        if unknown:
            raise ValueError(f"unknown settings {sorted(unknown)}: choose from scenario, {', '.join(SECTIONS)}")
        for name in ("solver", "true_model"):  # YAML reads 1e-4 as a string, the command line as a number
            flat[name] = {key: number(value) for key, value in (flat.get(name) or {}).items()}
        return cls(**flat)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        """As an experiment file, with every setting."""
        flat = self.to_dict()
        sections = {section: {key: flat[name] for key, name in names.items()} for section, names in SECTIONS.items()}
        return yaml.safe_dump({"scenario": self.scenario, **sections}, sort_keys=False)

    def planner_key(self) -> dict[str, Any]:
        """What the plan depends on: runs that share it can share their plan."""
        return {"scenario": self.scenario, "variant": self.variant, "index": self.index, "solver": self.solver}

    def rollout_key(self) -> dict[str, Any]:
        """What the rollouts depend on, besides the plan and the number of rollouts."""
        return {"seed": self.seed, "controller": self.controller, "simulator": self.simulator,
                "perception": self.perception, "disturbance": self.disturbance, "true_model": self.true_model}


# section of an experiment file: its setting -> field of ExperimentConfig
SECTIONS: dict[str, dict[str, str]] = {
    "plan": {"variant": "variant", "index": "index", "solver": "solver"},
    "rollouts": {"count": "rollouts", "seed": "seed", "controller": "controller", "simulator": "simulator",
                 "perception": "perception", "disturbance": "disturbance", "true_model": "true_model"},
}


def number(value: Any) -> Any:
    """A string that reads as a number becomes one; anything else stays as it is."""
    if isinstance(value, str):
        try:
            return float(value) if any(c in value for c in ".eE") else int(value)
        except ValueError:
            return value
    return value
