"""What to run: everything needed to repeat an experiment."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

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
        """Read a configuration, or the one stored in the record of an earlier run."""
        data = json.loads(Path(path).read_text())
        return cls(**data.get("config", data))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def planner_key(self) -> dict[str, Any]:
        """What the plan depends on: runs that share it can share their plan."""
        return {"scenario": self.scenario, "variant": self.variant, "index": self.index, "solver": self.solver}

    def rollout_key(self) -> dict[str, Any]:
        """What the rollouts depend on, besides the plan and the number of rollouts."""
        return {"seed": self.seed, "controller": self.controller, "simulator": self.simulator,
                "perception": self.perception, "disturbance": self.disturbance, "true_model": self.true_model}
