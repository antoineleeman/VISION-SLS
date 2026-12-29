"""Run the experiments: python -m vision_sls.experiments --help; sweeps: python -m vision_sls.experiments.sweep --help"""

from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.registry import SCENARIOS
from vision_sls.experiments.runner import main, parse, plan, save_rollouts
from vision_sls.experiments.scenarios import Scenario

__all__ = ["SCENARIOS", "ExperimentConfig", "Scenario", "main", "parse", "plan", "save_rollouts"]
