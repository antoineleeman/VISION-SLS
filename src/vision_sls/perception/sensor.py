"""The measurement equation of a robot model, as a perception."""

from typing import Any

import numpy as np


class ModelSensor:
    """y = model.measurement(state, noise): what the planner assumes, without images. The observation is the state."""

    def __init__(self, model: Any):
        self.model = model

    def measure(self, observation: np.ndarray, noise: np.ndarray) -> np.ndarray:
        return np.array(self.model.measurement(observation, noise))
