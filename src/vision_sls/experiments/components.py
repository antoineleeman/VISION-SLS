"""The registry: which policy (controller), simulator and perception a configuration names. Add new ones here."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from vision_sls.control import OpenLoopPolicy, SLSPolicy
from vision_sls.evaluation import Sampler
from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.scenarios import DISTURBANCES, Scenario
from vision_sls.interfaces import Perception, Plan, Policy, Simulator
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator, true_model

ROOT = Path(__file__).resolve().parents[3]  # the repository: scenes and networks are in expe/<scenario>


def assets(scenario: Scenario) -> Path:
    if scenario.assets is None:
        raise ValueError("this experiment has no scene or network files")
    folder = ROOT / "expe" / scenario.assets
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found: images need a checkout of the repository")
    return folder


def camera(scenario: Scenario) -> Any:
    """The scenario's PyBullet camera, from its scene files if it has any."""
    if scenario.camera is None or scenario.simulator == "lidar":
        raise ValueError("this experiment has no PyBullet scene")
    return scenario.camera(assets(scenario) if scenario.assets else None)


def _pybullet(scenario: Scenario, model: Any) -> Simulator:
    return ModelSimulator(model, camera=camera(scenario))


def _lidar(scenario: Scenario, model: Any) -> Simulator:
    assert scenario.camera is not None  # see resolve
    return ModelSimulator(model, camera=scenario.camera(assets(scenario)))


def _network(scenario: Scenario, model: Any) -> Perception:
    if scenario.network is None:
        raise ValueError("this experiment has no perception network")
    return scenario.network(assets(scenario), scenario.model)


# from the experiment and the simulated robot's model
SIMULATORS: dict[str, Callable[[Scenario, Any], Simulator]] = {
    "model": lambda scenario, model: ModelSimulator(model),  # the model's equations, observes the state
    "pybullet": _pybullet,  # the model's equations, observes a rendered image
    "lidar": _lidar,  # the model's equations, observes the distances to the walls of the hallway
}
PERCEPTIONS: dict[str, Callable[[Scenario, Any], Perception]] = {
    "model": lambda scenario, model: ModelSensor(model),  # the model's measurement equation
    "dino": _network,  # DINOv2 and a trained head, on images
    "lidar": _network,  # a trained network, on LiDAR scans
}


def _torch_sls(scenario: Scenario, plan: Plan, num_envs: int) -> Policy:
    from vision_sls.control.torch_sls import TorchSLSPolicy  # only when asked for: torch is optional

    return TorchSLSPolicy(plan, scenario.model.C, num_envs)


# from the experiment, the plan and the number of environments; see interfaces.Policy
CONTROLLERS: dict[str, Callable[[Scenario, Plan, int], Policy]] = {
    "sls": lambda scenario, plan, num_envs: SLSPolicy(plan, scenario.model.C, num_envs),
    "sls-torch": _torch_sls,  # the same on a GPU, if there is one
    "open-loop": lambda scenario, plan, num_envs: OpenLoopPolicy(plan, num_envs),
}


def resolve(scenario: Scenario, config: ExperimentConfig) -> dict[str, str]:
    """Names of the controller, simulator and perception: those of the configuration, else of the experiment."""
    names = {"controller": config.controller, "simulator": config.simulator or scenario.simulator,
             "perception": config.perception or scenario.perception}
    for kind, registry in (("controller", CONTROLLERS), ("simulator", SIMULATORS), ("perception", PERCEPTIONS)):
        if names[kind] not in registry:
            raise ValueError(f"unknown {kind} {names[kind]!r}, choose from {', '.join(registry)}")
    for kind, default in (("simulator", scenario.simulator), ("perception", scenario.perception)):
        if names[kind] != "model" and (names[kind] == "lidar") != (default == "lidar"):
            raise ValueError(f"{config.scenario} has no {kind} {names[kind]!r}")
    if names["perception"] == "lidar" and names["simulator"] != "lidar":
        raise ValueError("the perception lidar needs the simulator lidar")
    if config.disturbance is not None and config.disturbance not in DISTURBANCES:
        raise ValueError(f"unknown disturbance {config.disturbance!r}, choose from {', '.join(DISTURBANCES)}")
    return names


def disturbance(scenario: Scenario, config: ExperimentConfig) -> Sampler:
    """The disturbances of the rollouts: those the configuration names, else the scenario's."""
    if config.disturbance is not None:
        return DISTURBANCES[config.disturbance]
    if scenario.sample is None:
        raise ValueError(f"{config.scenario} has no disturbances for rollouts, choose one with --disturbance")
    return scenario.sample


def build(scenario: Scenario, config: ExperimentConfig, plan: Plan) -> tuple[Policy, Simulator, Perception]:
    """The components of the rollouts, with a policy for config.rollouts environments. The simulated robot takes the
    coefficients of config.true_model."""
    names = resolve(scenario, config)
    model = true_model(scenario.model, config.true_model)
    controller = CONTROLLERS[names["controller"]](scenario, plan, config.rollouts)
    simulator = SIMULATORS[names["simulator"]](scenario, model)
    try:
        perception = PERCEPTIONS[names["perception"]](scenario, model)
    except BaseException:
        simulator.close()
        raise
    return controller, simulator, perception
