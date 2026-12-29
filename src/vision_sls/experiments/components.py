"""The controllers, simulators and perceptions of this package, and how a configuration puts them together. To add one,
from here or from another package, see registry.py."""

from pathlib import Path
from typing import Any

from vision_sls.control import OpenLoopPolicy, SLSPolicy
from vision_sls.control.cbf import LearnedCBFPolicy
from vision_sls.control.robust_cbf import RobustCBFPolicy
from vision_sls.evaluation import Sampler
from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.planners import nominal_planner
from vision_sls.experiments.record import describe_problem, plan_settings
from vision_sls.experiments.registry import (
    CONTROLLERS,
    DISTURBANCES,
    PERCEPTIONS,
    PLANNERS,
    SIMULATORS,
    ExperimentPlanner,
    register_controller,
    register_perception,
    register_simulator,
)
from vision_sls.experiments.scenarios import Scenario, make_scenario
from vision_sls.interfaces import Perception, Plan, Policy, Simulator
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator, true_model

ROOT = Path(__file__).resolve().parents[3]  # the repository: scenes and networks are in expe/<scenario>
CBF_NETWORK = ROOT / "expe/learned_cbf/checkpoints/distance.pt"
LOCAL_NETWORKS = ROOT / "expe/rendering/checkpoints"


def assets(scenario: Scenario) -> Path:
    if scenario.assets is None:
        raise ValueError("this experiment has no scene or network files")
    folder = ROOT / "expe" / scenario.assets
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found: images need a checkout of the repository")
    return folder


# what a scenario has to have

def renders_images(scenario: Scenario) -> bool:
    return scenario.camera is not None and scenario.sensor == "image"


def has_lidar(scenario: Scenario) -> bool:
    return scenario.camera is not None and scenario.sensor == "scan"


def sees_images(scenario: Scenario) -> bool:
    return scenario.network is not None and scenario.sensor == "image"


def sees_scans(scenario: Scenario) -> bool:
    return scenario.network is not None and scenario.sensor == "scan"


def camera(scenario: Scenario) -> Any:
    """The scenario's PyBullet camera, from its scene files if it has any."""
    if scenario.camera is None or scenario.sensor != "image":
        raise ValueError("this experiment has no PyBullet scene")
    return scenario.camera(assets(scenario) if scenario.assets else None)


@register_simulator("model", gives="state")
def _model_simulator(scenario: Scenario, model: Any) -> Simulator:
    """The model's equations; the sensor sees the state."""
    return ModelSimulator(model)


@register_simulator("pybullet", gives="image", available=renders_images)
def _pybullet(scenario: Scenario, model: Any) -> Simulator:
    """The model's equations; the sensor is a camera in a rendered scene."""
    return ModelSimulator(model, camera=camera(scenario))


@register_simulator("lidar", gives="scan", available=has_lidar)
def _lidar(scenario: Scenario, model: Any) -> Simulator:
    """The model's equations; the sensor measures the distances to the walls of the hallway."""
    assert scenario.camera is not None  # see available
    return ModelSimulator(model, camera=scenario.camera(assets(scenario)))


@register_perception("model", takes="state")
def _model_sensor(scenario: Scenario, model: Any) -> Perception:
    """The model's measurement equation."""
    return ModelSensor(model)


@register_perception("dino", takes="image", available=sees_images)  # DINOv2 and a trained head
@register_perception("lidar", takes="scan", available=sees_scans)
def _network(scenario: Scenario, model: Any) -> Perception:
    assert scenario.network is not None  # see available
    return scenario.network(assets(scenario), scenario.model)


@register_perception("dino-local", takes="image", available=sees_images)
def _local_network(scenario: Scenario, model: Any) -> Perception:
    """The same, with a head trained on the images of this computer: see expe/rendering."""
    assert scenario.network is not None  # see available
    checkpoint = LOCAL_NETWORKS / f"{scenario.assets}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{checkpoint} not found: train it with expe/rendering/train_head.py")
    return scenario.network(assets(scenario), scenario.model, checkpoint)


@register_perception("lidar-state", takes="scan", measures="state", available=lambda scenario: scenario.state_network is not None)
def _state_network(scenario: Scenario, model: Any) -> Perception:
    """Trained to measure the state itself instead of the planner's C x."""
    assert scenario.state_network is not None  # see available
    return scenario.state_network(assets(scenario))


@register_controller("sls", information=SLSPolicy.information)
def _sls(scenario: Scenario, plan: Plan, num_envs: int, simulator: Simulator) -> Policy:
    return SLSPolicy(plan, scenario.model.C, num_envs)


@register_controller("sls-torch", information=SLSPolicy.information)
def _torch_sls(scenario: Scenario, plan: Plan, num_envs: int, simulator: Simulator) -> Policy:
    """The same on a GPU, if there is one."""
    from vision_sls.control.torch_sls import TorchSLSPolicy  # only when asked for: torch is optional

    return TorchSLSPolicy(plan, scenario.model.C, num_envs)


@register_controller("open-loop", information=OpenLoopPolicy.information)
def _open_loop(scenario: Scenario, plan: Plan, num_envs: int, simulator: Simulator) -> Policy:
    return OpenLoopPolicy(plan, num_envs)


@register_controller("cbf", information=LearnedCBFPolicy.information, planner="nominal",
                     available=lambda scenario: scenario.cbf_planner is not None)
def _cbf(scenario: Scenario, plan: Plan, num_envs: int, simulator: Simulator) -> Policy:
    """The learned CBF baseline."""
    from vision_sls.control.torch_sls import default_device
    from vision_sls.perception.distance import DistanceNetwork, ObstacleDistance
    device = default_device()
    distance = ObstacleDistance(simulator.camera, DistanceNetwork.load(CBF_NETWORK, device), device)  # type: ignore[attr-defined]
    return LearnedCBFPolicy(plan, scenario.model, nominal_planner(scenario), distance, num_envs)


def _robust_cbf(scenario: Scenario, **options: float) -> Policy:
    assert scenario.cbf_target is not None  # see available
    m = scenario.model
    return RobustCBFPolicy((-m.g[m.nx + m.nu], m.g[0]), scenario.cbf_target, m.g[m.nx : m.nx + m.nu], **options)


def _drives_along_walls(scenario: Scenario) -> bool:
    return scenario.cbf_target is not None


@register_controller("robust-cbf", information=RobustCBFPolicy.information, planner="straight", available=_drives_along_walls)
def _with_margin(scenario: Scenario, plan: Plan, num_envs: int, simulator: Simulator) -> Policy:
    """The baseline of the F1/10 car."""
    return _robust_cbf(scenario)


@register_controller("vanilla-cbf", information=RobustCBFPolicy.information, planner="straight", available=_drives_along_walls)
def _without_margin(scenario: Scenario, plan: Plan, num_envs: int, simulator: Simulator) -> Policy:
    """The same, but it trusts its measurements."""
    return _robust_cbf(scenario, margin=0.0)


def resolve(scenario: Scenario, config: ExperimentConfig) -> dict[str, str]:
    """Names of the controller, simulator and perception: those of the configuration, else of the experiment.

    Raises ValueError if the scenario lacks one of them, or if they do not fit together, before anything is planned.
    """
    names = {"controller": config.controller, "simulator": config.simulator or scenario.simulator,
             "perception": config.perception or scenario.perception}
    entries: tuple[tuple[str, dict[str, Any]], ...] = (
        ("controller", CONTROLLERS), ("simulator", SIMULATORS), ("perception", PERCEPTIONS))
    for kind, known in entries:
        if names[kind] not in known:
            raise ValueError(f"unknown {kind} {names[kind]!r}, choose from {', '.join(known)}")
        if not known[names[kind]].available(scenario):
            raise ValueError(f"{config.scenario} has no {kind} {names[kind]!r}")
    check_contract(**names)
    if CONTROLLERS[names["controller"]].planner not in PLANNERS:
        raise ValueError(f"the controller {names['controller']} names an unknown planner, choose from {', '.join(PLANNERS)}")
    if config.disturbance is not None and config.disturbance not in DISTURBANCES:
        raise ValueError(f"unknown disturbance {config.disturbance!r}, choose from {', '.join(DISTURBANCES)}")
    return names


def check_contract(controller: str, simulator: str, perception: str) -> None:
    """Raise ValueError unless the simulator and the perception give the controller what its information declares."""
    needs, gives, sensor = CONTROLLERS[controller].information, SIMULATORS[simulator].gives, PERCEPTIONS[perception]
    if "measurement" in needs.observes:
        if sensor.takes != gives:
            raise ValueError(f"the perception {perception} takes {sensor.takes}s, but the simulator {simulator} gives {gives}s")
        if sensor.measures != needs.measures:
            raise ValueError(f"the controller {controller} needs measurements of the {needs.measures}, but the perception "
                             f"{perception} measures the {sensor.measures}")
    if ("image" in needs.observes or "renderer" in needs.knows) and gives != "image":
        raise ValueError(f"the controller {controller} needs images, but the simulator {simulator} gives {gives}s")


def planner_name(config: ExperimentConfig) -> str:
    return CONTROLLERS[config.controller].planner


def make_planner(scenario: Scenario, config: ExperimentConfig) -> ExperimentPlanner:
    """The one that the controller names."""
    return PLANNERS[planner_name(config)](scenario, config)


def settings_of(config: ExperimentConfig) -> dict[str, Any]:
    """All that the plan of this configuration depends on, see record.plan_settings."""
    scenario = make_scenario(config)
    return plan_settings(make_planner(scenario, config).settings(), describe_problem(scenario, config))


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
    simulator = SIMULATORS[names["simulator"]].make(scenario, model)
    try:
        entry = CONTROLLERS[names["controller"]]
        controller = entry.make(scenario, plan, config.rollouts, simulator)
        if controller.information != entry.information:
            raise ValueError(f"the controller {names['controller']} is registered with {entry.information}, but the policy "
                             f"declares {controller.information}")
        perception = PERCEPTIONS[names["perception"]].make(scenario, model)
    except BaseException:
        simulator.close()
        raise
    return controller, simulator, perception
