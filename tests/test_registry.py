"""Components from outside this package: registered, checked against each other, planned for and run like ours."""

import json
import re
import sys
from importlib.metadata import EntryPoint
from pathlib import Path

import numpy as np
import pytest

from vision_sls.control import OpenLoopPolicy
from vision_sls.experiments import ExperimentConfig, components, main, registry
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.interfaces import Information
from vision_sls.simulation import ModelSimulator

DOCS = Path(__file__).parents[1] / "docs/code.md"
REGISTRIES = ("CONTROLLERS", "SIMULATORS", "PERCEPTIONS", "PLANNERS", "SCENARIOS", "DISTURBANCES")


@pytest.fixture(autouse=True)
def clean():
    """Remove what a test registers."""
    before = {name: dict(getattr(registry, name)) for name in REGISTRIES}
    yield
    for name, entries in before.items():
        found = getattr(registry, name)
        found.clear()
        found.update(entries)
    registry.load_extensions.cache_clear()


def resolve(**choice):
    config = ExperimentConfig(**choice)
    return components.resolve(make_scenario(config), config)


@pytest.mark.parametrize(("choice", "message"), [
    ({"scenario": "parking-lot", "simulator": "model"}, "dino takes images, but the simulator model gives states"),
    ({"scenario": "parking-lot", "perception": "model"}, "model takes states, but the simulator pybullet gives images"),
    ({"scenario": "light-dark", "simulator": "pybullet"}, "light-dark has no simulator 'pybullet'"),
    ({"scenario": "light-dark", "perception": "dino"}, "light-dark has no perception 'dino'"),
    ({"scenario": "f1tenth", "simulator": "pybullet"}, "f1tenth has no simulator 'pybullet'"),
    ({"scenario": "parking-lot", "simulator": "model", "perception": "model", "controller": "cbf"},
     "cbf needs images, but the simulator model gives states")])
def test_what_does_not_fit_together_is_an_error_before_planning(choice, message):
    with pytest.raises(ValueError, match=message):
        resolve(**choice)


def test_a_controller_that_measures_nothing_needs_no_perception():
    assert resolve(scenario="parking-lot", simulator="model", controller="open-loop")["perception"] == "dino"


def test_every_controller_names_a_planner():
    assert {entry.planner for entry in registry.CONTROLLERS.values()} == set(registry.PLANNERS)


def test_images_are_promised_only_by_a_simulator_that_renders():
    images = Information(observes=frozenset({"image"}))
    registry.register_controller("sees", information=images)(lambda scenario, plan, num_envs, simulator: None)
    assert resolve(scenario="parking-lot", controller="sees")["simulator"] == "pybullet"
    with pytest.raises(ValueError, match="sees needs images"):
        resolve(scenario="light-dark", controller="sees")


def test_a_policy_cannot_ask_for_more_than_its_registration(tmp_path):
    @registry.register_controller("more", information=OpenLoopPolicy.information)
    def more(scenario, plan, num_envs, simulator):
        policy = OpenLoopPolicy(plan, num_envs)
        policy.information = Information(observes=frozenset({"state"}))
        return policy

    with pytest.raises(ValueError, match="more is registered with"):
        main(["light-dark", "--controller", "more", "--rollouts", "1", "--output", str(tmp_path)])


def test_a_name_is_registered_once():
    with pytest.raises(ValueError, match="already a controller 'sls'"):
        registry.register_controller("sls", information=OpenLoopPolicy.information)(lambda *arguments: None)


def test_a_planner_of_ones_own(tmp_path):
    """The harness runs it, stores its plan and checks its settings, without knowing it."""
    @registry.register_planner("still")
    class Still:
        def __init__(self, scenario, config):
            self.scenario = scenario

        def settings(self):
            return {"planner": "still"}

        def solve(self):
            from vision_sls.experiments.planners import without_feedback

            m, N = self.scenario.model, self.scenario.N
            x = np.tile(self.scenario.x0[:, None], N + 1)
            return registry.Planned("converged", without_feedback(self.scenario, x, np.zeros((m.nu, N))), 0.0)

    @registry.register_controller("still", information=OpenLoopPolicy.information, planner="still")
    def still(scenario, plan, num_envs, simulator):
        return OpenLoopPolicy(plan, num_envs)

    @registry.register_simulator("quiet", gives="state")
    def quiet(scenario, model):
        simulator = ModelSimulator(model)
        step = simulator.step
        simulator.step = lambda states, inputs, disturbances: step(states, inputs, 0 * disturbances)
        return simulator

    assert main(["light-dark", "--controller", "still", "--simulator", "quiet", "--rollouts", "2", "--output", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "data/light-dark_still.json").read_text())["solver"] == {"planner": "still"}
    states = np.load(tmp_path / "data/rollout_still_quiet.npz")["rollout_states"]
    np.testing.assert_allclose(states, np.broadcast_to(states[:, :, :1], states.shape), atol=1e-12)


def test_the_example_of_the_docs_runs_from_an_installed_package(tmp_path, monkeypatch):
    """The code of docs/code.md as a module that is only named by an entry point."""
    example, = re.findall(r"```python\n(.*?)```", DOCS.read_text(), flags=re.DOTALL)
    (tmp_path / "my_controller.py").write_text(example)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "my_controller", raising=False)
    points = [EntryPoint("broken", "no_such_module", registry.ENTRY_POINTS), EntryPoint("mine", "my_controller", registry.ENTRY_POINTS)]
    monkeypatch.setattr(registry, "entry_points", lambda group: points if group == registry.ENTRY_POINTS else [])
    registry.load_extensions.cache_clear()
    assert main(["light-dark", "--controller", "proportional", "--rollouts", "5", "--output", str(tmp_path)]) == 0
    record = json.loads((tmp_path / "data/rollout_proportional.json").read_text())
    assert record["components"]["controller"] == "proportional" and record["success_rate"] == 1


def test_a_broken_extension_is_a_warning(monkeypatch, capsys):
    monkeypatch.setattr(registry, "entry_points", lambda group: [EntryPoint("broken", "no_such_module", group)])
    registry.load_extensions.cache_clear()
    registry.load_extensions()
    assert "the components of no_such_module are missing" in capsys.readouterr().err
