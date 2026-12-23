import csv
import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from vision_sls.experiments import ExperimentConfig, main, save_rollouts
from vision_sls.experiments import components as components
from vision_sls.experiments.config import VARIANTS
from vision_sls.experiments.runner import parse
from vision_sls.experiments.scenarios import SCENARIOS, make_scenario


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One light-dark run, with rollouts."""
    output = tmp_path_factory.mktemp("run")
    assert main(["light-dark", "ours", "20", "--seed", "7", "--set", "tolerance=0.002", "--output", str(output)]) == 0
    return output


def test_record_describes_the_run(run):
    record = json.loads((run / "data/light-dark.json").read_text())
    assert record["config"] == {"scenario": "light-dark", "variant": "ours", "index": 0, "seed": 7, "rollouts": 20,
                                "solver": {"tolerance": 0.002}, "controller": "sls", "simulator": None,
                                "perception": None, "disturbance": None, "true_model": {}}
    assert record["status"] == "converged" and record["feasible"] and record["tube_converged"]
    assert record["dynamics_error"] < 1e-7 and record["max_constraint_violation"] < 1e-3
    assert record["solver"]["tolerance"] == 0.002
    assert {"casadi", "numpy"} <= set(record["packages"])
    rollouts = json.loads((run / "data/rollout.json").read_text())
    assert rollouts["plan_sha256"] == record["sha256"]
    assert rollouts["success_rate"] == 1 and rollouts["violation_rate"] == 0
    assert rollouts["components"] == {"controller": "sls", "simulator": "model", "perception": "model"}
    assert (run / "imgs/light-dark.png").exists()


def test_run_can_be_repeated_from_its_record(run, tmp_path):
    assert main(["--config", str(run / "data/light-dark.json"), "--output", str(tmp_path)]) == 0
    for name in ("light-dark", "rollout"):
        first, second = np.load(run / f"data/{name}.npz"), np.load(tmp_path / f"data/{name}.npz")
        for key in first.files:
            np.testing.assert_allclose(second[key], first[key], atol=1e-9, err_msg=key)


def test_seed_changes_the_rollouts(run, tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/light-dark.npz").write_bytes((run / "data/light-dark.npz").read_bytes())
    save_rollouts(ExperimentConfig("light-dark", seed=8, rollouts=20), output=tmp_path)
    states = [np.load(folder / "data/rollout.npz")["rollout_states"] for folder in (run, tmp_path)]
    assert np.abs(states[0] - states[1]).max() > 1e-3


def test_no_plan_is_saved_without_convergence(run, tmp_path):
    (tmp_path / "data").mkdir()
    plan = tmp_path / "data/light-dark.npz"
    plan.write_bytes(b"of an earlier run")
    assert main(["light-dark", "--set", "max_iterations=2", "--output", str(tmp_path)]) == 1
    assert json.loads(plan.with_suffix(".failed.json").read_text())["status"] == "max_iterations"
    assert plan.read_bytes() == b"of an earlier run"
    assert not plan.with_suffix(".json").exists()


def test_an_infeasible_plan_is_saved_with_a_warning_if_asked(tmp_path, capsys):
    options = ["--set", "max_iterations=2", "--set", "accept_unconverged=true"]
    assert main(["light-dark", "ours", "0", *options, "--output", str(tmp_path)]) == 0
    assert "light-dark is not feasible" in capsys.readouterr().err
    record = json.loads((tmp_path / "data/light-dark.json").read_text())
    assert not record["feasible"] and record["max_constraint_violation"] > 1e-3


@pytest.mark.parametrize("arguments", [[], ["unknown"], ["light-dark", "unknown"], ["light-dark", "--set", "tolerance"],
                                       ["light-dark", "--index", "-1"]])
def test_wrong_arguments_are_rejected(arguments, tmp_path):
    with pytest.raises(SystemExit):
        main([*arguments, "--output", str(tmp_path)])


@pytest.mark.parametrize("name", ["light-dark", "parking-lot", "quadrotor"])
def test_every_task_is_well_formed(name):
    for index in range(15):
        scenario = SCENARIOS[name](index)
        m = scenario.model
        assert scenario.x0.shape == (m.nx,)
        assert m.g.shape == (m.ni,) and m.gf.shape == (m.ni_f,)
        assert scenario.xG is None or scenario.xG.shape == (m.nx,)
    files = {make_scenario(config).file_names(config) for variant in VARIANTS for index in range(2)
             if (config := ExperimentConfig(name, variant, index))}
    assert len(files) == 2 * len(VARIANTS)  # no run overwrites another one
    with pytest.raises(ValueError, match="no task"):
        make_scenario(ExperimentConfig(name, index=15))


CONFIGS = Path(__file__).parents[1] / "expe" / "configs"
EXPERIMENT_FILES = sorted(CONFIGS.rglob("*.yaml"))


@pytest.mark.parametrize("path", EXPERIMENT_FILES, ids=[str(path.relative_to(CONFIGS)) for path in EXPERIMENT_FILES])
def test_experiment_files_name_existing_components(path):
    config = ExperimentConfig.load(path)
    components.resolve(make_scenario(config), config)


@pytest.mark.parametrize("name", ["light-dark", "parking-lot", "quadrotor"])
def test_paper_and_revised_files_differ_in_the_solver_only(name):
    paper, revised = (ExperimentConfig.load(CONFIGS / kind / f"{name}.yaml") for kind in ("paper", "revised"))
    assert replace(paper, solver={}) == replace(revised, solver={})
    assert set(paper.solver) == set(revised.solver)
    default = ExperimentConfig(name)
    assert make_scenario(revised).solver_config(revised) == make_scenario(default).solver_config(default)


def test_experiment_file_sections_set_the_fields(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("scenario: light-dark\nplan: {variant: CE, index: 2, solver: {tolerance: 1e-4}}\n"
                    "rollouts: {count: 7, seed: 3, simulator: model, true_model: {noise*: 2}}\n")
    config = ExperimentConfig.load(path)
    assert config == ExperimentConfig("light-dark", "CE", index=2, seed=3, rollouts=7, solver={"tolerance": 1e-4},
                                      simulator="model", true_model={"noise*": 2})
    assert isinstance(config.solver["tolerance"], float)  # YAML reads 1e-4 as a string


def test_experiment_file_round_trip(tmp_path):
    config = ExperimentConfig("parking-lot", "nonrobust", rollouts=5, perception="model", true_model={"E*": 2.0})
    path = tmp_path / "run.yml"
    path.write_text(config.to_yaml())
    assert ExperimentConfig.load(path) == config


@pytest.mark.parametrize(("text", "message"), [
    ("scenario: light-dark\nrollout: {count: 3}\n", "unknown settings"),
    ("scenario: light-dark\nrollouts: {number: 3}\n", "rollouts has no setting 'number'"),
    ("- light-dark\n", "expected a mapping"),
])
def test_experiment_file_mistakes_are_named(tmp_path, text, message):
    path = tmp_path / "run.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        ExperimentConfig.load(path)


def test_command_line_overrides_the_experiment_file(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("scenario: light-dark\nplan: {variant: CE}\nrollouts: {count: 9, seed: 1}\n")
    config, _ = parse(["--config", str(path), "--seed", "5"])
    assert (config.variant, config.rollouts, config.seed) == ("CE", 9, 5)


def test_precision_script(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["precision.py", "light-dark", "--rollouts", "5", "--output", str(tmp_path)])
    runpy.run_path(str(CONFIGS.parent / "numerics" / "precision.py"), run_name="__main__")
    with (tmp_path / "data" / "precision.csv").open() as file:
        double, single = csv.DictReader(file)
    assert (double["precision"], single["precision"]) == ("float64", "float32")
    assert double["status"] == single["status"] == "converged"
    assert float(double["response error"]) < 1e-12 < 1e-9 < float(single["response error"]) < 1e-5
    assert 0 < float(single["plan difference"]) < 1e-5
    assert 1 <= float(double["condition number"]) < 100
