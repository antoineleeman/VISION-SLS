import json

import numpy as np
import pytest

from vision_sls.experiments import ExperimentConfig, main, save_rollouts
from vision_sls.experiments.config import VARIANTS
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
    assert record["status"] == "converged"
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
