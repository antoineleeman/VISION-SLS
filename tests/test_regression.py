"""Run each planner script and compare its plan with a stored one.

After an intended change of the results: pytest -m regression --update-golden
"""

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).parent / "golden"
KEYS = ("nominal_traj", "nominal_input", "backoff", "backoff_f")
ATOL = 1e-4  # a 1% change of the noise moves the plan by 1e-3, changing package versions by 1e-14

# the hardware plan as the original code made it, with the OSQP of CasADi 3.7
CASES = [("light-dark/main_light_dark.py", "", "light-dark"), ("hardware/turtlebot_plan.py", "", "turtlebot_CE_0")]
OLD_OSQP = tuple(int(part) for part in version("casadi").split(".")[:2]) < (3, 8)
for variant in ("ours", "CE", "nonrobust"):
    tag = "" if variant == "ours" else f"{variant}_"
    CASES += [
        # the solver finds no non-robust plan of the car from start 0, see docs/reproduce.md
        ("parking_lot/main_parking_lot.py", *((variant, f"unicycle_of_perception_{tag}0") if variant != "nonrobust" else
                                              ("nonrobust --index 1", "unicycle_of_perception_nonrobust_1"))),
        ("quad_perception/main_quad10d_perception.py", variant, f"quad10d_perception_{tag}0"),
    ]


@pytest.mark.regression
@pytest.mark.parametrize(("script", "variant", "name"), CASES, ids=[case[2] for case in CASES])
def test_plan_matches_golden(script, variant, name, tmp_path, update_golden):
    if name.startswith("turtlebot") and not OLD_OSQP:
        pytest.skip("the hardware plan needs the OSQP of CasADi 3.7; that of 3.8 makes another plan")
    env = os.environ | {"MPLBACKEND": "Agg"}
    cmd = [sys.executable, str(ROOT / "expe" / script), *variant.split()]
    run = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]

    plan = np.load(tmp_path / "data" / f"{name}.npz")
    if update_golden:
        np.savez_compressed(GOLDEN / f"{name}.npz", **{key: plan[key] for key in KEYS})
    golden = np.load(GOLDEN / f"{name}.npz")
    for key in KEYS:
        np.testing.assert_allclose(plan[key], golden[key], atol=ATOL, rtol=0, err_msg=key)


# plans of the original code of the paper: not to be updated
@pytest.mark.regression
@pytest.mark.skipif(not OLD_OSQP, reason="the plans of the paper need the OSQP of CasADi 3.7")
@pytest.mark.parametrize(("scenario", "variant", "name"), [
    ("light-dark", "nonrobust", "light-dark_nonrobust_0"),
    ("parking-lot", "ours", "unicycle_of_perception_0"),
    ("quadrotor", "ours", "quad10d_perception_0"),
])
def test_paper_settings_give_the_plan_of_the_original_code(scenario, variant, name, tmp_path):
    cmd = [sys.executable, "-m", "vision_sls.experiments", scenario, variant, "--output", str(tmp_path),
           "--config", str(ROOT / "expe" / "configs" / "paper" / f"{scenario}.yaml")]
    run = subprocess.run(cmd, cwd=tmp_path, env=os.environ | {"MPLBACKEND": "Agg"}, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    plan, golden = np.load(tmp_path / "data" / f"{name}.npz"), np.load(GOLDEN / "paper" / f"{scenario}_{variant}_0.npz")
    for key in KEYS:
        np.testing.assert_allclose(plan[key].squeeze(), golden[key], atol=ATOL, rtol=0, err_msg=key)
