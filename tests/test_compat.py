"""The import paths from before the vision_sls package must keep working."""

import subprocess
import sys
from importlib import import_module

import pytest


@pytest.mark.filterwarnings("ignore:.*has moved to:DeprecationWarning")
@pytest.mark.parametrize("name", ["solver", "solver.SCP_OF_SLS", "dyn.light_dark_of", "dyn.G1.G1_of", "util.SLS"])
def test_old_path_is_the_same_module(name):
    new = import_module(f"vision_sls.{name}")
    spec = new.__spec__
    assert import_module(name) is new
    assert new.__spec__ is spec


def test_old_path_warns_the_calling_script(tmp_path):
    script = tmp_path / "script.py"
    script.write_text("from solver.SCP_OF_SLS import SCP_OF_SLS\n")
    run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    assert f"{script}:1: DeprecationWarning: 'solver' has moved to 'vision_sls.solver'" in run.stderr
