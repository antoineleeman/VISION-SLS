"""The commands of the README and docs still exist: their arguments are read, but nothing is solved."""

import re
import shlex
from pathlib import Path

import pytest

from vision_sls.experiments import sweep
from vision_sls.experiments.runner import PlanningError, parse

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
VALUES = {"$CONFIGS/$experiment": ["expe/configs/paper/light-dark", "expe/configs/revised/parking-lot",
                                   "expe/configs/revised/quadrotor"],
          "$STARTS": [",".join(map(str, range(15)))]}


def commands():
    """Those of the module, with a value for each variable of the shell. The humanoid needs its compiled dynamics."""
    for page in PAGES:
        text = page.read_text().replace("\\\n", " ")
        for line in re.findall(r"python -m (vision_sls\.experiments[^\n`]*)", text):
            words = shlex.split(line, comments=True)
            if "humanoid" in words or any(word.startswith("<") for word in words):
                continue
            for value in VALUES["$CONFIGS/$experiment"] if "$CONFIGS" in line else [""]:
                yield [word.replace("$CONFIGS/$experiment", value).replace("$STARTS", VALUES["$STARTS"][0]) for word in words]


@pytest.mark.parametrize("command", commands(), ids=" ".join)
def test_command_is_accepted(command, tmp_path, monkeypatch):
    def no_plan(*args, **kwargs):
        raise PlanningError("not solved in this test")

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sweep, "plan", no_plan)
    module, *arguments = command
    if module.endswith(".sweep"):
        assert sweep.main([*arguments, "--output", str(tmp_path)]) == 1  # every run is listed, none is planned
        assert len((tmp_path / "sweep.csv").read_text().splitlines()) > 1
    else:
        assert module == "vision_sls.experiments"
        parse(arguments)


def test_scripts_exist():
    rows = [line for line in (ROOT / "docs/reproduce.md").read_text().splitlines() if line.startswith("|") and "`expe/" in line]
    assert len(rows) >= 6
    for row in rows:
        folder = re.search(r"`(expe/[^`]+)`", row).group(1)
        scripts = re.findall(r"python ([\w]+\.py)", row)
        assert scripts, row
        for script in scripts:
            assert (ROOT / folder / script).is_file(), f"{folder}/{script}"
