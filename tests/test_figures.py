"""The experiments of the paper from the command line to the figure, through the PyBullet scenes and the trained networks.

DINOv2 is too large to run here. For the car, the features of the closest of 5000 stored images take its place, so that the
closed loop is the real one up to that distance. For the quadrotor there are no stored images: its measurements mean
nothing, and only the files are checked.
"""

import json
import runpy
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PIL import Image

from vision_sls.experiments import main
from vision_sls.experiments.scenarios import PARKING_OFFSET

EXPE = Path(__file__).parents[1] / "expe"
CAR_IMAGES = "parking_lot/data/unicycle_10000_512small_03width_background4_075w_3pi4_op097_dino_1536_states_large_val.pt"
matplotlib.use("Agg")


@pytest.fixture
def backbone(monkeypatch):
    """Renders without a window, and takes the class tokens from a function of the state in place of DINOv2."""
    for package in ("torch", "torchvision", "params_proto", "dotmap"):
        pytest.importorskip(package)
    bullet = pytest.importorskip("pybullet")
    import torch

    from vision_sls.perception import dino
    from vision_sls.simulation import pybullet_scenes

    monkeypatch.setattr(bullet, "GUI", bullet.DIRECT)
    monkeypatch.setattr(dino, "default_device", lambda: "cpu")
    states = []  # rendered, but not measured yet

    def install(camera, token):
        render = getattr(pybullet_scenes, camera).__call__

        def observe(self, x):
            states.append(x)
            return render(self, x)

        class Backbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = torch.nn.Identity()

            def forward_features(self, images):
                assert images.shape == (1, 3, 224, 224)
                return {"x_norm_clstoken": token(states.pop(0))[None]}

        monkeypatch.setattr(getattr(pybullet_scenes, camera), "__call__", observe)
        monkeypatch.setattr(dino, "load_dino_v2_model", lambda size: Backbone())

    return install


def draw(script, folder, monkeypatch, *options):
    """Run a figure script in a folder with its data, without LaTeX and at a low resolution."""
    text = (EXPE / script).read_text()
    assert '"text.usetex": True' in text
    copy = folder / Path(script).name
    copy.write_text(text.replace('"text.usetex": True', '"text.usetex": False').replace("dpi=300", "dpi=40")
                    .replace('"figure.dpi": 300', '"figure.dpi": 40'))
    monkeypatch.chdir(folder)
    monkeypatch.setattr("sys.argv", [script, *map(str, options)])
    with matplotlib.rc_context():
        runpy.run_path(str(copy), run_name="__main__")
    matplotlib.pyplot.close("all")


def assert_drawn(path):
    image = np.asarray(Image.open(path).convert("L"))
    assert min(image.shape) > 100 and image.std() > 5


def copy_run(folder, names):
    for source, target in names.items():
        shutil.copy(folder / "data" / f"{source}.npz", folder / "data" / f"{target}.npz")


def test_light_dark_figure(tmp_path, monkeypatch):
    assert main(["light-dark", "ours", "3", "--output", str(tmp_path)]) == 0
    draw("light-dark/plot.py", tmp_path, monkeypatch)
    draw("light-dark/plot_scaling.py", tmp_path, monkeypatch)
    measured = {tube: {N: {"seconds": seconds * int(N), "tube_cost": 600.0 + int(N)} for N in ("20", "30")}
                for tube, seconds in (("riccati", 0.1), ("mosek", 2.0))}
    (tmp_path / "scaling.json").write_text(json.dumps(measured))
    draw("light-dark/plot_scaling.py", tmp_path, monkeypatch, "--measured", tmp_path / "scaling.json")
    for image in (tmp_path / "imgs").iterdir():
        assert_drawn(image)
    assert len(list((tmp_path / "imgs").iterdir())) >= 2


def test_parking_lot_through_images(tmp_path, backbone, monkeypatch):
    """The commands of Fig. 4, with one variant: the car reaches its goal with the trained network in the loop."""
    import torch

    poses, features = torch.load(EXPE / CAR_IMAGES, map_location="cpu")
    backbone("ParkingLotCamera",
             lambda x: features[np.linalg.norm(poses.numpy() - (x + PARKING_OFFSET)[:3], axis=1).argmin()])
    for simulate in (False, True):
        assert main(["CE", "2", "--output", str(tmp_path)], scenario="parking-lot", simulate_only=simulate) == 0
    rollouts = np.load(tmp_path / "data/rollout_CE_0.npz")
    plan = np.load(tmp_path / "data/unicycle_of_perception_CE_0.npz")["nominal_traj"].squeeze()
    assert rollouts["avg_inference_time"] > 0
    distance = np.linalg.norm(rollouts["rollout_states"][:, :2] - plan[:2], axis=1)
    assert distance.max() < 0.3 and distance[:, -1].max() < 0.15
    assert len(list((tmp_path / "video_frames_CE").glob("*.png"))) == plan.shape[1] - 1

    # the figure compares three variants: the same run stands for all
    copy_run(tmp_path, {"unicycle_of_perception_CE_0": "unicycle_of_perception_0", "rollout_CE_0": "rollout_0"})
    copy_run(tmp_path, {"unicycle_of_perception_0": "unicycle_of_perception_nonrobust_0", "rollout_0": "rollout_nonrobust_0"})
    (tmp_path / "video_frames_CE").rename(tmp_path / "video_frames")
    draw("parking_lot/plot.py", tmp_path, monkeypatch)
    assert_drawn(tmp_path / "imgs/parking_lot_full.png")
    draw("parking_lot/plot.py", tmp_path, monkeypatch, "--nonrobust-rollout", 0, "--zoom", -0.75, -0.25, 0.75, 1.25)
    assert_drawn(tmp_path / "imgs/parking_lot_zoom.png")


def test_quadrotor_through_images(tmp_path, backbone, monkeypatch):
    """The commands of Fig. 5, with one variant."""
    import torch

    backbone("QuadrotorCamera", lambda x: torch.zeros(1024))
    for simulate in (False, True):
        assert main(["CE", "1", "--output", str(tmp_path)], scenario="quadrotor", simulate_only=simulate) == 0
    assert np.load(tmp_path / "data/rollout_CE_0.npz")["avg_inference_time"] > 0
    copy_run(tmp_path, {"quad10d_perception_CE_0": "quad10d_perception_0", "rollout_CE_0": "rollout_0"})
    copy_run(tmp_path, {"quad10d_perception_0": "quad10d_perception_nonrobust_0", "rollout_0": "rollout_nonrobust_0"})
    (tmp_path / "video_frames_CE").rename(tmp_path / "video_frames")
    draw("quad_perception/plot_with_baselines.py", tmp_path, monkeypatch)
    assert_drawn(tmp_path / "imgs/quad_perception.png")
    assert_drawn(tmp_path / "imgs/quad_perception_zoom.png")
