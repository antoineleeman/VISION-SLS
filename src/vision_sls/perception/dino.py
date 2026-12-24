"""A trained network on DINOv2 features: from a camera image to a measurement. Needs torch.

The networks and their noise bounds were trained on the images of one simulator (see vision_sls.simulation.pybullet_scenes)
and are only valid with it.
"""

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from dotmap import DotMap

from vision_sls.perception_utils import networks
from vision_sls.perception_utils.eval_dino import get_dino_v2_preprocess, load_dino_v2_model, patch_embed_forward
from vision_sls.perception_utils.utils import dcn

PARKING_LOT = "data/unicycle_checkpoint_observability_ft_075w_3pi4_097_300000_post.pt"  # the trained heads, in the assets
QUADROTOR = "data/quad10d_checkpoint_observability_ft_2000000_snowdensev4.pt"


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class DinoPerception:
    """Image -> DINOv2 class token -> trained head -> measurement in the planner's coordinates.

    The sensor noise drawn by the simulation is ignored: the network brings its own.
    """

    # images that go through DINOv2 at once. With 1, avg_inference_time is what a robot with one camera would wait for. On an
    # M1, 8 give the same measurements in 20% less time per image, and more give nothing; other GPUs may gain more
    batch_size = 1

    def __init__(self, head: torch.nn.Module, backbone: str, device: str, bias: np.ndarray | float = 0.0,
                 files: Sequence[Path] = ()):
        """
        :param head: from the DINOv2 class token to the measurement
        :param backbone: DINOv2 size, vitl14 or vitg14
        :param bias: subtracted from the output, where the network was trained in shifted coordinates
        :param files: that the head was loaded from, for the record of a run
        """
        from torchvision import transforms

        self.head, self.device, self.bias = head, device, bias
        self.backbone, self.files = f"dinov2_{backbone}", list(files)
        self.preprocess, self.to_image = get_dino_v2_preprocess(), transforms.ToPILImage()
        self.dino = load_dino_v2_model(backbone).to(device)
        self.dino.patch_embed.forward = patch_embed_forward.__get__(self.dino.patch_embed)
        self.inference_times: list[float] = []

    def features(self, images: torch.Tensor) -> torch.Tensor:
        batch = torch.stack([self.preprocess(self.to_image(image.permute(2, 0, 1))) for image in images], dim=0)
        with torch.no_grad():
            return self.dino.forward_features(batch.to(self.device))["x_norm_clstoken"].detach().cpu()

    def measure(self, observations: Sequence[np.ndarray], noise: np.ndarray) -> np.ndarray:
        """:param observations: RGB images, [height, width, 3] of uint8"""
        measurements = []
        for first in range(0, len(observations), self.batch_size):
            images = np.array(observations[first:first + self.batch_size])
            start = time.perf_counter()
            descriptors = self.features(torch.from_numpy(images).to(self.device))
            measurements.append(dcn(self.head(descriptors.to(self.device))) - self.bias)
            self.inference_times += [(time.perf_counter() - start) / len(images)] * len(images)
        return np.concatenate(measurements)

    @classmethod
    def parking_lot(cls, assets: Path, C: np.ndarray, offset: np.ndarray, device: str | None = None,
                    checkpoint: Path | None = None) -> "DinoPerception":
        """Network of expe/parking_lot, trained with the car 3 m further along x than in the planner's coordinates.

        :param checkpoint: of another head for the same C, such as one of expe/rendering
        """
        device, file = device or default_device(), checkpoint or assets / PARKING_LOT
        return cls(parking_lot_head(assets, device, file), "vitg14", device, bias=C @ offset, files=[file])

    @classmethod
    def quadrotor(cls, assets: Path, device: str | None = None, checkpoint: Path | None = None) -> "DinoPerception":
        """Network of expe/quad_perception, or another head for the same measurement matrix."""
        device, file = device or default_device(), checkpoint or assets / QUADROTOR
        return cls(quadrotor_head(assets, device, file), "vitl14", device, files=[file])

    def provenance(self) -> dict[str, Any]:
        """What the measurements depend on, besides the images."""
        weights = Path(torch.hub.get_dir()) / "checkpoints" / f"{self.backbone}_pretrain.pth"
        return {"network": self.backbone, "device": self.device,
                "files": [*self.files, *([weights] if weights.is_file() else [])]}

    def statistics(self) -> dict[str, Any]:
        return {"avg_inference_time": float(np.mean(self.inference_times))} if self.inference_times else {}


def _parameters(assets: Path) -> DotMap:
    return DotMap(yaml.safe_load((assets / "data/learn_model_error_observability.yaml").read_text()))


def parking_lot_head(assets: Path, device: str, file: Path) -> torch.nn.Module:
    head = networks.SupervisedDinoObservabilityLargeUnicycle(_parameters(assets).model).to(device)
    head.load_state_dict(torch.load(file, map_location=device))
    return head


def quadrotor_head(assets: Path, device: str, file: Path) -> torch.nn.Module:
    """Its measurement matrix is pruned below 0.05, as when its bound was fitted."""
    head = networks.SupervisedDinoObservabilityLarge(_parameters(assets).model).to(device)
    checkpoint = torch.load(file, map_location=device)
    checkpoint["C"][checkpoint["C"].abs() <= 5e-2] = 0.0
    head.load_state_dict(checkpoint)
    return head
