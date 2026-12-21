"""A trained network on DINOv2 features: from a camera image to a measurement. Needs torch.

The networks and their noise bounds were trained on the images of one simulator (see vision_sls.simulation.pybullet_scenes)
and are only valid with it.
"""

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from dotmap import DotMap

from vision_sls.perception_utils import networks
from vision_sls.perception_utils.eval_dino import get_dino_v2_preprocess, load_dino_v2_model, patch_embed_forward
from vision_sls.perception_utils.utils import dcn


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class DinoPerception:
    """Image -> DINOv2 class token -> trained head -> measurement in the planner's coordinates.

    The sensor noise drawn by the simulation is ignored: the network brings its own.
    """

    def __init__(self, head: torch.nn.Module, backbone: str, device: str, bias: np.ndarray | float = 0.0):
        """
        :param head: from the DINOv2 class token to the measurement
        :param backbone: DINOv2 size, vitl14 or vitg14
        :param bias: subtracted from the output, where the network was trained in shifted coordinates
        """
        from torchvision import transforms

        self.head, self.device, self.bias = head, device, bias
        self.preprocess, self.to_image = get_dino_v2_preprocess(), transforms.ToPILImage()
        self.dino = load_dino_v2_model(backbone).to(device)
        self.dino.patch_embed.forward = patch_embed_forward.__get__(self.dino.patch_embed)
        self.inference_times: list[float] = []

    def features(self, images: torch.Tensor) -> torch.Tensor:
        batch = torch.stack([self.preprocess(self.to_image(image.permute(2, 0, 1))) for image in images], dim=0)
        with torch.no_grad():
            return self.dino.forward_features(batch.to(self.device))["x_norm_clstoken"].detach().cpu()

    def measure(self, observation: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """:param observation: RGB image, [height, width, 3] of uint8"""
        start = time.perf_counter()
        descriptor = self.features(torch.from_numpy(np.array([observation])).to(self.device))
        measurement = dcn(self.head(descriptor.to(self.device)))[0] - self.bias
        self.inference_times.append(time.perf_counter() - start)
        return measurement

    @classmethod
    def parking_lot(cls, assets: Path, C: np.ndarray, offset: np.ndarray, device: str | None = None) -> "DinoPerception":
        """Network of expe/parking_lot, trained with the car 3 m further along x than in the planner's coordinates."""
        device = device or default_device()
        head = networks.SupervisedDinoObservabilityLargeUnicycle(_parameters(assets).model).to(device)
        head.load_state_dict(torch.load(assets / "data/unicycle_checkpoint_observability_ft_075w_3pi4_097_300000_post.pt",
                                        map_location=device))
        return cls(head, "vitg14", device, bias=C @ offset)

    @classmethod
    def quadrotor(cls, assets: Path, device: str | None = None) -> "DinoPerception":
        """Network of expe/quad_perception. Its measurement matrix is pruned below 0.05, as when its bound was fitted."""
        device = device or default_device()
        head = networks.SupervisedDinoObservabilityLarge(_parameters(assets).model).to(device)
        checkpoint = torch.load(assets / "data/quad10d_checkpoint_observability_ft_2000000_snowdensev4.pt", map_location=device)
        checkpoint["C"][checkpoint["C"].abs() <= 5e-2] = 0.0
        head.load_state_dict(checkpoint)
        return cls(head, "vitl14", device)

    def statistics(self) -> dict[str, Any]:
        return {"avg_inference_time": float(np.mean(self.inference_times))} if self.inference_times else {}


def _parameters(assets: Path) -> DotMap:
    return DotMap(yaml.safe_load((assets / "data/learn_model_error_observability.yaml").read_text()))
