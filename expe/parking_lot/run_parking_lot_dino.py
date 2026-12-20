from vision_sls.perception_utils.networks import *
import numpy as np
from pathlib import Path
import yaml
from dotmap import DotMap
from pydrake.all import Variables, MathematicalProgram
import pydrake.symbolic as sym
from vision_sls.util.symbolic_utils import sym_to_pytorch
import pybullet as p
import pybullet_data
from pybullet_utils import bullet_client as bc
import os, sys
from pybullet_envs.bullet import racecar
from vision_sls.perception_utils.eval_dino import *
from vision_sls.experiments import parse, save_rollouts
# from torchvision import transforms
import shutil
import time
from matplotlib import pyplot as plt
import matplotlib.patches as patches

base_path = os.path.dirname(__file__)
load_path = os.path.join(base_path, 'data/learn_model_error_observability.yaml')
conf = yaml.safe_load(Path(load_path).read_text())
params = DotMap(conf)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dino_feature_reduction = SupervisedDinoObservabilityLargeUnicycle(params.model).to(device) # p in paper
if params.train.load_ckpt_bound is not None:
    checkpoint = torch.load(os.path.join(base_path, "data/unicycle_checkpoint_observability_ft_075w_3pi4_097_300000_post.pt"), map_location=device)
    dino_feature_reduction.load_state_dict(checkpoint)

# Setting up Pybullet
def make_box(env, half_extents, position, euler_angles, lateral_friction=0.7, color=[0.02, 0.02, 0.02, 1.]):
    col_id = env.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = env.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
    obj_id = env.createMultiBody(0, col_id, vis_id, basePosition=position,
                               baseOrientation=p.getQuaternionFromEuler(euler_angles))
    env.changeDynamics(obj_id, -1, lateralFriction=lateral_friction)
    return obj_id

def set_state(env, robot, x, pos_orig, orn_orig_eul):
    position = list(pos_orig)
    position[:2] = x[:2] # x and y translations
    orientation = orn_orig_eul
    orientation[-1] = x[2]
    env.resetBasePositionAndOrientation(robot, position, p.getQuaternionFromEuler(orientation))

def settle(env, T=1000):
    for i in range(T):
        env.stepSimulation()

distance = 100000
img_w, img_h = 64, 64
nearVal, farVal, fov, aspect = 0.02, 25.5, 90, 1.
# It's necessary to enable GUI in the experiment
env = bc.BulletClient(connection_mode=p.GUI) 

env.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
env.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
env.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
env.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)

env.resetSimulation()
env.setTimeStep(0.001)
urdfRoot = pybullet_data.getDataPath()
env.loadURDF(os.path.join(base_path, "plane_v2/plane_v2.urdf"))
env.setGravity(0, 0, -10)
robot_env = racecar.Racecar(env, urdfRootPath=urdfRoot, timeStep=0.001) 
robot = robot_env.racecarUniqueId
b_id_w1 = make_box(env, [1., 0.75, 0.01], [1.75, 0, 0.55], [0., 0., 0.], color=[0.2, 0.2, 0.2, 0.97])
settle(env)
out1, out2 = env.getBasePositionAndOrientation(robot)
view_matrix = env.computeViewMatrix(
            cameraEyePosition=[1.6, 0, 2.25],
            cameraTargetPosition=[1.6, 0, 0],
            cameraUpVector=[0, 1., 0.0]
        )
projection_matrix = env.computeProjectionMatrixFOV(
            fov=fov, aspect=aspect, nearVal=nearVal, farVal=farVal)

# Setting up Dino
preprocess = get_dino_v2_preprocess()
tf = transforms.ToPILImage()
model_dino = load_dino_v2_model("vitg14").to(device) 
print("dino loaded")
model_dino.patch_embed.forward = patch_embed_forward.__get__(model_dino.patch_embed)
def extract_dino_v2_features_single(images_pil) -> torch.Tensor:
    images = torch.stack([preprocess(tf(image.permute(2, 0, 1))) for image in images_pil], dim=0).to(device)
    with torch.no_grad():
        descriptor = model_dino.forward_features(images)["x_norm_clstoken"].detach().cpu()

    return descriptor
def dino_fn(x):
    # Set Pybullet states
    set_state(env, robot, x, list(out1), list(p.getEulerFromQuaternion(out2)))
    x_dim, y_dim, rgb_im, depth_im, seg_im = env.getCameraImage(8 * img_w, 8 * img_h,
                                                             view_matrix,
                                                             projection_matrix, shadow=True,
                                                             renderer=p.ER_BULLET_HARDWARE_OPENGL)
    # Load Dino model and set up transforms
    rgb_im = np.array(rgb_im, dtype=np.uint8).reshape((x_dim, y_dim, 4))
    descriptor = extract_dino_v2_features_single(torch.from_numpy(np.array([rgb_im[:,:,:-1]])).to(device))
    nn_descriptor = dcn(dino_feature_reduction(descriptor.to(device)))
    return nn_descriptor, rgb_im[:,:,:-1]

config, output = parse(scenario="parking-lot")
offset = np.array([3., 0., 0., 0.])
frame_dir = output / ("video_frames" if config.variant == "ours" else "video_frames_" + config.variant)
frame_dir.mkdir(parents=True, exist_ok=True)

def sense(rollout, t, state, noise):
    if t == 0:
        print("rollout" + str(rollout), flush=True)
    obs, rgb_im = dino_fn(state + offset)
    if rollout == 0:  # used by the baseline plot
        plt.imsave(frame_dir / f"frame_{t:03d}.png", rgb_im)
    return obs[0]

save_rollouts(config, sense, output, offset=offset)
env.disconnect()
