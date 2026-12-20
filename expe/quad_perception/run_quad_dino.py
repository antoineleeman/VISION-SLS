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
load_path = os.path.join(base_path, "data/learn_model_error_observability.yaml")
conf = yaml.safe_load(Path(load_path).read_text())
params = DotMap(conf)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dino_feature_reduction = SupervisedDinoObservabilityLarge(params.model).to(device) # p in paper
checkpoint = torch.load(os.path.join(base_path, "data/quad10d_checkpoint_observability_ft_2000000_snowdensev4.pt"), map_location=device)
checkpoint_clean = checkpoint["C"]
checkpoint_clean[checkpoint_clean.abs() <= 5e-2] = 0.
dino_feature_reduction.load_state_dict(checkpoint)

# Setting up Pybullet
def make_cylinder(env, radius, height, position, euler_angles, mass=1., lateral_friction=1.5, spinning_friction=0.1, color=[0.8, 0.7, 0.3, 0.8]):
    col_id = env.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height)
    vis_id = env.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=color)
    obj_id = env.createMultiBody(mass, col_id, vis_id, basePosition=position,
                               baseOrientation=p.getQuaternionFromEuler(euler_angles))
    env.changeDynamics(obj_id, -1, lateralFriction=lateral_friction, spinningFriction=spinning_friction)
    return obj_id

def set_state(env, robot, x, pos_orig):
    position = list(pos_orig)
    position[0] = x[0] # x translation
    position[1] = x[1]  # z translation
    position[2] = x[2]  # z translation

    orientation = [0., 0., 0.]
    orientation[1] = x[3]
    orientation[2] = x[4]
    env.resetBasePositionAndOrientation(robot, position, p.getQuaternionFromEuler(orientation))

def settle(env, T=1000):
    for i in range(T):
        env.stepSimulation()

img_w, img_h = 64, 64  # 80, 80
nearVal = 0.02
farVal = 15.5  # 3.5
fov = 90
aspect = 1.
distance = 100000
env = bc.BulletClient(connection_mode=p.GUI)
timeStep = 0.001

env.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
env.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
env.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
env.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)

env.resetSimulation()
env.setTimeStep(timeStep)
urdfRoot = pybullet_data.getDataPath()
robot = env.loadURDF(os.path.join(base_path, "cf2p/cf2p.urdf"), globalScaling=0.04)
env.loadURDF(os.path.join(base_path, "plane_v4_snow/plane_v4_snow.urdf"))
env.loadURDF(os.path.join(base_path, "wall/snow_left.urdf"))
env.loadURDF(os.path.join(base_path, "wall/snow_right.urdf"))
env.loadURDF(os.path.join(base_path, "wall/snow_center.urdf"))
env.setGravity(0, 0, -10)
c1 = make_cylinder(env, 0.1, 2., [1., 1., 1.], [0, 0., 0.], mass=0., color=[0.5, 0.0, 0.0, 1])
c2 = make_cylinder(env, 0.1, 2.5, [-1.5, 4., 1.25], [0, 0., 0.], mass=0., color=[0.0, 0.5, 0.0, 1])
c3 = make_cylinder(env, 0.1, 3., [0.5, 3., 1.5], [0, 0., 0.], mass=0., color=[0.0, 0.0, 0.5, 1])
c4 = make_cylinder(env, 0.1, 1., [-0.5, 1., 0.5], [0, 0., 0.], mass=0., color=[0.8, 0.7, 0.3, 1])
c5 = make_cylinder(env, 0.1, 1.5, [-1, 2.5, 0.75], [0, 0., 0.], mass=0., color=[0.0, 0.7, 0.7, 1])

c6 = make_cylinder(env, 0.1, 2.25, [2.25, 4.5, 1.125], [0, 0., 0.], mass=0., color=[0.75, 0.2, 0.0, 1])
c7 = make_cylinder(env, 0.1, 2.75, [0.25, 4.5, 1.375], [0, 0., 0.], mass=0., color=[0.25, 0.75, 0.0, 1])
c8 = make_cylinder(env, 0.1, 3.25, [2.3, 3., 1.625], [0, 0., 0.], mass=0., color=[0.75, 0.75, 0.75, 1])
c9 = make_cylinder(env, 0.1, 3.25, [-2.3, 0.5, 1.625], [0, 0., 0.], mass=0., color=[0.2, 0.0, 0.0, 1])
c10 = make_cylinder(env, 0.1, 1.75, [1.5, 4.5, 0.875], [0, 0., 0.], mass=0., color=[0.2, 0.3, 0.7, 1])

c11 = make_cylinder(env, 0.1, 3.5, [-2.25, 1.5, 1.75], [0, 0., 0.], mass=0., color=[1, 0.5, 0, 1])
c12 = make_cylinder(env, 0.1, 3.5, [-2.25, 3.5, 1.75], [0, 0., 0.], mass=0., color=[0.5, 0.1, 0.7, 1])
c13 = make_cylinder(env, 0.1, 3.5, [2.25, 1.5, 1.75], [0, 0., 0.], mass=0., color=[0., 1, 0.3, 1])
c14 = make_cylinder(env, 0.1, 3.5, [2.25, -0.5, 1.75], [0, 0., 0.], mass=0., color=[0.93, 0, 1, 1])
c15 = make_cylinder(env, 0.1, 3.5, [-2.25, -0.5, 1.75], [0, 0., 0.], mass=0., color=[0.1, 0.8, 0.0, 1])

c16 = make_cylinder(env, 0.1, 3.5, [-1, 4.5, 1.75], [0, 0., 0.], mass=0., color=[1, 0.35, 0, 1])
c17 = make_cylinder(env, 0.1, 3.5, [1, 4.5, 1.75], [0, 0., 0.], mass=0., color=[1, 1, 0.0, 1])
c18 = make_cylinder(env, 0.1, 3.5, [2.25, 0.5, 1.75], [0, 0., 0.], mass=0., color=[1, 0.35, 0.4, 1])
c19 = make_cylinder(env, 0.1, 3.5, [-2.25, 2.5, 1.75], [0, 0., 0.], mass=0., color=[1, 1, 1, 1])
c20 = make_cylinder(env, 0.1, 1.75, [-0.5, 4.5, 0.875], [0, 0., 0.], mass=0., color=[0., 0.2, 0., 1])

c21 = make_cylinder(env, 0.1, 3.5, [-2, -0.75, 1.75], [0, 0., 0.], mass=0., color=[1, 0.35, 0, 1])
c22 = make_cylinder(env, 0.1, 3.5, [-1, -0.75, 1.75], [0, 0., 0.], mass=0., color=[1, 0.8, 0.0, 1])
c23 = make_cylinder(env, 0.1, 3.5, [0, -0.75, 1.75], [0, 0., 0.], mass=0., color=[0.4, 0.35, 1, 1])
c24 = make_cylinder(env, 0.1, 3.5, [1, -0.75, 1.75], [0, 0., 0.], mass=0., color=[0.3, 0.3, 0.3, 1])
c25 = make_cylinder(env, 0.1, 1.75, [2, -0.75, 0.875], [0, 0., 0.], mass=0., color=[0.5, 0.2, 0., 1])
settle(env)
out1, out2 = env.getBasePositionAndOrientation(robot)

projection_matrix = env.computeProjectionMatrixFOV(
    fov=fov, aspect=aspect, nearVal=nearVal, farVal=farVal)
init_camera_vector = np.array([0, 1, 0])  # z-axis
init_camera_origin = np.array([0, 0., -0.])  # z-axis
init_up_vector = np.array([0, 0, 1])  # y-axis

# Setting up Dino
preprocess = get_dino_v2_preprocess()
tf = transforms.ToPILImage()
model_dino = load_dino_v2_model("vitl14").to(device)
model_dino.patch_embed.forward = patch_embed_forward.__get__(model_dino.patch_embed)
def extract_dino_v2_features_single(images_pil) -> torch.Tensor:
    images = torch.stack([preprocess(tf(image.permute(2, 0, 1))) for image in images_pil], dim=0).to(device)
    with torch.no_grad():
        descriptor = model_dino.forward_features(images)["x_norm_clstoken"].detach().cpu()

    return descriptor
def dino_fn(x):
    # Set Pybullet states
    x_pybullet = x[[0,1,2,6,7]]
    set_state(env, robot, x_pybullet, list(out1))
    pos, orn = env.getBasePositionAndOrientation(robot)
    rot_matrix = env.getMatrixFromQuaternion(orn)
    rot_matrix = np.array(rot_matrix).reshape(3, 3)
    camera_vector = rot_matrix.dot(init_camera_vector)
    up_vector = rot_matrix.dot(init_up_vector)
    pos_shift = np.array(pos) + rot_matrix.dot(init_camera_origin)
    
    view_matrix = env.computeViewMatrix(pos_shift, pos_shift + 0.1 * camera_vector, up_vector)
    x_dim, y_dim, rgb_im, depth_im, seg_im = env.getCameraImage(8 * img_w, 8 * img_h,
                                                             view_matrix,
                                                             projection_matrix, shadow=True,
                                                             renderer=p.ER_BULLET_HARDWARE_OPENGL)
    # Load Dino model and set up transforms
    rgb_im = np.array(rgb_im, dtype=np.uint8).reshape((x_dim, y_dim, 4))
    descriptor = extract_dino_v2_features_single(torch.from_numpy(np.array([rgb_im[:,:,:-1]])).to(device))
    nn_descriptor = dcn(dino_feature_reduction(descriptor.to(device)))
    return nn_descriptor, rgb_im[:,:,:-1]

config, output = parse(scenario="quadrotor")
frame_dir = output / ("video_frames" if config.variant == "ours" else "video_frames_" + config.variant)
frame_dir.mkdir(parents=True, exist_ok=True)
inference_times = []
extra = {}

def sense(rollout, t, state, noise):
    if t == 0:
        print("rollout" + str(rollout), flush=True)
    start = time.perf_counter()
    obs, rgb_im = dino_fn(state)
    inference_times.append(time.perf_counter() - start)
    extra["avg_inference_time"] = np.mean(inference_times)
    if rollout == 0:  # used by the baseline plot
        plt.imsave(frame_dir / f"frame_{t:03d}.png", rgb_im)
    return obs[0]

save_rollouts(config, sense, output, extra=extra)
env.disconnect()
