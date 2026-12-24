import numpy as np
from pathlib import Path
import os
import shutil
import time
from matplotlib import pyplot as plt
import matplotlib.patches as patches
from vision_sls.util.figures import parser_for, save

parser = parser_for("States of the quadrotor over time, from the plan and rollouts in data")
parser.add_argument("--index", type=int, default=0, help="start and goal")
parser.add_argument("--open-loop", action="store_true", help="draw the rollouts without feedback too")
args = parser.parse_args()

base_path = os.path.dirname(__file__)

from vision_sls.dyn.quad_10d_of_perception import Quad10d_OF
m = Quad10d_OF()
m.dt = 0.15

delay = True
N = 35 
data = np.load(f"data/quad10d_perception_{args.index}.npz")
primal_x = data["nominal_traj"]
primal_u = data["nominal_input"]
Phi_xx = data["Phi_xx"]
Phi_ux = data["Phi_ux"]
Phi_xy = data["Phi_xy"]
Phi_uy = data["Phi_uy"]
tube = data["backoff"]
tube_f = data["backoff_f"]
tubes = np.vstack([tube[:,:m.nx], tube_f[:m.nx]])

rollouts = np.load(f"data/rollout_{args.index}.npz")
rollout_states = rollouts["rollout_states"]
rollout_states_open = rollouts["rollout_states_open"]

fig, axes = plt.subplots(4, 3, figsize=(20,16))

for rollout in range(rollout_states.shape[0]):
    states = rollout_states[rollout, ...]
    states_open = rollout_states_open[rollout, ...]

    for idx in range(m.nx):
        row = int(idx / 3)
        col = idx % 3
        # add a label only for the first rollout so the legend has one entry
        axes[row][col].plot(
            np.arange(N + 1), states[idx, :],
            c='r', linestyle='--', linewidth=1.0, alpha=0.9,
            label='closed-loop rollout' if rollout == 0 else None
        )
        
        if args.open_loop:
            axes[row][col].plot(
                np.arange(N + 1), states_open[idx, :],
                c='b', linestyle='--', linewidth=1.0, alpha=0.9,
                label='open-loop rollout' if rollout == 0 else None
            )

# --- GREEN TUBES WITH ALPHA ---
state_names = [r'$p_x$ [m]', r'$p_y$ [m]', r'$p_z$ [m]', r'$v_x$ [m/s]', r'$v_y$ [m/s]', r'$v_z$ [m/s]',
               r'Tilt $\theta_x$ [rad]', r'Tilt $\theta_y$ [rad]', r'Tilt rate $\omega_x$ [rad/s]', r'Tilt rate $\omega_y$ [rad/s]']
t = np.arange(N+1)

for idx in range(m.nx):
    row = int(idx/3)
    col = idx % 3

    # tube vector over the whole horizon (append terminal tube)
    tube_vec = np.concatenate([tube[:, idx], [tube_f[idx]]])

    upper = primal_x[idx, :] + tube_vec
    lower = primal_x[idx, :] - tube_vec

    # one shaded tube per subplot; label only on the first subplot
    axes[row][col].fill_between(
        t, lower, upper,
        color='tab:green', alpha=0.25, edgecolor='none',
        label='credal set state (closed-loop)'
    )

    # nominal
    axes[row][col].plot(t, primal_x[idx, :], label='optimal trajectory', color='green', linewidth=1.2)

    # axis labels
    axes[row][col].grid(True, linestyle='--', linewidth=0.6, alpha=0.4)
    axes[row][col].set_ylabel(state_names[idx])
    if row  == 1:
        axes[row][col].set_xlabel('Time step $k$')

axes[0, 0].legend(loc='best')

save(fig, "imgs/rollout.png", args.pdf, dpi=300)