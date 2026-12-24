# util/plot_3d.py
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.pyplot as plt

def _cylinder_mesh(cx, cy, r, zmin, zmax, n=40):
    theta = np.linspace(0, 2*np.pi, n)
    z = np.linspace(zmin, zmax, n)
    theta, z = np.meshgrid(theta, z)
    X = cx + r*np.cos(theta)
    Y = cy + r*np.sin(theta)
    Z = z
    return X, Y, Z

def _box_faces(center, half):
    """Return the 6 faces (quads) of an axis-aligned box."""
    cx, cy, cz = center
    hx, hy, hz = np.abs(half)
    v0 = (cx - hx, cy - hy, cz - hz)
    v1 = (cx + hx, cy - hy, cz - hz)
    v2 = (cx + hx, cy + hy, cz - hz)
    v3 = (cx - hx, cy + hy, cz - hz)
    v4 = (cx - hx, cy - hy, cz + hz)
    v5 = (cx + hx, cy - hy, cz + hz)
    v6 = (cx + hx, cy + hy, cz + hz)
    v7 = (cx - hx, cy + hy, cz + hz)
    return [
        [v0, v1, v2, v3],  # bottom
        [v4, v5, v6, v7],  # top
        [v0, v1, v5, v4],  # -y
        [v2, v3, v7, v6],  # +y
        [v1, v2, v6, v5],  # +x
        [v0, v3, v7, v4],  # -x
    ]

def plot_3d_obstacles(obstacles, z_min, z_max, ax, cyl_res=40):
    # obstacles as vertical cylinders (optional)
    for i in (2, 4):
        c, r = obstacles[i]
        Xc, Yc, Zc = _cylinder_mesh(c[0], c[1], r, z_min+0.1, z_max, n=cyl_res)
        ax.plot_surface(Xc, Yc, Zc, color='red', alpha=0.25, linewidth=0, shade=True, zorder=0)
    
    # ---- x–y footprints on the same 3D axes (projected to z = const) ----
    # place slightly below the data range to avoid z-fighting
    z_plane = z_min - 0.02 * (z_max - z_min)
    z0, z1 = min(z_plane, z_min), z_max
    ax.set_zlim(z0, z1)

    # obstacles as circles on the floor
    th = np.linspace(0, 2 * np.pi, 200)
    circle_color = 'r'
    for i in (2,4):
        c, r = obstacles[i]
        cx, cy = c
        ax.plot(cx + r * np.cos(th), cx * 0 + cy + r * np.sin(th),
                zs=z_plane, zdir='z', lw=1.6, alpha=0.9, color=circle_color)
        
    from matplotlib.lines import Line2D
    obstacle_proxy = Line2D([0], [0], color=circle_color, lw=1.6, label='Obstacle')

    return obstacle_proxy

def plot_3d_rollout(X_fast, hf, fast_c, label_prefix,
                    x_min, x_max, y_min, y_max, z_min, z_max, 
                    ax, rollouts=None, subsample=2, ellipsoid_res=18, cyl_res=40):
    """
    X_fast, X_init: (nx, T)
    backoff_fast, backoff_init: (T, nx) or (T, >=3); uses indices 0:3 as half-sizes
    obstacles: list of ((cx,cy), radius)
    """
    px, py, pz = X_fast[0, :], X_fast[1, :], X_fast[2, :]

    ax.view_init(elev=38, azim=-120, roll=3)   # mpl ≥ 3.7

    from matplotlib.patches import Patch
    from matplotlib.colors import to_rgba

    # consistent colors
    box_fast_fc = to_rgba(fast_c, 0.18)

    T = X_fast.shape[1]

    # trajectories
    (line_fast,) = ax.plot(px, py, pz, lw=2, color=fast_c, label=label_prefix+" trajectory")
    line_rollout = None
    if rollouts is not None:
        for i in range(rollouts.shape[0]):
            (line_rollout,) = ax.plot(rollouts[i, 0, :T+1], rollouts[i, 1, :T+1], rollouts[i, 2, :T+1], lw=2, color=fast_c, linestyle='--',  label=label_prefix+" rollouts")

    # --- reachable sets as HYPERBOXES (no subsampling) ---
    # fast (green-ish)
    for i in range(T):
        half = hf[i]
        if np.all(half == 0):
            continue
        faces = _box_faces(X_fast[:3, i], half)
        ax.add_collection3d(Poly3DCollection(
            faces, facecolors=box_fast_fc, edgecolors='none', linewidths=0))
    # -----------------------------------------------------

    # ---- x–y footprints on the same 3D axes (projected to z = const) ----
    # place slightly below the data range to avoid z-fighting
    z_plane = z_min - 0.02 * (z_max - z_min)
    z0, z1 = min(z_plane, z_min), z_max
    ax.set_zlim(z0, z1)

    # trajectory footprints
    ax.plot(px, py, zs=z_plane, zdir='z', lw=1.4, alpha=0.9, color=fast_c)
    if rollouts is not None:
        for i in range(rollouts.shape[0]):
            ax.plot(rollouts[i, 0, :T+1], rollouts[i, 1, :T+1], zs=z_plane, zdir='z', lw=1.4, alpha=0.9, color=fast_c, linestyle='--')

    # styling
    fast_face = (0.35, 0.75, 0.35, 0.35)
    init_face = (0.55, 0.40, 0.80, 0.30)
    fast_edge = 'tab:green'
    init_edge = 'tab:purple'
    edge_lw = 1.6
    outline_lw = 2.2
    eps = 1e-3  # lift outlines to avoid z-fighting

    step = max(1, subsample)
    for i in range(0, T, step):
        # nominal box
        hx, hy = hf[i, 0], hf[i, 1]
        if hx > 0 and hy > 0:
            xs = np.array([px[i] - hx, px[i] + hx, px[i] + hx, px[i] - hx])
            ys = np.array([py[i] - hy, py[i] - hy, py[i] + hy, py[i] + hy])
            verts = [list(zip(xs, ys, [z_plane] * 4))]
            ax.add_collection3d(Poly3DCollection(
                verts, facecolors=(0.4, 0.8, 0.4, 0.5), edgecolors='none', zorder=4))
    # ---------------------------------------------------------------------

    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max); ax.set_zlim(z_min, z_max)
    ax.set_xlabel("Position $p_x$ [m]",fontsize=14,labelpad=12)
    ax.set_ylabel("Position $p_y$ [m]", fontsize = 14,labelpad=12)
    ax.set_zlabel("Position $p_z$ [m.]", fontsize = 14,labelpad=18)
    if label_prefix == "Optimal":
        tube_fast = Patch(facecolor=to_rgba(fast_c, 0.25), edgecolor='none', label=label_prefix+" tubes (cost=3120)")
    elif label_prefix == "CE":
        tube_fast = Patch(facecolor=to_rgba(fast_c, 0.25), edgecolor='none', label=label_prefix+" tubes (cost=3130)")
    else:
        tube_fast = Patch(facecolor=to_rgba(fast_c, 0.25), edgecolor='none', label=label_prefix+" tubes")
    
    return line_fast, tube_fast, line_rollout
