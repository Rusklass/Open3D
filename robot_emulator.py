#!/usr/bin/env python3
"""
3D Computer Vision Workshop — Robot Emulator
============================================
Loads the segmented scene produced by pipeline.py and simulates a
humanoid robot walking from an initial position to the fridge while
avoiding obstacles.

Algorithm overview
------------------
  1. Project the segmented point cloud onto a 2D top-down grid
     (voxelisation at a configurable resolution).
  2. Mark every non-floor/ceiling voxel as an obstacle and dilate by
     the robot's body radius.
  3. Run A* to find the shortest collision-free path on the 2D grid.
  4. Animate the robot (stick-figure humanoid) walking along the path
     in a split view: 3D scene on the left, top-down map on the right.

Usage
-----
  python robot_emulator.py               # uses scene_result.npz
  python robot_emulator.py my_scene.npz  # custom file
"""

import heapq
import sys
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.ndimage import binary_dilation

# ──────────────────────────────────────────────────────────────────────────────
# LABEL CONSTANTS  (must match pipeline.py)
# ──────────────────────────────────────────────────────────────────────────────
LABEL_NAMES = ["floor", "wall", "ceiling", "table", "chair", "fridge", "sofa"]
LABEL_COLORS = np.array([
    [0.75, 0.75, 0.75],
    [0.90, 0.85, 0.70],
    [0.70, 0.85, 0.90],
    [0.55, 0.35, 0.15],
    [0.20, 0.65, 0.25],
    [0.20, 0.35, 0.80],
    [0.75, 0.25, 0.25],
], dtype=np.float32)

FLOOR_LABEL   = 0
CEILING_LABEL = 2
FRIDGE_LABEL  = 5

# ──────────────────────────────────────────────────────────────────────────────
# VOXELISATION & OCCUPANCY GRID
# ──────────────────────────────────────────────────────────────────────────────

def build_occupancy_grid(points: np.ndarray,
                          labels: np.ndarray,
                          voxel_size: float = 0.10,
                          robot_radius: float = 0.30,
                          ) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Project points onto a 2D top-down grid and mark obstacle cells.

    Parameters
    ----------
    points      : (N, 3) float array  – world-frame XYZ
    labels      : (N,)   int array    – per-point class label
    voxel_size  : cell size in metres
    robot_radius: robot half-width used to inflate obstacles

    Returns
    -------
    grid        : (W, D) uint8 array  – 0 = free, 1 = obstacle
    origin      : (2,) float          – world coords of cell (0, 0)
    voxel_size  : float               – echoed back for convenience
    """
    # Floor and ceiling are traversable; everything else is an obstacle
    obstacle_mask = ~np.isin(labels, [FLOOR_LABEL, CEILING_LABEL])
    obs_pts = points[obstacle_mask, :2]   # XY only

    # Compute grid extent from all points (floor gives the room footprint)
    xy = points[:, :2]
    origin = xy.min(axis=0) - voxel_size          # small margin
    grid_shape = np.ceil((xy.max(axis=0) - origin) / voxel_size).astype(int) + 2

    grid = np.zeros(grid_shape, dtype=np.uint8)

    if len(obs_pts) > 0:
        ix = np.clip(((obs_pts[:, 0] - origin[0]) / voxel_size).astype(int),
                     0, grid_shape[0] - 1)
        iy = np.clip(((obs_pts[:, 1] - origin[1]) / voxel_size).astype(int),
                     0, grid_shape[1] - 1)
        grid[ix, iy] = 1

    # Inflate obstacles by robot radius so the path stays clear of geometry
    inflate_cells = max(1, int(np.ceil(robot_radius / voxel_size)))
    grid = binary_dilation(grid, iterations=inflate_cells).astype(np.uint8)

    return grid, origin, voxel_size


def world_to_grid(world_xy: np.ndarray,
                  origin: np.ndarray,
                  voxel_size: float) -> tuple[int, int]:
    """Convert a 2D world coordinate to integer grid indices."""
    idx = ((world_xy - origin) / voxel_size).astype(int)
    return int(idx[0]), int(idx[1])


def grid_to_world(cell: tuple[int, int],
                  origin: np.ndarray,
                  voxel_size: float) -> np.ndarray:
    """Convert integer grid indices to the centre of the corresponding cell."""
    return origin + (np.array(cell) + 0.5) * voxel_size


# ──────────────────────────────────────────────────────────────────────────────
# A* PATH FINDING
# ──────────────────────────────────────────────────────────────────────────────

def astar(grid: np.ndarray,
          start: tuple[int, int],
          goal: tuple[int, int]) -> Optional[list[tuple[int, int]]]:
    """
    A* shortest-path search on a 2D occupancy grid.

    Parameters
    ----------
    grid  : (W, D) uint8 array  – 0 = free cell, 1 = obstacle
    start : (row, col) integer start cell
    goal  : (row, col) integer goal cell

    Returns
    -------
    path  : list of (row, col) tuples from start to goal (inclusive),
            or None if no path exists.

    Notes
    -----
    8-connectivity is used (diagonal moves cost √2 ≈ 1.414).
    Heuristic: Euclidean distance to goal.
    """
    H, W = grid.shape

    def heuristic(a, b):
        return np.hypot(a[0] - b[0], a[1] - b[1])

    # Priority queue entries: (f_score, g_score, node, path_so_far)
    open_heap: list = []
    heapq.heappush(open_heap, (heuristic(start, goal), 0.0, start, [start]))
    visited: set = set()

    # 8-connected neighbourhood
    neighbours = [
        (-1,  0, 1.0), ( 1,  0, 1.0), ( 0, -1, 1.0), ( 0,  1, 1.0),
        (-1, -1, 1.414), (-1,  1, 1.414), ( 1, -1, 1.414), ( 1,  1, 1.414),
    ]

    while open_heap:
        f, g, current, path = heapq.heappop(open_heap)

        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            return path

        r, c = current
        for dr, dc, cost in neighbours:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W:
                if grid[nr, nc] == 0 and (nr, nc) not in visited:
                    ng = g + cost
                    nf = ng + heuristic((nr, nc), goal)
                    heapq.heappush(open_heap, (nf, ng, (nr, nc),
                                               path + [(nr, nc)]))

    return None   # no path found


def smooth_path(path: list[tuple[int, int]],
                grid: np.ndarray,
                n_smooth: int = 3) -> list[tuple[int, int]]:
    """
    Light Gaussian-style smoothing: replace each waypoint with the
    weighted average of its neighbours.  Endpoints are fixed.
    Only moves a waypoint if the new position is obstacle-free.
    """
    if len(path) <= 2:
        return path
    arr = np.array(path, dtype=float)
    for _ in range(n_smooth):
        new_arr = arr.copy()
        for i in range(1, len(arr) - 1):
            candidate = (arr[i - 1] + 2 * arr[i] + arr[i + 1]) / 4.0
            ci, cj = int(round(candidate[0])), int(round(candidate[1]))
            H, W = grid.shape
            if 0 <= ci < H and 0 <= cj < W and grid[ci, cj] == 0:
                new_arr[i] = candidate
        arr = new_arr
    return [(float(r), float(c)) for r, c in arr]


# ──────────────────────────────────────────────────────────────────────────────
# HUMANOID ROBOT GEOMETRY
# ──────────────────────────────────────────────────────────────────────────────

# Proportions (metres, standing height ≈ 1.75 m)
ROBOT = dict(
    pelvis_z   = 0.90,
    torso_z    = 1.40,
    shoulder_z = 1.50,
    neck_z     = 1.60,
    head_z     = 1.70,
    arm_len    = 0.35,
    forearm_len= 0.30,
    thigh_len  = 0.45,
    shin_len   = 0.42,
    shoulder_w = 0.22,
    hip_w      = 0.13,
)


def _robot_pose(x: float, y: float, yaw: float,
                phase: float) -> dict[str, np.ndarray]:
    """
    Return a dict of 3-D joint positions for one animation frame.

    Parameters
    ----------
    x, y  : world XY position (metres)
    yaw   : heading angle (radians), 0 = facing +X
    phase : walking cycle phase in [0, 2π] – drives leg/arm swing
    """
    c, s = np.cos(yaw), np.sin(yaw)

    def fwd(d):
        """Offset d metres forward along heading."""
        return np.array([x + c * d, y + s * d])

    # ── spine ─────────────────────────────────────────────────────────────────
    pelvis   = np.array([x, y, ROBOT["pelvis_z"]])
    torso    = np.array([x, y, ROBOT["torso_z"]])
    shoulder = np.array([x, y, ROBOT["shoulder_z"]])
    neck     = np.array([x, y, ROBOT["neck_z"]])
    head     = np.array([x, y, ROBOT["head_z"]])

    # ── limb swing angles ─────────────────────────────────────────────────────
    leg_swing  = np.radians(25) * np.sin(phase)          # max ±25°
    arm_swing  = np.radians(20) * np.sin(phase + np.pi)  # arms oppose legs

    # Right/left side vectors in the horizontal plane
    right_vec = np.array([ s, -c])    # 90° right of heading
    left_vec  = np.array([-s,  c])

    def leg_joint(side_vec, hip_offset, swing):
        """Compute hip, knee, foot for one leg."""
        hw  = ROBOT["hip_w"]
        hip = np.array([x + side_vec[0]*hw, y + side_vec[1]*hw, ROBOT["pelvis_z"]])

        # Thigh direction: forward swing + slight side splay
        thigh_dir = np.array([c * np.sin(swing),
                               s * np.sin(swing),
                               -np.cos(swing)])
        knee = hip + thigh_dir * ROBOT["thigh_len"]

        # Shin hangs straight down from knee
        foot = knee + np.array([0, 0, -ROBOT["shin_len"]])
        foot[2] = max(0.0, foot[2])   # never below floor

        return hip, knee, foot

    hip_r, knee_r, foot_r = leg_joint(right_vec, ROBOT["hip_w"],  leg_swing)
    hip_l, knee_l, foot_l = leg_joint(left_vec,  ROBOT["hip_w"], -leg_swing)

    def arm_joint(side_vec, swing):
        """Compute shoulder, elbow, hand for one arm."""
        sw = ROBOT["shoulder_w"]
        shldr = np.array([x + side_vec[0]*sw, y + side_vec[1]*sw,
                           ROBOT["shoulder_z"]])
        arm_dir = np.array([c * np.sin(swing),
                             s * np.sin(swing),
                             -np.cos(swing) * 0.5])
        arm_dir /= (np.linalg.norm(arm_dir) + 1e-8)
        elbow = shldr + arm_dir * ROBOT["arm_len"]
        hand  = elbow + arm_dir * ROBOT["forearm_len"] * 0.5
        return shldr, elbow, hand

    shldr_r, elbow_r, hand_r = arm_joint(right_vec,  arm_swing)
    shldr_l, elbow_l, hand_l = arm_joint(left_vec,  -arm_swing)

    return dict(
        pelvis=pelvis, torso=torso, shoulder=shoulder,
        neck=neck, head=head,
        hip_r=hip_r, knee_r=knee_r, foot_r=foot_r,
        hip_l=hip_l, knee_l=knee_l, foot_l=foot_l,
        shldr_r=shldr_r, elbow_r=elbow_r, hand_r=hand_r,
        shldr_l=shldr_l, elbow_l=elbow_l, hand_l=hand_l,
    )


# ──────────────────────────────────────────────────────────────────────────────
# ANIMATION
# ──────────────────────────────────────────────────────────────────────────────

STEPS_PER_WAYPOINT = 12   # animation frames between consecutive waypoints
WALK_CYCLES_PER_M  = 1.5  # walking-cycle frequency


def build_animation_path(path_world: list[np.ndarray],
                          height_fn) -> list[dict]:
    """
    Interpolate the waypoint list into individual animation frames.

    Parameters
    ----------
    path_world : list of 2-element arrays (world XY of each waypoint)
    height_fn  : callable(x, y) → z  – floor height at given XY

    Returns
    -------
    frames : list of dicts with keys  x, y, z, yaw, phase
    """
    frames = []
    total_dist = 0.0

    for i in range(len(path_world) - 1):
        p0, p1 = path_world[i], path_world[i + 1]
        seg = p1 - p0
        seg_len = np.linalg.norm(seg)
        yaw = np.arctan2(seg[1], seg[0])

        for k in range(STEPS_PER_WAYPOINT):
            t = k / STEPS_PER_WAYPOINT
            xy = p0 + t * seg
            z  = height_fn(xy[0], xy[1])
            dist_so_far = total_dist + t * seg_len
            phase = 2 * np.pi * WALK_CYCLES_PER_M * dist_so_far
            frames.append(dict(x=xy[0], y=xy[1], z=z, yaw=yaw, phase=phase))

        total_dist += seg_len

    # Final frame — standing still at goal
    p_last = path_world[-1]
    frames.append(dict(x=p_last[0], y=p_last[1],
                       z=height_fn(p_last[0], p_last[1]),
                       yaw=frames[-1]["yaw"] if frames else 0.0,
                       phase=0.0))
    return frames


def run_animation(points: np.ndarray,
                  labels: np.ndarray,
                  path_world: list[np.ndarray],
                  grid: np.ndarray,
                  origin: np.ndarray,
                  voxel_size: float,
                  start_xy: np.ndarray,
                  goal_xy: np.ndarray) -> None:
    """
    Create and display the animated visualisation.

    Left panel  – 3-D scene with robot walking.
    Right panel – top-down occupancy grid with A* path overlay.
    """
    matplotlib.rcParams["toolbar"] = "None"
    fig = plt.figure(figsize=(16, 7), facecolor="#1a1a2e")

    ax3d  = fig.add_subplot(121, projection="3d", facecolor="#1a1a2e")
    ax2d  = fig.add_subplot(122, facecolor="#16213e")
    fig.suptitle("Robot Navigation in 3-D Indoor Scene",
                 color="white", fontsize=14, fontweight="bold")

    # ── 3D scene: draw point cloud (downsampled for speed) ────────────────────
    max_disp = 12_000
    rng = np.random.default_rng(0)
    idx = rng.choice(len(points),
                     min(max_disp, len(points)), replace=False)
    disp_pts = points[idx]
    disp_lbl = labels[idx]
    disp_rgb = LABEL_COLORS[disp_lbl]

    ax3d.scatter(disp_pts[:, 0], disp_pts[:, 1], disp_pts[:, 2],
                 c=disp_rgb, s=0.8, alpha=0.5, depthshade=True)

    # Mark start & goal in 3D
    ax3d.scatter(*start_xy, 0.05, color="lime",   s=120, zorder=10,
                 label="Start")
    ax3d.scatter(*goal_xy,  0.05, color="yellow", s=120, zorder=10,
                 label="Goal (fridge)")

    # Draw path line at ground level
    path_arr = np.array(path_world)
    ax3d.plot(path_arr[:, 0], path_arr[:, 1],
              np.zeros(len(path_arr)) + 0.02,
              color="cyan", linewidth=1.2, alpha=0.6)

    ax3d.set_xlabel("X (m)", color="grey", fontsize=8)
    ax3d.set_ylabel("Y (m)", color="grey", fontsize=8)
    ax3d.set_zlabel("Z (m)", color="grey", fontsize=8)
    ax3d.tick_params(colors="grey", labelsize=7)
    ax3d.set_title("3D View", color="white", fontsize=11)
    ax3d.legend(loc="upper left", fontsize=7, facecolor="#333355",
                labelcolor="white")

    # ── 2D top-down map ───────────────────────────────────────────────────────
    grid_img = np.flipud(grid.T)   # flip so Y increases upward
    ax2d.imshow(grid_img, cmap="gray_r", origin="upper",
                extent=[origin[0], origin[0] + grid.shape[0] * voxel_size,
                        origin[1], origin[1] + grid.shape[1] * voxel_size],
                alpha=0.7)
    # Draw fridge as a yellow rectangle (approximate)
    from matplotlib.patches import Rectangle
    ax2d.add_patch(Rectangle((5.0, 0.0), 0.75, 0.85,
                               linewidth=1.5, edgecolor="yellow",
                               facecolor="none", label="Fridge"))
    ax2d.plot(path_arr[:, 0], path_arr[:, 1],
              color="cyan", linewidth=1.5, label="A* path")
    ax2d.scatter(*start_xy, color="lime",   s=80, zorder=5, label="Start")
    ax2d.scatter(*goal_xy,  color="yellow", s=80, zorder=5, label="Goal")
    ax2d.set_xlabel("X (m)", color="white", fontsize=9)
    ax2d.set_ylabel("Y (m)", color="white", fontsize=9)
    ax2d.tick_params(colors="white", labelsize=8)
    ax2d.set_title("Top-down Map + A* Path", color="white", fontsize=11)
    ax2d.legend(fontsize=8, facecolor="#333355", labelcolor="white",
                loc="upper right")
    ax2d.set_aspect("equal")

    # ── robot stick-figure artists (3D) ──────────────────────────────────────
    def _line3d(ax, color, lw=2):
        ln, = ax.plot([], [], [], color=color, linewidth=lw)
        return ln

    robot_lines = {
        "spine":   _line3d(ax3d, "#eeeeee", lw=3),
        "thigh_r": _line3d(ax3d, "#ff8888", lw=2.5),
        "shin_r":  _line3d(ax3d, "#ffaaaa", lw=2),
        "thigh_l": _line3d(ax3d, "#88aaff", lw=2.5),
        "shin_l":  _line3d(ax3d, "#aabbff", lw=2),
        "uarm_r":  _line3d(ax3d, "#ff8888", lw=2),
        "larm_r":  _line3d(ax3d, "#ffaaaa", lw=2),
        "uarm_l":  _line3d(ax3d, "#88aaff", lw=2),
        "larm_l":  _line3d(ax3d, "#aabbff", lw=2),
    }
    robot_head = ax3d.scatter([], [], [], color="#ffdd88", s=180, zorder=10,
                               depthshade=False)
    robot_dot_2d = ax2d.scatter([], [], color="lime", s=60, zorder=6)

    # Progress label
    progress_txt = ax2d.text(
        0.02, 0.04, "", transform=ax2d.transAxes,
        color="white", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="#333355", alpha=0.7),
    )

    def _set_line(ln, p0, p1):
        ln.set_data([p0[0], p1[0]], [p0[1], p1[1]])
        ln.set_3d_properties([p0[2], p1[2]])

    # Pre-compute animation frames
    def floor_z(x, y):
        return 0.0     # flat synthetic floor

    frames = build_animation_path(path_world, floor_z)
    total_frames = len(frames)

    def update(frame_idx: int):
        f = frames[min(frame_idx, total_frames - 1)]
        pose = _robot_pose(f["x"], f["y"], f["yaw"], f["phase"])
        base_z = f["z"]

        def p(name):
            j = pose[name].copy()
            j[2] += base_z
            return j

        # spine: pelvis → torso → shoulder → neck
        spine_pts = np.array([p("pelvis"), p("torso"), p("shoulder"), p("neck")])
        robot_lines["spine"].set_data(spine_pts[:, 0], spine_pts[:, 1])
        robot_lines["spine"].set_3d_properties(spine_pts[:, 2])

        _set_line(robot_lines["thigh_r"], p("hip_r"),   p("knee_r"))
        _set_line(robot_lines["shin_r"],  p("knee_r"),  p("foot_r"))
        _set_line(robot_lines["thigh_l"], p("hip_l"),   p("knee_l"))
        _set_line(robot_lines["shin_l"],  p("knee_l"),  p("foot_l"))
        _set_line(robot_lines["uarm_r"],  p("shldr_r"), p("elbow_r"))
        _set_line(robot_lines["larm_r"],  p("elbow_r"), p("hand_r"))
        _set_line(robot_lines["uarm_l"],  p("shldr_l"), p("elbow_l"))
        _set_line(robot_lines["larm_l"],  p("elbow_l"), p("hand_l"))

        head = p("head")
        robot_head._offsets3d = ([head[0]], [head[1]], [head[2]])

        robot_dot_2d.set_offsets([[f["x"], f["y"]]])

        pct = int(100 * frame_idx / max(total_frames - 1, 1))
        progress_txt.set_text(f"Progress: {pct}%")

        return list(robot_lines.values()) + [robot_head, robot_dot_2d, progress_txt]

    ani = animation.FuncAnimation(
        fig, update,
        frames=total_frames,
        interval=50,          # ms between frames  →  ≈20 fps
        blit=False,
        repeat=False,
    )

    plt.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    result_file = Path(sys.argv[1] if len(sys.argv) > 1 else "scene_result.npz")
    if not result_file.exists():
        print(f"ERROR: '{result_file}' not found.  "
              "Run pipeline.py first to generate the scene.")
        sys.exit(1)

    # ── load segmentation result ───────────────────────────────────────────────
    data   = np.load(result_file)
    points = data["points"].astype(np.float32)  # (N, 3)
    labels = data["labels"].astype(np.int32)    # (N,)
    print(f"Loaded {len(points):,} points from '{result_file}'")

    # ── build 2D occupancy grid ────────────────────────────────────────────────
    print("Building occupancy grid …")
    grid, origin, voxel_size = build_occupancy_grid(
        points, labels,
        voxel_size=0.10,
        robot_radius=0.30,
    )
    print(f"  Grid shape: {grid.shape}  "
          f"({grid.shape[0]*voxel_size:.1f} m × {grid.shape[1]*voxel_size:.1f} m)  "
          f"voxel={voxel_size*100:.0f} cm")

    # ── locate the fridge cluster (target) ────────────────────────────────────
    fridge_mask = labels == FRIDGE_LABEL
    if not fridge_mask.any():
        print("WARNING: No fridge points found — using a default goal position.")
        goal_xy = np.array([5.4, 0.45])
    else:
        fridge_pts = points[fridge_mask]
        goal_xy = fridge_pts[:, :2].mean(axis=0)
    print(f"Fridge (goal) world XY: ({goal_xy[0]:.2f}, {goal_xy[1]:.2f})")

    # ── robot start position (away from obstacles) ────────────────────────────
    start_xy = np.array([0.8, 4.2])   # room back-left corner

    # ── A* pathfinding ────────────────────────────────────────────────────────
    start_cell = world_to_grid(start_xy, origin, voxel_size)
    goal_cell  = world_to_grid(goal_xy,  origin, voxel_size)

    # Safety check: snap start/goal to nearest free cell if inside obstacle
    def snap_to_free(cell, grid, radius=5):
        r, c = cell
        if grid[r, c] == 0:
            return cell
        for d in range(1, radius + 1):
            for dr in range(-d, d + 1):
                for dc in range(-d, d + 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]:
                        if grid[nr, nc] == 0:
                            return (nr, nc)
        return cell

    start_cell = snap_to_free(start_cell, grid)
    goal_cell  = snap_to_free(goal_cell,  grid, radius=20)

    print(f"Running A* from {start_cell} to {goal_cell} …")
    grid_path = astar(grid, start_cell, goal_cell)

    if grid_path is None:
        print("ERROR: A* could not find a path.  "
              "The goal may be completely surrounded by obstacles.")
        sys.exit(1)

    print(f"  Path found: {len(grid_path)} waypoints")

    # Smooth then convert to world coordinates
    smooth = smooth_path(grid_path, grid, n_smooth=5)
    path_world = [grid_to_world(cell, origin, voxel_size) for cell in smooth]

    # ── run the visualisation ─────────────────────────────────────────────────
    print("\nStarting animation — close the window to exit.")
    run_animation(
        points, labels,
        path_world,
        grid, origin, voxel_size,
        start_xy, goal_xy,
    )


if __name__ == "__main__":
    main()
