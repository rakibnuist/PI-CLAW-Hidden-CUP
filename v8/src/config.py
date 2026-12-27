"""Centralized configuration for the Hidden CUP v5 (PI-CLAW) AI-for-Science Benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


# 5 seen YCB/procedural laboratory-like cylindrical/vessel targets
YCB_SEEN_CANDIDATES: List[str] = [
    "065-a_cups",
    "065-b_cups",
    "005_tomato_soup_can",
    "010_potted_meat_can",
]

# 5 strictly held-out UNSEEN YCB objects spanning tall bottles, bowls, mugs, and boxes
YCB_UNSEEN_CANDIDATES: List[str] = [
    "006_mustard_bottle",
    "025_mug",
    "007_tuna_fish_can",
    "024_bowl",
    "004_sugar_box",
]


# 8 active camera viewpoints around the dual-occluder scientific tabletop workspace.
# Each viewpoint also defines a kinematically feasible Franka Panda end-effector observation pose
# so the physical manipulator actually slews to the viewpoint during eye-in-hand / active sensing.
CAMERA_SPECS: List[Dict] = [
    {"name": "cam_0", "label": "Front-Center",  "eye": [0.42,  0.00, 0.24], "target": [0.00,  0.00, 0.07], "ee_pos": [-0.14,  0.00, 0.34]},
    {"name": "cam_1", "label": "Left-Oblique",  "eye": [0.24,  0.40, 0.27], "target": [0.00,  0.00, 0.07], "ee_pos": [-0.10,  0.22, 0.35]},
    {"name": "cam_2", "label": "Right-Oblique", "eye": [0.24, -0.40, 0.27], "target": [0.00,  0.00, 0.07], "ee_pos": [-0.10, -0.22, 0.35]},
    {"name": "cam_3", "label": "Top-Center",    "eye": [0.14,  0.00, 0.54], "target": [-0.02, 0.00, 0.07], "ee_pos": [-0.06,  0.00, 0.45]},
    {"name": "cam_4", "label": "Far-Left",      "eye": [-0.14, 0.42, 0.26], "target": [-0.02, 0.00, 0.07], "ee_pos": [-0.18,  0.28, 0.33]},
    {"name": "cam_5", "label": "Far-Right",     "eye": [-0.14,-0.42, 0.26], "target": [-0.02, 0.00, 0.07], "ee_pos": [-0.18, -0.28, 0.33]},
    {"name": "cam_6", "label": "High-Left",     "eye": [0.06,  0.28, 0.48], "target": [-0.02, 0.04, 0.07], "ee_pos": [-0.08,  0.16, 0.43]},
    {"name": "cam_7", "label": "High-Right",    "eye": [0.06, -0.28, 0.48], "target": [-0.02,-0.04, 0.07], "ee_pos": [-0.08, -0.16, 0.43]},
]

# Left-right mirror symmetry map across the 8 viewpoints for physics-consistent data augmentation
MIRROR_POSE_MAP: List[int] = [0, 2, 1, 3, 5, 4, 7, 6]

ORTHOGONAL_RETRY_MAP: Dict[int, List[int]] = {
    0: [4, 5, 3, 6, 7, 1, 2],
    1: [7, 3, 2, 5, 6],
    2: [6, 3, 1, 4, 7],
    3: [4, 5, 6, 7, 1, 2],
    4: [7, 3, 5, 2, 6],
    5: [6, 3, 4, 1, 7],
    6: [5, 2, 7, 3, 4],
    7: [4, 1, 6, 3, 5],
}

ALL_BENCHMARK_METHODS: List[str] = [
    "A_Direct",
    "B_AlwaysTop",
    "C_RandomView",
    "D_GeomRayNBV",       # Real depth-projected 3D voxel ray-cast NBV (non-strawman!)
    "E_UncertNBV",        # Fixed epistemic-uncertainty NBV (no stalling bug)
    "F_MLP_CostGate",     # Non-recurrent, no Physics-3D prior
    "G_GreedyNBV",        # Cost-blind PI-CLAW world model
    "H_PICLAW_Ours",      # Full PI-CLAW: Physics-3D + GRU + M=5 + UCB Cost Gate + Conformal Safe-Abort
    "I_Exhaustive_GateOFF",
]


@dataclass
class ExperimentConfig:
    # Cost-utility gate weights: U(c) = (delta_v + beta_ucb * sigma) - lam_t * t_hat - lam_e * E_hat
    lam_t: float = 0.012
    lam_e: float = 0.000035
    tau: float = 0.045
    beta_ucb: float = 0.35
    b_time_s: float = 22.0
    b_energy_j: float = 3600.0
    v_min_grasp: float = 0.58
    nbv_vis_target: float = 0.80
    max_active_moves: int = 4          # Longer horizon (up to 4 moves) for dual-occluder clutter

    # v7 triangulation & visibility-conditioned cost-gate parameters
    w_triang: float = 0.12             # v8: stronger wide-baseline steering toward cam_4/cam_5
    low_vis_cost_scale: float = 0.35   # Relax movement cost while best_vis < v_min_grasp
    low_vis_tau: float = 0.020         # Relax utility threshold while best_vis < v_min_grasp

    # Conformal Risk Control target miscoverage / false-grasp bound on absent targets
    conformal_delta: float = 0.05      # Finite-sample guarantee: Pr(unsafe grasp | E=0) <= delta
    min_verify_moves_for_abort: int = 1
    vision_abort_thresh: float = 0.06  # Fair vision-only abort threshold for baseline comparison

    # Perception & world-model dimensions
    img_size: int = 128
    latent_dim: int = 64
    hidden_dim: int = 128
    ensemble_size: int = 5
    phys_prior_dim: int = 16           # 8 views x [ray_vis_prior, shadow_gain_prior]

    # Electromechanical & sensor physics parameters
    sim_dt: float = 0.05               # Effective control step duration (20 Hz ManiSkill PD control)
    p_idle_w: float = 55.0             # Franka controller cabinet idle power (W)
    drive_eff: float = 0.72            # Servo drive electrical-to-mechanical efficiency
    winding_r_coeff: float = 0.012     # Copper I^2 R loss proxy coefficient (W / (N*m)^2)
    depth_noise_std_m: float = 0.003   # Intel RealSense D435i tabletop depth noise (3 mm)
    rgb_noise_std: float = 0.015       # Realistic camera sensor shot/readout noise
    domain_randomize: bool = True      # Randomize occluder color/size & lighting for realistic SegNet

    # Scale-normalized visibility reference area at 0.5 m distance (distance-compensated in physics_3d)
    ref_projected_area_m2: float = 0.0045  # ~6.7 cm x 6.7 cm physical cross-section

    # 3D workspace voxel grid bounds (meters)
    ws_x_bounds: Tuple[float, float] = (-0.22, 0.26)
    ws_y_bounds: Tuple[float, float] = (-0.30, 0.30)
    ws_z_bounds: Tuple[float, float] = (0.00, 0.24)
    voxel_grid_shape: Tuple[int, int, int] = (24, 30, 12)  # 2 cm voxel resolution

    # Held-out evaluation scene seeds. The training seed is set with --train-seed.
    # v5 tested on 42, 107, 256, 512, 999, but seed 42 was also used for debugging
    eval_seeds: Tuple[int, ...] = tuple(range(101, 111))

    # Matched controls: every policy uses the same grasp routine and the same stopping rule.
    # v5 did not match them. To reproduce v5, set grasp_mode="native" and stop_vis=None.
    grasp_mode: str = "adaptive"          # "adaptive" | "single" | "native" (v5 per-method assignment)
    stop_vis: Optional[float] = 0.58      # None = v5 per-method stopping rule; a float applies to every method
    # Turn the gripper to the narrow side of wide objects and grasp tall objects within finger reach.
    # False = v5 behaviour: fixed gripper direction, grasp at 55% of the object height.
    fit_gripper: bool = True
    # Start the arm at the pose of view 0. False = v5: it started with the open gripper 17 cm above the
    # table in the middle of the target area, where it knocked over tall targets before the first grasp.
    start_at_view0: bool = True
    allowed_views: Optional[Tuple[int, ...]] = None  # None = all 8 views; e.g. (0, 1, 2, 4, 5) removes overhead views

    # Dual-occluder clutter setting
    use_dual_occluders: bool = True

    def estimate_move_time(self, from_pose: int, to_pose: int) -> float:
        """Kinematic prior estimate of EE travel time between viewpoints (used ONLY for gate planning;
        actual episode time is measured directly from simulated physics steps!)."""
        if from_pose == to_pose:
            return 0.0
        p0 = np.asarray(CAMERA_SPECS[from_pose]["ee_pos"], dtype=np.float32)
        p1 = np.asarray(CAMERA_SPECS[to_pose]["ee_pos"], dtype=np.float32)
        dist = float(np.linalg.norm(p1 - p0))
        return float(0.40 + dist / 0.14)

    def estimate_move_energy(self, from_pose: int, to_pose: int) -> float:
        """Prior estimate of actuation energy for gate planning (actual episode energy is integrated
        from real SAPIEN joint forces & velocities!)."""
        t_est = self.estimate_move_time(from_pose, to_pose)
        return float((self.p_idle_w + 110.0) * t_est)
