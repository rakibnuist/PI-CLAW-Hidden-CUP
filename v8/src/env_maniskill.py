"""HiddenCupLab-v5: Dual-Occluder Autonomous Scientific Workspace in ManiSkill 3 / SAPIEN.

Key Upgrades over v4.1:
  1. Dual-Occluder Clutter: Two randomized-size/position occluder barriers (simulating laboratory
     instrument housings / reagent racks) creating multi-shadow ambiguity where single-frame MLP
     forgets previously cleared regions and recurrent 3D belief genuinely shines.
  2. 8 Active Viewpoints with Physically Coupled Manipulator Motion: Franka Panda 7-DoF arm
     physically slews to each viewpoint's kinematically feasible observation pose.
  3. 5 Seen + 5 Strictly Held-Out Unseen YCB Objects (spanning bottles, mugs, bowls, cans, boxes).
  4. Real SAPIEN Physics Actuation Energy & Actual Simulation Step Time (zero hardcoded base_tau or 4.20 s).
  5. Fair Unbiased Blind-Grasp Fallback (does NOT artificially force baselines inside the box!).
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from .config import (
    CAMERA_SPECS,
    ExperimentConfig,
    YCB_SEEN_CANDIDATES,
    YCB_UNSEEN_CANDIDATES,
)
from .energy_meter import RealEmbodiedEnergyMeter, extract_real_sapien_torques
from .physics_3d import compute_scale_normalized_visibility


def register_hidden_cup_lab_v5():
    """Lazily import ManiSkill 3 / SAPIEN and register the HiddenCupLab-v5 environment.
    Kept inside a function so unit tests can import src/ without ManiSkill installed locally."""
    import mani_skill.envs  # noqa: F401
    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import sapien_utils
    from mani_skill.utils.building import actors
    from mani_skill.utils.registration import register_env
    from mani_skill.utils.scene_builder.table import TableSceneBuilder
    from mani_skill.utils.structs.pose import Pose
    import sapien

    @register_env("HiddenCupLab-v5", max_episode_steps=320)
    class HiddenCupLabV5Env(BaseEnv):
        SUPPORTED_ROBOTS = ["panda"]
        box1_half_extents = np.array([0.055, 0.105, 0.088], dtype=np.float32)
        box2_half_extents = np.array([0.045, 0.065, 0.082], dtype=np.float32)

        def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
            self.robot_init_qpos_noise = robot_init_qpos_noise
            self.current_stratum = "high"
            self.cup_present = True
            self.target_objects: List = []
            self.object_names: List[str] = []
            self.object_rest_z: List[float] = []
            self.object_is_ycb: List[bool] = []
            self.n_seen_objects: int = 5
            self.unseen_indices: List[int] = []
            self.active_obj_idx: int = 0
            self.use_dual_occluders: bool = True
            super().__init__(*args, robot_uids=robot_uids, **kwargs)

        @property
        def active_object(self):
            return self.target_objects[self.active_obj_idx]

        @property
        def active_object_name(self) -> str:
            return self.object_names[self.active_obj_idx]

        @property
        def active_rest_z(self) -> float:
            return self.object_rest_z[self.active_obj_idx]

        @property
        def _default_sensor_configs(self):
            configs = []
            for spec in CAMERA_SPECS:
                pose = sapien_utils.look_at(eye=spec["eye"], target=spec["target"])
                configs.append(
                    CameraConfig(
                        uid=spec["name"],
                        pose=pose,
                        width=128,
                        height=128,
                        fov=np.pi / 2.2,
                        near=0.01,
                        far=5.0,
                    )
                )
            return configs

        @property
        def _default_human_render_camera_configs(self):
            pose = sapien_utils.look_at(eye=[0.58, 0.48, 0.48], target=[0.0, 0.0, 0.08])
            return CameraConfig("render_camera", pose, 256, 256, np.pi / 2.5, 0.01, 5.0)

        def _load_agent(self, options: dict):
            super()._load_agent(options, sapien.Pose(p=[-0.615, 0.0, 0.0]))

        def _build_procedural_cylinder(self, name: str, radius: float, half_h: float, color: List[float], idx: int):
            mat = sapien.physx.PhysxMaterial(static_friction=1.8, dynamic_friction=1.5, restitution=0.05)
            b = self.scene.create_actor_builder()
            q_up = [0.7071068, 0.0, 0.7071068, 0.0]
            b.add_cylinder_collision(radius=radius, half_length=half_h, pose=sapien.Pose(q=q_up), material=mat, density=450.0)
            b.add_cylinder_visual(
                radius=radius, half_length=half_h, pose=sapien.Pose(q=q_up),
                material=sapien.render.RenderMaterial(base_color=color),
            )
            b.initial_pose = sapien.Pose(p=[0.0, 0.0, -2.0 - 0.35 * idx])
            return b.build(name=name), half_h

        def _build_procedural_box_obj(self, name: str, half_ext: List[float], color: List[float], idx: int):
            mat = sapien.physx.PhysxMaterial(static_friction=1.8, dynamic_friction=1.5, restitution=0.05)
            b = self.scene.create_actor_builder()
            b.add_box_collision(half_size=half_ext, material=mat, density=450.0)
            b.add_box_visual(half_size=half_ext, material=sapien.render.RenderMaterial(base_color=color))
            b.initial_pose = sapien.Pose(p=[0.0, 0.0, -2.0 - 0.35 * idx])
            return b.build(name=name), float(half_ext[2])

        def _estimate_actor_rest_z(self, actor, default_z: float = 0.045) -> float:
            try:
                mesh = actor.get_first_collision_mesh()
                if mesh is not None and hasattr(mesh, "bounds"):
                    min_z = float(mesh.bounds[0][2])
                    max_z = float(mesh.bounds[1][2])
                    if np.isfinite(min_z) and (max_z - min_z) > 0.015:
                        return max(0.015, -min_z)
            except Exception:
                pass
            return default_z

        def _load_scene(self, options: dict):
            self.table_scene = TableSceneBuilder(env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
            self.table_scene.build()

            # Primary foreground occluder (e.g., laboratory instrument box)
            b1 = self.scene.create_actor_builder()
            b1.add_box_collision(half_size=self.box1_half_extents.tolist())
            b1.add_box_visual(
                half_size=self.box1_half_extents.tolist(),
                material=sapien.render.RenderMaterial(base_color=[0.62, 0.45, 0.28, 1.0]),
            )
            b1.initial_pose = sapien.Pose(p=[0.13, 0.0, float(self.box1_half_extents[2])])
            self.occluder_box = b1.build_kinematic(name="occluder_box_1")

            # Secondary lateral occluder (creates multi-shadow ambiguity requiring 3D/recurrent memory)
            b2 = self.scene.create_actor_builder()
            b2.add_box_collision(half_size=self.box2_half_extents.tolist())
            b2.add_box_visual(
                half_size=self.box2_half_extents.tolist(),
                material=sapien.render.RenderMaterial(base_color=[0.38, 0.46, 0.54, 1.0]),
            )
            b2.initial_pose = sapien.Pose(p=[-0.02, 0.19, float(self.box2_half_extents[2])])
            self.occluder_box_2 = b2.build_kinematic(name="occluder_box_2")

            self.target_objects = []
            self.object_names = []
            self.object_rest_z = []
            self.object_is_ycb = []

            # Seen object 0: Reference lab beaker/cup
            cup_obj, cup_rz = self._build_procedural_cylinder(
                "ceramic_cup", radius=0.025, half_h=0.048, color=[0.85, 0.14, 0.16, 1.0], idx=0
            )
            self.target_objects.append(cup_obj)
            self.object_names.append("ceramic_cup")
            self.object_rest_z.append(cup_rz)
            self.object_is_ycb.append(False)

            # Seen objects 1..4: Official ManiSkill 3 YCB meshes
            ycb_seen_loaded = 0
            for mid in YCB_SEEN_CANDIDATES:
                try:
                    builder = actors.get_actor_builder(self.scene, id=f"ycb:{mid}")
                    builder.initial_pose = sapien.Pose(p=[0.0, 0.0, -2.0 - 0.35 * len(self.target_objects)])
                    obj = builder.build(name=f"ycb_seen_{mid}")
                    rz = self._estimate_actor_rest_z(obj, default_z=0.045)
                    self.target_objects.append(obj)
                    self.object_names.append(f"ycb:{mid}")
                    self.object_rest_z.append(rz)
                    self.object_is_ycb.append(True)
                    ycb_seen_loaded += 1
                except Exception:
                    pass

            if ycb_seen_loaded == 0:
                fallback_seen = [
                    ("cyl", "tall_beaker",    (0.024, 0.056),        [0.14, 0.45, 0.85, 1.0]),
                    ("cyl", "reagent_tin",    (0.027, 0.038),        [0.16, 0.68, 0.32, 1.0]),
                    ("box", "sample_carton",  [0.023, 0.023, 0.046], [0.90, 0.72, 0.14, 1.0]),
                    ("box", "vial_case",      [0.025, 0.021, 0.042], [0.64, 0.24, 0.78, 1.0]),
                ]
                for kind, name, dims, col in fallback_seen:
                    idx = len(self.target_objects)
                    obj, rz = (
                        self._build_procedural_cylinder(name, dims[0], dims[1], col, idx)
                        if kind == "cyl"
                        else self._build_procedural_box_obj(name, dims, col, idx)
                    )
                    self.target_objects.append(obj)
                    self.object_names.append(name)
                    self.object_rest_z.append(rz)
                    self.object_is_ycb.append(False)

            self.n_seen_objects = len(self.target_objects)
            if ycb_seen_loaded < len(YCB_SEEN_CANDIDATES) and os.environ.get("HIDDENCUP_ALLOW_PROCEDURAL") != "1":
                raise RuntimeError(
                    f"Only {ycb_seen_loaded} of {len(YCB_SEEN_CANDIDATES)} seen YCB meshes loaded. Run "
                    "`python -m mani_skill.utils.download_asset ycb -y`, or set HIDDENCUP_ALLOW_PROCEDURAL=1 "
                    "to use the built-in stand-in objects on purpose."
                )

            # Strictly held-out UNSEEN objects (5 diverse geometries!)
            self.unseen_indices = []
            for mid in YCB_UNSEEN_CANDIDATES:
                try:
                    builder = actors.get_actor_builder(self.scene, id=f"ycb:{mid}")
                    builder.initial_pose = sapien.Pose(p=[0.0, 0.0, -2.0 - 0.35 * len(self.target_objects)])
                    obj = builder.build(name=f"ycb_unseen_{mid}")
                    rz = self._estimate_actor_rest_z(obj, default_z=0.050)
                    self.unseen_indices.append(len(self.target_objects))
                    self.target_objects.append(obj)
                    self.object_names.append(f"ycb:{mid}")
                    self.object_rest_z.append(rz)
                    self.object_is_ycb.append(True)
                except Exception:
                    pass

            if len(self.unseen_indices) < len(YCB_UNSEEN_CANDIDATES) and os.environ.get("HIDDENCUP_ALLOW_PROCEDURAL") != "1":
                raise RuntimeError("Not all unseen YCB meshes loaded; see the message above for the fix.")
            if len(self.unseen_indices) == 0:
                fallback_unseen = [
                    ("cyl", "unseen_tall_bottle", (0.024, 0.082), [0.92, 0.78, 0.10, 1.0]),
                    ("cyl", "unseen_teal_mug",    (0.026, 0.050), [0.08, 0.65, 0.68, 1.0]),
                    ("box", "unseen_reagent_box", [0.024, 0.032, 0.068], [0.88, 0.35, 0.15, 1.0]),
                    # Boxes with the outer size of two YCB objects (sugar box, mustard bottle)
                    ("box", "sugar_box_size",      [0.019, 0.0445, 0.0875], [0.90, 0.80, 0.20, 1.0]),
                    ("box", "mustard_bottle_size", [0.029, 0.0475, 0.0950], [0.92, 0.70, 0.10, 1.0]),
                ]
                for kind, name, dims, col in fallback_unseen:
                    idx = len(self.target_objects)
                    obj, rz = (
                        self._build_procedural_cylinder(name, dims[0], dims[1], col, idx)
                        if kind == "cyl"
                        else self._build_procedural_box_obj(name, dims, col, idx)
                    )
                    self.unseen_indices.append(idx)
                    self.target_objects.append(obj)
                    self.object_names.append(name)
                    self.object_rest_z.append(rz)
                    self.object_is_ycb.append(False)

            print(
                f"  [HiddenCupLab-v5] Seen ({self.n_seen_objects}): {self.object_names[:self.n_seen_objects]} | "
                f"Unseen ({len(self.unseen_indices)}): {[self.object_names[i] for i in self.unseen_indices]}"
            )

        def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
            with torch.device(self.device):
                b = len(env_idx)
                self.table_scene.initialize(env_idx)

                opts = options or {}
                if opts.get("start_at_view0", False):
                    # Joint angles whose tool centre point is the view 0 pose (-0.14, 0.00, 0.34), hand down
                    q = np.array([0.0, -0.186, 0.0, -2.234, 0.0, 2.048, np.pi / 4, 0.04, 0.04], dtype=np.float32)
                    q[:7] += self._episode_rng.normal(0.0, self.robot_init_qpos_noise, 7)
                    self.agent.reset(q[None].repeat(b, axis=0))
                stratum = opts.get("stratum", "high")
                self.current_stratum = stratum
                self.use_dual_occluders = bool(opts.get("dual_occluders", True))
                rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))

                obj_idx = opts.get("obj_idx", None)
                if obj_idx is None:
                    obj_idx = int(rng.integers(0, self.n_seen_objects))
                self.active_obj_idx = int(obj_idx) % len(self.target_objects)

                # Primary occluder box pose
                bx = float(rng.uniform(0.105, 0.145))
                by = float(rng.uniform(-0.035, 0.035))
                bz = float(self.box1_half_extents[2])
                box1_xyz = torch.tensor([[bx, by, bz]], dtype=torch.float32, device=self.device).repeat(b, 1)
                self.occluder_box.set_pose(Pose.create_from_pq(p=box1_xyz))

                # Secondary occluder box pose (placed on left or right flank to create dual-shadow ambiguity
                # while guaranteeing a physically reachable collision-free corridor for the target)
                flank_side = float(rng.choice([-1.0, 1.0]))
                if self.use_dual_occluders:
                    b2x = float(rng.uniform(-0.045, 0.045))
                    b2y = flank_side * float(rng.uniform(0.195, 0.235))
                    b2z = float(self.box2_half_extents[2])
                else:
                    b2x, b2y, b2z = 0.0, 0.0, -3.5
                box2_xyz = torch.tensor([[b2x, b2y, b2z]], dtype=torch.float32, device=self.device).repeat(b, 1)
                self.occluder_box_2.set_pose(Pose.create_from_pq(p=box2_xyz))

                # Park all objects underground
                zeros3 = torch.zeros((b, 3), device=self.device)
                for idx, obj in enumerate(self.target_objects):
                    park_xyz = torch.tensor([[0.0, 0.0, -2.0 - 0.35 * idx]], dtype=torch.float32, device=self.device).repeat(b, 1)
                    obj.set_pose(Pose.create_from_pq(p=park_xyz))
                    obj.set_linear_velocity(zeros3)
                    obj.set_angular_velocity(zeros3)

                if stratum == "missing":
                    self.cup_present = False
                else:
                    self.cup_present = True
                    # Place target cleanly away from box2 while matching occlusion stratum
                    if stratum == "low":
                        # Open side opposite box2, inside Franka Panda reliable IK reach
                        side = -flank_side if self.use_dual_occluders else float(rng.choice([-1.0, 1.0]))
                        cx = float(rng.uniform(-0.045, 0.025))
                        cy = by + side * float(rng.uniform(0.140, 0.168))
                    elif stratum == "moderate":
                        side = -flank_side if self.use_dual_occluders else float(rng.choice([-1.0, 1.0]))
                        cx = bx - float(rng.uniform(0.115, 0.165))
                        cy = by + side * float(rng.uniform(0.082, 0.118))
                    else:  # "high" — deep pocket behind box1 (and partially shadowed by box2 from one side!)
                        cx = bx - float(rng.uniform(0.120, 0.180))
                        cy = by + float(rng.uniform(-0.055, 0.055))

                    cz = float(self.active_rest_z + 0.002)
                    obj_xyz = torch.tensor([[cx, cy, cz]], dtype=torch.float32, device=self.device).repeat(b, 1)
                    self.active_object.set_pose(Pose.create_from_pq(p=obj_xyz))
                    self.active_object.set_linear_velocity(zeros3)
                    self.active_object.set_angular_velocity(zeros3)

        def evaluate(self):
            obj_z = self.active_object.pose.p[:, 2]
            lifted = obj_z > (self.active_rest_z + 0.04)
            return {"success": lifted if self.cup_present else torch.zeros_like(lifted, dtype=torch.bool)}

        def _get_obs_extra(self, info: Dict):
            return {}

        def compute_dense_reward(self, obs, action, info):
            return torch.zeros(self.num_envs, device=self.device)

        def compute_normalized_dense_reward(self, obs, action, info):
            return self.compute_dense_reward(obs, action, info)

    return HiddenCupLabV5Env


def _closing_angle_error(env, target_angle: float, previous: Optional[float] = None) -> float:
    """Signed rotation about the vertical axis that aligns the finger closing direction with
    `target_angle`. The gripper is symmetric, so angles are equal modulo pi. Passing the previous
    error keeps the same turning direction, which matters when the error is close to 90 degrees."""
    w, x, y, z = env.unwrapped.agent.tcp.pose.q[0].detach().cpu().numpy()
    closing_x, closing_y = 2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z)
    error = target_angle - float(np.arctan2(closing_y, closing_x))
    centre = 0.0 if previous is None else previous
    return float((error - centre + 0.5 * np.pi) % np.pi - 0.5 * np.pi + centre)


def _action_dim(env) -> int:
    if hasattr(env.unwrapped, "single_action_space"):
        return int(env.unwrapped.single_action_space.shape[0])
    return int(env.action_space.shape[-1])


def extract_raw_rgbd_and_params(
    obs: dict,
    cam_idx: int,
    cfg: ExperimentConfig,
    rng: np.random.Generator,
    add_noise: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract noisy RGB-D frame (with deterministic rng!) plus camera intrinsics & extrinsics."""
    cam_name = CAMERA_SPECS[cam_idx]["name"]
    sd = obs["sensor_data"][cam_name]
    rgb = sd["rgb"][0].detach().cpu().numpy().astype(np.float32) / 255.0
    depth = sd["depth"][0, ..., 0].detach().cpu().numpy().astype(np.float32)
    depth_m = depth / 1000.0 if depth.max() > 20.0 else depth.copy()

    if add_noise:
        # Realistic RealSense D435i quadratic-plus-Gaussian depth noise + mild brightness/color jitter
        d_std = cfg.depth_noise_std_m * (1.0 + 0.25 * np.clip(depth_m - 0.5, 0.0, 2.0))
        depth_m = np.clip(depth_m + rng.normal(0.0, d_std).astype(np.float32), 0.0, 5.0)
        if cfg.domain_randomize:
            gain = float(rng.uniform(0.90, 1.10))
            bias = float(rng.uniform(-0.03, 0.03))
            rgb = rgb * gain + bias
        rgb = np.clip(rgb + rng.normal(0.0, cfg.rgb_noise_std, size=rgb.shape).astype(np.float32), 0.0, 1.0)

    sp = obs["sensor_param"][cam_name]
    K = sp["intrinsic_cv"][0].detach().cpu().numpy().astype(np.float32)
    cam2world_gl = sp["cam2world_gl"][0].detach().cpu().numpy().astype(np.float32)
    return rgb, depth_m, K, cam2world_gl


def extract_gt_masks(env, obs: dict, cam_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Ground-truth binary masks [target_mask, combined_occluders_mask]. Used ONLY for training & offline val."""
    cam_name = CAMERA_SPECS[cam_idx]["name"]
    seg = obs["sensor_data"][cam_name]["segmentation"][0, ..., 0].detach().cpu().numpy()
    obj_id = int(env.unwrapped.active_object.per_scene_id[0].item())
    b1_id = int(env.unwrapped.occluder_box.per_scene_id[0].item())
    b2_id = int(env.unwrapped.occluder_box_2.per_scene_id[0].item())
    obj_mask = (seg == obj_id).astype(np.float32) if env.unwrapped.cup_present else np.zeros_like(seg, dtype=np.float32)
    box_mask = ((seg == b1_id) | (seg == b2_id)).astype(np.float32)
    return obj_mask, box_mask


def step_without_rendering(env, action) -> None:
    """Advance physics one control step without rendering the eight cameras.

    v5 rendered every camera on every control step and discarded the images. Policies only read
    images through an explicit `get_obs()` after a move, so skipping them changes no result and
    makes an episode roughly ten times faster.
    """
    base = env.unwrapped
    base.get_obs = lambda *args, **kwargs: {}
    try:
        env.step(action)
    finally:
        del base.get_obs


def execute_physical_view_move(
    env,
    from_pose: int,
    to_pose: int,
    cfg: ExperimentConfig,
    meter: RealEmbodiedEnergyMeter,
) -> Tuple[float, float, str]:
    """Physically slew the 7-DoF Franka Panda arm to the target viewpoint's kinematically feasible EE pose,
    integrating REAL physics step time (`n_steps * cfg.sim_dt`) and REAL SAPIEN joint forces!"""
    if from_pose == to_pose:
        return 0.0, 0.0, "none"

    goal = np.asarray(CAMERA_SPECS[to_pose]["ee_pos"], dtype=np.float32)
    act_dim = _action_dim(env)
    max_steps = 45
    energy_j = 0.0
    steps_taken = 0
    q_vel_prev: Optional[np.ndarray] = None
    torque_src = "sapien_pd_dynamics"

    for step in range(max_steps):
        tcp = env.unwrapped.agent.tcp.pose.p[0].detach().cpu().numpy()
        err = float(np.linalg.norm(goal - tcp))
        if step >= 8 and err < 0.018:
            break
        delta = np.clip((goal - tcp) * 9.0, -1.0, 1.0)
        action = np.zeros((1, act_dim), dtype=np.float32)
        action[0, :3] = delta
        action[0, -1] = 1.0
        step_without_rendering(env, torch.from_numpy(action).to(env.unwrapped.device))
        steps_taken += 1

        torques, q_vel, torque_src = extract_real_sapien_torques(
            env.unwrapped.agent.robot, q_prev=q_vel_prev, dt=cfg.sim_dt
        )
        q_vel_prev = q_vel
        energy_j += meter.integrate_arm_step(torques, q_vel, cfg.sim_dt)

    elapsed_sim_s = float(steps_taken * cfg.sim_dt)
    return elapsed_sim_s, float(energy_j), torque_src


def execute_pure_physical_grasp(
    env,
    grasp_spec: Optional[Dict[str, float]],
    cfg: ExperimentConfig,
    meter: RealEmbodiedEnergyMeter,
    rng: np.random.Generator,
) -> Tuple[bool, bool, float, float]:
    """Execute pure rigid-body Franka Panda top-down/adaptive grasp in SAPIEN, measuring
    REAL simulated duration (`steps_taken * cfg.sim_dt`) and REAL joint-torque energy.

    Fairness Fix vs v4.1:
      - When `grasp_spec is None` (target never localized), a blind-grasp robot searches the
        unverified workspace behind the primary occluder (x in [-0.06, 0.14], y in [-0.08, 0.08]),
        which realistically risks colliding with occluders on approach rather than hardcoding
        coordinates directly inside the box center!
    """
    b1_pos = env.unwrapped.occluder_box.pose.p[0].detach().cpu().numpy()
    b1_half = env.unwrapped.box1_half_extents
    b2_pos = env.unwrapped.occluder_box_2.pose.p[0].detach().cpu().numpy()
    b2_half = env.unwrapped.box2_half_extents

    if grasp_spec is None:
        # Unbiased blind reach into the nominal workspace search region
        target_xyz = np.array([
            float(rng.uniform(-0.04, b1_pos[0] + 0.01)),
            float(rng.uniform(-0.07, 0.07)),
            0.048,
        ], dtype=np.float32)
        pre_z = 0.30
    else:
        target_xyz = np.array([grasp_spec["x"], grasp_spec["y"], grasp_spec["z"]], dtype=np.float32)
        pre_z = float(grasp_spec.get("pre_grasp_z", 0.30))

    closing_angle = None
    if cfg.fit_gripper and grasp_spec is not None:
        closing_angle = grasp_spec.get("closing_angle")
        target_xyz[2] = grasp_spec.get("z_fit", target_xyz[2])
    if closing_angle is not None and abs(closing_angle - 0.5 * np.pi) < 1e-6:
        closing_angle = None  # default direction: same motion as without rotation

    act_dim = _action_dim(env)
    box_collision = False
    energy_j = 0.0
    steps_taken = 0
    q_vel_prev: Optional[np.ndarray] = None

    tcp0 = env.unwrapped.agent.tcp.pose.p[0].detach().cpu().numpy()
    lift_clear = np.array([tcp0[0], tcp0[1], max(0.34, pre_z)], dtype=np.float32)
    pre_grasp = np.array([target_xyz[0], target_xyz[1], max(0.32, pre_z)], dtype=np.float32)
    grasp_pt = np.array([target_xyz[0], target_xyz[1], target_xyz[2]], dtype=np.float32)
    lift_pt = np.array([target_xyz[0], target_xyz[1], max(0.28, target_xyz[2] + 0.16)], dtype=np.float32)

    yaw_error = None
    pre_done_step = None
    max_approach_steps = 45 if closing_angle is None else 72  # v7: extra settle budget from cam_0
    max_grasp_steps = max_approach_steps + 48
    for step in range(max_grasp_steps):
        if closing_angle is not None:
            yaw_error = _closing_angle_error(env, closing_angle, yaw_error)
        tcp = env.unwrapped.agent.tcp.pose.p[0].detach().cpu().numpy()
        if step < 6 and tcp[2] < 0.30:
            goal, grip, gain = lift_clear, 1.0, 10.0
        elif pre_done_step is None:
            goal, grip, gain = pre_grasp, 1.0, 10.0
            aligned = yaw_error is None or abs(yaw_error) < 0.06
            if (step >= 10 and aligned and float(np.linalg.norm(tcp[:2] - pre_grasp[:2])) < 0.010) or step >= max_approach_steps:
                pre_done_step = step
        elif step < pre_done_step + 16:
            goal, grip, gain = grasp_pt, 1.0, 10.0
        elif step < pre_done_step + 26:
            goal, grip, gain = grasp_pt, -1.0, 6.0
        elif step < pre_done_step + 44:
            goal, grip, gain = lift_pt, -1.0, 8.0
        else:
            break

        delta = np.clip((goal - tcp) * gain, -1.0, 1.0)
        action = np.zeros((1, act_dim), dtype=np.float32)
        action[0, :3] = delta
        action[0, -1] = grip
        if yaw_error is not None and act_dim >= 7:
            # The hand points down, so a positive command turns it clockwise seen from above
            action[0, 5] = float(np.clip(-yaw_error / 0.05, -1.0, 1.0))
        step_without_rendering(env, torch.from_numpy(action).to(env.unwrapped.device))
        steps_taken += 1

        torques, q_vel, _ = extract_real_sapien_torques(
            env.unwrapped.agent.robot, q_prev=q_vel_prev, dt=cfg.sim_dt
        )
        q_vel_prev = q_vel
        energy_j += meter.integrate_arm_step(torques, q_vel, cfg.sim_dt)

        # Check rigid-body collision with BOTH occluder boxes
        tcp_now = env.unwrapped.agent.tcp.pose.p[0].detach().cpu().numpy()
        margin = np.array([0.022, 0.022, 0.012], dtype=np.float32)
        hit_b1 = bool(np.all(np.abs(tcp_now - b1_pos) < (b1_half + margin)))
        hit_b2 = bool(b2_pos[2] > 0.0 and np.all(np.abs(tcp_now - b2_pos) < (b2_half + margin)))
        if hit_b1 or hit_b2:
            box_collision = True

    grasp_time_s = float(steps_taken * cfg.sim_dt)
    if not env.unwrapped.cup_present:
        success = False
    else:
        obj_z = float(env.unwrapped.active_object.pose.p[0, 2].item())
        success = (not box_collision) and (obj_z > (env.unwrapped.active_rest_z + 0.04))

    return bool(success), bool(box_collision), grasp_time_s, float(energy_j)
