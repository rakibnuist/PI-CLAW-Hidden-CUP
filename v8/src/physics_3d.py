"""First-principles 3D projective geometry, persistent voxel occupancy grid,
analytical ray-casting visibility/shadow-gain prior, and geometry-aware 3D grasp synthesis.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from .config import CAMERA_SPECS, ExperimentConfig


def backproject_mask_to_world(
    mask: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    cam2world_gl: np.ndarray,
    min_depth: float = 0.05,
    max_depth: float = 2.5,
    max_points: int = 1200,
) -> np.ndarray:
    """Back-project masked pixels into 3D world coordinates using exact pinhole intrinsics
    and OpenGL-convention camera-to-world extrinsics (SAPIEN / ManiSkill 3 standard)."""
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    zs = depth_m[ys, xs]
    valid = np.isfinite(zs) & (zs > min_depth) & (zs < max_depth)
    if valid.sum() == 0:
        return np.zeros((0, 3), dtype=np.float32)

    xs_v = xs[valid].astype(np.float32)
    ys_v = ys[valid].astype(np.float32)
    zs_v = zs[valid].astype(np.float32)

    if len(xs_v) > max_points:
        step = max(1, len(xs_v) // max_points)
        xs_v, ys_v, zs_v = xs_v[::step], ys_v[::step], zs_v[::step]

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x_cv = (xs_v - cx) * zs_v / fx
    y_cv = (ys_v - cy) * zs_v / fy
    ones = np.ones_like(zs_v)
    pts_gl = np.stack([x_cv, -y_cv, -zs_v, ones], axis=1)
    pts_w = (pts_gl @ cam2world_gl.T)[:, :3]
    return pts_w.astype(np.float32)


def compute_scale_normalized_visibility(
    obj_mask: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    ref_area_m2: float = 0.0045,
) -> float:
    """Distance-invariant physical visible surface area metric (in [0, 1]).
    Unlike raw pixel counts (obj_px / 210), each visible pixel contributes physical area
    dA = z^2 / (fx * fy), correcting perspective foreshortening across close/far viewpoints."""
    ys, xs = np.where(obj_mask > 0.5)
    if len(xs) < 4:
        return 0.0
    zs = depth_m[ys, xs]
    valid = np.isfinite(zs) & (zs > 0.05) & (zs < 2.5)
    if valid.sum() < 4:
        return 0.0
    zs_v = zs[valid].astype(np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    phys_area_m2 = float(np.sum((zs_v ** 2) / max(fx * fy, 1.0)))
    return float(np.clip(phys_area_m2 / max(ref_area_m2, 1e-6), 0.0, 1.0))


def narrow_closing_angle(xy: np.ndarray, wide_m: float = 0.062, min_gain_m: float = 0.015) -> float:
    """Direction (radians, modulo pi) along which the gripper should close.

    The Panda gripper opens 80 mm and v5 always closed it along the world y axis (pi/2), so an
    object wider than that in y could never be grasped even when its other side was narrow. The
    default direction is kept unless the object looks too wide for it and another direction is
    clearly narrower, so small round objects are handled exactly as before.
    """
    default = 0.5 * np.pi
    if len(xy) < 12:
        return default

    def width(angle: float) -> float:
        along = xy[:, 0] * np.cos(angle) + xy[:, 1] * np.sin(angle)
        return float(np.percentile(along, 97) - np.percentile(along, 3))

    default_width = width(default)
    if default_width <= wide_m:
        return default
    angles = np.linspace(0.0, np.pi, 12, endpoint=False)
    widths = [width(a) for a in angles]
    best = int(np.argmin(widths))
    return float(angles[best]) if widths[best] < default_width - min_gain_m else default


def compute_rim_grasp_if_too_wide(
    cloud_xy: np.ndarray,
    z_max: float,
    max_open_m: float = 0.078,
    rim_inset_m: float = 0.008,
) -> Optional[Dict[str, float]]:
    """Rim-grasp fallback for wide hollow objects (e.g., 024_bowl ~16 cm > 8 cm Panda opening).

    When the minimum 97th-3rd percentile span across all 12 closing directions exceeds
    `max_open_m`, target the rim wall on the -x side (closest to the Panda base), shifted
    inward by `rim_inset_m`, and close radially across the rim wall.
    """
    if len(cloud_xy) < 12:
        return None
    angles = np.linspace(0.0, np.pi, 12, endpoint=False)
    min_width = min(
        float(np.percentile(cloud_xy[:, 0] * np.cos(a) + cloud_xy[:, 1] * np.sin(a), 97)
              - np.percentile(cloud_xy[:, 0] * np.cos(a) + cloud_xy[:, 1] * np.sin(a), 3))
        for a in angles
    )
    if min_width <= max_open_m:
        return None
    # Select points along the near (-x) edge closest to the Panda base
    x_low = float(np.percentile(cloud_xy[:, 0], 5))
    near_band = cloud_xy[cloud_xy[:, 0] <= x_low + 0.025]
    if len(near_band) < 3:
        near_band = cloud_xy
    center_xy = np.median(cloud_xy, axis=0)
    rim_xy = np.array([x_low + rim_inset_m, float(np.median(near_band[:, 1]))], dtype=np.float32)
    radial = center_xy - rim_xy
    closing_angle = float(np.arctan2(radial[1], radial[0]) % np.pi) if float(np.linalg.norm(radial)) > 1e-4 else 0.0
    grasp_z = float(np.clip(z_max - 0.030, 0.018, 0.125))  # v8: deeper rim wall grip on unshifted Z
    return {
        "x": float(rim_xy[0]),
        "y": float(rim_xy[1]),
        "z": grasp_z,
        "z_fit": grasp_z,
        "closing_angle": closing_angle,
        "is_rim_grasp": 1,
        "min_width_m": float(min_width),
    }


class PersistentWorkspaceVoxelMap:
    """3D persistent volumetric occupancy & shadow-volume belief map updated online from
    noisy RGB-D observations across active sensing steps.

    Voxel states:
       0 = UNKNOWN (occluded / unverified shadow volume)
       1 = FREE (cleared by line-of-sight rays)
       2 = OCCLUDER (occupied by non-target obstacle)
       3 = TARGET (occupied by segmented target surface)
    """

    UNKNOWN = 0
    FREE = 1
    OCCLUDER = 2
    TARGET = 3

    def __init__(self, cfg: ExperimentConfig):
        self.x_min, self.x_max = cfg.ws_x_bounds
        self.y_min, self.y_max = cfg.ws_y_bounds
        self.z_min, self.z_max = cfg.ws_z_bounds
        self.nx, self.ny, self.nz = cfg.voxel_grid_shape
        self.grid = np.zeros((self.nx, self.ny, self.nz), dtype=np.int8)
        self.target_pts_history: List[Tuple[np.ndarray, float, bool]] = []

        # Precompute voxel centers (nx, ny, nz, 3)
        xs = np.linspace(self.x_min, self.x_max, self.nx, endpoint=False) + (self.x_max - self.x_min) / (2 * self.nx)
        ys = np.linspace(self.y_min, self.y_max, self.ny, endpoint=False) + (self.y_max - self.y_min) / (2 * self.ny)
        zs = np.linspace(self.z_min, self.z_max, self.nz, endpoint=False) + (self.z_max - self.z_min) / (2 * self.nz)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        self.centers = np.stack([gx, gy, gz], axis=-1).astype(np.float32)

    def reset(self) -> None:
        self.grid.fill(self.UNKNOWN)
        self.target_pts_history.clear()

    def _world_to_idx(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if len(pts) == 0:
            empty = np.zeros(0, dtype=np.int32)
            return empty, empty, empty, np.zeros(0, dtype=bool)
        ix = np.floor((pts[:, 0] - self.x_min) / (self.x_max - self.x_min) * self.nx).astype(np.int32)
        iy = np.floor((pts[:, 1] - self.y_min) / (self.y_max - self.y_min) * self.ny).astype(np.int32)
        iz = np.floor((pts[:, 2] - self.z_min) / (self.z_max - self.z_min) * self.nz).astype(np.int32)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny) & (iz >= 0) & (iz < self.nz)
        return ix[inside], iy[inside], iz[inside], inside

    def integrate_observation(
        self,
        cam_idx: int,
        depth_m: np.ndarray,
        obj_mask: np.ndarray,
        box_mask: np.ndarray,
        K: np.ndarray,
        cam2world_gl: np.ndarray,
        vis_score: float,
    ) -> None:
        """Project current noisy depth + predicted masks into the persistent 3D voxel grid
        and carve free space along camera rays up to the measured depth surface."""
        cam_eye = np.asarray(CAMERA_SPECS[cam_idx]["eye"], dtype=np.float32)
        is_overhead = bool(cam_eye[2] >= 0.50 and abs(cam_eye[1]) < 0.08)

        # 1) Mark occluder & target surface voxels
        box_pts = backproject_mask_to_world(box_mask, depth_m, K, cam2world_gl, max_points=800)
        if len(box_pts) > 0:
            ix, iy, iz, _ = self._world_to_idx(box_pts)
            self.grid[ix, iy, iz] = self.OCCLUDER

        obj_pts = backproject_mask_to_world(obj_mask, depth_m, K, cam2world_gl, max_points=800)
        if len(obj_pts) >= 4:
            # Robust depth-inlier trim (15th-85th percentile distance from median)
            med = np.median(obj_pts, axis=0)
            dists = np.linalg.norm(obj_pts - med[None, :], axis=1)
            inliers = obj_pts[dists <= max(0.08, float(np.percentile(dists, 85)))]
            if len(inliers) >= 4:
                # v7.1 tapered viewing-ray surface-to-centroid offset:
                #   - overhead cam_3 (|u_xy| <= 0.30): 0.0 mm XY shift (full top rim already centered)
                #   - steep cam_6/cam_7 (|u_xy| ~ 0.55): ~10.0 mm XY shift (avoids overshooting small cups)
                #   - side cam_0/1/2/4/5 (|u_xy| >= 0.85): 22.0 mm XY shift (centers 68 mm soup cans)
                # Preserve true surface Z in target_pts_history so 0.55 * z_max is not double-shrunk
                # below ~30 mm on 61-64 mm cups (065-a/b_cups), while still using -16 mm interior Z
                # for voxel TARGET occupancy on steep/overhead views.
                pts_centered = inliers.copy()
                ray_3d = med - cam_eye
                ray_norm = float(np.linalg.norm(ray_3d))
                if ray_norm > 1e-4:
                    u = ray_3d / ray_norm
                    horiz = float(np.linalg.norm(u[:2]))
                    xy_frac = float(np.clip((horiz - 0.30) / 0.55, 0.0, 1.0))
                    if horiz > 1e-4 and xy_frac > 0.0:
                        pts_centered[:, :2] = pts_centered[:, :2] + (0.022 * xy_frac) * (u[:2] / horiz)[None, :]
                    elev_w = float(abs(u[2]))
                else:
                    u = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                    elev_w = 1.0 if is_overhead else 0.0
                self.target_pts_history.append((pts_centered, float(vis_score), elev_w))
                vox_pts = pts_centered.copy()
                if u[2] < -0.7:
                    vox_pts[:, 2] = np.maximum(0.015, vox_pts[:, 2] + 0.016 * float(u[2]))
                ix, iy, iz, _ = self._world_to_idx(vox_pts)
                self.grid[ix, iy, iz] = self.TARGET

        # 2) Ray-carve FREE voxels: project all voxel centers into the current camera frame
        #    and mark any voxel strictly closer than measured depth (minus 2 cm margin) as FREE.
        world2cam = np.linalg.inv(cam2world_gl).astype(np.float32)
        flat_c = self.centers.reshape(-1, 3)
        ones = np.ones((len(flat_c), 1), dtype=np.float32)
        pts_cam = (np.hstack([flat_c, ones]) @ world2cam.T)[:, :3]
        # Convert OpenGL camera frame (-z forward, +y up) to OpenCV (+z forward, +y down)
        z_cv = -pts_cam[:, 2]
        x_cv = pts_cam[:, 0]
        y_cv = -pts_cam[:, 1]

        in_front = z_cv > 0.08
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        h_img, w_img = depth_m.shape
        u = np.round(fx * x_cv / np.maximum(z_cv, 1e-4) + cx).astype(np.int32)
        v = np.round(fy * y_cv / np.maximum(z_cv, 1e-4) + cy).astype(np.int32)
        in_img = in_front & (u >= 0) & (u < w_img) & (v >= 0) & (v < h_img)

        if np.any(in_img):
            meas_d = depth_m[v[in_img], u[in_img]]
            # Voxel is cleared if strictly in front of measured depth by > 2.2 cm
            free_mask_sub = np.isfinite(meas_d) & (z_cv[in_img] < (meas_d - 0.022))
            free_flat_idx = np.where(in_img)[0][free_mask_sub]
            flat_grid = self.grid.reshape(-1)
            # Only overwrite UNKNOWN voxels (never erase confirmed OCCLUDER/TARGET)
            upd = free_flat_idx[flat_grid[free_flat_idx] == self.UNKNOWN]
            flat_grid[upd] = self.FREE

    def compute_physics_ray_prior(self, n_ray_steps: int = 18) -> np.ndarray:
        """Compute a 16-D physics-informed prior vector across all 8 candidate viewpoints:
          - [0:8]  ray_vis_prior[c]: fraction of unoccluded rays from camera c to the
                   estimated target voxels (or tabletop search band if target not yet seen).
          - [8:16] shadow_gain_prior[c]: fraction of currently UNKNOWN (unexplored shadow)
                   tabletop voxels visible along unoccluded rays from camera c.

        This serves BOTH as:
          (a) the physics-informed geometric input to PI-CLAW, and
          (b) the standalone real 3D volumetric NBV baseline (D_GeomRayNBV).
        """
        n_views = len(CAMERA_SPECS)
        ray_vis = np.zeros(n_views, dtype=np.float32)
        shadow_gain = np.zeros(n_views, dtype=np.float32)

        # Tabletop height band (z in [0.02, 0.14] m) where objects sit
        z_band = slice(1, min(self.nz, 8))
        unknown_mask = (self.grid[:, :, z_band] == self.UNKNOWN)
        unknown_pts = self.centers[:, :, z_band, :][unknown_mask]
        if len(unknown_pts) > 96:
            idx_sub = np.linspace(0, len(unknown_pts) - 1, 96).astype(np.int32)
            unknown_pts = unknown_pts[idx_sub]

        target_mask = (self.grid == self.TARGET)
        has_target = bool(np.any(target_mask))
        if has_target:
            target_pts = self.centers[target_mask]
            if len(target_pts) > 48:
                idx_sub = np.linspace(0, len(target_pts) - 1, 48).astype(np.int32)
                target_pts = target_pts[idx_sub]
        else:
            target_pts = unknown_pts

        t_steps = np.linspace(0.08, 0.92, n_ray_steps, dtype=np.float32)[None, :, None]  # (1, S, 1)

        def _unoccluded_fraction(eye: np.ndarray, pts: np.ndarray) -> float:
            if len(pts) == 0:
                return 0.0
            # Ray samples: (M, S, 3)
            samples = eye[None, None, :] + t_steps * (pts[:, None, :] - eye[None, None, :])
            sx = np.floor((samples[..., 0] - self.x_min) / (self.x_max - self.x_min) * self.nx).astype(np.int32)
            sy = np.floor((samples[..., 1] - self.y_min) / (self.y_max - self.y_min) * self.ny).astype(np.int32)
            sz = np.floor((samples[..., 2] - self.z_min) / (self.z_max - self.z_min) * self.nz).astype(np.int32)
            inside = (sx >= 0) & (sx < self.nx) & (sy >= 0) & (sy < self.ny) & (sz >= 0) & (sz < self.nz)
            occ_hits = np.zeros(samples.shape[:2], dtype=bool)
            if np.any(inside):
                occ_hits[inside] = (self.grid[sx[inside], sy[inside], sz[inside]] == self.OCCLUDER)
            ray_clear = ~np.any(occ_hits, axis=1)
            return float(np.mean(ray_clear))

        unknown_ratio = float(np.mean(unknown_mask))
        for c, spec in enumerate(CAMERA_SPECS):
            eye = np.asarray(spec["eye"], dtype=np.float32)
            clear_t = _unoccluded_fraction(eye, target_pts)
            clear_u = _unoccluded_fraction(eye, unknown_pts)
            # Distance weighting (closer viewpoints yield higher visual resolution)
            ref_pt = np.mean(target_pts, axis=0) if len(target_pts) > 0 else np.array([0.0, 0.0, 0.06], dtype=np.float32)
            dist = float(np.linalg.norm(ref_pt - eye))
            dist_factor = float(np.clip(0.55 / max(dist, 0.35), 0.55, 1.0))
            ray_vis[c] = clear_t * dist_factor
            shadow_gain[c] = clear_u * unknown_ratio

        return np.concatenate([ray_vis, shadow_gain], axis=0).astype(np.float32)

    def synthesize_adaptive_3d_grasp(self) -> Optional[Dict[str, float]]:
        """Geometry-aware multi-view 3D point-cloud grasp synthesis.
        Fixes the v4.1 hardcoded grasp_z <= 0.058 failure on tall unseen objects (e.g., mustard bottle)
        by fusing all multi-view target 3D points, estimating object top/base height & XY center,
        and placing the grasp at an adaptive fraction of object height."""
        if not self.target_pts_history:
            return None

        # v8 overhead-priority multi-view fusion: clean overhead views (elev_w >= 0.85, v_obs >= 0.25)
        # own the XY centroid so occluded front slivers (cam_0) do not drag overhead grasps off-center.
        all_pts = []
        xy_list, w_list = [], []
        oh_xy_list, oh_w_list = [], []
        z_top_candidates = []

        for pts, v_obs, elev_meta in self.target_pts_history:
            if len(pts) < 4:
                continue
            all_pts.append(pts)
            med_xy = np.median(pts[:, :2], axis=0)
            elev_w = (1.0 if elev_meta else 0.0) if isinstance(elev_meta, bool) else float(np.clip(elev_meta, 0.0, 1.0))
            v_f = max(float(v_obs), 1e-3)
            xy_list.append(med_xy)
            w_list.append(v_f * (1.0 + 0.5 * elev_w))
            if elev_w >= 0.85 and float(v_obs) >= 0.25:
                oh_xy_list.append(med_xy)
                oh_w_list.append(v_f)
            z_top_candidates.append(float(np.percentile(pts[:, 2], 90)))

        if not all_pts:
            return None

        cloud = np.concatenate(all_pts, axis=0)
        z_max = float(np.percentile(cloud[:, 2], 92))
        z_min = max(0.0, float(np.percentile(cloud[:, 2], 8)))
        est_height = max(0.025, z_max - min(z_min, 0.015))

        if oh_xy_list:
            w = np.asarray(oh_w_list, dtype=np.float32)
            xy = np.sum(np.stack(oh_xy_list, axis=0) * w[:, None], axis=0) / max(float(w.sum()), 1e-6)
        else:
            w = np.asarray(w_list, dtype=np.float32)
            xy = np.sum(np.stack(xy_list, axis=0) * w[:, None], axis=0) / max(float(w.sum()), 1e-6)

        # v7 lower clamp (0.018 m) so short cans (~3.3 cm tuna can) are gripped at mid-body, not rim
        grasp_z = float(np.clip(0.55 * z_max, 0.018, 0.125))
        pre_grasp_z = float(max(0.32, z_max + 0.15))

        # v7.1 rim-grasp fallback for wide hollow objects (e.g., 024_bowl > 7.8 cm across all axes)
        rim = compute_rim_grasp_if_too_wide(cloud[:, :2], z_max)
        if rim is not None:
            return {
                "x": rim["x"],
                "y": rim["y"],
                "z": rim["z"],
                "z_fit": rim["z_fit"],
                "closing_angle": rim["closing_angle"],
                "is_rim_grasp": 1,
                "z_max": z_max,
                "est_height": est_height,
                "pre_grasp_z": pre_grasp_z,
                "n_points": int(len(cloud)),
            }

        return {
            "x": float(xy[0]),
            "y": float(xy[1]),
            "z": grasp_z,
            # The fingers reach about 45 mm below the palm, so a lower grasp pushes the palm onto the object
            "z_fit": float(np.clip(max(grasp_z, z_max - 0.045), 0.018, 0.180)),
            "closing_angle": narrow_closing_angle(cloud[:, :2]),
            "is_rim_grasp": 0,
            "z_max": z_max,
            "est_height": est_height,
            "pre_grasp_z": pre_grasp_z,
            "n_points": int(len(cloud)),
        }
