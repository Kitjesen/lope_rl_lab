"""Pure-PyTorch depth noise/faults, spatial heightmap weighting, and foot-clearance helpers (no simulator import)."""
from __future__ import annotations

import torch

from lope_rl_lab.assets.lope_cfg import FOOT_SPHERE_RADIUS_M
from lope_rl_lab.tasks.vision.config import (
    VISION_DEPTH_BLACKOUT_PROB,
    VISION_DEPTH_DROPOUT_PROB,
    VISION_DEPTH_FREEZE_PROB,
    VISION_DEPTH_HOLE_COUNT,
    VISION_DEPTH_HOLE_MAX_PX,
    VISION_DEPTH_MAX_M,
    VISION_DEPTH_MIN_M,
    VISION_DEPTH_NOISE_BASE_M,
    VISION_DEPTH_NOISE_QUAD_M,
    VISION_FOOT_CLEARANCE_CLAMP,
    VISION_HEIGHT_CLAMP,
    VISION_HMAP_NEAR_WEIGHT,
    VISION_HMAP_NEAR_X_RANGE_M,
    VISION_HMAP_NEAR_Y_ABS_M,
)


def clamp_vision_height_scan(raw_scan: torch.Tensor) -> torch.Tensor:
    """Clamp forward height scan ``root_z - hit_z - 0.50`` to ``[-1.5, 1.5]`` (resolves walls AND chasms)."""
    lo, hi = VISION_HEIGHT_CLAMP
    return torch.nan_to_num(raw_scan, nan=hi, posinf=hi, neginf=lo).clamp(lo, hi)


def compute_height_scan_ray_weights(
    ray_xy: torch.Tensor,
    *,
    near_x_range: tuple[float, float] = VISION_HMAP_NEAR_X_RANGE_M,
    near_y_abs: float = VISION_HMAP_NEAR_Y_ABS_M,
    near_weight: float = VISION_HMAP_NEAR_WEIGHT,
) -> torch.Tensor:
    """Return normalized ``(M,)`` spatial MSE weights emphasizing the near-foothold / camera blind zone."""
    x = ray_xy[:, 0]
    y = ray_xy[:, 1]
    near = (
        (x >= float(near_x_range[0]) - 1.0e-5)
        & (x <= float(near_x_range[1]) + 1.0e-5)
        & (y.abs() <= float(near_y_abs) + 1.0e-5)
    )
    w = torch.where(near, torch.full_like(x, float(near_weight)), torch.ones_like(x))
    return w / w.mean().clamp(min=1.0e-6)


def compute_foot_clearance_from_height_scan(
    foot_pos_w: torch.Tensor,
    root_pos_w: torch.Tensor,
    heading_w: torch.Tensor,
    ray_xy_base: torch.Tensor,
    ray_hits_z: torch.Tensor,
    *,
    foot_radius_m: float = FOOT_SPHERE_RADIUS_M,
    clamp_range: tuple[float, float] = VISION_FOOT_CLEARANCE_CLAMP,
) -> torch.Tensor:
    """Estimate per-foot ground clearance ``(N, 4)`` via nearest yaw-aligned height_scanner ray (zero extra raycasts)."""
    n, num_feet, _ = foot_pos_w.shape
    dx_w = foot_pos_w[..., 0] - root_pos_w[:, None, 0]
    dy_w = foot_pos_w[..., 1] - root_pos_w[:, None, 1]
    cy = torch.cos(heading_w).unsqueeze(1)
    sy = torch.sin(heading_w).unsqueeze(1)
    fx_b = cy * dx_w + sy * dy_w
    fy_b = -sy * dx_w + cy * dy_w

    foot_xy_b = torch.stack((fx_b, fy_b), dim=-1).reshape(n * num_feet, 2)
    ray_xy = ray_xy_base.to(device=foot_xy_b.device, dtype=foot_xy_b.dtype)
    nearest_idx = torch.cdist(foot_xy_b, ray_xy, p=2.0).argmin(dim=-1).view(n, num_feet)

    fallback_z = (root_pos_w[:, 2:3] - 1.5).expand_as(ray_hits_z)
    clean_hits_z = torch.where(torch.isfinite(ray_hits_z), ray_hits_z, fallback_z)
    ground_z = torch.gather(clean_hits_z, dim=1, index=nearest_idx)
    clearance = foot_pos_w[..., 2] - float(foot_radius_m) - ground_z
    return clearance.clamp(float(clamp_range[0]), float(clamp_range[1]))


def normalize_depth_meters(
    depth_m: torch.Tensor,
    min_depth_m: float = VISION_DEPTH_MIN_M,
    max_depth_m: float = VISION_DEPTH_MAX_M,
) -> torch.Tensor:
    """Clip pinhole depth in meters to ``[min_depth_m, max_depth_m]`` and map linearly to ``[-0.5, +0.5]``."""
    clean = torch.nan_to_num(depth_m, nan=max_depth_m, posinf=max_depth_m, neginf=min_depth_m)
    clipped = clean.clamp(min=float(min_depth_m), max=float(max_depth_m))
    span = max(1.0e-6, float(max_depth_m) - float(min_depth_m))
    return (clipped - float(min_depth_m)) / span - 0.5


def corrupt_depth_meters(
    depth_m: torch.Tensor,
    *,
    noise_base_m: float = VISION_DEPTH_NOISE_BASE_M,
    noise_quad_m: float = VISION_DEPTH_NOISE_QUAD_M,
    dropout_prob: float = VISION_DEPTH_DROPOUT_PROB,
    hole_count: int = VISION_DEPTH_HOLE_COUNT,
    hole_max_px: int = VISION_DEPTH_HOLE_MAX_PX,
    min_depth_m: float = VISION_DEPTH_MIN_M,
    max_depth_m: float = VISION_DEPTH_MAX_M,
) -> torch.Tensor:
    """Apply realistic RealSense D435i stereo depth noise, random pixel dropouts, and small occlusion patches."""
    d = torch.nan_to_num(depth_m, nan=max_depth_m, posinf=max_depth_m, neginf=min_depth_m).clamp(
        min_depth_m, max_depth_m
    )
    if noise_base_m > 0.0 or noise_quad_m > 0.0:
        sigma = float(noise_base_m) + float(noise_quad_m) * (d * d)
        d = d + torch.randn_like(d) * sigma
    if dropout_prob > 0.0:
        drop_mask = torch.rand_like(d) < float(dropout_prob)
        d = torch.where(drop_mask, torch.full_like(d, max_depth_m), d)
    if hole_count > 0 and hole_max_px > 0 and d.ndim == 4:
        n, _, h, w = d.shape
        out = d.clone()
        for _ in range(int(hole_count)):
            apply_env = torch.rand(n, device=d.device) < 0.35
            if not bool(apply_env.any()):
                continue
            ph = int(torch.randint(1, int(hole_max_px) + 1, (1,)).item())
            pw = int(torch.randint(1, int(hole_max_px) + 1, (1,)).item())
            y0 = int(torch.randint(0, max(1, h - ph + 1), (1,)).item())
            x0 = int(torch.randint(0, max(1, w - pw + 1), (1,)).item())
            fill_val = float(max_depth_m) if bool(torch.rand(1).item() < 0.7) else float(min_depth_m)
            out[apply_env, :, y0 : y0 + ph, x0 : x0 + pw] = fill_val
        d = out
    return d.clamp(min_depth_m, max_depth_m)


def apply_depth_frame_faults(
    norm: torch.Tensor,
    prev_norm: torch.Tensor,
    fresh_mask: torch.Tensor,
    *,
    freeze_prob: float = VISION_DEPTH_FREEZE_PROB,
    blackout_prob: float = VISION_DEPTH_BLACKOUT_PROB,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply D435i USB-drop whole-frame freeze (repeat prev) and whole-frame max-range blackout (+0.5)."""
    n = norm.shape[0]
    eligible = ~fresh_mask.bool()
    out = norm.clone()
    updated_prev = norm.clone()

    freeze_mask = torch.zeros(n, dtype=torch.bool, device=norm.device)
    if freeze_prob > 0.0 and bool(eligible.any()):
        freeze_mask = (torch.rand(n, device=norm.device) < float(freeze_prob)) & eligible
        if bool(freeze_mask.any()):
            out[freeze_mask] = prev_norm[freeze_mask]
            updated_prev[freeze_mask] = prev_norm[freeze_mask]

    if blackout_prob > 0.0 and bool(eligible.any()):
        blackout_mask = (torch.rand(n, device=norm.device) < float(blackout_prob)) & eligible & (~freeze_mask)
        if bool(blackout_mask.any()):
            out[blackout_mask] = 0.5  # normalized max depth

    return out, updated_prev


__all__ = [
    "apply_depth_frame_faults",
    "clamp_vision_height_scan",
    "compute_foot_clearance_from_height_scan",
    "compute_height_scan_ray_weights",
    "corrupt_depth_meters",
    "normalize_depth_meters",
]
