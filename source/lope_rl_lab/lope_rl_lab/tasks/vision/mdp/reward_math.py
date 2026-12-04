"""Pure-PyTorch math helpers for Lope Vision v2 rewards & grounded climb curriculum (zero simulator imports)."""
from __future__ import annotations

import torch

from lope_rl_lab.assets.lope_cfg import FOOT_SPHERE_RADIUS_M
from lope_rl_lab.tasks.vision.config import (
    VISION_CLIMB_DECK_MARGIN_M,
    VISION_CLIMB_MIN_DECK_Z_M,
    VISION_CLIMB_MIN_FEET_CONTACT,
    VISION_CLIMB_SUMMIT_CLEARANCE_M,
    VISION_FOOT_IMPACT_SCALE_N,
    VISION_TROT_GAIT_SYNC_MAX_ERR_S,
)


def compute_grounded_z_gain(
    root_z: torch.Tensor,
    origin_z: torch.Tensor,
    belly_median_z: torch.Tensor,
    feet_in_contact: torch.Tensor,
    foot_z_w: torch.Tensor,
    *,
    foot_radius_m: float = FOOT_SPHERE_RADIUS_M,
    min_deck_z_m: float = VISION_CLIMB_MIN_DECK_Z_M,
    clearance_m: float = VISION_CLIMB_SUMMIT_CLEARANCE_M,
    min_feet_contact: int = VISION_CLIMB_MIN_FEET_CONTACT,
) -> torch.Tensor:
    """Return grounded platform elevation gain (m) ONLY when torso, >=1 front & >=1 rear contacting feet, and all 4 feet clear onto deck.

    Blocks both mid-air pit pogo-jumps AND front-paw-only edge straddling (rear legs still in pit).
    """
    deck_gain = torch.clamp(belly_median_z - origin_z, min=0.0)
    foot_elev = (foot_z_w - float(foot_radius_m)) - origin_z.unsqueeze(1)
    contact_thresh = torch.clamp(deck_gain - 0.10, min=0.04)
    all_feet_thresh = torch.clamp(deck_gain - 0.14, min=0.03)
    on_deck_contact = feet_in_contact & (foot_elev >= contact_thresh.unsqueeze(1))
    front_on_deck = on_deck_contact[:, :2].any(dim=1)
    rear_on_deck = on_deck_contact[:, 2:].any(dim=1)
    all_feet_up = (foot_elev >= all_feet_thresh.unsqueeze(1)).all(dim=1)
    grounded = (
        front_on_deck
        & rear_on_deck
        & all_feet_up
        & (deck_gain >= float(min_deck_z_m))
        & (root_z >= belly_median_z + float(clearance_m))
    )
    return torch.where(grounded, deck_gain, torch.zeros_like(deck_gain))


def compute_grounded_summit_flags(
    root_z: torch.Tensor,
    origin_z: torch.Tensor,
    belly_median_z: torch.Tensor,
    target_h: torch.Tensor,
    feet_in_contact: torch.Tensor,
    foot_z_w: torch.Tensor,
    upright: torch.Tensor,
    *,
    foot_radius_m: float = FOOT_SPHERE_RADIUS_M,
    deck_margin_m: float = VISION_CLIMB_DECK_MARGIN_M,
    min_deck_z_m: float = VISION_CLIMB_MIN_DECK_Z_M,
    clearance_m: float = VISION_CLIMB_SUMMIT_CLEARANCE_M,
    min_feet_contact: int = VISION_CLIMB_MIN_FEET_CONTACT,
    min_upright: float = 0.80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(on_climb, belly_on_deck, standing_on_deck, summit_now)`` requiring full 4-leg grounded deck climb."""
    on_climb = target_h > 0.05
    deck_thresh = torch.maximum(target_h - float(deck_margin_m), torch.full_like(target_h, float(min_deck_z_m)))
    all_feet_thresh = torch.maximum(deck_thresh - 0.04, torch.full_like(target_h, 0.03))
    belly_on_deck = (belly_median_z - origin_z) >= deck_thresh
    foot_elev = (foot_z_w - float(foot_radius_m)) - origin_z.unsqueeze(1)
    on_deck_contact = feet_in_contact & (foot_elev >= deck_thresh.unsqueeze(1))
    front_on_deck = on_deck_contact[:, :2].any(dim=1)
    rear_on_deck = on_deck_contact[:, 2:].any(dim=1)
    all_feet_up = (foot_elev >= all_feet_thresh.unsqueeze(1)).all(dim=1)
    standing_on_deck = (
        belly_on_deck
        & (root_z >= origin_z + target_h + float(clearance_m))
        & front_on_deck
        & rear_on_deck
        & all_feet_up
    )
    summit_now = on_climb & standing_on_deck & (upright >= float(min_upright))
    return on_climb, belly_on_deck, standing_on_deck, summit_now


def compute_vision_trot_gait_sync(
    current_air_time: torch.Tensor,
    current_contact_time: torch.Tensor,
    cmd_speed: torch.Tensor,
    upright_scale: torch.Tensor,
    active_scale: torch.Tensor,
    std: float | torch.Tensor,
    *,
    max_err_s: float = VISION_TROT_GAIT_SYNC_MAX_ERR_S,
    min_cmd_mps: float = 0.15,
) -> torch.Tensor:
    """Multiplicative Spot-style diagonal trot phase reward (FR/RL & FL/RR synced, adjacent pairs strictly anti-phase).

    Unlike additive ``0.5 * (sync + async)``, the product ``sync * async`` crushes 4-foot pronking/rabbit-hopping
    to ``< 0.01`` while rewarding clean diagonal trotting near ``1.0``. Strictly sagittal-mirror invariant.
    """
    max_err_sq = float(max_err_s) ** 2
    std_t = std if isinstance(std, torch.Tensor) else float(std)

    def _sync(a: int, b: int) -> torch.Tensor:
        se_a = torch.clamp(torch.square(current_air_time[:, a] - current_air_time[:, b]), max=max_err_sq)
        se_c = torch.clamp(torch.square(current_contact_time[:, a] - current_contact_time[:, b]), max=max_err_sq)
        return torch.exp(-(se_a + se_c) / std_t)

    def _async(a: int, b: int) -> torch.Tensor:
        se_0 = torch.clamp(torch.square(current_air_time[:, a] - current_contact_time[:, b]), max=max_err_sq)
        se_1 = torch.clamp(torch.square(current_contact_time[:, a] - current_air_time[:, b]), max=max_err_sq)
        return torch.exp(-(se_0 + se_1) / std_t)

    sync_r = _sync(0, 3) * _sync(1, 2)
    async_r = _async(0, 1) * _async(2, 3) * _async(0, 2) * _async(1, 3)
    rew = sync_r * async_r * upright_scale * active_scale
    moving = cmd_speed > float(min_cmd_mps)
    return torch.where(moving, rew, torch.zeros_like(rew))


def compute_vision_airborne_hop(
    foot_forces_norm: torch.Tensor,
    active_scale: torch.Tensor,
    cmd_speed: torch.Tensor,
    *,
    contact_threshold_n: float = 5.0,
    flight0_weight: float = 1.0,
    both_front_weight: float = 0.5,
    both_rear_weight: float = 0.3,
    min_cmd_mps: float = 0.10,
    flight0_only_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Penalize 4-foot airborne pronking and double-leg front/rear bounding (0.0 on clean diagonal trot).

    ``flight0`` is penalized even at zero velocity command (kills in-place pogo jumps); paired front/rear
    lift penalties apply while moving (or whenever airborne). Strictly sagittal-mirror invariant.
    """
    on_ground = foot_forces_norm > float(contact_threshold_n)
    dtype = foot_forces_norm.dtype
    flight0 = (~on_ground.any(dim=1)).to(dtype)
    both_front_air = ((~on_ground[:, 0]) & (~on_ground[:, 1])).to(dtype)
    both_rear_air = ((~on_ground[:, 2]) & (~on_ground[:, 3])).to(dtype)

    moving = (cmd_speed > float(min_cmd_mps)).to(dtype)
    pair_gate = torch.maximum(moving, flight0)
    full_pen = float(flight0_weight) * flight0 + pair_gate * (
        float(both_front_weight) * both_front_air + float(both_rear_weight) * both_rear_air
    )
    if flight0_only_mask is not None:
        pen = torch.where(flight0_only_mask, float(flight0_weight) * flight0, full_pen)
    else:
        pen = full_pen
    return pen * active_scale


def compute_vision_pair_mean_posture_l2(tc_pair_dev: torch.Tensor) -> torch.Tensor:
    """Stride-amplitude-invariant pair-mean posture lock (0.0 on any anti-phase diagonal trot; crushes bounding).

    ``tc_pair_dev`` column order must be:
    ``[fr_thigh, fl_thigh, rr_thigh, rl_thigh, fr_calf, fl_calf, rr_calf, rl_calf]``.
    """
    m_ft = 0.5 * (tc_pair_dev[:, 0] - tc_pair_dev[:, 1])
    m_rt = 0.5 * (tc_pair_dev[:, 2] - tc_pair_dev[:, 3])
    m_fc = 0.5 * (tc_pair_dev[:, 4] - tc_pair_dev[:, 5])
    m_rc = 0.5 * (tc_pair_dev[:, 6] - tc_pair_dev[:, 7])
    return (
        torch.square(m_ft - m_rt)
        + torch.square(m_fc - m_rc)
        + 0.5 * (torch.square(m_ft) + torch.square(m_rt))
    )


def compute_vision_foot_impact_l2(
    foot_forces_norm: torch.Tensor,
    threshold_n: float | torch.Tensor,
    *,
    scale_n: float = VISION_FOOT_IMPACT_SCALE_N,
) -> torch.Tensor:
    """Quadratic excess foot-impact penalty above soft-landing threshold (eliminates heavy bounding stomps)."""
    thresh = threshold_n.unsqueeze(-1) if isinstance(threshold_n, torch.Tensor) else float(threshold_n)
    excess = torch.clamp((foot_forces_norm - thresh) / float(scale_n), min=0.0)
    return torch.sum(torch.square(excess), dim=1)


__all__ = [
    "compute_grounded_summit_flags",
    "compute_grounded_z_gain",
    "compute_vision_airborne_hop",
    "compute_vision_foot_impact_l2",
    "compute_vision_pair_mean_posture_l2",
    "compute_vision_trot_gait_sync",
]
