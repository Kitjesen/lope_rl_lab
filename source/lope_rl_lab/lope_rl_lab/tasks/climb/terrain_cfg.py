"""Exact watertight high-platform curriculum meshes (10 cm -> 70 cm) + GB stairs for Lope."""
from __future__ import annotations

import copy

import numpy as np
import trimesh
import isaaclab.terrains as terrain_gen
from go2_rl_lab.tasks.mixed.terrain import MESH_BASE_THICKNESS
from go2_rl_lab.tasks.mixed.terrain_mesh import MIXED_MESH_TERRAIN_CFG
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass

from lope_rl_lab.tasks.climb.config import CLIMB_HEIGHT_RANGE_M, CLIMB_TERRAIN
from lope_rl_lab.tasks.locomotion.config import TERRAIN as LOCO_TERRAIN
from lope_rl_lab.tasks.locomotion.terrain_cfg import (
    LopeMixedMeshTerrainGenerator,
    LopeTerrainImporterCfg,
)


def climb_level_height_m(
    level_idx: int,
    num_rows: int = CLIMB_TERRAIN["num_rows"],
    height_range: tuple[float, float] = CLIMB_HEIGHT_RANGE_M,
) -> float:
    """Return exact wall height (m) for curriculum row ``level_idx`` in ``0..num_rows-1``."""
    clamped = min(max(int(level_idx), 0), max(1, int(num_rows)) - 1)
    frac = clamped / float(max(1, int(num_rows) - 1))
    return float(height_range[0]) + frac * (float(height_range[1]) - float(height_range[0]))


def difficulty_to_row_index(difficulty: float, num_rows: int = CLIMB_TERRAIN["num_rows"]) -> int:
    """Map Isaac Lab's row difficulty in [0, 1] deterministically onto row index ``0..num_rows-1``."""
    return min(max(int(float(difficulty) * int(num_rows) + 1.0e-9), 0), max(1, int(num_rows)) - 1)


def build_box_ring_up_mesh(
    size: tuple[float, float],
    platform_width: float,
    wall_height: float,
    *,
    base_thickness: float = MESH_BASE_THICKNESS,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Build a watertight 4-sided raised platform ring of exact height ``wall_height`` around a z=0 pit."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    h = float(wall_height)
    if h <= 0.0:
        raise ValueError(f"wall_height must be positive, got {h}")
    if pw <= 0.5 or pw >= min(sx, sy) - 1.5:
        raise ValueError(f"platform_width={pw} leaves insufficient landing deck on {sx}x{sy} tile")

    bottom_z = -float(base_thickness)
    tol = 1.0e-9
    boxes: list[trimesh.Trimesh] = []

    def add_box(x0: float, x1: float, y0: float, y1: float, top_z: float) -> None:
        if x1 - x0 <= tol or y1 - y0 <= tol:
            return
        extents = (x1 - x0, y1 - y0, top_z - bottom_z)
        center = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (top_z + bottom_z))
        boxes.append(
            trimesh.creation.box(
                extents=extents,
                transform=trimesh.transformations.translation_matrix(center),
            )
        )

    cx0 = 0.5 * (sx - pw)
    cx1 = 0.5 * (sx + pw)
    cy0 = 0.5 * (sy - pw)
    cy1 = 0.5 * (sy + pw)

    # Central flat spawn floor at z = 0.0
    add_box(cx0, cx1, cy0, cy1, 0.0)
    # 4-sided raised high platform deck at z = +h
    add_box(0.0, sx, 0.0, cy0, h)
    add_box(0.0, sx, cy1, sy, h)
    add_box(0.0, cx0, cy0, cy1, h)
    add_box(cx1, sx, cy0, cy1, h)

    mesh = trimesh.util.concatenate(boxes)
    origin = np.array((0.5 * sx, 0.5 * sy, 0.0), dtype=np.float64)
    return mesh, origin


def build_stepped_high_platform_mesh(
    size: tuple[float, float],
    platform_width: float,
    total_height: float,
    mid_tread_width: float = 0.70,
    *,
    base_thickness: float = MESH_BASE_THICKNESS,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Build a watertight 2-stage concentric high platform (0 -> 0.5*H -> H) for multi-push climbing."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    h = float(total_height)
    mw = float(mid_tread_width)
    if h <= 0.0 or mw <= 0.2:
        raise ValueError(f"Invalid stepped platform dimensions: total_height={h}, mid_tread_width={mw}")
    if pw + 2.0 * mw >= min(sx, sy) - 1.2:
        raise ValueError(f"platform_width={pw} + 2*mid_tread_width={2*mw} too wide for {sx}x{sy} tile")

    bottom_z = -float(base_thickness)
    tol = 1.0e-9
    boxes: list[trimesh.Trimesh] = []

    def add_box(x0: float, x1: float, y0: float, y1: float, top_z: float) -> None:
        if x1 - x0 <= tol or y1 - y0 <= tol:
            return
        extents = (x1 - x0, y1 - y0, top_z - bottom_z)
        center = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (top_z + bottom_z))
        boxes.append(
            trimesh.creation.box(
                extents=extents,
                transform=trimesh.transformations.translation_matrix(center),
            )
        )

    def add_ring(ox0, ox1, oy0, oy1, ix0, ix1, iy0, iy1, top_z):
        add_box(ox0, ox1, oy0, iy0, top_z)
        add_box(ox0, ox1, iy1, oy1, top_z)
        add_box(ox0, ix0, iy0, iy1, top_z)
        add_box(ix1, ox1, iy0, iy1, top_z)

    cx0 = 0.5 * (sx - pw)
    cx1 = 0.5 * (sx + pw)
    cy0 = 0.5 * (sy - pw)
    cy1 = 0.5 * (sy + pw)

    mx0 = cx0 - mw
    mx1 = cx1 + mw
    my0 = cy0 - mw
    my1 = cy1 + mw

    # Center spawn floor at z = 0.0
    add_box(cx0, cx1, cy0, cy1, 0.0)
    # Mid shelf at z = 0.5 * h
    add_ring(mx0, mx1, my0, my1, cx0, cx1, cy0, cy1, 0.5 * h)
    # Outer high deck at z = h
    add_ring(0.0, sx, 0.0, sy, mx0, mx1, my0, my1, h)

    mesh = trimesh.util.concatenate(boxes)
    origin = np.array((0.5 * sx, 0.5 * sy, 0.0), dtype=np.float64)
    return mesh, origin


def _dispatch_in_generator(difficulty: float, cfg: SubTerrainBaseCfg):
    raise RuntimeError("Use LopeClimbTerrainGenerator to instantiate climb sub-terrains.")


@configclass
class BoxRingUpTerrainCfg(SubTerrainBaseCfg):
    """4-sided single-wall high platform surrounding a flat spawn arena."""

    function = _dispatch_in_generator
    height_range: tuple[float, float] = CLIMB_HEIGHT_RANGE_M
    platform_width_range: tuple[float, float] = CLIMB_TERRAIN["platform_width_range"]
    num_rows: int = CLIMB_TERRAIN["num_rows"]


@configclass
class SteppedHighPlatformTerrainCfg(SubTerrainBaseCfg):
    """2-stage concentric stepped high platform (0 -> 0.5*H -> H)."""

    function = _dispatch_in_generator
    height_range: tuple[float, float] = CLIMB_HEIGHT_RANGE_M
    platform_width_range: tuple[float, float] = CLIMB_TERRAIN["platform_width_range"]
    mid_tread_width: float = CLIMB_TERRAIN["mid_tread_width"]
    num_rows: int = CLIMB_TERRAIN["num_rows"]


class LopeClimbTerrainGenerator(LopeMixedMeshTerrainGenerator):
    """Mixed mesh generator for Lope's 10 cm -> 70 cm high-platform + GB stairs curriculum."""

    def _get_terrain_mesh(self, difficulty: float, cfg: SubTerrainBaseCfg):
        work_cfg = copy.deepcopy(cfg)
        if isinstance(work_cfg, BoxRingUpTerrainCfg):
            row_idx = difficulty_to_row_index(difficulty, work_cfg.num_rows)
            h = climb_level_height_m(row_idx, work_cfg.num_rows, work_cfg.height_range)
            lo, hi = work_cfg.platform_width_range
            pw = float(self.np_rng.uniform(float(lo), float(hi))) if hi > lo else float(lo)
            mesh, origin = build_box_ring_up_mesh(
                size=tuple(float(v) for v in work_cfg.size),
                platform_width=pw,
                wall_height=h,
            )
            transform = np.eye(4)
            transform[:2, 3] = -work_cfg.size[0] * 0.5, -work_cfg.size[1] * 0.5
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        if isinstance(work_cfg, SteppedHighPlatformTerrainCfg):
            row_idx = difficulty_to_row_index(difficulty, work_cfg.num_rows)
            h = climb_level_height_m(row_idx, work_cfg.num_rows, work_cfg.height_range)
            lo, hi = work_cfg.platform_width_range
            pw = float(self.np_rng.uniform(float(lo), float(hi))) if hi > lo else float(lo)
            mesh, origin = build_stepped_high_platform_mesh(
                size=tuple(float(v) for v in work_cfg.size),
                platform_width=pw,
                total_height=h,
                mid_tread_width=float(work_cfg.mid_tread_width),
            )
            transform = np.eye(4)
            transform[:2, 3] = -work_cfg.size[0] * 0.5, -work_cfg.size[1] * 0.5
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        return super()._get_terrain_mesh(difficulty, work_cfg)


def climb_terrain_cfg() -> TerrainGeneratorCfg:
    """Build the 25-row (10 cm -> 70 cm, 2.5 cm/step) watertight high-platform + stairs up/down + flat generator."""
    stairs_up = copy.deepcopy(MIXED_MESH_TERRAIN_CFG.sub_terrains["stairs_up"])
    stairs_down = copy.deepcopy(MIXED_MESH_TERRAIN_CFG.sub_terrains["stairs_down"])
    for st, prop_key in ((stairs_up, "stairs_up_proportion"), (stairs_down, "stairs_down_proportion")):
        st.proportion = CLIMB_TERRAIN[prop_key]
        st.step_height_range = LOCO_TERRAIN["stair_step_height_range"]
        st.step_width = LOCO_TERRAIN["stair_step_width"]
        st.step_width_range = LOCO_TERRAIN["stair_step_width_range"]
        if hasattr(st, "convert_to_heightfield"):
            st.convert_to_heightfield = False

    return TerrainGeneratorCfg(
        class_type=LopeClimbTerrainGenerator,
        size=CLIMB_TERRAIN["size"],
        border_width=CLIMB_TERRAIN["border_width"],
        num_rows=CLIMB_TERRAIN["num_rows"],
        num_cols=CLIMB_TERRAIN["num_cols"],
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        curriculum=True,
        sub_terrains={
            "box_ring_up": BoxRingUpTerrainCfg(
                proportion=CLIMB_TERRAIN["box_ring_up_proportion"],
                height_range=CLIMB_TERRAIN["height_range"],
                platform_width_range=CLIMB_TERRAIN["platform_width_range"],
                num_rows=CLIMB_TERRAIN["num_rows"],
            ),
            "stepped_high_platform": SteppedHighPlatformTerrainCfg(
                proportion=CLIMB_TERRAIN["stepped_high_platform_proportion"],
                height_range=CLIMB_TERRAIN["height_range"],
                platform_width_range=CLIMB_TERRAIN["platform_width_range"],
                mid_tread_width=CLIMB_TERRAIN["mid_tread_width"],
                num_rows=CLIMB_TERRAIN["num_rows"],
            ),
            "stairs_up": stairs_up,
            "stairs_down": stairs_down,
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=CLIMB_TERRAIN["flat_proportion"],
            ),
        },
    )


__all__ = [
    "BoxRingUpTerrainCfg",
    "LopeClimbTerrainGenerator",
    "LopeTerrainImporterCfg",
    "SteppedHighPlatformTerrainCfg",
    "build_box_ring_up_mesh",
    "build_stepped_high_platform_mesh",
    "climb_level_height_m",
    "climb_terrain_cfg",
    "difficulty_to_row_index",
]
