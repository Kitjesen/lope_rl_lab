"""Official mixed mesh layout with Lope stair and slope ceilings.

The generator, row count, and sub-terrain names come from
``MIXED_MESH_TERRAIN_CFG``. Stairs stay at 5-25 cm with exact continuous
box-ring treads randomized across the 26-30 cm building-code range (avoiding
the 10 cm height-field ``int(step_width / horizontal_scale)`` truncation that
collapsed 0.25 m down to 0.20 m). Slopes stay at ``(0, tan(35 deg))``, a
rise/run gradient. The wheels sub-terrain is removed and ``stairs_up`` is the
official inverted pyramid.
"""
import copy

import numpy as np
import trimesh
import isaaclab.terrains as terrain_gen
from go2_rl_lab.tasks.mixed.terrain import MESH_BASE_THICKNESS
from go2_rl_lab.tasks.mixed.terrain_mesh import (
    MIXED_MESH_TERRAIN_CFG,
    MixedMeshTerrainGenerator,
    MixedTerrainImporter,
)
from isaaclab.terrains import SubTerrainBaseCfg, TerrainImporterCfg
from isaaclab.utils import configclass

from lope_rl_lab.tasks.locomotion.config import TERRAIN


def build_exact_stairs_mesh(
    size: tuple[float, float],
    border_width: float,
    platform_width: float,
    step_width: float,
    step_height: float,
    *,
    inverted: bool,
    base_thickness: float = MESH_BASE_THICKNESS,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Build exact 90-deg concentric box-ring stairs without height-field quantization.

    All treads have exact width ``step_width`` (m) and all risers have exact
    height ``step_height`` (m). The outer border top sits at ``z = 0.0`` so the
    tile joins adjacent sub-terrains flush, and every ring extrudes down to a
    common ``bottom_z`` to form a closed solid volume for Newton/MJWarp.
    """
    size_x, size_y = float(size[0]), float(size[1])
    border = float(border_width)
    platform = float(platform_width)
    w = float(step_width)
    h = float(step_height)
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"Stair dimensions must be positive, got step_width={w}, step_height={h}")

    inner_x = size_x - 2.0 * border
    inner_y = size_y - 2.0 * border
    num_steps = int(min((inner_x - platform) // (2.0 * w), (inner_y - platform) // (2.0 * w)))
    if num_steps < 1:
        raise ValueError(
            f"Stair tile ({size_x}x{size_y}, border={border}, platform={platform}) cannot fit step_width={w}"
        )

    sign = -1.0 if inverted else 1.0
    center_z = sign * (num_steps + 1) * h
    min_top_z = min(0.0, center_z)
    bottom_z = min_top_z - float(base_thickness)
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

    def add_ring(ox0: float, ox1: float, oy0: float, oy1: float, ix0: float, ix1: float, iy0: float, iy1: float, top_z: float) -> None:
        add_box(ox0, ox1, oy0, iy0, top_z)
        add_box(ox0, ox1, iy1, oy1, top_z)
        add_box(ox0, ix0, iy0, iy1, top_z)
        add_box(ix1, ox1, iy0, iy1, top_z)

    # Outer border flush at z = 0.0
    if border > tol:
        add_ring(0.0, size_x, 0.0, size_y, border, size_x - border, border, size_y - border, 0.0)

    # Concentric stair rings from outer edge inward
    for k in range(num_steps):
        ox0 = border + k * w
        ox1 = size_x - border - k * w
        oy0 = border + k * w
        oy1 = size_y - border - k * w
        ix0 = ox0 + w
        ix1 = ox1 - w
        iy0 = oy0 + w
        iy1 = oy1 - w
        top_z = sign * (k + 1) * h
        add_ring(ox0, ox1, oy0, oy1, ix0, ix1, iy0, iy1, top_z)

    # Center spawn platform
    cx0 = border + num_steps * w
    cx1 = size_x - border - num_steps * w
    cy0 = border + num_steps * w
    cy1 = size_y - border - num_steps * w
    add_box(cx0, cx1, cy0, cy1, center_z)

    mesh = trimesh.util.concatenate(boxes)
    origin = np.array((0.5 * size_x, 0.5 * size_y, center_z), dtype=np.float64)
    return mesh, origin


class LopeMixedMeshTerrainGenerator(MixedMeshTerrainGenerator):
    """Mixed mesh generator with exact per-tile randomized stair tread widths."""

    def _get_terrain_mesh(self, difficulty: float, cfg: SubTerrainBaseCfg):
        work_cfg = copy.deepcopy(cfg)
        if isinstance(work_cfg, terrain_gen.HfPyramidStairsTerrainCfg):
            step_height = work_cfg.step_height_range[0] + float(difficulty) * (
                work_cfg.step_height_range[1] - work_cfg.step_height_range[0]
            )
            width_range = getattr(work_cfg, "step_width_range", None)
            if width_range is not None and len(width_range) == 2 and float(width_range[1]) > float(width_range[0]):
                step_width = float(self.np_rng.uniform(float(width_range[0]), float(width_range[1])))
            else:
                step_width = float(work_cfg.step_width)
            mesh, origin = build_exact_stairs_mesh(
                size=tuple(float(v) for v in work_cfg.size),
                border_width=float(work_cfg.border_width),
                platform_width=float(work_cfg.platform_width),
                step_width=step_width,
                step_height=step_height,
                inverted=bool(getattr(work_cfg, "inverted", False)),
            )
            transform = np.eye(4)
            transform[:2, 3] = -work_cfg.size[0] * 0.5, -work_cfg.size[1] * 0.5
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]
        return super()._get_terrain_mesh(difficulty, cfg)


class LopeTerrainImporter(MixedTerrainImporter):
    def _compute_env_origins_curriculum(self, num_envs, origins):
        result = super()._compute_env_origins_curriculum(num_envs, origins)
        level = self.cfg.fixed_level
        if level is None:
            return result
        if not 0 <= level < origins.shape[0]:
            raise ValueError("fixed terrain level outside generated rows")
        self.terrain_levels[:] = level
        return origins[self.terrain_levels, self.terrain_types]


@configclass
class LopeTerrainImporterCfg(TerrainImporterCfg):
    class_type: type = LopeTerrainImporter
    fixed_level: int | None = None


def terrain_cfg():
    """Copy the official mesh generator, then apply Lope's locked ceilings and GB stair treads."""
    cfg = copy.deepcopy(MIXED_MESH_TERRAIN_CFG)
    cfg.class_type = LopeMixedMeshTerrainGenerator
    cfg.size = TERRAIN["size"]
    cfg.border_width = TERRAIN["border_width"]
    cfg.num_rows = TERRAIN["num_rows"]
    cfg.num_cols = TERRAIN["num_cols"]
    cfg.sub_terrains.pop("wheels", None)
    terrains = cfg.sub_terrains
    terrains["flat"].proportion = TERRAIN["flat_proportion"]
    slope = TERRAIN["slope_range"]
    for name in ("slope_up", "slope_down", "rough_slope"):
        terrains[name].slope_range = slope
    steps = TERRAIN["stair_step_height_range"]
    width = TERRAIN["stair_step_width"]
    width_range = TERRAIN["stair_step_width_range"]
    for name in ("stairs_up", "stairs_down"):
        terrains[name].step_height_range = steps
        terrains[name].step_width = width
        terrains[name].step_width_range = width_range
    terrains["stairs_up"].proportion = TERRAIN["stairs_up_proportion"]
    terrains["stairs_down"].proportion = TERRAIN["stairs_down_proportion"]
    terrains["obstacles"].obstacle_height_range = TERRAIN["obstacle_height_range"]
    terrains["obstacles"].obstacle_width_range = TERRAIN["obstacle_width_range"]
    terrains["wave"].amplitude_range = TERRAIN["wave_amplitude_range"]
    # Keep watertight triangle-mesh colliders (sharp 90-deg stairs) instead of
    # re-rasterizing onto a 10 cm Newton heightfield grid.
    for sub_cfg in terrains.values():
        if hasattr(sub_cfg, "convert_to_heightfield"):
            sub_cfg.convert_to_heightfield = False
    return cfg
