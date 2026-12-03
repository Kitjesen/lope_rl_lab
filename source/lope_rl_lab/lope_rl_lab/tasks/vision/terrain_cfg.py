"""Exact watertight all-terrain & parkour mesh generators + 5 cm GPU cliff-edge masks for Lope Vision."""
from __future__ import annotations

import copy

import numpy as np
import trimesh
import isaaclab.terrains as terrain_gen
from go2_rl_lab.tasks.mixed.terrain import MESH_BASE_THICKNESS, RoughSlopeTerrainCfg
from go2_rl_lab.tasks.mixed.terrain_mesh import MIXED_MESH_TERRAIN_CFG
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass

from lope_rl_lab.tasks.climb.terrain_cfg import (
    BoxRingUpTerrainCfg,
    build_box_ring_up_mesh,
    climb_level_height_m,
    difficulty_to_row_index,
)
from lope_rl_lab.tasks.locomotion.terrain_cfg import (
    LopeMixedMeshTerrainGenerator,
    LopeTerrainImporter,
    LopeTerrainImporterCfg,
    build_exact_stairs_mesh,
)
from lope_rl_lab.tasks.vision.config import (
    VISION_BOX_UP_DOWN_HEIGHT_RANGE_M,
    VISION_DISCRETE_BOX_HEIGHT_RANGE_M,
    VISION_EDGE_DROP_THRESHOLD_M,
    VISION_EDGE_GRID_RES_M,
    VISION_GAP_CHASM_DEPTH_M,
    VISION_GAP_WIDTH_RANGE_M,
    VISION_HIGH_PLATFORM_HEIGHT_RANGE_M,
    VISION_NUM_ROWS,
    VISION_SLOPE_RANGE,
    VISION_STAIR_HEIGHT_RANGE_M,
    VISION_STAIR_TREAD_WIDTH_RANGE_M,
    VISION_STONE_CHASM_DEPTH_M,
    VISION_STONE_GAP_RANGE_M,
    VISION_STONE_HEIGHT_JITTER_MAX_M,
    VISION_STONE_WIDTH_RANGE_M,
    VISION_STONE_XY_JITTER_MAX_M,
    VISION_TERRAIN,
)


def _make_boxes_mesh(
    box_specs: list[tuple[float, float, float, float, float]],
    bottom_z: float,
) -> trimesh.Trimesh:
    """Concatenate watertight axis-aligned boxes ``(x0, x1, y0, y1, top_z)`` extruded to ``bottom_z``."""
    tol = 1.0e-9
    boxes: list[trimesh.Trimesh] = []
    for x0, x1, y0, y1, top_z in box_specs:
        if x1 - x0 <= tol or y1 - y0 <= tol or top_z - bottom_z <= tol:
            continue
        extents = (x1 - x0, y1 - y0, top_z - bottom_z)
        center = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (top_z + bottom_z))
        boxes.append(
            trimesh.creation.box(
                extents=extents,
                transform=trimesh.transformations.translation_matrix(center),
            )
        )
    if not boxes:
        raise ValueError("Cannot construct empty terrain mesh from zero valid boxes.")
    return trimesh.util.concatenate(boxes)


def rasterize_boxes_edge_mask(
    box_specs: list[tuple[float, float, float, float, float]],
    size: tuple[float, float],
    *,
    default_z: float = 0.0,
    resolution: float = VISION_EDGE_GRID_RES_M,
    drop_threshold: float = VISION_EDGE_DROP_THRESHOLD_M,
) -> np.ndarray:
    """Rasterize exact box top elevations onto a 5 cm grid and flag pixels within 1 cell of a cliff drop."""
    sx, sy = float(size[0]), float(size[1])
    nx = max(2, int(round(sx / resolution)))
    ny = max(2, int(round(sy / resolution)))
    z_grid = np.full((nx, ny), float(default_z), dtype=np.float32)
    for x0, x1, y0, y1, top_z in box_specs:
        ix0 = max(0, min(nx, int(np.floor(x0 / resolution))))
        ix1 = max(0, min(nx, int(np.ceil(x1 / resolution))))
        iy0 = max(0, min(ny, int(np.floor(y0 / resolution))))
        iy1 = max(0, min(ny, int(np.ceil(y1 / resolution))))
        if ix1 > ix0 and iy1 > iy0:
            z_grid[ix0:ix1, iy0:iy1] = np.maximum(z_grid[ix0:ix1, iy0:iy1], float(top_z))

    # 3x3 neighborhood minimum using pure NumPy edge-replicated padding (~ +/- 5 cm margin)
    padded = np.pad(z_grid, pad_width=1, mode="edge")
    min_nb = padded[1:-1, 1:-1].copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted = padded[1 + dx : 1 + dx + nx, 1 + dy : 1 + dy + ny]
            min_nb = np.minimum(min_nb, shifted)
    return (z_grid - min_nb) > float(drop_threshold)


def _add_ring_specs(
    specs: list[tuple[float, float, float, float, float]],
    ox0: float,
    ox1: float,
    oy0: float,
    oy1: float,
    ix0: float,
    ix1: float,
    iy0: float,
    iy1: float,
    top_z: float,
) -> None:
    specs.append((ox0, ox1, oy0, iy0, top_z))
    specs.append((ox0, ox1, iy1, oy1, top_z))
    specs.append((ox0, ix0, iy0, iy1, top_z))
    specs.append((ix1, ox1, iy0, iy1, top_z))


def build_gap_ring_mesh(
    size: tuple[float, float],
    platform_width: float,
    gap_width: float,
    *,
    middle_deck_width: float = 1.60,
    chasm_depth: float = VISION_GAP_CHASM_DEPTH_M,
    base_thickness: float = MESH_BASE_THICKNESS,
    return_edge_mask: bool = False,
):
    """Build watertight concentric dual-gap chasm tile (spawn pad -> gap1 -> deck1 -> gap2 -> outer rim)."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    gw = float(gap_width)
    mw = float(middle_deck_width)
    chasm_z = -abs(float(chasm_depth))
    if gw <= 0.0:
        raise ValueError(f"gap_width must be positive, got {gw}")
    if pw + 2.0 * gw >= min(sx, sy) - 0.6:
        raise ValueError(f"gap_width={gw} leaves no landing deck around platform_width={pw} on {sx}x{sy} tile")

    bottom_z = chasm_z - float(base_thickness)
    specs: list[tuple[float, float, float, float, float]] = []

    # Continuous deep chasm floor so mesh is watertight and pit falls collide cleanly at chasm_z
    specs.append((0.0, sx, 0.0, sy, chasm_z))

    cx, cy = 0.5 * sx, 0.5 * sy
    r0 = 0.5 * pw
    # Central spawn pad at z = 0.0
    specs.append((cx - r0, cx + r0, cy - r0, cy + r0, 0.0))

    r1_in = r0 + gw
    half_tile = 0.5 * min(sx, sy)
    # Check if two sequential concentric gaps fit with >= 0.75 m outer rim
    if r1_in + mw + gw <= half_tile - 0.75:
        r1_out = r1_in + mw
        _add_ring_specs(specs, cx - r1_out, cx + r1_out, cy - r1_out, cy + r1_out, cx - r1_in, cx + r1_in, cy - r1_in, cy + r1_in, 0.0)
        r2_in = r1_out + gw
        _add_ring_specs(specs, 0.0, sx, 0.0, sy, cx - r2_in, cx + r2_in, cy - r2_in, cy + r2_in, 0.0)
    else:
        _add_ring_specs(specs, 0.0, sx, 0.0, sy, cx - r1_in, cx + r1_in, cy - r1_in, cy + r1_in, 0.0)

    mesh = _make_boxes_mesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        edge_mask = rasterize_boxes_edge_mask(specs, size, default_z=chasm_z)
        return mesh, origin, edge_mask
    return mesh, origin


def build_stepping_stones_mesh(
    size: tuple[float, float],
    platform_width: float,
    stone_width: float,
    stone_gap: float,
    *,
    height_jitter: float = 0.0,
    xy_jitter: float = 0.0,
    border_width: float = 0.45,
    chasm_depth: float = VISION_STONE_CHASM_DEPTH_M,
    base_thickness: float = MESH_BASE_THICKNESS,
    rng: np.random.Generator | None = None,
    return_edge_mask: bool = False,
):
    """Build watertight plum-blossom stepping-stone pillars radiating around a flat central spawn pad."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    sw = float(stone_width)
    sg = float(stone_gap)
    bw = float(border_width)
    chasm_z = -abs(float(chasm_depth))
    if sw <= 0.12 or sg < 0.04:
        raise ValueError(f"Invalid stepping stone dimensions: width={sw}, gap={sg}")
    if rng is None:
        rng = np.random.default_rng(0)

    bottom_z = chasm_z - float(base_thickness)
    specs: list[tuple[float, float, float, float, float]] = []
    # Continuous chasm floor
    specs.append((0.0, sx, 0.0, sy, chasm_z))

    cx, cy = 0.5 * sx, 0.5 * sy
    pad_half = 0.5 * pw
    # Central flat spawn pad at z = 0.0
    specs.append((cx - pad_half, cx + pad_half, cy - pad_half, cy + pad_half, 0.0))
    # Outer joining rim flush at z = 0.0
    if bw > 0.05:
        _add_ring_specs(specs, 0.0, sx, 0.0, sy, bw, sx - bw, bw, sy - bw, 0.0)

    # Place stones on a symmetric lattice aligned to the spawn pad edge so the first step out
    # always has exact clearance ``stone_gap`` (never an accidental uncrossable gap).
    pitch = sw + sg
    # First stone center along +axis starts at pad_half + stone_gap + 0.5*sw
    first_c = pad_half + sg + 0.5 * sw
    max_half_x = 0.5 * sx - bw - 0.5 * sw - 0.05
    max_half_y = 0.5 * sy - bw - 0.5 * sw - 0.05

    # Generate positive/negative grid coordinates including inner coordinates aligned with pad interior
    def _axis_centers(max_half: float) -> list[float]:
        # Build symmetric centers: start from +/- first_c outward, and also fill [-pad_half..+pad_half]
        outward: list[float] = []
        v = first_c
        while v <= max_half + 1e-6:
            outward.append(v)
            v += pitch
        # Fill aligned inner band centers between -pad_half and +pad_half so stones exist directly ahead of pad
        inner: list[float] = []
        if pad_half > 0.5 * sw:
            n_inner = max(1, int(round((2.0 * pad_half) / pitch)))
            if n_inner == 1:
                inner = [0.0]
            else:
                inner = list(np.linspace(-(pad_half - 0.5 * sw), pad_half - 0.5 * sw, n_inner))
        coords = sorted([-x for x in outward] + inner + outward)
        return coords

    xs = _axis_centers(max_half_x)
    ys = _axis_centers(max_half_y)
    safe_xy_jit = min(float(xy_jitter), 0.35 * sg)

    for ox in xs:
        for oy in ys:
            # Skip stones overlapping the central spawn pad
            if abs(ox) < pad_half + 0.5 * sg and abs(oy) < pad_half + 0.5 * sg:
                continue
            jx = float(rng.uniform(-safe_xy_jit, safe_xy_jit)) if safe_xy_jit > 0.0 else 0.0
            jy = float(rng.uniform(-safe_xy_jit, safe_xy_jit)) if safe_xy_jit > 0.0 else 0.0
            jz = float(rng.uniform(-height_jitter, height_jitter)) if height_jitter > 0.0 else 0.0
            px = cx + ox + jx
            py = cy + oy + jy
            x0, x1 = max(bw, px - 0.5 * sw), min(sx - bw, px + 0.5 * sw)
            y0, y1 = max(bw, py - 0.5 * sw), min(sy - bw, py + 0.5 * sw)
            # Keep clear of central pad by at least 0.5 * sg
            if x1 > cx - pad_half and x0 < cx + pad_half and y1 > cy - pad_half and y0 < cy + pad_half:
                continue
            if x1 - x0 >= 0.75 * sw and y1 - y0 >= 0.75 * sw:
                specs.append((x0, x1, y0, y1, jz))

    mesh = _make_boxes_mesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        edge_mask = rasterize_boxes_edge_mask(specs, size, default_z=chasm_z)
        return mesh, origin, edge_mask
    return mesh, origin


def build_box_island_up_down_mesh(
    size: tuple[float, float],
    platform_width: float,
    wall_height: float,
    *,
    ring_width: float = 1.80,
    base_thickness: float = MESH_BASE_THICKNESS,
    return_edge_mask: bool = False,
):
    """Build watertight UP-and-DOWN high platform ring: center floor (0) -> raised ring (+H) -> outer deck (0)."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    h = float(wall_height)
    rw = float(ring_width)
    if h <= 0.0 or rw <= 0.5:
        raise ValueError(f"Invalid box_up_down params: wall_height={h}, ring_width={rw}")
    if pw + 2.0 * rw >= min(sx, sy) - 1.5:
        raise ValueError(f"platform_width={pw} + 2*ring_width={2*rw} leaves too little outer drop deck on {sx}x{sy}")

    bottom_z = -float(base_thickness)
    cx, cy = 0.5 * sx, 0.5 * sy
    r0 = 0.5 * pw
    r1 = r0 + rw
    specs: list[tuple[float, float, float, float, float]] = []
    # Base flat floor across entire tile at z = 0.0
    specs.append((0.0, sx, 0.0, sy, 0.0))
    # Raised ring at z = +h (extruded from bottom_z so every box is closed)
    _add_ring_specs(specs, cx - r1, cx + r1, cy - r1, cy + r1, cx - r0, cx + r0, cy - r0, cy + r0, h)

    mesh = _make_boxes_mesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        edge_mask = rasterize_boxes_edge_mask(specs, size, default_z=0.0)
        return mesh, origin, edge_mask
    return mesh, origin


def build_discrete_boxes_mesh(
    size: tuple[float, float],
    platform_width: float,
    max_height: float,
    *,
    cell_size: float = 1.0,
    border_width: float = 0.5,
    base_thickness: float = MESH_BASE_THICKNESS,
    rng: np.random.Generator | None = None,
    return_edge_mask: bool = False,
):
    """Build watertight random up/down discrete blocks surrounding a flat central spawn pad."""
    sx, sy = float(size[0]), float(size[1])
    pw = float(platform_width)
    mh = float(max_height)
    cs = float(cell_size)
    bw = float(border_width)
    if rng is None:
        rng = np.random.default_rng(0)

    bottom_z = -mh - float(base_thickness)
    cx, cy = 0.5 * sx, 0.5 * sy
    pad_half = 0.5 * pw
    specs: list[tuple[float, float, float, float, float]] = []

    # Outer border flush at z = 0.0
    _add_ring_specs(specs, 0.0, sx, 0.0, sy, bw, sx - bw, bw, sy - bw, 0.0)
    # Central spawn pad at z = 0.0
    specs.append((cx - pad_half, cx + pad_half, cy - pad_half, cy + pad_half, 0.0))

    nx = max(1, int(round((sx - 2.0 * bw) / cs)))
    ny = max(1, int(round((sy - 2.0 * bw) / cs)))
    dx = (sx - 2.0 * bw) / nx
    dy = (sy - 2.0 * bw) / ny
    for i in range(nx):
        x0 = bw + i * dx
        x1 = x0 + dx
        mx = 0.5 * (x0 + x1)
        for j in range(ny):
            y0 = bw + j * dy
            y1 = y0 + dy
            my = 0.5 * (y0 + y1)
            if abs(mx - cx) < pad_half and abs(my - cy) < pad_half:
                continue
            # 30% flush ground, 45% raised step [+0.3*mh, +mh], 25% sunken step [-mh, -0.3*mh]
            u = float(rng.random())
            if u < 0.30:
                z = 0.0
            elif u < 0.75:
                z = float(rng.uniform(0.3 * mh, mh))
            else:
                z = float(-rng.uniform(0.3 * mh, mh))
            specs.append((x0, x1, y0, y1, z))

    mesh = _make_boxes_mesh(specs, bottom_z=bottom_z)
    origin = np.array((cx, cy, 0.0), dtype=np.float64)
    if return_edge_mask:
        edge_mask = rasterize_boxes_edge_mask(specs, size, default_z=0.0)
        return mesh, origin, edge_mask
    return mesh, origin


def _dispatch_in_vision_generator(difficulty: float, cfg: SubTerrainBaseCfg):
    raise RuntimeError("Use LopeVisionTerrainGenerator to instantiate vision parkour sub-terrains.")


@configclass
class GapRingTerrainCfg(SubTerrainBaseCfg):
    function = _dispatch_in_vision_generator
    gap_width_range: tuple[float, float] = VISION_GAP_WIDTH_RANGE_M
    platform_width_range: tuple[float, float] = (2.2, 2.8)
    middle_deck_width: float = 1.60
    chasm_depth: float = VISION_GAP_CHASM_DEPTH_M
    num_rows: int = VISION_NUM_ROWS


@configclass
class SteppingStonesTerrainCfg(SubTerrainBaseCfg):
    function = _dispatch_in_vision_generator
    stone_width_range: tuple[float, float] = VISION_STONE_WIDTH_RANGE_M
    stone_gap_range: tuple[float, float] = VISION_STONE_GAP_RANGE_M
    height_jitter_max: float = VISION_STONE_HEIGHT_JITTER_MAX_M
    xy_jitter_max: float = VISION_STONE_XY_JITTER_MAX_M
    platform_width: float = 1.60
    chasm_depth: float = VISION_STONE_CHASM_DEPTH_M
    num_rows: int = VISION_NUM_ROWS


@configclass
class BoxUpDownTerrainCfg(SubTerrainBaseCfg):
    function = _dispatch_in_vision_generator
    height_range: tuple[float, float] = VISION_BOX_UP_DOWN_HEIGHT_RANGE_M
    platform_width_range: tuple[float, float] = (2.8, 3.4)
    ring_width: float = 1.80
    num_rows: int = VISION_NUM_ROWS


@configclass
class DiscreteBoxesTerrainCfg(SubTerrainBaseCfg):
    function = _dispatch_in_vision_generator
    height_range: tuple[float, float] = VISION_DISCRETE_BOX_HEIGHT_RANGE_M
    platform_width: float = 2.0
    cell_size: float = 1.0
    num_rows: int = VISION_NUM_ROWS


class LopeVisionTerrainGenerator(LopeMixedMeshTerrainGenerator):
    """Generates all 9 watertight all-terrain & parkour meshes + caches 5 cm per-tile cliff-edge masks."""

    def __init__(self, cfg: TerrainGeneratorCfg, device: str = "cpu"):
        sx, sy = float(cfg.size[0]), float(cfg.size[1])
        nx = max(2, int(round(sx / VISION_EDGE_GRID_RES_M)))
        ny = max(2, int(round(sy / VISION_EDGE_GRID_RES_M)))
        self._pending_edge_masks: list[tuple[int, int, np.ndarray]] = []
        self._current_gen_row = 0
        self._current_gen_col = 0
        self.edge_grid_shape = (nx, ny)
        self.edge_grid_resolution = float(VISION_EDGE_GRID_RES_M)
        self.tile_edge_masks = np.zeros((int(cfg.num_rows), int(cfg.num_cols), nx, ny), dtype=np.bool_)
        self._row_col_counter = 0
        super().__init__(cfg, device=device)
        self.terrain_mesh.vision_tile_edge_masks = self.tile_edge_masks

    def _record_edge_mask(self, row_idx: int, col_idx: int, mask: np.ndarray) -> None:
        if 0 <= row_idx < self.tile_edge_masks.shape[0] and 0 <= col_idx < self.tile_edge_masks.shape[1]:
            self.tile_edge_masks[row_idx, col_idx] = mask

    def _generate_curriculum_terrains(self):
        # Capture exact (row, col) index for each generated tile so edge masks align 1-to-1 with terrain_origins!
        proportions = np.array([sub_cfg.proportion for sub_cfg in self.cfg.sub_terrains.values()])
        proportions /= np.sum(proportions)
        sub_cfgs = list(self.cfg.sub_terrains.values())
        for sub_col in range(self.cfg.num_cols):
            sub_idx = int(np.searchsorted(np.cumsum(proportions), (sub_col + 0.5) / self.cfg.num_cols))
            sub_idx = min(sub_idx, len(sub_cfgs) - 1)
            sub_cfg = sub_cfgs[sub_idx]
            for sub_row in range(self.cfg.num_rows):
                self._current_gen_row = sub_row
                self._current_gen_col = sub_col
                lower, upper = self.cfg.difficulty_range
                difficulty = (sub_row + self.np_rng.uniform()) / self.cfg.num_rows
                difficulty = lower + (upper - lower) * difficulty
                mesh, origin = self._get_terrain_mesh(difficulty, sub_cfg)
                self._add_sub_terrain(mesh, origin, sub_row, sub_col, sub_cfg)

    def _get_terrain_mesh(self, difficulty: float, cfg: SubTerrainBaseCfg):
        work_cfg = copy.deepcopy(cfg)
        sx, sy = float(work_cfg.size[0]), float(work_cfg.size[1])
        transform = np.eye(4)
        transform[:2, 3] = -0.5 * sx, -0.5 * sy

        if isinstance(work_cfg, BoxRingUpTerrainCfg):
            row_idx = difficulty_to_row_index(difficulty, work_cfg.num_rows)
            h = climb_level_height_m(row_idx, work_cfg.num_rows, work_cfg.height_range)
            lo, hi = work_cfg.platform_width_range
            pw = float(self.np_rng.uniform(float(lo), float(hi))) if hi > lo else float(lo)
            mesh, origin = build_box_ring_up_mesh(size=(sx, sy), platform_width=pw, wall_height=h)
            cx0, cx1 = 0.5 * (sx - pw), 0.5 * (sx + pw)
            cy0, cy1 = 0.5 * (sy - pw), 0.5 * (sy + pw)
            specs = [(0.0, sx, 0.0, sy, h), (cx0, cx1, cy0, cy1, 0.0)]
            # Re-rasterize exact height (pit=0, outer=h)
            mask = rasterize_boxes_edge_mask(
                [(0.0, sx, 0.0, cy0, h), (0.0, sx, cy1, sy, h), (0.0, cx0, cy0, cy1, h), (cx1, sx, cy0, cy1, h), (cx0, cx1, cy0, cy1, 0.0)],
                (sx, sy),
                default_z=0.0,
            )
            self._record_edge_mask(self._current_gen_row, self._current_gen_col, mask)
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        if isinstance(work_cfg, BoxUpDownTerrainCfg):
            row_idx = difficulty_to_row_index(difficulty, work_cfg.num_rows)
            h = climb_level_height_m(row_idx, work_cfg.num_rows, work_cfg.height_range)
            lo, hi = work_cfg.platform_width_range
            pw = float(self.np_rng.uniform(float(lo), float(hi))) if hi > lo else float(lo)
            mesh, origin, mask = build_box_island_up_down_mesh(
                size=(sx, sy),
                platform_width=pw,
                wall_height=h,
                ring_width=float(work_cfg.ring_width),
                return_edge_mask=True,
            )
            self._record_edge_mask(self._current_gen_row, self._current_gen_col, mask)
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        if isinstance(work_cfg, GapRingTerrainCfg):
            row_idx = difficulty_to_row_index(difficulty, work_cfg.num_rows)
            gw = climb_level_height_m(row_idx, work_cfg.num_rows, work_cfg.gap_width_range)
            lo, hi = work_cfg.platform_width_range
            pw = float(self.np_rng.uniform(float(lo), float(hi))) if hi > lo else float(lo)
            mesh, origin, mask = build_gap_ring_mesh(
                size=(sx, sy),
                platform_width=pw,
                gap_width=gw,
                middle_deck_width=float(work_cfg.middle_deck_width),
                chasm_depth=float(work_cfg.chasm_depth),
                return_edge_mask=True,
            )
            self._record_edge_mask(self._current_gen_row, self._current_gen_col, mask)
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        if isinstance(work_cfg, SteppingStonesTerrainCfg):
            row_idx = difficulty_to_row_index(difficulty, work_cfg.num_rows)
            frac = row_idx / float(max(1, work_cfg.num_rows - 1))
            sw = work_cfg.stone_width_range[0] + frac * (work_cfg.stone_width_range[1] - work_cfg.stone_width_range[0])
            sg = work_cfg.stone_gap_range[0] + frac * (work_cfg.stone_gap_range[1] - work_cfg.stone_gap_range[0])
            h_jit = frac * float(work_cfg.height_jitter_max)
            xy_jit = frac * float(work_cfg.xy_jitter_max)
            mesh, origin, mask = build_stepping_stones_mesh(
                size=(sx, sy),
                platform_width=float(work_cfg.platform_width),
                stone_width=float(sw),
                stone_gap=float(sg),
                height_jitter=h_jit,
                xy_jitter=xy_jit,
                chasm_depth=float(work_cfg.chasm_depth),
                rng=self.np_rng,
                return_edge_mask=True,
            )
            self._record_edge_mask(self._current_gen_row, self._current_gen_col, mask)
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        if isinstance(work_cfg, DiscreteBoxesTerrainCfg):
            row_idx = difficulty_to_row_index(difficulty, work_cfg.num_rows)
            mh = climb_level_height_m(row_idx, work_cfg.num_rows, work_cfg.height_range)
            mesh, origin, mask = build_discrete_boxes_mesh(
                size=(sx, sy),
                platform_width=float(work_cfg.platform_width),
                max_height=mh,
                cell_size=float(work_cfg.cell_size),
                rng=self.np_rng,
                return_edge_mask=True,
            )
            self._record_edge_mask(self._current_gen_row, self._current_gen_col, mask)
            mesh.apply_transform(transform)
            return mesh, np.asarray(origin, dtype=np.float64) + transform[:3, 3]

        return super()._get_terrain_mesh(difficulty, work_cfg)


def vision_terrain_cfg() -> TerrainGeneratorCfg:
    """Build the 20x20 all-terrain & parkour terrain generator (9 watertight sub-terrains)."""
    stairs_up = copy.deepcopy(MIXED_MESH_TERRAIN_CFG.sub_terrains["stairs_up"])
    stairs_up.proportion = VISION_TERRAIN["stairs_up_proportion"]
    stairs_up.step_height_range = VISION_STAIR_HEIGHT_RANGE_M
    stairs_up.step_width = 0.28
    stairs_up.step_width_range = VISION_STAIR_TREAD_WIDTH_RANGE_M
    if hasattr(stairs_up, "convert_to_heightfield"):
        stairs_up.convert_to_heightfield = False

    stairs_down = copy.deepcopy(MIXED_MESH_TERRAIN_CFG.sub_terrains["stairs_down"])
    stairs_down.proportion = VISION_TERRAIN["stairs_down_proportion"]
    stairs_down.step_height_range = VISION_STAIR_HEIGHT_RANGE_M
    stairs_down.step_width = 0.28
    stairs_down.step_width_range = VISION_STAIR_TREAD_WIDTH_RANGE_M
    if hasattr(stairs_down, "convert_to_heightfield"):
        stairs_down.convert_to_heightfield = False

    rough_slope = copy.deepcopy(MIXED_MESH_TERRAIN_CFG.sub_terrains["rough_slope"])
    rough_slope.proportion = VISION_TERRAIN["rough_slope_proportion"]
    rough_slope.slope_range = VISION_SLOPE_RANGE
    if hasattr(rough_slope, "convert_to_heightfield"):
        rough_slope.convert_to_heightfield = False

    sub_terrains: dict[str, SubTerrainBaseCfg] = {
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=VISION_TERRAIN["flat_proportion"]),
        "rough_slope": rough_slope,
        "stairs_up": stairs_up,
        "stairs_down": stairs_down,
        "high_platform": BoxRingUpTerrainCfg(
            proportion=VISION_TERRAIN["high_platform_proportion"],
            height_range=VISION_HIGH_PLATFORM_HEIGHT_RANGE_M,
            platform_width_range=(2.6, 4.0),
            num_rows=VISION_NUM_ROWS,
        ),
        "box_up_down": BoxUpDownTerrainCfg(
            proportion=VISION_TERRAIN["box_up_down_proportion"],
            height_range=VISION_BOX_UP_DOWN_HEIGHT_RANGE_M,
            platform_width_range=(2.8, 3.4),
            ring_width=1.80,
            num_rows=VISION_NUM_ROWS,
        ),
        "gap": GapRingTerrainCfg(
            proportion=VISION_TERRAIN["gap_proportion"],
            gap_width_range=VISION_GAP_WIDTH_RANGE_M,
            platform_width_range=(2.2, 2.8),
            middle_deck_width=1.60,
            chasm_depth=VISION_GAP_CHASM_DEPTH_M,
            num_rows=VISION_NUM_ROWS,
        ),
        "stepping_stones": SteppingStonesTerrainCfg(
            proportion=VISION_TERRAIN["stepping_stones_proportion"],
            stone_width_range=VISION_STONE_WIDTH_RANGE_M,
            stone_gap_range=VISION_STONE_GAP_RANGE_M,
            height_jitter_max=VISION_STONE_HEIGHT_JITTER_MAX_M,
            xy_jitter_max=VISION_STONE_XY_JITTER_MAX_M,
            platform_width=1.60,
            chasm_depth=VISION_STONE_CHASM_DEPTH_M,
            num_rows=VISION_NUM_ROWS,
        ),
        "discrete_boxes": DiscreteBoxesTerrainCfg(
            proportion=VISION_TERRAIN["discrete_boxes_proportion"],
            height_range=VISION_DISCRETE_BOX_HEIGHT_RANGE_M,
            platform_width=2.0,
            cell_size=1.0,
            num_rows=VISION_NUM_ROWS,
        ),
    }

    return TerrainGeneratorCfg(
        class_type=LopeVisionTerrainGenerator,
        size=VISION_TERRAIN["size"],
        border_width=VISION_TERRAIN["border_width"],
        num_rows=VISION_TERRAIN["num_rows"],
        num_cols=VISION_TERRAIN["num_cols"],
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        curriculum=True,
        sub_terrains=sub_terrains,
    )


class LopeVisionTerrainImporter(LopeTerrainImporter):
    """Stores precomputed 5 cm per-tile cliff-edge masks alongside imported watertight terrain meshes."""

    def import_mesh(self, name: str, mesh: trimesh.Trimesh) -> None:
        super().import_mesh(name, mesh)
        masks = getattr(mesh, "vision_tile_edge_masks", None)
        if masks is not None:
            self.vision_tile_edge_masks = masks


@configclass
class LopeVisionTerrainImporterCfg(LopeTerrainImporterCfg):
    class_type: type = LopeVisionTerrainImporter


__all__ = [
    "BoxUpDownTerrainCfg",
    "DiscreteBoxesTerrainCfg",
    "GapRingTerrainCfg",
    "LopeTerrainImporterCfg",
    "LopeVisionTerrainGenerator",
    "LopeVisionTerrainImporter",
    "LopeVisionTerrainImporterCfg",
    "SteppingStonesTerrainCfg",
    "build_box_island_up_down_mesh",
    "build_discrete_boxes_mesh",
    "build_gap_ring_mesh",
    "build_stepping_stones_mesh",
    "rasterize_boxes_edge_mask",
    "vision_terrain_cfg",
]
