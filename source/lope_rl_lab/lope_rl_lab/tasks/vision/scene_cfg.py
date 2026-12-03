"""Vision Parkour scene definitions: Stage 1 forward height scanner + Stage 2 D435i RayCasterCamera."""
from __future__ import annotations

import math

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCasterCameraCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg

from lope_rl_lab.tasks.vision.config import (
    VISION_DEPTH_FOCAL_LENGTH,
    VISION_DEPTH_H_APERTURE,
    VISION_DEPTH_HEIGHT,
    VISION_DEPTH_MAX_M,
    VISION_DEPTH_MOUNT_PITCH_DEG,
    VISION_DEPTH_MOUNT_POS_M,
    VISION_DEPTH_POS_DRIFT_M,
    VISION_DEPTH_ROT_DRIFT_RAD,
    VISION_DEPTH_UPDATE_PERIOD_S,
    VISION_DEPTH_V_APERTURE,
    VISION_DEPTH_WIDTH,
    VISION_HEIGHT_SCAN_OFFSET_M,
    VISION_HEIGHT_SCAN_RESOLUTION_M,
    VISION_HEIGHT_SCAN_SIZE_M,
)


def pitch_down_quat_xyzw(pitch_deg: float) -> tuple[float, float, float, float]:
    """Quaternion (x, y, z, w) rotating forward +X downward by ``pitch_deg`` around +Y (world convention)."""
    half = math.radians(float(pitch_deg)) * 0.5
    return (0.0, math.sin(half), 0.0, math.cos(half))


@configclass
class VisionTeacherSceneCfg(InteractiveSceneCfg):
    """Stage 1 scene: 21x13 forward-shifted height scanner, zero depth-camera rays for peak FPS."""

    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane")
    robot = None
    contact_forces = NewtonContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        update_period=0.0,
        history_length=3,
        track_air_time=True,
    )
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=VISION_HEIGHT_SCAN_OFFSET_M),
        pattern_cfg=patterns.GridPatternCfg(
            resolution=VISION_HEIGHT_SCAN_RESOLUTION_M,
            size=VISION_HEIGHT_SCAN_SIZE_M,
        ),
        ray_alignment="yaw",
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        max_distance=100.0,
        update_period=0.02,
    )


@configclass
class VisionStudentSceneCfg(VisionTeacherSceneCfg):
    """Depth-camera scene: adds Scheme A Forehead Brow D435i pinhole RayCasterCamera (0.195, 0.0, 0.145) @ 25 deg."""

    depth_camera = RayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link",
        offset=RayCasterCameraCfg.OffsetCfg(
            pos=VISION_DEPTH_MOUNT_POS_M,
            rot=pitch_down_quat_xyzw(VISION_DEPTH_MOUNT_PITCH_DEG),
            convention="world",
        ),
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            focal_length=VISION_DEPTH_FOCAL_LENGTH,
            horizontal_aperture=VISION_DEPTH_H_APERTURE,
            vertical_aperture=VISION_DEPTH_V_APERTURE,
            width=VISION_DEPTH_WIDTH,
            height=VISION_DEPTH_HEIGHT,
        ),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        max_distance=VISION_DEPTH_MAX_M,
        depth_clipping_behavior="max",
        data_types=["distance_to_image_plane"],
        update_period=VISION_DEPTH_UPDATE_PERIOD_S,
        drift_range=VISION_DEPTH_POS_DRIFT_M,
        ray_cast_drift_range={
            "x": VISION_DEPTH_POS_DRIFT_M,
            "y": VISION_DEPTH_POS_DRIFT_M,
            "z": VISION_DEPTH_POS_DRIFT_M,
            "roll": VISION_DEPTH_ROT_DRIFT_RAD,
            "pitch": VISION_DEPTH_ROT_DRIFT_RAD,
            "yaw": VISION_DEPTH_ROT_DRIFT_RAD,
        },
    )


__all__ = ["VisionStudentSceneCfg", "VisionTeacherSceneCfg", "pitch_down_quat_xyzw"]
