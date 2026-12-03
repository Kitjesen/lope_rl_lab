"""Runner for Lope Vision Parkour (Teacher/Student & Single-Stage PIE-START E2E Vision)."""

from __future__ import annotations

import copy
import os
from typing import Any

import torch
from tensordict import TensorDict

from rsl_rl.base.base_runner import BaseRunner
from rsl_rl.base.env import VecEnv
from rsl_rl.utils import resolve_callable

from .algorithm import VisionParkourAlgorithm
from .modules import ActorCriticVisionE2E, ActorCriticVisionParkour
from .storage import VisionRolloutStorage


def _resolve_height_scan_weights(env: VecEnv, device: str) -> torch.Tensor | None:
    """Compute spatially weighted 273-D elevation MSE weights directly from live height_scanner geometry."""
    raw_env = getattr(env, "unwrapped", env)
    scene = getattr(raw_env, "scene", None)
    if scene is None:
        return None
    try:
        sensor = scene["height_scanner"]
    except Exception:
        return None
    try:
        from lope_rl_lab.tasks.vision.mdp.observations import (
            compute_height_scan_ray_weights,
            height_scanner_base_xy,
        )

        ray_xy = height_scanner_base_xy(sensor)
        return compute_height_scan_ray_weights(ray_xy).to(device=device)
    except Exception:
        return None


class VisionParkourRunner(BaseRunner):
    """Construct, train, resume, play, and export Vision Parkour & Single-Stage E2E policies."""

    alg: VisionParkourAlgorithm

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        train_cfg = copy.deepcopy(train_cfg)
        super().__init__(env, train_cfg, log_dir, device)

        # In Stage 2 student_dagger, automatically load teacher weights if provided via config or env var.
        teacher_ckpt = os.environ.get("LOPE_TEACHER_CHECKPOINT") or self.cfg.get("teacher_checkpoint")
        if self.alg.mode == "student_dagger" and teacher_ckpt:
            self.load_teacher(teacher_ckpt)

    def _get_default_obs_sets(self) -> list[str]:
        obs = self.env.get_observations()
        sets = ["single_obs", "height_scan", "critic"]
        for optional in ("depth", "foot_clearance"):
            if optional in obs.keys():
                sets.append(optional)
        return sets

    def _construct_algorithm(self, obs: TensorDict) -> VisionParkourAlgorithm:
        symmetry_cfg = self.alg_cfg.pop("symmetry_cfg", None)
        symmetry = None
        if symmetry_cfg is not None and symmetry_cfg.get("use_symmetric_augmentation", False):
            symmetry = resolve_callable(symmetry_cfg["symmetry_class"])(self.env)

        store_depth_fp16 = bool(self.alg_cfg.pop("store_depth_fp16", False))
        mode = str(self.alg_cfg.get("mode", "teacher_ppo"))

        policy_class = resolve_callable(self.policy_cfg.pop("class_name"))
        policy: ActorCriticVisionParkour | ActorCriticVisionE2E = policy_class(
            obs,
            self.cfg["obs_groups"],
            self.env.num_actions,
            **self.policy_cfg,
        ).to(self.device)

        hidden_dim = policy.depth_encoder.gru_hidden_dim if policy.depth_encoder is not None else None
        vae_latent_dim = policy.implicit_latent_dim if isinstance(policy, ActorCriticVisionE2E) else None
        track_mirror_hidden = (mode == "e2e_pie_ppo") and (symmetry is not None)

        storage = VisionRolloutStorage(
            self.env.num_envs,
            self.cfg["num_steps_per_env"],
            obs,
            [self.env.num_actions],
            hidden_dim=hidden_dim,
            track_mirror_hidden=track_mirror_hidden,
            vae_latent_dim=vae_latent_dim,
            store_depth_fp16=store_depth_fp16,
            device=self.device,
        )

        height_scan_weights = _resolve_height_scan_weights(self.env, self.device) if mode == "e2e_pie_ppo" else None

        algorithm_class = resolve_callable(self.alg_cfg.pop("class_name"))
        return algorithm_class(
            policy,
            storage,
            self.env.num_envs,
            device=self.device,
            symmetry=symmetry,
            height_scan_weights=height_scan_weights,
            **self.alg_cfg,
            multi_gpu_cfg=self.multi_gpu_cfg,
        )

    def load_teacher(self, path: str) -> None:
        """Load Stage 1 Oracle Teacher weights into Stage 2 Vision Student."""
        if not isinstance(self.alg.policy, ActorCriticVisionParkour):
            raise TypeError("load_teacher is only valid for ActorCriticVisionParkour policies.")
        loaded = torch.load(path, weights_only=False, map_location=self.device)
        state = loaded["model_state_dict"] if isinstance(loaded, dict) and "model_state_dict" in loaded else loaded
        self.alg.policy.load_teacher_weights(state)
        print(f"[INFO] Loaded Vision Parkour Stage 1 Teacher weights from: {path}", flush=True)

    def _checkpoint_state(self, infos: dict | None) -> dict[str, Any]:
        state = super()._checkpoint_state(infos)
        state["vision_mode"] = self.alg.mode
        state["use_vision_student"] = bool(self.alg.policy.use_vision_student)
        state["update_step"] = int(self.alg._update_step)
        state["learning_rate"] = float(self.alg.learning_rate)
        raw_env = getattr(self.env, "unwrapped", self.env)
        terrain = getattr(getattr(raw_env, "scene", None), "terrain", None)
        if terrain is not None and hasattr(terrain, "terrain_levels"):
            state["terrain_levels"] = terrain.terrain_levels.detach().cpu().clone()
            state["terrain_types"] = terrain.terrain_types.detach().cpu().clone()
        return state

    def _load_checkpoint_state(self, loaded_dict: dict[str, Any], load_optimizer: bool) -> dict | None:
        warmstart = os.environ.get("LOPE_WARMSTART_WEIGHTS_ONLY") == "1"
        if warmstart:
            self.alg.policy.load_state_dict(loaded_dict["model_state_dict"], strict=False)
            self.current_learning_iteration = 0
            self.alg._update_step = 0
            print("[INFO] Warm-started Vision Parkour weights only (optimizer & iter reset to 0).", flush=True)
            return loaded_dict.get("infos")
        # Support loading Stage 1 teacher checkpoint directly into Stage 2 student when requested via --checkpoint
        if (
            self.alg.mode == "student_dagger"
            and isinstance(self.alg.policy, ActorCriticVisionParkour)
            and not loaded_dict.get("use_vision_student", False)
        ):
            self.alg.policy.load_teacher_weights(loaded_dict["model_state_dict"])
            self.current_learning_iteration = 0
            self.alg._update_step = 0
            print("[INFO] Loaded Stage 1 Teacher checkpoint into Stage 2 Vision Student.", flush=True)
            return loaded_dict.get("infos")
        resumed = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        if load_optimizer and resumed and "optimizer_state_dict" in loaded_dict:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            if self.alg.optimizer.param_groups:
                self.alg.learning_rate = float(self.alg.optimizer.param_groups[0]["lr"])
                if self.alg.mode == "e2e_pie_ppo":
                    self.alg.vision_learning_rate = self.alg._compute_vision_lr(self.alg.learning_rate)
        if resumed:
            self.current_learning_iteration = int(loaded_dict.get("iter", 0))
            self.alg._update_step = int(loaded_dict.get("update_step", self.current_learning_iteration))
        return loaded_dict.get("infos")

    def _make_exporter(self):
        from .exporter import OnnxVisionE2EExporter, OnnxVisionStudentExporter

        if isinstance(self.alg.policy, ActorCriticVisionE2E):
            return OnnxVisionE2EExporter(self.alg.policy)
        return OnnxVisionStudentExporter(self.alg.policy)

    def export_policy_as_onnx(
        self,
        path: str,
        normalizer: object | None = None,
        filename: str = "policy_vision.onnx",
        verbose: bool = False,
    ) -> None:
        self._make_exporter().export(path=path, filename=filename)

    def export_policy_as_jit(
        self,
        path: str,
        normalizer: object | None = None,
        filename: str = "policy_vision.pt",
        **kwargs: Any,
    ) -> None:
        self._make_exporter().export_jit(path=path, filename=filename)


__all__ = ["VisionParkourRunner"]
