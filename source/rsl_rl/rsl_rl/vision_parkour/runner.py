"""Runner for Lope Vision Parkour (Stage 1 Teacher PPO & Stage 2 Depth+GRU Student DAgger/PPO)."""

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
from .modules import ActorCriticVisionParkour
from .storage import VisionRolloutStorage


class VisionParkourRunner(BaseRunner):
    """Construct, train, resume, and play Vision Parkour policies."""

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
        if "depth" in obs.keys():
            sets.append("depth")
        return sets

    def _construct_algorithm(self, obs: TensorDict) -> VisionParkourAlgorithm:
        symmetry_cfg = self.alg_cfg.pop("symmetry_cfg", None)
        symmetry = None
        if symmetry_cfg is not None and symmetry_cfg.get("use_symmetric_augmentation", False):
            symmetry = resolve_callable(symmetry_cfg["symmetry_class"])(self.env)

        policy_class = resolve_callable(self.policy_cfg.pop("class_name"))
        policy: ActorCriticVisionParkour = policy_class(
            obs,
            self.cfg["obs_groups"],
            self.env.num_actions,
            **self.policy_cfg,
        ).to(self.device)

        hidden_dim = policy.depth_encoder.gru_hidden_dim if policy.depth_encoder is not None else None
        storage = VisionRolloutStorage(
            self.env.num_envs,
            self.cfg["num_steps_per_env"],
            obs,
            [self.env.num_actions],
            hidden_dim=hidden_dim,
            device=self.device,
        )
        algorithm_class = resolve_callable(self.alg_cfg.pop("class_name"))
        return algorithm_class(
            policy,
            storage,
            self.env.num_envs,
            device=self.device,
            symmetry=symmetry,
            **self.alg_cfg,
            multi_gpu_cfg=self.multi_gpu_cfg,
        )

    def load_teacher(self, path: str) -> None:
        """Load Stage 1 Oracle Teacher weights into Stage 2 Vision Student."""
        loaded = torch.load(path, weights_only=False, map_location=self.device)
        state = loaded["model_state_dict"] if isinstance(loaded, dict) and "model_state_dict" in loaded else loaded
        self.alg.policy.load_teacher_weights(state)
        print(f"[INFO] Loaded Vision Parkour Stage 1 Teacher weights from: {path}", flush=True)

    def _checkpoint_state(self, infos: dict | None) -> dict[str, Any]:
        state = super()._checkpoint_state(infos)
        state["vision_mode"] = self.alg.mode
        state["use_vision_student"] = bool(self.alg.policy.use_vision_student)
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
            print("[INFO] Warm-started Vision Parkour weights only (optimizer & iter reset to 0).", flush=True)
            return loaded_dict.get("infos")
        # Support loading Stage 1 teacher checkpoint directly into Stage 2 student when requested via --checkpoint
        if self.alg.mode == "student_dagger" and not loaded_dict.get("use_vision_student", False):
            self.alg.policy.load_teacher_weights(loaded_dict["model_state_dict"])
            self.current_learning_iteration = 0
            print("[INFO] Loaded Stage 1 Teacher checkpoint into Stage 2 Vision Student.", flush=True)
            return loaded_dict.get("infos")
        resumed = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        if load_optimizer and resumed and "optimizer_state_dict" in loaded_dict:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        if resumed:
            self.current_learning_iteration = int(loaded_dict.get("iter", 0))
        return loaded_dict.get("infos")

    def export_policy_as_onnx(
        self,
        path: str,
        normalizer: object | None = None,
        filename: str = "policy_vision.onnx",
        verbose: bool = False,
    ) -> None:
        from .exporter import OnnxVisionStudentExporter

        OnnxVisionStudentExporter(self.alg.policy).export(path=path, filename=filename)


__all__ = ["VisionParkourRunner"]
