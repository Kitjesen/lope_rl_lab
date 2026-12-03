"""Standalone deployment smoke & parity check for lope_climb_v5p16_3501."""
import json
from pathlib import Path
import numpy as np

BUNDLE = Path(__file__).resolve().parent
MANIFEST = json.loads((BUNDLE / "deploy_manifest.json").read_text(encoding="utf-8"))

JOINT_NAMES = list(MANIFEST["joint_names"])
DEFAULT_Q = np.asarray([MANIFEST["standing_pose_rad"][j] for j in JOINT_NAMES], dtype=np.float32)
ACTION_SCALE = np.asarray(
    [
        MANIFEST["action_scale_rad"]["hip" if "_hip_" in j else ("thigh" if "_thigh_" in j else "calf")]
        for j in JOINT_NAMES
    ],
    dtype=np.float32,
)
CLIP_LOW = np.asarray([MANIFEST["soft_action_clips_rad"][j][0] for j in JOINT_NAMES], dtype=np.float32)
CLIP_HIGH = np.asarray([MANIFEST["soft_action_clips_rad"][j][1] for j in JOINT_NAMES], dtype=np.float32)
FRAME_DIM = int(MANIFEST["frame_dim"])
HIST_LEN = int(MANIFEST["history_length"])
POLICY_DIM = int(MANIFEST["policy_input_dim"])


def build_frame(
    ang_vel_b: np.ndarray,
    proj_gravity_b: np.ndarray,
    cmd_vx_vy_wz: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
    prev_action: np.ndarray,
) -> np.ndarray:
    """Build one 45-dim scaled observation frame matching training exactly."""
    ang = np.clip(ang_vel_b, -100.0, 100.0) * 0.25
    grav = np.clip(proj_gravity_b, -100.0, 100.0)
    cmd = np.clip(cmd_vx_vy_wz * np.array([0.5, 1.0, 1.0], dtype=np.float32), -100.0, 100.0)
    q_rel = np.clip(q - DEFAULT_Q, -100.0, 100.0)
    dq_rel = np.clip(dq, -100.0, 100.0) * 0.05
    act = np.clip(prev_action, -100.0, 100.0)
    frame = np.concatenate([ang, grav, cmd, q_rel, dq_rel, act]).astype(np.float32)
    assert frame.shape == (FRAME_DIM,)
    return frame


def action_to_joint_targets(raw_action: np.ndarray) -> np.ndarray:
    """Convert raw 12-dim network output into clipped joint position targets (rad)."""
    return np.clip(DEFAULT_Q + ACTION_SCALE * raw_action, CLIP_LOW, CLIP_HIGH)


class FrameHistoryBuffer:
    """10-frame ring buffer in frame_major_current_last order ([1, 450])."""

    def __init__(self) -> None:
        self.buf = np.zeros((HIST_LEN, FRAME_DIM), dtype=np.float32)
        self.initialized = False

    def reset(self, first_frame: np.ndarray) -> np.ndarray:
        self.buf[:] = first_frame[None, :]
        self.initialized = True
        return self.buf.reshape(1, POLICY_DIM)

    def push(self, frame: np.ndarray) -> np.ndarray:
        if not self.initialized:
            return self.reset(frame)
        self.buf[:-1] = self.buf[1:]
        self.buf[-1] = frame
        return self.buf.reshape(1, POLICY_DIM)


def main() -> None:
    rng = np.random.default_rng(20261203)
    samples = {
        "zeros": np.zeros((1, POLICY_DIM), dtype=np.float32),
        "rand_0.5": (rng.standard_normal((1, POLICY_DIM)) * 0.5).astype(np.float32),
    }

    out_onnx = {}
    out_jit = {}
    tested = []

    onnx_path = BUNDLE / "policy.onnx"
    if onnx_path.is_file():
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            for k, x in samples.items():
                out_onnx[k] = sess.run(["actions"], {"obs": x})[0][0]
            tested.append("onnxruntime")
        except ImportError:
            print("[ONNX Runtime] skipped (onnxruntime not installed)")

    jit_path = BUNDLE / "policy.pt"
    if jit_path.is_file():
        try:
            import torch

            jit_mod = torch.jit.load(str(jit_path), map_location="cpu").eval()
            with torch.inference_mode():
                for k, x in samples.items():
                    out_jit[k] = jit_mod(torch.from_numpy(x)).numpy()[0]
            tested.append("torchscript")
        except ImportError:
            print("[TorchScript] skipped (torch not installed)")

    if out_onnx and out_jit:
        for k in samples:
            diff = float(np.max(np.abs(out_onnx[k] - out_jit[k])))
            print(f"[ONNX vs TorchScript] {k}: max_abs_diff = {diff:.2e}")
            assert diff < 1e-4, f"Parity mismatch on {k}: {diff}"

    buf = FrameHistoryBuffer()
    frame0 = build_frame(
        ang_vel_b=np.zeros(3, dtype=np.float32),
        proj_gravity_b=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        cmd_vx_vy_wz=np.zeros(3, dtype=np.float32),
        q=DEFAULT_Q.copy(),
        dq=np.zeros(12, dtype=np.float32),
        prev_action=np.zeros(12, dtype=np.float32),
    )
    obs0 = buf.push(frame0)
    ref = out_onnx.get("zeros", out_jit.get("zeros", np.zeros(12, dtype=np.float32)))
    print(f"Sample obs shape={obs0.shape}, q_target(stand)={np.round(action_to_joint_targets(ref), 4).tolist()}")
    print("VERIFIED_BACKENDS:", tested)


if __name__ == "__main__":
    main()
