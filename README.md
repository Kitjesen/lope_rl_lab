# lope_rl_lab

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Isaac Lab 3.0](https://img.shields.io/badge/Isaac%20Lab-3.0.0-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Physics: Newton / MJWarp](https://img.shields.io/badge/Physics-Newton%20%2F%20MJWarp-00A8E8)](https://github.com/newton-physics/newton)
[![Latest Release](https://img.shields.io/github/v/release/Kitjesen/lope_rl_lab?label=ONNX%20Release&color=10B981)](https://github.com/Kitjesen/lope_rl_lab/releases)

Standalone Isaac Lab 3 / Newton training and real-robot deployment framework for the **Lope** 12-DoF fixed-foot quadruped (`13.33 kg`, `14S RS02`), trained end-to-end with **MoE-CTS** for **pure-blind** proprioceptive deployment (`450-D → 12-D` at `50 Hz`, IMU + 12 joint encoders only — zero cameras or LiDAR at inference).

---

## Pretrained Model Releases (Ready for Real-Robot Deployment)

Both best-performing pure-blind policies share the **exact same `450-D → 12-D` ONNX contract, `STANDING_POSE`, joint order, and PD gains**, enabling zero-reset hot-switching on real hardware (RK3588 + 14S RS02):

| Release | Policy Role | Key Verified Performance | Download Bundle |
| --- | --- | --- | --- |
| **[`v5.16-climb-100cm-3501`](https://github.com/Kitjesen/lope_rl_lab/releases/tag/v5.16-climb-100cm-3501)**<br>*(Latest · 3,501 iters)* | **Pure-Blind High-Platform Climb (30–100 cm)** & **3D Box Up/Down (50–80 cm)** | **`160/160 (100%)`** across `60 / 90 / 95 / 100 cm` (0 falls); `6/6` single-wall `50–100 cm` & `4/4` box up+down `50–80 cm` | [`policy.onnx`](https://github.com/Kitjesen/lope_rl_lab/releases/download/v5.16-climb-100cm-3501/policy.onnx) · [`policy.pt`](https://github.com/Kitjesen/lope_rl_lab/releases/download/v5.16-climb-100cm-3501/policy.pt) · [`deploy_manifest.json`](https://github.com/Kitjesen/lope_rl_lab/releases/download/v5.16-climb-100cm-3501/deploy_manifest.json) |
| **[`v2.0-locomotion-17001`](https://github.com/Kitjesen/lope_rl_lab/releases/tag/v2.0-locomotion-17001)**<br>*(17,001 iters)* | **Pure-Blind All-9-Terrain Locomotion** (Flat, 20 cm GB Stairs, 35° Slopes, Blocks) | All 9 terrains reach **`L9`** (`mean_level = 6.05`); `20 cm` GB 90° stairs up/down & `35°` slopes 0 falls; flat up to `2.20 m/s` | [`policy.onnx`](https://github.com/Kitjesen/lope_rl_lab/releases/download/v2.0-locomotion-17001/policy.onnx) · [`policy.pt`](https://github.com/Kitjesen/lope_rl_lab/releases/download/v2.0-locomotion-17001/policy.pt) · [`deploy_manifest.json`](https://github.com/Kitjesen/lope_rl_lab/releases/download/v2.0-locomotion-17001/deploy_manifest.json) |

> Full hardware calibration, zero-pose specs, SHA-256 verification, and 450-D inference code: **[docs/deployment_and_zero_pose.md](docs/deployment_and_zero_pose.md)**

---

## Test Video Showcase

### 1. Pure-Blind 1.00 m High-Platform Climb & 3D Box Up/Down (`v5.16-climb-100cm-3501`)

All clips run the **pure-blind Student policy** (`10 × 45-D` proprioceptive history only, zero depth/LiDAR) on crisp 90° walls and boxes.

| Pure-Blind Single-Wall Climb (`50 → 100 cm`, 6/6, 0 falls) | Pure-Blind 3D Box Up + Top Trot + Down (`50 → 80 cm`, 4/4, 0 falls) |
| :---: | :---: |
| ![Lope v5.16 pure-blind climb 50 to 100 cm](docs/media/demo_climb_v5p16_50_to_100cm.gif) | ![Lope v5.16 pure-blind 3D box up and down 50 to 80 cm](docs/media/demo_box_up_down_v5p16_50_to_80cm.gif) |

![Lope v5.16 HD test video keyframe showcase](docs/media/lope_climb_v5p16_showcase_sheet.png)

#### Verified Climb Benchmarks (`v5.16`, `model_3501.pt`, 40 envs/height = 160 envs, 0 falls)

| Platform Height | Ratio to Standing Height (`0.295 m`) | Success Rate | Time-to-Summit (`tts`) | Wall Recoil | Falls |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`60 cm`** | `2.03×` | **`100%` (`40/40`)** | `1.35 s` | `6 cm` | `0` |
| **`90 cm`** | `3.05×` | **`100%` (`40/40`)** | `1.47 s` | `10 cm` | `0` |
| **`95 cm`** | `3.22×` | **`100%` (`40/40`)** | `1.62 s` | `11 cm` | `0` |
| **`100 cm`** | **`3.39×`** | **`100%` (`40/40`)** | `1.84 s` | `15 cm` | `0` |

### 2. Pure-Blind All-9-Terrain Locomotion (`v2.0-locomotion-17001`)

| Flat Omnidirectional Gait (`1.15 m/s` + yaw + strafe) | L7 GB-Standard 90° Stairs Up (`~20 cm` risers, `26–30 cm` treads) |
| :---: | :---: |
| ![Flat omnidirectional gait](docs/media/demo_flat_gait.gif) | ![L7 stairs up](docs/media/demo_stairs_up_L7.gif) |

| L7 GB-Standard 90° Stairs Down (`~20 cm` risers) | L7 Dense Stepping Blocks (`small_squares`, 0 falls) |
| :---: | :---: |
| ![L7 stairs down](docs/media/demo_stairs_down_L7.gif) | ![L7 stepping blocks](docs/media/demo_stepping_blocks_L7.gif) |

![All 9 terrains overview](docs/media/lope_all9_terrains_overview.png)

### 3. Full-Resolution 1080p @ 50 fps HD Test Videos (GitHub Release Assets)

| Test Video (1080p MP4) | Model | Scenario & Result | Direct Download |
| --- | --- | --- | --- |
| `lope_climb_v5p16_3501_student_blind_50_to_100cm.mp4` | `v5.16` | Pure-blind `50 / 70 / 80 / 90 / 95 / 100 cm` single wall (`6/6`, 0 falls) | [Download MP4 (9.0 MB)](https://github.com/Kitjesen/lope_rl_lab/releases/download/v5.16-climb-100cm-3501/lope_climb_v5p16_3501_student_blind_50_to_100cm.mp4) |
| `lope_climb_v5p16_3501_box_up_down_50_to_80cm.mp4` | `v5.16` | Pure-blind `50 / 60 / 70 / 80 cm` 3D box UP + TOP TROT + DOWN (`4/4`, 0 falls) | [Download MP4 (8.8 MB)](https://github.com/Kitjesen/lope_rl_lab/releases/download/v5.16-climb-100cm-3501/lope_climb_v5p16_3501_box_up_down_50_to_80cm.mp4) |
| `01_flat_omnidirectional.mp4` | `v2.0` | Pure-blind flat omnidirectional gait (`1.15 m/s` + yaw + strafe, 0 falls) | [Download MP4 (2.9 MB)](https://github.com/Kitjesen/lope_rl_lab/releases/download/v2.0-locomotion-17001/01_flat_omnidirectional.mp4) |
| `02_stairs_up_L7_20cm_gb.mp4` | `v2.0` | Pure-blind L7 `20 cm` GB-standard 90° stairs UP (0 falls) | [Download MP4 (9.3 MB)](https://github.com/Kitjesen/lope_rl_lab/releases/download/v2.0-locomotion-17001/02_stairs_up_L7_20cm_gb.mp4) |
| `03_stairs_down_L7_20cm_gb.mp4` | `v2.0` | Pure-blind L7 `20 cm` GB-standard 90° stairs DOWN (0 falls) | [Download MP4 (6.9 MB)](https://github.com/Kitjesen/lope_rl_lab/releases/download/v2.0-locomotion-17001/03_stairs_down_L7_20cm_gb.mp4) |
| `04_slope_up_L7_28deg.mp4` | `v2.0` | Pure-blind L7 `28°` steep slope UP (0 falls) | [Download MP4 (2.3 MB)](https://github.com/Kitjesen/lope_rl_lab/releases/download/v2.0-locomotion-17001/04_slope_up_L7_28deg.mp4) |
| `07_wave_terrain_L7.mp4` | `v2.0` | Pure-blind L7 wave terrain (0 falls) | [Download MP4 (8.9 MB)](https://github.com/Kitjesen/lope_rl_lab/releases/download/v2.0-locomotion-17001/07_wave_terrain_L7.mp4) |

---

## Robot Zero Pose (`q = 0`), Mechanical Fold Stop & Default Standing Pose

![Lope URDF Zero Pose vs Mechanical Fold Stop vs Standing Pose](docs/media/lope_zero_vs_standing_pose.png)

- **1. URDF 数学零位 (`q = 0` 全 12 关节为 0)**：趴卧紧折态（`base_z = 0.050 m`，足宽 `0.303 m`）。髋关节水平无内收；四条大腿**水平直伸向后 (`-X`)** 与机身平行；四条小腿紧贴大腿**向前折叠**。
  > **重要标定提示**：URDF 小腿机械硬限位为右腿 **`[+0.40, +2.10] rad`**、左腿 **`[-2.10, -0.40] rad`**。数学零位 `q_calf = 0` 位于机械止挡内侧 `0.40 rad (22.9°)`，实机无法压到 `0`。
- **2. 机械最紧折叠止挡位（实机归零参考位）**：`hip = 0, thigh = 0, calf = ±0.40 rad`（右腿 `+0.40`，左腿 `-0.40`，`base_z = 0.123 m`）。上电将小腿压至机械折叠止挡标定时，**编码器应写入 `±0.40 rad` 而非 `0`**。
- **3. 默认站姿 `STANDING_POSE`（策略推理参考位 `default_q`）**：腹底高 **`0.295 m`**（髋高 `0.355 m`，膝角 `97.7°`，站距 `0.2517 m`，足底球心正对髋轴 `X = ±0.1842 m`）。

| 序号 | 关节名 | URDF 轴向 | `q=0` | 折叠止挡 (rad) | 默认站姿 `default_q` (rad) | URDF 硬限位 (rad) | 0.9 软限位 (rad) | `scale` | `Kp / Kd` |
| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `fr_hip_joint` | `(-1,0,0)` | `0` | `0.000` | `-0.080000` | `[-1.050, +1.050]` | `[-0.945, +0.945]` | `0.15` | `40 / 0.8` |
| 1 | `fr_thigh_joint` | `(0,+1,0)` | `0` | `0.000` | `-0.817523` | `[-3.141, +1.919]` | `[-2.888, +1.666]` | `0.20` | `40 / 0.8` |
| 2 | `fr_calf_joint` | `(0,+1,0)` | `0*` | `+0.400` | `+1.315942` | `[+0.400, +2.100]` | `[+0.485, +2.015]` | `0.20` | `60 / 1.5` |
| 3 | `fl_hip_joint` | `(-1,0,0)` | `0` | `0.000` | `+0.080000` | `[-1.050, +1.050]` | `[-0.945, +0.945]` | `0.15` | `40 / 0.8` |
| 4 | `fl_thigh_joint` | `(0,-1,0)` | `0` | `0.000` | `+0.817523` | `[-1.919, +3.141]` | `[-1.666, +2.888]` | `0.20` | `40 / 0.8` |
| 5 | `fl_calf_joint` | `(0,-1,0)` | `0*` | `-0.400` | `-1.315942` | `[-2.100, -0.400]` | `[-2.015, -0.485]` | `0.20` | `60 / 1.5` |
| 6 | `rr_hip_joint` | `(+1,0,0)` | `0` | `0.000` | `+0.080000` | `[-1.050, +1.050]` | `[-0.945, +0.945]` | `0.15` | `40 / 0.8` |
| 7 | `rr_thigh_joint` | `(0,+1,0)` | `0` | `0.000` | `-0.817523` | `[-3.141, +1.919]` | `[-2.888, +1.666]` | `0.20` | `40 / 0.8` |
| 8 | `rr_calf_joint` | `(0,+1,0)` | `0*` | `+0.400` | `+1.315942` | `[+0.400, +2.100]` | `[+0.485, +2.015]` | `0.20` | `60 / 1.5` |
| 9 | `rl_hip_joint` | `(+1,0,0)` | `0` | `0.000` | `-0.080000` | `[-1.050, +1.050]` | `[-0.945, +0.945]` | `0.15` | `40 / 0.8` |
| 10 | `rl_thigh_joint` | `(0,-1,0)` | `0` | `0.000` | `+0.817523` | `[-1.919, +3.141]` | `[-1.666, +2.888]` | `0.20` | `40 / 0.8` |
| 11 | `rl_calf_joint` | `(0,-1,0)` | `0*` | `-0.400` | `-1.315942` | `[-2.100, -0.400]` | `[-2.015, -0.485]` | `0.20` | `60 / 1.5` |

> 完整实机部署契约（`450-D` 观测顺序、`cmd_vx × 0.5`、`14S RS02` 电机约束与双技能热切换）：**[docs/deployment_and_zero_pose.md](docs/deployment_and_zero_pose.md)**

---

## Training Results (`lope-locomotion-mixed`, 17,001 updates)

Trained on a single RTX 5090 (`16,384` parallel Newton/MJWarp envs, `4.47 s/iter`, `~88k steps/s`, `non_finite = 0`):

- **Overall Convergence**: `Mean reward = 40.72` (Teacher `42.84` / Student `36.66`), mean episode length `1154.7 / 1250`, timeout survival `83.1%`, velocity tracking reward `1.443` (`vx` up to `2.20 m/s` on flat).
- **All 9 Terrains Reach Maximum Difficulty (`L9`)**:

| Sub-Terrain | Mean Level (0–9) | `L7+` Ratio | `L9` Ratio | Up / Down Rate | L7 Blind Demo (Falls) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `flat` | `6.06` | `49.9%` | `17.9%` | `94.3% / 5.7%` | `0` |
| `stairs_up` (`5–25 cm`, `26–30 cm` treads) | **`6.11`** | **`44.2%`** | `7.4%` | `35.5% / 22.0%` | `0` |
| `stairs_down` (`5–25 cm`, `26–30 cm` treads) | **`6.11`** | **`48.9%`** | `10.0%` | `68.6% / 23.1%` | `0` |
| `slope_up` (`0–35°`) | `6.13` | `51.8%` | `20.5%` | `73.4% / 4.2%` | `0` |
| `slope_down` (`0–35°`) | `5.88` | `47.3%` | `17.7%` | `96.4% / 3.2%` | `0` |
| `rough_slope` (`0–35°`) | `5.88` | `47.6%` | `16.1%` | `87.6% / 5.6%` | `0` |
| `wave` (`10–28 cm` amp) | `6.09` | `49.1%` | `14.3%` | `69.1% / 23.4%` | `0` |
| `small_squares` | **`6.34`** | **`56.3%`** | `15.5%` | `58.5% / 13.8%` | `0` |
| `obstacles` (`±5–27.5 cm` blocks/pits) | `5.83` | `36.2%` | `5.1%` | `48.1% / 36.0%` | `1` (blind cliff edge) |

### Blind Stair Anti-Knock Benchmark (L7 `~20 cm` GB Stairs, 32 envs × 360 steps, `cmd_vx = 0.85 m/s`)

| Metric | Before Anti-Knock (`6,501`) | +500 iters (`7,501`) | +1,500 iters (`8,501`) | Teacher Upper Bound (`8,501`) |
| --- | :---: | :---: | :---: | :---: |
| Foot Stumble Rate (`feet_stumble`) | `2.38%` (`62.6 N`) | `2.07%` | **`1.66%`** (`55.4 N`, **-30.3%**) | `0.97%` (`51.4 N`) |
| Front Calf Contact `> 10 N` | `9.68%` | `6.54%` | **`6.99%`** (**-27.8%**) | `0.80%` |
| Mean Forward Climb Speed `mean_vx` | `0.627 m/s` | `0.655 m/s` | **`0.660 m/s`** | `0.652 m/s` |

### Raised Athletic Standing Stance & High-Step Boundary

- **Exact URDF FK Raised Stance**: Standing base height raised from `0.263 m` to **`0.295 m`** (`hip = 0.355 m`, `knee = 97.7°`, walking target `0.300 m`) with zero foot X-offset and full `0.5×–1.5×` reset clearance inside 0.9 soft joint limits.

![Raised athletic standing stance comparison](docs/media/lope_posture_upgrade.png)

- **Pit-to-Block (`-h → +h`) Boundary Evaluation**: Controlled vertical wall test (`20–44 cm`) on the walking policy shows pure-blind locomotion succeeds up to **`30 cm`** (`102%` standing height), while `30–100 cm` dedicated rearing/parkour climbing is solved by **[`v5.16-climb-100cm-3501`](https://github.com/Kitjesen/lope_rl_lab/releases/tag/v5.16-climb-100cm-3501)** (branch [`feat/lope-climb-v5p16`](https://github.com/Kitjesen/lope_rl_lab/tree/feat/lope-climb-v5p16)).

![Pit to block 20-44cm boundary test](docs/media/lope_pit_to_block_boundary.png)

---

## Highlights & Architecture

- **14S RS02 4-Quadrant Delayed Actuators** — Battery-aware motoring/braking envelope (`14.5/16.5 N·m` hip & thigh, `28.0/32.0 N·m` 2:1 calf) with randomized `0–15 ms` control latency.
- **Exact Continuous 90° Triangle-Mesh Terrains** — `convert_to_heightfield = False` across all sub-terrains with watertight continuous box-ring stairs (`5–25 cm` risers, `26–30 cm` GB treads) and vertical climb walls up to `1.00 m`.
- **Sim2Real Hardening** — Contact-gated `feet_slide` penalty, friction floor `0.25–2.0`, per-episode norm-preserving IMU mounting tilt bias (`±0.04 rad ≈ ±2.3°`), and smooth linear velocity curriculum interpolation.
- **Deployment Parity** — Stateless `policy.onnx` and `policy.pt` (`frame_major_current_last` `[1, 450] → [1, 12]`), verified `max_abs_diff = 0.0` (TorchScript) and `< 8.2e-6` (ONNX Runtime).

```mermaid
flowchart LR
    SIM["Newton / MJWarp<br/>16,384 envs · 200 Hz · 90° Mesh"] -->|"45-D x 10 frames"| SE["Student Encoder (50%)"]
    SIM -->|"275-D Privileged"| TE["Teacher Encoder (50%)"]
    TE -.->|"Distill"| SE
    SE & TE -->|"32-D Latent"| MOE["8-Expert MoE Actor"]
    MOE -->|"12 Joint Targets (50 Hz)"| ACT["RS02 Delayed Actuator"]
    ACT --> SIM
```

---

## Quick Start

Requires a configured Linux Isaac Lab 3.0 / Newton Python 3.12 environment (with `go2_rl_lab` installed).

```bash
git clone https://github.com/Kitjesen/lope_rl_lab.git
cd lope_rl_lab
uv pip install --no-deps -e source/rsl_rl -e source/lope_rl_lab
```

> `launch.py` prints a dry-run JSON plan by default; pass `--execute` to run.

```bash
# Smoke test (32 envs, 2 updates)
python scripts/rsl_rl/launch.py train --num-envs 32 --updates 2 --seed 42 --run-name lope-smoke --execute

# Full mixed-terrain locomotion training (16,384 envs, 100k updates)
python scripts/rsl_rl/launch.py train --num-envs 16384 --updates 100000 --seed 42 --run-name lope-locomotion --execute

# Playback with crisp 90° mesh video + TorchScript / ONNX export
python scripts/rsl_rl/launch.py play \
  --checkpoint /abs/path/to/model_17001.pt \
  --terrain stairs_up --level 7 --num-envs 4 --video --video-length 600 --execute
```

## Key Specs & Branches

| Item | Value |
| --- | --- |
| **Robot** | 12-DoF fixed-foot quadruped (`13.33 kg`, `self_collision = True`, stand `0.295 m`, hip `0.355 m`, URDF `939b56e9`) |
| **Actuators** | `RS02Actuator` @ 14S: hip/thigh `14.5/16.5 N·m` (`Kp=40, Kd=0.8`), calf 2:1 `28.0/32.0 N·m` (`Kp=60, Kd=1.5`), delay `0–15 ms` |
| **Obs / Action** | Policy `450` (`10×45` frame-major, newest last, `cmd_vx × 0.5`) · Actions `12` (`FR, FL, RR, RL`) |
| **Policy & PPO** | 8-expert MoE-CTS (`latent=32`), `[512, 256, 128]`, `50/50` teacher/student, `entropy_coef = 0.005`, `24` rollout steps |
| **Branches** | `main` (9-terrain locomotion `v2.0`) · [`feat/lope-climb-v5p16`](https://github.com/Kitjesen/lope_rl_lab/tree/feat/lope-climb-v5p16) (pure-blind `1.00 m` climb `v5.16`) · [`feat/lope-climb-v5-blind-ppo`](https://github.com/Kitjesen/lope_rl_lab/tree/feat/lope-climb-v5-blind-ppo) (v5.10 blind climb) · [`feat/lope-vision-single-stage`](https://github.com/Kitjesen/lope_rl_lab/tree/feat/lope-vision-single-stage) (depth-vision parkour) |

## Tests & Documentation

```bash
python -m unittest discover -s tests -v
```

- **Real-Robot Deployment, Zero Pose & Hardware Calibration**: [docs/deployment_and_zero_pose.md](docs/deployment_and_zero_pose.md)
- **Climb v5.16 Bundle Guide & Manifest**: [deploy/lope_climb_v5p16_3501/DEPLOYMENT_GUIDE.md](deploy/lope_climb_v5p16_3501/DEPLOYMENT_GUIDE.md) · [deploy_manifest.json](deploy/lope_climb_v5p16_3501/deploy_manifest.json)
- **Locomotion v2.0 Bundle Guide & Manifest**: [deploy/lope_v2_tall295_17001/DEPLOYMENT_GUIDE.md](deploy/lope_v2_tall295_17001/DEPLOYMENT_GUIDE.md) · [deploy_manifest.json](deploy/lope_v2_tall295_17001/deploy_manifest.json)
- **Full Training & MDP Technical Spec**: [docs/lope.md](docs/lope.md)
- **Asset Provenance & Notices**: [THIRD_PARTY.md](source/lope_rl_lab/lope_rl_lab/assets/data/THIRD_PARTY.md)
