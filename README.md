# lope_rl_lab

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Isaac Lab 3.0](https://img.shields.io/badge/Isaac%20Lab-3.0.0-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Physics: Newton / MJWarp](https://img.shields.io/badge/Physics-Newton%20%2F%20MJWarp-00A8E8)](https://github.com/newton-physics/newton)

Standalone Isaac Lab 3 / Newton training and deployment framework for the **Lope** 12-DoF fixed-foot quadruped (`lope-locomotion-mixed`), trained end-to-end with **MoE-CTS** for **pure-blind** proprioceptive deployment (`450-D → 12-D` at `50 Hz`, no cameras or LiDAR required at inference).

---

## Live Pure-Blind Policy Showcase

All clips below run the **pure-blind Student policy** (`10 × 45-D` proprioceptive history only, zero height-scan input) on crisp 90° triangle-mesh terrains (`convert_to_heightfield = False`).

| Flat Omnidirectional Gait (`1.15 m/s` + yaw + strafe) | L7 GB-Standard 90° Stairs Up (`~20 cm` risers, `26–30 cm` treads) |
| :---: | :---: |
| ![Flat omnidirectional gait](docs/media/demo_flat_gait.gif) | ![L7 stairs up](docs/media/demo_stairs_up_L7.gif) |

| L7 GB-Standard 90° Stairs Down (`~20 cm` risers) | L7 Dense Stepping Blocks (`small_squares`, 0 falls) |
| :---: | :---: |
| ![L7 stairs down](docs/media/demo_stairs_down_L7.gif) | ![L7 stepping blocks](docs/media/demo_stepping_blocks_L7.gif) |

### All 9 Terrains Overview (L7 Blind Evaluation)

![All 9 terrains overview](docs/media/lope_all9_terrains_overview.png)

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

Ramping shin-contact (`> 10 N`, `-1.0 → -2.0`) and horizontal foot-stumble (`|F_xy| > 4|F_z|`, `-0.1 → -0.5`) penalties with a `50/50` teacher/student split significantly reduced blind front-leg knocks without sacrificing speed:

| Metric | Before Anti-Knock (`6,501`) | +500 iters (`7,501`) | +1,500 iters (`8,501`) | Teacher Upper Bound (`8,501`) |
| --- | :---: | :---: | :---: | :---: |
| Foot Stumble Rate (`feet_stumble`) | `2.38%` (`62.6 N`) | `2.07%` | **`1.66%`** (`55.4 N`, **-30.3%**) | `0.97%` (`51.4 N`) |
| Front Calf Contact `> 10 N` | `9.68%` | `6.54%` | **`6.99%`** (**-27.8%**) | `0.80%` |
| Mean Forward Climb Speed `mean_vx` | `0.627 m/s` | `0.655 m/s` | **`0.660 m/s`** | `0.652 m/s` |

### Raised Athletic Standing Stance & High-Step Boundary

- **Exact URDF FK Raised Stance**: Standing base height raised from `0.263 m` to **`0.295 m`** (`hip = 0.355 m`, `knee = 97.7°`, walking target `0.300 m`) with zero foot X-offset and full `0.5×–1.5×` reset clearance inside 0.9 soft joint limits.

![Raised athletic standing stance comparison](docs/media/lope_posture_upgrade.png)

- **Pit-to-Block (`-h → +h`) Boundary Evaluation**: Controlled vertical wall test (`20–44 cm`) on the walking policy shows pure-blind climbing succeeds up to **`30 cm`** (`102%` standing height), while `≥ 35 cm` requires dedicated rearing/parkour training (see the [`feat/lope-climb-high-platform`](https://github.com/Kitjesen/lope_rl_lab/tree/feat/lope-climb-high-platform) branch, which adds a 26-level `10 → 85 cm` `3 cm`/step curriculum with APEX ratchet progress rewards).

![Pit to block 20-44cm boundary test](docs/media/lope_pit_to_block_boundary.png)

---

## Highlights & Architecture

- **14S RS02 4-Quadrant Delayed Actuators** — Battery-aware motoring/braking envelope (`14.5/16.5 N·m` hip & thigh, `28.0/32.0 N·m` 2:1 calf) with randomized `0–15 ms` control latency.
- **Exact Continuous 90° Triangle-Mesh Stairs** — `convert_to_heightfield = False` across all sub-terrains with watertight continuous box-ring stairs (`5–25 cm` risers, randomized `26–30 cm` building-code treads, avoiding heightfield `0.1 m` quantization).
- **Sim2Real Hardening** — Contact-gated `feet_slide` penalty, friction floor `0.25–2.0`, per-episode norm-preserving IMU mounting tilt bias (`±0.04 rad ≈ ±2.3°`), and smooth linear velocity curriculum interpolation.
- **Deployment Parity** — Stateless `policy.onnx` and `policy.pt` (`frame_major_current_last` `[1, 450] → [1, 12]`), verified `max_abs_diff = 0.0` (TorchScript) and `3.28e-7 ~ 4.77e-6` (ONNX Runtime).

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

# Resume from checkpoint (--updates = remaining budget up to 100,000)
python scripts/rsl_rl/launch.py train \
  --resume --checkpoint /abs/path/to/model_17001.pt \
  --num-envs 16384 --updates 82999 --seed 42 --run-name lope-resume --execute

# Playback with crisp 90° mesh video + TorchScript / ONNX export
python scripts/rsl_rl/launch.py play \
  --checkpoint /abs/path/to/model_17001.pt \
  --terrain stairs_up --level 7 --num-envs 4 --video --video-length 600 --execute
```

## Key Specs

| Item | Value |
| --- | --- |
| **Robot** | 12-DoF fixed-foot quadruped (`13.33 kg`, `self_collision = True`, stand `0.295 m` / target `0.300 m`, hip `0.360 m`) |
| **Actuators** | `RS02Actuator` @ 14S: hip/thigh `14.5/16.5 N·m` (`Kp=40, Kd=0.8`), calf 2:1 `28.0/32.0 N·m` (`Kp=60, Kd=1.5`), delay `0–3` steps |
| **Obs / Action** | Policy `450` (`10×45` frame-major, newest last) · Critic `275` (`88` proprio/forces + `187` height scan) · Actions `12` (`FR, FL, RR, RL`) |
| **Policy & PPO** | 8-expert MoE-CTS (`latent=32`), `[512, 256, 128]`, `50/50` teacher/student, `entropy_coef = 0.005`, `24` rollout steps |
| **Terrain & Speed** | `10×20` grid (`9 m` tiles), 9 terrains, stairs `5–25 cm` (`26–30 cm` randomized treads), slopes `0–35°`, flat up to `-4.5..4.2 m/s`, stairs `±1.0 m/s` |
| **Branches** | `main` (9-terrain mixed locomotion) · [`feat/lope-climb-high-platform`](https://github.com/Kitjesen/lope_rl_lab/tree/feat/lope-climb-high-platform) (26-level `10–85 cm` blind high-platform climb) |

## Tests & Docs

```bash
python -m unittest discover -s tests -v
```

- Full technical specification: [docs/lope.md](docs/lope.md)
- Asset provenance & notices: [THIRD_PARTY.md](source/lope_rl_lab/lope_rl_lab/assets/data/THIRD_PARTY.md)
