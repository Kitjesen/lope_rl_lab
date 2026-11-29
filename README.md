# lope_rl_lab

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Isaac Lab 3.0](https://img.shields.io/badge/Isaac%20Lab-3.0.0-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Physics: Newton / MJWarp](https://img.shields.io/badge/Physics-Newton%20%2F%20MJWarp-00A8E8)](https://github.com/newton-physics/newton)

Standalone Isaac Lab 3 / Newton package for the **Lope** 12-DoF fixed-foot quadruped (`lope-locomotion-mixed`) trained with **MoE-CTS**.

## Highlights

- **14S RS02 4-Quadrant Delayed Actuators** — Battery-aware motoring/braking envelope (`14.5/16.5 N·m` hip & thigh, `28.0/32.0 N·m` 2:1 calf) with randomized `0–15 ms` control latency.
- **True 90° Triangle-Mesh Terrain** — `convert_to_heightfield = False` across all sub-terrains with exact continuous box-ring stairs (`5–25 cm` risers, randomized `26–30 cm` treads) and `0–35°` slopes.
- **Yaw-Aware Curriculum & Blind Anti-Knock Schedule** — Prevents curved-yaw false demotions (`LopeVelCommand` + `LopeTerrainLevelsCurriculum`) and ramps shin-contact (`> 10 N`, `-1 → -2`) + foot-stumble (`-0.1 → -0.5`) penalties over 5k updates with a `50/50` teacher/student split.
- **Cleaned Self-Collision URDF & Exact 12-DoF Symmetry** — Phantom internal collisions removed (`self_collision = True`) with exact sagittal `FR↔FL / RR↔RL` mirror augmentation.
- **Crisp Two-Tone Playback & Export** — Flat-shaded tread/riser + dark edge overlay in `play.py`, plus TorchScript (`policy.pt`) and ONNX (`policy.onnx`) export.

## Architecture

```mermaid
flowchart LR
    SIM["Newton / MJWarp<br/>16,384 envs · 200 Hz · 90° Mesh"] -->|"45-D x 10 frames"| SE["Student Encoder (50%)"]
    SIM -->|"275-D Privileged"| TE["Teacher Encoder (50%)"]
    TE -.->|"Distill"| SE
    SE & TE -->|"32-D Latent"| MOE["8-Expert MoE Actor"]
    MOE -->|"12 Joint Targets (50 Hz)"| ACT["RS02 Delayed Actuator"]
    ACT --> SIM
```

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

# Full training (16,384 envs, 100k updates)
python scripts/rsl_rl/launch.py train --num-envs 16384 --updates 100000 --seed 42 --run-name lope-locomotion --execute

# Resume from checkpoint (--updates = remaining budget up to 100,000; add LOPE_ALLOW_CONTRACT_MIGRATION=1 if migrating curriculum/rewards)
python scripts/rsl_rl/launch.py train \
  --resume --checkpoint /abs/path/to/model_22501.pt \
  --num-envs 16384 --updates 77499 --seed 42 --run-name lope-resume --execute

# Playback with crisp 90° stairs video + TorchScript / ONNX export
python scripts/rsl_rl/launch.py play \
  --checkpoint /abs/path/to/model_23001.pt \
  --terrain stairs_up --level 5 --num-envs 4 --video --video-length 600 --execute
```

## Key Specs

| Item | Value |
| --- | --- |
| **Robot** | 12-DoF fixed-foot quadruped (`13.33 kg`, `self_collision = True`, stand `0.295 m` / target `0.300 m`, hip `0.360 m`) |
| **Actuators** | `RS02Actuator` @ 14S: hip/thigh `14.5/16.5 N·m` (`Kp=40, Kd=0.8`), calf 2:1 `28.0/32.0 N·m` (`Kp=60, Kd=1.5`), delay `0–3` steps |
| **Obs / Action** | Policy `450` (`10×45` frame-major) · Critic `275` (`88` proprio/forces + `187` height scan) · Actions `12` (`FR, FL, RR, RL`) |
| **Policy & PPO** | 8-expert MoE-CTS (`latent=32`), `[512, 256, 128]`, `50/50` teacher/student, `entropy_coef = 0.005`, `24` rollout steps |
| **Terrain & Speed** | `10×20` grid (`9 m` tiles), 9 terrains, stairs `5–25 cm` (`26–30 cm` randomized treads), slopes `0–35°`, flat speed up to `-4.5..4.2 m/s`, stairs `±1.0 m/s` |

## Training Results (`lope-locomotion-mixed`, 17,001 updates)

- **Overall Convergence** (RTX 5090, 16,384 envs, `4.47 s/iter`, `non_finite = 0`): `Mean reward = 40.72` (Teacher `42.84` / Student `36.66`), episode length `1154.7 / 1250`, timeout survival `83.1%`.
- **All 9 Terrains Reach Max Level (L9)**: overall `mean_level = 6.05`, GB 26–30 cm `stairs_up = 6.11` (`L7+` `44.2%`, `L9` `7.4%`), `stairs_down = 6.11`, `obstacles = 5.83`, `small_squares = 6.34`, velocity tracking `1.443` (`vx` up to `2.20 m/s` on flat).
- **Blind Anti-Knock Progression** (32 envs × 360 steps on L7 ~20 cm GB stairs, pure-blind Student): front-calf knocks `> 10 N` dropped `-27.8%` (`9.68% → 6.99%`), foot stumbles dropped `-30.3%` (`2.38% → 1.66%`), forward climb speed rose `0.627 → 0.660 m/s`.
- **Deployment Parity (`policy.onnx` / `policy.pt`)**: PyTorch vs TorchScript `max_abs_diff = 0.0`, PyTorch vs ONNX Runtime `3.28e-7 ~ 3.34e-6`.
- **Branches**:
  - `main`: Pure-blind 9-terrain mixed locomotion (`lope-locomotion-mixed`)
  - `feat/lope-climb-high-platform`: Dedicated 26-level (`10 → 85 cm`, `3 cm`/level) pure-blind high-platform climbing task (`lope-climb-high-platform`)

## Tests & Docs

```bash
python -m unittest discover -s tests -v
```

- Full technical specification: [docs/lope.md](docs/lope.md)
- Asset provenance & notices: [THIRD_PARTY.md](source/lope_rl_lab/lope_rl_lab/assets/data/THIRD_PARTY.md)
