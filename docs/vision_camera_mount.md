# Lope Vision Camera Mount & FOV Engineering Spec / 前置深度相机安装与视场规范

## 1. Selected Configuration / 选型结论

- **Sensor / 传感器**: Intel RealSense D435i (`90 mm W × 25 mm H × 25 mm D`, `87° H × 58° V`)
- **Primary Mount / 主选方案**: **Scheme A · Forehead Brow Mount（额头前眉支架）**
  - `base_link` frame position (front lens center): **`(+0.195, 0.000, +0.145) m`** (`+195, 0, +145 mm`)
  - Pitch / 下倾角: **`25.0°` downward** (`+4°` top ray, `-25°` optical axis, `-54°` bottom ray)
  - Verification / 干涉校验: **`body_clash = 0`**, **`fov_occl = 0`**, minimum STL clearance **`22.1 mm`** (`+32.0 mm` vertical clearance above front RS02 hip motors)
  - Ground coverage (standing `H_base = 295 mm`, lens height `H_gnd = 440 mm`): near ground visible edge at **`x = +515 mm`** (**`331 mm`** ahead of front foot centers), optical axis intersects ground at **`x = +1139 mm`**
  - Config contract: `VISION_DEPTH_MOUNT_POS_M = (0.195, 0.0, 0.145)`, `VISION_DEPTH_MOUNT_PITCH_DEG = 25.0` in `source/lope_rl_lab/lope_rl_lab/tasks/vision/config.py`

![Lope D435i 4-View CAD & FOV Verification](assets/lope_camera_mount_3d.png)

> Interactive 3D viewer / 交互式 3D 支架与视场预览: [`assets/lope_camera_mount_3d.html`](assets/lope_camera_mount_3d.html)

---

## 2. Measured Lope URDF / STL Geometry / Lope 机身实测包络

All coordinates below are measured directly from full-resolution STL meshes in `source/lope_rl_lab/lope_rl_lab/assets/data/urdf/lope.urdf` in the `base_link` frame at nominal standing pose (`base_link` height `z_ground = 295.0 mm`):

| Component / 部件 | Link / Visual Mesh | X (mm) | Y (mm) | Z (mm) | Key Mechanical Constraint / 结构约束 |
| --- | --- | --- | --- | --- | --- |
| Front panel / 前面板 | `lope_body_front_panel` | `[+131.5, +134.5]` | `[-106.8, +106.8]` | `[-0.3, +128.5]` | Recessed behind protruding front hip motors |
| Upper white shell / 顶部白壳 | `lope_body_upper` | `[-140.0, +145.0]` | `[-112.3, +112.3]` | `[+104.9, +170.3]` | Rigid brow anchor surface for Scheme A bracket |
| Front RS02 hip motors / 前髋电机 | `fr_hip_Link`, `fl_hip_Link` | `[+130.0, +224.2]` | `|y| ∈ [10.1, 85.5]` | `[+19.8, +101.7]` | **Only `20.2 mm` center gap** — cannot fit `90 mm` D435i |
| Front foot centers / 前足接地点 | `fr_foot_Link`, `fl_foot_Link` | `+184.2` | `±125.9` | `-295.0` (sole) | Reference datum for near-field blind zone |

**Why flush front-panel mounting fails / 为什么不能直接贴装在前面板**：
The two front RS02 hip actuators protrude `+90 mm` past the front panel (`x = +130.0 → +224.2 mm`) and leave only **`20.2 mm`** of horizontal clearance along `Y` (`y ∈ [-10.1, +10.1] mm`), whereas the RealSense D435i housing is **`90.0 mm`** wide. Mounting inside the hip corridor causes direct mechanical collision and heavy lower-FOV occlusion.

---

## 3. Mount Scheme Audit / 安装方案对比与零干涉校验

Full-vertex STL collision (`25 × 90 × 25 mm` housing behind lens face) and `87° × 58°` frustum ray-occlusion checks across all front chassis and leg links (`base_link`, `fr/fl_hip_Link`, `fr/fl_thigh_Link`):

| Candidate / 方案 | `base_link` Pos (mm) | Pitch | `H_gnd` (mm) | STL Clash Verts | FOV Occl Verts | Min STL Clear (mm) | Near Ground `x` (mm) | Ahead of Front Toes (mm) | Optical Axis Ground `x` (mm) | Verdict / 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Initial (Rejected / 初版) | `(+200, 0, +80)` | `-25°` | `375` | `36,759` | `21,160` | `0.0` | `+473` | `288` | `+1004` | Reject — collides with both front RS02 hips |
| **Scheme A · Forehead Brow (Primary / 主选)** | **`(+195, 0, +145)`** | **`-25°`** | **`440`** | **`0`** | **`0`** | **`22.1`** | **`+515`** | **`331`** | **`+1139`** | **Selected — zero clash, `+32 mm` above hips, recessed `29 mm` behind hip tips for climb impact safety** |
| Scheme B · Nose Bumper (Alt / 备选) | `(+255, 0, +70)` | `-25°` | `365` | `0` | `0` | `4.1` | `+520` | `336` | `+1038` | Alternative — requires narrow `≤16 mm` center bridge + external front bumper guard (`+31 mm` past hip tips) |

**Engineering trade-off / 工程取舍**：
- **Scheme A** achieves both a **smaller near blind zone** (`331 mm` vs `336 mm`) and **5× larger structural clearance** (`22.1 mm` vs `4.1 mm`) than Scheme B, while staying `29.2 mm` behind the front hip tips (`195.0 < 224.2 mm`) so frontal wall impacts during `85 cm` high-platform climbs hit the hip structure rather than the D435i glass.
- **Scheme B** remains a valid zero-clash backup if a low-profile top canopy payload prevents brow mounting, provided a narrow bridge passes through the `20.2 mm` inter-hip slot and an aluminum roll cage protects the protruding nose.

---

## 4. Depth Camera & Sim2Real Contract / 深度相机与仿真参数契约

| Parameter / 参数 | Value / 数值 | Notes / 说明 |
| --- | --- | --- |
| Resolution & Rate / 分辨率与帧率 | `36 × 64` @ `10 Hz` | Updated every 5 control steps (`50 Hz` policy, `200 Hz` physics) |
| Field of View / 视场角 | `87° H × 58° V` | Pinhole model matching RealSense D435i depth stream (`+4°` to `-54°` vertical) |
| Depth Clipping / 深度截断范围 | `[0.15, 3.00] m` | Normalized to `[-0.5, +0.5]` for neural encoder input |
| Stereo Noise / 深度噪声 | `σ_0 = 0.01 m`, `σ_q = 0.015 m/m²` | Distance-dependent stereo disparity noise + `1.5%` pixel dropout + random holes (`≤ 4 px`) |
| USB Frame Faults / 整帧掉帧与黑屏 | `5%` freeze, `1%` max-range blackout | Per-step whole-frame freeze (`VISION_DEPTH_FREEZE_PROB=0.05`, repeat previous frame) and max-range blackout (`VISION_DEPTH_BLACKOUT_PROB=0.01`) for D435i USB drop resilience |
| Pipeline Latency / 管线延迟 | `0–2` control steps (`0–40 ms`) | Randomized per-episode frame delay |
| Extrinsic Jitter / 安装外参扰动 | `±15 mm` pos, `±0.04 rad` (`±2.3°`) rot | Covers bracket machining tolerance and chassis flex during landing |

---

## 5. Nine-Terrain Depth FOV Sanity Check / 九地形深度视场校验

Rendered directly from the D435i pinhole depth sensor alongside the `21 × 13` (`273-D`) forward-shifted privileged elevation scan across all 9 parkour curriculum terrains (`flat`, `rough_slope`, `stairs_up`, `stairs_down`, `high_platform`, `box_up_down`, `gap`, `stepping_stones`, `discrete_boxes`):

![Lope 9-Terrain D435i Depth Sanity Montage](assets/lope_vision_depth_sanity.png)

- **Near-to-mid horizon balance**: With `-25°` pitch and `+4°` upper ray elevation, vertical obstacles (`high_platform` up to `85 cm`, `box_up_down`, `stairs_up`) remain fully framed during approach while chasms (`gap`, `stepping_stones`, `stairs_down`) become visible `> 33 cm` ahead of the front toes, providing `≥ 3` depth frames (`300 ms`) of lookahead at `1.0 m/s` trot speed.
