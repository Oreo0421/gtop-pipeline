# 3DGS Pipeline: End-to-End Human Rendering

An end-to-end human Gaussian rendering pipeline built on [Animatable Gaussians](https://github.com/lizhe00/AnimatableGaussians) (CVPR 2024) and [HUGS (ml-hugs)](https://github.com/apple/ml-hugs) (CVPR 2024).

Overall workflow: **AMASS motion driving → Animatable Gaussians posed Gaussian generation → HUGS coordinate transform + scene compositing & rendering → Joint data export → SMPL parameter generation**.

---

## Table of Contents

- [Requirements](#requirements)
- [Project Structure](#project-structure)
- [Installation](#installation)
  - [Conda Environment: anim3dgs](#conda-environment-anim3dgs)
  - [Conda Environment: hugs](#conda-environment-hugs)
  - [Fisheye Camera Rendering (Optional)](#fisheye-camera-rendering-optional)
- [Data Preparation](#data-preparation)
- [Full Pipeline Overview](#full-pipeline-overview)
- [Stage Details](#stage-details)
  - [Stage A: Animatable Gaussians — Posed Gaussian Generation](#stage-a-animatable-gaussians--posed-gaussian-generation)
  - [Stage B: Human Coordinate Transform](#stage-b-human-coordinate-transform)
  - [Stage C: Scene + Human Rendering](#stage-c-scene--human-rendering)
  - [Stage D: Joint Data Export](#stage-d-joint-data-export)
- [Camera Generation](#camera-generation)
  - [Overhead / Center Camera from Human Position](#overhead--center-camera-from-human-position)
  - [Four-Direction Camera Shift](#four-direction-camera-shift)
  - [Camera Math Explained](#camera-math-explained)
- [Batch SMPL Parameter Generation](#batch-smpl-parameter-generation)
- [Customization Guide](#customization-guide)
- [FAQ](#faq)

---

## Requirements

| Item | Requirement |
|------|-------------|
| OS | Ubuntu 22.04+ |
| GPU | CUDA 11.7+ compatible (A6000/A6400 recommended) |
| Python | 3.8+ |
| Conda | Miniconda / Anaconda |
| Storage | HDD mounted at `/mnt/data_hdd/` recommended for intermediate results and outputs |

---

## Project Structure

```
3dgs_pipeline/
├── run_full_dataset_generation.sh       # Main entry script
├── README.md                            # Chinese README
├── README_EN.md                         # This file
│
├── animatable_3DGS/
│   └── AnimatableGaussians/             # Animatable Gaussians source code
│       ├── main_avatar_joint.py         # Main inference script (--mode=test)
│       ├── configs/mvhn_<SUBJECT>/      # Per-subject configuration
│       │   └── avatar.yaml
│       ├── smpl_files/smplx/            # SMPL-X model files
│       ├── Data/Pose/AMASS/CMU/omilabpose/  # AMASS motion .npz files
│       └── scripts/trans2smplandjoint/
│           └── batch_process_smpl.py    # Batch SMPL generation script
│
├── ml_hug/
│   └── ml-hugs/                         # HUGS source code
│       ├── hugs/renderer/
│       │   └── render_sequence_from1camera.py  # Single-camera rendering script
│       ├── scripts/
│       │   ├── human_trans/<scene>/<pos>/
│       │   │   └── transform_human_sequence.py # Human coordinate transform
│       │   └── joint_trans/
│       │       └── save_joints_trans_sequence_v2.py  # Joint data export
│       ├── camera/<scene>/<pos>/*.json  # Camera parameter JSON files
│       ├── scripts_camera/generate_camera/scripts_camera_extract/
│       │   ├── set_camera_tx_ty_tz_over_head.py   # Overhead camera generation
│       │   └── shift_camera_4dirs_images_txt.py   # Four-direction camera shift
│       └── data/smpl/                   # SMPL model files
│
├── animatable_dataset/
│   └── scenefixed/<scene>/<scene>.pt    # Scene Gaussian .pt files
│
└── 3dgs_topview/                        # Top-view utilities
```

### Output Directory Structure

```
/mnt/data_hdd/fzhi/
├── human_data/<SUBJECT>/<pose_name>/test_results/
│   └── pca_20_sigma_2.00/
│       ├── posed_gaussians/     # Stage A output: per-frame .ply
│       └── joints/              # Stage A output: per-frame joint .npy
│
├── mid/<SUBJECT>/<pose_name>/<scene>/<pos>/
│   ├── ply/                     # Stage B output: transformed .ply
│   └── pt/                      # Stage B output: transformed .pt
│
└── output/<SUBJECT>/<pose_name>/<scene>/<pos>/
    ├── image/<view_name>/       # Stage C output: rendered images frame_*.png
    ├── joint/                   # Stage D output
    │   ├── json/original/
    │   ├── json/transformed/
    │   ├── npy/original/
    │   ├── npy/transformed/
    │   └── npz/                 # Aggregated joint npz files
    └── smpl/<view_name>/        # SMPL parameter output
```

---

## Installation

### Conda Environment: anim3dgs

Used for Stage A (Animatable Gaussians inference).

```bash
conda create -n anim3dgs python=3.8 -y
conda activate anim3dgs

cd animatable_3DGS/AnimatableGaussians

# Install PyTorch (adjust for your CUDA version)
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117

# Install Python dependencies
pip install -r requirements.txt
# requirements.txt includes: glfw, libigl, joblib, opencv-python, plyfile,
#   PyOpenGL, pyrender, pyyaml, screeninfo, tqdm, trimesh, etc.

# Install diff-gaussian-rasterization-depth-alpha
cd gaussians/diff_gaussian_rasterization_depth_alpha
python setup.py install
cd ../..

# Install styleunet
cd network/styleunet
python setup.py install
cd ../..

# Install pytorch3d
pip install pytorch3d
```

Download **SMPL-X** model:
1. Register and download from https://smpl-x.is.tue.mpg.de/download.php
2. Place `.pkl` files into `animatable_3DGS/AnimatableGaussians/smpl_files/smplx/`

### Conda Environment: hugs

Used for Stages B/C/D (human transform, rendering, joint export).

```bash
conda create -n hugs python=3.8 -y
conda activate hugs

cd ml_hug/ml-hugs

# Install PyTorch
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117

# Install diff-gaussian-rasterization (original)
cd submodules/diff-gaussian-rasterization_original
pip install .
cd ../..

# Install other dependencies
pip install plyfile numpy scipy tqdm pillow
```

Download **SMPL** model:
1. Register and download v1.1.0 from https://smpl.is.tue.mpg.de/download.php
2. Rename `basicModel_neutral_lbs_10_207_0_v1.0.0.pkl` to `SMPL_NEUTRAL.pkl`
3. Download `smpl_uv.obj`
4. Place them into `ml_hug/ml-hugs/data/smpl/`

### Fisheye Camera Rendering (Optional)

For fisheye camera support:

```bash
# Reference: https://github.com/LetianHuang/op43dgs
cd ml_hug/ml-hugs/submodules/diff-gaussian-rasterization-fisheye
pip install .
```

---

## Data Preparation

### 1. AMASS Motion Data

Download the desired subsets (e.g., CMU) from https://amass.is.tue.mpg.de/ and extract `.npz` files to:

```
animatable_3DGS/AnimatableGaussians/Data/Pose/AMASS/CMU/omilabpose/
├── brooming.npz
├── walking.npz
└── ...
```

### 2. Subject Configuration Files

Each subject requires an avatar configuration file:

```
animatable_3DGS/AnimatableGaussians/configs/mvhn_<SUBJECT>/avatar.yaml
```

Where `<SUBJECT>` is the subject ID (e.g., `101223`). The `test` section will be automatically modified by the pipeline script.

### 3. Scene Gaussians

Pre-trained scene `.pt` files:

```
animatable_dataset/scenefixed/<scene>/<scene>.pt
```

### 4. Human Coordinate Transform Scripts

Each scene/pos combination requires a corresponding transform script:

```
ml_hug/ml-hugs/scripts/human_trans/<scene>/<pos>/transform_human_sequence.py
```

Currently available scenes: `counter`, `djr`, `garden`, `playroom`, `room`.

### 5. Camera Parameters

Camera JSON files organized by scene/pos:

```
ml_hug/ml-hugs/camera/<scene>/<pos>/*.json
```

Each `.json` file represents a viewpoint (e.g., `top.json`, `forward.json`, `left.json`, etc.).

---

## Full Pipeline Overview

Run the entire pipeline with a single command:

```bash
chmod +x run_full_dataset_generation.sh
./run_full_dataset_generation.sh <SUBJECT_ID>

# Example
./run_full_dataset_generation.sh 101223
```

Optional parameters (override via environment variables):

```bash
# Control frame range and parallelism
MAX_PARALLEL=2 FRAME_START=0 FRAME_END=99 ./run_full_dataset_generation.sh 101223

# Override paths
BASE_DIR=/custom/path HDD_BASE=/custom/hdd ./run_full_dataset_generation.sh 101223
```

### Pipeline Diagram

```
AMASS .npz motion files
       │
       ▼
┌──────────────────────────────────┐
│  Stage A: Animatable Gaussians   │  conda env: anim3dgs
│  main_avatar_joint.py --mode=test│
│  Output: posed_gaussians/*.ply   │
│          joints/*.npy            │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  Stage B: Human Transform        │  conda env: hugs
│  transform_human_sequence.py     │
│  Output: mid/<S>/<P>/<scene>/<pos>│
│          ├── ply/                │
│          └── pt/                 │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  Stage C: Rendering              │
│  render_sequence_from1camera.py  │
│  One camera JSON per viewpoint   │
│  Output: image/<view_name>/      │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  Stage D: Joint Data Export      │
│  save_joints_trans_sequence_v2.py│
│  Output: joint/json/ + npy/ +npz/│
└──────────────┬───────────────────┘
               │
               ▼  (Optional post-processing)
┌──────────────────────────────────┐
│  Batch SMPL Generation           │
│  batch_process_smpl.py           │
│  Output: smpl/<view>/            │
└──────────────────────────────────┘
```

---

## Stage Details

### Stage A: Animatable Gaussians — Posed Gaussian Generation

**Conda environment**: `anim3dgs`

**Purpose**: Read AMASS motion `.npz` files and use a pre-trained subject model to generate per-frame posed Gaussians (`.ply`) and joint data.

**Script**: `animatable_3DGS/AnimatableGaussians/main_avatar_joint.py`

**Standalone execution**:

```bash
conda activate anim3dgs
cd animatable_3DGS/AnimatableGaussians

python main_avatar_joint.py \
  -c configs/mvhn_101223/avatar.yaml \
  --mode=test
```

**Key configuration fields** (`avatar.yaml`):

```yaml
test:
  pose_data:
    data_path: /path/to/motion.npz   # AMASS motion file path
  output_dir: /path/to/output        # Output directory
  data:
    subject_name: 101223              # Subject ID
```

> Note: `run_full_dataset_generation.sh` automatically generates temporary YAML files to override these fields — no manual editing is needed.

**Output**:

```
<output_dir>/pca_20_sigma_2.00/
├── posed_gaussians/
│   ├── 00000000.ply
│   ├── 00000001.ply
│   └── ...
└── joints/
    ├── 00000000.npy
    ├── 00000001.npy
    └── ...
```

---

### Stage B: Human Coordinate Transform

**Conda environment**: `hugs`

**Purpose**: Transform posed Gaussians from model space to scene world coordinates. Each scene/pos combination has a different 4x4 transformation matrix.

**Script**: `ml_hug/ml-hugs/scripts/human_trans/<scene>/<pos>/transform_human_sequence.py`

**Standalone execution**:

```bash
conda activate hugs
cd ml_hug/ml-hugs

python scripts/human_trans/djr/p2/transform_human_sequence.py \
  --input_dir /mnt/data_hdd/fzhi/human_data/101223/walking/test_results/pca_20_sigma_2.00/posed_gaussians/ \
  --output_dir /mnt/data_hdd/fzhi/mid/101223/walking/djr/p2 \
  --output_format both \
  --start_frame 00000000 \
  --end_frame 00000099
```

**Output**:

```
mid/101223/walking/djr/p2/
├── ply/
│   ├── 00000000.ply
│   └── ...
└── pt/
    ├── 00000000.pt
    └── ...
```

---

### Stage C: Scene + Human Rendering

**Conda environment**: `hugs`

**Purpose**: Composite the transformed human `.pt` with scene `.pt` and render images using specified camera parameters. Each camera JSON represents a single viewpoint.

**Script**: `ml_hug/ml-hugs/hugs/renderer/render_sequence_from1camera.py`

**Standalone execution**:

```bash
python hugs/renderer/render_sequence_from1camera.py \
  --human_pt_dir /mnt/data_hdd/fzhi/mid/101223/walking/djr/p2/pt \
  --scene_pt animatable_dataset/scenefixed/djr/djr.pt \
  --output_dir /mnt/data_hdd/fzhi/output/101223/walking/djr/p2/image/top \
  --start_frame 00000000 \
  --end_frame 00000099 \
  --camera_json camera/djr/p2/top.json \
  --render_mode human_scene
```

**Parameters**:

| Parameter | Description |
|-----------|-------------|
| `--human_pt_dir` | Directory of transformed `.pt` files from Stage B |
| `--scene_pt` | Scene Gaussian `.pt` file |
| `--camera_json` | Single camera parameter JSON file |
| `--render_mode` | `human_scene` (human + scene), `human` (human only), `scene` (scene only) |

**Output**: `image/<view_name>/frame_00000000.png` ...

---

### Stage D: Joint Data Export

**Conda environment**: `hugs`

**Purpose**: Apply scene transforms to joint data from Stage A and export in JSON/NPY/NPZ formats.

**Script**: `ml_hug/ml-hugs/scripts/joint_trans/save_joints_trans_sequence_v2.py`

**Standalone execution**:

```bash
python scripts/joint_trans/save_joints_trans_sequence_v2.py \
  --input_dir /mnt/data_hdd/fzhi/human_data/101223/walking/test_results/pca_20_sigma_2.00/joints \
  --output_dir /mnt/data_hdd/fzhi/output/101223/walking/djr/p2 \
  --scene djr_p2 \
  --pose_name walking \
  --subject_name 101223
```

**Output**:

```
output/101223/walking/djr/p2/joint/
├── json/
│   ├── original/00000000.json
│   └── transformed/00000000.json
├── npy/
│   ├── original/00000000.npy
│   └── transformed/00000000.npy
└── npz/
    ├── 101223_walking_djr_p2_all_original_joints.npz
    └── 101223_walking_djr_p2_all_transformed_joints.npz
```

---

## Camera Generation

Before rendering, camera parameter JSON files must be prepared for each viewpoint. The following tools generate cameras based on the COLMAP `images.txt` format.

### Overhead / Center Camera from Human Position

Position the camera above the human's head or center based on the human point cloud.

**Script**: `ml_hug/ml-hugs/scripts_camera/generate_camera/scripts_camera_extract/set_camera_tx_ty_tz_over_head.py`

```bash
python set_camera_tx_ty_tz_over_head.py \
  --images_txt images_djrp2center.txt \
  --human_ply /mnt/data_hdd/fzhi/mid/101010/pose01/djr/p2/ply/00000000.ply \
  --out_images_txt images_djrp2center205.txt \
  --image_id 0 \
  --distance 1.5 \
  --mode center \
  --top_percent 0.5
```

**Parameters**:

| Parameter | Description |
|-----------|-------------|
| `--images_txt` | Input COLMAP images.txt (containing camera quaternions) |
| `--human_ply` | Transformed human point cloud (used to determine target position) |
| `--out_images_txt` | Output modified images.txt |
| `--image_id` | Image line ID to modify |
| `--distance` | Distance from camera to target point (meters) |
| `--mode` | `center` (mean of all points) or `head` (mean of top points) |
| `--top_percent` | For mode=head: percentage of top points to use |
| `--up_axis` | Up axis: `auto` / `0` (X) / `1` (Y) / `2` (Z) |

### Four-Direction Camera Shift

Starting from a base camera, shift by a fixed distance along the horizontal plane in four directions (forward, backward, left, right) to generate 4 cameras.

**Script**: `ml_hug/ml-hugs/scripts_camera/generate_camera/scripts_camera_extract/shift_camera_4dirs_images_txt.py`

```bash
python shift_camera_4dirs_images_txt.py \
  --images_txt images_room_centerp2.txt \
  --out_dir cam_shift_txt \
  --image_id 0 \
  --shift 0.5 \
  --world_up_axis auto \
  --human_ply /mnt/data_hdd/fzhi/mid/101010/pose01/room/p2/ply/00000000.ply \
  --auto_axes
```

**Parameters**:

| Parameter | Description |
|-----------|-------------|
| `--images_txt` | Input COLMAP images.txt |
| `--out_dir` | Output directory for the 4 generated txt files |
| `--shift` | Shift distance (meters) |
| `--world_up_axis` | `auto` (infer from point cloud) or `0`/`1`/`2` |
| `--human_ply` | Human point cloud for automatic up-axis inference |
| `--auto_axes` | Automatically choose right/forward axes |

**Output**: Generates `*_forward_0.50m.txt`, `*_backward_0.50m.txt`, `*_left_0.50m.txt`, `*_right_0.50m.txt` in the `cam_shift_txt/` directory.

> **Next step**: The generated `images.txt` files need to be converted to rendering-ready camera JSON files through your camera extraction pipeline. For fisheye cameras, refer to [op43dgs](https://github.com/LetianHuang/op43dgs).

### Camera Math Explained

This section explains the derivation of the rotation matrices and translation vectors used in the camera generation scripts.

#### COLMAP Coordinate Convention

Each line in COLMAP's `images.txt` stores a **world-to-camera** transformation:

```
IMAGE_ID  QW QX QY QZ  TX TY TZ  CAMERA_ID  NAME
```

The quaternion `(QW, QX, QY, QZ)` encodes the rotation matrix **R_wc** (world-to-camera), and `(TX, TY, TZ)` is the translation vector **t** in that coordinate system.

A world-space point P_world is projected into camera space as:

```
P_cam = R_wc * P_world + t
```

#### Quaternion → Rotation Matrix

Given a unit quaternion q = (w, x, y, z), the standard rotation matrix formula is:

```
        ┌ 1-2(y²+z²)    2(xy-zw)     2(xz+yw)  ┐
R_wc =  │ 2(xy+zw)      1-2(x²+z²)   2(yz-xw)  │
        └ 2(xz-yw)      2(yz+xw)     1-2(x²+y²) ┘
```

The `quat_to_Rwc()` function in the scripts implements exactly this formula. The input quaternion is normalized first for numerical stability.

#### Solving for the Camera Center

The camera's position in world coordinates (camera center) **C** satisfies:

```
P_cam = R_wc * P_world + t
```

When P_world = C, P_cam = 0 (the camera center is the origin in camera space), therefore:

```
0 = R_wc * C + t
=> C = -R_wc^T * t          ... (1)
```

Conversely, given a desired camera center C*, the COLMAP translation vector is:

```
t* = -R_wc * C*             ... (2)
```

In the scripts, `old_C = -Rwc.T @ old_t` corresponds to formula (1), and `t_star = -Rwc @ C_star` corresponds to formula (2).

#### Overhead Camera Placement Logic (set_camera_tx_ty_tz_over_head.py)

1. **Determine target point P**: Compute the center or head position of the human point cloud based on `--mode`
2. **Camera forward direction**: In camera coordinates the forward direction is the +Z axis `[0,0,1]`. Transform it to world coordinates:
   ```
   v_world = R_wc^T * [0, 0, 1]
   ```
   `R_wc^T` is the camera-to-world rotation, so `R_wc^T * e_z` gives the camera's +Z axis direction in world space
3. **Place the camera**: Move backward along the forward direction by `distance`:
   ```
   C* = P - distance * v_world
   ```
   This ensures the camera is aimed at target point P from a distance of `distance`, with orientation unchanged
4. **Compute new translation**: Using formula (2): `t* = -R_wc * C*`. Only TX/TY/TZ are modified; the quaternion remains the same

#### Four-Direction Shift Logic (shift_camera_4dirs_images_txt.py)

1. **Determine world up direction**: Via `--world_up_axis` or automatically inferred from the human point cloud (axis with the largest range)
2. **Define horizontal directions**: Right and forward are assigned to the remaining two axes (`--auto_axes` selects them automatically)
3. **Horizontal projection**: Project right/forward onto the plane perpendicular to up, removing the vertical component:
   ```
   right_h = normalize(right - dot(right, up) * up)
   ```
4. **Shift camera center**: Keep rotation unchanged, only translate:
   ```
   C_forward  = C + shift * forward_h
   C_backward = C - shift * forward_h
   C_right    = C + shift * right_h
   C_left     = C - shift * right_h
   ```
5. **Compute new translation**: For each new center, apply formula (2): `t_new = -R_wc * C_new`

> **Key insight**: Both scripts **only modify TX/TY/TZ** and leave the quaternion unchanged. This means the generated cameras maintain the same viewing direction — only their position in space is shifted.

---

## Batch SMPL Parameter Generation

After rendering is complete, SMPL parameters can be batch-generated from rendered images and joint data.

**Script**: `animatable_3DGS/AnimatableGaussians/scripts/trans2smplandjoint/batch_process_smpl.py`

```bash
conda activate anim3dgs

python batch_process_smpl.py \
  --subject 101020 \
  --smpl_model_path /home/fzhi/fzt/3dgs_pipeline/animatable_3DGS/AnimatableGaussians/smpl_files/ \
  --amass_base_dir /home/fzhi/fzt/3dgs_pipeline/animatable_3DGS/AnimatableGaussians/Data/Pose/AMASS/CMU/omilabpose \
  --camera_base_dir /home/fzhi/fzt/3dgs_pipeline/ml_hug/ml-hugs/camera \
  --output_base_dir /mnt/data_hdd/fzhi/output
```

**Optional filter parameters**:

```bash
# Process a specific motion only
--pose brooming

# Process a specific scene only
--scene djr

# Process a specific camera only
--camera top

# Dry run (preview without executing)
--dry_run
```

**Output**: SMPL parameter files are generated under each `output/<subject>/<pose>/<scene>/<pos>/smpl/<camera>/` directory.

---

## Customization Guide

### Adding a New Subject

1. Train an Animatable Gaussians model:
   ```bash
   conda activate anim3dgs
   cd animatable_3DGS/AnimatableGaussians
   python main_avatar.py -c configs/mvhn_<NEW_SUBJECT>/avatar.yaml --mode=train
   ```
2. Create the config file `configs/mvhn_<NEW_SUBJECT>/avatar.yaml` by copying an existing config and modifying `subject_name`.

### Adding a New Scene

1. Train scene Gaussians and export the `.pt` file to `animatable_dataset/scenefixed/<new_scene>/<new_scene>.pt`
2. Create a transform script at `ml_hug/ml-hugs/scripts/human_trans/<new_scene>/<pos>/transform_human_sequence.py`
   - This script contains the 4x4 transformation matrix for the scene/position
3. Prepare camera JSON files at `ml_hug/ml-hugs/camera/<new_scene>/<pos>/`

### Adding New Motions

Place AMASS-format `.npz` motion files into:
```
animatable_3DGS/AnimatableGaussians/Data/Pose/AMASS/CMU/omilabpose/
```

The script automatically enumerates all `.npz` files in this directory.

### Changing Frame Range

```bash
FRAME_START=50 FRAME_END=150 ./run_full_dataset_generation.sh 101223
```

### Changing Output Paths

```bash
HDD_BASE=/your/custom/path ./run_full_dataset_generation.sh 101223
```

All paths can be overridden via environment variables:

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `BASE_DIR` | `/home/fzhi/fzt/3dgs_pipeline` | Project root directory |
| `HDD_BASE` | `/mnt/data_hdd/fzhi` | Data output root directory |
| `POSE_DIR` | `<ANIM_ROOT>/Data/Pose/AMASS/CMU/omilabpose` | Motion files directory |
| `FRAME_START` | `0` | Start frame |
| `FRAME_END` | `99` | End frame |
| `MAX_PARALLEL` | `1` | Render parallelism (increase if GPU VRAM allows) |
| `RENDER_MODE` | `human_scene` | Render mode |
| `SCENE_PT_ROOT` | `<BASE_DIR>/animatable_dataset/scenefixed` | Scene .pt root directory |
| `CAMERA_ROOT` | `<HUGS_ROOT>/camera` | Camera JSON root directory |

### Adding New Viewpoints

Simply add new `.json` camera files under `camera/<scene>/<pos>/`. The filename (without the `.json` extension) will be used as the `image/<view_name>/` directory name.

### Resuming Interrupted Runs

The script has built-in checkpointing:
- Stage A: Skipped if `posed_gaussians/` already contains files
- Stage B: Skipped if `pt/00000000.pt` already exists
- Stage C: Skipped if `image/<view>/frame_*.png` already exists
- Stage D: Skipped if joint npz files already exist

To regenerate a specific stage, delete the corresponding output files and re-run the script.

---

## FAQ

**Q: `conda activate` throws an "unbound variable" error?**
A: The script handles this with the `conda_activate_safe` function, which toggles `set +u` / `set -u` around conda activate.

**Q: How do I run only a specific scene/pos?**
A: The main script iterates over all scene/pos combinations found under `human_trans`. To target a specific one, temporarily remove unwanted transform scripts, or set `TRANS_SCRIPT_ROOT` to point to a specific subdirectory.

**Q: GPU out of memory?**
A: Set `MAX_PARALLEL` to `1` (default). If a single frame still causes OOM, consider reducing the number of Gaussian points or using a GPU with more VRAM.

**Q: How can I monitor rendering progress?**
A: The script outputs timestamped logs to the terminal, including `[SKIP]` messages for already-completed stages and the current scene/pos/view being processed.
