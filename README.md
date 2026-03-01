# 3DGS Pipeline: 人物渲染全流程

基于 [Animatable Gaussians](https://github.com/lizhe00/AnimatableGaussians)（CVPR 2024）和 [HUGS (ml-hugs)](https://github.com/apple/ml-hugs)（CVPR 2024）构建的端到端人物高斯渲染管线。

整体流程：**AMASS 动作驱动 → Animatable Gaussians 生成 posed Gaussian → HUGS 坐标变换 + 场景合成渲染 → 关节数据导出 → SMPL 参数生成**。

---

## 目录

- [运行环境](#运行环境)
- [项目结构](#项目结构)
- [依赖安装](#依赖安装)
  - [Conda 环境 anim3dgs](#conda-环境-anim3dgs)
  - [Conda 环境 hugs](#conda-环境-hugs)
  - [鱼眼相机渲染 (可选)](#鱼眼相机渲染-可选)
- [数据准备](#数据准备)
- [全流程概览](#全流程概览)
- [各阶段详解](#各阶段详解)
  - [Stage A: Animatable Gaussians 生成 posed Gaussians](#stage-a-animatable-gaussians-生成-posed-gaussians)
  - [Stage B: 人物坐标变换 (Transform)](#stage-b-人物坐标变换-transform)
  - [Stage C: 场景+人物渲染](#stage-c-场景人物渲染)
  - [Stage D: 关节数据导出](#stage-d-关节数据导出)
- [相机生成](#相机生成)
  - [根据人物位置生成俯视/中心相机](#根据人物位置生成俯视中心相机)
  - [前后左右四方向相机偏移](#前后左右四方向相机偏移)
  - [相机数学原理](#相机数学原理)
- [SMPL 参数批量生成](#smpl-参数批量生成)
- [自定义修改指南](#自定义修改指南)
- [常见问题](#常见问题)

---

## 运行环境

| 项目 | 要求 |
|------|------|
| OS | Ubuntu 22.04+ |
| GPU | CUDA 11.7+ 兼容显卡 (推荐 A6000/A6400) |
| Python | 3.8+ |
| Conda | Miniconda / Anaconda |
| 磁盘 | 建议 HDD 挂载于 `/mnt/data_hdd/`，用于存储中间结果和输出 |

---

## 项目结构

```
3dgs_pipeline/
├── run_full_dataset_generation.sh       # 主入口脚本
├── README.md                            # 本文件
│
├── animatable_3DGS/
│   └── AnimatableGaussians/             # Animatable Gaussians 源码
│       ├── main_avatar_joint.py         # 主推理脚本 (--mode=test)
│       ├── configs/mvhn_<SUBJECT>/      # 每个人物的配置
│       │   └── avatar.yaml
│       ├── smpl_files/smplx/            # SMPL-X 模型文件
│       ├── Data/Pose/AMASS/CMU/omilabpose/  # AMASS 动作 .npz
│       └── scripts/trans2smplandjoint/
│           └── batch_process_smpl.py    # SMPL 批量生成脚本
│
├── ml_hug/
│   └── ml-hugs/                         # HUGS 源码
│       ├── hugs/renderer/
│       │   └── render_sequence_from1camera.py  # 单相机渲染脚本
│       ├── scripts/
│       │   ├── human_trans/<scene>/<pos>/
│       │   │   └── transform_human_sequence.py # 人物坐标变换
│       │   └── joint_trans/
│       │       └── save_joints_trans_sequence_v2.py  # 关节数据导出
│       ├── camera/<scene>/<pos>/*.json  # 相机参数 JSON
│       ├── scripts_camera/generate_camera/scripts_camera_extract/
│       │   ├── set_camera_tx_ty_tz_over_head.py   # 生成俯视相机
│       │   └── shift_camera_4dirs_images_txt.py   # 四方向平移相机
│       └── data/smpl/                   # SMPL 模型文件
│
├── animatable_dataset/
│   └── scenefixed/<scene>/<scene>.pt    # 场景高斯 .pt 文件
│
└── 3dgs_topview/                        # 俯视图相关工具
```

### 输出目录结构

```
/mnt/data_hdd/fzhi/
├── human_data/<SUBJECT>/<pose_name>/test_results/
│   └── pca_20_sigma_2.00/
│       ├── posed_gaussians/     # Stage A 输出: 逐帧 .ply
│       └── joints/              # Stage A 输出: 逐帧关节 .npy
│
├── mid/<SUBJECT>/<pose_name>/<scene>/<pos>/
│   ├── ply/                     # Stage B 输出: 变换后 .ply
│   └── pt/                      # Stage B 输出: 变换后 .pt
│
└── output/<SUBJECT>/<pose_name>/<scene>/<pos>/
    ├── image/<view_name>/       # Stage C 输出: 渲染图像 frame_*.png
    ├── joint/                   # Stage D 输出
    │   ├── json/original/
    │   ├── json/transformed/
    │   ├── npy/original/
    │   ├── npy/transformed/
    │   └── npz/                 # 汇总的关节 npz
    └── smpl/<view_name>/        # SMPL 参数输出
```

---

## 依赖安装

### Conda 环境 anim3dgs

用于 Stage A（Animatable Gaussians 推理）。

```bash
conda create -n anim3dgs python=3.8 -y
conda activate anim3dgs

cd animatable_3DGS/AnimatableGaussians

# 安装 PyTorch (根据 CUDA 版本调整)
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117

# 安装 Python 依赖
pip install -r requirements.txt
# requirements.txt 包含: glfw, libigl, joblib, opencv-python, plyfile,
#   PyOpenGL, pyrender, pyyaml, screeninfo, tqdm, trimesh 等

# 安装 diff-gaussian-rasterization-depth-alpha
cd gaussians/diff_gaussian_rasterization_depth_alpha
python setup.py install
cd ../..

# 安装 styleunet
cd network/styleunet
python setup.py install
cd ../..

# 安装 pytorch3d
pip install pytorch3d
```

下载 **SMPL-X** 模型:
1. 前往 https://smpl-x.is.tue.mpg.de/download.php 注册并下载
2. 将 `.pkl` 文件放入 `animatable_3DGS/AnimatableGaussians/smpl_files/smplx/`

### Conda 环境 hugs

用于 Stage B/C/D（人物变换、渲染、关节导出）。

```bash
conda create -n hugs python=3.8 -y
conda activate hugs

cd ml_hug/ml-hugs

# 安装 PyTorch
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117

# 安装 diff-gaussian-rasterization (原版)
cd submodules/diff-gaussian-rasterization_original
pip install .
cd ../..

# 安装其他依赖
pip install plyfile numpy scipy tqdm pillow
```

下载 **SMPL** 模型:
1. 前往 https://smpl.is.tue.mpg.de/download.php 注册并下载 v1.1.0
2. 将 `basicModel_neutral_lbs_10_207_0_v1.0.0.pkl` 重命名为 `SMPL_NEUTRAL.pkl`
3. 下载 `smpl_uv.obj`
4. 放入 `ml_hug/ml-hugs/data/smpl/`

### 鱼眼相机渲染 (可选)

如需鱼眼相机支持:

```bash
# 参考: https://github.com/LetianHuang/op43dgs
cd ml_hug/ml-hugs/submodules/diff-gaussian-rasterization-fisheye
pip install .
```

---

## 数据准备

### 1. AMASS 动作数据

从 https://amass.is.tue.mpg.de/ 下载所需子集 (如 CMU)，解压 `.npz` 文件到:

```
animatable_3DGS/AnimatableGaussians/Data/Pose/AMASS/CMU/omilabpose/
├── brooming.npz
├── walking.npz
└── ...
```

### 2. 人物配置文件

每个人物需要一个 avatar 配置文件:

```
animatable_3DGS/AnimatableGaussians/configs/mvhn_<SUBJECT>/avatar.yaml
```

其中 `<SUBJECT>` 是人物 ID (如 `101223`)。配置中的 `test` 字段会被脚本自动修改。

### 3. 场景高斯

训练好的场景 `.pt` 文件:

```
animatable_dataset/scenefixed/<scene>/<scene>.pt
```

### 4. 人物坐标变换脚本

每个 scene/pos 组合需要对应的变换脚本:

```
ml_hug/ml-hugs/scripts/human_trans/<scene>/<pos>/transform_human_sequence.py
```

当前已有的场景: `counter`, `djr`, `garden`, `playroom`, `room`。

### 5. 相机参数

相机 JSON 文件按 scene/pos 组织:

```
ml_hug/ml-hugs/camera/<scene>/<pos>/*.json
```

每个 `.json` 文件代表一个视角 (如 `top.json`, `forward.json`, `left.json` 等)。

---

## 全流程概览

一键运行全部流程:

```bash
chmod +x run_full_dataset_generation.sh
./run_full_dataset_generation.sh <SUBJECT_ID>

# 示例
./run_full_dataset_generation.sh 101223
```

可选参数 (通过环境变量覆盖):

```bash
# 控制帧范围和并行数
MAX_PARALLEL=2 FRAME_START=0 FRAME_END=99 ./run_full_dataset_generation.sh 101223

# 覆盖路径
BASE_DIR=/custom/path HDD_BASE=/custom/hdd ./run_full_dataset_generation.sh 101223
```

### 流程图

```
AMASS .npz 动作文件
       │
       ▼
┌──────────────────────────────────┐
│  Stage A: Animatable Gaussians   │  conda env: anim3dgs
│  main_avatar_joint.py --mode=test│
│  输出: posed_gaussians/*.ply     │
│        joints/*.npy              │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  Stage B: 人物坐标变换            │  conda env: hugs
│  transform_human_sequence.py     │
│  输出: mid/<S>/<P>/<scene>/<pos> │
│        ├── ply/                  │
│        └── pt/                   │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  Stage C: 渲染                   │
│  render_sequence_from1camera.py  │
│  每个 camera JSON 单独渲染       │
│  输出: image/<view_name>/        │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  Stage D: 关节数据导出            │
│  save_joints_trans_sequence_v2.py│
│  输出: joint/json/ + npy/ + npz/ │
└──────────────┬───────────────────┘
               │
               ▼  (可选后处理)
┌──────────────────────────────────┐
│  SMPL 参数批量生成               │
│  batch_process_smpl.py           │
│  输出: smpl/<view>/              │
└──────────────────────────────────┘
```

---

## 各阶段详解

### Stage A: Animatable Gaussians 生成 posed Gaussians

**Conda 环境**: `anim3dgs`

**功能**: 读取 AMASS 动作 `.npz`，使用已训练的人物模型生成逐帧 posed Gaussian (`.ply`) 和关节数据。

**脚本**: `animatable_3DGS/AnimatableGaussians/main_avatar_joint.py`

**单独运行**:

```bash
conda activate anim3dgs
cd animatable_3DGS/AnimatableGaussians

python main_avatar_joint.py \
  -c configs/mvhn_101223/avatar.yaml \
  --mode=test
```

**配置文件关键字段** (`avatar.yaml`):

```yaml
test:
  pose_data:
    data_path: /path/to/motion.npz   # AMASS 动作文件路径
  output_dir: /path/to/output        # 输出目录
  data:
    subject_name: 101223              # 人物 ID
```

> 注: `run_full_dataset_generation.sh` 会自动生成临时 yaml 覆盖这些字段，无需手动修改。

**输出**:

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

### Stage B: 人物坐标变换 (Transform)

**Conda 环境**: `hugs`

**功能**: 将 posed Gaussians 从模型空间变换到场景世界坐标系中。每个 scene/pos 有不同的变换矩阵。

**脚本**: `ml_hug/ml-hugs/scripts/human_trans/<scene>/<pos>/transform_human_sequence.py`

**单独运行**:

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

**输出**:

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

### Stage C: 场景+人物渲染

**Conda 环境**: `hugs`

**功能**: 将变换后的人物 `.pt` 与场景 `.pt` 合成，通过指定的相机参数渲染图像。每个 camera JSON 代表一个视角。

**脚本**: `ml_hug/ml-hugs/hugs/renderer/render_sequence_from1camera.py`

**单独运行**:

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

**参数说明**:

| 参数 | 说明 |
|------|------|
| `--human_pt_dir` | Stage B 输出的 pt 目录 |
| `--scene_pt` | 场景高斯 `.pt` 文件 |
| `--camera_json` | 单个相机参数 JSON |
| `--render_mode` | `human_scene` (人物+场景), `human` (仅人物), `scene` (仅场景) |

**输出**: `image/<view_name>/frame_00000000.png` ...

---

### Stage D: 关节数据导出

**Conda 环境**: `hugs`

**功能**: 将 Stage A 输出的关节数据应用场景变换，导出 JSON/NPY/NPZ 格式。

**脚本**: `ml_hug/ml-hugs/scripts/joint_trans/save_joints_trans_sequence_v2.py`

**单独运行**:

```bash
python scripts/joint_trans/save_joints_trans_sequence_v2.py \
  --input_dir /mnt/data_hdd/fzhi/human_data/101223/walking/test_results/pca_20_sigma_2.00/joints \
  --output_dir /mnt/data_hdd/fzhi/output/101223/walking/djr/p2 \
  --scene djr_p2 \
  --pose_name walking \
  --subject_name 101223
```

**输出**:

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

## 相机生成

渲染前需要为每个视角准备相机参数 JSON。以下工具基于 COLMAP `images.txt` 格式生成相机。

### 根据人物位置生成俯视/中心相机

根据人物点云位置，将相机放置在人物头顶或中心位置上方。

**脚本**: `ml_hug/ml-hugs/scripts_camera/generate_camera/scripts_camera_extract/set_camera_tx_ty_tz_over_head.py`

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

**参数说明**:

| 参数 | 说明 |
|------|------|
| `--images_txt` | 输入 COLMAP images.txt (包含相机四元数) |
| `--human_ply` | 变换后的人物点云 (用于确定目标位置) |
| `--out_images_txt` | 输出修改后的 images.txt |
| `--image_id` | 要修改的图像行 ID |
| `--distance` | 相机到目标点的距离 (米) |
| `--mode` | `center` (所有点均值) 或 `head` (顶部点均值) |
| `--top_percent` | mode=head 时，取顶部百分比的点 |
| `--up_axis` | 上方向轴: `auto`/`0`(X)/`1`(Y)/`2`(Z) |

### 前后左右四方向相机偏移

基于一个基准相机，在水平面上向前后左右各偏移固定距离，生成 4 个相机。

**脚本**: `ml_hug/ml-hugs/scripts_camera/generate_camera/scripts_camera_extract/shift_camera_4dirs_images_txt.py`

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

**参数说明**:

| 参数 | 说明 |
|------|------|
| `--images_txt` | 输入 COLMAP images.txt |
| `--out_dir` | 输出目录，生成 4 个 txt 文件 |
| `--shift` | 偏移距离 (米) |
| `--world_up_axis` | `auto` (自动从点云推断) 或 `0`/`1`/`2` |
| `--human_ply` | 用于自动推断上方向轴的人物点云 |
| `--auto_axes` | 自动选择 right/forward 轴 |

**输出**: `cam_shift_txt/` 目录下生成 `*_forward_0.50m.txt`, `*_backward_0.50m.txt`, `*_left_0.50m.txt`, `*_right_0.50m.txt`。

> **后续步骤**: 生成的 `images.txt` 需要再通过你的相机提取流程转换为渲染用的 camera JSON 文件。鱼眼相机可参考 [op43dgs](https://github.com/LetianHuang/op43dgs)。

### 相机数学原理

以下解释相机生成脚本中旋转矩阵和平移向量的由来。

#### COLMAP 坐标约定

COLMAP `images.txt` 中每一行存储的是 **世界→相机 (world-to-camera)** 的变换：

```
IMAGE_ID  QW QX QY QZ  TX TY TZ  CAMERA_ID  NAME
```

其中四元数 `(QW, QX, QY, QZ)` 编码的是旋转矩阵 **R_wc**（world-to-camera），`(TX, TY, TZ)` 是该坐标系下的平移向量 **t**。

一个世界坐标点 P_world 投影到相机坐标为：

```
P_cam = R_wc * P_world + t
```

#### 四元数 → 旋转矩阵

给定单位四元数 q = (w, x, y, z)，旋转矩阵 R 的标准公式为：

```
        ┌ 1-2(y²+z²)    2(xy-zw)     2(xz+yw)  ┐
R_wc =  │ 2(xy+zw)      1-2(x²+z²)   2(yz-xw)  │
        └ 2(xz-yw)      2(yz+xw)     1-2(x²+y²) ┘
```

脚本中 `quat_to_Rwc()` 实现的就是这个公式。输入四元数先做归一化以保证数值稳定。

#### 相机中心的求解

相机在世界坐标系中的位置（相机中心） **C** 满足：

```
P_cam = R_wc * P_world + t
```

当 P_world = C 时，P_cam = 0（相机中心在相机坐标系下是原点），所以：

```
0 = R_wc * C + t
=> C = -R_wc^T * t          ... (1)
```

反过来，已知期望的相机中心 C*，求 COLMAP 的平移向量：

```
t* = -R_wc * C*             ... (2)
```

脚本中 `old_C = -Rwc.T @ old_t` 对应公式 (1)，`t_star = -Rwc @ C_star` 对应公式 (2)。

#### 俯视相机的放置逻辑 (set_camera_tx_ty_tz_over_head.py)

1. **确定目标点 P**: 根据 `--mode` 计算人物点云的中心或头顶位置
2. **相机前方向**: 在相机坐标系中前方向是 +Z 轴 `[0,0,1]`，转到世界坐标系：
   ```
   v_world = R_wc^T * [0, 0, 1]
   ```
   `R_wc^T` 就是 camera-to-world 旋转，所以 `R_wc^T * e_z` 给出了相机 +Z 轴在世界中的方向
3. **放置相机**: 沿前方向反向退后 `distance` 距离：
   ```
   C* = P - distance * v_world
   ```
   这保证相机以距离 `distance` 对准目标点 P，朝向不变
4. **求新平移向量**: 用公式 (2) `t* = -R_wc * C*`，只修改 TX/TY/TZ，四元数保持不变

#### 四方向偏移逻辑 (shift_camera_4dirs_images_txt.py)

1. **确定世界上方向**: 通过 `--world_up_axis` 或自动从人物点云推断（取范围最大的轴）
2. **定义水平方向**: right 和 forward 取剩余两个轴（`--auto_axes` 时自动选择）
3. **水平投影**: 将 right/forward 方向投影到垂直于 up 的平面上，去除竖直分量：
   ```
   right_h = normalize(right - dot(right, up) * up)
   ```
4. **平移相机中心**: 保持旋转不变，只移动位置：
   ```
   C_forward  = C + shift * forward_h
   C_backward = C - shift * forward_h
   C_right    = C + shift * right_h
   C_left     = C - shift * right_h
   ```
5. **求新平移向量**: 每个新中心用公式 (2) `t_new = -R_wc * C_new`

> **关键点**: 两个脚本都 **只修改 TX/TY/TZ**，不改变四元数（即相机朝向不变），这意味着生成的相机保持相同的"看"的方向，只是在空间中平移了位置。

---

## SMPL 参数批量生成

渲染完成后，可从渲染图像和关节数据批量生成 SMPL 参数。

**脚本**: `animatable_3DGS/AnimatableGaussians/scripts/trans2smplandjoint/batch_process_smpl.py`

```bash
conda activate anim3dgs

python batch_process_smpl.py \
  --subject 101020 \
  --smpl_model_path /home/fzhi/fzt/3dgs_pipeline/animatable_3DGS/AnimatableGaussians/smpl_files/ \
  --amass_base_dir /home/fzhi/fzt/3dgs_pipeline/animatable_3DGS/AnimatableGaussians/Data/Pose/AMASS/CMU/omilabpose \
  --camera_base_dir /home/fzhi/fzt/3dgs_pipeline/ml_hug/ml-hugs/camera \
  --output_base_dir /mnt/data_hdd/fzhi/output
```

**可选过滤参数**:

```bash
# 只处理特定动作
--pose brooming

# 只处理特定场景
--scene djr

# 只处理特定相机
--camera top

# 预览模式 (不实际执行)
--dry_run
```

**输出**: 在每个 `output/<subject>/<pose>/<scene>/<pos>/smpl/<camera>/` 下生成 SMPL 参数文件。

---

## 自定义修改指南

### 添加新人物

1. 训练 Animatable Gaussians 模型:
   ```bash
   conda activate anim3dgs
   cd animatable_3DGS/AnimatableGaussians
   python main_avatar.py -c configs/mvhn_<NEW_SUBJECT>/avatar.yaml --mode=train
   ```
2. 创建配置文件 `configs/mvhn_<NEW_SUBJECT>/avatar.yaml`，可复制已有配置并修改 `subject_name`。

### 添加新场景

1. 训练场景高斯，导出 `.pt` 文件到 `animatable_dataset/scenefixed/<new_scene>/<new_scene>.pt`
2. 创建变换脚本 `ml_hug/ml-hugs/scripts/human_trans/<new_scene>/<pos>/transform_human_sequence.py`
   - 其中包含该场景位置的 4x4 变换矩阵
3. 准备相机 JSON 到 `ml_hug/ml-hugs/camera/<new_scene>/<pos>/`

### 添加新动作

将 AMASS 格式的 `.npz` 动作文件放入:
```
animatable_3DGS/AnimatableGaussians/Data/Pose/AMASS/CMU/omilabpose/
```

脚本会自动枚举该目录下所有 `.npz` 文件。

### 修改帧范围

```bash
FRAME_START=50 FRAME_END=150 ./run_full_dataset_generation.sh 101223
```

### 修改输出路径

```bash
HDD_BASE=/your/custom/path ./run_full_dataset_generation.sh 101223
```

所有路径均可通过环境变量覆盖:

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `BASE_DIR` | `/home/fzhi/fzt/3dgs_pipeline` | 项目根目录 |
| `HDD_BASE` | `/mnt/data_hdd/fzhi` | 数据输出根目录 |
| `POSE_DIR` | `<ANIM_ROOT>/Data/Pose/AMASS/CMU/omilabpose` | 动作文件目录 |
| `FRAME_START` | `0` | 起始帧 |
| `FRAME_END` | `99` | 结束帧 |
| `MAX_PARALLEL` | `1` | 渲染并行数 (GPU 显存允许时可增大) |
| `RENDER_MODE` | `human_scene` | 渲染模式 |
| `SCENE_PT_ROOT` | `<BASE_DIR>/animatable_dataset/scenefixed` | 场景 pt 根目录 |
| `CAMERA_ROOT` | `<HUGS_ROOT>/camera` | 相机 JSON 根目录 |

### 添加新视角

在 `camera/<scene>/<pos>/` 下添加新的 `.json` 相机文件即可。文件名 (去掉 `.json` 后缀) 会作为 `image/<view_name>/` 的目录名。

### 断点续跑

脚本内置断点续跑机制:
- Stage A: 如果 `posed_gaussians/` 已有文件则跳过
- Stage B: 如果 `pt/00000000.pt` 已存在则跳过
- Stage C: 如果 `image/<view>/frame_*.png` 已存在则跳过
- Stage D: 如果 joint npz 已存在则跳过

如需重新生成某阶段，删除对应的输出文件后重新运行即可。

---

## 常见问题

**Q: conda activate 报 unbound variable 错误？**
A: 脚本已处理此问题 (`conda_activate_safe` 函数会在 activate 前后切换 `set +u/set -u`)。

**Q: 如何只跑某个特定的 scene/pos？**
A: 目前主脚本会遍历所有 `human_trans` 下的 scene/pos。如需指定，可临时移除不需要的变换脚本，或修改 `TRANS_SCRIPT_ROOT` 指向特定子目录。

**Q: GPU 显存不足？**
A: 将 `MAX_PARALLEL` 设为 `1` (默认)。如果单帧也 OOM，考虑降低高斯点数或使用更大显存的 GPU。

**Q: 如何查看渲染进度？**
A: 脚本会在终端输出带时间戳的日志，包括 `[SKIP]` (跳过已完成) 和当前处理的 scene/pos/view。
