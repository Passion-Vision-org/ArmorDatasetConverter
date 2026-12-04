# ArmorDatasetConverter

把输入图片中的传统装甲板替换为 RoboMaster 2027 赛季 LED 点阵屏装甲板，生成颜色与车辆类别分离的双属性 YOLO-Pose 数据集，并提供 64×64 实物点阵屏样图导出工具。

## 环境安装与快速验证

建议使用 Python 3.10 及以上环境，克隆仓库后安装依赖即可直接运行：

```bash
pip install -r requirements.txt
python main.py
```

默认参数会读取 `input/` 下的 24 张样例底图与 `models/0726.onnx` 检测权重，在 `output/` 下生成可直接用于训练与校验的 YOLO-Pose 数据集（按 `0.2` 验证集比例与随机种子 `0` 划分，共 19 张训练集与 5 张验证集，含 1 张空目标负样本）。

如需生成包含仿真预览图在内的全套 64×64 点阵屏样图，可运行：

```bash
python export_dot_pastes.py
```

## 目录结构

```text
ArmorDatasetConverter/
├── armor/
│   ├── __init__.py            # 包统一导出接口
│   ├── config.yaml            # 几何尺寸、数据集元信息、点阵渲染与采样参数配置
│   ├── detector.py            # 0726.onnx 推理与后处理检测模块
│   ├── dot_matrix_render.py   # 模板前景提取、边框与 4 个定位圆点遮罩绘制、LED 点阵纹理生成
│   ├── homography.py          # 装甲板平面与图像之间的单应矩阵求解与坐标变换
│   ├── paste_providers.py     # 多假设点阵贴图采样器（DotMatrixPasteProvider）
│   ├── synth.py               # 三矩形擦除与物理透视发光合成引擎（PlateSynth）
│   ├── xjtlu_labels.py        # XJTLU_2023_Detection_ALL 13 列人工四个角点标签读取器
│   └── yolo_pose.py           # 18 列双属性标签与 dataset.yaml 写入器（YoloPoseWriter）
├── assets/
│   ├── dot_matrix/            # 子像素单元蒙版（stripe / circle）与点阵仿真核心脚本
│   ├── dot_pastes/raw_64x64/  # 90 张可直接烧录或发送至 64×64 实物点阵屏的原图 PNG
│   ├── old_pastes/            # 2027 赛季启用的 6 个车辆类别模板（sentry/1/3/4/outpost/base）
│   └── pipeline/              # 合成三矩形处理步骤示意图
├── experiments/               # 单应透视与点阵摩尔纹仿真实验脚本
├── input/                     # 24 张自带测试底图
├── models/
│   └── 0726.onnx              # 默认旧装甲板四个角点检测权重
├── export_dot_pastes.py       # 64×64 实物点阵屏原图与 1024×1024 仿真预览图导出入口
├── main.py                    # 数据集批量转换命令行入口
├── visualize_dataset.py       # 18 列双属性标注可视化查看与离线导出工具
└── requirements.txt
```

## 数据集生成（`main.py`）

### 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input-dir` | `input` | 输入底图目录（识别 `.jpg`、`.jpeg`、`.png`、`.bmp`） |
| `--output-dir` | `output` | 输出数据集根目录（每次构造 `YoloPoseWriter` 时清空该目录旧文件） |
| `--config` | `armor/config.yaml` | 配置文件路径 |
| `--seed` | `0` | 全局随机种子（控制数据集划分、外观采样与噪声分块） |
| `--val-ratio` | `0.2` | 验证集比例，范围 `[0.0, 1.0)` |
| `--xjtlu-labels-dir` | `None` | 可选 13 列人工四个角点标签目录；传入后跳过加载 `0726.onnx` |
| `--limit` | `None` | 可选只处理排序后的前 `N` 张底图 |

### 底图数据集下载

大规模实测底图可在 Ultralytics Platform 下载公开数据集 [XJTLU 2023 Detection ALL 2（by Li Jinghong）](https://platform.ultralytics.com/li-jinghong/datasets/xjtlu-2023-detection-all-2)：

- **数据集规模**：共 `18,999` 张赛场图像（其中 `18,162` 张带标注，训练集 `15,200` 张、验证集 `3,799` 张，共 `14` 个类别、`30,555` 个目标边界框），压缩包体积约 `1.2 GB`。
- **下载方式**：打开上述页面后，登录免费 Ultralytics 账号并点击 `Download dataset` 下载到本地并解压。
- **使用方式**：该托管页面发布的是 `Detect` 边界框检测标注，解压后把图片目录（例如 `images/train` 与 `images/val`）传给 `main.py --input-dir`，使用默认的 `0726.onnx` 自动检测模式即可生成四个角点并完成点阵屏合成：

```bash
python main.py --input-dir /path/to/xjtlu-2023-detection-all-2/images/train --output-dir output/xjtlu_train
```

### 两种底图角点来源

1. **自动检测模式（默认）**：不传 `--xjtlu-labels-dir` 时，调用 [models/0726.onnx](models/0726.onnx) 自动检测旧装甲板的四个角点与阵营颜色。
2. **人工标注模式**：传入 `--xjtlu-labels-dir path/to/labels` 时，调用 [armor/xjtlu_labels.py](armor/xjtlu_labels.py) 直接读取与图像同名的 `13` 列四个角点标注文件。

> 注意：`XJTLU_2023_Detection_ALL` 等混合数据集内既有 `13` 列四个角点文件，也有仅含 `5` 列普通矩形框的文件。直接对 `5` 列文件调用 `load_xjtlu_detections()` 会抛出 `ValueError`；在外部脚本处理混合标签目录时，可先用 `armor.has_xjtlu_corners(label_path)` 判断后再分流。

### 程序化调用示例

外部脚本可直接从 `armor` 包导入组件，通过深拷贝修改内存字典 `config` 来批量定制数据分布：

```python
import copy
from pathlib import Path
import cv2
import yaml
from armor import (
    DotMatrixPasteProvider,
    PlateSynth,
    YoloPoseWriter,
    has_xjtlu_corners,
    load_xjtlu_detections,
)

cfg = yaml.safe_load(Path("armor/config.yaml").read_text(encoding="utf-8"))
cfg_dots = copy.deepcopy(cfg)
cfg_dots["dot_matrix"]["appearances"] = {
    "team_digit": 0.0,
    "white_digit_border": 0.0,
    "team_digit_border": 0.0,
    "team_digit_dots": 0.5,
    "white_digit_dots": 0.5,
}

provider = DotMatrixPasteProvider(config=cfg_dots, seed=42)
synth_onnx = PlateSynth(provider, config=cfg_dots, seed=42, load_detector=True)
synth_label = PlateSynth(provider, config=cfg_dots, seed=42, load_detector=False)

writer = YoloPoseWriter(
    "output/custom_dataset",
    vehicle_names=provider.vehicle_names,
    color_names=provider.color_names,
    flip_idx=provider.flip_idx,
)

img = cv2.imread("input/infantry_red_01_f574.jpg", cv2.IMREAD_COLOR)
label_path = Path("path/to/labels/infantry_red_01_f574.txt")
if has_xjtlu_corners(label_path):
    dets = load_xjtlu_detections(label_path, img.shape)
    out_img, objs = synth_label.process(img, detections=dets)
else:
    out_img, objs = synth_onnx.process(img)

writer.add(out_img, objs, split="train")
writer.finish()
```

## 64×64 实物点阵屏样图导出（`export_dot_pastes.py`）

仓库的 [assets/dot_pastes/raw_64x64](assets/dot_pastes/raw_64x64) 目录已经随库附带全套 `90` 张可直接用于 `64×64` 实物点阵屏的纯像素 PNG 原图。在本地运行脚本可刷新原图并额外在本地生成 `simulated_64x64/` 仿真预览图（`1024×1024`，已在 `.gitignore` 中忽略）：

```bash
python export_dot_pastes.py
```

导出组合涵盖 `6` 个车辆类别 × `3` 种颜色 × `5` 种外观样式，文件名格式为 `<color>_<vehicle>_<appearance>.png`：

- **车辆类别（6 种）**：`sentry`、`1`、`3`、`4`、`outpost`、`base`
- **颜色定义（3 种）**：`red`（BGR `[0, 8, 255]`）、`blue`（BGR `[255, 50, 0]`）、`light_blue`（BGR `[255, 130, 0]`，适用于实拍相机易偏色的点阵屏）
- **外观样式（5 种）**：`team_digit`、`team_digit_border`、`white_digit_border`、`team_digit_dots`、`white_digit_dots`

## 配置文件说明（`armor/config.yaml`）

- **数据集元信息（`dataset`）**：
  - `vehicle_names`：`["sentry", "1", "3", "4", "outpost", "base"]`
  - `color_names`：`[red, blue]`（`0=red`，`1=blue`）
  - `flip_idx`：`[3, 2, 1, 0]`
- **点阵渲染与物理采样参数（`dot_matrix`）**：
  - `match_color`：默认 `true`，保持贴图阵营颜色与底图原有装甲板一致
  - `size_jitter`：默认 `[0.92, 1.08]`，物理宽度与高度独立随机倍率；构造严格 3D 位姿评测集时可改为 `[1.0, 1.0]`
  - `grid_sizes`：默认候选 `[[36, 40], [48, 54], [60, 68]]`
  - `layouts`：`stripe: 0.70`、`circle: 0.30`
  - `appearances`：默认采样权重为 `team_digit: 0.40`、`white_digit_border: 0.30`、`team_digit_border: 0.30`、`team_digit_dots: 0.0`、`white_digit_dots: 0.0`；如需生成包含四个定位圆点外观的数据集，可将后两项权重按需调高
  - `border` / `dots`：边框内缩与线宽比例（`inset_frac: 0.035`、`thickness_frac: 0.032`）以及定位圆点半径比例（`radius_frac: 0.055`）
  - `flicker` / `adaptive_armor`：模拟卷帘快门暗条纹（`prob: 0.25`）与自适应装甲局部变暗（`prob: 0.15`）

### 物理尺寸与 3D 关键点坐标

2027 赛季 6 个车辆类别统一采用小装甲板基准物理尺寸 `0.141 × 0.125 m` 与统一归一化关键点 `[[0.158, 0.086], [0.158, 0.906], [0.844, 0.906], [0.844, 0.086]]`（水平间距 `0.096726 m`，竖直间距 `0.102500 m`）：

| 索引 | 位置 | 装甲板平面坐标 `(X, Y, Z)`（米，Y 向上） | 相机常用坐标系 `(X, -Y, 0)`（米，Y 向下） |
| --- | --- | --- | --- |
| `0` | 左上方（`TL`） | `(-0.048222, +0.051750, 0.000000)` | `(-0.048222, -0.051750, 0.000000)` |
| `1` | 左下方（`BL`） | `(-0.048222, -0.050750, 0.000000)` | `(-0.048222, +0.050750, 0.000000)` |
| `2` | 右下方（`BR`） | `(+0.048504, -0.050750, 0.000000)` | `(+0.048504, +0.050750, 0.000000)` |
| `3` | 右上方（`TR`） | `(+0.048504, +0.051750, 0.000000)` | `(+0.048504, -0.051750, 0.000000)` |

## 输出格式与训练对接

### 目录结构

```text
output/
├── dataset.yaml
├── images/
│   ├── train/000000.jpg
│   └── val/000000.jpg
└── labels/
    ├── train/000000.txt
    └── val/000000.txt
```

无检测目标的图片会保留对应 `.jpg` 并生成 `0` 字节 `.txt` 空标签文件作为负样本。

### `dataset.yaml` 示例

```yaml
path: /path/to/ArmorDatasetConverter/output
train: images/train
val: images/val
nc: 12
nc_vehicle: 6
nc_color: 2
kpt_shape:
- 4
- 3
flip_idx:
- 3
- 2
- 1
- 0
names:
  0: red_sentry
  1: red_1
  2: red_3
  3: red_4
  4: red_outpost
  5: red_base
  6: blue_sentry
  7: blue_1
  8: blue_3
  9: blue_4
  10: blue_outpost
  11: blue_base
vehicle_names:
  0: sentry
  1: '1'
  2: '3'
  3: '4'
  4: outpost
  5: base
color_names:
  0: red
  1: blue
```

### 18 列双属性标签约定

每行标签共 `18` 个数值，兼容 `armor-ulm` 的 `DualYOLODataset` 格式：

```text
color_id vehicle_id cx cy w h x0 y0 2 x1 y1 2 x2 y2 2 x3 y3 2
```

- **颜色编号（第 `0` 列）**：`0=red`、`1=blue`。
- **车辆编号（第 `1` 列）**：`0=sentry`、`1="1"`、`2="3"`、`3="4"`、`4=outpost`、`5=base`。
- **关键点顺序与翻转提示**：固定采用逆时针 `[TL, BL, BR, TR]` 顺序（可见性标志均为 `2`），`flip_idx` 为 `[3, 2, 1, 0]`。因为数字 `1`、`3`、`4` 与哨兵图案均为左右不对称图案，在训练配置中建议设置 `fliplr: 0.0` 以避免镜像数字干扰识别。

## 标注可视化（`visualize_dataset.py`）

有图形界面环境时可直接弹窗逐张查看：

```bash
python visualize_dataset.py
```

由于 [requirements.txt](requirements.txt) 默认安装 `opencv-python-headless`，在无图形窗口环境下建议传入 `--save-dir` 离线保存带矩形框与角点编号的可视化图片：

```bash
python visualize_dataset.py --dataset-dir output --split train --save-dir output/vis_train
```
