#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把输入图片处理成 2027 点阵屏装甲板 YOLO-Pose 数据集。

支持两种数据源：
  1. 默认模式：调用 models/0726.onnx 自动检测旧装甲板四点并完成替换；
  2. 人工标签模式（--xjtlu-labels-dir）：直接读取 XJTLU_2023_Detection_ALL 的 13 列人工四个角点标签。
直接运行 `python main.py` 不带参数时，读取 input/ 并输出到 output/。
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from armor import (  # noqa: E402
    DotMatrixPasteProvider,
    PlateSynth,
    YoloPoseWriter,
    load_xjtlu_detections,
)

INPUT_DIR = ROOT / "input"
DATASET_DIR = ROOT / "output"
DEFAULT_CONFIG = ROOT / "armor" / "config.yaml"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
VAL_RATIO = 0.2
SEED = 0


def parse_args():
    """解析命令行参数；无参数运行保持默认目录与种子。"""
    parser = argparse.ArgumentParser(description="生成 2027 点阵屏装甲板 YOLO-Pose 数据集")
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR, help="输入图片目录")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR, help="输出 YOLO-Pose 数据集目录")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="配置文件路径")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子")
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO, help="验证集比例")
    parser.add_argument("--xjtlu-labels-dir", type=Path, default=None,
                        help="可选：XJTLU 四角点标注目录；传入时跳过 ONNX 检测")
    parser.add_argument("--limit", type=int, default=None, help="可选：只处理排序后的前 N 张图片")
    return parser.parse_args()


def main():
    args = parse_args()
    if not (0.0 <= args.val_ratio < 1.0):
        raise ValueError(f"val_ratio 必须在 [0, 1) 范围内，实际为 {args.val_ratio!r}")

    images = (
        sorted(p for p in args.input_dir.iterdir()
               if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if args.input_dir.is_dir()
        else []
    )
    if args.limit is not None:
        images = images[: max(0, int(args.limit))]
    if not images:
        raise FileNotFoundError(f"输入文件夹里没有图片：{args.input_dir}")

    total = len(images)
    val_count = min(total, int(round(total * args.val_ratio)))
    train_count = total - val_count
    train_indices = set(random.Random(args.seed).sample(range(total), train_count))

    print(f"输入 {args.input_dir}（{total} 张图），数据集输出到 {args.output_dir}")
    print(f"train {train_count} 张 / val {val_count} 张（VAL_RATIO={args.val_ratio:.2f}，SEED={args.seed}）")

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    provider = DotMatrixPasteProvider(config=config, seed=args.seed, root_dir=ROOT)
    use_xjtlu = args.xjtlu_labels_dir is not None
    synth = PlateSynth(provider, config=config, seed=args.seed, load_detector=not use_xjtlu)
    writer = YoloPoseWriter(
        args.output_dir,
        vehicle_names=provider.vehicle_names,
        color_names=provider.color_names,
        flip_idx=provider.flip_idx,
    )

    for index, path in enumerate(images):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"无法读取输入图像：{path}")

        detections = None
        if use_xjtlu:
            label_path = Path(args.xjtlu_labels_dir) / f"{path.stem}.txt"
            detections = load_xjtlu_detections(label_path, image.shape)

        result, objects = synth.process(image, detections=detections)
        split = "train" if index in train_indices else "val"
        writer.add(result, objects, split)
        print(f"{path.name} -> {split}，{len(objects)} 个物体")

    yaml_path = writer.finish()
    print(
        f"完成：{args.output_dir}（train {writer.counts['train']} 张 / "
        f"val {writer.counts['val']} 张，dataset.yaml: {yaml_path}）"
    )


if __name__ == "__main__":
    main()
