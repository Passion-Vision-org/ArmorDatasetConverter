#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可视化双属性 YOLO-Pose 数据集标注。

读取 dataset.yaml，逐张画出绿色物体框（含颜色与类别标签）、红色关键点（带角点编号）和蓝色骨架。
支持直接无参数运行查看 output/train，也可通过命令行指定数据集目录、分集与保存路径。
"""
import argparse
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "output"
SPLIT = "train"

SKELETON_4 = [(0, 1), (1, 2), (2, 3), (3, 0)]
SKELETON_5 = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)]

BOX_COLOR = (0, 255, 0)       # 绿
KPT_COLOR = (0, 0, 255)       # 红
LINE_COLOR = (255, 128, 0)    # 蓝


def parse_args():
    """解析可选可视化参数。"""
    parser = argparse.ArgumentParser(description="可视化双属性 YOLO-Pose 数据集")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR, help="数据集根目录")
    parser.add_argument("--split", type=str, default=SPLIT, choices=("train", "val"), help="查看的数据分集")
    parser.add_argument("--save-dir", type=Path, default=None, help="可选：保存可视化结果图目录")
    return parser.parse_args()


def _parse_name_map(raw_names):
    """把 YAML 中的命名列表或字典转为 {id: name}。"""
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    return {i: str(name) for i, name in enumerate(raw_names)}


def load_dataset(dataset_dir: Path, split: str):
    """读取 dataset.yaml，返回 (车辆类别名 dict, 颜色名 dict, 关键点个数, [(图片路径, 标签路径), ...])。"""
    yaml_path = dataset_dir / "dataset.yaml"
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw_vehicles = config["vehicle_names"] if "vehicle_names" in config else config.get("names", [])
    vehicle_names = _parse_name_map(raw_vehicles)
    color_names = _parse_name_map(config.get("color_names", {0: "red", 1: "blue"}))
    keypoint_count = int(config.get("kpt_shape", [0, 3])[0])

    base = Path(config.get("path", dataset_dir))
    if not base.is_absolute():
        base = dataset_dir / base
    image_dir = base / config.get(split, f"images/{split}")
    label_dir = base / "labels" / split
    pairs = []
    for image_path in sorted(image_dir.glob("*")):
        if image_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        pairs.append((image_path, label_path if label_path.exists() else None))
    return vehicle_names, color_names, keypoint_count, pairs


def draw_object(image, color_id, color_name, vehicle_id, vehicle_name, bbox, keypoints):
    """在图上画一个物体的框、颜色与车辆类别名、关键点顺序编号和骨架。"""
    height, width = image.shape[:2]
    cx, cy, bw, bh = bbox
    x1, y1 = int((cx - bw / 2) * width), int((cy - bh / 2) * height)
    x2, y2 = int((cx + bw / 2) * width), int((cy + bh / 2) * height)
    cv2.rectangle(image, (x1, y1), (x2, y2), BOX_COLOR, 2)
    label_text = f"{color_name}:{vehicle_name}({color_id},{vehicle_id})"
    label_pos = (x1, max(y1 - 10, 14))
    cv2.putText(image, label_text, label_pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label_text, label_pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, BOX_COLOR, 1, cv2.LINE_AA)

    points = []
    for x, y, visible in keypoints:
        if visible >= 1:
            point = (int(round(x * width)), int(round(y * height)))
            points.append(point)
        else:
            points.append(None)

    skeleton = SKELETON_5 if len(points) >= 5 else SKELETON_4
    for start, end in skeleton:
        if start < len(points) and end < len(points):
            if points[start] is not None and points[end] is not None:
                cv2.line(image, points[start], points[end], LINE_COLOR, 2, cv2.LINE_AA)

    offsets = {0: (-14, 4), 1: (-14, 12), 2: (6, 12), 3: (6, 4), 4: (6, -4)}
    for idx, point in enumerate(points):
        if point is None:
            continue
        cv2.circle(image, point, 4, KPT_COLOR, -1, lineType=cv2.LINE_AA)
        dx, dy = offsets.get(idx, (4, -4))
        pos = (point[0] + dx, point[1] + dy)
        cv2.putText(image, str(idx), pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, str(idx), pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)


def parse_label_line(line, keypoint_count):
    """一行 18 列标签 -> (color_id, vehicle_id, bbox, 关键点列表)；格式不对返回 None。"""
    parts = [float(v) for v in line.split()]
    if len(parts) < 6 + 3 * keypoint_count:
        return None
    keypoints = []
    for i in range(keypoint_count):
        index = 6 + 3 * i
        keypoints.append((parts[index], parts[index + 1], int(parts[index + 2])))
    return int(parts[0]), int(parts[1]), parts[2:6], keypoints


def _has_gui():
    """试探当前 opencv 是否支持弹窗。"""
    try:
        cv2.namedWindow("probe")
        cv2.destroyWindow("probe")
        return True
    except cv2.error:
        return False


def main():
    args = parse_args()
    yaml_path = args.dataset_dir / "dataset.yaml"
    if not yaml_path.is_file():
        print(f"找不到数据集：{yaml_path}（先运行 main.py）")
        return
    vehicle_names, color_names, keypoint_count, pairs = load_dataset(args.dataset_dir, args.split)
    if not pairs:
        print(f"{args.split} 里没有图片")
        return
    print(f"数据集：{args.dataset_dir}（{args.split} 共 {len(pairs)} 张图，{keypoint_count} 个关键点/物体）")

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        can_show = False
    else:
        can_show = _has_gui()
        if can_show:
            print("按任意键看下一张，q 退出。")
        else:
            print("当前 opencv 没有窗口支持")

    vehicle_counts = {}
    color_counts = {}
    for index, (image_path, label_path) in enumerate(pairs):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"读不到图片：{image_path}")
            continue
        if label_path is not None:
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parsed = parse_label_line(line, keypoint_count)
                if parsed is None:
                    continue
                color_id, vehicle_id, bbox, keypoints = parsed
                color_counts[color_id] = color_counts.get(color_id, 0) + 1
                vehicle_counts[vehicle_id] = vehicle_counts.get(vehicle_id, 0) + 1
                draw_object(
                    image,
                    color_id,
                    color_names.get(color_id, f"color{color_id}"),
                    vehicle_id,
                    vehicle_names.get(vehicle_id, f"vehicle{vehicle_id}"),
                    bbox,
                    keypoints,
                )

        if args.save_dir is not None:
            cv2.imwrite(str(args.save_dir / image_path.name), image)

        print(f"处理 {index + 1}/{len(pairs)}: {image_path.name}")
        key = ord("n")
        if can_show:
            try:
                cv2.imshow("YOLO-Pose", image)
                key = cv2.waitKey(0) & 0xFF
            except cv2.error:
                can_show = False
                print("当前 opencv 不支持窗口。")
        if key == ord("q"):
            break
    if can_show:
        cv2.destroyAllWindows()

    print("\n颜色统计：")
    for color_id in sorted(color_counts):
        print(f"  {color_id} ({color_names.get(color_id, '?')}): {color_counts[color_id]} 个")
    print("\n车辆类别统计：")
    for vehicle_id in sorted(vehicle_counts):
        print(f"  {vehicle_id} ({vehicle_names.get(vehicle_id, '?')}): {vehicle_counts[vehicle_id]} 个")


if __name__ == "__main__":
    main()
