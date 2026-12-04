# -*- coding: utf-8 -*-
"""双属性 YOLO-Pose 数据集写入器（兼容 armor-ulm DualYOLODataset）。

目录格式：

    <输出文件夹>/
    ├── dataset.yaml
    ├── images/train/*.jpg
    ├── images/val/*.jpg
    ├── labels/train/*.txt
    └── labels/val/*.txt

每行标签共 18 列：
    color_id vehicle_id cx cy w h x0 y0 2 x1 y1 2 x2 y2 2 x3 y3 2
坐标均为相对图像宽高的归一化值；关键点可见性 v 固定写 2（可见且无遮挡）。
"""
import shutil
from pathlib import Path

import cv2
import yaml

SPLITS = ("train", "val")


class YoloPoseWriter:
    """把（图片, 物体列表）写成颜色与车辆类别分离的 YOLO-Pose 数据集。"""

    def __init__(self, dataset_dir, vehicle_names=None, color_names=None, flip_idx=None):
        """构造时清空旧的 images/ labels/ dataset.yaml，避免新旧数据混杂。"""
        self.dataset_dir = Path(dataset_dir)
        self.vehicle_names = [str(n) for n in vehicle_names] if vehicle_names is not None else None
        self.color_names = [str(n) for n in color_names] if color_names is not None else None
        self.flip_idx = [int(i) for i in flip_idx] if flip_idx is not None else None
        self.counts = {split: 0 for split in SPLITS}

        for name in ("images", "labels"):
            shutil.rmtree(self.dataset_dir / name, ignore_errors=True)
        (self.dataset_dir / "dataset.yaml").unlink(missing_ok=True)
        for split in SPLITS:
            (self.dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def add(self, image, objects, split):
        """保存一条数据：图片 + 物体列表（type/color/bbox/keypoints，均为归一化）。"""
        if split not in SPLITS:
            raise ValueError(f"split 只能是 {SPLITS}，实际为 {split!r}")
        index = self.counts[split]
        name = f"{index:06d}"
        image_path = self.dataset_dir / "images" / split / (name + ".jpg")
        label_path = self.dataset_dir / "labels" / split / (name + ".txt")
        if not cv2.imwrite(str(image_path), image):
            raise IOError(f"写图片失败：{image_path}")
        lines = [self._format_object(obj) for obj in objects]
        label_path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        self.counts[split] += 1
        return image_path

    @staticmethod
    def _format_object(obj):
        """把单个物体字典格式化为一行 18 列双属性 YOLO-Pose 标签文本。"""
        cx, cy, width, height = (float(v) for v in obj["bbox"])
        parts = [
            str(int(obj["color"])),
            str(int(obj["type"])),
            f"{cx:.6f}",
            f"{cy:.6f}",
            f"{width:.6f}",
            f"{height:.6f}",
        ]
        for x, y in obj["keypoints"]:
            parts.append(f"{float(x):.6f}")
            parts.append(f"{float(y):.6f}")
            parts.append("2")
        return " ".join(parts)

    def finish(self):
        """校验已写入标签的颜色编号、车辆编号与关键点个数，写出 dataset.yaml。"""
        color_ids = set()
        vehicle_ids = set()
        keypoint_count = None
        for label_path in sorted((self.dataset_dir / "labels").glob("*/*.txt")):
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if not parts:
                    continue
                if len(parts) < 6 or (len(parts) - 6) % 3 != 0:
                    raise ValueError(f"标签列数不符合双属性 YOLO-Pose 格式：{label_path}")
                color_id = int(float(parts[0]))
                vehicle_id = int(float(parts[1]))
                color_ids.add(color_id)
                vehicle_ids.add(vehicle_id)
                count = (len(parts) - 6) // 3
                if keypoint_count is None:
                    keypoint_count = count
                elif count != keypoint_count:
                    raise ValueError(f"标签里的关键点个数不一致：{label_path}")

        if self.vehicle_names is not None:
            vehicle_names = list(self.vehicle_names)
            num_vehicles = len(vehicle_names)
            invalid_v = [vid for vid in vehicle_ids if vid < 0 or vid >= num_vehicles]
            if invalid_v:
                raise ValueError(f"标签车辆编号超出 vehicle_names 范围 [0, {num_vehicles})：{invalid_v}")
        else:
            num_vehicles = (max(vehicle_ids) + 1) if vehicle_ids else 0
            vehicle_names = [f"vehicle{i}" for i in range(num_vehicles)]

        if self.color_names is not None:
            color_names = list(self.color_names)
            num_colors = len(color_names)
            invalid_c = [cid for cid in color_ids if cid < 0 or cid >= num_colors]
            if invalid_c:
                raise ValueError(f"标签颜色编号超出 color_names 范围 [0, {num_colors})：{invalid_c}")
        else:
            num_colors = (max(color_ids) + 1) if color_ids else 0
            color_names = [f"color{i}" for i in range(num_colors)]

        kpts = keypoint_count or (len(self.flip_idx) if self.flip_idx else 0)
        if self.flip_idx is not None:
            if self.flip_idx and len(self.flip_idx) != kpts:
                raise ValueError(
                    f"flip_idx 长度 {len(self.flip_idx)} 与关键点个数 {kpts} 不一致"
                )
            if self.flip_idx and sorted(self.flip_idx) != list(range(len(self.flip_idx))):
                raise ValueError(f"flip_idx 必须是 [0..{kpts - 1}] 的置换：{self.flip_idx!r}")
            flip_idx = list(self.flip_idx)
        else:
            flip_idx = []

        vehicle_names_dict = {i: name for i, name in enumerate(vehicle_names)}
        color_names_dict = {i: name for i, name in enumerate(color_names)}
        combined_names_dict = {
            ci * num_vehicles + vi: f"{cname}_{vname}"
            for ci, cname in enumerate(color_names)
            for vi, vname in enumerate(vehicle_names)
        }
        config = {
            "path": str(self.dataset_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "nc": num_colors * num_vehicles,
            "nc_vehicle": num_vehicles,
            "nc_color": num_colors,
            "kpt_shape": [kpts, 3],
            "flip_idx": flip_idx,
            "names": combined_names_dict,
            "vehicle_names": vehicle_names_dict,
            "color_names": color_names_dict,
        }
        yaml_path = self.dataset_dir / "dataset.yaml"
        yaml_path.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return yaml_path
