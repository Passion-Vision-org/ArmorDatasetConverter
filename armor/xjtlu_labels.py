# -*- coding: utf-8 -*-
"""XJTLU_2023_Detection_ALL 人工四个角点标签读取模块。

标签每行共 13 列：
    class cx cy w h x0 y0 x1 y1 x2 y2 x3 y3
其中 (x0, y0)..(x3, y3) 为归一化角点，顺序为 TL, BL, BR, TR，与 homography.py 一致。
"""
from pathlib import Path

import numpy as np

from .detector import Detection

XJTLU_CLASS_NAMES = (
    "B1", "B2", "B3", "B4", "B5", "BO", "BS",
    "R1", "R2", "R3", "R4", "R5", "RO", "RS",
)

# 映射到 detector.py / config.yaml 约定的 label（1 表示大装甲板，其余为小装甲板）
_XJTLU_TO_DET_LABEL = (
    1, 2, 3, 4, 5, 6, 0,
    1, 2, 3, 4, 5, 6, 0,
)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _ordered_corners(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        return False
    tl, bl, br, tr = p
    if not (tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1]):
        return False
    edges = np.roll(p, -1, axis=0) - p
    turns = _cross(edges, np.roll(edges, -1, axis=0))
    area = -0.5 * np.sum(_cross(p - tl, np.roll(p - tl, -1, axis=0)))
    return bool(np.all(turns < 0) and area > 1e-3)


def canonicalize_corners(landmarks) -> np.ndarray | None:
    """Sort simple quads to screen-space TL, BL, BR, TR. Skip invalid geometry."""
    points = landmarks
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        return None

    def crosses(a, b, c, d):
        return (_cross(b - a, c - a) * _cross(b - a, d - a) < 0
                and _cross(d - c, a - c) * _cross(d - c, b - c) < 0)

    a, b, c, d = p
    if crosses(a, b, c, d) or crosses(b, c, d, a):
        return None
    left, right = np.split(p[np.lexsort((p[:, 1], p[:, 0]))], 2)
    ordered = np.concatenate((left[np.argsort(left[:, 1])], right[np.argsort(-right[:, 1])]))
    return ordered if _ordered_corners(ordered) else None


def has_xjtlu_corners(label_path) -> bool:
    """判断标签文件是否全部包含 13 列人工四个角点标注（空文件视为合法负样本）。"""
    path = Path(label_path)
    if not path.is_file():
        return False
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return all(len(line.split()) == 13 for line in lines)


def load_xjtlu_detections(label_path, image_shape) -> list:
    """把 XJTLU 四角点标签文件解析为 Detection 列表。

    若遇到缺少角点的 5 列纯框标签或非法字段，立即抛出 ValueError。
    """
    path = Path(label_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 XJTLU 标签文件：{path}")

    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    if img_h <= 0 or img_w <= 0:
        raise ValueError(f"非法图像尺寸：{image_shape!r}")

    detections = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 13:
            raise ValueError(
                f"{path}:{line_no} 需要 13 列（含四个角点），实际 {len(parts)} 列"
            )
        class_id = int(float(parts[0]))
        if not (0 <= class_id < len(XJTLU_CLASS_NAMES)):
            raise ValueError(f"{path}:{line_no} 类别编号越界：{class_id}")

        coords = np.array([float(v) for v in parts[5:13]], dtype=np.float64).reshape(4, 2)
        if not np.isfinite(coords).all():
            raise ValueError(f"{path}:{line_no} 包含非有限数值坐标")

        landmarks = np.empty((4, 2), dtype=np.float32)
        landmarks[:, 0] = coords[:, 0] * img_w
        landmarks[:, 1] = coords[:, 1] * img_h

        ordered = canonicalize_corners(landmarks)
        if ordered is None:
            continue
        landmarks = ordered.astype(np.float32)

        is_blue = class_id < 7
        detections.append(Detection(
            landmarks=landmarks,
            label=int(_XJTLU_TO_DET_LABEL[class_id]),
            prob=1.0,
            color_id=1 if is_blue else 0,
            color_name="blue" if is_blue else "red",
        ))
    return detections
