# -*- coding: utf-8 -*-
"""装甲板数据集转换：推理/标签加载 + 点阵屏物理合成 + YOLO-Pose 写入。"""
from .detector import ArmorDetector, Detection
from .dot_matrix_render import (
    extract_template_mask,
    make_corner_dots_mask,
    render_emission_texture,
)
from .paste_providers import DotMatrixPasteProvider, PasteSample
from .synth import PlateSynth
from .xjtlu_labels import has_xjtlu_corners, load_xjtlu_detections
from .yolo_pose import YoloPoseWriter

__all__ = [
    "ArmorDetector",
    "Detection",
    "DotMatrixPasteProvider",
    "PasteSample",
    "PlateSynth",
    "YoloPoseWriter",
    "extract_template_mask",
    "has_xjtlu_corners",
    "load_xjtlu_detections",
    "make_corner_dots_mask",
    "render_emission_texture",
]
