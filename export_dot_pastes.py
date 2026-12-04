#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出可直接灌入 64x64 实物点阵屏的原图与仿真预览图到 assets/dot_pastes/。

覆盖 6 个车辆类别（sentry、1、3、4、outpost、base）× 3 种颜色（red、blue、light_blue）
× 5 种外观（team_digit、team_digit_border、white_digit_border、team_digit_dots、white_digit_dots），
共导出 90 组同名 PNG 样图。
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from armor.dot_matrix_render import extract_template_mask, make_corner_dots_mask  # noqa: E402
from assets.dot_matrix import dot_matrix as dm  # noqa: E402

DEFAULT_CONFIG = ROOT / "armor" / "config.yaml"
DEFAULT_OUTPUT_DIR = ROOT / "assets" / "dot_pastes"

GRID_SIZE = 64
SIM_CELL_PX = 16
SIM_SIGMA_CELL = 0.20

# 导出颜色（BGR 顺序）：light_blue=[255,130,0] 对应 RGB=(0,130,255)
COLORS_BGR = {
    "red": np.array([0.0, 8.0, 255.0], dtype=np.float32),
    "blue": np.array([255.0, 50.0, 0.0], dtype=np.float32),
    "light_blue": np.array([255.0, 130.0, 0.0], dtype=np.float32),
}
WHITE_BGR = np.array([255.0, 255.0, 255.0], dtype=np.float32)

APPEARANCES = (
    "team_digit",
    "team_digit_border",
    "white_digit_border",
    "team_digit_dots",
    "white_digit_dots",
)

# (数字是否使用白色, 辅助特征类型)
_APPEARANCE_SPEC = {
    "team_digit": (False, None),
    "team_digit_border": (False, "border"),
    "white_digit_border": (True, "border"),
    "team_digit_dots": (False, "dots"),
    "white_digit_dots": (True, "dots"),
}


def parse_args():
    """解析可选配置文件路径与输出目录参数。"""
    parser = argparse.ArgumentParser(description="导出 64x64 实物点阵屏原图与仿真预览图")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="配置文件路径")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="输出目录")
    return parser.parse_args()


def embed_centered_mask(mask_hw: np.ndarray, canvas_wh: tuple) -> np.ndarray:
    """将标准化画幅遮罩等比例下采样并垂直居中嵌入 64x64 矩阵。"""
    target_w = GRID_SIZE
    target_h = int(round(GRID_SIZE * float(canvas_wh[1]) / float(canvas_wh[0])))
    resized = cv2.resize(mask_hw, (target_w, target_h), interpolation=cv2.INTER_AREA)
    mask_64 = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    y0 = (GRID_SIZE - target_h) // 2
    mask_64[y0:y0 + target_h, 0:GRID_SIZE] = resized
    return np.clip(mask_64, 0.0, 1.0)


def build_border_64() -> np.ndarray:
    """构造内缩 2 像素、线宽 2 像素的整数坐标 64x64 边框遮罩。"""
    border_64 = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    border_64[2:4, 2:62] = 1.0
    border_64[60:62, 2:62] = 1.0
    border_64[2:62, 2:4] = 1.0
    border_64[2:62, 60:62] = 1.0
    return border_64


def compose_raw_64(mask_64: np.ndarray, border_64: np.ndarray, dots_64: np.ndarray,
                   color_bgr: np.ndarray, appearance: str) -> np.ndarray:
    """按外观模式合成 64x64 uint8 BGR 纯像素原图。"""
    if appearance not in _APPEARANCE_SPEC:
        raise ValueError(f"不支持的外观样式：{appearance!r}")
    use_white, aux_kind = _APPEARANCE_SPEC[appearance]
    digit_bgr = WHITE_BGR if use_white else color_bgr
    raw_f32 = mask_64[..., None] * digit_bgr[None, None, :]
    if aux_kind == "border":
        raw_f32 = np.maximum(raw_f32, border_64[..., None] * color_bgr[None, None, :])
    elif aux_kind == "dots":
        raw_f32 = np.maximum(raw_f32, dots_64[..., None] * color_bgr[None, None, :])
    return np.clip(np.rint(raw_f32), 0.0, 255.0).astype(np.uint8)


def render_simulated(raw_64: np.ndarray, tiled_masks: np.ndarray, appearance: str) -> np.ndarray:
    """使用 dot_matrix 的 stripe 子像素蒙版把 64x64 原图渲染为 1024x1024 模拟点阵图。"""
    filled = dm.fill_by_channel_masks(raw_64, tiled_masks)
    gain = 2.5 if appearance in ("white_digit_border", "white_digit_dots") else 3.3
    bright = dm.brighten(filled, gain)
    blurred = dm.gaussian_glow(bright, SIM_SIGMA_CELL * SIM_CELL_PX)
    return dm.clip_to_uint8(blurred)


def export_all(config_path: Path, output_dir: Path) -> int:
    """读取配置并生成全量 64x64 原图与模拟点阵预览图。"""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    dm_cfg = cfg["dot_matrix"]
    canvas_wh = tuple(int(v) for v in dm_cfg["canvas_wh"])
    dots_cfg = dm_cfg.get("dots") or {}
    dot_radius = float(dots_cfg.get("radius_frac", 0.055))
    candidates = cfg["paste_candidates"]

    raw_dir = Path(output_dir) / "raw_64x64"
    sim_dir = Path(output_dir) / "simulated_64x64"
    for folder in (raw_dir, sim_dir):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)

    border_64 = build_border_64()
    cell_masks = dm.load_cell_masks("stripe", SIM_CELL_PX, SIM_CELL_PX)
    tiled_masks = dm.tile_masks(cell_masks, GRID_SIZE, GRID_SIZE)

    exported = 0
    for item in candidates:
        vehicle = str(item["name"])
        tpl_path = Path(item["template"])
        if not tpl_path.is_absolute():
            tpl_path = ROOT / tpl_path
        adapt = bool(item.get("adapt_to_small", False))
        keypoints = tuple((float(x), float(y)) for x, y in item["keypoints"])

        digit_mask = extract_template_mask(tpl_path, adapt_to_small=adapt, canvas_wh=canvas_wh)
        mask_64 = embed_centered_mask(digit_mask, canvas_wh)
        dots_mask = make_corner_dots_mask((canvas_wh[1], canvas_wh[0]), keypoints, dot_radius)
        dots_64 = embed_centered_mask(dots_mask, canvas_wh)

        if np.any((mask_64 > 0.05) & (border_64 > 0.0)):
            raise AssertionError(f"模板 {vehicle} 在 64x64 下与边框重叠")
        if np.any((mask_64 > 0.05) & (dots_64 > 0.05)):
            raise AssertionError(f"模板 {vehicle} 在 64x64 下与定位圆点重叠")

        for color_name, color_bgr in COLORS_BGR.items():
            for appearance in APPEARANCES:
                filename = f"{color_name}_{vehicle}_{appearance}.png"
                raw_u8 = compose_raw_64(mask_64, border_64, dots_64, color_bgr, appearance)
                sim_u8 = render_simulated(raw_u8, tiled_masks, appearance)
                if not cv2.imwrite(str(raw_dir / filename), raw_u8):
                    raise IOError(f"写出原图失败：{raw_dir / filename}")
                if not cv2.imwrite(str(sim_dir / filename), sim_u8):
                    raise IOError(f"写出模拟图失败：{sim_dir / filename}")
                exported += 1

    print(f"完成导出：共 {exported} 组样图 -> {raw_dir} 与 {sim_dir}")
    return exported


def main():
    args = parse_args()
    export_all(args.config, args.output_dir)


if __name__ == "__main__":
    main()
