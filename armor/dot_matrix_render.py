# -*- coding: utf-8 -*-
"""2027 点阵屏贴图模板提取与物理发光纹理渲染模块。"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from assets.dot_matrix import dot_matrix as dm


@lru_cache(maxsize=32)
def _extract_template_mask_cached(image_path_str: str, adapt_to_small: bool,
                                  canvas_wh: tuple) -> np.ndarray:
    """读取模板图像，去除外部白色背景与四个定位圆点，归一化到统一画幅。"""
    img = cv2.imread(image_path_str, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取点阵模板图像：{image_path_str}")

    h, w = img.shape[:2]
    gray_u8 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bright = (gray_u8 > 128).astype(np.uint8)
    num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(bright)

    # 接触图像四周边界的亮色连通域属于黑色装甲底板之外的纯白背景
    border_ids = set()
    border_ids.update(np.unique(labels[0, :]).tolist())
    border_ids.update(np.unique(labels[-1, :]).tolist())
    border_ids.update(np.unique(labels[:, 0]).tolist())
    border_ids.update(np.unique(labels[:, -1]).tolist())
    border_ids.discard(0)

    # 剔除边界背景、边缘细碎描边以及四个角落的白圆定位孔，仅保留数字或兵种图案
    fg_ids = []
    for cid in range(1, num_cc):
        if cid in border_ids:
            continue
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 500:
            continue
        cx = float(centroids[cid][0]) / w
        cy = float(centroids[cid][1]) / h
        in_corner = (cx < 0.25 or cx > 0.75) and (cy < 0.25 or cy > 0.75)
        if in_corner and area < 4000:
            continue
        fg_ids.append(cid)

    if not fg_ids:
        raise ValueError(f"模板 {image_path_str} 中未提取到有效前景图案连通域")

    fg_mask = np.isin(labels, fg_ids)
    gray = gray_u8.astype(np.float32) / 255.0
    fg_soft = np.where(fg_mask, gray, 0.0)

    cw, ch = int(canvas_wh[0]), int(canvas_wh[1])
    if not adapt_to_small:
        digit_mask = cv2.resize(fg_soft, (cw, ch), interpolation=cv2.INTER_AREA)
    else:
        ys, xs = np.nonzero(fg_mask)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop_fg = fg_soft[y0:y1, x0:x1]
        target_h = max(8, int(round(ch * 0.78)))
        scale = target_h / float(crop_fg.shape[0])
        target_w = max(8, int(round(crop_fg.shape[1] * scale)))
        if target_w > cw:
            raise ValueError(f"模板 {image_path_str} 缩放后宽度 {target_w} 超出画幅宽度 {cw}")
        resized_fg = cv2.resize(crop_fg, (target_w, target_h), interpolation=cv2.INTER_AREA)
        digit_mask = np.zeros((ch, cw), dtype=np.float32)
        px0 = (cw - target_w) // 2
        py0 = (ch - target_h) // 2
        digit_mask[py0:py0 + target_h, px0:px0 + target_w] = resized_fg

    out = np.clip(digit_mask, 0.0, 1.0).astype(np.float32)
    out.flags.writeable = False
    return out


def extract_template_mask(image_path, adapt_to_small: bool = False,
                          canvas_wh=(444, 394)) -> np.ndarray:
    """公开包装函数：提取不含外部白边与定位圆点的归一化前景遮罩。"""
    resolved = str(Path(image_path).resolve())
    wh = (int(canvas_wh[0]), int(canvas_wh[1]))
    return _extract_template_mask_cached(resolved, bool(adapt_to_small), wh)


@lru_cache(maxsize=16)
def make_border_mask(shape_hw: tuple, thickness_frac: float = 0.032,
                     inset_frac: float = 0.035) -> np.ndarray:
    """构造矩形贴图内缘 LED 边框灯带遮罩。"""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    mask = np.zeros((h, w), dtype=np.float32)
    ix = max(2, int(round(w * inset_frac)))
    iy = max(2, int(round(h * inset_frac)))
    t = max(2, int(round(min(w, h) * thickness_frac)))
    cv2.rectangle(mask, (ix, iy), (w - 1 - ix, iy + t), 1.0, -1)
    cv2.rectangle(mask, (ix, h - 1 - iy - t), (w - 1 - ix, h - 1 - iy), 1.0, -1)
    cv2.rectangle(mask, (ix, iy), (ix + t, h - 1 - iy), 1.0, -1)
    cv2.rectangle(mask, (w - 1 - ix - t, iy), (w - 1 - ix, h - 1 - iy), 1.0, -1)
    mask.flags.writeable = False
    return mask


@lru_cache(maxsize=32)
def make_corner_dots_mask(shape_hw: tuple, keypoints: tuple,
                          radius_frac: float = 0.055) -> np.ndarray:
    """按归一化关键点中心坐标绘制实心抗锯齿定位圆点遮罩。"""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if not (h > 0 and w > 0):
        raise ValueError(f"画幅尺寸必须大于 0：{shape_hw!r}")
    radius_frac = float(radius_frac)
    if not (np.isfinite(radius_frac) and radius_frac > 0.0):
        raise ValueError(f"radius_frac 必须为正有限数：{radius_frac!r}")
    if not keypoints:
        raise ValueError("绘制定位圆点必须提供非空 keypoints")

    radius = max(2, int(round(min(w, h) * radius_frac)))
    # OpenCV 仅在 uint8 上对 cv2.LINE_AA 生效；配合 shift=4 实现 1/16 像素级中心重合
    shift = 4
    scale = 1 << shift
    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    for pt in keypoints:
        kx, ky = float(pt[0]), float(pt[1])
        if not (np.isfinite(kx) and np.isfinite(ky)):
            raise ValueError(f"关键点坐标必须为有限数值：{pt!r}")
        cx = int(round(kx * w * scale))
        cy = int(round(ky * h * scale))
        cv2.circle(mask_u8, (cx, cy), radius * scale, 255, -1,
                   lineType=cv2.LINE_AA, shift=shift)
    mask = mask_u8.astype(np.float32) / 255.0
    mask.flags.writeable = False
    return mask


@lru_cache(maxsize=32)
def _cached_tiled_masks(layout: str, rows: int, cols: int, cell_px: int) -> np.ndarray:
    """缓存子像素平铺蒙版，避免在线生成点阵时反复读盘与平铺。"""
    cell_masks = dm.load_cell_masks(layout, cell_px, cell_px)
    masks = dm.tile_masks(cell_masks, rows, cols)
    masks.flags.writeable = False
    return masks


def render_emission_texture(
    digit_mask: np.ndarray,
    color_bgr,
    appearance_mode: str,
    rows: int,
    cols: int,
    cell_px: int = 18,
    layout: str = "stripe",
    cell_sigma: float = 0.20,
    white_bgr=(255, 255, 255),
    border_thickness: float = 0.032,
    border_inset: float = 0.035,
    keypoints=None,
    dot_radius: float = 0.055,
) -> np.ndarray:
    """生成纯黑基板上的高分辨率 LED 点阵发光纹理（BGR uint8）。"""
    h, w = digit_mask.shape[:2]
    src = np.zeros((h, w, 3), dtype=np.float32)

    if appearance_mode == "team_digit":
        for c in range(3):
            src[..., c] = digit_mask * float(color_bgr[c])
    elif appearance_mode == "white_digit_border":
        border = make_border_mask((h, w), float(border_thickness), float(border_inset))
        for c in range(3):
            src[..., c] = np.maximum(
                digit_mask * float(white_bgr[c]),
                border * float(color_bgr[c]),
            )
    elif appearance_mode == "team_digit_border":
        border = make_border_mask((h, w), float(border_thickness), float(border_inset))
        for c in range(3):
            src[..., c] = np.maximum(
                digit_mask * float(color_bgr[c]),
                border * float(color_bgr[c]),
            )
    elif appearance_mode in ("team_digit_dots", "white_digit_dots"):
        if not keypoints:
            raise ValueError(f"{appearance_mode} 模式必须提供 keypoints")
        kpts_tuple = tuple((float(x), float(y)) for x, y in keypoints)
        dots = make_corner_dots_mask((h, w), kpts_tuple, float(dot_radius))
        digit_bgr = white_bgr if appearance_mode == "white_digit_dots" else color_bgr
        for c in range(3):
            src[..., c] = np.maximum(
                digit_mask * float(digit_bgr[c]),
                dots * float(color_bgr[c]),
            )
    else:
        raise ValueError(f"不支持的点阵屏幕外观模式：{appearance_mode!r}")

    src_u8 = np.clip(np.rint(src), 0, 255).astype(np.uint8)
    screen = dm.downsample_to_matrix(src_u8, int(rows), int(cols))
    masks = _cached_tiled_masks(str(layout), int(rows), int(cols), int(cell_px))
    filled = dm.fill_by_channel_masks(screen, masks)
    blurred = dm.gaussian_glow(filled.astype(np.float32), float(cell_sigma) * int(cell_px))
    return dm.clip_to_uint8(blurred)
