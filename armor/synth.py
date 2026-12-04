# -*- coding: utf-8 -*-
"""矩形提取与合成：PlateSynth。

对一张图里的每个装甲板：
  1. 用四个角点求出「装甲板平面 -> 图像」的单应矩阵 H；
  2. (1) 采样区：先保留亮度不高于平均亮度的像素，再按亮度取其中最暗的 dark_ratio，统计各通道均值与方差；
  3. (2) 填充区：把 (2) 边界外的像素按随机方向向内拉伸覆盖整个区域，再叠加同方差噪声；
  4. (3) 贴图区：由 paste_fn 提供点阵发光内容或传统贴图，完成物理透视采样与光晕叠加，
     并把贴图关键点经连续单应矩阵 H 精确投影到图像上生成归一化标注。
"""
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from .detector import ArmorDetector
from .homography import plane_corners, solve_homography, texture_to_plane
from .paste_providers import PasteSample

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
DEFAULT_CONFIG = PACKAGE_DIR / "config.yaml"
DEFAULT_MODEL = ROOT_DIR / "models" / "0726.onnx"
MIN_TEXTURE_PX = 8      # 目标区纹理边长下限（像素）
MAX_TEXTURE_PX = 4096   # 目标区纹理边长上限（像素）
FILL_MARGIN = 0.35      # (2) 每边外扩比例：用外扩的一圈提供边界外像素
FILL_PARTS = (3, 7)     # (2) 随机分割的份数范围（3~6 块，每块一个拉伸方向）


def _validate_config(config):
    """校验配置字典中的几何尺寸合法性。"""
    if not isinstance(config, dict) or "plate_types" not in config:
        raise ValueError("配置缺少 plate_types")
    for name, spec in config["plate_types"].items():
        for key in ("size", "sample", "fill"):
            rect = spec[key]
            if not (float(rect["width"]) > 0 and float(rect["height"]) > 0):
                raise ValueError(f"config：{name}.{key} 的宽高必须大于 0")
    return config


def _load_config(path):
    """读取 config.yaml 并检查基本几何字段。"""
    with open(path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    return _validate_config(config)


def _rect(spec, key):
    """取出配置里的一个矩形，返回 (宽, 高)，单位米。"""
    rect = spec[key]
    return float(rect["width"]), float(rect["height"])


class PlateSynth:
    """把一张图里所有装甲板按配置替换掉，并返回替换后的图像和物体标注。

    构造参数：
        paste_fn      : 贴图区提供函数，输入 (armor_type, color)，返回 PasteSample 或旧版七元组
        model_path    : 0726.onnx 路径（仅 load_detector=True 时加载）
        config_path   : config.yaml 路径（config=None 时使用）
        seed          : 随机种子，控制随机分块、拉伸方向与传感器噪声
        config        : 可选内存字典配置，优先于 config_path
        load_detector : 仅使用外部标注（例如 XJTLU 人工标签）时可设为 False 跳过加载 ONNX
    """

    def __init__(self, paste_fn, model_path=DEFAULT_MODEL, config_path=DEFAULT_CONFIG,
                 seed=0, config=None, load_detector=True):
        if not callable(paste_fn):
            raise TypeError("paste_fn 必须是可调用的函数")
        self.paste_fn = paste_fn
        self.config = _validate_config(config) if config is not None else _load_config(config_path)
        self.detector = ArmorDetector(model_path) if load_detector else None
        self.rng = np.random.default_rng(int(seed))

    # ------------------------------------------------------------------ 对外接口
    def process(self, image, detections=None):
        """输入一张 BGR 图像与可选检测列表，返回 (替换后的图像, 物体列表)。"""
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image 必须是 HxWx3 的 BGR 图像")

        if detections is None:
            if self.detector is None:
                raise RuntimeError("未加载内置检测器，调用 process() 时必须显式传入 detections")
            detections = self.detector.detect(image)

        # 全部装甲板先基于原图完成采样，再统一往图上写，避免一块板的填充区覆盖相邻板的采样区
        jobs = []
        for detection in detections:
            try:
                plan = self._plan(detection)
            except np.linalg.LinAlgError:
                continue  # 关键点退化（三点共线等），跳过该目标
            stats = self._sample(image, plan["sample"])
            if stats is not None:
                jobs.append((plan, stats))

        result = image.copy()
        objects = []
        for plan, stats in jobs:
            self._fill(result, plan["fill"], stats)
            sample = plan["paste_sample"]
            if sample.render_mode == "emission":
                self._paste_emission(result, plan["H"], sample, stats)
            else:
                self._paste_legacy(result, plan["paste"], sample.image, stats,
                                   sample.gain, sample.blur_sigma)
            obj = self._make_object(plan, result.shape)
            if obj is not None:
                objects.append(obj)
        return result, objects

    # ------------------------------------------------------------------ 几何
    def _plan(self, detection):
        """求单应矩阵 H、三个目标矩形、贴图采样结果及关键点。"""
        spec = self._spec_for_label(detection.label)
        plate_w, plate_h = _rect(spec, "size")

        points = np.asarray(detection.landmarks, dtype=np.float64)
        H = solve_homography(plane_corners(plate_w / 2.0, plate_h / 2.0), points)

        ppm_w = 0.5 * (np.linalg.norm(points[0] - points[3]) + np.linalg.norm(points[1] - points[2])) / plate_w
        ppm_h = 0.5 * (np.linalg.norm(points[0] - points[1]) + np.linalg.norm(points[3] - points[2])) / plate_h

        sample_w, sample_h = _rect(spec, "sample")
        fill_w, fill_h = _rect(spec, "fill")
        paste_sample, paste_keypoints = self._paste_content(detection)

        return {
            "H": H,
            "sample": self._target(H, ppm_w, ppm_h, sample_w, sample_h),
            "fill": self._target(H, ppm_w, ppm_h, fill_w, fill_h),
            "paste": self._target(H, ppm_w, ppm_h, paste_sample.width_m, paste_sample.height_m),
            "paste_sample": paste_sample,
            "paste_keypoints": paste_keypoints,
        }

    def _paste_content(self, detection):
        """调用 paste_fn 并统一包装为 PasteSample 与合法关键点数组。"""
        result = self.paste_fn(int(detection.label), int(detection.color_id))
        if isinstance(result, PasteSample):
            sample = result
        elif isinstance(result, (tuple, list)) and len(result) == 7:
            width_m, height_m, image, keypoints, obj_type, gain, blur_sigma = result
            sample = PasteSample(
                width_m=float(width_m),
                height_m=float(height_m),
                image=np.asarray(image),
                keypoints=keypoints,
                obj_type=int(obj_type),
                color_id=int(detection.color_id),
                gain=float(gain),
                blur_sigma=float(blur_sigma),
                render_mode="legacy",
            )
        else:
            raise TypeError("paste_fn 必须返回 PasteSample 或旧版七元组")

        if not (sample.width_m > 0 and sample.height_m > 0):
            raise ValueError(f"贴图物理尺寸必须大于 0：({sample.width_m!r}, {sample.height_m!r})")
        img = np.asarray(sample.image)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"贴图图像必须是 HxWx3 BGR，实际形状 {img.shape}")
        keypoints = np.asarray(sample.keypoints, dtype=np.float64).reshape(-1, 2)
        if keypoints.size and not np.isfinite(keypoints).all():
            raise ValueError("贴图关键点必须是有限数值")
        if not sample.gain > 0:
            raise ValueError(f"gain 必须大于 0：{sample.gain!r}")
        if not sample.blur_sigma >= 0:
            raise ValueError(f"blur_sigma 必须大于等于 0：{sample.blur_sigma!r}")
        sample.image = img
        return sample, keypoints

    def _spec_for_label(self, label):
        """按类别 label 找原底图大/小装甲板配置（label 1、8 为大装甲板）。"""
        for spec in self.config["plate_types"].values():
            if int(label) in spec["labels"]:
                return spec
        raise ValueError(f"config 里没有为类别 {label!r} 配置装甲板类型")

    def _target(self, H, ppm_w, ppm_h, width_m, height_m):
        """构造目标矩形的纹理分辨率与「纹理像素 -> 图像像素」单应矩阵 W。"""
        tex_w = int(round(width_m * ppm_w))
        tex_h = int(round(height_m * ppm_h))
        tex_w = min(MAX_TEXTURE_PX, max(MIN_TEXTURE_PX, tex_w))
        tex_h = min(MAX_TEXTURE_PX, max(MIN_TEXTURE_PX, tex_h))
        W = H @ texture_to_plane(width_m, height_m, tex_w, tex_h)
        return {"width_m": width_m, "height_m": height_m,
                "tex_w": tex_w, "tex_h": tex_h, "W": W}

    # ------------------------------------------------------------------ 三步渲染
    def _sample(self, image, target):
        """(1) 采样：取采样区内最暗的 dark_ratio 像素统计 BGR 均值与方差。"""
        inv_W = np.linalg.inv(target["W"])
        size = (target["tex_w"], target["tex_h"])
        texture = cv2.warpPerspective(image, inv_W, size, flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        ones = np.full(image.shape[:2], 255, dtype=np.uint8)
        mask = cv2.warpPerspective(ones, inv_W, size, flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0

        pixels = texture[mask].astype(np.float64)
        if pixels.shape[0] < 8:
            return None
        brightness = pixels.mean(axis=1)
        below_mean = brightness <= brightness.mean()
        candidates = pixels[below_mean]
        candidate_brightness = brightness[below_mean]
        count = max(1, int(round(self.config["sampling"]["dark_ratio"] * candidates.shape[0])))
        darkest = candidates[np.argsort(candidate_brightness, kind="stable")[:count]]
        return {"mean": darkest.mean(axis=0), "var": darkest.var(axis=0)}

    def _noise(self, target, stats):
        """生成与背景采样方差匹配的逐通道高斯白噪声。"""
        gain = float(self.config["fill"]["noise_gain"])
        std = np.sqrt(np.maximum(stats["var"], 0.0)) * gain
        return self.rng.normal(0.0, 1.0, size=(target["tex_h"], target["tex_w"], 3)) * std[None, None, :]

    def _fill(self, image, target, stats):
        """(2) 填充：把边界外像素按 Voronoi 分块随机方向拉伸填满内部并叠加噪声。"""
        low, high = (float(v) for v in self.config["fill"]["clip"])
        tex_w, tex_h = target["tex_w"], target["tex_h"]
        width_m, height_m = target["width_m"], target["height_m"]

        band_x = max(4, int(round(FILL_MARGIN * tex_w)))
        band_y = max(4, int(round(FILL_MARGIN * tex_h)))
        exp_w, exp_h = tex_w + 2 * band_x, tex_h + 2 * band_y
        H = target["W"] @ np.linalg.inv(texture_to_plane(width_m, height_m, tex_w, tex_h))
        W_exp = H @ texture_to_plane(width_m * exp_w / tex_w, height_m * exp_h / tex_h, exp_w, exp_h)
        expanded = cv2.warpPerspective(image, np.linalg.inv(W_exp), (exp_w, exp_h),
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        parts = int(self.rng.integers(FILL_PARTS[0], FILL_PARTS[1]))
        seeds = np.stack([self.rng.uniform(0, tex_w, parts),
                          self.rng.uniform(0, tex_h, parts)], axis=1)
        yy, xx = np.mgrid[0:tex_h, 0:tex_w].astype(np.float64)
        distance = (xx[..., None] - seeds[:, 0]) ** 2 + (yy[..., None] - seeds[:, 1]) ** 2
        labels = np.argmin(distance, axis=2)

        map_x = np.zeros((tex_h, tex_w), dtype=np.float32)
        map_y = np.zeros((tex_h, tex_w), dtype=np.float32)
        offset = max(1.0, round(0.03 * min(tex_w, tex_h)))
        eps = 1e-9
        for part in range(parts):
            section = labels == part
            if not section.any():
                continue
            angle = self.rng.uniform(0.0, 2.0 * np.pi)
            dx, dy = np.cos(angle), np.sin(angle)
            tx = np.where(dx > eps, (tex_w - 1 - xx) / np.maximum(dx, eps),
                          np.where(dx < -eps, (0.0 - xx) / np.minimum(dx, -eps), np.inf))
            ty = np.where(dy > eps, (tex_h - 1 - yy) / np.maximum(dy, eps),
                          np.where(dy < -eps, (0.0 - yy) / np.minimum(dy, -eps), np.inf))
            t = np.minimum(tx, ty) + offset
            qx = np.clip(xx + t * dx + band_x, 0, exp_w - 1)
            qy = np.clip(yy + t * dy + band_y, 0, exp_h - 1)
            map_x[section] = qx[section].astype(np.float32)
            map_y[section] = qy[section].astype(np.float32)

        fill_tex = cv2.remap(expanded, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        texture = fill_tex.astype(np.float32) + self._noise(target, stats)
        self._blend(image, np.clip(np.rint(texture), low, high).astype(np.uint8), target["W"])

    def _paste_emission(self, image, H, sample: PasteSample, stats):
        """(3) 物理发光点阵渲染：暗黑基板融合背景，高清点阵直接透视采样并叠加光学光晕。"""
        img_h, img_w = image.shape[:2]
        quad_pts = plane_corners(sample.width_m / 2.0, sample.height_m / 2.0)
        quad_homo = np.hstack([quad_pts, np.ones((4, 1))])
        quad_px = (H @ quad_homo.T).T
        quad_px = quad_px[:, :2] / quad_px[:, 2:3]

        pad = max(8, int(math.ceil(6.0 * sample.blur_sigma)) + 6)
        rx0 = max(0, int(math.floor(quad_px[:, 0].min())) - pad)
        ry0 = max(0, int(math.floor(quad_px[:, 1].min())) - pad)
        rx1 = min(img_w, int(math.ceil(quad_px[:, 0].max())) + pad)
        ry1 = min(img_h, int(math.ceil(quad_px[:, 1].max())) + pad)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw <= 0 or rh <= 0:
            return

        T_roi = np.array([[1.0, 0.0, -float(rx0)],
                          [0.0, 1.0, -float(ry0)],
                          [0.0, 0.0, 1.0]], dtype=np.float64)

        # 1) 屏幕未发光基板与环境暗部保持一致，避免整块泛灰
        panel_bgr = np.clip(stats["mean"] * sample.substrate_scale, 3.0, 20.0).astype(np.float32)
        panel_tex = np.broadcast_to(panel_bgr[None, None, :], (16, 16, 3)).astype(np.uint8)
        W_panel = T_roi @ H @ texture_to_plane(sample.width_m, sample.height_m, 16, 16)
        warped_panel = cv2.warpPerspective(panel_tex, W_panel, (rw, rh), flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        alpha_panel = cv2.warpPerspective(np.full((16, 16), 255, dtype=np.uint8), W_panel, (rw, rh),
                                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                          borderValue=0).astype(np.float32) / 255.0
        alpha_3 = alpha_panel[..., None]

        roi_base = image[ry0:ry1, rx0:rx1].astype(np.float32)
        base = roi_base * (1.0 - alpha_3) + warped_panel.astype(np.float32) * alpha_3

        # 2) 在高分辨率点阵图上叠加可选局部自适应衰减与卷帘快门条纹，再直接单应透视采样
        tex_src = sample.image.astype(np.float32)
        src_h, src_w = tex_src.shape[:2]
        if sample.adaptive_circle is not None:
            cx, cy, radius, dim_scale = sample.adaptive_circle
            yy, xx = np.mgrid[0:src_h, 0:src_w].astype(np.float32)
            dist = np.sqrt(((xx / src_w) - cx) ** 2 + ((yy / src_h) - cy) ** 2)
            dim_mask = np.where(dist < radius, dim_scale, 1.0).astype(np.float32)
            dim_mask = cv2.GaussianBlur(dim_mask, (0, 0), sigmaX=max(2.0, 0.015 * min(src_w, src_h)))
            tex_src *= dim_mask[..., None]

        if sample.rolling_flicker:
            yy = np.linspace(0.0, 1.0, src_h, dtype=np.float32)[:, None]
            xx = np.linspace(0.0, 1.0, src_w, dtype=np.float32)[None, :]
            phase = 2.0 * np.pi * (sample.flicker_freq * yy + 0.35 * xx) + sample.flicker_phase
            pulse = np.clip(0.55 + 0.65 * np.cos(phase), sample.flicker_min_scale, 1.0)
            tex_src *= pulse[..., None]

        W_src = T_roi @ H @ texture_to_plane(sample.width_m, sample.height_m, src_w, src_h)
        if sample.supersample <= 1:
            warped_emit = cv2.warpPerspective(tex_src, W_src, (rw, rh), flags=cv2.INTER_LINEAR,
                                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0))
        else:
            ss = int(sample.supersample)
            S = np.diag([float(ss), float(ss), 1.0])
            big = cv2.warpPerspective(tex_src, S @ W_src, (rw * ss, rh * ss), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0))
            warped_emit = cv2.resize(big, (rw, rh), interpolation=cv2.INTER_AREA)

        # 3) 发光层单独施加增益与不截断于矩形边界的高斯光晕
        lit = warped_emit * sample.gain
        if sample.blur_sigma > 0:
            bloom = cv2.GaussianBlur(lit, (0, 0), sigmaX=sample.blur_sigma, sigmaY=sample.blur_sigma,
                                     borderType=cv2.BORDER_CONSTANT)
            lit = 0.78 * lit + 0.45 * bloom

        combined = base + lit

        # 4) 在屏幕覆盖区域内注入与背景采样方差一致的同方差噪声
        std = np.sqrt(np.maximum(stats["var"], 1.0)) * float(self.config["fill"]["noise_gain"])
        noise = self.rng.normal(0.0, 1.0, size=(rh, rw, 3)) * std[None, None, :]
        combined += noise * alpha_3

        image[ry0:ry1, rx0:rx1] = np.clip(np.rint(combined), 0, 255).astype(np.uint8)

    def _paste_legacy(self, image, target, content, stats, gain, blur_sigma):
        """旧版常规贴图流程，保留用于七元组返回接口。"""
        if content.shape[1] != target["tex_w"] or content.shape[0] != target["tex_h"]:
            shrinking = content.shape[1] > target["tex_w"] or content.shape[0] > target["tex_h"]
            content = cv2.resize(content, (target["tex_w"], target["tex_h"]),
                                 interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)

        height, width = image.shape[:2]
        warped = cv2.warpPerspective(content, target["W"], (width, height), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        mask = np.full(content.shape[:2], 255, dtype=np.uint8)
        alpha = cv2.warpPerspective(mask, target["W"], (width, height), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        alpha = (alpha.astype(np.float32) / 255.0)[..., None]

        base = image.astype(np.float32)
        pasted = base * (1.0 - alpha) + warped.astype(np.float32) * alpha
        processed = pasted * gain
        processed = processed * alpha + pasted * (1.0 - alpha)

        if blur_sigma > 0:
            blurred = cv2.GaussianBlur(processed.astype(np.float32), (0, 0),
                                       sigmaX=blur_sigma, sigmaY=blur_sigma,
                                       borderType=cv2.BORDER_REPLICATE)
            processed = blurred * alpha + pasted * (1.0 - alpha)

        ys, xs = np.nonzero(alpha[..., 0] > 0)
        if ys.size:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            std = np.sqrt(np.maximum(stats["var"], 0.0)) * float(self.config["fill"]["noise_gain"])
            noise = self.rng.normal(0.0, 1.0, size=(y1 - y0, x1 - x0, 3)) * std[None, None, :]
            processed[y0:y1, x0:x1] += noise * alpha[y0:y1, x0:x1]

        image[...] = np.clip(np.rint(processed), 0, 255).astype(np.uint8)

    @staticmethod
    def _blend(image, texture, W):
        """把 texture 通过单应 W 贴到 image 上（带软边 alpha 合成，原地修改 image）。"""
        h, w = image.shape[:2]
        warped = cv2.warpPerspective(texture, W, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        mask = np.full(texture.shape[:2], 255, dtype=np.uint8)
        alpha = cv2.warpPerspective(mask, W, (w, h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        alpha = (alpha.astype(np.float32) / 255.0)[..., None]
        blended = image.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha
        image[...] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ 标注
    def _make_object(self, plan, image_shape):
        """将归一化关键点直接通过单应矩阵 H 从装甲板平面投影到输出图像坐标。"""
        keypoints = plan["paste_keypoints"]
        if keypoints.shape[0] == 0:
            return None
        sample = plan["paste_sample"]
        X = (keypoints[:, 0] - 0.5) * sample.width_m
        Y = (0.5 - keypoints[:, 1]) * sample.height_m
        homogeneous = np.stack([X, Y, np.ones_like(X)], axis=1)
        image_px = (plan["H"] @ homogeneous.T).T
        image_px = image_px[:, :2] / image_px[:, 2:3]

        height, width = image_shape[:2]
        normalized = image_px / np.array([width, height], dtype=np.float64)
        x0, y0 = normalized.min(axis=0)
        x1, y1 = normalized.max(axis=0)
        x0, y0 = max(float(x0), 0.0), max(float(y0), 0.0)
        x1, y1 = min(float(x1), 1.0), min(float(y1), 1.0)
        if x1 <= x0 or y1 <= y0:
            return None
        return {
            "type": int(sample.obj_type),
            "color": int(sample.color_id),
            "bbox": [(x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0],
            "keypoints": np.clip(normalized, 0.0, 1.0).tolist(),
        }
