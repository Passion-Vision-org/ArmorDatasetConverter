# -*- coding: utf-8 -*-
"""矩形 (3)（贴图区）的多假设点阵屏贴图提供器。

支持两种调用方式：
  1. 实例化 DotMatrixPasteProvider(config_path=..., config=..., seed=...)，
     适合自定义配置、指定随机种子以及 Research Harness 集成调用；
  2. 直接调用模块级兼容接口 paste_content(armor_type, color) 与 set_seed(seed)。
"""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from .dot_matrix_render import extract_template_mask, render_emission_texture

_PACKAGE_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _PACKAGE_DIR.parent
_DEFAULT_CONFIG = _PACKAGE_DIR / "config.yaml"
_MAX_TEXTURE_CACHE = 96

# Detection.color_id 约定：0=red, 1=blue
_DETECTION_COLOR_NAMES = {0: "red", 1: "blue"}


@dataclass
class PasteSample:
    """一次贴图采样返回的完整贴图、属性编号与物理渲染参数。"""

    width_m: float
    height_m: float
    image: np.ndarray
    keypoints: list
    obj_type: int
    gain: float
    blur_sigma: float
    color_id: int = 0
    render_mode: str = "emission"
    substrate_scale: float = 0.55
    supersample: int = 1
    rolling_flicker: bool = False
    flicker_freq: float = 4.5
    flicker_phase: float = 0.0
    flicker_min_scale: float = 0.14
    adaptive_circle: Optional[tuple] = None


class DotMatrixPasteProvider:
    """按配置在线采样 2027 点阵屏类别、阵营颜色、物理尺度抖动与传感器退化参数。"""

    def __init__(self, config_path=_DEFAULT_CONFIG, config=None, seed=0, root_dir=_ROOT_DIR):
        self.root_dir = Path(root_dir)
        if config is None:
            config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("配置必须是字典结构")

        self.config = config
        self.dm_cfg = config["dot_matrix"]
        self.dataset_cfg = config.get("dataset", {})
        self.rng = np.random.default_rng(int(seed))
        self._tex_cache = OrderedDict()

        color_names = self.dataset_cfg.get("color_names", ["red", "blue"])
        self._color_names = [str(c).lower() for c in color_names]
        if set(self._color_names) != {"red", "blue"} or len(self._color_names) != 2:
            raise ValueError(f"dataset.color_names 必须包含 'red' 与 'blue'：{self._color_names!r}")
        self._color_to_id = {name: idx for idx, name in enumerate(self._color_names)}

        items = config.get("paste_candidates")
        if not items:
            raise ValueError("配置缺少 paste_candidates 列表")

        canvas_wh = tuple(int(v) for v in self.dm_cfg["canvas_wh"])
        self.candidates = []
        for item in items:
            width, height = float(item["width"]), float(item["height"])
            if not (width > 0 and height > 0):
                raise ValueError(f"paste_candidates 尺寸必须大于 0：{item!r}")
            tpl_path = Path(item["template"])
            if not tpl_path.is_absolute():
                tpl_path = self.root_dir / tpl_path
            adapt = bool(item.get("adapt_to_small", False))
            digit_mask = extract_template_mask(tpl_path, adapt_to_small=adapt, canvas_wh=canvas_wh)
            keypoints = [(float(x), float(y)) for x, y in item["keypoints"]]
            self.candidates.append({
                "name": str(item.get("name", f"class{item['type']}")),
                "type": int(item["type"]),
                "width": width,
                "height": height,
                "digit_mask": digit_mask,
                "keypoints": keypoints,
            })

    @property
    def vehicle_names(self):
        """返回配置的车辆类别名称列表。"""
        names = self.dataset_cfg.get("vehicle_names")
        return list(names) if names else None

    @property
    def color_names(self):
        """返回配置的颜色类别名称列表。"""
        return list(self._color_names)

    @property
    def flip_idx(self):
        """返回配置的水平翻转关键点索引映射。"""
        indices = self.dataset_cfg.get("flip_idx")
        return [int(i) for i in indices] if indices is not None else None

    def set_seed(self, seed):
        """重置内部随机数生成器种子，保证采样结果可复现。"""
        self.rng = np.random.default_rng(int(seed))

    def _sample_weighted(self, weight_map: dict) -> str:
        """按非负权重字典随机抽取一个键名。"""
        keys = list(weight_map.keys())
        weights = np.array([float(weight_map[k]) for k in keys], dtype=np.float64)
        if not keys or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError(f"权重配置非法：{weight_map!r}")
        probs = weights / weights.sum()
        index = int(self.rng.choice(len(keys), p=probs))
        return str(keys[index])

    def _get_emission_texture(self, candidate: dict, color_name: str, appearance: str,
                              layout: str, rows: int, cols: int) -> np.ndarray:
        """从内存缓存获取或按当前参数生成高清点阵发光纹理。"""
        cell_px = int(self.dm_cfg["cell_px"])
        cell_sigma = float(self.dm_cfg["cell_sigma"])
        dots_cfg = self.dm_cfg.get("dots") or {}
        dot_radius = float(dots_cfg.get("radius_frac", 0.055))
        key = (candidate["type"], color_name, appearance, layout, rows, cols,
               cell_px, cell_sigma, dot_radius)
        cached = self._tex_cache.get(key)
        if cached is not None:
            self._tex_cache.move_to_end(key)
            return cached

        colors = self.dm_cfg["colors"]
        color_bgr = colors[color_name]
        white_bgr = colors["white"]
        border_cfg = self.dm_cfg["border"]
        tex = render_emission_texture(
            digit_mask=candidate["digit_mask"],
            color_bgr=color_bgr,
            appearance_mode=appearance,
            rows=rows,
            cols=cols,
            cell_px=cell_px,
            layout=layout,
            cell_sigma=cell_sigma,
            white_bgr=white_bgr,
            border_thickness=float(border_cfg["thickness_frac"]),
            border_inset=float(border_cfg["inset_frac"]),
            keypoints=tuple(candidate["keypoints"]),
            dot_radius=dot_radius,
        )
        self._tex_cache[key] = tex
        if len(self._tex_cache) > _MAX_TEXTURE_CACHE:
            self._tex_cache.popitem(last=False)
        return tex

    def __call__(self, armor_type: int, color: int) -> PasteSample:
        """依据原装甲板阵营颜色与配置权重采样一次 2027 点阵屏贴图参数。"""
        del armor_type
        if bool(self.dm_cfg.get("match_color", True)):
            if int(color) not in _DETECTION_COLOR_NAMES:
                raise ValueError(f"未知的检测颜色编号：{color!r}（仅支持 0=red, 1=blue）")
            color_name = _DETECTION_COLOR_NAMES[int(color)]
        else:
            color_name = self._color_names[int(self.rng.integers(0, len(self._color_names)))]
        out_color_id = self._color_to_id[color_name]

        candidate = self.candidates[int(self.rng.integers(0, len(self.candidates)))]

        j_lo, j_hi = (float(v) for v in self.dm_cfg["size_jitter"])
        if not (0 < j_lo <= j_hi):
            raise ValueError(f"size_jitter 配置非法：{(j_lo, j_hi)!r}")
        width_m = candidate["width"] * float(self.rng.uniform(j_lo, j_hi))
        height_m = candidate["height"] * float(self.rng.uniform(j_lo, j_hi))

        appearance = self._sample_weighted(self.dm_cfg["appearances"])
        layout = self._sample_weighted(self.dm_cfg["layouts"])
        grid_sizes = self.dm_cfg["grid_sizes"]
        rows, cols = (int(v) for v in grid_sizes[int(self.rng.integers(0, len(grid_sizes)))])

        tex = self._get_emission_texture(candidate, color_name, appearance, layout, rows, cols)

        gain_ranges = self.dm_cfg["gain_ranges"]
        if layout == "circle":
            g_lo, g_hi = gain_ranges["circle"]
        elif appearance in ("white_digit_border", "white_digit_dots"):
            g_lo, g_hi = gain_ranges["stripe_white"]
        else:
            g_lo, g_hi = gain_ranges["stripe_color"]
        gain = float(self.rng.uniform(float(g_lo), float(g_hi)))

        s_lo, s_hi = (float(v) for v in self.dm_cfg["glow_sigma_range"])
        glow_sigma = float(self.rng.uniform(s_lo, s_hi))
        sub_lo, sub_hi = (float(v) for v in self.dm_cfg["substrate_scale_range"])
        substrate_scale = float(self.rng.uniform(sub_lo, sub_hi))
        supersample = 2 if layout == "circle" else 1

        flicker_cfg = self.dm_cfg["flicker"]
        rolling_flicker = bool(self.rng.random() < float(flicker_cfg["prob"]))
        f_lo, f_hi = (float(v) for v in flicker_cfg["freq_range"])
        flicker_freq = float(self.rng.uniform(f_lo, f_hi))
        flicker_phase = float(self.rng.uniform(0.0, 2.0 * np.pi))
        flicker_min_scale = float(flicker_cfg["min_scale"])

        adaptive_cfg = self.dm_cfg["adaptive_armor"]
        adaptive_circle = None
        if self.rng.random() < float(adaptive_cfg["prob"]):
            r_lo, r_hi = (float(v) for v in adaptive_cfg["radius_range"])
            d_lo, d_hi = (float(v) for v in adaptive_cfg["dim_scale_range"])
            adaptive_circle = (
                float(self.rng.uniform(0.25, 0.75)),
                float(self.rng.uniform(0.25, 0.75)),
                float(self.rng.uniform(r_lo, r_hi)),
                float(self.rng.uniform(d_lo, d_hi)),
            )

        return PasteSample(
            width_m=width_m,
            height_m=height_m,
            image=tex,
            keypoints=list(candidate["keypoints"]),
            obj_type=candidate["type"],
            color_id=out_color_id,
            gain=gain,
            blur_sigma=glow_sigma,
            render_mode="emission",
            substrate_scale=substrate_scale,
            supersample=supersample,
            rolling_flicker=rolling_flicker,
            flicker_freq=flicker_freq,
            flicker_phase=flicker_phase,
            flicker_min_scale=flicker_min_scale,
            adaptive_circle=adaptive_circle,
        )


_DEFAULT_PROVIDER: Optional[DotMatrixPasteProvider] = None


def set_seed(seed):
    """兼容旧入口：初始化或重置默认 DotMatrixPasteProvider 的随机种子。"""
    global _DEFAULT_PROVIDER
    if _DEFAULT_PROVIDER is None:
        _DEFAULT_PROVIDER = DotMatrixPasteProvider(seed=seed)
    else:
        _DEFAULT_PROVIDER.set_seed(seed)


def paste_content(armor_type: int, color: int) -> PasteSample:
    """兼容旧入口：使用默认 DotMatrixPasteProvider 采样贴图样本。"""
    global _DEFAULT_PROVIDER
    if _DEFAULT_PROVIDER is None:
        _DEFAULT_PROVIDER = DotMatrixPasteProvider(seed=0)
    return _DEFAULT_PROVIDER(armor_type, color)
