"""空间域增强：伽马（LUT）、对比度拉伸、直方图均衡、CLAHE。"""

from __future__ import annotations

import cv2
import numpy as np

from docscan.core.colorspace import apply_on_luma
from docscan.core.types import Image, to_float, to_uint8


def _validate_gamma(gamma: float) -> None:
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"gamma 必须为有限正数，收到 {gamma}")


def gamma_lut(gamma: float = 1.0) -> np.ndarray:
    """构建伽马校正查找表（uint8，256 项）。

    变换::

        out = 255 · (in / 255)^(1/γ)

    γ > 1 提亮暗部，γ < 1 压暗。γ = 1 时为严格恒等映射。

    Raises:
        ValueError: gamma 非有限正数。
    """
    _validate_gamma(gamma)
    lut = np.rint(255.0 * (np.arange(256, dtype=np.float64) / 255.0) ** (1.0 / gamma))
    return np.clip(lut, 0, 255).astype(np.uint8)


def apply_gamma(img: Image, gamma: float = 1.0) -> Image:
    """伽马校正，彩色图只映射 Y，保持 uint8 / float32 输入的 dtype。

    灰度 uint8 走 LUT；彩色图在浮点 Y 通道映射，避免逐通道幂运算偏色。
    与其他 Y 通道增强一致，超出 BGR 色域的结果会被裁剪。
    """
    _validate_gamma(gamma)
    if gamma == 1.0:
        return img.copy()
    if img.ndim == 3:
        out = apply_on_luma(img, lambda y: 255.0 * (y / 255.0) ** (1.0 / gamma))
        return to_uint8(out) if img.dtype == np.uint8 else out
    if img.dtype == np.uint8:
        return cv2.LUT(img, gamma_lut(gamma))
    arr = to_float(img)
    return np.clip(arr ** (1.0 / gamma), 0.0, 1.0).astype(np.float32)


def contrast_stretch(
    img: Image, *, low_pct: float = 1.0, high_pct: float = 99.0
) -> Image:
    """百分位对比度拉伸：把 [p_low, p_high] 线性映射到 [0, 1]。

    彩色图仅根据 Y 的分位数拉伸亮度，不在 BGR 三通道上混算分位数。
    常数图（lo == hi）不除零，直接返回原值域内的常数。
    """
    if not np.isfinite([low_pct, high_pct]).all() or not 0 <= low_pct < high_pct <= 100:
        raise ValueError("拉伸分位数必须满足 0 <= low_pct < high_pct <= 100 且为有限数")

    def _stretch(plane: np.ndarray) -> np.ndarray:
        lo = float(np.percentile(plane, low_pct))
        hi = float(np.percentile(plane, high_pct))
        if hi - lo < 1e-8:
            return plane
        return np.clip((plane - lo) / (hi - lo), 0.0, 1.0)

    arr = to_float(img)
    if arr.ndim == 3:
        return apply_on_luma(arr, lambda y: _stretch(y / 255.0) * 255.0)
    return _stretch(arr).astype(np.float32)


def hist_equalize(img: Image) -> Image:
    """直方图均衡，只在亮度通道执行（避免彩色图偏色）。"""
    arr = to_uint8(to_float(img)) if img.dtype != np.uint8 else img
    if arr.ndim == 2:
        return cv2.equalizeHist(arr)
    out = apply_on_luma(
        to_float(arr),
        lambda y: cv2.equalizeHist(np.rint(y).astype(np.uint8)).astype(np.float64),
    )
    return out


def clahe(img: Image, *, clip_limit: float = 2.0, grid_size: int = 8) -> Image:
    """限制对比度自适应直方图均衡（CLAHE），同样只在亮度通道执行。

    Args:
        clip_limit: 削波阈值，越小越接近恒等（→0 时输出≈输入）。
        grid_size: 网格划分数。
    """
    arr = to_uint8(to_float(img)) if img.dtype != np.uint8 else img
    engine = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))

    def _apply(y: np.ndarray) -> np.ndarray:
        return engine.apply(np.rint(y).astype(np.uint8)).astype(np.float64)

    if arr.ndim == 2:
        return engine.apply(arr)
    return apply_on_luma(to_float(arr), _apply)
