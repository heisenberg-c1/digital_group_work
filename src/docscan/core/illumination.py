"""光照归一：背景估计去阴影、Retinex。

算法在 float32[0,1] 域工作。

去阴影原理：纸面是大面积亮区，文字是高频细节。用「形态学闭运算 + 大核高斯」
估计光照场（闭运算把暗色笔画填掉、保留纸面亮度），再用原图除以光照场，
把亮度变化「约掉」—— 除法对乘性光照是精确逆操作，对加性阴影是良好近似。

Retinex（SSR/MSR）：log(I) - log(I * G) 的多尺度加权和，把「反射率 × 光照」
分解成反射率估计，输出经 min-max 归一保证值域。
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from docscan.core import colorspace
from docscan.core.types import Image, to_float, to_uint8


def _channels(arr: Image) -> list[np.ndarray]:
    return [arr] if arr.ndim == 2 else [arr[..., i] for i in range(arr.shape[2])]


def _merge(channels: list[np.ndarray], like: Image) -> Image:
    if like.ndim == 2:
        return channels[0]
    return np.stack(channels, axis=-1)


def _odd_kernel(sigma: float) -> int:
    """由 sigma 推导奇数核边长（±3σ 覆盖 99.7% 能量）。"""
    return int(2 * round(max(sigma, 1.0)) + 1) | 1


def estimate_background(
    img: Image, *, sigma: float = 30.0, exclude_mask: np.ndarray | None = None
) -> Image:
    """估计光照场（低频亮度分布），输出与输入同形状的 float32[0,1]。

    步骤：每通道先做大核闭运算（把暗色笔画填成纸面亮度），
    再做大核高斯平滑（消除闭运算留下的块状痕迹）。
    """
    arr = to_float(img)
    if exclude_mask is not None:
        # 用最近的纸面亮度填充彩色区域，再估计平滑光照场。
        indices = distance_transform_edt(exclude_mask, return_distances=False, return_indices=True)
        arr = arr[tuple(indices)]
    k = _odd_kernel(sigma)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ks = _odd_kernel(sigma / 2.0)
    bgs = []
    for ch in _channels(arr):
        closed = cv2.morphologyEx(
            to_uint8(ch), cv2.MORPH_CLOSE, kernel, iterations=1
        )
        bgs.append(to_float(cv2.GaussianBlur(closed, (ks, ks), max(sigma / 2.0, 1.0))))
    return _merge(bgs, arr)


def remove_shading(
    img: Image, *, sigma: float = 30.0, percentile: float = 97.0, strength: float = 1.0
) -> Image:
    """背景估计相除去阴影，彩色输入仅校正 Y 并保护色度。

    公式::

        out = clip( (I / BG) / percentile(I / BG, p) , 0, 1)

    除法把乘性光照归一；再用高分位数把纸面亮度拉回 ~1.0，
    避免整图偏暗或偏亮。

    Args:
        img: BGR 或灰度图。
        sigma: 光照场平滑尺度，越大保留的光照起伏越少。
        percentile: 归一化分位数，纸面占比极高时可调低到 90。
        strength: 0=原图，1=完全校正；供 UI 做前后对比。

    Returns:
        float32[0,1] 图像（uint8 输入也返回 float，便于与后续模块衔接）。
    """
    arr = to_float(img)
    if arr.ndim == 3:
        y, cb, cr = colorspace.bgr_to_ycbcr(arr)
        _, saturation, _ = colorspace.bgr_to_hsv(arr)
        excluded = saturation > 0.15
        # 几乎整幅被判为彩色（强偏色、彩色纸）时，等于没有纸面参照。
        # 这里按比例判而不是 excluded.all()：JPEG 压缩会让极少数近黑像素
        # 恰好三通道相等（S≈0），这些像素一旦成为唯一「参照」，
        # distance_transform 就会把整页背景填成墨色，输出一大片黑块。
        if excluded.mean() >= 0.9:
            return arr.copy()
        plane = (y / 255.0).astype(np.float32)
        bg = estimate_background(plane, sigma=sigma, exclude_mask=excluded)
    else:
        plane = arr
        bg = estimate_background(plane, sigma=sigma)
    ratio = plane / np.maximum(bg, 1e-4)
    ref = max(float(np.percentile(ratio, percentile)), 1e-4)
    corrected = np.clip(ratio / ref, 0.0, 1.0)
    output = plane * (1 - strength) + corrected * strength
    if arr.ndim == 3:
        # 固定 Cb/Cr 时，Y 的改变量等量加到 B/G/R。限制改变量可避免裁剪偏色。
        delta = np.clip(output - plane, -arr.min(axis=2), 1.0 - arr.max(axis=2))
        return colorspace.ycbcr_to_bgr((plane + delta) * 255.0, cb, cr)
    return np.clip(output, 0.0, 1.0)


def retinex(
    img: Image,
    *,
    sigmas: tuple[float, ...] = (15.0, 80.0, 250.0),
    weights: tuple[float, ...] | None = None,
) -> Image:
    """多尺度 Retinex（MSR）。

    公式::

        R = Σ w_i · [ log(I + ε) − log(I * G_i + ε) ] / Σ w_i

    多尺度兼顾动态范围压缩（小 σ）与色彩保真（大 σ）。

    Args:
        sigmas: 各尺度高斯标准差。
        weights: 对应权重，默认等权。

    Returns:
        float32[0,1]，逐通道 min-max 归一，无 NaN、无负值。
    """
    arr = to_float(img)
    if weights is None:
        weights = tuple([1.0] * len(sigmas))
    if len(weights) != len(sigmas):
        raise ValueError("sigmas 与 weights 长度不一致")

    if not sigmas or not np.isfinite(sigmas).all() or np.any(np.asarray(sigmas) <= 0):
        raise ValueError("sigmas 必须非空且全部为有限正数")
    if (
        not np.isfinite(weights).all()
        or np.any(np.asarray(weights) < 0)
        or not np.isfinite(sum(weights))
        or sum(weights) <= 0
    ):
        raise ValueError("weights 必须为有限非负数且总和为有限正数")

    eps = 1.0 / 255.0
    log_i = np.log(arr + eps)
    acc = np.zeros_like(arr)
    for w, sigma in zip(weights, sigmas, strict=True):
        blur = cv2.GaussianBlur(arr, (_odd_kernel(sigma), _odd_kernel(sigma)), sigma)
        acc = acc + w * (log_i - np.log(blur + eps))
    acc /= sum(weights)

    out = np.empty_like(acc)
    for i, ch in enumerate(_channels(acc)):
        lo, hi = float(ch.min()), float(ch.max())
        out_ch = (ch - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(ch)
        if arr.ndim == 2:
            out = out_ch
        else:
            out[..., i] = out_ch
    return np.clip(out, 0.0, 1.0).astype(np.float32)
