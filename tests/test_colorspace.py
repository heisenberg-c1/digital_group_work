"""色彩空间测试：HSV 双向转换与 cv2 oracle 对拍、亮度通道隔离。

要求②的两种亮度定义在这里被固定下来：
* YCbCr 的 Y 是加权和 ``0.299R+0.587G+0.114B``（感知亮度）；
* HSV 的 V 是最大值 ``max(R,G,B)``（明度上限）。
两者对同一像素给不同的「亮度」值，这正是「只改亮度是否引入色偏」实验的
自变量来源，因此必须有测试锁住它们的定义。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from docscan.core import colorspace


def _rand_bgr(shape=(32, 48, 3), seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(shape).astype(np.float32)


class TestHsvOracle:
    def test_matches_cv2_float32_convention(self):
        """与 cv2 对拍：float32 输入时 cv2 用 H∈[0,360)、S,V∈[0,1]。"""
        bgr = _rand_bgr()
        h, s, v = colorspace.bgr_to_hsv(bgr)
        ref = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        dh = np.abs(h - ref[..., 0].astype(np.float64))
        dh = np.minimum(dh, 360.0 - dh)  # 色相环形，359° 与 1° 相邻
        assert dh.max() < 1e-3, f"max|ΔH|={dh.max():.3e}"
        assert np.abs(s - ref[..., 1]).max() < 1e-5
        assert np.abs(v - ref[..., 2]).max() < 1e-6

    @pytest.mark.parametrize(
        ("bgr", "hue"),
        [
            ((0.0, 0.0, 1.0), 0.0),  # BGR 纯红 → H=0
            ((0.0, 1.0, 0.0), 120.0),  # 纯绿 → H=120
            ((1.0, 0.0, 0.0), 240.0),  # 纯蓝 → H=240
            ((0.0, 1.0, 1.0), 60.0),  # 黄 → H=60
            ((1.0, 1.0, 0.0), 180.0),  # 青 → H=180
            ((1.0, 0.0, 1.0), 300.0),  # 品红 → H=300
        ],
    )
    def test_primary_and_secondary_colors(self, bgr, hue):
        px = np.array([[list(bgr)]], dtype=np.float32)
        h, s, v = colorspace.bgr_to_hsv(px)
        assert float(h[0, 0]) == pytest.approx(hue, abs=1e-6)
        assert float(s[0, 0]) == pytest.approx(1.0, abs=1e-6)
        assert float(v[0, 0]) == pytest.approx(1.0, abs=1e-6)

    def test_gray_axis_has_no_hue(self):
        """灰轴 Δ=0，色相无定义 → 约定 H=0、S=0。"""
        gray = np.full((4, 4, 3), 0.5, np.float32)
        h, s, v = colorspace.bgr_to_hsv(gray)
        assert np.allclose(h, 0.0)
        assert np.allclose(s, 0.0)
        assert np.allclose(v, 0.5)

    def test_roundtrip_is_exact(self):
        bgr = _rand_bgr()
        h, s, v = colorspace.bgr_to_hsv(bgr)
        back = colorspace.hsv_to_bgr(h, s, v)
        assert np.abs(back - bgr).max() < 1e-6

    def test_roundtrip_of_cv2_output(self):
        """把 cv2 的 HSV 结果送回我们的反解，也应还原原图。"""
        bgr = _rand_bgr(seed=1)
        ref = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        back = colorspace.hsv_to_bgr(ref[..., 0], ref[..., 1], ref[..., 2])
        assert np.abs(back - bgr).max() < 1e-5

    def test_gray_input_rejected(self):
        with pytest.raises(ValueError):
            colorspace.bgr_to_hsv(np.zeros((8, 8), np.float32))


class TestLumaChannelIsolation:
    def test_apply_on_value_keeps_hue_and_saturation(self):
        """只改 V：H、S 必须逐像素不变（这是要求②的核心论点）。"""
        bgr = _rand_bgr()
        h0, s0, _ = colorspace.bgr_to_hsv(bgr)
        out = colorspace.apply_on_value(bgr, lambda v: np.sqrt(v))
        h1, s1, v1 = colorspace.bgr_to_hsv(out)

        colored = s0 > 1e-3  # 灰轴色相无定义，排除
        dh = np.abs(h1 - h0)
        dh = np.minimum(dh, 360.0 - dh)
        assert dh[colored].max() < 1e-3
        assert np.abs(s1 - s0)[colored].max() < 1e-5
        assert np.allclose(v1, np.sqrt(np.clip(colorspace.bgr_to_hsv(bgr)[2], 0, 1)), atol=1e-5)

    def test_apply_on_luma_keeps_chroma_in_gamut(self):
        """色域内：只改 Y 时 Cb/Cr 严格不变（要求②的核心论点）。"""
        # 低饱和、中灰偏彩：压暗 20% 不会让任何通道越界
        base = np.full((16, 16, 3), 0.5, np.float32)
        base[..., 0] = 0.45
        base[..., 1] = 0.50
        base[..., 2] = 0.55
        _, cb0, cr0 = colorspace.bgr_to_ycbcr(base)
        out = colorspace.apply_on_luma(base, lambda y: y * 0.8)
        _, cb1, cr1 = colorspace.bgr_to_ycbcr(out)
        assert np.abs(cb1 - cb0).max() < 1e-6
        assert np.abs(cr1 - cr0).max() < 1e-6

    def test_out_of_gamut_clipping_alters_chroma(self):
        """色域外：饱和色被压暗时通道越界裁剪，色度必然改变。

        这不是实现缺陷，而是 RGB 立方体的几何约束——「只动亮度不动色度」
        只在结果仍落在 [0,1]³ 内成立。报告里必须给出这个边界，否则
        「分离亮度与色度」的结论会被反例击穿。
        """
        bgr = _rand_bgr(seed=2)  # 大量通道接近 0 或 1
        _, cb0, _cr0 = colorspace.bgr_to_ycbcr(bgr)
        out = colorspace.apply_on_luma(bgr, lambda y: y * 0.8)
        _, cb1, _cr1 = colorspace.bgr_to_ycbcr(out)
        assert np.abs(cb1 - cb0).max() > 1.0, "饱和图压暗却不越界，说明构造的用例不成立"

    def test_two_luma_definitions_differ(self):
        """Y（加权和）与 V（最大值）对同一像素给出不同的亮度。"""
        bgr = _rand_bgr(seed=3)
        y, _, _ = colorspace.bgr_to_ycbcr(bgr)
        _, _, v = colorspace.bgr_to_hsv(bgr)
        diff = np.abs(y / 255.0 - v)
        assert diff.max() > 0.05, "两种亮度定义若相同，要求②的对照实验就失去自变量"
