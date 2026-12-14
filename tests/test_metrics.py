"""指标测试：CER 边界与行为。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from docscan.core import metrics


class TestCER:
    def test_empty_reference(self):
        assert metrics.cer("", "") == 0.0
        assert metrics.cer("", "abc") == 1.0  # 参考空、识别非空 → 全错

    def test_identical_is_zero(self):
        assert metrics.cer("数字图像处理", "数字图像处理") == 0.0

    def test_all_substitution(self):
        """等长全替换：CER = 1。"""
        assert metrics.cer("abcdef", "uvwxyz") == pytest.approx(1.0)

    def test_all_insertion(self):
        """纯插入：编辑距离 = 插入数。"""
        assert metrics.cer("abc", "xxabc") == pytest.approx(2 / 3)
        assert metrics.cer("abc", "aabbcc") == pytest.approx(1.0)

    def test_whitespace_ignored(self):
        """OCR 的换行与空格不算错误。"""
        assert metrics.cer("数字 图像", "数字\n图像") == 0.0
        assert metrics.cer("hello world", "helloworld") == 0.0

    def test_partial_deletion(self):
        assert metrics.cer("abcdef", "abef") == pytest.approx(2 / 6)

    def test_substitution_cheaper_than_delete_insert(self):
        assert metrics.cer("abcd", "abxd") == pytest.approx(1 / 4)


class TestOcrAccuracy:
    """识别率 = 1 − CER，且不为负（要求⑦的口径）。"""

    def test_perfect_is_one(self):
        assert metrics.ocr_accuracy("数字图像处理", "数字图像处理") == pytest.approx(1.0)

    def test_one_error_in_ten(self):
        assert metrics.ocr_accuracy("abcdefghij", "abcdefghiX") == pytest.approx(0.9)

    def test_insertion_heavy_clamped_to_zero(self):
        """纯插入使 CER > 1 时识别率截断为 0，而不是负数。"""
        assert metrics.ocr_accuracy("abc", "aabbccdd") == 0.0

    def test_empty_reference(self):
        assert metrics.ocr_accuracy("", "") == pytest.approx(1.0)
        assert metrics.ocr_accuracy("", "abc") == 0.0


class TestPSNRSSIMExtras:
    def test_psnr_known_noise(self):
        """高斯噪声解析值验证（σ=0.02 → 34 dB）。"""
        rng = np.random.default_rng(8)
        img = np.full((300, 300), 0.5, np.float32)
        noisy = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1).astype(np.float32)
        assert abs(metrics.psnr(img, noisy) - (-20 * math.log10(0.02))) < 0.05

    def test_ssim_constant_pair_finite(self):
        a = np.full((40, 40), 0.3, np.float32)
        b = np.full((40, 40), 0.3, np.float32)
        v = metrics.ssim(a, b)
        assert np.isfinite(v)
        assert v == pytest.approx(1.0, abs=1e-6)

    def test_size_mismatch_raises(self):
        import numpy as np

        with pytest.raises(ValueError):
            metrics.psnr(np.zeros((10, 10)), np.zeros((20, 20)))


def test_ocr_summary_needs_reference_for_cer():
    """没有参考文本时不能给识别率，有 GT 才补 CER。"""
    from docscan.ocr.engine import OcrSummary

    s = OcrSummary(text="数字图像处理", lines=1, mean_score=0.98, chars=6)
    assert s.cer is None
    assert s.accuracy is None

    same = s.with_reference("数字图像处理")
    assert same.cer == 0.0
    assert same.accuracy == 1.0
    assert same.reference_chars == 6

    missing = s.with_reference("数字图像处理课程")
    assert missing.cer == pytest.approx(2 / 8)
    assert missing.accuracy == pytest.approx(1 - 2 / 8)


def test_ssim_is_dtype_independent():
    """float64 与 float32 必须给同一个 SSIM。

    回归背景：``cv2.filter2D`` 不支持 CV_64F，早期实现把 float64 直接传进去，
    不报错但结果错到离谱（同图自比 0.9999、与原图比 0.0069）。
    """
    import cv2
    import numpy as np

    from docscan.core import metrics

    rng = np.random.default_rng(0)
    x = rng.random((180, 220)).astype(np.float32)
    y = np.clip(x + rng.normal(0, 0.05, x.shape), 0, 1).astype(np.float32)

    value32 = metrics.ssim(x, y)
    value64 = metrics.ssim(x.astype(np.float64), y.astype(np.float64))
    assert abs(value32 - value64) < 1e-6
    assert abs(metrics.ssim(x, x) - 1.0) < 1e-6
    assert abs(metrics.ssim(x.astype(np.float64), x.astype(np.float64)) - 1.0) < 1e-6
    del cv2, np
