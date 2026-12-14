"""PDF 导出测试。"""

from __future__ import annotations

import re

import numpy as np
import pytest

from conftest import make_page
from docscan.core import binarize
from docscan.io.exporter import export_pdf


def _bw_page() -> np.ndarray:
    return binarize.adaptive(binarize.to_gray(make_page(300, 420)), block_size=31, c=10.0)


def _bits_per_component(path) -> int:
    """从 PDF 原始字节里读图像流的位深（Pillow 不暴露该元数据）。"""
    match = re.search(rb"/BitsPerComponent\s+(\d+)", path.read_bytes())
    return int(match.group(1)) if match else 8


class TestExportPdf:
    def test_page_count_roundtrip(self, tmp_path):
        """导出的 PDF 页数 = 输入页数，可被 pypdfium2 重新打开。"""
        pypdfium2 = pytest.importorskip("pypdfium2")
        pages = [_bw_page() for _ in range(3)]
        out = export_pdf(pages, tmp_path / "doc.pdf")
        assert out.exists()

        pdf = pypdfium2.PdfDocument(str(out))
        assert len(pdf) == 3
        pdf.close()

    def test_bw_pdf_g4_smaller_than_color(self, tmp_path):
        """1-bit G4 压缩的黑白 PDF 应显著小于彩色内嵌版本。"""
        page = make_page(400, 560)
        bw = binarize.adaptive(binarize.to_gray(page), block_size=31, c=10.0)
        p_bw = export_pdf([bw], tmp_path / "bw.pdf")
        p_color = export_pdf([page], tmp_path / "color.pdf")
        assert p_bw.stat().st_size < p_color.stat().st_size
        # 黑白文档 G4 压缩率极高
        raw = 400 * 560 / 8  # 1-bit 原始字节数
        assert p_bw.stat().st_size < raw / 2

    def test_empty_pages_raises(self, tmp_path):
        with pytest.raises(ValueError):
            export_pdf([], tmp_path / "empty.pdf")

    def test_gray_pdf_keeps_8bit(self, tmp_path):
        """灰度页必须保持 8 bit：二维数组不等于二值图（回归：灰度档被抖动成黑白）。"""
        gray = np.tile(np.linspace(0, 255, 200).astype(np.uint8), (150, 1))
        out = export_pdf([gray], tmp_path / "gray.pdf")
        assert _bits_per_component(out) == 8
        assert b"CCITTFaxDecode" not in out.read_bytes()

    def test_binary_pdf_uses_1bit_g4(self, tmp_path):
        """只有 {0,255} 的二值页才走 1-bit + CCITT G4。"""
        out = export_pdf([_bw_page()], tmp_path / "bw.pdf")
        assert _bits_per_component(out) == 1
        assert b"CCITTFaxDecode" in out.read_bytes()

    def test_page_width_is_a4_by_default(self, tmp_path):
        """页面物理宽度按 A4（210 mm）归一，而不是固定 300 DPI 的 81 mm。"""
        pypdfium2 = pytest.importorskip("pypdfium2")
        page = make_page(400, 560)
        out = export_pdf([page], tmp_path / "a4.pdf")
        pdf = pypdfium2.PdfDocument(str(out))
        width_pt, height_pt = pdf[0].get_size()
        pdf.close()
        assert width_pt * 25.4 / 72 == pytest.approx(210.0, abs=1.0)
        # 宽高比保持原图 400:560
        assert height_pt / width_pt == pytest.approx(560 / 400, abs=0.01)

    def test_explicit_dpi_overrides_page_width(self, tmp_path):
        """显式给 dpi 时按 dpi 算页面尺寸（400 px @300 DPI = 96 pt）。"""
        pypdfium2 = pytest.importorskip("pypdfium2")
        out = export_pdf([make_page(400, 560)], tmp_path / "dpi.pdf", dpi=300)
        pdf = pypdfium2.PdfDocument(str(out))
        width_pt, _ = pdf[0].get_size()
        pdf.close()
        assert width_pt == pytest.approx(400 * 72 / 300, abs=1.0)
