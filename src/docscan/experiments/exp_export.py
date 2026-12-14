"""实验：三档输出（彩色 / 灰度 / 黑白）的导出体积与页面尺寸。

对应要求⑥的导出链路，也是报告「系统实现」一节唯一可量化的输出证据。

用法::

    python -m docscan.experiments.exp_export --out data/results [--source 图片]

产物：``export_compare.csv`` + ``export_color/gray/bw.pdf``（同目录）

为什么单独做这个实验：PDF 导出有两个隐性缺陷，只有量化才看得见——

1. 灰度页曾被 ``convert("1")`` 抖动成 1-bit：``--mode gray`` 的体积反而
   比 ``--mode bw`` 大一个量级，所谓「灰度档」名存实亡；
2. 固定 300 DPI 会把 960×1280 的页面印成 81×108 mm（A4 的一半不到）。

CSV 同时记录**位深、体积、页面毫米尺寸**，答辩演示「打开 1-bit PDF 看体积」
时可以直接对着数字讲，而不是凭观感。
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import cv2
import numpy as np

from docscan.core import binarize
from docscan.core.types import Image
from docscan.experiments import utils
from docscan.io.exporter import export_pdf
from docscan.io.loader import load_image
from docscan.pipeline.runner import Runner
from docscan.pipeline.stages import build_default_stages

log = logging.getLogger("docscan.experiments")

MODES: tuple[tuple[str, str], ...] = (
    ("color", "彩色"),
    ("gray", "灰度"),
    ("bw", "黑白"),
)

_BITS_RE = re.compile(rb"/BitsPerComponent\s+(\d+)")


def _source_page(source: Path | None) -> Image:
    """优先用指定图片，其次项目自带样例，最后退回合成文本页。"""
    if source is not None:
        return load_image(source)
    demo = Path("samples/demo/tilted_doc.jpg")
    if demo.exists():
        return load_image(demo)
    page, _ = utils.render_text_page(width=900, height=1200, font_px=36)
    return page


def _chain(img: Image, *, binarize_on: bool) -> Image:
    stages = build_default_stages()
    if not binarize_on:
        for stage in stages:
            if stage.name == "binarize":
                stage.enabled = False
    return Runner(stages).run(img).final


def _finalize(img: Image, mode: str) -> Image:
    """与 CLI 的 ``_finalize`` 同口径：彩色保三通道、灰度单通道、黑白二值。"""
    gray = binarize.to_gray(img)
    if mode == "gray":
        return gray
    if mode == "bw":
        return gray if np.unique(gray).size <= 2 else binarize.otsu(gray)
    if np.asarray(img).ndim == 3:
        return img
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _bits_per_component(pdf: Path) -> int:
    match = _BITS_RE.search(pdf.read_bytes())
    return int(match.group(1)) if match else 8


def _page_size_mm(pdf: Path) -> tuple[float, float]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf))
    try:
        width_pt, height_pt = doc[0].get_size()
    finally:
        doc.close()
    return width_pt * 25.4 / 72, height_pt * 25.4 / 72


def run(*, out_dir: Path, source: Path | None = None) -> Path:
    """导出三档 PDF，写出体积/位深/页面尺寸对比表。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    page = _source_page(source)

    rows: list[list[str]] = []
    color_bytes = 0
    for mode, label in MODES:
        final = _finalize(_chain(page, binarize_on=(mode == "bw")), mode)
        pdf = export_pdf([final], out_dir / f"export_{mode}.pdf")
        size = pdf.stat().st_size
        if mode == "color":
            color_bytes = size
        bits = _bits_per_component(pdf)
        w_mm, h_mm = _page_size_mm(pdf)
        rows.append([
            mode, label, str(bits), str(size),
            f"{size / color_bytes:.2f}", f"{w_mm:.1f}", f"{h_mm:.1f}",
        ])
        log.info(
            "%s：%d bit，%d 字节，%.0f×%.0f mm", label, bits, size, w_mm, h_mm
        )

    csv_path = out_dir / "export_compare.csv"
    utils.write_csv(
        csv_path,
        ["mode", "label", "bits", "bytes", "ratio_vs_color", "page_w_mm", "page_h_mm"],
        rows,
    )
    log.info("已写出 %s", csv_path)
    return csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="三档输出体积与页面尺寸对比")
    parser.add_argument("--out", default="data/results", help="输出目录")
    parser.add_argument("--source", default=None, help="输入图片（默认用样例）")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(out_dir=Path(args.out), source=Path(args.source) if args.source else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
