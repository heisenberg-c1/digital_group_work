"""图像导出：PNG / JPG（Unicode 路径安全）。

``cv2.imwrite`` 在 Windows 上无法处理含中文的路径，故落盘统一走 Pillow。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from docscan.core.types import Image, to_uint8


def save_image(img: Image, path: str | Path, *, quality: int = 95) -> Path:
    """保存图像，按扩展名推断格式。

    Args:
        img: BGR 图像（uint8 或 float32[0,1]）；灰度二值图（2 维）亦可。
        path: 输出路径，支持 .png / .jpg / .jpeg / .bmp / .tif。
        quality: JPEG 质量。

    Returns:
        实际写入的路径。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = to_uint8(img)
    pil = PILImage.fromarray(arr[:, :, ::-1]) if arr.ndim == 3 else PILImage.fromarray(arr)

    suffix = p.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        pil.save(p, quality=quality, subsampling=0)
    else:
        pil.save(p)
    return p


def bgr_to_pil(img: Image) -> PILImage.Image:
    """BGR ndarray → PIL.Image（供 tkinter 显示与 PDF 内嵌复用）。"""
    arr = to_uint8(np.asarray(img))
    if arr.ndim == 2:
        return PILImage.fromarray(arr)
    return PILImage.fromarray(arr[:, :, ::-1])


def _is_binary(arr: np.ndarray) -> bool:
    """是否为「只有 0/255 两个值」的二维二值图。

    只有这种图才该按 1-bit 编码。早期实现用 ``arr.ndim == 2`` 判断，
    于是灰度页也被 ``convert("1")`` 抖动成黑白：``--mode gray -o out.pdf``
    拿到的其实是一张 1-bit 抖动图（实测同一页 45.9 KB，真灰度更小），
    而 ``--mode bw`` 才 3.2 KB——「灰度档」名存实亡。
    """
    return arr.ndim == 2 and bool(np.isin(np.unique(arr), (0, 255)).all())


def export_pdf(
    images: list[Image],
    path: str | Path,
    *,
    dpi: float | None = None,
    page_width_mm: float = 210.0,
) -> Path:
    """多页导出 PDF。

    二值页（二维且只含 0/255）以 1-bit 编码——Pillow 对 ``mode="1"``
    自动使用 CCITT G4，黑白文档体积通常只有彩色版的 1/20 以下；
    灰度页保持 ``mode="L"``、彩色页 ``mode="RGB"``，不会被误转成二值。

    页面物理尺寸默认按 A4 宽度（210 mm）归一：固定 300 DPI 会把
    960×1280 的页面印成 81×108 mm（A4 的一半不到），打印/归档时明显不对。
    需要固定 DPI 时显式传 ``dpi``。

    Args:
        images: BGR / 灰度图像列表，每张一页。
        path: 输出 PDF 路径。
        dpi: 页面分辨率；为 None 时按首页宽度反算，使页宽等于 ``page_width_mm``。
        page_width_mm: 目标页宽（毫米），仅 ``dpi`` 为 None 时生效。

    Returns:
        实际写入的路径。
    """
    if not images:
        raise ValueError("至少需要一页图像")

    pages: list[PILImage.Image] = []
    for img in images:
        arr = to_uint8(np.asarray(img))
        if _is_binary(arr):
            pil = PILImage.fromarray(arr).convert("1")  # 1-bit，走 CCITT G4
        elif arr.ndim == 2:
            pil = PILImage.fromarray(arr)  # 灰度：保持 8 bit
        else:
            pil = PILImage.fromarray(arr[:, :, ::-1]).convert("RGB")
        pages.append(pil)

    if dpi is None:
        # 多页共用同一分辨率，故以首页宽度为准（同一份文档的页面宽度通常一致）
        dpi = max(pages[0].width / (page_width_mm / 25.4), 1.0)

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    head, tail = pages[0], pages[1:]
    head.save(p, save_all=True, append_images=tail, format="PDF",
              resolution=float(dpi))
    return p
