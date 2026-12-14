"""原图 / 处理后 并排对比窗口。

主画布同一时刻只显示一张图（原图或结果），讲解时必须两张同时在场——左边永远
是打开的那张，右边是处理链跑完的那张。缩放左右联动：讲"这片网点被挖掉了"时
两边必须对齐到同一比例，否则对不上位置。
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from docscan.core.types import Image, to_uint8
from docscan.ui.theme import SP_2, SP_3, Theme
from docscan.ui.widgets.image_canvas import ImageCanvas


class CompareView(ttk.Frame):
    """左右分栏：左原图、右处理后，缩放同步。"""

    def __init__(self, master, theme: Theme) -> None:
        super().__init__(master)
        self._theme = theme

        bar = ttk.Frame(self, padding=(SP_3, SP_2))
        bar.pack(fill=tk.X)
        ttk.Label(bar, text="左：原图    右：处理后", style="Dim.TLabel").pack(side=tk.LEFT)
        ttk.Button(bar, text="1:1", command=lambda: self.set_zoom("1:1")).pack(side=tk.RIGHT)
        ttk.Button(
            bar, text="适应窗口", command=lambda: self.set_zoom("fit")
        ).pack(side=tk.RIGHT, padx=(0, SP_2))
        # 答辩现场要一眼看到"差多少"，所以把这一组指标直接钉在对比窗口上，
        # 不必再切回主窗口的指标面板
        self._metric_label = ttk.Label(bar, text="", style="Dim.TLabel")
        self._metric_label.pack(side=tk.RIGHT, padx=(0, SP_3))

        panes = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True, padx=SP_3, pady=(0, SP_3))

        left = ttk.Frame(panes)
        panes.add(left, weight=1)
        self.canvas_src = ImageCanvas(left, theme)
        self.canvas_src.pack(fill=tk.BOTH, expand=True)

        right = ttk.Frame(panes)
        panes.add(right, weight=1)
        self.canvas_out = ImageCanvas(right, theme)
        self.canvas_out.pack(fill=tk.BOTH, expand=True)

        self._zoom_mode: str | float = "fit"

    def show(self, source: Image, processed: Image | None = None) -> None:
        """刷新两张图。``processed`` 为 None 表示还没跑过处理链。

        两侧各自「适应窗口」：两个画布的宽度只差几像素，倍率差异在 10% 内，
        反而比强行统一更稳——统一需要在布局稳定后重算一次，而布局时机不可靠，
        容易把两张图一起压小。
        """
        self.canvas_src.show(to_uint8(source))
        if processed is None:
            self.canvas_out.clear()
            self._metric_label.configure(text="右侧待运行")
            return
        self.canvas_out.show(to_uint8(processed))
        self._update_metrics(source, processed)

    def _update_metrics(self, source: Image, processed: Image) -> None:
        """显示「处理后 vs 原图」的差异量。

        注意语义：这里**没有干净参考图**，所以算出来的是"改动了多少"，不是
        "修得多好"。SSIM 越低表示改动越大——去纹/去模糊本来就要大改，低是正常的；
        想知道"修得好不好"要看实验 CSV 里带 GT 的 SSIM，那才是同一参照系。
        """
        from docscan.core import metrics

        a, b = to_uint8(source), to_uint8(processed)
        if a.shape != b.shape:
            self._metric_label.configure(
                text=f"尺寸已改变 {a.shape[1]}×{a.shape[0]} → {b.shape[1]}×{b.shape[0]}，未算指标"
            )
            return
        try:
            p = metrics.psnr(a, b)
            s = metrics.ssim(a, b)
        except Exception as exc:  # 指标算不出不该拖死整个窗口
            self._metric_label.configure(text=f"指标不可用：{exc}")
            return
        self._metric_label.configure(
            text=f"相对原图改动：SSIM {s:.4f} · PSNR {p:.2f} dB（越低=改得越多）"
        )

    def set_zoom(self, mode: str | float) -> None:
        self._zoom_mode = mode
        self.canvas_src.set_zoom(mode)
        self.canvas_out.set_zoom(mode)
