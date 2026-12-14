"""指标面板：以「键-值」两列展示当前阶段或整链的量化指标。"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from docscan.ocr.engine import OcrSummary
from docscan.ui.theme import Theme
from docscan.ui.widgets.ocr_text_view import open_ocr_text_window

# 值超过这个字符数就换行显示，避免被面板边缘裁掉
_SHORT_VALUE = 16


class MetricsPanel(ttk.Frame):
    """右侧指标面板。"""

    def __init__(self, master, theme: Theme, on_ocr=None, **kwargs) -> None:
        super().__init__(master, style="Panel.TFrame", **kwargs)
        self._theme = theme
        self._rows: dict[str, tuple[ttk.Label, ttk.Label]] = {}
        self._overall: tuple = (None, None, None, False)
        self._ocr: OcrSummary | None = None
        self._wrap_labels: list[ttk.Label] = []
        self._last_render = ("overall", (None, None, None, False))  # 主题切换后重绘用

        head = ttk.Frame(self, style="Panel.TFrame")
        head.pack(fill=tk.X, padx=12, pady=(12, 4))
        ttk.Label(head, text="指标", style="PanelHead.TLabel").pack(side=tk.LEFT)
        if on_ocr is not None:
            ttk.Button(head, text="OCR 评测", padding=(6, 0), command=on_ocr).pack(
                side=tk.RIGHT
            )
        ttk.Label(self, text="整链汇总或当前阶段的量化结果", style="PanelDim.TLabel").pack(
            anchor="w", padx=12, pady=(0, 8)
        )
        self._body = ttk.Frame(self, style="Panel.TFrame")
        self._body.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        self.bind("<Configure>", self._on_resize)
        self.show_overall(None)

    def _clear(self) -> None:
        for child in self._body.winfo_children():
            child.destroy()
        self._rows.clear()
        self._wrap_labels.clear()

    def show_overall(
        self,
        total_ms: float | None,
        psnr: float | None = None,
        ssim: float | None = None,
        aligned: bool = False,
        sharp_src: float | None = None,
        sharp_out: float | None = None,
        keep_ocr: bool = False,
    ) -> None:
        """显示整链汇总（含与原图的 PSNR / SSIM / 清晰度对比）。

        每次新的运行都会清掉上一次的 OCR 结果（``keep_ocr=False``），
        避免「图换了、CER 还是旧的」。
        """
        self._overall = (total_ms, psnr, ssim, aligned, sharp_src, sharp_out)
        if not keep_ocr:
            self._ocr = None
        self._last_render = ("overall", self._overall)
        self._clear()
        if total_ms is None:
            self._add_row("状态", "尚未运行")
            self._add_row("总耗时", "—")
            self._add_row("PSNR", "—")
            self._add_row("SSIM", "—")
            self._add_row("清晰度·灰度", "—")
        else:
            self._add_row("状态", "完成", color=self._theme.colors["ok"])
            self._add_row("总耗时", f"{total_ms:.0f} ms")
            self._add_row("PSNR", _fmt_psnr(psnr))
            self._add_row("SSIM", "—" if ssim is None else f"{ssim:.4f}")
            self._add_row("清晰度·灰度", _fmt_sharp(sharp_src, sharp_out))
            if aligned:
                self._add_note("几何校正改变了尺寸，对比前已按结果尺寸对齐参考图")
            self._add_note("PSNR/SSIM 是「结果 vs 原图」的改动幅度，不是与参考图的质量")
        if self._ocr is not None:
            self._add_ocr_rows(self._ocr)

    def show_ocr(self, summary: OcrSummary | None) -> None:
        """把 OCR 评测结果接在整链汇总下面（不覆盖 PSNR/SSIM）。"""
        self._ocr = summary
        self.show_overall(*self._overall, keep_ocr=True)

    def _add_ocr_rows(self, summary: OcrSummary) -> None:
        self._add_row("OCR 字数", f"{summary.chars} 字 / {summary.lines} 行")
        self._add_row("OCR 置信度", f"{summary.mean_score:.2f}")
        if summary.cer is None:
            self._add_row("CER", "—（无参考文本）")
        else:
            self._add_row("CER", f"{summary.cer:.4f}")
            self._add_row("识别率", f"{(summary.accuracy or 0.0):.1%}")
        self._add_row("OCR 耗时", f"{summary.elapsed_ms:.0f} ms")
        if summary.text:
            ttk.Button(
                self._body, text="查看识别文本", padding=(6, 0),
                command=lambda t=summary.text, n=summary.lines: open_ocr_text_window(
                    self.winfo_toplevel(), self._theme, t, lines=n
                ),
            ).pack(anchor="w", pady=(4, 0))

    def show_stage(
        self,
        label: str,
        notes: str,
        metrics: dict[str, float],
        elapsed_ms: float,
        sharp: float | None = None,
    ) -> None:
        """显示单个阶段的指标。"""
        self._last_render = ("stage", (label, notes, metrics, elapsed_ms, sharp))
        self._clear()
        self._add_row("阶段", label)
        self._add_row("决策", notes)
        self._add_row("耗时", f"{elapsed_ms:.0f} ms")
        if sharp is not None:
            self._add_row("清晰度", f"{sharp * _SHARP_SCALE:.1f}")
        for key, value in metrics.items():
            text = f"{value:.3f}" if isinstance(value, float) else str(value)
            self._add_row(key, text)

    def _add_row(self, key: str, value: str, color: str | None = None) -> None:
        """一行键值。值太长时换行显示（面板只有 230px，长串会被裁掉）。

        短值保持「键左值右」的单行布局；长值（如去网纹的候选峰坐标）改成
        「键在上、值在下」并加 ``wraplength``，随面板宽度自适应。
        """
        c = self._theme.colors
        row = ttk.Frame(self._body, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=3)
        key_label = ttk.Label(row, text=key, style="PanelDim.TLabel", width=10, anchor="w")
        val = ttk.Label(
            row,
            text=value,
            style="Metric.TLabel",
            foreground=color or c["text"],
        )
        if len(value) <= _SHORT_VALUE:
            key_label.pack(side=tk.LEFT)
            val.configure(anchor="e")
            val.pack(side=tk.LEFT, fill=tk.X, expand=True)
        else:
            key_label.pack(anchor="w")
            val.configure(anchor="w", justify=tk.LEFT, wraplength=max(self.winfo_width() - 40, 120))
            val.pack(fill=tk.X)
            self._wrap_labels.append(val)

    def _add_note(self, text: str) -> None:
        ttk.Label(
            self._body, text=text, style="PanelDim.TLabel", wraplength=180, justify=tk.LEFT
        ).pack(fill=tk.X, pady=(4, 0))

    def _on_resize(self, event) -> None:
        """面板宽度变化时重算换行宽度（否则首次渲染按 1px 算会折得过窄）。"""
        width = max(event.width - 40, 120)
        for label in self._wrap_labels:
            label.configure(wraplength=width)

    def apply_theme(self) -> None:
        """明暗切换后按最后一次渲染重绘（颜色取自最新 token）。"""
        kind, args = self._last_render
        if kind == "overall":
            self.show_overall(*args, keep_ocr=True)
        else:
            self.show_stage(*args)


def _fmt_psnr(value: float | None) -> str:
    if value is None:
        return "—"
    if value == float("inf"):
        return "∞（与原图逐像素一致）"
    return f"{value:.2f} dB"


_SHARP_SCALE = 1e4


def _fmt_sharp(src: float | None, out: float | None) -> str:
    """清晰度：源 → 结果（带倍数）。metrics.sharpness 返回 0~1 尺度的方差，
    乘 1e4 只是为了好读，比例关系不变。"""
    if src is None or out is None:
        return "—"
    a, b = src * _SHARP_SCALE, out * _SHARP_SCALE
    if a <= 1e-9:
        return f"{b:.1f}"
    return f"{a:.1f} → {b:.1f}（×{b / a:.1f}）"
