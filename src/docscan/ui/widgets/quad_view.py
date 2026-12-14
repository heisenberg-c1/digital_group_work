"""四角预览：把检测到的页面四边形画在原图上。

界面主画布故意不画角点（避免遮挡正文），但「它到底找到了哪四个角」是
几何校正最需要现场自证的一件事。这个弹窗补上这一层：原图 + 四边形 +
四角编号 + 置信度，缩放窗口时跟着重画。

只做展示，不改动处理链；置信度不足时明确写出「保留整图」，与
``stage_warp`` 的 fallback 行为一致。
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image as PILImage
from PIL import ImageTk

from docscan.core import geometry
from docscan.core.types import Image, to_uint8
from docscan.ui.theme import SP_1, SP_3, Theme

_LABELS = "①②③④"


class QuadView(ttk.Frame):
    """原图 + 检测到的四角（左上→右上→右下→左下）。"""

    CORNER_R = 7

    def __init__(
        self,
        master,
        theme: Theme,
        image: Image,
        *,
        min_confidence: float = 0.6,
        **kwargs,
    ) -> None:
        super().__init__(master, **kwargs)
        self._theme = theme
        self._image = image
        self._min_confidence = float(min_confidence)
        self._photo: ImageTk.PhotoImage | None = None
        self._pil: PILImage.Image | None = None
        self._scale = 1.0
        self.quad = None

        bar = ttk.Frame(self)
        bar.pack(fill=tk.X, pady=(0, SP_1))
        ttk.Label(
            bar, text="橙色框 = 检测到的页面 · ①②③④ = 左上/右上/右下/左下", style="Dim.TLabel"
        ).pack(side=tk.LEFT)
        ttk.Button(bar, text="重新检测", command=self.detect).pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(
            self,
            highlightthickness=1,
            highlightbackground=theme.colors["border"],
            bg=theme.colors["canvas"],
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._redraw())

        self.status = ttk.Label(self, text="", style="Dim.TLabel")
        self.status.pack(anchor="w", pady=(SP_1, 0))

        self.detect()

    # ---- 检测 ----

    def detect(self) -> None:
        """重新检测四角并刷新画面。"""
        probe = self._image
        if probe.ndim == 2:
            probe = cv2.cvtColor(to_uint8(probe), cv2.COLOR_GRAY2BGR)
        probe = to_uint8(probe)
        self.quad = geometry.detect_quad(probe, min_confidence=self._min_confidence)
        self._pil = PILImage.fromarray(np.ascontiguousarray(probe[..., ::-1]))
        if self.quad.is_fallback:
            self.status.configure(
                text=f"未找到可信四角（置信度 {self.quad.confidence:.2f}）→ 保留整图，不裁切"
            )
        else:
            self.status.configure(
                text=f"角点置信度 {self.quad.confidence:.2f} · 已按四角做透视校正"
            )
        self._redraw()

    # ---- 绘制 ----

    def _redraw(self) -> None:
        self.canvas.delete("all")
        if self._pil is None:
            return
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        iw, ih = self._pil.size
        self._scale = min(cw / iw, ch / ih, 1.0)
        dw = max(1, round(iw * self._scale))
        dh = max(1, round(ih * self._scale))
        disp = self._pil if self._scale >= 1.0 else self._pil.resize(
            (dw, dh), PILImage.Resampling.LANCZOS
        )
        self._photo = ImageTk.PhotoImage(disp)
        x0, y0 = (cw - dw) / 2, (ch - dh) / 2
        self.canvas.create_image(x0, y0, image=self._photo, anchor=tk.NW)

        if self.quad is None:
            return
        c = self._theme.colors
        pts = [(x0 + x * self._scale, y0 + y * self._scale) for x, y in self.quad.points]
        flat = [v for p in pts for v in p]
        self.canvas.create_line(*flat, *pts[0], fill=c["warn"], width=2)
        # 框、点、编号统一用 warn（橙），与图例「橙色框 = 检测到的页面」一致；
        # 早先点与编号用 error（红），红点更抢眼，整体看着像红框。
        for i, (x, y) in enumerate(pts):
            r = self.CORNER_R
            self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=c["warn"], outline="")
            self.canvas.create_text(
                x, y - r - 9, text=_LABELS[i], fill=c["warn"],
                font=self._theme.font("sm", bold=True),
            )

    def refresh_params(self, min_confidence: float) -> None:
        """外部改了阈值后同步（供「重新检测」使用）。"""
        self._min_confidence = float(min_confidence)


def open_quad_window(
    parent, theme: Theme, image: Image, *, min_confidence: float = 0.6
) -> tk.Toplevel:
    """在独立窗口里打开四角预览。"""
    win = tk.Toplevel(parent)
    win.title("四角预览 · 几何校正依据")
    win.geometry("720x680")
    view = QuadView(win, theme, image, min_confidence=min_confidence)
    view.pack(fill=tk.BOTH, expand=True, padx=SP_3, pady=SP_3)
    win.minsize(420, 380)
    return win


__all__ = ["QuadView", "open_quad_window"]
