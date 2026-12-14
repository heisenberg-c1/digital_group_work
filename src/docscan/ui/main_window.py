"""主窗口：三栏布局（处理链 / 画布 / 指标）+ 工具栏 + 日志 + 状态栏。"""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np

from docscan.core import binarize
from docscan.core import metrics as core_metrics
from docscan.core.types import Image, StageResult, to_uint8
from docscan.io.exporter import export_pdf, save_image
from docscan.pipeline.runner import RunResult
from docscan.ui.theme import SP_1, SP_2, SP_3, Theme
from docscan.ui.widgets.image_canvas import ImageCanvas
from docscan.ui.widgets.log_view import LogView
from docscan.ui.widgets.metrics_panel import MetricsPanel
from docscan.ui.widgets.save_dialog import SaveDialog
from docscan.ui.widgets.stage_list import StageList

# 拖入依赖 tkinterdnd2（可选 extra dnd）。没装就只是没有拖入，其它功能不受影响。
try:
    from tkinterdnd2 import DND_FILES

    _DND_TYPES = DND_FILES
except Exception:  # pragma: no cover - 取决于本机是否装了可选依赖
    _DND_TYPES = None

FILE_PATTERNS = [
    ("图像 / PDF", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp *.pdf"),
    ("所有文件", "*.*"),
]


class MainWindow(ttk.Frame):
    """应用主窗口，全部 UI 更新方法集中在这里供 controller 调用。"""

    def __init__(self, root: tk.Tk, controller, theme: Theme) -> None:
        super().__init__(root)
        self.root = root
        self.controller = controller
        self.theme = theme
        root.title("docscan · 手机文档扫描与可读性增强系统")
        root.geometry("1200x780")
        root.minsize(960, 640)
        self.pack(fill=tk.BOTH, expand=True)

        self._source: Image | None = None
        self._processed: Image | None = None
        self._source_path: str | None = None

        self._build_toolbar()
        self._build_main_area()
        self._build_statusbar()
        self._build_shortcuts()

        self.stage_list.rebuild(controller.stages)
        self._setup_dnd()

    # ---- 构建 ----

    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self, padding=(SP_3, SP_2))
        bar.pack(fill=tk.X)
        ttk.Button(bar, text="打开图像", command=self._open_dialog).pack(side=tk.LEFT)
        self.btn_run = ttk.Button(
            bar, text="运行处理链", style="Accent.TButton", command=self._run
        )
        self.btn_run.pack(side=tk.LEFT, padx=(SP_2, 0))
        ttk.Button(bar, text="保存结果", command=self._save_result).pack(
            side=tk.LEFT, padx=(SP_2, 0)
        )
        ttk.Button(bar, text="对比原图", command=self._open_compare).pack(
            side=tk.LEFT, padx=(SP_2, 0)
        )
        ttk.Button(bar, text="实验结果", command=self._open_results).pack(
            side=tk.LEFT, padx=(SP_2, 0)
        )
        self.btn_batch = ttk.Button(
            bar, text="批量跑图", command=self._batch_to_csv
        )
        self.btn_batch.pack(side=tk.LEFT, padx=(SP_2, 0))
        ttk.Button(bar, text="频谱选点", command=self._open_spectrum).pack(
            side=tk.LEFT, padx=(SP_2, 0)
        )
        ttk.Button(bar, text="四角预览", command=self._open_quad).pack(
            side=tk.LEFT, padx=(SP_2, 0)
        )
        ttk.Button(bar, text="加载预设", command=self._load_preset).pack(
            side=tk.LEFT, padx=(SP_2, 0)
        )
        ttk.Button(bar, text="保存预设", command=self._save_preset).pack(
            side=tk.LEFT, padx=(SP_2, 0)
        )

        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=SP_3)
        self.zoom_var = tk.StringVar(value="fit")
        ttk.Radiobutton(
            bar, text="适应窗口", value="fit", variable=self.zoom_var,
            command=lambda: self.canvas.set_zoom("fit"),
        ).pack(side=tk.LEFT)
        ttk.Radiobutton(
            bar, text="1:1", value="1:1", variable=self.zoom_var,
            command=lambda: self.canvas.set_zoom("1:1"),
        ).pack(side=tk.LEFT, padx=(SP_2, 0))
        self.zoom_label = ttk.Label(bar, text="100%", style="Dim.TLabel", width=5, anchor="w")
        self.zoom_label.pack(side=tk.LEFT, padx=(SP_2, 0))

        self.btn_theme = ttk.Button(
            bar, text="明 / 暗", width=8, command=self.toggle_theme
        )
        self.btn_theme.pack(side=tk.RIGHT)

    def _build_main_area(self) -> None:
        panes = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True, padx=SP_3)

        # 左：处理链（含展开参数区）
        left = ttk.Frame(panes, width=250)
        panes.add(left, weight=0)
        self.stage_list = StageList(
            left,
            on_toggle=self.controller.set_stage_enabled,
            on_select=self.controller.select_stage,
            on_param_change=self.controller.set_stage_param,
            on_params_reset=self.controller.reset_stage_params,
            theme=self.theme,
        )
        self.stage_list.pack(fill=tk.BOTH, expand=True)

        # 中：画布 + 日志
        center = ttk.Frame(panes)
        panes.add(center, weight=1)
        self.canvas = ImageCanvas(
            center,
            theme=self.theme,
            on_pixel_move=self._show_pixel,
            on_zoom_changed=self._on_zoom_changed,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.log_view = LogView(center, self.theme, height=5)
        self.log_view.pack(fill=tk.X, pady=(SP_2, 0))

        # 右：指标
        right = ttk.Frame(panes, width=230)
        panes.add(right, weight=0)
        self.metrics = MetricsPanel(right, self.theme, on_ocr=self.controller.run_ocr)
        self.metrics.pack(fill=tk.BOTH, expand=True)

    def _build_statusbar(self) -> None:
        bar = ttk.Frame(self, padding=(SP_3, SP_1))
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        self.status = ttk.Label(bar, text="就绪", style="Status.TLabel")
        self.status.pack(side=tk.LEFT)
        self.pixel_info = ttk.Label(bar, text="", style="Status.TLabel")
        self.pixel_info.pack(side=tk.RIGHT)

    def _build_shortcuts(self) -> None:
        self.root.bind("<Control-o>", lambda _e: self._open_dialog())
        self.root.bind("<Return>", lambda _e: self._run())
        self.root.bind("<Control-s>", lambda _e: self._save_result())
        self.root.bind("<Control-d>", lambda _e: self.toggle_theme())
        self.root.bind("<plus>", lambda _e: self._nudge_zoom(1.25))
        self.root.bind("<minus>", lambda _e: self._nudge_zoom(1 / 1.25))

    # ---- 用户动作 ----

    def _open_compare(self) -> None:
        """左右并排对比：左原图、右处理结果。重复点只刷新，不叠窗口。"""
        if self._source is None:
            self.show_error("提示", "请先打开一张图像")
            return
        from docscan.ui.widgets.compare_view import CompareView

        win = getattr(self, "_compare_win", None)
        if win is not None and win.winfo_exists():
            win.lift()
            win.focus_force()
            self._compare_view.show(self._source, self._processed)
            return

        win = tk.Toplevel(self)
        win.title("对比 · 原图 / 处理后")
        win.geometry("1180x700")
        view = CompareView(win, self.theme)
        view.pack(fill=tk.BOTH, expand=True)
        view.show(self._source, self._processed)
        self._compare_win = win
        self._compare_view = view
        if self._processed is None:
            self.log("对比窗口已打开；右侧要等「运行处理链」之后才有内容")

    def _results_dir(self) -> Path:
        """``data/results`` 的位置：源码运行时在项目根，打包后在 exe 同级。"""
        candidates = [
            Path(__file__).resolve().parents[3] / "data" / "results",
            Path.cwd() / "data" / "results",
        ]
        for path in candidates:
            if path.exists():
                return path
        return candidates[0]

    def _open_results(self) -> None:
        """答辩用的结果表：直接把 exp_*.py 产出的 CSV 摊在界面上。"""
        from docscan.ui.widgets.results_view import ResultsView

        win = getattr(self, "_results_win", None)
        if win is not None and win.winfo_exists():
            win.lift()
            win.focus_force()
            # 窗口已经开着也要重读：用户刚跑完几张图，点「实验结果」就该看到最新汇总
            view = getattr(self, "_results_view", None)
            if view is not None and view.winfo_exists():
                view.reload()
            return

        win = tk.Toplevel(self)
        win.title("实验结果 · ④⑤ 核心表")
        win.geometry("1000x540")
        view = ResultsView(win, self.theme, self._results_dir())
        view.pack(fill=tk.BOTH, expand=True)
        self._results_win = win
        self._results_view = view

    def _batch_to_csv(self) -> None:
        """把选中的图（或整个文件夹）按当前阶段与参数跑一遍，写成一张 CSV。

        「合成实验」负责扫参数定趋势，这里负责"我自己的图跑出了什么"——两者是两张表，
        不能互相代替。跑在后台线程，主线程轮询进度，界面不冻结。
        """
        from docscan.experiments import gui_runs
        from docscan.pipeline.config import PipelineConfig

        picked = filedialog.askdirectory(title="选择要批跑的图片文件夹（或先打开一张图再点）")
        if not picked:
            return
        paths = gui_runs.list_images(Path(picked))
        if not paths:
            self.show_error("没有图片", f"{picked} 下没有可识别的图片文件")
            return

        config = PipelineConfig.from_stages(self.controller.stages)
        state: dict = {"done": False, "i": 0, "n": len(paths), "name": "", "rows": None, "err": None}
        self._batch_state = state
        self.btn_batch.configure(state=tk.DISABLED)
        self.set_busy(True)
        self.set_status(f"批量跑图 0/{len(paths)} …")

        def work() -> None:
            def prog(i: int, n: int, name: str) -> None:
                state["i"], state["n"], state["name"] = i, n, name

            try:
                state["rows"] = gui_runs.run_paths(paths, config, progress=prog)
            except Exception as exc:  # 缺依赖/坏图都要看得见
                state["err"] = exc
            state["done"] = True

        threading.Thread(target=work, name="docscan-batch", daemon=True).start()
        self.after(250, self._poll_batch)

    def _poll_batch(self) -> None:
        state = getattr(self, "_batch_state", None)
        if state is None:
            return
        if not state["done"]:
            self.set_status(f"批量跑图 {state['i']}/{state['n']}：{state['name']}")
            self.after(250, self._poll_batch)
            return

        from docscan.experiments import gui_runs

        self.btn_batch.configure(state=tk.NORMAL)
        self.set_busy(False)
        if state["err"] is not None:
            self.set_status(f"批量跑图失败：{state['err']}")
            self.show_error("批量跑图失败", str(state["err"]))
            return
        rows = state["rows"] or []
        total = gui_runs.upsert_rows(self._results_dir() / "gui_runs.csv", rows)
        self.log(
            f"已合并写入 gui_runs.csv（本次 {len(rows)} 张，表内共 {total} 行）",
            color=self.theme.colors["ok"],
        )
        self.set_status(f"批量跑图完成：{len(rows)} 张（表内共 {total} 行）")
        self._open_results()
        view = getattr(self, "_results_view", None)
        if view is not None and view.winfo_exists():
            view.show_table("gui_runs.csv")

    def _sync_compare(self) -> None:
        """对比窗口开着时，跑完自动刷新右侧，不用再点一次。"""
        win = getattr(self, "_compare_win", None)
        if win is not None and win.winfo_exists() and self._source is not None:
            self._compare_view.show(self._source, self._processed)

    def _setup_dnd(self) -> None:
        """把文件直接拖进窗口即打开。

        tkinterdnd2 是可选依赖（``pip install -e ".[dnd]"``）：没装时这里直接返回，
        界面其余功能不受影响——不能因为少一个 optional 就让整个窗口起不来。
        """
        if _DND_TYPES is None or not getattr(self.root, "dnd_ready", False):
            self.log("未启用拖入（缺 tkinterdnd2），仍可用「打开图像」")
            return
        try:
            self.drop_target_register(_DND_TYPES)
            self.dnd_bind("<<Drop>>", self._on_drop)
            self.canvas.drop_target_register(_DND_TYPES)
            self.canvas.dnd_bind("<<Drop>>", self._on_drop)
            # 让空画布也知道可以拖进来，比只给一行提示更直接
            self.canvas.set_hint("把照片拖到这里，或点「打开图像」")
        except Exception as exc:  # 平台不支持 tkdnd 时不让它变成致命错误
            self.log(f"拖入不可用：{exc}", color=self.theme.colors["warn"])

    def _on_drop(self, event) -> None:
        paths = self.root.tk.splitlist(event.data) if event.data else ()
        if not paths:
            return
        self.log(f"拖入：{paths[0]}")
        self.controller.open_image(paths[0])

    def _open_spectrum(self) -> None:
        """弹出频谱视图，选点结果写入去网纹阶段。"""
        if self._source is None:
            self.show_error("提示", "请先打开一张图像")
            return
        from docscan.ui.widgets.spectrum_view import SpectrumView

        win = tk.Toplevel(self)
        win.title("幅度谱 · 陷波选点")
        win.geometry("760x640")
        view = SpectrumView(
            win,
            self.theme,
            on_points_changed=self.controller.apply_manual_peaks,
            detect_params=dict(self.controller.runner.get_stage("freq").params),
        )
        view.pack(fill=tk.BOTH, expand=True, padx=SP_3, pady=SP_3)
        view.show(self._source)

    def _open_quad(self) -> None:
        """弹出四角预览：原图 + 检测到的四边形 + 置信度。"""
        if self._source is None:
            self.show_error("提示", "请先打开一张图像")
            return
        from docscan.ui.widgets.quad_view import open_quad_window

        stage = self.controller.runner.get_stage("warp")
        open_quad_window(
            self,
            self.theme,
            self._source,
            min_confidence=float(stage.params.get("min_confidence", 0.6)),
        )

    def stage_list_rebuild_if_needed(self) -> None:
        """阶段启用状态在代码侧变化后，同步勾选框显示。"""
        self.stage_list.rebuild(self.controller.stages)

    def _save_preset(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self,
            title="保存参数预设",
            defaultextension=".json",
            filetypes=[("JSON 预设", "*.json"), ("所有文件", "*.*")],
        )
        if path:
            self.controller.save_preset(path)

    def _load_preset(self) -> None:
        path = filedialog.askopenfilename(
            parent=self, title="加载参数预设", filetypes=[("JSON 预设", "*.json")]
        )
        if path:
            self.controller.load_preset(path)
            self.stage_list.rebuild(self.controller.stages)

    def _open_dialog(self) -> None:
        path = filedialog.askopenfilename(title="打开图像", filetypes=FILE_PATTERNS)
        if path:
            self.controller.open_image(path)

    def _run(self) -> None:
        self.controller.run()

    def _save_result(self) -> None:
        img = self.canvas_current()
        if img is None:
            self.show_error("提示", "没有可保存的结果，请先打开图像或运行处理链")
            return
        name = Path("docscan.png")
        if self._source_path is not None:
            name = Path(self._source_path).with_suffix(".png").name
        dlg = SaveDialog(self, self.theme, suggested_name=str(name))
        self.wait_window(dlg)
        if dlg.result is None:
            return
        path, fmt, mode = dlg.result
        try:
            out = self._export(img, path, fmt, mode)
        except (OSError, ValueError) as exc:
            self.show_error("保存失败", str(exc))
            return
        self.log(f"结果已保存到 {out}（{fmt.upper()} · {mode}）")
        self.set_status(f"已保存：{Path(out).name}")

    def _export(self, img: Image, path: str, fmt: str, mode: str) -> Path:
        """按 格式 × 输出模式 落盘；黑白档必要时补做自适应二值化。"""
        final = to_uint8(np.asarray(img))
        if mode == "gray":
            if final.ndim == 3:
                final = binarize.to_gray(final)
        elif mode == "bw":
            is_binary = final.ndim == 2 and set(np.unique(final)).issubset({0, 255})
            if not is_binary:
                final = binarize.adaptive(binarize.to_gray(final))
                final = binarize.clean_small_components(final)
        if fmt == "pdf":
            return export_pdf([final], path)
        return save_image(final, path)

    def canvas_current(self) -> Image | None:
        """当前画布上显示的图像（保存用）。"""
        if self._processed is not None:
            return self._processed
        return self._source

    def toggle_theme(self) -> None:
        """明暗切换：原生控件由主题引擎刷新，自绘控件逐个重着色。"""
        self.theme.toggle(self.root)
        self.canvas.apply_theme()
        self.log_view.apply_theme()
        self.stage_list.apply_theme()
        self.metrics.apply_theme()
        self.log(f"已切换到{'暗色' if self.theme.dark else '亮色'}主题")

    # ---- 供 controller 调用的更新方法 ----

    def show_source_image(self, img: Image, path: str | None = None) -> None:
        self._source = img
        self._processed = None
        self._source_path = path
        self.stage_list.reset_outputs()
        self.canvas.show(to_uint8(img))
        self.metrics.show_overall(None)
        self._sync_compare()

    def show_processed_image(self, img: Image) -> None:
        self._processed = img
        self.canvas.show(to_uint8(img), keep_zoom=True)
        self._sync_compare()

    def on_stage_done(self, name: str, sr: StageResult) -> None:
        self.stage_list.set_stage_image_available(name, True)
        self.log(f"[{name}] {sr.notes}（{sr.elapsed_ms:.0f} ms）")

    def on_run_finished(
        self,
        result: RunResult,
        psnr: float | None = None,
        ssim: float | None = None,
        aligned: bool = False,
    ) -> None:
        self.show_processed_image(result.final)
        if result.order and self.stage_list.selected in (None, ""):
            self.stage_list.select(result.order[-1])
        # 清晰度取「二值化前」的灰度结果：二值化会把边缘方差放大一个数量级，
        # 拿它当"清晰"会把"去了条纹"误读成"变清楚了"
        gray_last = result.final
        for name in reversed(result.order):
            if name != "binarize":
                gray_last = result.stage_outputs[name].image
                break
        sharp_src, sharp_out = _safe_sharpness(self._source), _safe_sharpness(gray_last)
        self.metrics.show_overall(
            result.total_ms, psnr, ssim, aligned, sharp_src, sharp_out
        )
        for w in result.warnings:
            self.log(w, color=self.theme.colors["warn"])
        self.log(f"处理完成，总耗时 {result.total_ms:.0f} ms", color=self.theme.colors["ok"])
        self._record_run(result)
        # 先解除忙碌态再写状态栏：set_busy(False) 会把状态栏重置成「就绪」，
        # 顺序反了的话「完成：xxxx ms」会被立刻覆盖，看起来像是没跑。
        self.set_busy(False)
        self.set_status(f"完成：{result.total_ms:.0f} ms")

    def _record_run(self, result: RunResult) -> None:
        """把这一次跑图的结果写进「界面跑图记录」表（同参数重跑只更新，不堆废行）。

        演示时最想要的就是：一张张跑完，最后点「实验结果」直接看到汇总表。
        记录失败绝不能影响主流程——只写一行警告日志。
        """
        from docscan.experiments import gui_runs

        if not self._source_path or self._source is None:
            return
        try:
            row = gui_runs.build_row(
                Path(self._source_path), self._source, result, self.controller.stages
            )
            total = gui_runs.upsert_rows(self._results_dir() / "gui_runs.csv", [row])
        except Exception as exc:
            self.log(f"[警告] 结果记录失败：{exc}", color=self.theme.colors["warn"])
            return
        self.log(f"已记录到界面跑图记录（表内共 {total} 行）")

    # ---- 杂项 ----

    def on_ocr_done(self, summary) -> None:
        """OCR 评测结果回填：面板显示字数/置信度/CER，日志留一行摘要。"""
        self.metrics.show_ocr(summary)
        if summary is None:
            self.log("OCR 不可用（未安装 RapidOCR），跳过评测", color=self.theme.colors["warn"])
            self.set_status("OCR 不可用")
            return
        parts = [f"{summary.chars} 字", f"置信度 {summary.mean_score:.2f}"]
        if summary.cer is not None:
            parts.append(f"CER {summary.cer:.4f}")
            parts.append(f"识别率 {(summary.accuracy or 0.0):.1%}")
        self.log("OCR：" + " · ".join(parts) + f"（{summary.elapsed_ms:.0f} ms）")
        self.set_status("OCR 评测完成")

    def log(self, message: str, color: str | None = None) -> None:
        self.log_view.append(message, color=color)

    def set_status(self, text: str) -> None:
        self.status.configure(text=text)

    def set_busy(self, busy: bool) -> None:
        state = tk.DISABLED if busy else tk.NORMAL
        self.btn_run.configure(state=state)
        self.set_status("处理中…" if busy else "就绪")

    def show_error(self, title: str, message: str) -> None:
        from tkinter import messagebox

        messagebox.showerror(title, message, parent=self)
        self.log(f"[错误] {message}", color=self.theme.colors["error"])

    def _show_pixel(self, x, y, gray) -> None:
        if x is None:
            self.pixel_info.configure(text="")
        else:
            self.pixel_info.configure(
                text=f"({x}, {y})  灰度 {gray}  ·  {self.canvas.zoom_percent}%"
            )

    def _nudge_zoom(self, factor: float) -> None:
        """键盘 +/- 缩放：在当前比例上乘一个因子并夹到 [0.25, 4.0]。"""
        current = float(self.canvas.zoom_percent) / 100.0
        self.canvas.set_zoom(min(max(current * factor, 0.25), 4.0))

    def _on_zoom_changed(self, scale: float, mode: str) -> None:
        percent = max(1, round(scale * 100))
        self.zoom_label.configure(text=f"{percent}%")
        if mode == "fit":
            self.zoom_var.set("fit")
        elif abs(scale - 1.0) < 1e-6:
            self.zoom_var.set("1:1")
        else:
            self.zoom_var.set("custom")  # 两个单选都不选中

    def after(self, ms: int, func) -> None:
        self.root.after(ms, func)


def _safe_sharpness(img: Image | None) -> float | None:
    """清晰度（拉普拉斯方差）。指标面板取不到值时显示「—」，绝不能让界面崩。"""
    if img is None:
        return None
    try:
        return core_metrics.sharpness(img)
    except Exception:
        return None
