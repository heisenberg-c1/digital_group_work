"""答辩用的实验结果表：直接读 ``data/results/*.csv`` 渲染成表格。

跑实验要命令行、看 CSV 要 Excel——这两头都不适合答辩现场。这个窗口把 ④⑤ 的
核心几张表直接摊开：选表、看数、念结论，全程不离开界面。

**不另算一套**：表里的数始终来自 ``exp_*.py`` 写出的 CSV。界面上的「生成本表」
按钮调用的就是**同一个 run()**，只是省掉了敲命令——不会出现"界面一套数、报告另一套数"。

生成在后台线程跑，期间界面不冻结；完成后自动重读，`耗时` 列会随机器负载轻微变化，
其余指标（SSIM / peak_drop）逐位可复现。
"""

from __future__ import annotations

import csv
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from docscan.ui.theme import SP_3, Theme

TABLES: tuple[tuple[str, str], ...] = (
    ("④ 陷波器对比", "notch_compare.csv"),
    ("④ 印刷网纹对比", "notch_halftone.csv"),
    ("④ 陷波半径标定", "notch_radius.csv"),
    ("⑤ 复原双指标", "restore_dual.csv"),
    ("⑤ 维纳 K 扫描", "wiener_K_sweep.csv"),
    ("④⑤ 真实图参数敏感性", "real_param_check.csv"),
    ("④⑤ 真实测试图（F01–F04）", "e2e_real.csv"),
    ("④⑤ 去噪/压缩/组合（F05–F08）", "noise_combo.csv"),
    ("界面跑图记录", "gui_runs.csv"),
)

# 每张表由哪个实验脚本产出。None = 界内不重算（e2e_real 由 exp_e2e 在有真实图时
# 写出 e2e_summary，直接重跑会覆盖团队共用的合成场景表）。
TABLE_MODULE: dict[str, str | None] = {
    "notch_compare.csv": "exp_notch",
    "notch_halftone.csv": "exp_notch",
    "notch_radius.csv": "exp_notch",
    "restore_dual.csv": "exp_restore_dual",
    "wiener_K_sweep.csv": "exp_wiener",
    "real_param_check.csv": "exp_real_param",
    "e2e_real.csv": None,
    "noise_combo.csv": "exp_noise_combo",
    "noise_combo.csv": "exp_noise_combo",
    "gui_runs.csv": None,
}

# 不能重算的表，各自给一句说明
_NOT_COMPUTABLE = {
    "e2e_real.csv": "该表由端到端评测生成，此处不重算（避免覆盖 e2e_summary.csv）",
    "gui_runs.csv": "该表由工具栏「批量跑图」生成：选择文件夹后按当前参数逐张运行",
}

# 「全部重算」的执行顺序：快的先跑，带 OCR 的放最后
ALL_MODULES: tuple[str, ...] = ("exp_notch", "exp_wiener", "exp_restore_dual")


def _run_module(module: str, out_dir: Path) -> float:
    """调用同一个实验脚本的 run()——界面与命令行产出的数据必须同源。"""
    from importlib import import_module

    t0 = time.perf_counter()
    import_module(f"docscan.experiments.{module}").run(out_dir=out_dir)
    return time.perf_counter() - t0


def _read_csv(path: Path) -> tuple[list[str], list[str], list[list[str]]]:
    """读 CSV，返回 (注释行, 表头, 数据行)。

    字段里可能含逗号（方法名带括号与逗号），所以必须走 csv 模块逐行解析；
    早期的写盘代码手工拼字符串，正是这里错列的来源。
    """
    comments: list[str] = []
    rows: list[list[str]] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for raw in fh:
            text = raw.rstrip("\n")
            if not text.strip():
                continue
            if text.lstrip().startswith("#"):
                comments.append(text.lstrip("# ").strip())
                continue
            rows.append(next(csv.reader([text])))
    if not rows:
        raise ValueError(f"{path.name} 没有数据行")
    return comments, rows[0], rows[1:]


class ResultsView(ttk.Frame):
    """一张表 + 一行参数说明，切换即换表。"""

    def __init__(self, master, theme: Theme, results_dir: Path) -> None:
        super().__init__(master)
        self._theme = theme
        self._dir = results_dir

        bar = ttk.Frame(self, padding=(SP_3, 2))
        bar.pack(fill=tk.X)
        ttk.Label(bar, text="选表", style="Dim.TLabel").pack(side=tk.LEFT)
        self._pick = ttk.Combobox(
            bar, values=[label for label, _ in TABLES], state="readonly", width=20
        )
        self._pick.current(0)
        self._pick.pack(side=tk.LEFT, padx=(6, 0))
        self._pick.bind("<<ComboboxSelected>>", lambda _e: self._on_pick())

        self._gen_btn = ttk.Button(bar, text="生成本表", command=self._generate_current)
        self._gen_btn.pack(side=tk.LEFT, padx=(12, 0))
        self._all_btn = ttk.Button(bar, text="全部重算 ④⑤", command=self._generate_all)
        self._all_btn.pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(bar, text="重读", width=6, command=self.reload).pack(side=tk.LEFT, padx=(6, 0))
        self._clear_btn = ttk.Button(bar, text="清空记录", command=self._clear_records)
        self._clear_btn.pack(side=tk.LEFT, padx=(6, 0))
        self._status = ttk.Label(bar, text="", style="Dim.TLabel")
        self._status.pack(side=tk.LEFT, padx=(10, 0))

        self._busy = False

        self._note = ttk.Label(
            self, text="", style="Dim.TLabel", padding=(SP_3, 2), wraplength=940
        )
        self._note.pack(fill=tk.X)

        wrap = ttk.Frame(self, padding=(SP_3, 0, SP_3, SP_3))
        wrap.pack(fill=tk.BOTH, expand=True)
        self._tree = ttk.Treeview(wrap, show="headings", height=12)
        ybar = ttk.Scrollbar(wrap, orient=tk.VERTICAL, command=self._tree.yview)
        xbar = ttk.Scrollbar(wrap, orient=tk.HORIZONTAL, command=self._tree.xview)
        self._tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        self._tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)

        # 控件齐了再首次载入（_on_pick 里会重读表格 + 按表决定按钮可用性）
        self._on_pick()

    def _on_pick(self) -> None:
        """换表时重读，并按「这张表能不能在界内重算」决定按钮可用性。"""
        self.reload()
        fname = TABLES[self._pick.current()][1]
        module = TABLE_MODULE.get(fname)
        self._gen_btn.configure(state="disabled" if (module is None or self._busy) else "normal")
        self._clear_btn.configure(state="normal" if fname == "gui_runs.csv" else "disabled")
        if self._busy:
            return
        self._status.configure(text=_NOT_COMPUTABLE.get(fname, "") if module is None else "")

    def _clear_records(self) -> None:
        """清空「界面跑图记录」。"""
        from tkinter import messagebox

        from docscan.experiments import gui_runs

        if not messagebox.askyesno(
            "清空记录", "确定清空「界面跑图记录」吗？清空后无法恢复。", parent=self
        ):
            return
        gui_runs.clear_rows(self._dir / "gui_runs.csv")
        self.reload()
        self._status.configure(text="界面跑图记录已清空")

    def show_table(self, fname: str) -> None:
        """由调用方指定显示哪张表（批量跑完后自动切到记录表）。"""
        for i, (_label, name) in enumerate(TABLES):
            if name == fname:
                self._pick.current(i)
                self._on_pick()
                return

    def _generate_current(self) -> None:
        fname = TABLES[self._pick.current()][1]
        module = TABLE_MODULE.get(fname)
        if module:
            self._generate((module,), fname)

    def _generate_all(self) -> None:
        self._generate(ALL_MODULES, "④⑤ 全部表")

    def _generate(self, modules: tuple[str, ...], title: str) -> None:
        """后台跑官方实验脚本，界面不冻结；跑完自动重读。

        跨线程只传一个结果元组，**不在工作线程里碰任何 tkinter 方法**
        （包括 after——从非主线程调用它是未定义行为，实测回调会静默丢失）。
        主线程用 after 轮询结果，与控制器消费队列的做法一致。
        """
        if self._busy:
            return
        self._busy = True
        self._gen_result = None
        self._gen_btn.configure(state="disabled")
        self._all_btn.configure(state="disabled")
        self._status.configure(text=f"正在重算 {title} …")
        out = self._dir

        def work() -> None:
            spent, err = 0.0, None
            try:
                for name in modules:
                    spent += _run_module(name, out)
            except Exception as exc:  # 缺依赖/缺图都要看得见，不要静默
                err = exc
            self._gen_result = (title, spent, err)

        threading.Thread(target=work, name="docscan-exp", daemon=True).start()
        self.after(150, self._poll_generation)

    def _poll_generation(self) -> None:
        if self._gen_result is None:
            self.after(200, self._poll_generation)
            return
        title, spent, err = self._gen_result
        self._gen_result = None
        self._generated(title, spent, err)

    def _generated(self, title: str, spent: float, err: Exception | None) -> None:
        self._busy = False
        self._all_btn.configure(state="normal")
        self._on_pick()
        if err is None:
            self._status.configure(text=f"{title} 完成，用时 {spent:.1f} 秒")
        else:
            self._status.configure(text=f"{title} 失败：{err}")

    def reload(self) -> None:
        label, fname = TABLES[self._pick.current()]
        path = self._dir / fname
        self._clear()
        if not path.exists():
            self._note.configure(text=f"缺少 {fname} —— 先跑对应实验脚本生成它")
            return
        try:
            comments, header, rows = _read_csv(path)
        except Exception as exc:
            self._note.configure(text=f"读取 {fname} 失败：{exc}")
            return

        self._note.configure(text="　|　".join(comments) if comments else f"{label}（无参数注释）")
        self._tree.configure(columns=header)
        for col in header:
            self._tree.heading(col, text=col)
            self._tree.column(col, width=110, minwidth=60, anchor="center", stretch=True)
        for row in rows:
            self._tree.insert("", tk.END, values=row)
        # 首帧窗口还没尺寸，列会缩在左边；等布局稳定后按可用宽度均分一次
        self.after(60, self._spread_columns)

    def _spread_columns(self) -> None:
        """按可用宽度分配列宽；第一列（方法/参数名）给 1.8 倍。

        平均分会让 ``Butterworth陷波(n=4)`` 这类长名字被截断，而 ``ssim``、``status``
        这些短列反而白占宽度——一眼就能看出没排过版。
        """
        cols = self._tree["columns"]
        if not cols:
            return
        total = max(self._tree.winfo_width() - 24, 420)
        weights = [1.8] + [1.0] * (len(cols) - 1)
        unit = total / sum(weights)
        for col, weight in zip(cols, weights):
            self._tree.column(col, width=max(70, int(unit * weight)), stretch=True)

    def _clear(self) -> None:
        children = self._tree.get_children()
        if children:
            self._tree.delete(*children)
