"""处理链列表：每行一个阶段的「启用勾选 + 点击查看输出 + 展开参数调节」。

参数控件由 ``Stage.params_spec`` 自动生成：NumParam → 滑杆 + 数值框，
EnumParam → 只读下拉框。改动即时写回 ``stage.params``（Runner 支持热更新），
下次运行即生效。
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from docscan.pipeline.stages import EnumParam, NumParam, Stage
from docscan.ui.theme import SP_1, SP_2, SP_3, Theme

# 序号徽标（1~8 个阶段足够）
# 已停用：阶段序号会被误读成课程要求编号（要求④=去网纹，而界面上第 4 项是
# 对比度增强）。执行顺序由列表自上而下表达，不再依赖徽标。

_DOT_OFF = "dot_off"
_DOT_ON = "dot_on"


class StageList(ttk.Frame):
    """左侧处理链面板。

    回调：
        on_toggle(name, enabled) —— 勾选/取消某阶段
        on_select(name) —— 点击阶段名，请求查看该阶段输出
        on_param_change(name, key, value) —— 参数被用户修改（用于日志）
        on_params_reset(name) —— 该阶段参数恢复默认
    """

    def __init__(
        self,
        master,
        on_toggle,
        on_select,
        theme: Theme,
        on_param_change=None,
        on_params_reset=None,
        **kwargs,
    ) -> None:
        super().__init__(master, style="Panel.TFrame", **kwargs)
        self._on_toggle = on_toggle
        self._on_select = on_select
        self._on_param_change = on_param_change
        self._on_params_reset = on_params_reset
        self._theme = theme
        self._vars: dict[str, tk.BooleanVar] = {}
        self._rows: dict[str, ttk.Label] = {}
        self._dots: dict[str, tk.Canvas] = {}
        self._has_output: dict[str, bool] = {}
        self._stages: list[Stage] = []
        self._selected: str | None = None

        head = ttk.Label(self, text="处理链", style="PanelHead.TLabel")
        head.pack(anchor="w", padx=SP_3, pady=(SP_3, SP_1))
        ttk.Label(self, text="勾选启用 · 点击名称查看输出与参数", style="PanelDim.TLabel").pack(
            anchor="w", padx=SP_3, pady=(0, SP_2)
        )
        # 阶段多、参数区展开后总高度会超出窗口，所以放进可滚动的 Canvas 里
        outer = ttk.Frame(self, style="Panel.TFrame")
        outer.pack(fill=tk.BOTH, expand=True, padx=(SP_2, 0), pady=(0, SP_3))
        self._canvas = tk.Canvas(
            outer, highlightthickness=0, bd=0, bg=self._theme.colors["panel"]
        )
        self._scroll = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=self._canvas.yview)
        self._scroll_visible = True   # 必须先于 yscrollcommand 初始化，回调会立刻触发
        self._canvas.configure(yscrollcommand=self._on_scroll_set)
        self._canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self._body = ttk.Frame(self._canvas, style="Panel.TFrame")
        self._window = self._canvas.create_window((0, 0), window=self._body, anchor="nw")
        self._body.bind("<Configure>", self._on_body_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)
        self._canvas.bind("<MouseWheel>", self._on_wheel)

    # ---- 构建 ----

    def rebuild(self, stages: list[Stage]) -> None:
        """按当前阶段列表重建行；保留选中态与「已运行」标记。"""
        self._stages = stages
        for child in self._body.winfo_children():
            child.destroy()
        self._vars.clear()
        self._rows.clear()
        self._dots.clear()

        for i, stage in enumerate(stages):
            self._build_stage_row(i, stage)
            if stage.name == self._selected:
                self._build_param_area(stage)

        self._paint_selection()
        self._bind_wheel()          # 重建后新行也要能滚
        self._update_scrollregion()  # 内容高度变了，重算范围

    def _build_stage_row(self, index: int, stage: Stage) -> None:
        row = ttk.Frame(self._body, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=1)

        dot = tk.Canvas(
            row, width=9, height=9, highlightthickness=0, bg=self._theme.colors["panel"]
        )
        dot.pack(side=tk.LEFT, padx=(SP_1, 0), pady=(SP_2, 0))
        self._dots[stage.name] = dot

        var = tk.BooleanVar(value=stage.enabled)
        var.trace_add(
            "write", lambda *_a, n=stage.name, v=var: self._on_toggle(n, bool(v.get()))
        )
        ttk.Checkbutton(row, variable=var, style="Panel.TCheckbutton").pack(side=tk.LEFT)

        label = ttk.Label(
            row,
            # 这里**不加**序号：阶段的执行顺序由列表从上到下天然表达，一旦标上
            # ①②③…，就会和课程要求的编号（要求④去网纹、⑤复原）撞号——界面上
            # 的"④"是"对比度增强"，而答辩时说的"④"是去网纹，现场必被问住。
            text=stage.label,
            style="Panel.TLabel",
            cursor="hand2",
            padding=(SP_1, SP_1),
        )
        label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        label.bind("<Button-1>", lambda _e, n=stage.name: self.select(n))
        self._vars[stage.name] = var
        self._rows[stage.name] = label
        self._paint_dot(stage.name)

    # ---- 滚动 ----

    def _on_body_configure(self, _event=None) -> None:
        """内容高度变化（重建、展开参数区）后更新滚动范围。"""
        self._update_scrollregion()

    def _on_canvas_configure(self, event) -> None:
        """内嵌窗口宽度跟随画布，避免行被截断。"""
        self._canvas.itemconfigure(self._window, width=event.width)
        self._update_scrollregion()

    def _update_scrollregion(self) -> None:
        """滚动范围取 ``max(内容高, 画布高)``。

        直接用 ``bbox("all")`` 时，内容比视口矮（或几何还没稳定）会让范围
        小于视口，滚动条就能把内容推上去，顶部/底部露出空白。把范围下限
        钉在视口高度，内容放得下时 yview 恒为 (0,1)，怎么滚都不动。
        """
        if not self._canvas.winfo_exists():
            return
        width = max(self._canvas.winfo_width(), 1)
        height = max(self._body.winfo_reqheight(), self._canvas.winfo_height(), 1)
        self._canvas.configure(scrollregion=(0, 0, width, height))

    def _on_scroll_set(self, first: str, last: str) -> None:
        """内容放得下时把滚动条收起来，放不下再显示。"""
        need = not (float(first) <= 0.0 and float(last) >= 1.0)
        if need != self._scroll_visible:
            self._scroll_visible = need
            if need:
                self._scroll.pack(side=tk.RIGHT, fill=tk.Y)
            else:
                self._scroll.pack_forget()
        self._scroll.set(first, last)

    def _bind_wheel(self, widget=None) -> None:
        """把滚轮绑到每一行上。

        不能用 bind_all + Enter/Leave：鼠标移到内嵌窗口的子控件上时，
        Canvas 会收到 <Leave>，滚轮立刻失效。
        """
        target = widget or self._body
        target.bind("<MouseWheel>", self._on_wheel)
        for child in target.winfo_children():
            self._bind_wheel(child)

    def _on_wheel(self, event) -> str:
        """滚动列表，并拦住控件自己的滚轮行为。

        不返回 ``"break"`` 的话，鼠标停在「方法」下拉框或滑杆上滚动时，
        ttk 的类绑定还会把选项/数值一起改掉——用户只是想滚列表。
        """
        if self._body.winfo_reqheight() > self._canvas.winfo_height():
            self._canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def _build_param_area(self, stage: Stage) -> None:
        """在选中阶段下方展开参数编辑区（无参数的阶段不展开）。"""
        if not stage.params_spec:
            return
        c = self._theme.colors
        area = ttk.Frame(self._body, style="Panel.TFrame")
        area.pack(fill=tk.X, padx=(SP_3, SP_2), pady=(SP_1, SP_2))

        bar = ttk.Frame(area, style="Panel.TFrame")
        bar.pack(fill=tk.X, pady=(0, SP_1))
        ttk.Label(bar, text="参数", style="PanelDim.TLabel").pack(side=tk.LEFT)
        ttk.Button(
            bar, text="恢复默认", padding=(SP_2, 0),
            command=lambda n=stage.name: self._reset_params(n),
        ).pack(side=tk.RIGHT)

        # 左侧细竖线示意「归属当前阶段」
        tk.Canvas(area, width=2, highlightthickness=0, bg=c["border"]).pack(
            side=tk.LEFT, fill=tk.Y, padx=(0, SP_2)
        )
        grid = ttk.Frame(area, style="Panel.TFrame")
        grid.pack(fill=tk.X, expand=True)

        for r, spec in enumerate(stage.params_spec):
            # 标签必须单独占一行：早期把「标签」和「滑杆」放在同一个 grid 单元格，
            # 滑杆在标签之后创建，直接把文字盖住了——界面上只剩一排滑杆和数字。
            ttk.Label(
                grid, text=spec.label, style="PanelDim.TLabel", anchor="w", wraplength=196
            ).grid(row=2 * r, column=0, sticky="w", pady=(SP_1, 0), columnspan=2)
            if isinstance(spec, NumParam):
                self._build_num_control(grid, 2 * r + 1, stage, spec)
            elif isinstance(spec, EnumParam):
                self._build_enum_control(grid, 2 * r + 1, stage, spec)

    def _build_num_control(
        self, parent: ttk.Frame, row: int, stage: Stage, spec: NumParam
    ) -> None:
        _decimals_of(spec.step)
        var = tk.StringVar(value=_fmt(stage.params.get(spec.key, spec.default), spec))

        def commit(source: str) -> None:
            try:
                raw = float(var.get())
            except ValueError:
                var.set(_fmt(stage.params.get(spec.key, spec.default), spec))
                return
            value = min(max(raw, spec.minimum), spec.maximum)
            if spec.integer:
                value = float(round(value))
            var.set(_fmt(value, spec))
            stage.params[spec.key] = int(value) if spec.integer else value
            if source == "user" and self._on_param_change:
                self._on_param_change(stage.name, spec.key, stage.params[spec.key])

        scale = ttk.Scale(
            parent, from_=spec.minimum, to=spec.maximum, orient=tk.HORIZONTAL,
        )
        scale.set(float(stage.params.get(spec.key, spec.default)))
        entry = ttk.Entry(
            parent, textvariable=var, width=8, justify=tk.CENTER,
            font=self._theme.font("xs"),
        )

        def on_drag(_v: str) -> None:
            # 拖动即时写参数，但不打日志（松手/回车才算一次「用户修改」）
            value = float(scale.get())
            if spec.integer:
                value = float(round(value))
            stage.params[spec.key] = int(value) if spec.integer else value
            var.set(_fmt(value, spec))

        scale.configure(command=on_drag)
        scale.bind("<ButtonRelease-1>", lambda _e: commit("user"))
        entry.bind("<Return>", lambda _e: commit("user"))
        entry.bind("<FocusOut>", lambda _e: commit("user"))

        scale.grid(row=row, column=0, sticky="ew", padx=(0, SP_1))
        entry.grid(row=row, column=1, sticky="e")
        parent.columnconfigure(0, weight=1)

    def _build_enum_control(
        self, parent: ttk.Frame, row: int, stage: Stage, spec: EnumParam
    ) -> None:
        value = str(stage.params.get(spec.key, spec.default))
        labels = [label for _v, label in spec.choices]
        box = ttk.Combobox(
            parent, values=labels, state="readonly", width=12,
            font=self._theme.font("xs"), justify=tk.CENTER,
        )
        box.set(spec.label_of(value))

        def on_pick(_e=None) -> None:
            values_by_label = {label: value for value, label in spec.choices}
            chosen = values_by_label.get(box.get(), spec.default)
            stage.params[spec.key] = chosen
            if self._on_param_change:
                self._on_param_change(stage.name, spec.key, chosen)

        box.bind("<<ComboboxSelected>>", on_pick)
        box.grid(row=row, column=0, sticky="ew", columnspan=2)

    def _reset_params(self, name: str) -> None:
        for stage in self._stages:
            if stage.name == name:
                stage.reset_params()
                break
        if self._on_params_reset:
            self._on_params_reset(name)
        self.rebuild(self._stages)

    # ---- 状态 ----

    def select(self, name: str) -> None:
        """点击阶段名：展开参数区并查看输出；再点同一行则收起。

        收起时不动画布——用户只是想把参数区让出来，不是想切换视图。
        """
        if self._selected == name:
            self._selected = None
            self.rebuild(self._stages)
            return
        self._selected = name
        self.rebuild(self._stages)
        self._on_select(name)

    @property
    def selected(self) -> str | None:
        return self._selected

    def set_stage_image_available(self, name: str, available: bool) -> None:
        """该阶段已产出可查看的输出（行首状态点亮起）。

        只改圆点颜色，**不动字体**：早先在这里 ``configure(font=bold)``，
        而字体来自 ``theme.font`` 而非 ttk 样式，字号会跳一档；再点一下行名
        触发 ``rebuild``，显式字体丢失又跳回去，现场看就是「字忽大忽小」。
        """
        self._has_output[name] = available
        self._paint_dot(name)

    def reset_outputs(self) -> None:
        """换图后清空「已运行」状态。"""
        self._has_output.clear()
        for name in self._rows:
            self.set_stage_image_available(name, False)

    # ---- 绘制辅助 ----

    def _paint_selection(self) -> None:
        c = self._theme.colors
        for n, label in self._rows.items():
            label.configure(background=c["accent_soft"] if n == self._selected else c["panel"])

    def _paint_dot(self, name: str) -> None:
        dot = self._dots.get(name)
        if dot is None:
            return
        c = self._theme.colors
        color = c["ok"] if self._has_output.get(name) else c["border"]
        dot.delete("all")
        dot.create_oval(1, 1, 8, 8, fill=color, outline=color)

    def apply_theme(self) -> None:
        """明暗切换后重绘（标签底色、状态点）。"""
        self._canvas.configure(bg=self._theme.colors["panel"])
        self.rebuild(self._stages)


def _decimals_of(step: float) -> int:
    text = f"{step:.10f}".rstrip("0")
    if "." in text:
        return len(text.split(".")[1])
    return 0


def _fmt(value: float, spec: NumParam) -> str:
    if spec.integer:
        return str(round(value))
    return f"{value:.{_decimals_of(spec.step)}f}"
