"""UI 冒烟测试：只验证「能构造、能接线」，不做像素级断言。

回归背景：``save_dialog.py`` 漏导入 ``SP_1``，导致点击「保存结果」直接
``NameError``，PNG/JPEG/PDF 三种导出全部不可达；而当时 ``ui/`` 覆盖率是 0%，
136 个测试没有一个会碰 UI 构造路径。这里补上最小的构造级断言。
"""

from __future__ import annotations

import pytest

tk = pytest.importorskip("tkinter")


@pytest.fixture(scope="session")
def _tk_root():
    """会话级 Tk 根窗口。

    每个用例各建一个 ``Tk()`` 再销毁，在 Windows 上会让后续用例偶发
    ``TclError``（"application has been destroyed"），表现为「有的用例跑、
    有的被跳过」。共用一个根窗口 + 每例清理子控件更稳。
    """
    try:
        window = tk.Tk()
    except tk.TclError:  # pragma: no cover - 无显示环境
        pytest.skip("无图形环境，跳过 UI 冒烟测试")
    window.withdraw()
    yield window
    window.destroy()


@pytest.fixture
def root(_tk_root):
    """每个用例开始前清掉上一个用例残留的 Toplevel / 子控件。"""
    for child in list(_tk_root.winfo_children()):
        child.destroy()
    return _tk_root


@pytest.fixture
def theme(root):
    from docscan.ui.theme import Theme

    t = Theme(dark=True)
    t.scale = 1.0
    t.apply(root)
    return t


class _StubView:
    """控制器需要的最小视图接口。"""

    def __init__(self) -> None:
        self.logs: list[str] = []
        self.status = ""
        self.rebuilds = 0

    def log(self, message: str, color=None) -> None:
        self.logs.append(message)

    def set_status(self, text: str) -> None:
        self.status = text

    def stage_list_rebuild_if_needed(self) -> None:
        """载入预设后控制器会要求重建阶段列表（勾选框与真实状态同步）。"""
        self.rebuilds += 1


class TestSaveDialog:
    def test_dialog_constructs(self, root, theme, monkeypatch):
        from docscan.ui.widgets.save_dialog import SaveDialog

        monkeypatch.setattr(SaveDialog, "wait_visibility", lambda self: None)
        monkeypatch.setattr(SaveDialog, "grab_set", lambda self: None)
        dlg = SaveDialog(root, theme, suggested_name="demo")
        assert dlg.result is None
        dlg.destroy()

    def test_confirm_builds_result(self, root, theme, monkeypatch):
        from docscan.ui.widgets.save_dialog import SaveDialog

        monkeypatch.setattr(SaveDialog, "wait_visibility", lambda self: None)
        monkeypatch.setattr(SaveDialog, "grab_set", lambda self: None)
        dlg = SaveDialog(root, theme, suggested_name="demo")
        dlg._confirm()
        assert dlg.result is not None
        path, fmt, mode = dlg.result
        assert path.endswith(".png") and fmt == "png" and mode == "bw"

    def test_confirm_appends_missing_suffix(self, root, theme, monkeypatch):
        from docscan.ui.widgets.save_dialog import SaveDialog

        monkeypatch.setattr(SaveDialog, "wait_visibility", lambda self: None)
        monkeypatch.setattr(SaveDialog, "grab_set", lambda self: None)
        dlg = SaveDialog(root, theme, suggested_name="report")
        dlg._path_var.set("out.jpg")
        dlg._confirm()
        assert dlg.result[0] == "out.jpg"  # 手填扩展名优先，不追加 .png
        assert dlg.result[1] == "jpeg"


class TestMainWindow:
    def test_window_builds_with_all_panels(self, root, theme):
        from docscan.ui.controllers import AppController
        from docscan.ui.main_window import MainWindow

        controller = AppController(view=_StubView())
        view = MainWindow(root, controller, theme)
        assert view.stage_list is not None
        assert view.metrics is not None
        assert view.canvas is not None
        # 处理链面板应渲染出全部阶段
        assert len(controller.stages) == 9


class TestPreset:
    def test_preset_roundtrip_through_controller(self, tmp_path):
        from docscan.ui.controllers import AppController

        view = _StubView()
        controller = AppController(view=view)
        controller.stages[0].enabled = False  # warp
        for stage in controller.stages:
            if stage.name == "binarize":
                stage.params["block_size"] = 41

        preset = tmp_path / "preset.json"
        controller.save_preset(preset)
        assert preset.exists()
        assert any("预设已保存" in m for m in view.logs)

        fresh = AppController(view=_StubView())
        fresh.load_preset(preset)
        by_name = {s.name: s for s in fresh.stages}
        assert by_name["warp"].enabled is False
        assert by_name["binarize"].params["block_size"] == 41
        # 勾选框必须跟着预设刷新，否则界面显示旧状态、结果却按新预设跑
        assert fresh.view.rebuilds == 1




class TestResultsView:
    """结果表窗口：能构造、能读 CSV，并且明确「哪张表不允许在界内重算」。"""

    def test_constructs_and_marks_e2e_as_not_computable(self, root, theme, tmp_path):
        from docscan.ui.widgets.results_view import TABLE_MODULE, ResultsView

        (tmp_path / "notch_compare.csv").write_text(
            "# 注释行\nmethod,ssim\n无处理,0.4217\n", encoding="utf-8"
        )
        view = ResultsView(root, theme, tmp_path)
        assert len(view._tree.get_children()) == 1
        assert str(view._gen_btn.cget("state")) == "normal"
        assert TABLE_MODULE["e2e_real.csv"] is None
        assert TABLE_MODULE["notch_compare.csv"] == "exp_notch"
        view.destroy()

    def test_missing_table_shows_hint(self, root, theme, tmp_path):
        from docscan.ui.widgets.results_view import ResultsView

        view = ResultsView(root, theme, tmp_path)
        assert "缺少" in view._note.cget("text")
        view.destroy()


class TestStageListParams:
    """参数区标签必须可见。

    回归背景：早期把「参数标签」和「滑杆/输入框」放进同一个 grid 单元格，
    控件后创建便把文字整个盖住——界面上只剩一排滑杆和数字，标签全丢。
    """

    def test_param_labels_visible_and_above_controls(self, root, theme):
        import tkinter as tk

        from docscan.pipeline.stages import build_default_stages
        from docscan.ui.widgets.stage_list import StageList

        stages = build_default_stages()
        lst = StageList(
            root,
            on_toggle=lambda *a: None,
            on_select=lambda *a: None,
            on_param_change=lambda *a: None,
            on_params_reset=lambda *a: None,
            theme=theme,
        )
        lst.pack(fill=tk.BOTH, expand=True)
        lst._selected = "freq"
        lst.rebuild(stages)
        root.update()

        def walk(node):
            for child in node.winfo_children():
                yield child
                yield from walk(child)

        placed = []
        for widget in walk(lst):
            try:
                info = widget.grid_info()
            except tk.TclError:
                continue
            if info:
                placed.append((int(info["row"]), widget))

        labels = [(r, w) for r, w in placed if "text" in w.keys()]
        freq = next(s for s in stages if s.name == "freq")
        assert [w.cget("text") for _r, w in sorted(labels)] == [
            p.label for p in freq.params_spec
        ], "参数标签没有全部创建"
        for _r, w in labels:
            assert w.winfo_width() > 10, "参数标签宽度为 0（被控件覆盖）"
        rows_with_widgets = {r for r, _w in placed}
        for r, w in labels:
            assert r % 2 == 0, f"标签 {w.cget('text')} 未独占一行（row={r}）"
            assert r + 1 in rows_with_widgets, f"标签 {w.cget('text')} 下方没有控件"
        lst.destroy()



def test_parameter_labels_have_separate_rows(root, theme):
    from tkinter import ttk

    from docscan.pipeline.stages import build_default_stages
    from docscan.ui.widgets.stage_list import StageList

    panel = StageList(root, lambda *_: None, lambda *_: None, theme)
    panel.rebuild(build_default_stages())
    panel.select("enhance")

    def check(widget):
        children = widget.winfo_children()
        labels = [c for c in children if isinstance(c, ttk.Label) and c.winfo_manager() == "grid"]
        controls = [c for c in children if isinstance(c, (ttk.Scale, ttk.Entry, ttk.Combobox))]
        for label in labels:
            for control in controls:
                assert label.grid_info()["row"] != control.grid_info()["row"]
        for child in children:
            check(child)

    check(panel)



def test_quad_view_reports_confidence_and_fallback(root, theme):
    """四角预览要能画出四边形，并在检测失败时明确说「保留整图」。"""
    import numpy as np

    from docscan.ui.widgets.quad_view import QuadView

    # 深色桌面上放一张白纸：应检出四角
    page = np.full((400, 300, 3), 30, np.uint8)
    page[40:360, 30:270] = 235
    view = QuadView(root, theme, page)
    assert view.quad is not None
    assert view.quad.is_fallback is False
    assert "置信度" in view.status.cget("text")

    # 框、角点、编号同色，避免「图例说橙色、看着像红框」
    fills = {
        view.canvas.itemcget(item, "fill")
        for item in view.canvas.find_all()
        if view.canvas.type(item) in ("line", "oval", "text")
    }
    assert len(fills) == 1, fills

    # 整幅白纸没有页面边界：必须 fallback，而不是随便框一块
    blank = np.full((200, 160, 3), 235, np.uint8)
    fallback = QuadView(root, theme, blank)
    assert fallback.quad.is_fallback is True
    assert "保留整图" in fallback.status.cget("text")


def test_spectrum_view_marks_detected_peaks(root, theme):
    """频谱视图要把自动检出的候选峰标出来（绿圈 + 状态栏提示）。"""
    import numpy as np

    from docscan.ui.widgets.spectrum_view import SpectrumView

    yy, xx = np.mgrid[0:160, 0:160]
    striped = 0.5 + 0.2 * np.cos(2 * np.pi * (xx * 0.25 + yy * 0.12))
    img = np.clip(striped, 0, 1).astype(np.float32)

    view = SpectrumView(root, theme, detect_params={"top_n": 4, "max_period_px": 64})
    view.show(img)

    assert view.auto_peaks, "正弦条纹必然在谱上留下峰"
    assert "候选峰" in view.status.cget("text")
    # 峰必须成对出现（共轭对称），否则画出来的圈会一半缺失
    assert {(-du, -dv) for du, dv in view.auto_peaks} & set(view.auto_peaks)

    def ovals():
        return [i for i in view.canvas.find_all() if view.canvas.type(i) == "oval"]

    # 候选峰已是共轭成对的，每个只画一个圈；多画说明又镜像了一次
    assert len(ovals()) == len(view.auto_peaks)

    # 手动点只记一个，按 (u,v) → (-u,-v) 补出对称点
    view.points.append((10, 5))
    view._redraw()
    assert len(ovals()) == len(view.auto_peaks) + 2


def test_stage_label_font_stays_stable(root, theme):
    """跑完一轮不该改字号：早先靠「加粗」标记已运行，点一下行名又跳回去。"""
    from docscan.pipeline.stages import build_default_stages
    from docscan.ui.widgets.stage_list import StageList

    panel = StageList(root, lambda *_: None, lambda *_: None, theme)
    panel.rebuild(build_default_stages())
    before = str(panel._rows["warp"].cget("font"))

    panel.set_stage_image_available("warp", True)
    assert str(panel._rows["warp"].cget("font")) == before

    panel.select("warp")  # 重建后同样不该变
    assert str(panel._rows["warp"].cget("font")) == before


def test_parameter_dropdown_stores_selected_value(root, theme):
    from tkinter import ttk

    from docscan.pipeline.stages import build_default_stages
    from docscan.ui.widgets.stage_list import StageList

    stages = build_default_stages()
    stage = next(s for s in stages if s.name == "enhance")
    panel = StageList(root, lambda *_: None, lambda *_: None, theme)
    panel.rebuild(stages)
    panel.select("enhance")

    def find_box(widget):
        for child in widget.winfo_children():
            if isinstance(child, ttk.Combobox):
                return child
            found = find_box(child)
            if found is not None:
                return found
        return None

    box = find_box(panel)
    assert box is not None
    box.current(1)
    box.event_generate("<<ComboboxSelected>>")
    spec = next(s for s in stage.params_spec if s.key == "method")
    assert stage.params["method"] == spec.choices[1][0]


def test_find_reference_prefers_sibling_then_gt_dir(tmp_path):
    """参考文本查找：同名 .txt 优先，其次 gt/ 子目录；没有就返回 None。"""
    from docscan.ui.controllers import _find_reference

    img = tmp_path / "a.jpg"
    img.write_bytes(b"")
    (tmp_path / "a.txt").write_text("甲", encoding="utf-8")
    (tmp_path / "gt").mkdir()
    (tmp_path / "gt" / "a.txt").write_text("乙", encoding="utf-8")

    assert _find_reference(str(img)) == "甲"
    (tmp_path / "a.txt").unlink()
    assert _find_reference(str(img)) == "乙"
    assert _find_reference(None) is None


def test_metrics_panel_wraps_long_values(root, theme):
    """长值（如去网纹的候选峰坐标）要换行，不能被面板边缘裁掉。"""
    from docscan.ui.widgets.metrics_panel import MetricsPanel

    panel = MetricsPanel(root, theme)
    panel.show_stage(
        "去网纹",
        "自动找峰 4 点: [(-43, -30), (43, 30), (0, -22), (0, 22)]",
        {"peaks": 4.0, "peak_drop_db": -198.99, "notch_ok": 1.0},
        12.0,
    )
    assert panel._wrap_labels, "长值应走换行分支"
    assert int(panel._wrap_labels[0].cget("wraplength")) > 0

    panel.show_overall(123.0, 20.0, 0.9)
    assert not panel._wrap_labels, "短值仍应是单行键值"


def test_canvas_redraw_is_throttled(root, theme):
    """拖动时重绘要节流：连续 Configure 只排一次延迟重绘，停手后补画。"""
    import numpy as np

    from docscan.ui.widgets.image_canvas import ImageCanvas

    canvas = ImageCanvas(root, theme)
    canvas.show(np.full((400, 300, 3), 200, np.uint8))

    canvas._on_configure()          # 第一次立即重绘
    canvas._on_configure()          # 紧接着的事件应被合并成一次延迟任务
    assert canvas._redraw_job is not None

    canvas._settle()
    assert canvas._redraw_job is None


def test_ocr_text_window_shows_full_text(root, theme):
    """识别文本窗口要原样显示全文，并给出字数行数。"""
    import tkinter as tk

    from docscan.ui.widgets.ocr_text_view import open_ocr_text_window

    text = "数字图像处理\n第二行文本"
    win = open_ocr_text_window(root, theme, text, lines=2)
    root.update_idletasks()

    def find_text(widget):
        for child in widget.winfo_children():
            if isinstance(child, tk.Text):
                return child
            found = find_text(child)
            if found is not None:
                return found
        return None

    body = find_text(win)
    assert body is not None
    assert body.get("1.0", "end-1c") == text
    assert "11 字" in win.title()  # 去空白后 11 字
    win.destroy()


def test_metrics_panel_offers_ocr_text_button(root, theme):
    """OCR 结果里带文本时，面板要给一个查看全文的入口。"""
    from tkinter import ttk

    from docscan.ocr.engine import OcrSummary
    from docscan.ui.widgets.metrics_panel import MetricsPanel

    panel = MetricsPanel(root, theme)
    panel.show_ocr(OcrSummary(text="甲乙丙", lines=1, mean_score=0.9, chars=3, elapsed_ms=12.0))

    def find_button(widget):
        for child in widget.winfo_children():
            if isinstance(child, ttk.Button) and child.cget("text") == "查看识别文本":
                return child
            found = find_button(child)
            if found is not None:
                return found
        return None

    assert find_button(panel) is not None


def test_stage_list_is_scrollable(root, theme):
    """左侧面板内容超出高度时要有滚动条，且滚动范围随内容更新。"""
    from docscan.pipeline.stages import build_default_stages
    from docscan.ui.widgets.stage_list import StageList

    panel = StageList(root, lambda *_: None, lambda *_: None, theme)
    panel.rebuild(build_default_stages())
    root.update_idletasks()

    box = panel._canvas.bbox("all")
    assert box is not None, "内嵌窗口应已生成"
    assert box[3] >= panel._body.winfo_reqheight() - 1

    before = box[3]
    panel.select("binarize")  # 展开参数区，内容变高
    root.update_idletasks()
    after = panel._canvas.bbox("all")[3]
    assert after > before


def test_stage_list_wheel_is_swallowed_so_dropdown_keeps_value(root, theme):
    """滚轮停在「方法」下拉框上时，只能滚列表，不能改选项。"""
    from tkinter import ttk

    from docscan.pipeline.stages import build_default_stages
    from docscan.ui.widgets.stage_list import StageList

    panel = StageList(root, lambda *_: None, lambda *_: None, theme)
    panel.pack(fill=tk.BOTH, expand=True)
    panel.rebuild(build_default_stages())
    panel.select("enhance")
    root.update_idletasks()

    def find(widget):
        for child in widget.winfo_children():
            if isinstance(child, ttk.Combobox):
                return child
            found = find(child)
            if found is not None:
                return found
        return None

    box = find(panel)
    assert box is not None
    before = box.get()
    box.event_generate("<MouseWheel>", delta=-120)
    root.update()
    assert box.get() == before, "滚轮不该改下拉框的取值"


def test_stage_list_scrollregion_never_shrinks_below_content(root, theme):
    """滚动范围不能小于内容高度，否则能滑出空白。"""
    from docscan.pipeline.stages import build_default_stages
    from docscan.ui.widgets.stage_list import StageList

    panel = StageList(root, lambda *_: None, lambda *_: None, theme)
    panel.rebuild(build_default_stages())
    panel.select("binarize")   # 展开参数区，内容变高
    root.update_idletasks()

    region = [int(float(v)) for v in panel._canvas.cget("scrollregion").split()]
    assert region[3] >= panel._body.winfo_reqheight()

    class _Wheel:
        delta = 120

    assert panel._on_wheel(_Wheel()) == "break"


def test_stage_row_click_toggles_param_area(root, theme):
    """点一次展开参数区，再点同一行收起，点别的行则换过去。"""
    from tkinter import ttk

    from docscan.pipeline.stages import build_default_stages
    from docscan.ui.widgets.stage_list import StageList

    panel = StageList(root, lambda *_: None, lambda *_: None, theme)
    panel.rebuild(build_default_stages())

    def controls():
        found = []

        def walk(widget):
            for child in widget.winfo_children():
                if isinstance(child, (ttk.Combobox, ttk.Scale)):
                    found.append(child)
                walk(child)

        walk(panel)
        return found

    panel.select("enhance")
    assert panel.selected == "enhance"
    assert controls(), "展开后应出现参数控件"

    panel.select("enhance")          # 再点同一行
    assert panel.selected is None
    assert not controls(), "收起后参数控件应消失"

    panel.select("warp")
    panel.select("enhance")          # 点别的行应切换过去
    assert panel.selected == "enhance"


def _contrast_ratio(a: str, b: str) -> float:
    """WCAG 对比度（1~21），用来卡「正文看得清」。"""

    def lum(hex_color: str) -> float:
        parts = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]

        def f(c: float) -> float:
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        r, g, bl = (f(p) for p in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * bl

    la, lb = lum(a), lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def test_ocr_text_window_has_readable_contrast(root, theme):
    """识别文本窗口用 panel 作底、text 作字，两套主题都要看得清。"""
    import tkinter as tk

    from docscan.ui.theme import DARK, LIGHT
    from docscan.ui.widgets.ocr_text_view import open_ocr_text_window

    win = open_ocr_text_window(root, theme, "数字图像处理", lines=1)
    root.update_idletasks()

    def find_text(widget):
        for child in widget.winfo_children():
            if isinstance(child, tk.Text):
                return child
            found = find_text(child)
            if found is not None:
                return found
        return None

    body = find_text(win)
    assert body is not None
    assert body.cget("bg") == theme.colors["panel"]
    assert body.cget("fg") == theme.colors["text"]
    assert _contrast_ratio(body.cget("bg"), body.cget("fg")) >= 4.5

    # 切到亮色后重新着色，对比度同样要够（早先底色用了 canvas，亮色下是深灰）
    theme.dark = False
    theme.colors = dict(LIGHT)
    win.apply_theme()
    assert body.cget("bg") == LIGHT["panel"]
    assert _contrast_ratio(body.cget("bg"), body.cget("fg")) >= 4.5

    theme.dark = True
    theme.colors = dict(DARK)
    win.apply_theme()
    assert _contrast_ratio(body.cget("bg"), body.cget("fg")) >= 4.5
    win.destroy()
