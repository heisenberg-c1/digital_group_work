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
        self.rebuild_calls = 0

    def log(self, message: str, color=None) -> None:
        self.logs.append(message)

    def set_status(self, text: str) -> None:
        self.status = text

    def stage_list_rebuild_if_needed(self) -> None:
        """载入预设后控制器会要求重建阶段列表（勾选框与真实状态同步）。"""
        self.rebuild_calls += 1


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
