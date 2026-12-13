"""界面批跑记录表的纯逻辑测试（不依赖 tkinter）。"""

from __future__ import annotations

from pathlib import Path

from docscan.experiments.gui_runs import (
    HEADER,
    clear_rows,
    list_images,
    read_rows,
    run_paths,
    save_rows,
    upsert_rows,
)
from docscan.pipeline.config import PipelineConfig
from docscan.pipeline.stages import build_default_stages


def test_list_images_filters_and_sorts(tmp_path):
    for name in ("b.png", "a.jpg", "c.txt", "d.PNG"):
        (tmp_path / name).write_bytes(b"x")
    names = [p.name for p in list_images(tmp_path)]
    assert names == ["a.jpg", "b.png", "d.PNG"]


def test_save_rows_keeps_column_count(tmp_path):
    row = ("21:00:00", "a.png", "10×10", "warp", "freq(kind=ideal)", "12", "20.00", "0.9", "1.0 → 2.0（×2.0）", "")
    out = save_rows(tmp_path / "gui_runs.csv", [row])
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].split(",") == list(HEADER)
    assert len(lines) == 2


def test_run_paths_records_both_success_and_failure(tmp_path):
    """坏图必须留下一行「读取失败」，而不是整批静默中断。"""
    import cv2
    import numpy as np

    good = tmp_path / "good.png"
    ok, buf = cv2.imencode(".png", (np.ones((64, 64, 3), np.uint8) * 255))
    assert ok
    buf.tofile(str(good))
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")

    stages = build_default_stages()
    cfg = PipelineConfig.from_stages(stages)
    rows = run_paths([good, bad], cfg)
    assert len(rows) == 2
    assert all(len(r) == len(HEADER) for r in rows)
    assert "读取失败" in rows[1][4]


def _row(ts, name, params, ms="1", ssim="0.9"):
    return (ts, name, "10×10", "warp", params, ms, "20.00", ssim, "", "")


def test_upsert_merges_same_image_and_params(tmp_path):
    """同图同参数重跑只更新时间与指标，不堆废行；换参数或换图才新增。"""
    csv = tmp_path / "gui_runs.csv"
    assert upsert_rows(csv, [_row("21:00:00", "a.png", "freq(kind=ideal)")]) == 1
    assert upsert_rows(csv, [_row("21:00:05", "a.png", "freq(kind=ideal)", ms="2")]) == 1
    assert read_rows(csv)[0][5] == "2"
    assert upsert_rows(csv, [_row("21:00:09", "a.png", "freq(kind=butterworth)")]) == 2
    assert upsert_rows(csv, [_row("21:00:12", "b.png", "freq(kind=butterworth)")]) == 3


def test_clear_rows_keeps_header(tmp_path):
    csv = tmp_path / "gui_runs.csv"
    upsert_rows(csv, [_row("21:00:00", "a.png", "x")])
    clear_rows(csv)
    path_text = csv.read_text(encoding="utf-8").strip()
    assert path_text == ",".join(HEADER)
    assert read_rows(csv) == []
