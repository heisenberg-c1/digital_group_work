"""三档导出实验：位深、体积与页面尺寸必须与输出模式一致。"""

from __future__ import annotations

import csv

import cv2
import pytest

from conftest import make_page
from docscan.experiments import exp_export


class TestExportCompare:
    def test_three_modes_are_encoded_as_declared(self, tmp_path):
        """彩色 8 bit / 灰度 8 bit / 黑白 1 bit，且页面按 A4 宽归一。"""
        src = tmp_path / "page.png"
        # 不能用 cv2.imwrite：本机用户名是中文，它静默失败不写文件（同 test_cli 的坑）
        ok, buf = cv2.imencode(".png", make_page(400, 560))
        assert ok
        buf.tofile(str(src))

        csv_path = exp_export.run(out_dir=tmp_path, source=src)
        with csv_path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))

        assert [r["mode"] for r in rows] == ["color", "gray", "bw"]
        assert rows[0]["bits"] == "8"
        assert rows[1]["bits"] == "8", "灰度档被压成 1-bit 是历史缺陷"
        assert rows[2]["bits"] == "1"

        color_bytes = int(rows[0]["bytes"])
        assert int(rows[2]["bytes"]) < color_bytes
        assert float(rows[2]["ratio_vs_color"]) == pytest.approx(
            int(rows[2]["bytes"]) / color_bytes, abs=0.01
        )

        for row in rows:
            assert float(row["page_w_mm"]) == pytest.approx(210.0, abs=1.0)
