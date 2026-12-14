"""界面跑图的记录表：把「拖进 GUI 的那些图」逐张跑一遍，落成一张 CSV。

和 ``exp_*.py`` 的分工：

* ``exp_*.py``：人工合成场景，用来**扫参数、定趋势**（能造出 λ=20…80、K 从 1e-5 到 1 的整条轴）；
* 本模块：**真实/官方测试图**，用当前界面上的阶段与参数跑，记录"这张图跑出了什么"。

两类表都进「实验结果」窗口，但不可互相替代：一个回答"参数怎么定"，一个回答"这些图结果如何"。

约定：
* 启用阶段与参数取自界面的当前配置（与用户手点完全一致）；
* PSNR / SSIM 与右侧指标面板同口径（结果 vs 原图）；
* 清晰度取**二值化前**的结果（二值化会把边缘方差放大一个数量级）；
* 若同目录存在 ``<名>_gt.<扩展名>`` 的干净图，则额外记一列「与干净图 SSIM」，否则留空。
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from docscan.core import metrics
from docscan.io.loader import load_image
from docscan.pipeline.config import PipelineConfig
from docscan.pipeline.runner import Runner
from docscan.pipeline.stages import build_default_stages

HEADER: tuple[str, ...] = (
    "时间",
    "文件",
    "尺寸",
    "启用阶段",
    "关键参数",
    "总耗时ms",
    "PSNR(dB)",
    "SSIM(原图)",
    "清晰度(源→结果)",
    "与干净图SSIM",
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _gray01(img) -> np.ndarray:
    arr = np.asarray(img)
    arr = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr, 0, 1)
    return arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)


def _fmt_sharp(src: float | None, out: float | None) -> str:
    if src is None or out is None:
        return ""
    a, b = src * 1e4, out * 1e4
    return f"{a:.1f} → {b:.1f}（×{b / a:.1f}）" if a > 1e-9 else f"{b:.1f}"


def _params_digest(stages) -> str:
    """只摘会改变结论的那几个参数，别把整份 JSON 塞进单元格。"""
    want = {
        "freq": ("kind", "radius", "top_n"),
        "restore": ("psf_type", "psf_mode", "length", "angle_deg", "defocus_radius", "K", "filter"),
        "binarize": ("method", "block_size", "c"),
        "denoise": ("method", "ksigma"),
    }
    out = []
    for st in stages:
        if not st.enabled or st.name not in want:
            continue
        kv = []
        for key in want[st.name]:
            if key in st.params:
                kv.append(f"{key}={st.params[key]:g}" if isinstance(st.params[key], (int, float))
                          else f"{key}={st.params[key]}")
        if kv:
            out.append(f"{st.name}(" + ",".join(kv) + ")")
    return " ".join(out)


def _find_gt(img_path: Path) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        cand = img_path.with_name(f"{img_path.stem}_gt{suffix}")
        if cand.exists():
            return cand
    return None


def list_images(folder: Path) -> list[Path]:
    if folder.is_file():
        return [folder]
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def run_paths(paths: list[Path], config: PipelineConfig, progress=None) -> list[tuple]:
    """按当前界面配置逐张跑，返回可直接写给 CSV 的行。"""
    rows: list[tuple] = []
    total = len(paths)
    for i, path in enumerate(paths, 1):
        if progress is not None:
            progress(i, total, path.name)
        try:
            src = load_image(path)
        except Exception as exc:
            rows.append((time.strftime("%H:%M:%S"), path.name, "", "", f"读取失败：{exc}",
                         0, "", "", "", ""))
            continue

        stages = build_default_stages()
        config.apply_to(stages)
        res = Runner(stages).run(src)
        rows.append(build_row(path, src, res, stages))
    return rows


def build_row(path: Path, src, res, stages, *, elapsed_ms: float | None = None) -> tuple:
    """一张图的记录行。批量跑与「单张跑完自动记录」共用同一套口径。"""
    ref, test = np.asarray(src), np.asarray(res.final)
    if ref.shape[:2] != test.shape[:2]:
        ref = cv2.resize(ref, (test.shape[1], test.shape[0]), interpolation=cv2.INTER_AREA)
    psnr = metrics.psnr(ref, test)
    ssim = metrics.ssim(ref, test)

    gray_last = res.final
    for name in reversed(res.order):
        if name != "binarize":
            gray_last = res.stage_outputs[name].image
            break
    sharp = _fmt_sharp(metrics.sharpness(src), metrics.sharpness(gray_last))

    gt_note = ""
    gt = _find_gt(path)
    if gt is not None:
        try:
            gt_note = f"{metrics.ssim(_gray01(load_image(gt)), _gray01(res.final)):.4f}"
        except Exception:
            gt_note = "读取GT失败"

    h, w = np.asarray(src).shape[:2]
    ms = res.total_ms if elapsed_ms is None else elapsed_ms
    return (
        time.strftime("%H:%M:%S"),
        path.name,
        f"{w}×{h}",
        "+".join(res.order) if res.order else "（未启用任何阶段）",
        _params_digest(stages),
        f"{ms:.0f}",
        f"{psnr:.2f}",
        f"{ssim:.4f}",
        sharp,
        gt_note,
    )


def save_rows(csv_path: Path, rows: list[tuple]) -> Path:
    """整表重写（表头固定），字段经 csv 模块转义。"""
    import csv

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return csv_path


def read_rows(csv_path: Path) -> list[list[str]]:
    """读已有记录（没有文件就返回空），便于"跑一张记一行"。"""
    import csv

    if not csv_path.exists():
        return []
    with csv_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        rows = list(reader)
    return rows[1:] if rows and rows[0] and rows[0][0] == HEADER[0] else rows


def _row_key(row: list[str] | tuple) -> tuple:
    """同一张图 + 同一套阶段与参数 = 同一条记录（重跑只更新时间与指标）。"""
    return (row[1], row[3], row[4])


def upsert_rows(csv_path: Path, new_rows: list[tuple]) -> int:
    """按「文件 + 启用阶段 + 关键参数」去重合并，返回表内总行数。

    去重很关键：演示时同一张图常因调参数跑好几遍，若一律追加，最后那张表会有
    一堆"调到一半"的废行，答辩时反而要逐行解释。
    """
    kept = [list(r) for r in read_rows(csv_path)]
    index = {_row_key(r): i for i, r in enumerate(kept)}
    for row in new_rows:
        row_list = list(row)
        key = _row_key(row_list)
        if key in index:
            kept[index[key]] = row_list
        else:
            index[key] = len(kept)
            kept.append(row_list)
    save_rows(csv_path, kept)
    return len(kept)


def clear_rows(csv_path: Path) -> Path:
    """清空记录（只留表头）。演示前想从干净状态开始时用。"""
    return save_rows(csv_path, [])
