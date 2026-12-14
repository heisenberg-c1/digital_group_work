"""把「代码演示」与「GUI 演示」对齐成逐步可对照的产物。

做的事：按 GUI 的默认阶段（几何校正 / 光照归一 / 去网纹 / 去噪 / 复原 / 二值化）
把官方测试图跑一遍，**每个阶段另存一张 PNG**，并打印两样东西：

1. GUI 日志面板里会出现的那一行：``[阶段] 决策（耗时 ms）``；
2. 这一步相对上一步的变化量（平均绝对差）；"完全相同"表示画面没变。

用法（项目根目录）::

    .venv\\Scripts\\python.exe tools\\demo_gui_parity.py

产物：
    data/results/parity/F01/…png     逐阶段输出（对应 GUI 里点该阶段看到的图）
    data/results/parity/对照_F01.png  三列总览（一屏看清每步结果）
    data/results/parity/对照清单.txt  每步日志，可与 GUI 日志逐行比对
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from docscan.core import metrics  # noqa: E402
from docscan.core.types import StageResult  # noqa: E402
from docscan.io.loader import load_image  # noqa: E402
from docscan.pipeline.runner import Runner  # noqa: E402
from docscan.pipeline.stages import build_default_stages  # noqa: E402

RAW = REPO / "data" / "raw"
OUTDIR = REPO / "data" / "results" / "parity"

SCENES: dict[str, dict] = {
    "F01": {
        "img": "moire_F01_deg.png",
        "gt": "moire_F01_gt.png",
        "title": "F01 水平周期网纹 32px/90°（要求④）",
        "enable": {"illumination": True, "freq": True},
        "params": {"freq": {"kind": "butterworth"}},
        "metric": ("moire", 32, 90.0),
    },
    "F02": {
        "img": "moire_F02_deg.png",
        "gt": "moire_F02_gt.png",
        "title": "F02 斜向周期网纹 24px/35°（要求④）",
        "enable": {"illumination": True, "freq": True},
        "params": {"freq": {"kind": "butterworth"}},
        "metric": ("moire", 24, 35.0),
    },
    "F03": {
        "img": "motion_F03_deg.png",
        "gt": "motion_F03_gt.png",
        "title": "F03 运动模糊 15px/18°（要求⑤）",
        "enable": {"illumination": True, "denoise": True, "restore": True},
        "params": {
            "denoise": {"method": "bilateral", "sigma_color": 0.05},
            "restore": {
                "psf_type": "motion",
                "psf_mode": "manual",
                "length": 15.0,
                "angle_deg": 18.0,
                "filter": "wiener",
                "K": 0.01,
            },
        },
        "metric": ("blur", 0, 0.0),
    },
    "F04": {
        "img": "defocus_F04_deg.png",
        "gt": "defocus_F04_gt.png",
        "title": "F04 散焦 半径4px（要求⑤）",
        "enable": {"illumination": True, "denoise": True, "restore": True},
        "params": {
            "denoise": {"method": "bilateral", "sigma_color": 0.05},
            "restore": {
                "psf_type": "defocus",
                "psf_mode": "manual",
                "defocus_radius": 4,
                "filter": "wiener",
                "K": 0.03,
            },
        },
        "metric": ("blur", 0, 0.0),
    },
}

CROP = (slice(380, 620), slice(380, 760))  # 统一取正文一块，便于看清笔画


def to_gray01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return np.clip(arr, 0, 1)


def to_u8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr
    return np.rint(np.clip(arr, 0, 1) * 255).astype(np.uint8)


def compare_with_source(source: np.ndarray, final: np.ndarray) -> tuple[float, float]:
    """与 GUI 指标面板同口径：结果 vs 原图。"""
    ref, test = np.asarray(source), np.asarray(final)
    if ref.shape[:2] != test.shape[:2]:
        ref = cv2.resize(ref, (test.shape[1], test.shape[0]), interpolation=cv2.INTER_AREA)
    return float(metrics.psnr(ref, test)), float(metrics.ssim(ref, test))


def _delta(prev: np.ndarray, cur: np.ndarray) -> str:
    """比较两幅图：先统一到灰度，避免"彩色→灰度"被误判成尺寸变化。"""
    a = np.rint(to_gray01(prev) * 255).astype(np.uint8)
    b = np.rint(to_gray01(cur) * 255).astype(np.uint8)
    if a.shape != b.shape:
        return "尺寸变化"
    if np.array_equal(a, b):
        return "与上一步完全相同"
    d = float(np.abs(b.astype(np.int16) - a.astype(np.int16)).mean())
    return f"较上一步平均变化 {d:.1f}/255"


def stage_metric(key: str, img: np.ndarray) -> str:
    """一步一个可量化的判据——比肉眼看截图可靠。

    网纹场景：在**真值周期/方向对应的那条谱线**上取幅值占比（越小越干净）。
              F01 真值 32px/90° → 谱线 (0, ±53)；F02 真值 24px/35° → (±41, ±41)。
    模糊场景：拉普拉斯响应方差（越大越锐，笔画边缘越清楚）。
    """
    kind, period, angle = SCENES[key]["metric"]
    g = to_gray01(img)
    if kind == "moire":
        h, w = g.shape
        theta = np.radians(angle)
        u0, v0 = w / period * np.cos(theta), h / period * np.sin(theta)
        amp = np.abs(np.fft.fftshift(np.fft.fft2(g)))
        cy, cx = h // 2, w // 2
        energy = 0.0
        for su, sv in ((1, 1), (-1, -1)):
            u, v = int(round(cx + su * u0)), int(round(cy + sv * v0))
            energy += float(amp[v, u])
        return f"谱线占比 {energy / amp.sum() * 100:.2f}%"
    # 清晰度直接调用项目自带的 metrics.sharpness；它返回 0~1 灰度尺度下的方差
    # （模糊图约 0.003），乘 1e4 只为显示好看，比例关系不变。
    u8 = np.rint(np.clip(g, 0, 1) * 255).astype(np.uint8)
    return f"清晰度 {metrics.sharpness(u8) * 1e4:.1f}"


def run_scene(key: str) -> tuple[list[tuple[str, np.ndarray]], list[str]]:
    cfg = SCENES[key]
    stages = build_default_stages()
    for st in stages:
        if st.name in cfg["enable"]:
            st.enabled = True
        st.params.update(cfg["params"].get(st.name, {}))

    src = load_image(RAW / cfg["img"])
    runner = Runner(stages)
    shot: list[tuple[str, np.ndarray]] = [("0_原图", np.asarray(src))]
    body: list[str] = []

    def on_stage(name: str, sr: StageResult) -> None:
        tag = _delta(shot[-1][1], sr.image)
        mark = stage_metric(key, sr.image)
        shot.append((f"{len(shot)}_{name}", np.asarray(sr.image)))
        body.append(
            f"    [{name}] {sr.notes}（{sr.elapsed_ms:.0f} ms）  ← {tag}；{mark}"
        )

    # progress_cb 必须传：每个阶段那句话正是要和 GUI 日志面板比对的东西
    res = runner.run(src, progress_cb=on_stage)

    psnr, ssim = compare_with_source(src, res.final)
    gt = load_image(RAW / cfg["gt"])
    gray_last = res.final
    for name in reversed(res.order):
        if name != "binarize":
            gray_last = res.stage_outputs[name].image
            break

    lines = [f"== {cfg['title']} ==", *body]
    lines.append(f"    处理完成，总耗时 {res.total_ms:.0f} ms")
    lines.append(f"    界面指标（二值输出 vs 原图）：PSNR {psnr:.2f} dB | SSIM {ssim:.4f}")
    lines.append(
        f"    质量·灰度档（vs 干净参考）：SSIM {metrics.ssim(to_gray01(gt), gray_last):.4f}"
        f"（不处理 {metrics.ssim(to_gray01(gt), to_gray01(src)):.4f}）← 答辩念这个"
    )
    lines.append(
        f"    质量·二值档（vs 干净参考）：SSIM {metrics.ssim(to_gray01(gt), res.final):.4f}"
        "（二值化会把它抬高，不念）"
    )
    for w in res.warnings:
        lines.append(f"    [警告] {w}")
    lines.append("")

    folder = OUTDIR / key
    folder.mkdir(parents=True, exist_ok=True)
    for name, img in shot:
        ok, buf = cv2.imencode(".png", to_u8(img))
        if ok:
            buf.tofile(str(folder / f"{name}.png"))
    return shot, lines


def sheet_for(key: str, shots: list[tuple[str, np.ndarray]]) -> Path:
    """一屏总览：每场景 2 行 3 列，格子够大能看清笔画。"""
    cell_w, cell_h, pad, label_h = 480, 300, 10, 24
    cols = 3
    rows = (len(shots) + cols - 1) // cols
    sheet = np.full(
        (rows * (cell_h + label_h + pad) + pad, cols * (cell_w + pad) + pad, 3), 255, np.uint8
    )
    for i, (name, img) in enumerate(shots):
        r, c = divmod(i, cols)
        tile = cv2.cvtColor(
            cv2.resize(
                to_u8(to_gray01(img)[CROP]), (cell_w, cell_h), interpolation=cv2.INTER_NEAREST
            ),
            cv2.COLOR_GRAY2BGR,
        )
        y, x = pad + r * (cell_h + label_h + pad), pad + c * (cell_w + pad)
        sheet[y + label_h:y + label_h + cell_h, x:x + cell_w] = tile
        cv2.putText(
            sheet, f"{key} · {name.split('_', 1)[1]}", (x + 2, y + 17),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA,
        )
        cv2.rectangle(
            sheet, (x, y + label_h), (x + cell_w, y + label_h + cell_h), (170, 170, 170), 1
        )
    path = OUTDIR / f"对照_{key}.png"
    ok, buf = cv2.imencode(".png", sheet)
    if ok:
        buf.tofile(str(path))
    return path


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    all_lines: list[str] = []
    outs: list[Path] = []
    for key in SCENES:
        print(f"跑 {key} …", flush=True)
        shots, lines = run_scene(key)
        print("\n".join(lines), flush=True)
        all_lines.extend(lines)
        outs.append(sheet_for(key, shots))

    (OUTDIR / "对照清单.txt").write_text("\n".join(all_lines), encoding="utf-8")
    print(f"逐阶段图目录：{OUTDIR}")
    for p in outs:
        print(f"总览：{p}")
    print(f"日志清单：{OUTDIR / '对照清单.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
