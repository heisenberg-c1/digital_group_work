"""真实测试图上的参数敏感性检查（不是参数扫描，是"结论在真图上还成不成立"）。

合成场景负责扫参数（能造出 λ=20/24/28/32…、K 从 1e-5 到 1 的一整轴），
本模块只在**官方四张图**上抽几个点，回答一个问题：
    "合成图上定下来的结论（K≈0.03、半径 4 左右），换到真图还成不成立？"

产物：``real_param_check.csv``（界面「实验结果」里可直接看）

用法::

    .venv-gui\\Scripts\\python.exe -m docscan.experiments.exp_real_param --out data/results
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from docscan.core import freq, metrics, restore
from docscan.io.loader import load_image
from docscan.experiments.utils import write_csv

log = logging.getLogger("docscan.experiments")

RAW = Path(__file__).resolve().parents[3] / "data" / "raw"

K_GRID = (0.005, 0.01, 0.03, 0.1, 0.3)
RADIUS_GRID = (2, 4, 8, 12)


def _g01(img) -> np.ndarray:
    arr = np.asarray(img)
    arr = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr, 0, 1)
    return arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)


def run(*, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[tuple] = []

    # ⑤ 模糊图：只动 K，PSF 用官方真值参数
    for scene, img_name, gt_name, psf_type, args in (
        ("F03 运动模糊", "motion_F03_deg.png", "motion_F03_gt.png", "motion", (15, 18.0)),
        ("F04 散焦", "defocus_F04_deg.png", "defocus_F04_gt.png", "defocus", (4, 0.0)),
    ):
        deg, gt = load_image(RAW / img_name), load_image(RAW / gt_name)
        g, ref = _g01(deg), _g01(gt)
        base = metrics.ssim(ref, g)
        psf = (
            restore.motion_psf(max(31, args[0] * 2 | 1), args[0], args[1])
            if psf_type == "motion"
            else restore.disk_psf(max(31, args[0] * 4 | 1), args[0])
        )
        for k in K_GRID:
            s = metrics.ssim(ref, restore.wiener(g, psf, K=k))
            rows.append(("复原 K", scene, "K", f"{k:g}", f"{s:.4f}", f"{base:.4f}"))
            log.info("%s K=%g → SSIM %.4f", scene, k, s)

    # ④ 网纹图：只动陷波半径，其余用自动找峰的结果
    for scene, img_name, gt_name in (
        ("F01 水平网纹", "moire_F01_deg.png", "moire_F01_gt.png"),
        ("F02 斜向网纹", "moire_F02_deg.png", "moire_F02_gt.png"),
    ):
        deg, gt = load_image(RAW / img_name), load_image(RAW / gt_name)
        g, ref = _g01(deg), _g01(gt)
        base = metrics.ssim(ref, g)
        peaks = freq.find_periodic_peaks(
            freq.magnitude_spectrum(deg), top_n=4, max_period_px=64.0, pair_only=True
        )
        for r in RADIUS_GRID:
            s = metrics.ssim(ref, freq.notch_filter(g, peaks, kind="butterworth", radius=r, order=4))
            rows.append(("去网纹半径", scene, "radius", f"{r}", f"{s:.4f}", f"{base:.4f}"))
            log.info("%s radius=%d → SSIM %.4f", scene, r, s)

    csv_path = out_dir / "real_param_check.csv"
    write_csv(
        csv_path,
        ("检查项", "场景", "参数", "取值", "处理后 SSIM", "不处理 SSIM"),
        rows,
    )
    log.info("已写出 %s", csv_path)
    return csv_path


def main(argv: list[str] | None = None) -> int:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="官方真实图上的参数敏感性检查")
    parser.add_argument("--out", default="data/results", help="输出目录")
    args = parser.parse_args(argv)
    run(out_dir=Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
