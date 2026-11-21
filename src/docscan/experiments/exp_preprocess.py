"""实验⑥ 彩色校正 / 二值化 / 锐化：三个方法族的对照。

对应课程要求⑥。三个子实验各自独立变量：

======  ==================  =========================================
子实验  自变量              判据
======  ==================  =========================================
⑥a     白平衡算法          色度差 ΔC（Lab 的 a,b 平面距离）、通道均值比
⑥b     二值化阈值法        F1（对干净真值的墨迹像素）、CER
⑥c     USM 锐化强度        梯度增益、振铃指标、SSIM、CER
======  ==================  =========================================

**为什么不用 CER 评价白平衡**：实测轻度偏色经灰度化+自适应阈值后 OCR 几乎
无感（端到端 cast 场景基线 CER 就是 0），用 CER 会得到假阴性。⑥a 因此改用
色度差，并在报告里注明「指标选择决定结论」。

产物：wb_compare.csv / binarize_compare.csv / sharpen_sweep.csv + preprocess.png
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import cv2
import numpy as np

from docscan.core import binarize, color, metrics, restore, sharpen
from docscan.experiments import synth, utils
from docscan.experiments.utils import setup_matplotlib_cjk

log = logging.getLogger("docscan.experiments")

USM_AMOUNTS = (0.0, 0.5, 1.0, 2.0, 3.0)


def _u8(img: np.ndarray) -> np.ndarray:
    return img if img.dtype == np.uint8 else np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8)


def _gray(img: np.ndarray) -> np.ndarray:
    return binarize.to_gray(_u8(img))


def _delta_chroma(ref: np.ndarray, test: np.ndarray) -> float:
    """CIELab 的 (a,b) 平面距离——剔除亮度，只量「颜色对不对」。"""
    a = cv2.cvtColor(_u8(ref).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    b = cv2.cvtColor(_u8(test).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    return float(np.linalg.norm(b[..., 1:] - a[..., 1:], axis=-1).mean())


def _f1(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """墨迹像素（<128）的 F1，衡量二值化有没有把笔画留住又不糊背景。"""
    pred = pred_bin < 128
    gt = gt_bin < 128
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return float(2 * prec * rec / max(prec + rec, 1e-9))


def _tenengrad(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.hypot(gx, gy).mean())


def _write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    """写 CSV。必须用 csv 模块——方法名里含逗号（如 ``Sauvola(25,k=0.2)``），
    手写 ``",".join()`` 会把一个字段拆成两列，整张表错位且不报错。
    """
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in rows:
            writer.writerow([r[k] for k in header])


def run(*, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    page, gt_text = utils.render_text_page(width=880, height=1180, font_px=36)
    clean = page.astype(np.float32) / 255.0
    gt_gray = _gray(clean)
    gt_bin = binarize.otsu(gt_gray)
    recognizer = utils.TextRecognizer()

    def cer_of(img: np.ndarray, binary: bool) -> float:
        if not recognizer.uses_ocr:
            return float("nan")
        target = _u8(img) if binary else binarize.otsu(_gray(img))
        return metrics.cer(gt_text, recognizer.text(target) or "")

    # ---------------- ⑥a 白平衡 ----------------
    cast = synth.add_color_cast(clean, gains=(1.30, 1.0, 0.72))
    wb_variants = {
        "偏色原图": cast,
        "灰世界": color.gray_world(cast, strength=1.0),
        "白块(99.5%)": color.white_patch(cast, percentile=99.5, strength=1.0),
    }
    wb_rows: list[dict] = []
    for name, img in [("干净真值", clean), *wb_variants.items()]:
        means = _u8(img).reshape(-1, 3).mean(axis=0)  # B, G, R
        wb_rows.append(
            {
                "method": name,
                "delta_c": round(_delta_chroma(clean, img), 3),
                "mean_b": round(float(means[0]), 1),
                "mean_g": round(float(means[1]), 1),
                "mean_r": round(float(means[2]), 1),
                "cer": round(cer_of(img, False), 4),
            }
        )
        log.info("⑥a %-12s ΔC=%.3f  B/G/R=%s  CER=%.4f", name,
                 wb_rows[-1]["delta_c"],
                 f"{means[0]:.0f}/{means[1]:.0f}/{means[2]:.0f}", wb_rows[-1]["cer"])

    # ---------------- ⑥b 二值化 ----------------
    shadowed = synth.add_shadow(clean, lo=0.28, angle_deg=0.0)
    sh_gray = _gray(shadowed)
    bin_variants = {
        "Otsu(全局)": binarize.otsu(sh_gray),
        "自适应均值(31,C=10)": binarize.adaptive(sh_gray, block_size=31, c=10.0, method="mean"),
        "自适应高斯(31,C=10)": binarize.adaptive(sh_gray, block_size=31, c=10.0, method="gaussian"),
        "Sauvola(25,k=0.2)": binarize.sauvola(sh_gray, window=25, k=0.2),
    }
    bin_rows: list[dict] = []
    for name, img in bin_variants.items():
        ink = float((img < 128).mean())
        bin_rows.append(
            {
                "method": name,
                "f1": round(_f1(img, gt_bin), 4),
                "ink_ratio": round(ink, 4),
                "cer": round(cer_of(img, True), 4),
            }
        )
        log.info("⑥b %-20s F1=%.4f 墨迹占比=%.3f CER=%.4f", name,
                 bin_rows[-1]["f1"], ink, bin_rows[-1]["cer"])

    # ---------------- ⑥c 锐化 ----------------
    psf = restore.disk_psf(31, 4)
    kernel = restore.freq_kernel(psf, gt_gray.shape)
    blurred = np.clip(
        np.fft.ifft2(np.fft.fft2(gt_gray.astype(np.float64) / 255.0) * kernel).real, 0, 1
    ).astype(np.float32)
    usm_rows: list[dict] = []
    for amount in USM_AMOUNTS:
        out = sharpen.unsharp_mask(blurred, radius=2.0, amount=amount) if amount > 0 else blurred
        out_gray = _gray(out)
        usm_rows.append(
            {
                "amount": amount,
                "tenengrad": round(_tenengrad(out_gray), 2),
                "ringing": round(metrics.ringing_index(out_gray, gt_gray), 4),
                "ssim": round(metrics.ssim(gt_gray, out_gray), 4),
                "cer": round(cer_of(out_gray, False), 4),
            }
        )
        log.info("⑥c amount=%.1f 梯度=%.1f 振铃=%.4f SSIM=%.4f CER=%.4f", amount,
                 usm_rows[-1]["tenengrad"], usm_rows[-1]["ringing"],
                 usm_rows[-1]["ssim"], usm_rows[-1]["cer"])

    _write_csv(out_dir / "wb_compare.csv",
               ["method", "delta_c", "mean_b", "mean_g", "mean_r", "cer"], wb_rows)
    _write_csv(out_dir / "binarize_compare.csv",
               ["method", "f1", "ink_ratio", "cer"], bin_rows)
    _write_csv(out_dir / "sharpen_sweep.csv",
               ["amount", "tenengrad", "ringing", "ssim", "cer"], usm_rows)

    _figure(wb_variants, wb_rows, bin_variants, bin_rows, blurred, usm_rows,
            out_dir / "preprocess.png")
    log.info("已写出 %s", out_dir / "preprocess.png")
    return out_dir / "wb_compare.csv"


def _figure(wb_variants, wb_rows, bin_variants, bin_rows, blurred, usm_rows, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    setup_matplotlib_cjk()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, figsize=(14.4, 10.2), dpi=130)

    # ⑥a：偏色原图 / 灰世界 / 白块
    for ax, (name, img) in zip(axes[0, :3], wb_variants.items(), strict=False):
        ax.imshow(np.clip(img[..., ::-1], 0, 1))
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    ax = axes[0, 3]
    ax.bar([r["method"] for r in wb_rows], [r["delta_c"] for r in wb_rows],
           color=["#95a5a6", "#c0392b", "#2980b9", "#27ae60"])
    ax.set_ylabel("色度差 ΔC_ab")
    ax.set_title("⑥a 白平衡：越小越接近原色", fontsize=10)
    for i, r in enumerate(wb_rows):
        ax.text(i, r["delta_c"], f"{r['delta_c']:.2f}", ha="center", va="bottom", fontsize=8)
    ax.tick_params(axis="x", labelsize=7, rotation=12)

    # ⑥b：四种二值化
    for ax, (name, img) in zip(axes[1, :], bin_variants.items(), strict=False):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        row = next(r for r in bin_rows if r["method"] == name)
        ax.set_title(f"{name}\nF1={row['f1']:.3f} CER={row['cer']:.3f}", fontsize=9)
        ax.axis("off")

    # ⑥c：锐化强度曲线
    ax = axes[2, 0]
    ax.imshow(_u8(blurred), cmap="gray", vmin=0, vmax=255)
    ax.set_title("散焦输入", fontsize=10)
    ax.axis("off")
    ax = axes[2, 1]
    amounts = [r["amount"] for r in usm_rows]
    ax.plot(amounts, [r["tenengrad"] for r in usm_rows], "o-", color="#2980b9")
    ax.set_xlabel("USM amount")
    ax.set_ylabel("梯度（锐度）", color="#2980b9")
    ax.set_title("⑥c 锐化：梯度涨、SSIM 未必", fontsize=10)
    ax2 = ax.twinx()
    ax2.plot(amounts, [r["ssim"] for r in usm_rows], "s--", color="#27ae60")
    ax2.set_ylabel("SSIM", color="#27ae60")
    ax = axes[2, 2]
    ax.plot(amounts, [r["ringing"] for r in usm_rows], "o-", color="#c0392b")
    ax.set_xlabel("USM amount")
    ax.set_ylabel("振铃指标")
    ax.set_title("过冲随强度上升", fontsize=10)
    ax = axes[2, 3]
    ax.plot(amounts, [r["cer"] for r in usm_rows], "o-", color="#8e44ad")
    ax.set_xlabel("USM amount")
    ax.set_ylabel("CER（越小越好）")
    ax.set_title("OCR 对锐化的响应", fontsize=10)

    fig.suptitle("要求⑥ 彩色校正 / 二值化 / 锐化", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="彩色校正/二值化/锐化对照实验")
    parser.add_argument("--out", default="data/results", help="输出目录")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(out_dir=Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
