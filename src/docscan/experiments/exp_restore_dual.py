"""实验⑤b 复原参数 K 的双指标扫描：单阶段 CER 会触底，SSIM 才能分辨。

要求⑤/⑦的追问是「维纳滤波 K 该取多少」。本实验给出的结论分两层：

1. **单阶段层面**：CER 在 K∈[0.001, 0.03] 上恒为 0.0090、K=0.1 时 0.0180、
   K=0.3 时 0.0000——这些差值只相当于 1~2 个字符，属于噪声量级，
   不足以据此选参数；能分辨趋势的只有 SSIM（0.294 → 0.899）。
2. **端到端层面**：把复原接进完整链后 CER 才有分辨率。9 阶段架构（复原前挂
   双边去噪）在 defocus 场景、K 取默认 0.01 时实测 CER=0.0541，原值见
   ``e2e_summary.csv`` 的 defocus 行；同一位置在 8 阶段旧架构上是 0.0450
   ——两者口径不同，**不可混引**。链末的二值化会把微小的灰度差异放大成
   识别结果差异，这是 CER 分辨率更高的原因。

因此 K 的取值必须在完整链上定：单阶段扫描只用于观察趋势（SSIM 能分辨、
CER 不能），最终值以端到端 CER 为准。**参数不能停在单阶段。**

产物：restore_dual.csv + restore_dual.png
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from docscan.core import metrics, restore
from docscan.experiments import synth, utils
from docscan.experiments.utils import setup_matplotlib_cjk

log = logging.getLogger("docscan.experiments")

KS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)

def run(*, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    page, gt_text = utils.render_text_page(width=900, height=1200, font_px=36)
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    recognizer = utils.TextRecognizer()
    if not recognizer.uses_ocr:
        raise RuntimeError(
            "本实验以 CER 为判据之一，必须安装 RapidOCR（uv pip install -e '.[ocr]'）"
        )

    degraded, gt = synth.synthesize(gray, "defocus", radius=5)
    psf = restore.disk_psf(31, 5)

    rows: list[dict] = []
    base_u8 = np.rint(np.clip(degraded, 0, 1) * 255).astype(np.uint8)
    base_cer = metrics.cer(gt_text, recognizer.text(base_u8) or "")
    base_ssim = metrics.ssim(gt, degraded)
    log.info("不处理: SSIM=%.4f CER=%.4f", base_ssim, base_cer)

    # K→0 的极限就是逆滤波：作为「完全不正则化会怎样」的对照锚点。
    # 它不是额外实验，而是同一条 K 轴的端点，必须和 Wiener 放在同一张表里。
    variants: list[tuple[str, float | None]] = [(f"{k:g}", k) for k in KS]
    variants.append(("逆滤波(K→0)", None))

    for label, k in variants:
        out = (
            restore.inverse_filter(degraded, psf)
            if k is None
            else restore.wiener(degraded, psf, K=k)
        )
        out_u8 = np.rint(np.clip(out, 0, 1) * 255).astype(np.uint8)
        rows.append(
            {
                "K": k if k is not None else float("nan"),
                "label": label,
                "ssim": metrics.ssim(gt, out),
                "cer": metrics.cer(gt_text, recognizer.text(out_u8) or ""),
            }
        )
        log.info("%-12s SSIM=%.4f CER=%.4f", label, rows[-1]["ssim"], rows[-1]["cer"])

    for r in rows:
        r["ssim_gain"] = r["ssim"] - base_ssim
        r["cer_gain"] = base_cer - r["cer"]

    csv_path = out_dir / "restore_dual.csv"
    lines = ["K,ssim,cer,ssim_gain_vs_none,cer_gain_vs_none"] + [
        f"{r['label']},{r['ssim']:.4f},{r['cer']:.4f},"
        f"{r['ssim_gain']:+.4f},{r['cer_gain']:+.4f}"
        for r in rows
    ]
    csv_path.write_text("\n".join(lines), encoding="utf-8")
    sweep = [r for r in rows if np.isfinite(r["K"])]
    _figure(sweep, base_ssim, base_cer, out_dir / "restore_dual.png")

    best_ssim = max(sweep, key=lambda r: r["ssim"])
    best_cer = min(sweep, key=lambda r: r["cer"])
    inv = next(r for r in rows if not np.isfinite(r["K"]))
    log.info(
        "SSIM 最优 K=%g（SSIM=%.4f, 此时 CER=%.4f）",
        best_ssim["K"], best_ssim["ssim"], best_ssim["cer"],
    )
    log.info(
        "CER  最优 K=%g（CER=%.4f, 此时 SSIM=%.4f）",
        best_cer["K"], best_cer["cer"], best_cer["ssim"],
    )
    log.info("对照：逆滤波 SSIM=%.4f（不处理为 %.4f）", inv["ssim"], base_ssim)
    return csv_path


def _figure(rows: list[dict], base_ssim: float, base_cer: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    setup_matplotlib_cjk()
    import matplotlib.pyplot as plt

    ks = [r["K"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(7.6, 4.8), dpi=140)
    ax1.set_xscale("log")
    ax1.plot(ks, [r["ssim"] for r in rows], "o-", color="#2563eb", label="SSIM（越大越好）")
    ax1.axhline(base_ssim, color="#2563eb", ls=":", lw=1.0)
    ax1.set_xlabel("维纳正则化参数 K（对数轴）")
    ax1.set_ylabel("SSIM", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")

    ax2 = ax1.twinx()
    ax2.plot(ks, [r["cer"] for r in rows], "s--", color="#c0392b", label="CER（越小越好）")
    ax2.axhline(base_cer, color="#c0392b", ls=":", lw=1.0)
    ax2.set_ylabel("CER", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")

    for ax, color, key, tag in (
        (ax1, "#2563eb", "ssim", "SSIM 最优 K"),
        (ax2, "#c0392b", "cer", "CER 最低 K（噪声级）"),
    ):
        best = (max if key == "ssim" else min)(rows, key=lambda r: r[key])
        ax.plot([best["K"]], [best[key]], "*", ms=16, color=color)
        ax.annotate(
            f"{tag}={best['K']:g}" if key == "ssim" else tag,
            xy=(best["K"], best[key]), xytext=(8, 10), textcoords="offset points",
            fontsize=9, color=color,
        )

    ax1.set_title(
        "散焦复原 K 扫描：单阶段 CER 已触底（差值仅 1~2 字符），SSIM 才能分辨",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="复原参数的双指标冲突实验")
    parser.add_argument("--out", default="data/results", help="输出目录")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(out_dir=Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
