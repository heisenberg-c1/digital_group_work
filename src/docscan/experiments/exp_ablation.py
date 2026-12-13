"""实验⑦b 逐阶段消融：每一步到底贡献了多少。

对应课程要求⑦，也是整份报告里**唯一能把各阶段归因**的表。

设计
----
对六类场景，沿处理链**逐个累加**阶段，每次只多开一个，测同一组指标：

=================  ====================================================
步骤               说明
=================  ====================================================
原图直读           完全不处理，OCR 直接读灰度图（不给二值化）
仅二值化           基线：只做二值化，其余关闭
+光照归一          再加 remove_shading
+白平衡            再加 white_patch
+空间域            再加 CLAHE
+频域              再加自动陷波
+复原              再加维纳滤波（按场景选 PSF）
=================  ====================================================

指标：SSIM / PSNR（对干净真值）、CER（对真值文本）。
表中同时给出**相对上一步的增量**——增量才是「这一环的边际贡献」，
直接看累计值会被前级的效果掩盖。

两条硬约束（针对历史缺陷）：
1. ``Runner`` 会吞掉阶段异常（``warnings`` 里留一条就继续跑）。实验代码不能
   容忍这种静默降级，故每次运行后检查 ``warnings``，非空即抛错。
2. 场景未知时直接报错，绝不回退成 ``normal``。

产物：ablation.csv + ablation.png
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from docscan.core import metrics
from docscan.experiments import synth, utils
from docscan.experiments.utils import setup_matplotlib_cjk
from docscan.pipeline.runner import Runner
from docscan.pipeline.stages import build_default_stages

log = logging.getLogger("docscan.experiments")

SCENES = ("normal", "shadow", "moire", "halftone", "motion", "defocus", "cast")

# (步骤名, 该步骤是否含二值化, 需要启用的阶段集合)
# 顺序与 build_default_stages 一致：光照 → 白平衡 → 增强 → 频域 → 复原 → 二值化
STEPS: list[tuple[str, bool, tuple[str, ...]]] = [
    ("原图直读", False, ()),
    ("仅二值化", True, ()),
    ("+光照归一", True, ("illumination",)),
    ("+白平衡", True, ("illumination", "white_balance")),
    ("+空间域", True, ("illumination", "white_balance", "enhance")),
    ("+频域", True, ("illumination", "white_balance", "enhance", "freq")),
    ("+复原", True, ("illumination", "white_balance", "enhance", "freq", "restore")),
    # 对照步：同样的链，但最后不二值化。用来单独回答「二值化对 OCR 是帮还是害」
    # ——若灰度直读的 CER 更低，说明二值化只在视觉呈现上必要，对识别反而有害。
    ("复原后不二值化(对照)", False,
     ("illumination", "white_balance", "enhance", "freq", "restore")),
]

# 复原阶段的场景化参数（PSF 类型必须与退化类型一致，否则复原会输给不处理）
#
# 参数名必须与 pipeline.stages.RESTORE_SPEC 一致（psf_mode / defocus_radius），
# 旧名 use_estimation / disk_radius 在新架构里已无对应键，会被静默忽略并回落到
# 默认值（psf_mode="est" 倒谱估计），表现为"参数看起来设了、其实没生效"。
RESTORE_PARAMS = {
    "motion": {
        "psf_mode": "manual", "psf_type": "motion",
        "length": 11, "angle_deg": 0.0, "K": 0.01,
    },
    "defocus": {
        "psf_mode": "manual", "psf_type": "defocus",
        "defocus_radius": 5, "K": 0.03,
    },
}

# 只有这两类场景真的存在模糊退化。对其他场景（清晰页、阴影、网纹、偏色）
# 强行做反卷积，等于用错误的 PSF 去还原一张本来没模糊的图，只会把图像弄坏
# ——实测 normal 场景 CER 会从 0.0000 涨到 0.2613。消融要测的是"该阶段的
# 边际贡献"，不是"错误启用该阶段的代价"，故这些场景不启用复原。
RESTORE_SCENES = ("motion", "defocus")


def _gray_u8(img: np.ndarray) -> np.ndarray:
    arr = img if img.dtype == np.uint8 else np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8)
    return arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)


def _make_stages(enable: tuple[str, ...], binarize_on: bool, scene: str):
    stages = build_default_stages()
    keep = set(enable) | ({"binarize"} if binarize_on else set())
    if "restore" in keep and scene not in RESTORE_SCENES:
        keep.discard("restore")  # 无模糊退化的场景不做反卷积
    for st in stages:
        st.enabled = st.name in keep
        if st.name == "restore":
            for key, val in RESTORE_PARAMS.get(scene, {}).items():
                st.params[key] = val
    return stages


def run(*, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    page, gt_text = utils.render_text_page(width=900, height=1200, font_px=36)
    gray_page = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    recognizer = utils.TextRecognizer()
    if not recognizer.uses_ocr:
        raise RuntimeError(
            "本实验以 CER 为核心指标，必须安装 RapidOCR（uv pip install -e '.[ocr]'）"
        )

    rows: list[dict] = []
    for scene in SCENES:
        source = page if scene == "cast" else gray_page
        if scene == "normal":
            degraded, gt = source.astype(np.float32) / 255.0, source
        else:
            degraded, gt = synth.synthesize(source, scene)
        gt_gray = _gray_u8(gt)

        prev_ssim: float | None = None
        prev_cer: float | None = None
        for idx, (step, bin_on, enable) in enumerate(STEPS):
            stages = _make_stages(enable, bin_on, scene)
            # 该场景没有模糊退化时，复原阶段实为关闭，此步与上一步等价
            label = step
            if "restore" in enable and scene not in RESTORE_SCENES:
                if step.startswith("复原后不二值化"):
                    # 这一步即便没有复原也**有数据**（它就是"不二值化"对照），
                    # 标成"(不适用)"会让读者以为这一格没跑，掩盖掉"二值化害了 OCR"
                    # 这条最关键的结论，故单独改名而不是打不适用标记。
                    label = "不二值化(对照)"
                else:
                    label = f"{step}(不适用)"
            result = Runner(stages).run(degraded)
            if result.warnings:  # 实验代码不接受静默降级
                raise RuntimeError(
                    f"场景 {scene} 步骤 {step} 出现阶段异常：{result.warnings}"
                )

            out_gray = _gray_u8(result.final)
            ssim = metrics.ssim(gt_gray, out_gray)
            psnr = min(metrics.psnr(gt_gray, out_gray), 99.0)
            cer = metrics.cer(gt_text, recognizer.text(out_gray) or "")

            rows.append(
                {
                    "scene": scene,
                    "step": label,
                    "step_index": idx,
                    "ssim": round(ssim, 4),
                    "psnr": round(psnr, 2),
                    "cer": round(cer, 4),
                    "d_ssim": round(ssim - prev_ssim, 4) if prev_ssim is not None else "",
                    "d_cer": round(prev_cer - cer, 4) if prev_cer is not None else "",
                }
            )
            prev_ssim, prev_cer = ssim, cer

        line = "  ".join(f"{r['step']}:{r['cer']:.4f}" for r in rows if r["scene"] == scene)
        log.info("%-8s CER  %s", scene, line)

    csv_path = out_dir / "ablation.csv"
    header = ["scene", "step", "step_index", "ssim", "psnr", "cer", "d_ssim", "d_cer"]
    lines = [",".join(header)] + [
        ",".join(str(r[k]) for k in header) for r in rows
    ]
    csv_path.write_text("\n".join(lines), encoding="utf-8")
    _figure(rows, out_dir / "ablation.png")
    log.info("已写出 %s", csv_path)
    return csv_path


def _figure(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    setup_matplotlib_cjk()
    import matplotlib.pyplot as plt

    steps = [s[0] for s in STEPS]
    fig, axes = plt.subplots(1, 3, figsize=(21.5, 5.8), dpi=130)
    fig.subplots_adjust(wspace=0.42)

    def grid(key: str) -> np.ndarray:
        mat = np.full((len(SCENES), len(steps)), np.nan)
        for r in rows:
            mat[SCENES.index(r["scene"]), r["step_index"]] = r[key]
        return mat

    for ax, key, title, lower_better in (
        (axes[0], "cer", "CER（越小越好）", True),
        (axes[1], "ssim", "SSIM（越大越好）", False),
    ):
        mat = grid(key)
        im = ax.imshow(mat, cmap="RdYlGn_r" if lower_better else "RdYlGn", aspect="auto")
        ax.set_xticks(range(len(steps)), steps, rotation=32, ha="right", fontsize=8)
        ax.set_yticks(range(len(SCENES)), SCENES, fontsize=9)
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)  # 场景顺序一致，只在最左标一次
        for i in range(len(SCENES)):
            for j in range(len(steps)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=7)
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)

    # 边际贡献：ΔCER 相对上一步（正=改善）
    ax = axes[2]
    mat = np.full((len(SCENES), len(steps) - 1), np.nan)
    for r in rows:
        if r["d_cer"] != "":
            mat[SCENES.index(r["scene"]), r["step_index"] - 1] = r["d_cer"]
    vmax = float(np.nanmax(np.abs(mat))) if np.isfinite(mat).any() else 1.0
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(steps) - 1), [f"→{s}" for s in steps[1:]], rotation=32,
                  ha="right", fontsize=8)
    ax.set_yticks(range(len(SCENES)), SCENES, fontsize=9)
    ax.tick_params(labelleft=False)  # 场景顺序与左图一致，不重复标签
    for i in range(len(SCENES)):
        for j in range(len(steps) - 1):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=7)
    ax.set_title("边际贡献 ΔCER（绿=改善，红=变差）", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)

    fig.suptitle("要求⑦ 逐阶段消融：每一步的边际贡献", fontsize=13)
    fig.subplots_adjust(left=0.055, right=0.965, top=0.86, bottom=0.20, wspace=0.30)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="逐阶段消融实验")
    parser.add_argument("--out", default="data/results", help="输出目录")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(out_dir=Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
