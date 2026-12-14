"""F05–F08 的去噪／压缩／组合场景对照实验：每张图只比"该比的那几种做法"。

这批图的退化类型不同，所以**不是**每张都跑同一条链：

* F05 高斯噪声 → 中值 vs 双边（比谁保边）；
* F06 椒盐噪声 → 中值 3×3 vs 5×5 vs 双边（比谁能打掉孤立点又不糊字）；
* F07 JPEG 块效应 → 双边 vs 双边+锐化 vs 频域陷波（验证"块效应不是全局正弦，挖不掉"）；
* F08 阴影+运动模糊+噪声 → 比**顺序**（先复原后去噪 vs 先去噪后复原）。

四张图共用同一张干净参考 ``参考真值/dense_clean.png``（与 data/raw 里的 *_gt 逐位相同），
所以能给出"与干净图的 SSIM"这个真正的质量指标，而不只是与原图的相似度。

产物：``noise_combo.csv``（界面「实验结果」里可直接看）
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from docscan.core import binarize, freq, metrics, restore
from docscan.core.types import to_uint8
from docscan.io.loader import load_image
from docscan.pipeline.runner import Runner
from docscan.pipeline.stages import build_default_stages
from docscan.experiments.utils import write_csv

log = logging.getLogger("docscan.experiments")

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
OFFICIAL = Path(r"E:\补充测试图_统一正文")
CLEAN = OFFICIAL / "参考真值" / "dense_clean.png"


def _g01(img) -> np.ndarray:
    arr = np.asarray(img)
    arr = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr, 0, 1)
    return arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)


def _gray_last(res) -> np.ndarray:
    """二值化前的灰度结果（二值化会把边缘方差放大一个数量级）。"""
    last = res.final
    for name in reversed(res.order):
        if name != "binarize":
            last = res.stage_outputs[name].image
            break
    return _g01(last)


def _run(img, enable: dict, params: dict | None = None):
    """只跑 enable 里点名的阶段。

    注意：``build_default_stages`` 里 warp / illumination / binarize 默认是**开着**的。
    早期这里只把不在 enable 里的阶段"保持原样"，结果「不处理」那一行实际跑了光照归一
    （F08 上差 0.04），基线就错了。所以先全关，再按需打开。
    """
    stages = build_default_stages()
    for st in stages:
        st.enabled = False
        if st.name in enable:
            st.enabled = True
        if params and st.name in params:
            st.params.update(params[st.name])
    return Runner(stages).run(img)


def _row(scene: str, how: str, out: np.ndarray, clean: np.ndarray, base: float) -> tuple:
    q = metrics.ssim(clean, out)
    sharp = metrics.sharpness(out) * 1e4
    return (scene, how, f"{q:.4f}", f"{base:.4f}", f"{q - base:+.4f}", f"{sharp:.1f}")


def run(*, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not CLEAN.exists():
        raise FileNotFoundError(f"缺少干净参考：{CLEAN}")
    clean = _g01(load_image(CLEAN))
    rows: list[tuple] = []
    shots: dict[str, list[tuple[str, np.ndarray]]] = {}

    def load(name: str):
        p = OFFICIAL / "04_网纹模糊与噪声" / name
        return load_image(p)

    # ---- F05 高斯噪声：中值 vs 双边 ----
    f05 = load("F05_高斯噪声_标准差12.png")
    base = metrics.ssim(clean, _g01(_run(f05, {}).final))
    rows.append(("F05 高斯噪声 σ=12", "不处理", f"{base:.4f}", f"{base:.4f}", "+0.0000",
                 f"{metrics.sharpness(_g01(f05)) * 1e4:.1f}"))
    shots["F05"] = [("原图", np.asarray(f05))]
    for how, params in (
        ("中值 3×3", {"denoise": {"method": "median", "ksize": 3}}),
        ("双边 σc=0.05", {"denoise": {"method": "bilateral", "sigma_color": 0.05}}),
        ("双边 σc=0.15（偏强）", {"denoise": {"method": "bilateral", "sigma_color": 0.15}}),
    ):
        out = _gray_last(_run(f05, {"denoise"}, params))
        rows.append(_row("F05 高斯噪声 σ=12", how, out, clean, base))
        shots["F05"].append((how, np.asarray(to_uint8(out))))
        log.info("F05 %s → SSIM %.4f", how, metrics.ssim(clean, out))

    # ---- F06 椒盐：中值窗口 vs 双边 ----
    f06 = load("F06_椒盐噪声_百分之二.png")
    base = metrics.ssim(clean, _g01(_run(f06, {}).final))
    rows.append(("F06 椒盐 2%", "不处理", f"{base:.4f}", f"{base:.4f}", "+0.0000",
                 f"{metrics.sharpness(_g01(f06)) * 1e4:.1f}"))
    shots["F06"] = [("原图", np.asarray(f06))]
    for how, params in (
        ("中值 3×3", {"denoise": {"method": "median", "ksize": 3}}),
        ("中值 5×5", {"denoise": {"method": "median", "ksize": 5}}),
        ("双边 σc=0.05", {"denoise": {"method": "bilateral", "sigma_color": 0.05}}),
    ):
        out = _gray_last(_run(f06, {"denoise"}, params))
        rows.append(_row("F06 椒盐 2%", how, out, clean, base))
        shots["F06"].append((how, np.asarray(to_uint8(out))))
        log.info("F06 %s → SSIM %.4f", how, metrics.ssim(clean, out))

    # ---- F07 JPEG 块效应：空域两种 + 频域陷波（反证）----
    f07 = load("F07_JPEG重压缩块效应.png")
    base = metrics.ssim(clean, _g01(_run(f07, {}).final))
    rows.append(("F07 JPEG 块效应 q=15", "不处理", f"{base:.4f}", f"{base:.4f}", "+0.0000",
                 f"{metrics.sharpness(_g01(f07)) * 1e4:.1f}"))
    shots["F07"] = [("原图", np.asarray(f07))]
    for how, enable, params in (
        ("双边 σc=0.05", {"denoise"}, {"denoise": {"method": "bilateral", "sigma_color": 0.05}}),
        ("双边 + 锐化", {"denoise", "sharpen"}, {"denoise": {"method": "bilateral", "sigma_color": 0.05},
                                               "sharpen": {"amount": 1.0}}),
    ):
        out = _gray_last(_run(f07, enable, params))
        rows.append(_row("F07 JPEG 块效应 q=15", how, out, clean, base))
        shots["F07"].append((how, np.asarray(to_uint8(out))))
        log.info("F07 %s → SSIM %.4f", how, metrics.ssim(clean, out))

    # 块效应是 8×8 的局部不连续，不是全局正弦：用频域验证它挖不掉
    g07 = _g01(f07)
    peaks = freq.find_periodic_peaks(
        freq.magnitude_spectrum(f07), top_n=4, max_period_px=16.0, pair_only=True
    )
    notched = freq.notch_filter(g07, peaks, kind="butterworth", radius=4, order=4) if peaks else g07
    rows.append(_row("F07 JPEG 块效应 q=15", f"频域陷波（检出 {len(peaks)} 点）", notched, clean, base))
    shots["F07"].append((f"频域陷波（{len(peaks)} 点）", np.asarray(to_uint8(notched))))
    log.info("F07 陷波 peaks=%s → SSIM %.4f", peaks, metrics.ssim(clean, notched))

    # ---- F08 组合场景：比顺序 ----
    f08 = load("F08_阴影运动模糊噪声叠加.png")
    base = metrics.ssim(clean, _g01(_run(f08, {}).final))
    rows.append(("F08 阴影+模糊+噪声", "不处理", f"{base:.4f}", f"{base:.4f}", "+0.0000",
                 f"{metrics.sharpness(_g01(f08)) * 1e4:.1f}"))
    shots["F08"] = [("原图", np.asarray(f08))]
    motion = {"restore": {"psf_type": "motion", "psf_mode": "manual", "length": 15.0,
                          "angle_deg": 18.0, "filter": "wiener", "K": 0.01},
              "denoise": {"method": "bilateral", "sigma_color": 0.05},
              "illumination": {"sigma": 30}}
    out = _gray_last(_run(f08, {"illumination", "denoise", "restore"}, motion))
    rows.append(_row("F08 阴影+模糊+噪声", "光照→去噪→复原（正序）", out, clean, base))
    shots["F08"].append(("光照→去噪→复原", np.asarray(to_uint8(out))))
    log.info("F08 正序 → SSIM %.4f", metrics.ssim(clean, out))

    out = _gray_last(_run(f08, {"restore"}, motion))
    rows.append(_row("F08 阴影+模糊+噪声", "只做复原（不先平背景）", out, clean, base))
    shots["F08"].append(("只复原", np.asarray(to_uint8(out))))

    # 推荐组合：去噪强度提高到 0.15，且 K 随噪声放大到 0.1（K=0.01 会把噪声放大成"鬼影"）
    good = {
        "illumination": {"sigma": 30},
        "denoise": {"method": "bilateral", "sigma_color": 0.15},
        "restore": {"psf_type": "motion", "psf_mode": "manual", "length": 15.0,
                    "angle_deg": 18.0, "filter": "wiener", "K": 0.1},
    }
    out = _gray_last(_run(f08, {"illumination", "denoise", "restore"}, good))
    rows.append(_row("F08 阴影+模糊+噪声", "光照→去噪0.15→复原 K=0.1（推荐）", out, clean, base))
    shots["F08"].append(("推荐：K=0.1", np.asarray(to_uint8(out))))
    log.info("F08 推荐组合 → SSIM %.4f", metrics.ssim(clean, out))

    out = _gray_last(_run(f08, {"denoise"}, {"denoise": {"method": "bilateral", "sigma_color": 0.15}}))
    rows.append(_row("F08 阴影+模糊+噪声", "只去噪 0.15（不复原）", out, clean, base))
    shots["F08"].append(("只去噪0.15", np.asarray(to_uint8(out))))

    # 顺序颠倒：先复原，再拿复原结果去噪（等价于复原之后才压噪声，维纳放大已发生）
    g = _g01(f08)
    psf = restore.motion_psf(31, 15, 18.0)
    restored = restore.wiener(g, psf, K=0.01)
    denoised_after = cv2.bilateralFilter(restored.astype(np.float32), 5, 0.05, 5.0)
    rows.append(_row("F08 阴影+模糊+噪声", "复原→再压噪（顺序颠倒）", denoised_after, clean, base))
    shots["F08"].append(("复原→再压噪", np.asarray(to_uint8(denoised_after))))
    log.info("F08 倒序 → SSIM %.4f", metrics.ssim(clean, denoised_after))

    csv_path = out_dir / "noise_combo.csv"
    write_csv(
        csv_path,
        ("场景", "做法", "与干净图SSIM", "不处理SSIM", "提升", "清晰度x1e4"),
        rows,
    )

    folder = out_dir / "noise_combo"
    folder.mkdir(parents=True, exist_ok=True)
    for scene, items in shots.items():
        for i, (how, img) in enumerate(items):
            safe = how.replace("×", "x").replace(" ", "_").replace("（", "(").replace("）", ")")
            ok, buf = cv2.imencode(".png", np.asarray(img))
            if ok:
                buf.tofile(str(folder / f"{scene}_{i}_{safe}.png"))
    log.info("已写出 %s", csv_path)
    return csv_path


def main(argv: list[str] | None = None) -> int:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="F05–F08 去噪/压缩/组合场景对照")
    parser.add_argument("--out", default="data/results", help="输出目录")
    args = parser.parse_args(argv)
    run(out_dir=Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
