"""实验④ 去网纹对比：理想陷波 vs Butterworth 陷波 vs 中值滤波。

对应课程要求④「频率域滤波去除**周期性网纹和摩尔纹**」——注意是两个物理量：
摩尔纹是两网格干涉出的低频条纹（4a），印刷网纹是网点栅格（4c）。两者谱结构
不同，陷波效果也不同，缺一个就答不全要求④。

结论口径（振铃不能当论据）：本项目 ``ringing_index`` 实测 0.1126 vs 0.1130，
分辨不出理想与 Butterworth 的差异，故振铃只记录、不作比较依据；判断「哪个
陷波器更好」用 SSIM 与理论峰上的能量下降 dB。

用法::

    python -m docscan.experiments.exp_notch --out data/results

产物：
    notch_compare.csv   4a 摩尔纹四方法对比
    notch_compare.png   4a 四联空域对比图
    notch_radius.csv    4b DC 屏蔽半径 × 网纹周期标定
    notch_spectrum.png  4b 频谱证据（输入谱 / 两种陷波后谱）
    notch_halftone.csv  4c 印刷网纹（网点）四方法对比

验收口径（写进 CSV 的 status 列，失败必须可见）：

* ``peak_drop_db`` 在**理论峰**上度量（由波长与角度反推），不用自动检出的峰
  ——否则命中伪峰时指标会「好看」，而条纹纹丝不动；
* ``ssim`` 必须 > 0.85 才算去纹成功；
* 检出峰与理论峰一并写入 CSV 注释行，便于人工核对。
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import cv2
import numpy as np

from docscan.core import freq, metrics
from docscan.experiments import utils
from docscan.experiments.synth import add_halftone, add_moire
from docscan.experiments.utils import setup_matplotlib_cjk

log = logging.getLogger("docscan.experiments")

WAVELENGTH = 28
ANGLE_DEG = 25.0
AMPLITUDE = 0.2
SSIM_OK = 0.85
# 印刷网点：pitch 越小频率越高，基频离 DC 越远；strength 是网点占比（墨点幅度）；
# scan_blur 模拟扫描仪光学低通——不模拟的话网点是硬二值，图会被打成近乎全黑
HALFTONE_PITCH = 6
HALFTONE_STRENGTH = 0.35
HALFTONE_SCAN_BLUR = 1.5


def _median_filter(gray: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.medianBlur(gray, ksize)


def _theoretical_peak(size: int, wavelength: int, angle_deg: float) -> tuple[int, int]:
    """由条纹波长与角度反推理论峰坐标（相对 DC 的偏移）。"""
    radius = size / float(wavelength)
    theta = math.radians(angle_deg)
    return round(radius * math.cos(theta)), round(radius * math.sin(theta))


def _run_four_methods(
    striped: np.ndarray,
    base: np.ndarray,
    peaks: list[tuple[int, int]],
    probe_peak: tuple[int, int],
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """跑四种方法（无处理 / 理想 / Butterworth / 中值）并采集指标。

    摩尔纹与印刷网纹两个小节共用本函数——它们的实验矩阵结构完全相同，
    只有输入图与探针峰不同。``probe_peak`` 是度量能量下降的那一点：摩尔纹用
    理论峰，网纹用检出基频峰（网点是多峰结构，没有单一理论峰）。
    """
    results: list[dict] = []
    outputs: dict[str, np.ndarray] = {}

    def record(name: str, out: np.ndarray, elapsed_ms: float) -> None:
        s = metrics.ssim(base, out)
        results.append(
            {
                "method": name,
                "peak_drop_db": -freq.energy_drop_db(striped, out, probe_peak),
                "ssim": s,
                "ringing": metrics.ringing_index(out, base),
                "time_ms": elapsed_ms,
                "status": "ok" if s >= SSIM_OK else "failed",
            }
        )
        outputs[name] = out

    t0 = time.perf_counter()
    record("无处理", striped, (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    out = freq.notch_filter(striped, peaks, kind="ideal", radius=4)
    record("理想陷波", out, (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    out = freq.notch_filter(striped, peaks, kind="butterworth", radius=4, order=4)
    record("Butterworth陷波(n=4)", out, (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    record("中值滤波(5x5)", _median_filter(striped), (time.perf_counter() - t0) * 1000)
    return results, outputs


def _write_compare_csv(
    path: Path, results: list[dict], comment_lines: list[str]
) -> None:
    header = "method,peak_drop_db,ssim,ringing,time_ms,status"
    lines = [header] + [
        f"{r['method']},{r['peak_drop_db']:.2f},{r['ssim']:.4f},"
        f"{r['ringing']:.4f},{r['time_ms']:.1f},{r['status']}"
        for r in results
    ]
    path.write_text("\n".join(comment_lines + lines), encoding="utf-8")


def run(*, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    page, _ = utils.render_text_page(width=1024, height=1024, font_px=36)
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)

    # 合成摩尔纹：clean 是「压暗后无条纹」的同一内容，作为严格配对的 GT
    clean = (gray.astype(np.float32) / 255.0 * 0.75).astype(np.float32)
    striped, base = add_moire(
        clean, wavelength=WAVELENGTH, angle_deg=ANGLE_DEG,
        amplitude=AMPLITUDE, return_base=True,
    )

    true_peak = _theoretical_peak(1024, WAVELENGTH, ANGLE_DEG)
    spec = freq.magnitude_spectrum(striped)
    peaks = freq.find_periodic_peaks(spec, top_n=2, pair_only=True)
    log.info("理论峰 %s，检出峰 %s", true_peak, peaks)

    detected_ok = any(
        abs(du - true_peak[0]) <= 2 and abs(dv - true_peak[1]) <= 2 for du, dv in peaks
    )
    if not detected_ok:
        log.warning("自动找峰未命中理论峰 %s（检出 %s），陷波结果不可信", true_peak, peaks)

    results, outputs = _run_four_methods(striped, base, peaks, true_peak)

    csv_path = out_dir / "notch_compare.csv"
    comment = [
        f"# wavelength={WAVELENGTH}px angle={ANGLE_DEG}deg amplitude={AMPLITUDE}",
        f"# theoretical_peak={true_peak} detected_peaks={peaks} "
        f"detected_ok={int(detected_ok)} ssim_ok_threshold={SSIM_OK}",
        "# ringing 列分辨不出理想/Butterworth 差异，仅记录，不作论据",
    ]
    _write_compare_csv(csv_path, results, comment)
    _grid(striped, outputs, base, path=out_dir / "notch_compare.png")
    _radius_sweep(clean, out_dir)
    _spectrum_panel(striped, peaks, base, out_dir)
    _halftone_section(clean, out_dir)
    log.info("已写出 %s", csv_path)
    return csv_path


def _halftone_section(clean: np.ndarray, out_dir: Path) -> Path:
    """4c 印刷网纹（网点）对比：证明「网纹 ≠ 摩尔纹」，陷波只能挖掉基频。

    网点栅格的谱是基频加一簇奇次谐波，陷波挖掉基频后谐波仍在，SSIM 的提升
    幅度明显小于摩尔纹场景。这条数据正是回答「为什么任务书要把网纹和摩尔纹
    并列提要求」的依据——两者不是同一个东西，不能说「去网纹做完了」。
    """
    striped, base = add_halftone(
        clean, pitch=HALFTONE_PITCH, angle_deg=45.0,
        strength=HALFTONE_STRENGTH, scan_blur=HALFTONE_SCAN_BLUR, return_base=True,
    )
    spec = freq.magnitude_spectrum(striped)
    peaks = freq.find_periodic_peaks(
        spec, top_n=4, max_period_px=float(HALFTONE_PITCH * 4), pair_only=True
    )
    if not peaks:
        raise RuntimeError("网纹场景未检出周期峰，实验前提不成立")
    results, outputs = _run_four_methods(striped, base, peaks, peaks[0])

    path = out_dir / "notch_halftone.csv"
    comment = [
        f"# halftone pitch={HALFTONE_PITCH}px angle=45deg strength={HALFTONE_STRENGTH}",
        f"# peaks={peaks} probe_peak={peaks[0]}（网点为多峰结构，无单一理论峰）",
        "# 谐波挖不干净 → 本表 SSIM 上限明显低于 notch_compare.csv 的摩尔纹",
    ]
    _write_compare_csv(path, results, comment)
    _grid(
        striped, outputs, base, path=out_dir / "notch_halftone.png",
        title="印刷网纹（网点）去纹方法对比", input_label="网纹输入",
    )
    _zoom_panel(striped, outputs, base, out_dir / "notch_halftone_zoom.png")
    log.info("已写出 %s", path)
    return path


def _spectrum_panel(
    striped: np.ndarray,
    peaks: list[tuple[int, int]],
    base: np.ndarray,
    out_dir: Path,
) -> Path:
    """频谱证据图：输入谱 / 理想陷波后 / Butterworth 后，三格。

    讲「频率域滤波」不给频谱图等于没讲——空域图看不出峰被挖掉了哪一点。
    这一格是本实验唯一的频域侧证据，答辩必看。
    """
    import matplotlib

    matplotlib.use("Agg")
    setup_matplotlib_cjk()
    import matplotlib.pyplot as plt

    ideal = freq.notch_filter(striped, peaks, kind="ideal", radius=4)
    butter = freq.notch_filter(striped, peaks, kind="butterworth", radius=4, order=4)
    panels = [
        ("输入谱（峰已标出）", freq.magnitude_spectrum(striped)),
        ("理想陷波后谱", freq.magnitude_spectrum(ideal)),
        ("Butterworth 陷波后谱", freq.magnitude_spectrum(butter)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4), dpi=130)
    for ax, (title, spec) in zip(np.asarray(axes).flat, panels, strict=False):
        ax.imshow(spec, cmap="magma", vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    ax0 = np.asarray(axes).flat[0]
    h, w = striped.shape[:2]
    for du, dv in peaks:
        ax0.plot(w // 2 + du, h // 2 + dv, "o", ms=9, mfc="none", mec="cyan", mew=1.4)
    fig.suptitle("陷波前后频谱对比（对数幅度谱）", fontsize=13, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out_dir / "notch_spectrum.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("已写出 %s", path)
    return path


def _radius_sweep(clean: np.ndarray, out_dir: Path) -> Path:
    """DC 屏蔽半径 × 网纹周期标定矩阵：证明半径该由周期推算，而不是拍常数。

    周期 λ 的条纹，主频落在距 DC ``N/λ`` bins 处。半径一旦吃进这个距离，
    找峰就会落到文字行的低频周期上，陷波挖错位置**且不报错**——现象是
    「指标显示能量降了上百 dB，条纹纹丝不动」。

    本矩阵是 `find_periodic_peaks` 里 ``max(6, 0.5·N/λ_max)`` 这个取法的依据：
    失效点应恰好出现在半径逼近 ``N/λ`` 的位置。

    产物：notch_radius.csv（行=周期，列=屏蔽半径，格=陷波后 SSIM）
    """
    radii = (6, 8, 10, 12, 16, 20, 25, 30)
    wavelengths = (20, 24, 28, 32, 40, 48, 56, 64, 80)
    size = 1024
    lines = ["wavelength_px,theory_bins," + ",".join(f"r{r}" for r in radii)]
    for wl in wavelengths:
        striped, base = add_moire(
            clean, wavelength=wl, angle_deg=ANGLE_DEG,
            amplitude=AMPLITUDE, return_base=True,
        )
        spec = freq.magnitude_spectrum(striped)
        cells = []
        for radius in radii:
            peaks = freq.find_periodic_peaks(spec, top_n=4, dc_radius=radius, pair_only=True)
            if not peaks:
                cells.append("nan")
                continue
            out = freq.notch_filter(striped, peaks[:2], kind="butterworth", radius=4, order=4)
            cells.append(f"{metrics.ssim(base, out):.4f}")
        lines.append(f"{wl},{size / wl:.1f}," + ",".join(cells))
    path = out_dir / "notch_radius.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    log.info("已写出 %s", path)
    return path


def _zoom_panel(
    striped: np.ndarray,
    outputs: dict[str, np.ndarray],
    base: np.ndarray,
    path: Path,
    *,
    crop: int = 180,
) -> Path:
    """局部放大对比：网点周期只有 6 像素，整图缩略进面板就看不见了。

    整图只有"灰底变灰底"，放大后才看得到「基频挖掉了、谐波还在」的残留栅格。
    答辩放这张，比放整图有说服力。
    """
    import matplotlib

    matplotlib.use("Agg")
    setup_matplotlib_cjk()
    import matplotlib.pyplot as plt

    h, w = striped.shape[:2]
    y0, x0 = max(0, h // 2 - crop // 2), max(0, w // 2 - crop // 2)
    sl = (slice(y0, y0 + crop), slice(x0, x0 + crop))

    def cut(a: np.ndarray) -> np.ndarray:
        return a[sl] if a.ndim == 2 else a[sl]

    methods = [(k, v) for k, v in outputs.items() if k != "无处理"]
    panels = [("网纹输入（放大）", striped), *methods, ("干净参考(GT)", base)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 4.4), dpi=130)
    for ax, (name, img) in zip(np.asarray(axes).flat, panels, strict=False):
        ax.imshow(cut(img), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(name, fontsize=11)
        ax.axis("off")
    fig.suptitle(f"网点局部放大 {crop}×{crop}", fontsize=13, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)
    log.info("已写出 %s", path)
    return path


def _grid(
    striped: np.ndarray,
    outputs: dict[str, np.ndarray],
    clean: np.ndarray,
    path: Path,
    *,
    title: str = "去网纹方法对比",
    input_label: str = "摩尔纹输入",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    setup_matplotlib_cjk()
    import matplotlib.pyplot as plt

    # 「无处理」与输入图是同一张，不能同时出现在面板里（否则六格图有一格是重复）
    methods = [(k, v) for k, v in outputs.items() if k != "无处理"]
    panels = [(f"{input_label}（无处理）", striped), *methods, ("干净参考(GT)", clean)]
    ncols = 3
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.2 * nrows), dpi=130)
    for ax, (name, img) in zip(np.asarray(axes).flat, panels, strict=False):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(name, fontsize=11)
        ax.axis("off")
    for ax in np.asarray(axes).flat[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="陷波器对比实验")
    parser.add_argument("--out", default="data/results", help="输出目录")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(out_dir=Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
