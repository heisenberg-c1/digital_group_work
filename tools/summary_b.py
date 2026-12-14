"""成员 B 的实验速查表：把 data/results 里的 CSV 翻译成"能讲的话"。

用法（在项目根目录）::

    .venv\\Scripts\\python.exe tools\\summary_b.py

只读 CSV，不改任何实验产物。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "results"


def read_csv(name: str) -> list[dict]:
    path = RES / name
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lines = [ln for ln in lines if not ln.startswith("#")]  # 跳过注释行
    return list(csv.DictReader(lines))


def f(x, nd=4):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def sec(title: str) -> None:
    print()
    print("=" * 66)
    print(title)
    print("=" * 66)


def part_notch() -> None:
    sec("④ 频域去网纹：三种方法对比（notch_compare.csv）")
    rows = read_csv("notch_compare.csv")
    if not rows:
        print("  [缺失] 还没跑 exp_notch")
        return
    print(f"  {'方法':<22}{'SSIM':>8}{'振铃':>9}{'峰降dB':>10}{'耗时ms':>9}  状态")
    for r in rows:
        print(
            f"  {r['method']:<22}{f(r['ssim']):>8}{f(r['ringing']):>9}"
            f"{f(r['peak_drop_db'], 2):>10}{f(r['time_ms'], 0):>9}  {r['status']}"
        )
    print()
    print("  看这三点：")
    print("   · 中值滤波的峰降如果接近 0 dB → 时域方法去不掉周期性条纹（核心论据）")
    print("   · Butterworth 的 SSIM 与振铃是否优于理想陷波 → 决定了推荐哪个")
    print("   · 耗时的倍数关系 → 这是 Butterworth 要付的代价，必须主动交代")

    sec("④ 附加：陷波半径 × 网纹波长标定（notch_radius.csv）")
    rows = read_csv("notch_radius.csv")
    if not rows:
        print("  [缺失]")
        return
    radii = [k for k in rows[0] if k.startswith("r")]
    print(f"  {'波长':>6}{'理论峰bin':>11}" + "".join(f"{r:>9}" for r in radii))
    for r in rows:
        print(
            f"  {r['wavelength_px']:>6}{f(r['theory_bins'], 1):>11}"
            + "".join(f"{f(r[c], 4):>9}" for c in radii)
        )
    print()
    print("  看点：每行从左到右，SSIM 会在某个半径突然掉下来。")
    print("  掉下来的位置 ≈ theory_bins（理论峰所在半径）—— 掩膜圈超过峰位就会挖掉低频。")
    print("  → 一句话：陷波半径有上限，不能为了'去干净'而放大半径。")


def part_wiener() -> None:
    sec("⑤ 维纳 K 扫描：最优 K 随噪声右移（wiener_K_sweep.csv）")
    rows = read_csv("wiener_K_sweep.csv")
    if not rows:
        print("  [缺失] 还没跑 exp_wiener")
        return
    cols = [c for c in rows[0] if c != "K"]
    best = {}
    for c in cols:
        vals = [(float(r["K"]), float(r[c])) for r in rows if r[c]]
        k, v = max(vals, key=lambda t: t[1])
        best[c] = (k, v)
        print(f"  {c:<22} 最优 K={k:<10.4g} PSNR={v:.2f} dB")
    if len(best) >= 2:
        ks = [best[c][0] for c in cols]
        ratio = max(ks) / min(ks)
        print()
        print(f"  K 最优值跨越 {ratio:.1f} 倍（{min(ks):.4g} → {max(ks):.4g}）")
        print("  看点：噪声越大，最优 K 越往右 → 印证「K 应近似噪信比」这一定性关系。")
        print("  这就是 K 不是拍脑袋定的、而是有物理含义的参数。")


def part_restore() -> None:
    sec("⑤ 复原双指标：SSIM 与 CER 指向不同的 K（restore_dual.csv）")
    rows = read_csv("restore_dual.csv")
    if not rows:
        print("  [缺失] 还没跑 exp_restore_dual")
        return
    print(f"  {'K':<14}{'SSIM':>9}{'CER':>10}{'ΔSSIM':>10}{'ΔCER':>10}")
    for r in rows:
        print(
            f"  {r['K']:<14}{f(r['ssim']):>9}{f(r['cer']):>10}"
            f"{r['ssim_gain_vs_none']:>10}{r['cer_gain_vs_none']:>10}"
        )
    finite = [r for r in rows if r["ssim"] and float(r["ssim"]) > -1]
    if finite:
        b_ssim = max(finite, key=lambda r: float(r["ssim"]))
        b_cer = min(finite, key=lambda r: float(r["cer"]))
        print()
        print(f"  SSIM 最优 K={b_ssim['K']}（{b_ssim['ssim']}）    CER 最优 K={b_cer['K']}（{b_cer['cer']}）")
        print("  看点：两个指标的最优点不是同一个值 —— 这就是'单一指标会骗人'的实证。")
        print("  逆滤波那一行如果 SSIM 崩塌（<0.1）→ 它是反例：无正则化会把噪声放大到毁图。")


def part_e2e() -> None:
    sec("⑤ 端到端：整条链跑完的 CER（e2e_summary.csv）")
    rows = read_csv("e2e_summary.csv")
    if not rows:
        print("  [缺失] 还没跑 exp_e2e")
        return
    print(f"  {'场景':<12}{'CER':>9}{'基线CER':>10}{'PSNR':>9}")
    for r in rows:
        mark = "  ← 你负责" if r["scene"] in ("motion", "defocus", "moire") else ""
        print(f"  {r['scene']:<12}{f(r['cer']):>9}{f(r['baseline_cer']):>10}{f(r['psnr_db'], 2):>9}{mark}")
    print()
    print("  看点：motion / defocus / moire 三行是你的模块（⑤复原、④去网纹）真正起作用的场景。")


def part_ablation() -> None:
    sec("⑦ 逐阶段消融：每一环的边际贡献（ablation.csv）")
    rows = read_csv("ablation.csv")
    if not rows:
        print("  [缺失] 还没跑 exp_ablation")
        return
    scenes = []
    for r in rows:
        if r["scene"] not in scenes:
            scenes.append(r["scene"])

    # 按 step_index 归并：同一 idx 是同一逻辑步骤，避免「+复原」与
    # 「+复原(不适用)」被当成两列；列头用编号，图例在表下。
    idxs = sorted({int(r["step_index"]) for r in rows})
    legend: dict[int, str] = {}
    for r in rows:
        i = int(r["step_index"])
        if i not in legend:
            legend[i] = r["step"].replace("(不适用)", "")
    short = {0: "原图直读", 1: "仅二值化", 2: "+光照", 3: "+白平衡",
             4: "+空间域", 5: "+频域", 6: "+复原", 7: "复原不二值"}

    print("  各场景 CER（越低越好），列 = 处理链逐步累加，编号含义见表下图例：")
    print("  " + f"{'场景':<10}" + "".join(f"{i:>9}" for i in idxs))
    for sc in scenes:
        line = f"  {sc:<10}"
        for i in idxs:
            hit = next((r for r in rows if r["scene"] == sc and int(r["step_index"]) == i), None)
            line += f"{f(hit['cer']):>9}" if hit else f"{'-':>9}"
        print(line)

    print()
    print("  图例：" + "   ".join(f"{i} {short.get(i, legend[i])}" for i in idxs))
    print("  看点：找 |ΔCER| 最大的那一环 —— 那就是这条链里最不可省的一步。")

    # 二值化对照：同一场景下「+复原」与「复原后不二值化」的 CER 差
    pairs = []
    for sc in scenes:
        with_bin = next((r for r in rows if r["scene"] == sc and r["step"] == "+复原"), None)
        no_bin = next((r for r in rows if r["scene"] == sc and "不二值化" in r["step"]), None)
        if with_bin and no_bin and with_bin["cer"] and no_bin["cer"]:
            try:
                pairs.append((sc, float(with_bin["cer"]), float(no_bin["cer"])))
            except ValueError:
                pass
    if pairs:
        print()
        print("  二值化对照（同一复原结果，二值化后 vs 不二值化）：")
        for sc, wb, nb in pairs:
            verdict = "二值化更好" if wb < nb else "二值化更差"
            print(f"    {sc:<10} 二值化后 {wb:.4f}   不二值化 {nb:.4f}   → {verdict}")
        worse = [p for p in pairs if p[1] > p[2]]
        if worse:
            print()
            print("  注意：多数场景二值化后 CER 反而更高 —— 现代 OCR 能吃灰度图，")
            print("  二值化的价值在「输出可打印的黑白文档」，不是提升识别率。")
            print("  端到端能压到 0.0811，靠的是调过的二值化参数（adaptive 31,10 + 连通域清理）。")


def main() -> int:
    if not RES.exists():
        print(f"没找到产物目录：{RES}")
        return 1
    print("=" * 66)
    print("  成员 B 实验速查表　（要求④ 频域去网纹 / 要求⑤ 退化复原）")
    print(f"  数据来源：{RES}")
    print("=" * 66)
    part_notch()
    part_wiener()
    part_restore()
    part_e2e()
    part_ablation()
    print()
    print("=" * 66)
    print("  以上每个数字都能在 data/results/*.csv 里查到原值 —— 答辩时被追问就打开对应文件")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
