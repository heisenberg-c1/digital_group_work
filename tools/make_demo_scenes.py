"""生成答辩现场用的演示图与预设文件（一次生成，长期可用）。

用法::

    .venv/Scripts/python tools/make_demo_scenes.py

产物（全部落在 ``samples/demo/``）：

    01_tilted.jpg       真实拍摄的斜拍文档（已存在则保留，不覆盖）
    02_shadow.jpg       侧光阴影
    03_lowcontrast.jpg  低对比度（纸面发灰）
    04_moire.jpg        周期性网纹 / 摩尔纹
    05_motion.jpg       运动模糊
    06_defocus.jpg      散焦模糊
    07_cast.jpg         暖光偏色（彩色）

    presets/A_基础增强.json   校正 + 光照 + CLAHE（灰度出图，看增强效果）
    presets/B_频域复原.json   光照 + 去噪 + 去网纹 + 维纳复原
    presets/C_输出三档.json   校正 + 白平衡 + 锐化 + Sauvola 二值化

预设由 ``build_default_stages()`` 反向生成，参数键与阶段定义始终一致，
不会出现「预设里有键、代码里没这个参数」的静默失效。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from docscan.core.types import to_uint8  # noqa: E402
from docscan.experiments import utils  # noqa: E402
from docscan.experiments.synth import (  # noqa: E402
    add_color_cast,
    add_defocus,
    add_moire,
    add_motion_blur,
    add_perspective,
    add_shadow,
)
from docscan.pipeline.config import PipelineConfig  # noqa: E402
from docscan.pipeline.stages import build_default_stages  # noqa: E402

OUT = REPO / "samples" / "demo"
PRESET_DIR = OUT / "presets"


def _save(img, path: Path) -> Path:
    arr = to_uint8(img)
    ok = cv2.imwrite(str(path), arr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError(f"写出失败：{path}")
    return path


def _preset(name: str, enabled: dict[str, bool], params: dict[str, dict]) -> Path:
    """按默认阶段链生成预设，只改动指定的开关与参数。"""
    stages = build_default_stages()
    for stage in stages:
        if stage.name in enabled:
            stage.enabled = enabled[stage.name]
        for key, value in params.get(stage.name, {}).items():
            if key not in stage.params:
                raise KeyError(f"{stage.name} 没有参数 {key}")
            stage.params[key] = value
    cfg = PipelineConfig.from_stages(stages)
    return cfg.save(PRESET_DIR / f"{name}.json")


def _pad(page, px: int = 40, paper: int = 235):
    """给合成页留一圈纸边，避免光照估计在图像边界产生黑边（投影上很难看）。"""
    return cv2.copyMakeBorder(page, px, px, px, px, cv2.BORDER_CONSTANT, value=(paper,) * 3)


def _taper(img, base, px: int = 60):
    """把网纹振幅在四周平滑衰减到 0，再叠回干净纸面。

    合成网纹是「整幅加正弦」，图案在图像边界被硬截断，频谱上就是矩形窗
    泄漏；陷波后四周会留一圈斜虚线。用余弦窗把边缘振幅压到 0，既消掉这个
    伪影，也更接近真实拍摄（页面边缘的网纹本来就弱）。
    """
    diff = img.astype(np.float32) - base.astype(np.float32)
    h, w = diff.shape[:2]
    ramp_x = np.clip(np.minimum(np.arange(w), w - 1 - np.arange(w)) / px, 0, 1)
    ramp_y = np.clip(np.minimum(np.arange(h), h - 1 - np.arange(h)) / px, 0, 1)
    win_x = 0.5 - 0.5 * np.cos(np.pi * ramp_x)
    win_y = 0.5 - 0.5 * np.cos(np.pi * ramp_y)
    mask = win_y[:, None] * win_x[None, :]
    if diff.ndim == 3:
        mask = mask[..., None]
    out = base.astype(np.float32) + diff * mask
    return np.clip(out, 0, 1)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    PRESET_DIR.mkdir(parents=True, exist_ok=True)

    # 基准页：A4 比例、字够大，投影上看得清
    page, text = utils.render_text_page(width=1000, height=1320, font_px=38)
    low_page, _ = utils.render_text_page(width=1000, height=1320, font_px=38, paper=205, ink=150)
    page, low_page = _pad(page), _pad(low_page, paper=205)

    made: list[Path] = []
    # 斜拍：仓库自带的 tilted_doc.jpg 是测试夹具（黑条占位），投影上像条形码；
    # 演示用这张带真实中文的斜拍图，桌面深色、页面有透视。
    made.append(_save(add_perspective(page, jitter=0.09, desk=0.30), OUT / "01_tilted.jpg"))
    made.append(_save(add_shadow(page, lo=0.42, angle_deg=0), OUT / "02_shadow.jpg"))
    made.append(_save(low_page, OUT / "03_lowcontrast.jpg"))
    _moire_deg, _moire_base = add_moire(
        page, wavelength=22, angle_deg=28, amplitude=0.20, return_base=True
    )
    made.append(_save(_taper(_moire_deg, _moire_base), OUT / "04_moire.jpg"))
    made.append(_save(add_motion_blur(page, length=15, angle_deg=8), OUT / "05_motion.jpg"))
    made.append(_save(add_defocus(page, radius=6), OUT / "06_defocus.jpg"))
    made.append(_save(add_color_cast(page, gains=(1.0, 0.72, 0.55)), OUT / "07_cast.jpg"))

    # 参考文本（GT）：界面「OCR 评测」靠它算 CER，没有它只能报字数与置信度
    gt_dir = OUT / "gt"
    gt_dir.mkdir(exist_ok=True)
    for img in made:
        (gt_dir / f"{img.stem}.txt").write_text(text, encoding="utf-8")

    made.append(
        _preset(
            # 关掉几何校正：这张图整幅都是纸面，没有桌面边界，检测必然 fallback，
            # 日志会多一行「保留整图」干扰演示。
            "A_基础增强",
            {"warp": False, "illumination": True, "enhance": True, "binarize": False},
            {"enhance": {"method": "clahe", "clip_limit": 2.5, "grid_size": 8}},
        )
    )
    # 去网纹与复原分开成两套：在没模糊的网纹图上开复原，维纳会把文字边缘
    # 拉出光晕；在没网纹的模糊图上开陷波，会白挖掉真实高频。
    made.append(
        _preset(
            "B1_去网纹",
            {"warp": False, "illumination": True, "denoise": True, "freq": True, "binarize": False},
            {"freq": {"kind": "butterworth", "top_n": 4, "order": 4.0}},
        )
    )
    made.append(
        _preset(
            "B2_模糊复原",
            {
                "warp": False,
                "illumination": True,
                "denoise": True,
                "restore": True,
                "binarize": False,
            },
            {"restore": {"psf_type": "motion", "psf_mode": "est", "filter": "wiener", "K": 0.01}},
        )
    )
    made.append(
        _preset(
            "C_输出三档",
            {
                "warp": True,
                "illumination": True,
                "white_balance": True,
                "sharpen": True,
                "binarize": True,
            },
            {
                "white_balance": {"method": "white_patch", "strength": 1.0},
                "sharpen": {"amount": 1.0, "radius": 2.0},
                "binarize": {"method": "sauvola", "window": 25, "k": 0.2},
            },
        )
    )

    for path in made:
        print(path.relative_to(REPO))
    if not (OUT / "01_tilted.jpg").exists() and (OUT / "tilted_doc.jpg").exists():
        print("提示：斜拍样例沿用 samples/demo/tilted_doc.jpg（未另存 01_tilted.jpg）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
