"""线程桥接：worker 线程跑 Runner，队列回传，UI 线程轮询消费。

规则（架构 §4）：worker 绝不直接调用 tkinter，一切 UI 更新
都发生在 ``root.after`` 的轮询回调里。
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from docscan.core import metrics as metrics_mod
from docscan.core.types import Image, StageResult
from docscan.io.loader import load_any
from docscan.ocr.engine import OcrSummary, get_engine
from docscan.pipeline.runner import Runner, RunResult
from docscan.pipeline.stages import Stage, build_default_stages

POLL_MS = 80  # 轮询周期，UI 无感知延迟且不占 CPU


@dataclass
class QueueMessage:
    """worker → UI 的消息。"""

    kind: str  # "stage" | "done" | "error" | "ocr"
    stage_name: str = ""
    stage_result: StageResult | None = None
    result: RunResult | None = None
    error: str = ""
    psnr: float | None = None
    ssim: float | None = None
    aligned: bool = False
    ocr: OcrSummary | None = None


def _find_reference(image_path: str | None) -> str | None:
    """找同名参考文本（GT）：``<dir>/<stem>.txt`` 或 ``<dir>/gt/<stem>.txt``。

    只有找到 GT 才算得出 CER；找不到就只报字数与置信度，绝不拿模型自评
    当识别率。
    """
    if not image_path:
        return None
    p = Path(image_path)
    for cand in (p.with_suffix(".txt"), p.parent / "gt" / f"{p.stem}.txt"):
        if cand.is_file():
            try:
                return cand.read_text(encoding="utf-8").strip()
            except OSError:
                return None
    return None


def _compare_with_source(source: Image, final: Image) -> tuple[float | None, float | None, bool]:
    """最终结果 vs 原图的 PSNR / SSIM（在 worker 线程算，避免卡 UI）。

    几何校正会改变尺寸：先把参考图缩放到结果尺寸再比较，返回是否做过对齐。
    """
    try:
        ref = np.asarray(source)
        test = np.asarray(final)
        aligned = False
        if ref.shape[:2] != test.shape[:2]:
            ref = cv2.resize(
                ref, (test.shape[1], test.shape[0]), interpolation=cv2.INTER_AREA
            )
            aligned = True
        return metrics_mod.psnr(ref, test), metrics_mod.ssim(ref, test), aligned
    except Exception:
        return None, None, False


class AppController:
    """连接 MainWindow 与 Runner。"""

    def __init__(self, view) -> None:
        self.view = view
        self.queue: queue.Queue[QueueMessage] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.stages: list[Stage] = build_default_stages()
        self.runner = Runner(self.stages)
        self.image: Image | None = None
        self.image_path: str | None = None
        self.last_result: RunResult | None = None
        self._ocr_busy = False

    def start(self) -> None:
        """视图就绪后启动队列轮询。"""
        self._poll()

    # ---- 输入 ----

    def open_image(self, path: str | Path) -> None:
        """打开图像或 PDF（同步读取，文件一般 < 100ms）。"""
        try:
            pages = load_any(path)
        except (FileNotFoundError, ValueError) as exc:
            self.view.show_error("打开失败", str(exc))
            return
        self.image = pages[0]
        self.image_path = str(path)
        if len(pages) > 1:
            self.view.log(f"PDF 共 {len(pages)} 页，当前显示第 1 页（批处理请用 CLI）")
        self.view.show_source_image(self.image, path=str(path))
        self.view.log(f"已打开 {Path(path).name}（{self.image.shape[1]}×{self.image.shape[0]}）")
        self.view.set_status(f"已打开：{Path(path).name}")

    # ---- 运行 ----

    def run(self) -> None:
        """在 worker 线程执行处理链。"""
        if self.image is None:
            self.view.show_error("提示", "请先打开一张图像")
            return
        if self.worker is not None and self.worker.is_alive():
            self.view.log("上一次处理尚未结束，已忽略本次请求")
            return

        image = self.image
        q = self.queue
        self.view.set_busy(True)

        def worker() -> None:
            def on_stage(name: str, sr: StageResult) -> None:
                q.put(QueueMessage(kind="stage", stage_name=name, stage_result=sr))

            try:
                result = self.runner.run(image, progress_cb=on_stage)
                psnr, ssim, aligned = _compare_with_source(image, result.final)
                q.put(
                    QueueMessage(
                        kind="done", result=result, psnr=psnr, ssim=ssim, aligned=aligned
                    )
                )
            except Exception as exc:
                q.put(QueueMessage(kind="error", error=str(exc)))

        self.worker = threading.Thread(target=worker, name="docscan-worker", daemon=True)
        self.worker.start()

    def run_ocr(self) -> None:
        """对当前结果跑一次 OCR，回填字数/置信度；找到 GT 时再算 CER。

        OCR 单张约 2 秒，不放进处理链：跑链时不等它，需要评测时点一下。
        """
        if self.last_result is None:
            self.view.show_error("提示", "请先运行处理链，再评测 OCR")
            return
        if self._ocr_busy:
            self.view.log("OCR 正在识别，请稍候")
            return
        final = self.last_result.final
        reference = _find_reference(self.image_path)
        self._ocr_busy = True
        self.view.set_status("OCR 识别中…")

        def worker() -> None:
            summary = get_engine().recognize_detail(final)
            if summary is not None and reference:
                summary = summary.with_reference(reference)
            self.queue.put(QueueMessage(kind="ocr", ocr=summary))

        threading.Thread(target=worker, name="docscan-ocr", daemon=True).start()

    # ---- 阶段与参数 ----

    def set_stage_enabled(self, name: str, enabled: bool) -> None:
        self.runner.set_enabled(name, enabled)
        stage = self.runner.get_stage(name)
        self.view.log(f"阶段「{stage.label}」{'启用' if enabled else '停用'}")

    def set_stage_param(self, name: str, key: str, value) -> None:
        """参数面板回调：热写回 stage.params，下次运行生效。"""
        stage = self.runner.get_stage(name)
        stage.params[key] = value
        self.view.log(f"{stage.label} · {key} = {value}")

    def reset_stage_params(self, name: str) -> None:
        stage = self.runner.get_stage(name)
        stage.reset_params()
        self.view.log(f"阶段「{stage.label}」参数已恢复默认")

    # ---- 预设 ----

    def save_preset(self, path: str | Path) -> None:
        """把当前阶段开关与参数存成 JSON 预设。"""
        from docscan.pipeline.config import PipelineConfig

        written = PipelineConfig.from_stages(self.stages).save(path)
        self.view.log(f"预设已保存：{written}")
        self.view.set_status(f"预设已保存：{Path(written).name}")

    def load_preset(self, path: str | Path) -> None:
        """从 JSON 预设恢复阶段开关与参数（未识别的键忽略）。"""
        from docscan.pipeline.config import PipelineConfig

        PipelineConfig.load(path).apply_to(self.stages)
        # 预设会改 stage.enabled / params，左侧勾选框与参数面板必须同步重建，
        # 否则界面显示「去网纹没勾」而实际已在跑——演示时最容易翻车的一处。
        self.view.stage_list_rebuild_if_needed()
        self.view.log(f"预设已加载：{Path(path).name}")
        self.view.set_status(f"预设已加载：{Path(path).name}")

    def apply_manual_peaks(self, points: list[tuple[int, int]]) -> None:
        """频谱视图选点 → 写入去网纹阶段参数并启用。"""
        stage = self.runner.get_stage("freq")
        stage.params["manual_peaks"] = list(points)
        if points and not stage.enabled:
            self.runner.set_enabled("freq", True)
            self.view.stage_list_rebuild_if_needed()
        self.view.log(f"频谱选点 {len(points)} 个：{points[:6]}")

    def select_stage(self, name: str) -> None:
        """切换查看某阶段的输出。"""
        if self.last_result is None:
            return
        sr = self.last_result.stage_outputs.get(name)
        if sr is None:
            self.view.log(f"阶段 {name} 当前没有输出（未运行或已停用）")
            return
        self.view.show_processed_image(sr.image)
        try:
            sharp = metrics_mod.sharpness(sr.image)
        except Exception:
            sharp = None
        self.view.metrics.show_stage(
            self.runner.get_stage(name).label, sr.notes, sr.metrics, sr.elapsed_ms, sharp
        )

    # ---- 轮询 ----

    def _poll(self) -> None:
        """UI 线程定时消费队列。"""
        try:
            while True:
                msg = self.queue.get_nowait()
                if msg.kind == "stage":
                    self.view.on_stage_done(msg.stage_name, msg.stage_result)
                elif msg.kind == "done":
                    self.last_result = msg.result
                    self.view.on_run_finished(msg.result, msg.psnr, msg.ssim, msg.aligned)
                elif msg.kind == "ocr":
                    self._ocr_busy = False
                    self.view.on_ocr_done(msg.ocr)
                elif msg.kind == "error":
                    self.view.show_error("处理失败", msg.error)
                    self.view.set_busy(False)
        except queue.Empty:
            pass
        self.view.after(POLL_MS, self._poll)
