from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from app.env import check_whisper_installed, inject_cuda_dlls

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]


def transcribe_with_whisper(
    audio_path: Path,
    output_json: Path,
    model_size: str = "small",
    log: LogFn = print,
    progress: ProgressFn | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> str:
    """Transcribe audio with word-level timestamps using faster-whisper (GPU with CPU fallback)."""
    if not check_whisper_installed():
        raise RuntimeError(
            "该视频没有自带字幕，且尚未安装本地语音识别组件 (faster-whisper)。\n"
            "请在「翻译引擎与设置」页点击「一键安装本地 Whisper 组件」，或手动提供外挂 .srt 字幕。"
        )

    inject_cuda_dlls()
    from faster_whisper import WhisperModel  # type: ignore

    model = None
    device_used = "cuda"
    try:
        log(f"[ASR] 正在加载 faster-whisper 模型 ({model_size}, device=cuda, compute=float16)...")
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
    except Exception as exc:
        log(f"[ASR] CUDA 加载失败 ({exc})，自动回退至 CPU (int8) 模式...")
        device_used = "cpu"
        model = WhisperModel(model_size, device="cpu", compute_type="int8")

    log(f"[ASR] 开始语音转写 ({device_used}): {audio_path.name}")
    segments_iter, info = model.transcribe(
        str(audio_path),
        vad_filter=True,
        word_timestamps=True,
        beam_size=5,
    )
    total_dur = float(getattr(info, "duration", 0.0) or 0.0)
    detected_lang = str(getattr(info, "language", "en") or "en")
    log(f"[ASR] 识别语种: {detected_lang} | 音频总时长: {total_dur:.1f}s")

    words: list[dict[str, int | str]] = []
    for seg in segments_iter:
        if cancel_check and cancel_check():
            raise InterruptedError("任务已取消")
        seg_words = getattr(seg, "words", None) or []
        if seg_words:
            for w in seg_words:
                txt = (w.word or "").strip()
                if not txt:
                    continue
                words.append(
                    {
                        "word": txt,
                        "start_ms": max(0, int(round(float(w.start) * 1000))),
                        "end_ms": max(0, int(round(float(w.end) * 1000))),
                    }
                )
        else:
            txt = (seg.text or "").strip()
            if txt:
                words.append(
                    {
                        "word": txt,
                        "start_ms": max(0, int(round(float(seg.start) * 1000))),
                        "end_ms": max(0, int(round(float(seg.end) * 1000))),
                    }
                )
        if progress and total_dur > 0:
            frac = min(1.0, float(seg.end) / total_dur)
            progress(frac, f"Whisper 转写中 {frac*100:.0f}%")

    payload = {
        "language": detected_lang,
        "duration_ms": int(round(total_dur * 1000)),
        "words": words,
    }
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[ASR] 语音识别完成，共提取 {len(words)} 个带时间戳词元。")
    return detected_lang
