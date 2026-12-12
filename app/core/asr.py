from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Callable

from app.env import (
    check_whisper_installed,
    get_whisper_models_dir,
    inject_cuda_dlls,
    is_frozen_app,
)

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]

DEFAULT_HF_MIRROR = "https://hf-mirror.com"
OFFICIAL_HF_ENDPOINT = "https://huggingface.co"


def _set_hf_endpoint(endpoint: str) -> None:
    """Set HuggingFace endpoint env var and sync already-imported huggingface_hub constants."""
    ep = (endpoint or "").strip().rstrip("/")
    if ep:
        os.environ["HF_ENDPOINT"] = ep
    else:
        os.environ.pop("HF_ENDPOINT", None)
    constants_mod = sys.modules.get("huggingface_hub.constants")
    if constants_mod is not None:
        setattr(constants_mod, "ENDPOINT", ep or OFFICIAL_HF_ENDPOINT)


def _resolve_local_model_path(model_size: str, download_dir: Path) -> Path | None:
    """Locate a pre-placed local CTranslate2 Whisper model directory containing model.bin."""
    direct = Path(model_size)
    if direct.is_dir() and (direct / "model.bin").is_file():
        return direct

    candidates: list[Path] = [
        download_dir / model_size,
        download_dir / f"faster-whisper-{model_size}",
        download_dir / f"Systran--faster-whisper-{model_size}",
    ]
    if model_size == "large-v3-turbo":
        candidates.append(download_dir / "whisper-large-v3-turbo-ct2")

    for cand in candidates:
        if cand.is_dir() and (cand / "model.bin").is_file():
            return cand
    return None


def _ensure_whisper_model(
    model_size: str,
    download_dir: Path,
    hf_endpoint: str,
    log: LogFn,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Resolve local/cached Whisper model or download with HF mirror + official fallback."""
    download_dir.mkdir(parents=True, exist_ok=True)

    local_dir = _resolve_local_model_path(model_size, download_dir)
    if local_dir is not None:
        log(f"[ASR] 检测到本地离线 Whisper 模型: {local_dir}")
        return local_dir

    from faster_whisper.utils import download_model  # type: ignore

    try:
        cached = download_model(model_size, cache_dir=str(download_dir), local_files_only=True)
        if cached and Path(cached).is_dir():
            log(f"[ASR] 已命中本地缓存模型: {cached}")
            return Path(cached)
    except Exception:
        pass

    primary = (
        hf_endpoint.strip().rstrip("/")
        or os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
        or DEFAULT_HF_MIRROR
    )
    fallback = OFFICIAL_HF_ENDPOINT if primary != OFFICIAL_HF_ENDPOINT else DEFAULT_HF_MIRROR
    endpoints = [primary, fallback]

    last_exc: Exception | None = None
    for ep in endpoints:
        if cancel_check and cancel_check():
            raise InterruptedError("任务已取消")
        _set_hf_endpoint(ep)
        log(f"[ASR] 正在下载 Whisper 模型 ({model_size})，源: {ep} ...")
        try:
            path_str = download_model(model_size, cache_dir=str(download_dir), local_files_only=False)
            return Path(path_str)
        except Exception as exc:
            last_exc = exc
            log(f"[ASR] 模型源 {ep} 下载失败 ({exc})，尝试备用源...")

    raise RuntimeError(
        f"Whisper 模型 ({model_size}) 下载失败: {last_exc}\n"
        f"请在「翻译引擎与设置」页检查「Whisper 模型源」或「HTTP 代理」配置，"
        f"或手动将 CTranslate2 模型文件放入目录: {download_dir / model_size}"
    )


def _should_try_cuda() -> bool:
    """Check whether ctranslate2 detects at least one CUDA-capable device."""
    try:
        import ctranslate2  # type: ignore

        return bool(ctranslate2.get_cuda_device_count() > 0)
    except Exception:
        return False


def transcribe_with_whisper(
    audio_path: Path,
    output_json: Path,
    model_size: str = "small",
    log: LogFn = print,
    progress: ProgressFn | None = None,
    cancel_check: Callable[[], bool] | None = None,
    hf_endpoint: str = "",
    models_dir: Path | None = None,
) -> str:
    """Transcribe audio with word-level timestamps using faster-whisper (GPU with CPU fallback)."""
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    if not check_whisper_installed():
        if is_frozen_app():
            raise RuntimeError(
                "该视频没有自带字幕，且当前独立安装包未内置本地语音识别组件 (faster-whisper)。\n"
                "请下载包含 Whisper 组件的发布版本，或手动提供外挂 .srt 字幕。"
            )
        raise RuntimeError(
            "该视频没有自带字幕，且尚未安装本地语音识别组件 (faster-whisper)。\n"
            "请在「翻译引擎与设置」页点击「安装本地 Whisper」，或手动提供外挂 .srt 字幕。"
        )

    download_dir = models_dir or get_whisper_models_dir()
    model_path = _ensure_whisper_model(
        model_size=model_size,
        download_dir=download_dir,
        hf_endpoint=hf_endpoint,
        log=log,
        cancel_check=cancel_check,
    )

    inject_cuda_dlls()
    from faster_whisper import WhisperModel  # type: ignore

    def _run_transcribe(device: str, compute_type: str) -> tuple[str, float, list[dict[str, int | str]]]:
        log(f"[ASR] 正在加载 faster-whisper 模型 ({model_size}, device={device}, compute={compute_type})...")
        model = WhisperModel(
            str(model_path),
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )
        log(f"[ASR] 开始语音转写 ({device}): {audio_path.name}")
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
        return detected_lang, total_dur, words

    if _should_try_cuda():
        try:
            detected_lang, total_dur, words = _run_transcribe("cuda", "float16")
        except InterruptedError:
            raise
        except Exception as exc:
            log(
                f"[ASR] CUDA 推理不可用 ({exc})，自动回退至 CPU (int8) 模式"
                "（如需 GPU 加速可将 CUDA 12 运行库放入 cuda_libs/ 目录）..."
            )
            detected_lang, total_dur, words = _run_transcribe("cpu", "int8")
    else:
        detected_lang, total_dur, words = _run_transcribe("cpu", "int8")

    payload = {
        "language": detected_lang,
        "duration_ms": int(round(total_dur * 1000)),
        "words": words,
    }
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[ASR] 语音识别完成，共提取 {len(words)} 个带时间戳词元。")
    return detected_lang
