from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Callable

from app.env import get_ffmpeg_exe, get_js_runtime, probe_media, sanitize_filename, subprocess_no_window_kwargs
from app.models import Chapter, JobConfig, JobState

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]


def is_url(source: str) -> bool:
    return bool(re.match(r"^https?://", source.strip(), re.IGNORECASE))


def _select_original_audio_format(formats: list[dict[str, Any]], source_lang: str) -> str:
    """Pick the original creator audio stream, avoiding YouTube auto-dubbed tracks."""
    audio_only = [
        f
        for f in formats
        if f.get("vcodec") == "none"
        and f.get("acodec") not in (None, "none")
        and f.get("format_id")
    ]
    if not audio_only:
        return "bestaudio[ext=m4a]/bestaudio"

    def score(f: dict[str, Any]) -> tuple[int, int, int, float]:
        note = str(f.get("format_note") or "").lower()
        lang = str(f.get("language") or "").lower()
        ext = str(f.get("ext") or "").lower()
        abr = float(f.get("abr") or f.get("tbr") or 0.0)
        is_orig = 1 if ("original" in note or "default" in note) else 0
        lang_prefix = (source_lang or "en").lower().split("-")[0]
        is_lang_match = 1 if (lang and lang.startswith(lang_prefix)) else 0
        is_m4a = 1 if ext == "m4a" else 0
        return (is_orig, is_lang_match, is_m4a, abr)

    best = max(audio_only, key=score)
    return str(best["format_id"])


def _select_video_format(formats: list[dict[str, Any]], max_height: int) -> str:
    video_only = [
        f
        for f in formats
        if f.get("vcodec") not in (None, "none")
        and f.get("acodec") == "none"
        and f.get("format_id")
    ]
    if not video_only:
        if max_height > 0:
            return f"bestvideo[height<={max_height}]/best[height<={max_height}]/best"
        return "bestvideo/best"

    candidates = [
        f for f in video_only if max_height <= 0 or int(f.get("height") or 0) <= max_height
    ] or video_only

    def score(f: dict[str, Any]) -> tuple[int, int, float]:
        h = int(f.get("height") or 0)
        vcodec = str(f.get("vcodec") or "").lower()
        is_h264 = 1 if (vcodec.startswith("avc") or "h264" in vcodec) else 0
        tbr = float(f.get("tbr") or f.get("vbr") or 0.0)
        return (h, is_h264, tbr)

    best = max(candidates, key=score)
    return str(best["format_id"])


def _pick_caption_track(info: dict[str, Any], source_lang: str) -> tuple[str, str, str] | None:
    """Return (caption_source, ext, url) preferring manual > auto, json3 > vtt > srt."""
    lang_prefix = (source_lang or "en").lower().split("-")[0]
    preferred_langs = [source_lang, lang_prefix, "en", "en-US", "en-GB", "en-orig"]

    def search_dict(d: dict[str, Any], kind: str) -> tuple[str, str, str] | None:
        if not d:
            return None
        ordered_keys: list[str] = []
        for p in preferred_langs:
            if p and p in d and p not in ordered_keys:
                ordered_keys.append(p)
        for k in d.keys():
            if k not in ordered_keys and k.lower().startswith(lang_prefix):
                ordered_keys.append(k)
        for k in ordered_keys:
            entries = d.get(k) or []
            for ext in ("json3", "vtt", "srt"):
                for item in entries:
                    if item.get("ext") == ext and item.get("url"):
                        return (kind, ext, str(item["url"]))
        return None

    manual = search_dict(info.get("subtitles") or {}, "manual")
    if manual:
        return manual
    return search_dict(info.get("automatic_captions") or {}, "auto")


def _build_ydl_base_opts(proxy: str) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "retries": 5,
        "fragment_retries": 5,
    }
    if proxy.strip():
        opts["proxy"] = proxy.strip()
    js = get_js_runtime()
    if js:
        opts["js_runtimes"] = {js[0]: {"path": js[1]}}
    return opts


def _extract_audio_to_m4a(src_media: Path, dst_m4a: Path) -> None:
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_media),
        "-vn",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        str(dst_m4a),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, **subprocess_no_window_kwargs())
    if res.returncode != 0:
        raise RuntimeError(f"提取原声音轨失败: {res.stderr.strip()}")


def _extract_embedded_subtitle(src_media: Path, dst_srt: Path) -> bool:
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_media),
        "-map",
        "0:s:0",
        str(dst_srt),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, **subprocess_no_window_kwargs())
    return res.returncode == 0 and dst_srt.is_file() and dst_srt.stat().st_size > 20


def run_ingest(
    job_dir: Path,
    state: JobState,
    cfg: JobConfig,
    log: LogFn,
    progress: ProgressFn,
    cancel_check: Callable[[], bool],
) -> dict[str, Any]:
    """Stage 1: Download online media or inspect local media, extract audio & captions."""
    job_dir.mkdir(parents=True, exist_ok=True)
    source = cfg.input_source.strip()
    if not source:
        raise ValueError("请先输入视频链接或选择本地视频文件。")

    meta: dict[str, Any] = {}
    caption_path: Path | None = None

    if is_url(source):
        import yt_dlp  # type: ignore

        state.source_type = "url"
        progress(0.05, "正在获取在线视频元数据...")
        log(f"[Ingest] 正在解析视频信息: {source}")

        ydl_opts = _build_ydl_base_opts(cfg.proxy)
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(source, download=False)

        if cancel_check():
            raise InterruptedError("任务已取消")

        title = str(info.get("title") or info.get("id") or "video")
        state.title = title
        state.safe_stem = sanitize_filename(title)
        state.duration_ms = int(round(float(info.get("duration") or 0) * 1000))
        state.source_lang = str(info.get("language") or "en")

        chapters: list[Chapter] = []
        for ch in info.get("chapters") or []:
            chapters.append(
                Chapter(
                    title=str(ch.get("title") or ""),
                    start_ms=int(round(float(ch.get("start_time") or 0) * 1000)),
                    end_ms=int(round(float(ch.get("end_time") or 0) * 1000)),
                )
            )
        state.chapters = chapters

        formats = info.get("formats") or []
        v_fmt = _select_video_format(formats, cfg.max_height)
        a_fmt = _select_original_audio_format(formats, state.source_lang)
        log(f"[Ingest] 标题: {title} | 时长: {state.duration_ms/1000:.1f}s | 章节: {len(chapters)}")
        log(f"[Ingest] 动态选轨 -> 视频流: {v_fmt} | 原声音轨: {a_fmt}")

        # Download video stream
        def make_hook(stage_label: str, base_p: float, span_p: float):
            def _hook(d: dict[str, Any]) -> None:
                if cancel_check():
                    raise InterruptedError("任务已取消")
                if d.get("status") == "downloading":
                    total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                    done = d.get("downloaded_bytes") or 0
                    frac = (done / total) if total > 0 else 0.0
                    progress(base_p + span_p * min(frac, 1.0), f"{stage_label} {frac*100:.0f}%")

            return _hook

        video_out_tmpl = str(job_dir / "source_video.%(ext)s")
        v_opts = _build_ydl_base_opts(cfg.proxy)
        v_opts.update(
            {
                "format": v_fmt,
                "outtmpl": video_out_tmpl,
                "overwrites": True,
                "progress_hooks": [make_hook("下载视频流", 0.10, 0.45)],
            }
        )
        with yt_dlp.YoutubeDL(v_opts) as ydl:
            ydl.download([source])

        video_files = sorted(job_dir.glob("source_video.*"))
        if not video_files:
            raise RuntimeError("视频流下载失败，未找到输出文件。")
        video_file = video_files[0]

        # Download original audio stream
        audio_out_tmpl = str(job_dir / "source_orig_raw.%(ext)s")
        a_opts = _build_ydl_base_opts(cfg.proxy)
        a_opts.update(
            {
                "format": a_fmt,
                "outtmpl": audio_out_tmpl,
                "overwrites": True,
                "progress_hooks": [make_hook("下载原生音轨", 0.55, 0.25)],
            }
        )
        with yt_dlp.YoutubeDL(a_opts) as ydl:
            ydl.download([source])

        audio_raw_files = sorted(job_dir.glob("source_orig_raw.*"))
        if not audio_raw_files:
            raise RuntimeError("原生音轨下载失败，未找到输出文件。")
        audio_raw = audio_raw_files[0]
        audio_m4a = job_dir / "source_orig.m4a"
        if audio_raw.suffix.lower() == ".m4a":
            shutil.copy2(audio_raw, audio_m4a)
        else:
            log("[Ingest] 正在将原声音轨转封装为 48kHz AAC (.m4a)...")
            _extract_audio_to_m4a(audio_raw, audio_m4a)

        # Probe actual video resolution & duration
        v_probe = probe_media(video_file)
        state.width = int(v_probe.get("width") or 1920)
        state.height = int(v_probe.get("height") or 1080)
        if v_probe.get("duration_ms", 0) > 0:
            state.duration_ms = int(v_probe["duration_ms"])

        # Download external or platform captions
        if cfg.external_subtitle and Path(cfg.external_subtitle).is_file():
            ext_sub = Path(cfg.external_subtitle)
            caption_path = job_dir / f"source_caption{ext_sub.suffix.lower()}"
            shutil.copy2(ext_sub, caption_path)
            state.caption_source = "external"
            log(f"[Ingest] 使用用户指定的外挂字幕: {ext_sub.name}")
        else:
            picked = _pick_caption_track(info, state.source_lang)
            if picked:
                cap_kind, cap_ext, cap_url = picked
                caption_path = job_dir / f"source_caption.{cap_ext}"
                progress(0.85, f"下载原文字幕 ({cap_kind}/{cap_ext})...")
                req = urllib.request.Request(
                    cap_url,
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                opener = urllib.request.build_opener()
                if cfg.proxy.strip():
                    opener = urllib.request.build_opener(
                        urllib.request.ProxyHandler({"http": cfg.proxy.strip(), "https": cfg.proxy.strip()})
                    )
                with opener.open(req, timeout=30) as resp:
                    caption_path.write_bytes(resp.read())
                state.caption_source = cap_kind
                log(f"[Ingest] 已下载原文字幕: {caption_path.name} ({cap_kind})")
            else:
                log("[Ingest] 该在线视频无自带字幕，将尝试本地 Whisper 语音识别...")

        meta = {
            "source_type": "url",
            "url": source,
            "title": state.title,
            "description": str(info.get("description") or "")[:1200],
            "uploader": str(info.get("uploader") or ""),
            "video_path": str(video_file),
            "audio_path": str(audio_m4a),
            "caption_path": str(caption_path) if caption_path else "",
            "width": state.width,
            "height": state.height,
            "duration_ms": state.duration_ms,
        }
    else:
        # Local video file
        local_path = Path(source)
        if not local_path.is_file():
            raise FileNotFoundError(f"找不到本地视频文件: {source}")

        state.source_type = "local"
        state.title = local_path.stem
        state.safe_stem = sanitize_filename(local_path.stem)
        progress(0.15, "正在探测本地视频流信息...")
        log(f"[Ingest] 本地视频: {local_path}")

        v_probe = probe_media(local_path)
        state.width = int(v_probe.get("width") or 1920)
        state.height = int(v_probe.get("height") or 1080)
        state.duration_ms = int(v_probe.get("duration_ms") or 0)
        state.chapters = [
            Chapter(title=c["title"], start_ms=c["start_ms"], end_ms=c["end_ms"])
            for c in v_probe.get("chapters", [])
        ]

        progress(0.35, "正在提取原声音轨...")
        audio_m4a = job_dir / "source_orig.m4a"
        _extract_audio_to_m4a(local_path, audio_m4a)

        # Look for captions: explicit -> sibling file -> embedded -> Whisper ASR
        if cfg.external_subtitle and Path(cfg.external_subtitle).is_file():
            ext_sub = Path(cfg.external_subtitle)
            caption_path = job_dir / f"source_caption{ext_sub.suffix.lower()}"
            shutil.copy2(ext_sub, caption_path)
            state.caption_source = "external"
            log(f"[Ingest] 使用外挂字幕: {ext_sub.name}")
        else:
            for ext in (".json3", ".srt", ".vtt"):
                sib = local_path.with_suffix(ext)
                if sib.is_file():
                    caption_path = job_dir / f"source_caption{ext}"
                    shutil.copy2(sib, caption_path)
                    state.caption_source = "external"
                    log(f"[Ingest] 自动发现同名字幕: {sib.name}")
                    break

        if caption_path is None and v_probe.get("subtitle_streams"):
            emb_srt = job_dir / "source_caption.srt"
            if _extract_embedded_subtitle(local_path, emb_srt):
                caption_path = emb_srt
                state.caption_source = "embedded"
                log("[Ingest] 已提取视频内封字幕轨。")

        meta = {
            "source_type": "local",
            "title": state.title,
            "description": "",
            "uploader": "",
            "video_path": str(local_path),
            "audio_path": str(audio_m4a),
            "caption_path": str(caption_path) if caption_path else "",
            "width": state.width,
            "height": state.height,
            "duration_ms": state.duration_ms,
        }

    # If still no captions, invoke optional local faster-whisper ASR
    if not meta.get("caption_path"):
        from app.core.asr import transcribe_with_whisper

        whisper_json = job_dir / "source_caption.whisper.json"
        progress(0.88, f"未检测到字幕，启动本地 Whisper ({cfg.asr_model}) 语音识别...")
        detected_lang = transcribe_with_whisper(
            audio_path=Path(meta["audio_path"]),
            output_json=whisper_json,
            model_size=cfg.asr_model,
            log=log,
            progress=lambda p, m: progress(0.88 + 0.11 * p, m),
            cancel_check=cancel_check,
        )
        if detected_lang:
            state.source_lang = detected_lang
        state.caption_source = "whisper"
        meta["caption_path"] = str(whisper_json)

    (job_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    progress(1.0, "媒体与字幕获取完成")
    return meta
