from __future__ import annotations

import array
import asyncio
import hashlib
import json
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any, Callable

from app.core.translator import can_use_llm, compress_segments_with_llm
from app.env import get_ffmpeg_exe, subprocess_no_window_kwargs
from app.models import JobConfig, JobState, Segment, WordTiming

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]

SAMPLE_RATE = 48000
CHANNELS = 2
SAMPLE_WIDTH = 2  # int16
BYTES_PER_FRAME = CHANNELS * SAMPLE_WIDTH
SILENCE_THRESHOLD = 260  # ~ -42 dBFS for int16


def _tts_cache_key(voice: str, rate: str, text: str) -> str:
    raw = f"{voice}|{rate}|{text.strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


async def _synthesize_one_edge_tts(
    text: str,
    voice: str,
    rate: str,
    out_mp3: Path,
    out_words_json: Path,
    proxy: str = "",
) -> list[WordTiming]:
    import edge_tts  # type: ignore

    kwargs: dict[str, Any] = {"text": text, "voice": voice, "rate": rate}
    if proxy.strip():
        kwargs["proxy"] = proxy.strip()

    # edge-tts v7 supports boundary="WordBoundary"
    try:
        comm = edge_tts.Communicate(**kwargs, boundary="WordBoundary")
    except TypeError:
        comm = edge_tts.Communicate(**kwargs)

    words: list[WordTiming] = []
    audio_bytes = bytearray()
    async for chunk in comm.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio_bytes.extend(chunk["data"])
        elif ctype in ("WordBoundary", "SentenceBoundary"):
            off_ms = int(chunk.get("offset", 0)) // 10000
            dur_ms = int(chunk.get("duration", 0)) // 10000
            w_text = str(chunk.get("text") or "").strip()
            if w_text:
                words.append(WordTiming(word=w_text, start_ms=off_ms, end_ms=off_ms + max(dur_ms, 50)))

    if not audio_bytes:
        raise RuntimeError(f"Edge-TTS 返回空音频: {text[:30]}")

    out_mp3.write_bytes(bytes(audio_bytes))
    out_words_json.write_text(
        json.dumps([w.to_dict() for w in words], ensure_ascii=False),
        encoding="utf-8",
    )
    return words


def preview_voice_to_file(voice: str, rate: str, out_mp3: Path, proxy: str = "") -> Path:
    sample_text = "你好，这是视频中文化配音工具的音色试听效果，语速自然清晰，适合技术教程讲解。"
    words_tmp = out_mp3.with_suffix(".words.json")
    asyncio.run(_synthesize_one_edge_tts(sample_text, voice, rate, out_mp3, words_tmp, proxy=proxy))
    if words_tmp.exists():
        words_tmp.unlink(missing_ok=True)
    return out_mp3


async def _batch_synthesize(
    segments: list[Segment],
    cache_dir: Path,
    voice: str,
    rate: str,
    proxy: str,
    log: LogFn,
    progress: ProgressFn,
    cancel_check: Callable[[], bool],
    concurrency: int = 4,
) -> dict[int, tuple[Path, list[WordTiming]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    results: dict[int, tuple[Path, list[WordTiming]]] = {}
    total = len(segments)
    done_count = 0
    cache_hits = 0

    async def worker(seg: Segment) -> None:
        nonlocal done_count, cache_hits
        if cancel_check():
            raise InterruptedError("任务已取消")
        text = (seg.tts_text or seg.sub_text or seg.text_src).strip()
        if not text:
            text = "。"
        key = _tts_cache_key(voice, rate, text)
        mp3_path = cache_dir / f"{key}.mp3"
        words_path = cache_dir / f"{key}.words.json"

        if mp3_path.is_file() and mp3_path.stat().st_size > 200 and words_path.is_file():
            try:
                w_data = json.loads(words_path.read_text(encoding="utf-8"))
                words = [WordTiming.from_dict(w) for w in w_data]
                results[seg.id] = (mp3_path, words)
                cache_hits += 1
                done_count += 1
                progress(done_count / max(total, 1), f"语音合成 {done_count}/{total} (缓存命中 {cache_hits})")
                return
            except Exception:
                pass

        async with sem:
            last_exc: Exception | None = None
            for attempt in range(4):
                if cancel_check():
                    raise InterruptedError("任务已取消")
                try:
                    words = await _synthesize_one_edge_tts(text, voice, rate, mp3_path, words_path, proxy=proxy)
                    results[seg.id] = (mp3_path, words)
                    done_count += 1
                    progress(done_count / max(total, 1), f"语音合成 {done_count}/{total}")
                    return
                except Exception as exc:
                    last_exc = exc
                    await asyncio.sleep(1.2 * (attempt + 1))
            raise RuntimeError(f"句 #{seg.id} Edge-TTS 合成失败: {last_exc}")

    tasks = [asyncio.create_task(worker(s)) for s in segments]
    await asyncio.gather(*tasks)
    if cache_hits > 0:
        log(f"[TTS] 本次合成共 {total} 句，其中命中增量缓存 {cache_hits} 句。")
    return results


def _build_atempo_filter(speed: float) -> str:
    """Build chained FFmpeg atempo filter supporting any speed >= 0.5."""
    filters: list[str] = []
    rem = max(0.5, float(speed))
    while rem > 2.0:
        filters.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        filters.append("atempo=0.5")
        rem /= 0.5
    filters.append(f"atempo={rem:.5f}")
    return ",".join(filters)


def _decode_to_pcm_samples(mp3_path: Path, speed: float = 1.0) -> array.array:
    """Decode audio via FFmpeg to 48kHz stereo signed 16-bit PCM array('h')."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(mp3_path)]
    if abs(speed - 1.0) > 0.005:
        cmd.extend(["-filter:a", _build_atempo_filter(speed)])
    cmd.extend(["-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS), "-f", "s16le", "pipe:1"])
    res = subprocess.run(cmd, capture_output=True, **subprocess_no_window_kwargs())
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg 解码音频失败 ({mp3_path.name}): {res.stderr.decode('utf-8', 'replace')}")
    samples = array.array("h")
    samples.frombytes(res.stdout)
    return samples


def trim_silence_pcm(
    samples: array.array,
    threshold: int = SILENCE_THRESHOLD,
    pad_ms: int = 25,
) -> tuple[array.array, int]:
    """Trim leading/trailing silence from 48kHz stereo PCM. Returns (trimmed, lead_trim_ms)."""
    n_frames = len(samples) // CHANNELS
    if n_frames == 0:
        return samples, 0

    step = 48  # 1ms stride for fast scanning
    first_frame = 0
    found = False
    for f in range(0, n_frames, step):
        idx = f * CHANNELS
        if abs(samples[idx]) >= threshold or abs(samples[idx + 1]) >= threshold:
            first_frame = f
            found = True
            break
    if not found:
        return samples, 0

    last_frame = n_frames - 1
    for f in range(n_frames - 1, first_frame, -step):
        idx = f * CHANNELS
        if abs(samples[idx]) >= threshold or abs(samples[idx + 1]) >= threshold:
            last_frame = f
            break

    pad_frames = int(SAMPLE_RATE * pad_ms / 1000)
    start_f = max(0, first_frame - pad_frames)
    end_f = min(n_frames, last_frame + pad_frames + 1)
    lead_trim_ms = int(round(start_f * 1000 / SAMPLE_RATE))
    return samples[start_f * CHANNELS : end_f * CHANNELS], lead_trim_ms


def _apply_edge_fades(samples: array.array, fade_ms: int = 10) -> None:
    n_frames = len(samples) // CHANNELS
    fade_frames = min(int(SAMPLE_RATE * fade_ms / 1000), n_frames // 4)
    if fade_frames <= 1:
        return
    for i in range(fade_frames):
        gain = i / fade_frames
        li = i * CHANNELS
        samples[li] = int(samples[li] * gain)
        samples[li + 1] = int(samples[li + 1] * gain)
        ri = (n_frames - 1 - i) * CHANNELS
        samples[ri] = int(samples[ri] * gain)
        samples[ri + 1] = int(samples[ri + 1] * gain)


def _init_silent_wav(wav_path: Path, total_frames: int) -> None:
    """Pre-allocate a silent 48kHz stereo 16-bit WAV file on disk with minimal RAM."""
    data_size = total_frames * BYTES_PER_FRAME
    with open(wav_path, "wb") as f:
        # Standard 44-byte WAV PCM header
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_size))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, CHANNELS, SAMPLE_RATE, SAMPLE_RATE * BYTES_PER_FRAME, BYTES_PER_FRAME, 16))
        f.write(b"data")
        f.write(struct.pack("<I", data_size))
        chunk = b"\x00" * (1024 * 1024)
        remaining = data_size
        while remaining > 0:
            to_write = min(remaining, len(chunk))
            f.write(chunk[:to_write])
            remaining -= to_write


def _write_pcm_into_wav(wav_path: Path, start_frame: int, samples: array.array, total_frames: int) -> None:
    if start_frame >= total_frames:
        return
    n_frames = len(samples) // CHANNELS
    max_frames = min(n_frames, total_frames - start_frame)
    if max_frames <= 0:
        return
    byte_offset = 44 + start_frame * BYTES_PER_FRAME
    raw = samples[: max_frames * CHANNELS].tobytes()
    with open(wav_path, "r+b") as f:
        f.seek(byte_offset)
        f.write(raw)


def _normalize_to_m4a(wav_path: Path, out_m4a: Path) -> None:
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        str(SAMPLE_RATE),
        str(out_m4a),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, **subprocess_no_window_kwargs())
    if res.returncode != 0:
        raise RuntimeError(f"中文母带响度均衡失败: {res.stderr.strip()}")


def _mix_with_ducked_original(dub_m4a: Path, orig_m4a: Path, out_m4a: Path) -> None:
    ffmpeg = get_ffmpeg_exe()
    filter_complex = (
        "[0:a]volume=0.14[bg];"
        "[bg][1:a]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[ducked];"
        "[ducked][1:a]amix=inputs=2:duration=longest:normalize=0[out]"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(orig_m4a),
        "-i",
        str(dub_m4a),
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        str(SAMPLE_RATE),
        str(out_m4a),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, **subprocess_no_window_kwargs())
    if res.returncode != 0:
        raise RuntimeError(f"背景原声压低混音失败: {res.stderr.strip()}")


def run_tts_and_align(
    job_dir: Path,
    state: JobState,
    segments: list[Segment],
    cfg: JobConfig,
    trans_cfg: dict[str, Any],
    glossary: dict[str, str],
    log: LogFn,
    progress: ProgressFn,
    cancel_check: Callable[[], bool],
    allow_llm_compress: bool = True,
) -> tuple[list[Segment], dict[str, Any]]:
    """Stage 4: Synthesize Chinese dub with Edge-TTS, align without overlap, and assemble 48kHz master."""
    if not segments:
        raise ValueError("没有可合成配音的句段。")

    cache_dir = job_dir / "tts_cache"
    log(f"[TTS] 使用音色: {cfg.voice} (基础语速 {cfg.voice_rate}, 舒适倍速上限 {cfg.max_speed}x)")

    synth_map = asyncio.run(
        _batch_synthesize(
            segments=segments,
            cache_dir=cache_dir,
            voice=cfg.voice,
            rate=cfg.voice_rate,
            proxy=cfg.proxy,
            log=log,
            progress=lambda p, m: progress(p * 0.45, m),
            cancel_check=cancel_check,
        )
    )

    # First pass: measure raw trimmed duration for each segment
    raw_info: dict[int, tuple[int, int, list[WordTiming]]] = {}
    overlong_segs: list[Segment] = []
    overlong_ratios: dict[int, float] = {}

    for seg in segments:
        mp3_path, words = synth_map[seg.id]
        pcm = _decode_to_pcm_samples(mp3_path, speed=1.0)
        trimmed, lead_ms = trim_silence_pcm(pcm)
        dur_ms = int(round((len(trimmed) // CHANNELS) * 1000 / SAMPLE_RATE))
        shifted_words = [
            WordTiming(
                word=w.word,
                start_ms=max(0, w.start_ms - lead_ms),
                end_ms=max(50, w.end_ms - lead_ms),
            )
            for w in words
        ]
        raw_info[seg.id] = (dur_ms, lead_ms, shifted_words)
        seg.raw_tts_ms = dur_ms

        slot = max(500, seg.slot_ms)
        needed_ratio = dur_ms / slot
        if needed_ratio > cfg.max_speed:
            overlong_segs.append(seg)
            overlong_ratios[seg.id] = needed_ratio

    # Optional automatic LLM compression pass for overlong sentences
    if overlong_segs and cfg.auto_compress_overlong and allow_llm_compress and can_use_llm(trans_cfg):
        progress(0.50, f"检测到 {len(overlong_segs)} 句语速超限，自动调用 AI 精简口语...")
        updated = compress_segments_with_llm(
            segments=overlong_segs,
            target_ratios=overlong_ratios,
            trans_cfg=trans_cfg,
            glossary=glossary,
            proxy=cfg.proxy,
            log=log,
        )
        if updated > 0:
            re_map = asyncio.run(
                _batch_synthesize(
                    segments=overlong_segs,
                    cache_dir=cache_dir,
                    voice=cfg.voice,
                    rate=cfg.voice_rate,
                    proxy=cfg.proxy,
                    log=log,
                    progress=lambda p, m: progress(0.50 + p * 0.10, f"重合成精简句 {m}"),
                    cancel_check=cancel_check,
                )
            )
            for seg in overlong_segs:
                synth_map[seg.id] = re_map[seg.id]
                mp3_path, words = synth_map[seg.id]
                pcm = _decode_to_pcm_samples(mp3_path, speed=1.0)
                trimmed, lead_ms = trim_silence_pcm(pcm)
                dur_ms = int(round((len(trimmed) // CHANNELS) * 1000 / SAMPLE_RATE))
                shifted_words = [
                    WordTiming(
                        word=w.word,
                        start_ms=max(0, w.start_ms - lead_ms),
                        end_ms=max(50, w.end_ms - lead_ms),
                    )
                    for w in words
                ]
                raw_info[seg.id] = (dur_ms, lead_ms, shifted_words)
                seg.raw_tts_ms = dur_ms
    elif overlong_segs and cfg.auto_compress_overlong and not allow_llm_compress:
        log("[TTS] 跳过翻译模式下已保留原始中文字幕文案（不调用 AI 改写），超速句将仅通过音频变速平滑对齐。")

    # Compute exact zero-overlap timeline & assemble 48kHz master WAV
    total_ms = max(state.duration_ms, segments[-1].end_ms + 1000)
    total_frames = int(round(total_ms * SAMPLE_RATE / 1000))
    master_wav = job_dir / "dub_master_48k.wav"
    progress(0.62, "正在构建 48kHz 无漂移静音母带...")
    _init_silent_wav(master_wav, total_frames)

    prev_end_ms = 0
    over_threshold_ids: list[int] = []
    speeds: list[float] = []
    overlaps = 0

    for idx, seg in enumerate(segments):
        if cancel_check():
            raise InterruptedError("任务已取消")

        raw_dur_ms, _lead_ms, shifted_words = raw_info[seg.id]
        mp3_path, _ = synth_map[seg.id]

        start_ms = max(seg.start_ms, prev_end_ms + 60) if idx > 0 else max(0, seg.start_ms)
        if idx + 1 < len(segments):
            next_seg = segments[idx + 1]
            # Allow tiny elastic borrow (+180ms) if next segment has comfortable slack
            next_raw = raw_info[next_seg.id][0]
            next_slack = max(0, next_seg.slot_ms - next_raw)
            borrow = min(180, next_slack // 2) if raw_dur_ms > max(400, next_seg.start_ms - start_ms - 80) else 0
            window_ms = max(450, next_seg.start_ms + borrow - start_ms - 80)
        else:
            window_ms = max(600, total_ms - start_ms - 40)

        if raw_dur_ms <= window_ms:
            speed = 1.0
        else:
            speed = raw_dur_ms / window_ms

        pcm = _decode_to_pcm_samples(mp3_path, speed=speed)
        trimmed, _ = trim_silence_pcm(pcm)
        # Hard clamp PCM to window_ms to mathematically guarantee 0 overlap
        max_frames = int(round(window_ms * SAMPLE_RATE / 1000))
        if (len(trimmed) // CHANNELS) > max_frames:
            trimmed = trimmed[: max_frames * CHANNELS]

        _apply_edge_fades(trimmed, fade_ms=10)
        actual_dur_ms = int(round((len(trimmed) // CHANNELS) * 1000 / SAMPLE_RATE))

        start_frame = int(round(start_ms * SAMPLE_RATE / 1000))
        _write_pcm_into_wav(master_wav, start_frame, trimmed, total_frames)

        seg.speed_ratio = round(speed, 4)
        seg.actual_start_ms = start_ms
        seg.actual_end_ms = start_ms + actual_dur_ms
        # Map word timestamps proportionally into final aligned timeline
        seg.tts_words = [
            WordTiming(
                word=w.word,
                start_ms=start_ms + int(round(w.start_ms / speed)),
                end_ms=min(seg.actual_end_ms, start_ms + int(round(w.end_ms / speed))),
            )
            for w in shifted_words
        ]

        if idx > 0 and seg.actual_start_ms < prev_end_ms:
            overlaps += 1
        prev_end_ms = seg.actual_end_ms
        speeds.append(speed)
        if speed > cfg.max_speed:
            over_threshold_ids.append(seg.id)

        progress(0.62 + 0.26 * ((idx + 1) / len(segments)), f"采样级拼装 {idx+1}/{len(segments)}")

    # Loudness normalization (-16 LUFS)
    progress(0.90, "正在执行 EBU R128 (-16 LUFS) 响度均衡...")
    dub_m4a = job_dir / "dub_zh.m4a"
    _normalize_to_m4a(master_wav, dub_m4a)

    if cfg.audio_mode == "mix_duck":
        orig_m4a = job_dir / "source_orig.m4a"
        if orig_m4a.is_file():
            progress(0.95, "正在压低原声并混合背景音轨...")
            mixed_m4a = job_dir / "dub_mixed.m4a"
            _mix_with_ducked_original(dub_m4a, orig_m4a, mixed_m4a)

    # Clean up large temporary WAV after successful M4A encoding
    master_wav.unlink(missing_ok=True)

    stats = {
        "total_segments": len(segments),
        "avg_speed": round(sum(speeds) / max(len(speeds), 1), 3),
        "max_speed": round(max(speeds) if speeds else 1.0, 3),
        "over_threshold_count": len(over_threshold_ids),
        "over_threshold_ids": over_threshold_ids,
        "overlap_count": overlaps,
        "voice": cfg.voice,
    }
    state.alignment_stats = stats

    (job_dir / "alignment_report.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (job_dir / "segments_zh.json").write_text(
        json.dumps([s.to_dict() for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(
        f"[TTS] 对齐完成 -> 共 {stats['total_segments']} 句 | 平均语速 {stats['avg_speed']}x | "
        f"最高语速 {stats['max_speed']}x | 重叠数 {overlaps}"
    )
    progress(1.0, "配音与母带合成完成")
    return segments, stats
