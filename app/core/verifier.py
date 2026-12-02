from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from app.env import probe_media
from app.models import JobConfig, JobState

LogFn = Callable[[str], None]


def verify_outputs(state: JobState, cfg: JobConfig, log: LogFn) -> dict[str, Any]:
    """Verify final MP4 streams, duration alignment, chapters, and standalone SRT."""
    report: dict[str, Any] = {"ok": True, "checks": [], "warnings": []}

    mp4_path = Path(state.output_mp4)
    if not mp4_path.is_file() or mp4_path.stat().st_size < 1024:
        report["ok"] = False
        report["warnings"].append("成品 MP4 文件不存在或体积异常。")
        return report

    info = probe_media(mp4_path)
    v_count = len(info.get("video_streams", []))
    a_count = len(info.get("audio_streams", []))
    ch_count = len(info.get("chapters", []))
    out_dur = int(info.get("duration_ms", 0))

    expected_audio = 2 if cfg.audio_mode == "dual" else 1
    dur_diff_s = abs(out_dur - state.duration_ms) / 1000.0 if state.duration_ms > 0 else 0.0

    report["checks"].append(f"视频流: {v_count} 路 ({info.get('width')}x{info.get('height')})")
    report["checks"].append(f"音频流: {a_count} 路 (预期 {expected_audio} 路)")
    report["checks"].append(f"时长: {out_dur/1000:.2f}s (与原片偏差 {dur_diff_s:.2f}s)")
    if state.chapters:
        report["checks"].append(f"章节标记: {ch_count}/{len(state.chapters)}")

    if v_count < 1:
        report["ok"] = False
        report["warnings"].append("未检测到有效视频流。")
    if a_count < expected_audio:
        report["warnings"].append(f"音频流数量 ({a_count}) 少于预期 ({expected_audio})。")
    if state.duration_ms > 0 and dur_diff_s > 2.0:
        report["warnings"].append(f"成片时长偏差较大: {dur_diff_s:.2f}s。")

    srt_path = Path(state.output_srt)
    if srt_path.is_file():
        text = srt_path.read_text(encoding="utf-8")
        cue_count = text.count(" --> ")
        report["checks"].append(f"独立 SRT: {srt_path.name} ({cue_count} 条字幕, UTF-8)")
        if cue_count == 0:
            report["warnings"].append("独立 SRT 文件内未包含有效字幕条。")
    else:
        report["warnings"].append("未找到独立 SRT 文件。")

    state.verify_report = report
    status_str = "通过" if report["ok"] and not report["warnings"] else "完成（含提醒）"
    log(f"[Verify] 成品自检{status_str}: " + " | ".join(report["checks"]))
    for w in report["warnings"]:
        log(f"[Verify] 提醒: {w}")
    return report
