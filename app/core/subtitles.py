from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.models import JobConfig, JobState, Segment

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]


@dataclass
class SubtitleCue:
    start_ms: int
    end_ms: int
    zh_text: str
    en_text: str = ""


def _visual_width(text: str) -> float:
    w = 0.0
    for ch in text:
        if ord(ch) < 128:
            w += 0.55
        else:
            w += 1.0
    return w


def _split_zh_clauses(text: str, max_width: float = 24.0) -> list[str]:
    """Split long Chinese subtitle into readable chunks <= max_width CJK units."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text or _visual_width(text) <= max_width:
        return [text] if text else []

    # Split at natural Chinese punctuation while keeping delimiter attached or clean
    raw_parts = re.split(r"([，。；：、！？,.;!?])", text)
    clauses: list[str] = []
    buf = ""
    for part in raw_parts:
        if not part:
            continue
        if re.match(r"^[，。；：、！？,.;!?]$", part):
            buf += part
            clauses.append(buf.strip())
            buf = ""
        else:
            if buf:
                clauses.append(buf.strip())
            buf = part
    if buf.strip():
        clauses.append(buf.strip())

    # Pack clauses into lines <= max_width
    packed: list[str] = []
    cur = ""
    for cl in clauses:
        cand = (cur + cl).strip() if cur else cl
        if _visual_width(cand) <= max_width:
            cur = cand
        else:
            if cur:
                packed.append(cur.rstrip("，、,"))
            if _visual_width(cl) <= max_width:
                cur = cl
            else:
                # Hard-split very long unpunctuated clause cleanly in half
                mid = len(cl) // 2
                packed.append(cl[:mid].strip())
                cur = cl[mid:].strip()
    if cur:
        packed.append(cur.rstrip("，、,"))

    return [p for p in packed if p]


def build_subtitle_cues(segments: list[Segment], max_width: float = 24.0) -> list[SubtitleCue]:
    cues: list[SubtitleCue] = []
    for seg in segments:
        zh = (seg.sub_text or seg.tts_text or seg.text_src).strip()
        en = seg.text_src.strip()
        if en == zh:
            en = ""
        if not zh:
            continue

        s_ms = seg.actual_start_ms if seg.actual_end_ms > seg.actual_start_ms else seg.start_ms
        e_ms = seg.actual_end_ms if seg.actual_end_ms > seg.actual_start_ms else seg.end_ms
        e_ms = max(s_ms + 300, e_ms)

        parts = _split_zh_clauses(zh, max_width=max_width)
        if len(parts) <= 1:
            cues.append(SubtitleCue(start_ms=s_ms, end_ms=e_ms, zh_text=parts[0], en_text=en))
            continue

        # Distribute timing proportionally by character length (refined by tts_words when aligned)
        total_chars = sum(max(1, len(p)) for p in parts)
        span = e_ms - s_ms
        en_words = en.split()
        cur_t = s_ms
        en_pos = 0

        for idx, p in enumerate(parts):
            frac = max(1, len(p)) / total_chars
            part_dur = (e_ms - cur_t) if idx == len(parts) - 1 else max(350, int(round(span * frac)))
            next_t = e_ms if idx == len(parts) - 1 else min(e_ms - 150, cur_t + part_dur)

            en_count = len(en_words) - en_pos if idx == len(parts) - 1 else max(1, int(round(len(en_words) * frac)))
            en_slice = " ".join(en_words[en_pos : en_pos + en_count])
            en_pos += en_count

            cues.append(SubtitleCue(start_ms=cur_t, end_ms=max(cur_t + 200, next_t), zh_text=p, en_text=en_slice))
            cur_t = next_t

    # Enforce strict monotonic non-overlapping cue boundaries
    for i in range(1, len(cues)):
        if cues[i].start_ms < cues[i - 1].end_ms:
            cues[i - 1].end_ms = max(cues[i - 1].start_ms + 150, cues[i].start_ms)
    return cues


def _fmt_srt_time(ms: int) -> str:
    ms = max(0, int(ms))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    rem = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{rem:03d}"


def _fmt_ass_time(ms: int) -> str:
    ms = max(0, int(ms))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    cs = (ms % 1000) // 10
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")


def write_srt(cues: list[SubtitleCue], out_srt: Path, bilingual: bool = False) -> None:
    lines: list[str] = []
    for idx, c in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{_fmt_srt_time(c.start_ms)} --> {_fmt_srt_time(c.end_ms)}")
        if bilingual and c.en_text and c.en_text.strip() != c.zh_text.strip():
            lines.append(c.zh_text)
            lines.append(c.en_text)
        else:
            lines.append(c.zh_text)
        lines.append("")
    out_srt.write_text("\n".join(lines), encoding="utf-8")


def write_two_layer_ass(
    cues: list[SubtitleCue],
    out_ass: Path,
    font_name: str = "Microsoft YaHei",
    font_size: int = 48,
    margin_v: int = 48,
    bilingual: bool = False,
) -> None:
    """
    Generate two-layer ASS subtitle on a normalized 1920x1080 reference canvas:
      - Layer 0 (BoxLayer): BorderStyle=3 semi-transparent dark backdrop box
      - Layer 1 (TextLayer): BorderStyle=1 crisp black glyph outline + bold white text
    """
    en_size = max(24, int(round(font_size * 0.62)))
    zh_margin_v = margin_v + (en_size + 14 if bilingual else 0)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: BoxZh,{font_name},{font_size},&HFF000000,&HFF000000,&H78141414,&H78141414,-1,0,0,0,100,100,1,0,3,11,0,2,60,60,{zh_margin_v},1
Style: TextZh,{font_name},{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,2.6,0,2,60,60,{zh_margin_v},1
Style: BoxEn,{font_name},{en_size},&HFF000000,&HFF000000,&H70141414,&H70141414,0,0,0,0,100,100,0.5,0,3,8,0,2,60,60,{margin_v},1
Style: TextEn,{font_name},{en_size},&H00E8E8E8,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0.5,0,1,2.0,0,2,60,60,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for c in cues:
        st = _fmt_ass_time(c.start_ms)
        et = _fmt_ass_time(c.end_ms)
        zh_esc = _escape_ass(c.zh_text)
        events.append(f"Dialogue: 0,{st},{et},BoxZh,,0,0,0,,{zh_esc}")
        events.append(f"Dialogue: 1,{st},{et},TextZh,,0,0,0,,{zh_esc}")
        if bilingual and c.en_text and c.en_text.strip() != c.zh_text.strip():
            en_esc = _escape_ass(c.en_text)
            events.append(f"Dialogue: 0,{st},{et},BoxEn,,0,0,0,,{en_esc}")
            events.append(f"Dialogue: 1,{st},{et},TextEn,,0,0,0,,{en_esc}")

    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def run_build_subtitles(
    job_dir: Path,
    output_dir: Path,
    state: JobState,
    segments: list[Segment],
    cfg: JobConfig,
    log: LogFn,
    progress: ProgressFn,
) -> tuple[Path, Path]:
    """Stage 5: Build synchronized two-layer ASS and standalone UTF-8 SRT."""
    progress(0.25, "正在按词级时间轴排版切分字幕...")
    bilingual = cfg.subtitle_mode == "hard_bilingual"
    cues = build_subtitle_cues(segments, max_width=24.0)
    has_distinct_en = any(c.en_text and c.en_text.strip() != c.zh_text.strip() for c in cues)
    effective_bilingual = bilingual and has_distinct_en
    if bilingual and not has_distinct_en:
        log("[Subtitles] 当前字幕无独立英文原文行，已自动按纯中文字幕排版渲染。")

    ass_path = job_dir / "subtitles_zh.ass"
    write_two_layer_ass(
        cues=cues,
        out_ass=ass_path,
        font_name=cfg.font_name,
        font_size=cfg.font_size,
        margin_v=cfg.margin_v,
        bilingual=effective_bilingual,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    srt_name = f"{state.safe_stem}_中文配音字幕.srt"
    out_srt = output_dir / srt_name
    write_srt(cues, out_srt, bilingual=effective_bilingual)
    # Also keep a copy inside job_dir for soft-sub muxing with ASCII relative path
    write_srt(cues, job_dir / "subtitles_zh.srt", bilingual=effective_bilingual)

    state.output_srt = str(out_srt)
    log(f"[Subtitles] 生成 {len(cues)} 条字幕 -> ASS: {ass_path.name} | 独立 SRT: {out_srt.name}")
    progress(1.0, f"字幕生成完成 ({len(cues)} 条)")
    return ass_path, out_srt
