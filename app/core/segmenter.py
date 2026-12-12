from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.core.translator import _sanitize_tts_text
from app.models import Chapter, JobState, Segment, WordTiming

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]

TERMINAL_PUNCT = (".", "?", "!", "。", "？", "！")
CLAUSE_PUNCT = (",", ";", ":", "，", "；", "：")
SOFT_BREAK_WORDS = {
    "so",
    "now",
    "first",
    "next",
    "then",
    "because",
    "however",
    "but",
    "finally",
    "basically",
    "actually",
}

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
KANA_RE = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")
HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff]")
LATIN_RE = re.compile(r"[A-Za-z]")
CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff，。！？；：、])\s+(?=[\u4e00-\u9fff，。！？；：、])")


@dataclass
class RawCue:
    start_ms: int
    end_ms: int
    lines: list[str]


@dataclass
class SubtitleDetectionResult:
    kind: str  # "zh" | "bilingual_zh" | "non_zh" | "empty"
    is_chinese: bool
    zh_cue_ratio: float
    bilingual_cue_ratio: float
    cjk_chars: int
    kana_hangul_chars: int
    total_cues: int
    reason: str


def _clean_token(text: str) -> str:
    t = html.unescape(text)
    t = re.sub(r"<[^>]+>", "", t)
    t = t.replace("\u200b", "").replace("\ufeff", "")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def parse_json3_words(path: Path) -> list[WordTiming]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_words: list[WordTiming] = []
    events = data.get("events") or []

    for ev in events:
        segs = ev.get("segs")
        if not segs:
            continue
        ev_start = int(ev.get("tStartMs") or 0)
        ev_dur = int(ev.get("dDurationMs") or 0)
        ev_end = ev_start + max(ev_dur, 200)

        ev_tokens: list[tuple[str, int]] = []
        for s in segs:
            txt = _clean_token(str(s.get("utf8") or ""))
            if not txt:
                continue
            off = int(s.get("tOffsetMs") or 0)
            # Split multi-word segs into individual words preserving offset
            parts = txt.split(" ")
            for i, p in enumerate(parts):
                p = p.strip()
                if p:
                    ev_tokens.append((p, ev_start + off + i * 30))

        for idx, (tok, t_ms) in enumerate(ev_tokens):
            if idx + 1 < len(ev_tokens):
                w_end = max(t_ms + 80, ev_tokens[idx + 1][1])
            else:
                w_end = max(t_ms + 120, min(ev_end, t_ms + 900))
            raw_words.append(WordTiming(word=tok, start_ms=t_ms, end_ms=w_end))

    # Deduplicate overlapping rolling caption repeats
    raw_words.sort(key=lambda w: (w.start_ms, w.end_ms))
    deduped: list[WordTiming] = []
    for w in raw_words:
        if deduped:
            prev = deduped[-1]
            if prev.word.lower() == w.word.lower() and abs(w.start_ms - prev.start_ms) < 180:
                continue
            if w.start_ms < prev.end_ms:
                prev.end_ms = max(prev.start_ms + 40, w.start_ms)
        deduped.append(w)
    return deduped


def parse_whisper_json_words(path: Path) -> list[WordTiming]:
    data = json.loads(path.read_text(encoding="utf-8"))
    words: list[WordTiming] = []
    for item in data.get("words") or []:
        txt = _clean_token(str(item.get("word") or ""))
        if not txt:
            continue
        s_ms = int(item.get("start_ms") or 0)
        e_ms = max(s_ms + 50, int(item.get("end_ms") or s_ms + 150))
        words.append(WordTiming(word=txt, start_ms=s_ms, end_ms=e_ms))
    return words


def _parse_ts_ms(ts: str) -> int:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 2:
        h, m, s = 0, int(parts[0]), float(parts[1])
    else:
        h, m, s = int(parts[0]), int(parts[1]), float(parts[2])
    return int(round((h * 3600 + m * 60 + s) * 1000))


def parse_srt_or_vtt_cues(path: Path) -> list[RawCue]:
    """Parse SRT/VTT cue blocks while preserving original timestamps and multi-line structure."""
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", content)
    cues: list[RawCue] = []
    ts_re = re.compile(
        r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})"
    )

    last_single_text = ""
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        ts_idx = -1
        m = None
        for i, ln in enumerate(lines):
            m = ts_re.search(ln)
            if m:
                ts_idx = i
                break
        if ts_idx < 0 or m is None:
            continue

        start_ms = _parse_ts_ms(m.group(1))
        end_ms = max(start_ms + 200, _parse_ts_ms(m.group(2)))
        text_lines = [_clean_token(ln) for ln in lines[ts_idx + 1 :]]
        text_lines = [t for t in text_lines if t]
        if not text_lines:
            continue

        # Handle YouTube VTT rolling duplication where a single-line cue starts with previous line
        if len(text_lines) == 1:
            txt = text_lines[0]
            if last_single_text and txt.startswith(last_single_text) and len(txt) > len(last_single_text):
                txt = txt[len(last_single_text) :].strip()
                if not txt:
                    continue
                text_lines = [txt]
            last_single_text = text_lines[0]
        else:
            last_single_text = ""

        cues.append(RawCue(start_ms=start_ms, end_ms=end_ms, lines=text_lines))
    return cues


def parse_srt_or_vtt_words(path: Path) -> list[WordTiming]:
    words: list[WordTiming] = []
    for cue in parse_srt_or_vtt_cues(path):
        text = " ".join(cue.lines).strip()
        if not text:
            continue
        tokens = [tok for tok in text.split(" ") if tok]
        if not tokens:
            continue
        step = max(40, (cue.end_ms - cue.start_ms) // len(tokens))
        for i, tok in enumerate(tokens):
            ws = cue.start_ms + i * step
            we = cue.end_ms if i == len(tokens) - 1 else min(cue.end_ms, ws + step)
            words.append(WordTiming(word=tok, start_ms=ws, end_ms=max(ws + 40, we)))
    return words


def _classify_line(line: str) -> str:
    cjk = len(CJK_RE.findall(line))
    kana = len(KANA_RE.findall(line))
    hangul = len(HANGUL_RE.findall(line))
    latin = len(LATIN_RE.findall(line))
    if kana > 0 and kana >= cjk * 0.25:
        return "ja"
    if hangul >= 2:
        return "ko"
    if cjk >= 2 or (cjk >= 1 and latin == 0):
        return "zh"
    if latin >= 2 and cjk == 0:
        return "en"
    return "other"


def detect_subtitle_language(caption_path: Path, sample_limit: int = 80) -> SubtitleDetectionResult:
    """Detect whether a subtitle file is already Chinese (pure or bilingual zh+en) without external deps."""
    if not caption_path.is_file():
        return SubtitleDetectionResult("empty", False, 0.0, 0.0, 0, 0, 0, "字幕文件不存在")

    name_low = caption_path.name.lower()
    if name_low.endswith((".srt", ".vtt")):
        cues = parse_srt_or_vtt_cues(caption_path)[:sample_limit]
    else:
        words = load_words_from_caption(caption_path)
        cues = []
        chunk_size = 12
        for i in range(0, len(words), chunk_size):
            grp = words[i : i + chunk_size]
            if not grp:
                continue
            txt = " ".join(w.word for w in grp).strip()
            if txt:
                cues.append(RawCue(start_ms=grp[0].start_ms, end_ms=grp[-1].end_ms, lines=[txt]))
            if len(cues) >= sample_limit:
                break

    if not cues:
        return SubtitleDetectionResult("empty", False, 0.0, 0.0, 0, 0, 0, "未解析到有效字幕条")

    total_cjk = 0
    total_kana = 0
    total_hangul = 0
    zh_cues = 0
    bilingual_cues = 0

    for cue in cues:
        joined = " ".join(cue.lines)
        cue_cjk = len(CJK_RE.findall(joined))
        total_cjk += cue_cjk
        total_kana += len(KANA_RE.findall(joined))
        total_hangul += len(HANGUL_RE.findall(joined))

        line_types = [_classify_line(ln) for ln in cue.lines]
        has_zh = "zh" in line_types or cue_cjk >= 2
        has_en = "en" in line_types
        if has_zh:
            zh_cues += 1
        if len(cue.lines) >= 2 and "zh" in line_types and has_en:
            bilingual_cues += 1

    total_cues = len(cues)
    zh_ratio = zh_cues / total_cues
    bi_ratio = bilingual_cues / total_cues
    kana_hangul = total_kana + total_hangul

    if total_kana >= 5 and total_kana / max(1, total_cjk + total_kana) >= 0.08:
        return SubtitleDetectionResult(
            "non_zh",
            False,
            zh_ratio,
            bi_ratio,
            total_cjk,
            kana_hangul,
            total_cues,
            f"检测到日文假名 ({total_kana} 字)，按非中文字幕处理",
        )
    if total_hangul >= 5 and total_hangul / max(1, total_cjk + total_hangul) >= 0.08:
        return SubtitleDetectionResult(
            "non_zh",
            False,
            zh_ratio,
            bi_ratio,
            total_cjk,
            kana_hangul,
            total_cues,
            f"检测到韩文字符 ({total_hangul} 字)，按非中文字幕处理",
        )

    if bi_ratio >= 0.40 and total_cjk >= 8:
        return SubtitleDetectionResult(
            "bilingual_zh",
            True,
            zh_ratio,
            bi_ratio,
            total_cjk,
            kana_hangul,
            total_cues,
            f"检测到中英双语字幕 (双语条占比 {bi_ratio:.0%}, 汉字 {total_cjk})",
        )
    if zh_ratio >= 0.55 and (total_cjk >= 8 or total_cues <= 3):
        return SubtitleDetectionResult(
            "zh",
            True,
            zh_ratio,
            bi_ratio,
            total_cjk,
            kana_hangul,
            total_cues,
            f"检测到中文字幕 (中文条占比 {zh_ratio:.0%}, 汉字 {total_cjk})",
        )

    return SubtitleDetectionResult(
        "non_zh",
        False,
        zh_ratio,
        bi_ratio,
        total_cjk,
        kana_hangul,
        total_cues,
        f"检测到外语字幕 (中文条占比 {zh_ratio:.0%})",
    )


def load_words_from_caption(caption_path: Path) -> list[WordTiming]:
    name_low = caption_path.name.lower()
    if name_low.endswith(".whisper.json"):
        return parse_whisper_json_words(caption_path)
    if name_low.endswith(".json3") or name_low.endswith(".json"):
        return parse_json3_words(caption_path)
    return parse_srt_or_vtt_words(caption_path)


def _chapter_for_ms(ms: int, chapters: list[Chapter]) -> str:
    for ch in chapters:
        if ch.start_ms <= ms < ch.end_ms:
            return ch.title
    return chapters[-1].title if chapters else ""


def _join_words(words: list[WordTiming]) -> str:
    text = " ".join(w.word for w in words)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = CJK_SPACE_RE.sub("", text)
    return text.strip()


def _join_zh_lines(lines: list[str]) -> str:
    text = " ".join(ln.strip() for ln in lines if ln.strip())
    return CJK_SPACE_RE.sub("", text).strip()


def build_segments_from_cues(
    cues: list[RawCue],
    chapters: list[Chapter],
    duration_ms: int,
    is_bilingual: bool = False,
    min_gap_ms: int = 80,
) -> list[Segment]:
    """Build segments 1:1 from SRT/VTT cues, preserving original timestamps for pre-translated Chinese."""
    if not cues:
        return []

    ordered = sorted(cues, key=lambda c: (c.start_ms, c.end_ms))
    total_ms = max(duration_ms, ordered[-1].end_ms + 500)
    segments: list[Segment] = []

    for idx, cue in enumerate(ordered, start=1):
        s_ms = max(0, cue.start_ms)
        e_ms = max(s_ms + 250, cue.end_ms)
        if idx < len(ordered):
            next_start = ordered[idx].start_ms
            slot_ms = max(500, next_start - s_ms - min_gap_ms)
        else:
            slot_ms = max(800, total_ms - s_ms - min_gap_ms)

        line_types = [_classify_line(ln) for ln in cue.lines]
        has_bi = is_bilingual or ("zh" in line_types and "en" in line_types)
        if has_bi and len(cue.lines) >= 2:
            zh_lines = [ln for ln, lt in zip(cue.lines, line_types) if lt != "en"]
            en_lines = [ln for ln, lt in zip(cue.lines, line_types) if lt == "en"]
            if zh_lines:
                sub_text = _join_zh_lines(zh_lines)
                en_text = " ".join(en_lines).strip()
            else:
                sub_text = _join_zh_lines(cue.lines)
                en_text = ""
        else:
            sub_text = _join_zh_lines(cue.lines)
            en_text = ""

        tts_text = _sanitize_tts_text(sub_text)
        segments.append(
            Segment(
                id=idx,
                chapter=_chapter_for_ms(s_ms, chapters),
                start_ms=s_ms,
                end_ms=e_ms,
                slot_ms=slot_ms,
                text_src=en_text,
                tts_text=tts_text,
                sub_text=sub_text,
            )
        )
    return segments


def build_semantic_segments(
    words: list[WordTiming],
    chapters: list[Chapter],
    duration_ms: int,
    pause_break_ms: int = 650,
    max_seg_ms: int = 10500,
    max_words: int = 28,
    min_gap_ms: int = 80,
) -> list[Segment]:
    """Reconstruct natural spoken sentences from word-level caption tokens."""
    if not words:
        return []

    chapter_cuts = sorted({ch.start_ms for ch in chapters if ch.start_ms > 0})

    def crosses_chapter(prev_ms: int, curr_ms: int) -> bool:
        for cut in chapter_cuts:
            if prev_ms < cut <= curr_ms:
                return True
        return False

    groups: list[list[WordTiming]] = []
    buf: list[WordTiming] = []

    def flush() -> None:
        nonlocal buf
        if buf:
            groups.append(buf)
            buf = []

    for w in words:
        if not buf:
            buf.append(w)
            continue

        prev = buf[-1]
        gap = w.start_ms - prev.end_ms
        buf_dur = w.end_ms - buf[0].start_ms
        prev_word = prev.word.strip()
        curr_low = re.sub(r"[^a-zA-Z]", "", w.word).lower()

        # 1. Hard chapter boundary
        if crosses_chapter(prev.start_ms, w.start_ms):
            flush()
            buf.append(w)
            continue

        # 2. Strong speech pause
        if gap >= pause_break_ms and len(buf) >= 2:
            flush()
            buf.append(w)
            continue

        # 3. Terminal punctuation on previous word (avoid splitting abbreviations like "5.3" or "Mr.")
        if prev_word.endswith(TERMINAL_PUNCT) and not re.match(r"^(Mr|Mrs|Ms|Dr|vs|e\.g|i\.e)\.$", prev_word, re.I):
            if len(buf) >= 3 or gap >= 220:
                flush()
                buf.append(w)
                continue

        # 4. Guardrail for unpunctuated long runs
        if len(buf) >= max_words or buf_dur >= max_seg_ms:
            # Prefer breaking at clause punctuation, soft pause, or discourse marker
            if prev_word.endswith(CLAUSE_PUNCT) or gap >= 260 or curr_low in SOFT_BREAK_WORDS or len(buf) >= max_words + 6:
                flush()
                buf.append(w)
                continue

        buf.append(w)

    flush()

    # Merge tiny orphan fragments (< 2 words and < 700ms) into neighbor if same chapter
    merged: list[list[WordTiming]] = []
    for g in groups:
        g_dur = g[-1].end_ms - g[0].start_ms
        if (
            merged
            and len(g) <= 2
            and g_dur < 700
            and not crosses_chapter(merged[-1][-1].start_ms, g[0].start_ms)
            and (g[0].start_ms - merged[-1][-1].end_ms) < 500
        ):
            merged[-1].extend(g)
        else:
            merged.append(g)

    total_ms = max(duration_ms, merged[-1][-1].end_ms + 500)
    segments: list[Segment] = []
    for idx, g in enumerate(merged, start=1):
        s_ms = g[0].start_ms
        e_ms = max(s_ms + 250, g[-1].end_ms)
        if idx < len(merged):
            next_start = merged[idx][0].start_ms
            slot_ms = max(500, next_start - s_ms - min_gap_ms)
        else:
            slot_ms = max(800, total_ms - s_ms - min_gap_ms)

        segments.append(
            Segment(
                id=idx,
                chapter=_chapter_for_ms(s_ms, chapters),
                start_ms=s_ms,
                end_ms=e_ms,
                slot_ms=slot_ms,
                text_src=_join_words(g),
                src_words=g,
            )
        )
    return segments


def run_segmenter(
    job_dir: Path,
    state: JobState,
    meta: dict[str, object],
    log: LogFn,
    progress: ProgressFn,
    preserve_cues: bool = False,
    is_bilingual: bool = False,
) -> list[Segment]:
    caption_str = str(meta.get("caption_path") or "")
    if not caption_str or not Path(caption_str).is_file():
        raise FileNotFoundError("未找到原文字幕文件，无法进行分句重组。")

    caption_path = Path(caption_str)
    if preserve_cues and caption_path.suffix.lower() in (".srt", ".vtt"):
        progress(0.2, f"解析中文字幕时间轴: {caption_path.name}")
        cues = parse_srt_or_vtt_cues(caption_path)
        if not cues:
            raise ValueError(f"字幕文件 {caption_path.name} 未解析到有效文本内容。")
        progress(0.65, "按原始字幕时间轴构建配音句段...")
        segments = build_segments_from_cues(
            cues=cues,
            chapters=state.chapters,
            duration_ms=state.duration_ms,
            is_bilingual=is_bilingual,
        )
        log(f"[Segment] 已保留原始字幕时间轴 -> 共 {len(segments)} 条句段（不做英文重分句）。")
    else:
        progress(0.2, f"解析字幕词级时间戳: {caption_path.name}")
        words = load_words_from_caption(caption_path)
        if not words:
            raise ValueError(f"字幕文件 {caption_path.name} 未解析到有效文本内容。")

        progress(0.65, "按语义与停顿重组完整句段...")
        segments = build_semantic_segments(
            words=words,
            chapters=state.chapters,
            duration_ms=state.duration_ms,
        )
        if preserve_cues:
            for seg in segments:
                seg.sub_text = seg.text_src
                seg.tts_text = _sanitize_tts_text(seg.text_src)
                seg.text_src = ""
        log(f"[Segment] 解析 {len(words)} 个词元 -> 重组为 {len(segments)} 条语义完整句段。")

    out_path = job_dir / "segments_source.json"
    out_path.write_text(
        json.dumps([s.to_dict() for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    progress(1.0, f"分句完成 ({len(segments)} 句)")
    return segments
