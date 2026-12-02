from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Callable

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


def parse_srt_or_vtt_words(path: Path) -> list[WordTiming]:
    content = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", content)
    words: list[WordTiming] = []
    ts_re = re.compile(
        r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})"
    )

    last_line_text = ""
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
        text = " ".join(t for t in text_lines if t).strip()
        if not text:
            continue
        # Handle YouTube VTT rolling duplication where new cue starts with previous line
        if last_line_text and text.startswith(last_line_text) and len(text) > len(last_line_text):
            text = text[len(last_line_text) :].strip()
        last_line_text = text

        tokens = [tok for tok in text.split(" ") if tok]
        if not tokens:
            continue
        step = max(40, (end_ms - start_ms) // len(tokens))
        for i, tok in enumerate(tokens):
            ws = start_ms + i * step
            we = end_ms if i == len(tokens) - 1 else min(end_ms, ws + step)
            words.append(WordTiming(word=tok, start_ms=ws, end_ms=max(ws + 40, we)))
    return words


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
    return text.strip()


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
) -> list[Segment]:
    caption_str = str(meta.get("caption_path") or "")
    if not caption_str or not Path(caption_str).is_file():
        raise FileNotFoundError("未找到原文字幕文件，无法进行分句重组。")

    caption_path = Path(caption_str)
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

    out_path = job_dir / "segments_source.json"
    out_path.write_text(
        json.dumps([s.to_dict() for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"[Segment] 解析 {len(words)} 个词元 -> 重组为 {len(segments)} 条语义完整句段。")
    progress(1.0, f"分句完成 ({len(segments)} 句)")
    return segments
