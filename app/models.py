from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


STAGE_ORDER = [
    "ingest",
    "segment",
    "translate",
    "tts_align",
    "subtitles",
    "mux",
]

STAGE_LABELS = {
    "ingest": "1. 获取视频与音轨",
    "segment": "2. 语义分句重组",
    "translate": "3. 语境精翻与术语校对",
    "tts_align": "4. 中文配音与时间轴对齐",
    "subtitles": "5. 生成硬字幕与独立 SRT",
    "mux": "6. 画面压制与双音轨封装",
}


@dataclass
class WordTiming:
    word: str
    start_ms: int
    end_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {"word": self.word, "start_ms": self.start_ms, "end_ms": self.end_ms}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WordTiming":
        return cls(
            word=str(data.get("word", "")),
            start_ms=int(data.get("start_ms", 0)),
            end_ms=int(data.get("end_ms", 0)),
        )


@dataclass
class Chapter:
    title: str
    start_ms: int
    end_ms: int
    title_zh: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "title_zh": self.title_zh,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chapter":
        return cls(
            title=str(data.get("title", "")),
            title_zh=str(data.get("title_zh", "")),
            start_ms=int(data.get("start_ms", 0)),
            end_ms=int(data.get("end_ms", 0)),
        )


@dataclass
class Segment:
    id: int
    start_ms: int
    end_ms: int
    slot_ms: int = 0
    chapter: str = ""
    text_src: str = ""
    tts_text: str = ""
    sub_text: str = ""
    raw_tts_ms: int = 0
    speed_ratio: float = 1.0
    actual_start_ms: int = 0
    actual_end_ms: int = 0
    src_words: list[WordTiming] = field(default_factory=list)
    tts_words: list[WordTiming] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "chapter": self.chapter,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "slot_ms": self.slot_ms,
            "text_src": self.text_src,
            "tts_text": self.tts_text,
            "sub_text": self.sub_text,
            "raw_tts_ms": self.raw_tts_ms,
            "speed_ratio": round(float(self.speed_ratio), 4),
            "actual_start_ms": self.actual_start_ms,
            "actual_end_ms": self.actual_end_ms,
            "src_words": [w.to_dict() for w in self.src_words],
            "tts_words": [w.to_dict() for w in self.tts_words],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Segment":
        return cls(
            id=int(data.get("id", 0)),
            chapter=str(data.get("chapter", "")),
            start_ms=int(data.get("start_ms", 0)),
            end_ms=int(data.get("end_ms", 0)),
            slot_ms=int(data.get("slot_ms", 0)),
            text_src=str(data.get("text_src", "")),
            tts_text=str(data.get("tts_text", "")),
            sub_text=str(data.get("sub_text", "")),
            raw_tts_ms=int(data.get("raw_tts_ms", 0)),
            speed_ratio=float(data.get("speed_ratio", 1.0)),
            actual_start_ms=int(data.get("actual_start_ms", 0)),
            actual_end_ms=int(data.get("actual_end_ms", 0)),
            src_words=[WordTiming.from_dict(w) for w in data.get("src_words", [])],
            tts_words=[WordTiming.from_dict(w) for w in data.get("tts_words", [])],
        )


@dataclass
class JobConfig:
    input_source: str = ""
    output_dir: str = "output"
    external_subtitle: str = ""
    translate_mode: str = "auto"  # "auto" | "skip" | "translate"
    translation_engine: str = ""  # "" (follow config.json) | "llm" | "free"
    run_mode: str = "auto"  # "auto" | "pause_review"
    voice: str = "zh-CN-YunyangNeural"
    voice_rate: str = "+0%"
    max_speed: float = 1.28
    auto_compress_overlong: bool = True
    subtitle_mode: str = "hard_zh"  # "hard_zh" | "hard_bilingual" | "soft_zh" | "none"
    font_name: str = "Microsoft YaHei"
    font_size: int = 48
    margin_v: int = 48
    audio_mode: str = "dual"  # "dual" | "zh_only" | "mix_duck"
    max_height: int = 1080  # 0 = original best
    video_encoder: str = "auto"  # "auto" | "nvenc" | "libx264"
    translate_chapters: bool = True
    glossary_name: str = "Blender / 3D 渲染"
    asr_model: str = "small"
    proxy: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class JobState:
    job_id: str
    job_dir: str
    title: str = ""
    safe_stem: str = ""
    source_type: str = "url"  # "url" | "local"
    source_input: str = ""
    duration_ms: int = 0
    width: int = 1920
    height: int = 1080
    source_lang: str = "en"
    caption_source: str = ""  # "manual" | "auto" | "external" | "embedded" | "whisper"
    external_subtitle_sig: str = ""
    translate_mode_used: str = ""
    translation_engine_used: str = ""
    translation_skipped: bool = False
    chapters: list[Chapter] = field(default_factory=list)
    completed_stages: list[str] = field(default_factory=list)
    output_mp4: str = ""
    output_srt: str = ""
    alignment_stats: dict[str, Any] = field(default_factory=dict)
    verify_report: dict[str, Any] = field(default_factory=dict)
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def mark_stage_done(self, stage: str) -> None:
        if stage not in self.completed_stages:
            self.completed_stages.append(stage)
        self.updated_at = datetime.now().isoformat(timespec="seconds")

    def invalidate_from(self, stage: str) -> None:
        if stage in STAGE_ORDER:
            idx = STAGE_ORDER.index(stage)
            self.completed_stages = [
                s for s in self.completed_stages if s in STAGE_ORDER and STAGE_ORDER.index(s) < idx
            ]
        self.updated_at = datetime.now().isoformat(timespec="seconds")

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_dir": self.job_dir,
            "title": self.title,
            "safe_stem": self.safe_stem,
            "source_type": self.source_type,
            "source_input": self.source_input,
            "duration_ms": self.duration_ms,
            "width": self.width,
            "height": self.height,
            "source_lang": self.source_lang,
            "caption_source": self.caption_source,
            "external_subtitle_sig": self.external_subtitle_sig,
            "translate_mode_used": self.translate_mode_used,
            "translation_engine_used": self.translation_engine_used,
            "translation_skipped": self.translation_skipped,
            "chapters": [c.to_dict() for c in self.chapters],
            "completed_stages": list(self.completed_stages),
            "output_mp4": self.output_mp4,
            "output_srt": self.output_srt,
            "alignment_stats": self.alignment_stats,
            "verify_report": self.verify_report,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobState":
        return cls(
            job_id=str(data.get("job_id", "")),
            job_dir=str(data.get("job_dir", "")),
            title=str(data.get("title", "")),
            safe_stem=str(data.get("safe_stem", "")),
            source_type=str(data.get("source_type", "url")),
            source_input=str(data.get("source_input", "")),
            duration_ms=int(data.get("duration_ms", 0)),
            width=int(data.get("width", 1920)),
            height=int(data.get("height", 1080)),
            source_lang=str(data.get("source_lang", "en")),
            caption_source=str(data.get("caption_source", "")),
            external_subtitle_sig=str(data.get("external_subtitle_sig", "")),
            translate_mode_used=str(data.get("translate_mode_used", "")),
            translation_engine_used=str(data.get("translation_engine_used", "")),
            translation_skipped=bool(data.get("translation_skipped", False)),
            chapters=[Chapter.from_dict(c) for c in data.get("chapters", [])],
            completed_stages=list(data.get("completed_stages", [])),
            output_mp4=str(data.get("output_mp4", "")),
            output_srt=str(data.get("output_srt", "")),
            alignment_stats=dict(data.get("alignment_stats", {})),
            verify_report=dict(data.get("verify_report", {})),
            updated_at=str(data.get("updated_at", "")),
        )
