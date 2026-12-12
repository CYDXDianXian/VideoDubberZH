from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any, Callable

from app.config import AppConfigManager, apply_hf_endpoint_env, apply_proxy_env
from app.core.ingest import is_url, run_ingest
from app.core.muxer import run_mux_video
from app.core.segmenter import SubtitleDetectionResult, detect_subtitle_language, run_segmenter
from app.core.subtitles import run_build_subtitles
from app.core.translator import _sanitize_tts_text, run_translation
from app.core.tts_align import run_tts_and_align
from app.core.verifier import verify_outputs
from app.env import sanitize_filename
from app.models import JobConfig, JobState, STAGE_LABELS, STAGE_ORDER, Segment

LogCallback = Callable[[str], None]
StageCallback = Callable[[str, str, float, str], None]  # (stage_key, status, frac, msg)


def _subtitle_fingerprint(path_str: str) -> str:
    raw = (path_str or "").strip()
    if not raw:
        return ""
    p = Path(raw)
    if not p.is_file():
        return raw
    st = p.stat()
    return f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"


def compute_job_id(input_source: str) -> str:
    src = input_source.strip()
    if is_url(src):
        # Extract YouTube video ID if present for clean folder naming
        m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", src)
        if m:
            return f"yt_{m.group(1)}"
        return "url_" + hashlib.sha1(src.encode("utf-8")).hexdigest()[:10]
    p = Path(src)
    stem = sanitize_filename(p.stem, max_len=24) if p.stem else "local"
    h = hashlib.sha1(str(p.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"local_{stem}_{h}"


def load_job_state(job_dir: Path) -> JobState | None:
    p = job_dir / "job_state.json"
    if not p.is_file():
        return None
    try:
        return JobState.from_dict(json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return None


def save_job_state(state: JobState) -> None:
    job_dir = Path(state.job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "job_state.json").write_text(
        json.dumps(state.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_segments_from_job(job_dir: Path) -> list[Segment]:
    zh_path = job_dir / "segments_zh.json"
    src_path = job_dir / "segments_source.json"
    target = zh_path if zh_path.is_file() else src_path
    if not target.is_file():
        return []
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [Segment.from_dict(item) for item in raw]


def save_segments_to_job(job_dir: Path, segments: list[Segment]) -> Path:
    zh_path = job_dir / "segments_zh.json"
    zh_path.write_text(
        json.dumps([s.to_dict() for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return zh_path


def list_existing_jobs(cfg_mgr: AppConfigManager) -> list[JobState]:
    jobs_root = cfg_mgr.get_jobs_root()
    states: list[JobState] = []
    for d in jobs_root.iterdir():
        if d.is_dir():
            st = load_job_state(d)
            if st is not None:
                states.append(st)
    states.sort(key=lambda s: s.updated_at or "", reverse=True)
    return states


class VideoDubbingPipeline:
    def __init__(
        self,
        cfg_mgr: AppConfigManager,
        log_cb: LogCallback | None = None,
        stage_cb: StageCallback | None = None,
    ) -> None:
        self.cfg_mgr = cfg_mgr
        self.log_cb = log_cb or (lambda msg: print(msg, flush=True))
        self.stage_cb = stage_cb or (lambda st, status, frac, msg: None)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _log(self, msg: str) -> None:
        self.log_cb(msg)

    def _stage(self, stage_key: str, status: str, frac: float, msg: str) -> None:
        self.stage_cb(stage_key, status, frac, msg)

    def run(
        self,
        job_cfg: JobConfig,
        resume_job_dir: Path | None = None,
        from_stage: str | None = None,
    ) -> tuple[JobState, bool]:
        """
        Execute the 6-stage pipeline with checkpoint/resume support.
        Returns (JobState, paused_for_review).
        """
        self._cancel_event.clear()
        app_cfg = self.cfg_mgr.load_config()
        trans_cfg = dict(app_cfg.get("translation") or {})
        raw_engine = (job_cfg.translation_engine or str(trans_cfg.get("engine") or "llm")).strip().lower()
        effective_engine = raw_engine if raw_engine in ("llm", "free") else "llm"
        trans_cfg["engine"] = effective_engine

        proxy = job_cfg.proxy.strip() or str((app_cfg.get("network") or {}).get("proxy") or "").strip()
        job_cfg.proxy = proxy
        apply_proxy_env(proxy)
        hf_endpoint = str((app_cfg.get("network") or {}).get("hf_endpoint") or "").strip()
        apply_hf_endpoint_env(hf_endpoint)

        glossary = self.cfg_mgr.get_glossary_terms(job_cfg.glossary_name)
        output_dir = self.cfg_mgr.resolve_output_dir(job_cfg.output_dir)

        if resume_job_dir and resume_job_dir.is_dir():
            job_dir = resume_job_dir
            state = load_job_state(job_dir)
            if state is None:
                raise FileNotFoundError(f"任务目录中未找到有效断点文件: {job_dir}")
            if not job_cfg.input_source:
                job_cfg.input_source = state.source_input
        else:
            job_id = compute_job_id(job_cfg.input_source)
            job_dir = self.cfg_mgr.get_jobs_root() / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            state = load_job_state(job_dir) or JobState(
                job_id=job_id,
                job_dir=str(job_dir),
                source_input=job_cfg.input_source.strip(),
            )
            state.source_input = job_cfg.input_source.strip()

        if from_stage:
            state.invalidate_from(from_stage)
            self._log(f"[Pipeline] 从阶段「{STAGE_LABELS.get(from_stage, from_stage)}」开始续跑...")

        ext_sub_sig = _subtitle_fingerprint(job_cfg.external_subtitle)
        if not resume_job_dir and not from_stage and state.completed_stages:
            if ext_sub_sig != state.external_subtitle_sig and (ext_sub_sig or state.external_subtitle_sig):
                state.invalidate_from("ingest")
                self._log("[Pipeline] 检测到外挂字幕变更，自动从阶段 1 重新加载字幕并生成配音。")
            elif (
                job_cfg.translate_mode in ("skip", "translate")
                and state.translate_mode_used
                and job_cfg.translate_mode != state.translate_mode_used
            ):
                state.invalidate_from("segment")
                self._log("[Pipeline] 检测到字幕翻译模式变更，自动从阶段 2 重新处理句段。")
            elif (
                state.translate_mode_used != "skip"
                and state.translation_engine_used in ("llm", "free")
                and effective_engine != state.translation_engine_used
            ):
                state.invalidate_from("translate")
                self._log(
                    f"[Pipeline] 检测到翻译引擎切换 ({state.translation_engine_used} -> {effective_engine})，"
                    "自动从阶段 3 重新翻译。"
                )

        # Save active job_config snapshot
        (job_dir / "job_config.json").write_text(
            json.dumps(job_cfg.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        save_job_state(state)

        # Stage 1: Ingest
        meta_path = job_dir / "metadata.json"
        if "ingest" in state.completed_stages and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._stage("ingest", "done", 1.0, "已复用断点缓存")
            self._log(f"[Pipeline] 跳过阶段 1 (已有下载与探测缓存: {state.title})")
        else:
            self._stage("ingest", "running", 0.0, "开始获取视频与音轨...")
            meta = run_ingest(
                job_dir=job_dir,
                state=state,
                cfg=job_cfg,
                log=self._log,
                progress=lambda f, m: self._stage("ingest", "running", f, m),
                cancel_check=self.is_cancelled,
            )
            state.mark_stage_done("ingest")
            save_job_state(state)
            self._stage("ingest", "done", 1.0, "完成")

        # Determine whether translation should be skipped (pre-translated Chinese subtitles)
        det: SubtitleDetectionResult | None = None
        caption_path_str = str(meta.get("caption_path") or "")
        if caption_path_str and Path(caption_path_str).is_file():
            det = detect_subtitle_language(Path(caption_path_str))

        if from_stage in ("tts_align", "subtitles", "mux"):
            skip_translation = state.translation_skipped
            skip_reason = "复用断点模式（已跳过翻译）" if skip_translation else ""
        else:
            t_mode = (job_cfg.translate_mode or "auto").strip().lower()
            if t_mode == "skip":
                skip_translation = True
                skip_reason = "用户指定跳过翻译（直接使用现成中文字幕）"
            elif t_mode == "translate":
                skip_translation = False
                skip_reason = ""
            else:
                skip_translation = bool(det and det.is_chinese)
                skip_reason = f"自动识别跳过翻译：{det.reason}" if (skip_translation and det) else ""

            new_mode_used = "skip" if skip_translation else "translate"
            if (
                not resume_job_dir
                and not from_stage
                and state.translate_mode_used in ("skip", "translate")
                and new_mode_used != state.translate_mode_used
            ):
                state.invalidate_from("segment")
                self._log(f"[Pipeline] 字幕处理模式变化 ({state.translate_mode_used} -> {new_mode_used})，已重置分句与翻译缓存。")

            state.external_subtitle_sig = ext_sub_sig
            state.translation_skipped = skip_translation
            state.translate_mode_used = new_mode_used
            state.translation_engine_used = "skip" if skip_translation else effective_engine
            save_job_state(state)

            if det is not None and not skip_translation and t_mode == "auto":
                self._log(f"[Pipeline] 字幕语言检测: {det.reason} -> 将使用「{'AI 大模型精翻' if effective_engine == 'llm' else '免费机翻'}」执行翻译。")

        # Stage 2: Segment
        seg_src_path = job_dir / "segments_source.json"
        if "segment" in state.completed_stages and seg_src_path.is_file():
            segments = [Segment.from_dict(x) for x in json.loads(seg_src_path.read_text(encoding="utf-8"))]
            self._stage("segment", "done", 1.0, f"已复用 ({len(segments)} 句)")
        else:
            self._stage("segment", "running", 0.0, "正在解析并组织句段...")
            segments = run_segmenter(
                job_dir=job_dir,
                state=state,
                meta=meta,
                log=self._log,
                progress=lambda f, m: self._stage("segment", "running", f, m),
                preserve_cues=skip_translation,
                is_bilingual=bool(det and det.kind == "bilingual_zh"),
            )
            state.mark_stage_done("segment")
            save_job_state(state)
            self._stage("segment", "done", 1.0, f"完成 ({len(segments)} 句)")

        # Stage 3: Translate
        seg_zh_path = job_dir / "segments_zh.json"
        if "translate" in state.completed_stages and seg_zh_path.is_file():
            segments = [Segment.from_dict(x) for x in json.loads(seg_zh_path.read_text(encoding="utf-8"))]
            self._stage("translate", "done", 1.0, "已复用译文稿")
            self._log("[Pipeline] 跳过阶段 3 (已加载保存的中文译文稿)")
        elif skip_translation:
            for s in segments:
                if not s.sub_text:
                    s.sub_text = s.text_src
                if not s.tts_text:
                    s.tts_text = _sanitize_tts_text(s.sub_text)
            seg_zh_path.write_text(
                json.dumps([s.to_dict() for s in segments], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            state.mark_stage_done("translate")
            save_job_state(state)
            self._stage("translate", "done", 1.0, "已跳过翻译（现成中文字幕）")
            self._log(f"[Pipeline] 跳过阶段 3 ({skip_reason})，未调用任何翻译引擎，直接进入配音。")
        else:
            self._stage("translate", "running", 0.0, "正在执行语境翻译...")
            segments = run_translation(
                job_dir=job_dir,
                state=state,
                segments=segments,
                meta=meta,
                trans_cfg=trans_cfg,
                glossary=glossary,
                proxy=proxy,
                translate_chapters=job_cfg.translate_chapters,
                log=self._log,
                progress=lambda f, m: self._stage("translate", "running", f, m),
                cancel_check=self.is_cancelled,
            )
            state.mark_stage_done("translate")
            save_job_state(state)
            self._stage("translate", "done", 1.0, "翻译完成")

        # Pause for human subtitle review if requested (unless explicitly resuming past translate)
        if job_cfg.run_mode == "pause_review" and from_stage not in ("tts_align", "subtitles", "mux"):
            self._log("[Pipeline] 已在翻译/字幕准备完成后暂停。请在「字幕与配音审校」页检查修改后，点击「继续合成成片」。")
            return state, True

        # Stage 4: TTS & Alignment
        dub_m4a = job_dir / "dub_zh.m4a"
        if "tts_align" in state.completed_stages and dub_m4a.is_file() and seg_zh_path.is_file():
            segments = [Segment.from_dict(x) for x in json.loads(seg_zh_path.read_text(encoding="utf-8"))]
            self._stage("tts_align", "done", 1.0, "已复用中文配音母带")
        else:
            self._stage("tts_align", "running", 0.0, "开始语音合成与时间轴对齐...")
            segments, _stats = run_tts_and_align(
                job_dir=job_dir,
                state=state,
                segments=segments,
                cfg=job_cfg,
                trans_cfg=trans_cfg,
                glossary=glossary,
                log=self._log,
                progress=lambda f, m: self._stage("tts_align", "running", f, m),
                cancel_check=self.is_cancelled,
                allow_llm_compress=not skip_translation,
            )
            state.mark_stage_done("tts_align")
            save_job_state(state)
            self._stage("tts_align", "done", 1.0, "配音对齐完成")

        # Stage 5: Subtitles
        ass_path = job_dir / "subtitles_zh.ass"
        if "subtitles" in state.completed_stages and ass_path.is_file() and state.output_srt and Path(state.output_srt).is_file():
            self._stage("subtitles", "done", 1.0, "已复用字幕文件")
        else:
            self._stage("subtitles", "running", 0.0, "生成 ASS 与独立 SRT 字幕...")
            run_build_subtitles(
                job_dir=job_dir,
                output_dir=output_dir,
                state=state,
                segments=segments,
                cfg=job_cfg,
                log=self._log,
                progress=lambda f, m: self._stage("subtitles", "running", f, m),
            )
            state.mark_stage_done("subtitles")
            save_job_state(state)
            self._stage("subtitles", "done", 1.0, "字幕生成完成")

        # Stage 6: Mux & Verify
        self._stage("mux", "running", 0.0, "开始画面压制与双音轨封装...")
        run_mux_video(
            job_dir=job_dir,
            output_dir=output_dir,
            state=state,
            meta=meta,
            cfg=job_cfg,
            log=self._log,
            progress=lambda f, m: self._stage("mux", "running", f, m),
            cancel_check=self.is_cancelled,
        )
        verify_outputs(state, job_cfg, self._log)
        state.mark_stage_done("mux")
        save_job_state(state)
        self._stage("mux", "done", 1.0, "全部完成！")

        return state, False
