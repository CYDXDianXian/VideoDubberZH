from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import AppConfigManager, DEFAULT_CONFIG, LLM_PRESETS, apply_hf_endpoint_env
from app.core import asr as asr_mod
from app.core.ingest import _select_original_audio_format, _select_video_format
from app.core.muxer import run_mux_video
from app.core.segmenter import (
    build_segments_from_cues,
    build_semantic_segments,
    detect_subtitle_language,
    parse_json3_words,
    parse_srt_or_vtt_cues,
)
from app.core.subtitles import build_subtitle_cues, run_build_subtitles
from app.core.translator import _apply_glossary_free, _extract_json_block, _sanitize_tts_text
from app.core.tts_align import run_tts_and_align
from app.core.verifier import verify_outputs
from app.env import (
    get_app_root,
    get_cuda_libs_dir,
    get_ffmpeg_exe,
    get_whisper_models_dir,
    probe_media,
    subprocess_no_window_kwargs,
)
from app.models import Chapter, JobConfig, JobState, Segment
from app.pipeline import VideoDubbingPipeline
import main as cli_main


class TestVideoDubberUnits(unittest.TestCase):
    def test_select_original_audio_avoids_dubs(self) -> None:
        formats = [
            {"format_id": "140-0", "vcodec": "none", "acodec": "mp4a", "ext": "m4a", "language": "de-DE", "format_note": "German (DE), medium", "abr": 129.5},
            {"format_id": "140-3", "vcodec": "none", "acodec": "mp4a", "ext": "m4a", "language": "hi", "format_note": "Hindi, medium", "abr": 129.5},
            {"format_id": "140-7", "vcodec": "none", "acodec": "mp4a", "ext": "m4a", "language": "en-US", "format_note": "English (US) original (default), medium", "abr": 129.5},
        ]
        self.assertEqual(_select_original_audio_format(formats, "en-US"), "140-7")

    def test_select_video_prefers_1080p_h264(self) -> None:
        formats = [
            {"format_id": "248", "vcodec": "vp9", "acodec": "none", "height": 1080, "tbr": 2500},
            {"format_id": "137", "vcodec": "avc1.640028", "acodec": "none", "height": 1080, "tbr": 2200},
            {"format_id": "313", "vcodec": "vp9", "acodec": "none", "height": 2160, "tbr": 9000},
        ]
        self.assertEqual(_select_video_format(formats, 1080), "137")
        self.assertEqual(_select_video_format(formats, 0), "313")

    def test_json3_segmenter_dedup_and_chapter_split(self) -> None:
        sample_json3 = {
            "events": [
                {"tStartMs": 0, "dDurationMs": 2000, "segs": [{"utf8": "Welcome"}, {"utf8": " to", "tOffsetMs": 300}, {"utf8": " Blender.", "tOffsetMs": 600}]},
                {"tStartMs": 100, "dDurationMs": 500, "segs": [{"utf8": "Welcome"}]},  # rolling duplicate
                {"tStartMs": 2500, "dDurationMs": 2000, "segs": [{"utf8": "Now"}, {"utf8": " let's", "tOffsetMs": 300}, {"utf8": " build", "tOffsetMs": 600}, {"utf8": " Light", "tOffsetMs": 900}, {"utf8": " Loop.", "tOffsetMs": 1200}]},
                {"tStartMs": 6000, "dDurationMs": 2000, "segs": [{"utf8": "Chapter"}, {"utf8": " two", "tOffsetMs": 400}, {"utf8": " starts.", "tOffsetMs": 800}]},
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cap.json3"
            p.write_text(json.dumps(sample_json3), encoding="utf-8")
            words = parse_json3_words(p)
            chapters = [
                Chapter(title="Intro", start_ms=0, end_ms=5500),
                Chapter(title="Light Loop", start_ms=5500, end_ms=10000),
            ]
            segs = build_semantic_segments(words, chapters, duration_ms=10000)
            self.assertEqual(len(segs), 3)
            self.assertEqual(segs[0].text_src, "Welcome to Blender.")
            self.assertEqual(segs[2].chapter, "Light Loop")
            self.assertGreaterEqual(segs[0].slot_ms, 500)

    def test_translator_helpers(self) -> None:
        raw = '```json\n[{"id": 1, "tts_text": "打开颜色渐变节点", "sub_text": "打开颜色渐变 (Color Ramp)"}]\n```'
        parsed = _extract_json_block(raw)
        self.assertEqual(parsed[0]["id"], 1)
        self.assertEqual(_sanitize_tts_text("打开颜色渐变 (Color Ramp) 节点"), "打开颜色渐变 节点")

        with patch("app.core.translator._free_google_translate_text", side_effect=lambda t, proxy="": f"使用 {t}"):
            res = _apply_glossary_free("Add a Color Ramp node", {"Color Ramp": "颜色渐变 (Color Ramp)"})
            self.assertIn("颜色渐变 (Color Ramp)", res)

    def test_subtitle_long_line_split_and_two_layer_ass(self) -> None:
        segs = [
            Segment(
                id=1,
                start_ms=0,
                end_ms=5000,
                actual_start_ms=0,
                actual_end_ms=5000,
                text_src="This is a very long tutorial sentence about toon shading and light accumulation in Blender 5.3.",
                tts_text="这是一段比较长的中文教程句子，用来测试系统是否能够按照标点符号自动切分成清晰易读的短字幕。",
                sub_text="这是一段比较长的中文教程句子，用来测试系统是否能够按照标点符号自动切分成清晰易读的短字幕。",
            )
        ]
        cues = build_subtitle_cues(segs, max_width=24.0)
        self.assertGreaterEqual(len(cues), 2)
        for i in range(1, len(cues)):
            self.assertGreaterEqual(cues[i].start_ms, cues[i - 1].end_ms)

    def test_llm_presets_and_defaults(self) -> None:
        trans = DEFAULT_CONFIG["translation"]
        self.assertEqual(trans["preset_name"], "DeepSeek")
        self.assertEqual(trans["model"], "deepseek-flash")
        self.assertEqual(LLM_PRESETS["DeepSeek"]["model"], "deepseek-flash")

        ex_path = Path(__file__).resolve().parent.parent / "config.example.json"
        ex_cfg = json.loads(ex_path.read_text(encoding="utf-8"))
        self.assertEqual(ex_cfg["translation"]["preset_name"], "DeepSeek")
        self.assertEqual(ex_cfg["translation"]["model"], "deepseek-flash")

        legacy_models = {
            "deepseek-chat",
            "gemini-2.5-flash",
            "gpt-4o-mini",
            "Qwen/Qwen2.5-72B-Instruct",
            "qwen-plus",
            "moonshot-v1-32k",
            "google/gemini-2.5-flash",
            "qwen2.5:14b",
        }
        for name, item in LLM_PRESETS.items():
            self.assertIn(item.get("provider_type"), ("openai", "gemini"), msg=name)
            self.assertTrue(str(item.get("api_base", "")).startswith("http"), msg=name)
            model = str(item.get("model", ""))
            self.assertTrue(model, msg=name)
            self.assertNotIn(model, legacy_models, msg=f"{name} still uses legacy model {model}")

    def test_end_to_end_tts_ass_nvenc_mux_and_verify(self) -> None:
        """Full end-to-end integration test with real Edge-TTS, two-layer ASS, dual audio & chapters."""
        ffmpeg = get_ffmpeg_exe()
        with tempfile.TemporaryDirectory(prefix="vd_e2e_测试_") as td:
            root = Path(td)
            job_dir = root / "job"
            out_dir = root / "out"
            job_dir.mkdir()
            out_dir.mkdir()

            # 1. Create a 10-second 1080p dark-gray test video + original sine audio
            src_video = job_dir / "source_video.mp4"
            src_audio = job_dir / "source_orig.m4a"
            subprocess.run(
                [
                    ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=#2B2B2B:s=1920x1080:r=30:d=10",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src_video),
                ],
                check=True,
                **subprocess_no_window_kwargs(),
            )
            subprocess.run(
                [
                    ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
                    "-c:a", "aac", "-ar", "48000", str(src_audio),
                ],
                check=True,
                **subprocess_no_window_kwargs(),
            )

            state = JobState(
                job_id="e2e_test",
                job_dir=str(job_dir),
                title="Toon Shading E2E Test",
                safe_stem="Toon_Shading_E2E_Test",
                duration_ms=10000,
                width=1920,
                height=1080,
                source_lang="en-US",
                chapters=[
                    Chapter(title="Intro", title_zh="简介", start_ms=0, end_ms=5000),
                    Chapter(title="Light Loop", title_zh="灯光循环", start_ms=5000, end_ms=10000),
                ],
            )
            cfg = JobConfig(
                voice="zh-CN-YunyangNeural",
                subtitle_mode="hard_zh",
                audio_mode="dual",
                video_encoder="auto",
                auto_compress_overlong=False,
            )
            segments = [
                Segment(
                    id=1, start_ms=300, end_ms=4200, slot_ms=4200, chapter="Intro",
                    text_src="Welcome to Blender 5.3 toon shading tutorial.",
                    tts_text="欢迎来到 Blender 5.3 卡通着色教程。",
                    sub_text="欢迎来到 Blender 5.3 卡通着色教程。",
                ),
                Segment(
                    id=2, start_ms=5200, end_ms=9200, slot_ms=4400, chapter="Light Loop",
                    text_src="Now we add a Color Ramp node inside the Light Loop.",
                    tts_text="现在我们在灯光循环中添加一个颜色渐变节点。",
                    sub_text="现在我们在灯光循环中添加一个颜色渐变 (Color Ramp) 节点。",
                ),
            ]

            segs, stats = run_tts_and_align(
                job_dir=job_dir,
                state=state,
                segments=segments,
                cfg=cfg,
                trans_cfg={"engine": "free"},
                glossary={},
                log=lambda _m: None,
                progress=lambda _p, _m: None,
                cancel_check=lambda: False,
            )
            self.assertEqual(stats["overlap_count"], 0)
            self.assertTrue((job_dir / "dub_zh.m4a").is_file())

            ass_path, srt_path = run_build_subtitles(
                job_dir=job_dir,
                output_dir=out_dir,
                state=state,
                segments=segs,
                cfg=cfg,
                log=lambda _m: None,
                progress=lambda _p, _m: None,
            )
            self.assertTrue(ass_path.is_file())
            self.assertTrue(srt_path.is_file())

            meta = {"video_path": str(src_video), "audio_path": str(src_audio)}
            final_mp4 = run_mux_video(
                job_dir=job_dir,
                output_dir=out_dir,
                state=state,
                meta=meta,
                cfg=cfg,
                log=lambda _m: None,
                progress=lambda _p, _m: None,
                cancel_check=lambda: False,
            )
            report = verify_outputs(state, cfg, log=lambda _m: None)
            self.assertTrue(report["ok"])
            self.assertEqual(len(report["warnings"]), 0)

            probed = probe_media(final_mp4)
            self.assertEqual(len(probed["video_streams"]), 1)
            self.assertEqual(len(probed["audio_streams"]), 2)
            self.assertEqual(len(probed["chapters"]), 2)

    def test_detect_subtitle_language_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Pure Chinese SRT (with UTF-8 BOM)
            zh_srt = root / "zh.srt"
            zh_srt.write_text(
                "\ufeff1\n00:00:00,500 --> 00:00:03,000\n欢迎来到本节视频教程。\n\n"
                "2\n00:00:03,500 --> 00:00:06,200\n我们先打开着色器编辑器。\n",
                encoding="utf-8",
            )
            res_zh = detect_subtitle_language(zh_srt)
            self.assertEqual(res_zh.kind, "zh")
            self.assertTrue(res_zh.is_chinese)

            # 2. Chinese technical tutorial with heavy English terms
            tech_srt = root / "tech_zh.srt"
            tech_srt.write_text(
                "1\n00:00:00,000 --> 00:00:02,500\n添加 Principled BSDF 和 Color Ramp 节点。\n\n"
                "2\n00:00:03,000 --> 00:00:05,500\n调整 Roughness 与 Specular 参数看效果。\n",
                encoding="utf-8",
            )
            res_tech = detect_subtitle_language(tech_srt)
            self.assertEqual(res_tech.kind, "zh")
            self.assertTrue(res_tech.is_chinese)

            # 3. Bilingual Chinese + English SRT
            bi_srt = root / "bi.srt"
            bi_srt.write_text(
                "1\n00:00:00,000 --> 00:00:03,000\n欢迎来到 Blender 教程。\nWelcome to the Blender tutorial.\n\n"
                "2\n00:00:03,500 --> 00:00:06,500\n接下来我们创建灯光循环。\nNext we build the Light Loop.\n",
                encoding="utf-8",
            )
            res_bi = detect_subtitle_language(bi_srt)
            self.assertEqual(res_bi.kind, "bilingual_zh")
            self.assertTrue(res_bi.is_chinese)

            # 4. English SRT
            en_srt = root / "en.srt"
            en_srt.write_text(
                "1\n00:00:00,000 --> 00:00:03,000\nWelcome to the Blender tutorial.\n\n"
                "2\n00:00:03,500 --> 00:00:06,500\nNow let's adjust the Color Ramp node.\n",
                encoding="utf-8",
            )
            res_en = detect_subtitle_language(en_srt)
            self.assertEqual(res_en.kind, "non_zh")
            self.assertFalse(res_en.is_chinese)

            # 5. Japanese SRT (Kanji + Kana should NOT be misclassified as Chinese)
            ja_srt = root / "ja.srt"
            ja_srt.write_text(
                "1\n00:00:00,000 --> 00:00:03,000\nこんにちは、Blenderチュートリアルへようこそ。\n\n"
                "2\n00:00:03,500 --> 00:00:06,500\nここで新しいノードを追加します。\n",
                encoding="utf-8",
            )
            res_ja = detect_subtitle_language(ja_srt)
            self.assertEqual(res_ja.kind, "non_zh")
            self.assertFalse(res_ja.is_chinese)

            # 6. Korean SRT
            ko_srt = root / "ko.srt"
            ko_srt.write_text(
                "1\n00:00:00,000 --> 00:00:03,000\n안녕하세요 블렌더 튜토리얼에 오신 것을 환영합니다.\n\n"
                "2\n00:00:03,500 --> 00:00:06,500\n이제 셰이더 노드를 추가하겠습니다.\n",
                encoding="utf-8",
            )
            res_ko = detect_subtitle_language(ko_srt)
            self.assertEqual(res_ko.kind, "non_zh")
            self.assertFalse(res_ko.is_chinese)

    def test_pretranslated_cue_preservation_and_bilingual_split(self) -> None:
        self.assertEqual(_sanitize_tts_text("第一步(1) 打开颜色渐变 (Color Ramp) 节点"), "第一步(1) 打开颜色渐变 节点")
        with tempfile.TemporaryDirectory() as td:
            bi_srt = Path(td) / "bi.srt"
            bi_srt.write_text(
                "1\n00:00:01,000 --> 00:00:03,200\n第一步(1) 打开颜色渐变 (Color Ramp)\nStep 1: Open Color Ramp\n\n"
                "2\n00:00:04,500 --> 00:00:06,800\n连接输出\nConnect output\n",
                encoding="utf-8",
            )
            cues = parse_srt_or_vtt_cues(bi_srt)
            self.assertEqual(len(cues), 2)
            segs = build_segments_from_cues(cues, chapters=[], duration_ms=8000, is_bilingual=True)
            self.assertEqual(len(segs), 2)
            self.assertEqual(segs[0].start_ms, 1000)
            self.assertEqual(segs[0].end_ms, 3200)
            self.assertEqual(segs[0].sub_text, "第一步(1) 打开颜色渐变 (Color Ramp)")
            self.assertEqual(segs[0].tts_text, "第一步(1) 打开颜色渐变")
            self.assertEqual(segs[0].text_src, "Step 1: Open Color Ramp")
            self.assertEqual(segs[1].start_ms, 4500)
            self.assertEqual(segs[1].sub_text, "连接输出")
            self.assertEqual(segs[1].text_src, "Connect output")

    def test_pipeline_skips_translation_for_chinese_srt_and_no_llm_call(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_mgr = AppConfigManager(app_root=root)
            cfg = json.loads(json.dumps(DEFAULT_CONFIG))
            cfg["translation"]["engine"] = "llm"
            cfg["translation"]["api_key"] = ""
            cfg["translation"]["fallback_free_if_no_key"] = False
            cfg_mgr.save_config(cfg)

            video_path = root / "demo.mp4"
            video_path.write_bytes(b"fake-video")
            zh_srt = root / "demo.srt"
            zh_srt.write_text(
                "1\n00:00:00,500 --> 00:00:02,500\n欢迎来到 Blender 教程。\n\n"
                "2\n00:00:03,000 --> 00:00:05,500\n现在开始调整材质节点参数。\n",
                encoding="utf-8",
            )

            def fake_ingest(job_dir, state, cfg, log, progress, cancel_check):
                state.title = "demo"
                state.safe_stem = "demo"
                state.duration_ms = 6500
                state.chapters = [Chapter(title="Intro", start_ms=0, end_ms=6500)]
                meta = {
                    "source_type": "local",
                    "title": "demo",
                    "video_path": str(video_path),
                    "audio_path": str(job_dir / "source_orig.m4a"),
                    "caption_path": str(zh_srt),
                    "width": 1920,
                    "height": 1080,
                    "duration_ms": 6500,
                }
                (job_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
                return meta

            seen_allow_compress: list[bool] = []

            def fake_tts(job_dir, state, segments, cfg, trans_cfg, glossary, log, progress, cancel_check, allow_llm_compress=True):
                seen_allow_compress.append(allow_llm_compress)
                (job_dir / "dub_zh.m4a").write_bytes(b"fake-m4a")
                for s in segments:
                    s.actual_start_ms = s.start_ms
                    s.actual_end_ms = s.end_ms
                return segments, {"overlap_count": 0}

            def fake_mux(job_dir, output_dir, state, meta, cfg, log, progress, cancel_check):
                out_mp4 = output_dir / "demo_中文配音字幕.mp4"
                out_mp4.write_bytes(b"fake-mp4")
                state.output_mp4 = str(out_mp4)
                return out_mp4

            pipeline = VideoDubbingPipeline(cfg_mgr=cfg_mgr, log_cb=lambda _m: None, stage_cb=lambda *_a: None)
            job_cfg = JobConfig(
                input_source=str(video_path),
                external_subtitle=str(zh_srt),
                translate_mode="auto",
                subtitle_mode="hard_bilingual",
                output_dir=str(root / "out"),
            )

            with (
                patch("app.pipeline.run_ingest", side_effect=fake_ingest),
                patch("app.pipeline.run_tts_and_align", side_effect=fake_tts),
                patch("app.pipeline.run_mux_video", side_effect=fake_mux),
                patch("app.pipeline.verify_outputs", return_value={"ok": True, "warnings": [], "checks": []}),
                patch("app.core.translator._call_llm", side_effect=AssertionError("Should not call LLM")),
                patch("app.core.translator._free_google_translate_text", side_effect=AssertionError("Should not call free translate")),
                patch("app.core.translator.translate_chapters_titles", side_effect=AssertionError("Should not translate chapters")),
            ):
                state, paused = pipeline.run(job_cfg)

            self.assertFalse(paused)
            self.assertTrue(state.translation_skipped)
            self.assertEqual(seen_allow_compress, [False])
            srt_text = Path(state.output_srt).read_text(encoding="utf-8")
            self.assertEqual(srt_text.count("欢迎来到 Blender 教程。"), 1)
            self.assertEqual(srt_text.count("现在开始调整材质节点参数。"), 1)

    def test_pipeline_engine_override_llm_vs_free_and_cache_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_mgr = AppConfigManager(app_root=root)
            cfg = json.loads(json.dumps(DEFAULT_CONFIG))
            cfg["translation"]["engine"] = "llm"
            cfg["translation"]["api_key"] = "sk-dummy"
            cfg_mgr.save_config(cfg)

            video_path = root / "en_demo.mp4"
            video_path.write_bytes(b"fake-video")
            en_srt = root / "en_demo.srt"
            en_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nHello world.\n", encoding="utf-8")
            zh_srt = root / "zh_demo.srt"
            zh_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\n你好世界，这是一句中文。\n", encoding="utf-8")

            def fake_ingest(job_dir, state, cfg, log, progress, cancel_check):
                cap = cfg.external_subtitle or str(en_srt)
                meta = {
                    "source_type": "local",
                    "title": "en_demo",
                    "video_path": str(video_path),
                    "audio_path": str(job_dir / "source_orig.m4a"),
                    "caption_path": cap,
                    "width": 1920,
                    "height": 1080,
                    "duration_ms": 3000,
                }
                (job_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
                return meta

            used_engines: list[str] = []

            def fake_run_translation(job_dir, state, segments, meta, trans_cfg, glossary, proxy, translate_chapters, log, progress, cancel_check):
                used_engines.append(str(trans_cfg.get("engine")))
                for s in segments:
                    s.sub_text = f"译文({trans_cfg.get('engine')}): {s.text_src}"
                    s.tts_text = s.sub_text
                (job_dir / "segments_zh.json").write_text(
                    json.dumps([s.to_dict() for s in segments], ensure_ascii=False),
                    encoding="utf-8",
                )
                return segments

            def fake_tts(job_dir, state, segments, cfg, trans_cfg, glossary, log, progress, cancel_check, allow_llm_compress=True):
                (job_dir / "dub_zh.m4a").write_bytes(b"fake-m4a")
                return segments, {"overlap_count": 0}

            def fake_mux(job_dir, output_dir, state, meta, cfg, log, progress, cancel_check):
                out_mp4 = output_dir / "en_demo_中文配音字幕.mp4"
                out_mp4.write_bytes(b"fake-mp4")
                state.output_mp4 = str(out_mp4)
                return out_mp4

            pipeline = VideoDubbingPipeline(cfg_mgr=cfg_mgr, log_cb=lambda _m: None, stage_cb=lambda *_a: None)

            with (
                patch("app.pipeline.run_ingest", side_effect=fake_ingest),
                patch("app.pipeline.run_translation", side_effect=fake_run_translation),
                patch("app.pipeline.run_tts_and_align", side_effect=fake_tts),
                patch("app.pipeline.run_mux_video", side_effect=fake_mux),
                patch("app.pipeline.verify_outputs", return_value={"ok": True, "warnings": [], "checks": []}),
            ):
                # 1. Override config's "llm" with "free"
                st1, _ = pipeline.run(
                    JobConfig(
                        input_source=str(video_path),
                        external_subtitle=str(en_srt),
                        translation_engine="free",
                        output_dir=str(root / "out"),
                    )
                )
                self.assertEqual(used_engines, ["free"])
                self.assertEqual(st1.translation_engine_used, "free")

                # 2. Switch engine to "llm" on same video -> invalidates translate & runs "llm"
                st2, _ = pipeline.run(
                    JobConfig(
                        input_source=str(video_path),
                        external_subtitle=str(en_srt),
                        translation_engine="llm",
                        output_dir=str(root / "out"),
                    )
                )
                self.assertEqual(used_engines, ["free", "llm"])
                self.assertEqual(st2.translation_engine_used, "llm")

                # 3. Switch external_subtitle to Chinese SRT -> invalidates ingest/segment/translate & skips translation
                st3, _ = pipeline.run(
                    JobConfig(
                        input_source=str(video_path),
                        external_subtitle=str(zh_srt),
                        translation_engine="llm",
                        translate_mode="auto",
                        output_dir=str(root / "out"),
                    )
                )
                self.assertEqual(used_engines, ["free", "llm"])
                self.assertTrue(st3.translation_skipped)
                self.assertEqual(st3.translate_mode_used, "skip")

    def test_cli_parser_translation_flags(self) -> None:
        parser = cli_main.build_parser()
        args = parser.parse_args(["demo.mp4", "--sub", "zh.srt", "--engine", "free", "--skip-translate"])
        self.assertEqual(args.engine, "free")
        self.assertTrue(args.skip_translate)

        args2 = parser.parse_args(["demo.mp4", "--engine", "llm", "--translate-mode", "translate"])
        self.assertEqual(args2.engine, "llm")
        self.assertEqual(args2.translate_mode, "translate")
        self.assertFalse(args2.skip_translate)

    def test_asr_local_model_resolution_and_hf_endpoint_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir(parents=True)

            # 1. Local model resolution: <dir>/small/model.bin & <dir>/faster-whisper-small/model.bin
            small_dir = models_dir / "small"
            small_dir.mkdir()
            (small_dir / "model.bin").write_bytes(b"weights")
            self.assertEqual(asr_mod._resolve_local_model_path("small", models_dir), small_dir)

            alt_models = root / "alt_models"
            alt_fw = alt_models / "faster-whisper-small"
            alt_fw.mkdir(parents=True)
            (alt_fw / "model.bin").write_bytes(b"weights")
            self.assertEqual(asr_mod._resolve_local_model_path("small", alt_models), alt_fw)

            # 2. _ensure_whisper_model skips network when local model exists
            fake_fw_utils = types.ModuleType("faster_whisper.utils")
            fake_fw_utils.download_model = lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("Should not call download_model when local model exists")
            )
            with patch.dict(sys.modules, {"faster_whisper.utils": fake_fw_utils}):
                resolved = asr_mod._ensure_whisper_model(
                    "small", models_dir, hf_endpoint="https://hf-mirror.com", log=lambda _m: None
                )
                self.assertEqual(resolved, small_dir)

            # 3. _ensure_whisper_model retries fallback endpoint when primary fails
            empty_dir = root / "empty_models"
            seen_endpoints: list[str] = []
            downloaded_dir = empty_dir / "cached_small"
            downloaded_dir.mkdir(parents=True)

            def fake_download_model(size_or_id: str, cache_dir: str = "", local_files_only: bool = False) -> str:
                if local_files_only:
                    raise FileNotFoundError("not cached")
                ep = os.environ.get("HF_ENDPOINT", "")
                seen_endpoints.append(ep)
                if ep == "https://hf-mirror.com":
                    raise RuntimeError("mirror timeout")
                return str(downloaded_dir)

            fake_fw_utils2 = types.ModuleType("faster_whisper.utils")
            fake_fw_utils2.download_model = fake_download_model
            orig_hf_ep = os.environ.get("HF_ENDPOINT")
            try:
                with patch.dict(sys.modules, {"faster_whisper.utils": fake_fw_utils2}):
                    resolved2 = asr_mod._ensure_whisper_model(
                        "small", empty_dir, hf_endpoint="https://hf-mirror.com", log=lambda _m: None
                    )
                    self.assertEqual(resolved2, downloaded_dir)
                    self.assertEqual(seen_endpoints, ["https://hf-mirror.com", "https://huggingface.co"])
            finally:
                if orig_hf_ep is None:
                    os.environ.pop("HF_ENDPOINT", None)
                else:
                    os.environ["HF_ENDPOINT"] = orig_hf_ep

            # 4. CUDA error during transcribe falls back to CPU int8; and skips CUDA if device count == 0
            audio_path = root / "audio.m4a"
            audio_path.write_bytes(b"audio")
            out_json = root / "out.whisper.json"
            init_calls: list[tuple[str, str]] = []

            class FakeWord:
                def __init__(self, word: str, start: float, end: float) -> None:
                    self.word = word
                    self.start = start
                    self.end = end

            class FakeSeg:
                def __init__(self) -> None:
                    self.start = 0.0
                    self.end = 1.0
                    self.text = "Hello"
                    self.words = [FakeWord("Hello", 0.0, 1.0)]

            class FakeWhisperModel:
                def __init__(self, model_path: str, device: str = "cpu", compute_type: str = "int8", local_files_only: bool = False) -> None:
                    init_calls.append((device, compute_type))
                    self.device = device

                def transcribe(self, *_a, **_kw):
                    info = types.SimpleNamespace(duration=1.0, language="en")
                    if self.device == "cuda":
                        def failing_iter():
                            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
                            yield  # pragma: no cover
                        return failing_iter(), info
                    return iter([FakeSeg()]), info

            fake_fw_pkg = types.ModuleType("faster_whisper")
            fake_fw_pkg.WhisperModel = FakeWhisperModel
            fake_fw_pkg.utils = fake_fw_utils

            logs: list[str] = []
            with (
                patch.dict(sys.modules, {"faster_whisper": fake_fw_pkg, "faster_whisper.utils": fake_fw_utils}),
                patch("app.core.asr.check_whisper_installed", return_value=True),
                patch("app.core.asr.inject_cuda_dlls", return_value=[]),
                patch("app.core.asr._should_try_cuda", return_value=True),
            ):
                lang = asr_mod.transcribe_with_whisper(
                    audio_path=audio_path,
                    output_json=out_json,
                    model_size="small",
                    log=logs.append,
                    models_dir=models_dir,
                )
            self.assertEqual(lang, "en")
            self.assertEqual(init_calls, [("cuda", "float16"), ("cpu", "int8")])
            self.assertTrue(any("回退至 CPU (int8)" in m for m in logs))
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["words"][0]["word"], "Hello")

            init_calls.clear()
            with (
                patch.dict(sys.modules, {"faster_whisper": fake_fw_pkg, "faster_whisper.utils": fake_fw_utils}),
                patch("app.core.asr.check_whisper_installed", return_value=True),
                patch("app.core.asr.inject_cuda_dlls", return_value=[]),
                patch("app.core.asr._should_try_cuda", return_value=False),
            ):
                asr_mod.transcribe_with_whisper(
                    audio_path=audio_path,
                    output_json=out_json,
                    model_size="small",
                    log=lambda _m: None,
                    models_dir=models_dir,
                )
            self.assertEqual(init_calls, [("cpu", "int8")])

            # 5. Frozen vs source error message when faster_whisper is missing
            with (
                patch("app.core.asr.check_whisper_installed", return_value=False),
                patch("app.core.asr.is_frozen_app", return_value=True),
            ):
                with self.assertRaises(RuntimeError) as ctx_frozen:
                    asr_mod.transcribe_with_whisper(audio_path, out_json)
                self.assertIn("未内置", str(ctx_frozen.exception))

            with (
                patch("app.core.asr.check_whisper_installed", return_value=False),
                patch("app.core.asr.is_frozen_app", return_value=False),
            ):
                with self.assertRaises(RuntimeError) as ctx_src:
                    asr_mod.transcribe_with_whisper(audio_path, out_json)
                self.assertIn("安装本地 Whisper", str(ctx_src.exception))

    def test_whisper_config_env_and_cli_flags(self) -> None:
        self.assertEqual(DEFAULT_CONFIG["network"]["hf_endpoint"], "https://hf-mirror.com")
        ex_path = Path(__file__).resolve().parent.parent / "config.example.json"
        ex_cfg = json.loads(ex_path.read_text(encoding="utf-8"))
        self.assertEqual(ex_cfg["network"]["hf_endpoint"], "https://hf-mirror.com")

        orig_hf_ep = os.environ.get("HF_ENDPOINT")
        try:
            apply_hf_endpoint_env("https://hf-mirror.com/")
            self.assertEqual(os.environ.get("HF_ENDPOINT"), "https://hf-mirror.com")
            apply_hf_endpoint_env("")
            self.assertNotIn("HF_ENDPOINT", os.environ)
        finally:
            if orig_hf_ep is None:
                os.environ.pop("HF_ENDPOINT", None)
            else:
                os.environ["HF_ENDPOINT"] = orig_hf_ep

        self.assertEqual(get_whisper_models_dir(), get_app_root() / "models" / "whisper")
        self.assertEqual(get_cuda_libs_dir(), get_app_root() / "cuda_libs")

        parser = cli_main.build_parser()
        args = parser.parse_args(["--self-check", "--require-whisper"])
        self.assertTrue(args.self_check)
        self.assertTrue(args.require_whisper)


if __name__ == "__main__":
    unittest.main()
