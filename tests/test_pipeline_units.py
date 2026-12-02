from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import DEFAULT_CONFIG, LLM_PRESETS
from app.core.ingest import _select_original_audio_format, _select_video_format
from app.core.muxer import run_mux_video
from app.core.segmenter import build_semantic_segments, parse_json3_words
from app.core.subtitles import build_subtitle_cues, run_build_subtitles
from app.core.translator import _apply_glossary_free, _extract_json_block, _sanitize_tts_text
from app.core.tts_align import run_tts_and_align
from app.core.verifier import verify_outputs
from app.env import get_ffmpeg_exe, probe_media, subprocess_no_window_kwargs
from app.models import Chapter, JobConfig, JobState, Segment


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


if __name__ == "__main__":
    unittest.main()
