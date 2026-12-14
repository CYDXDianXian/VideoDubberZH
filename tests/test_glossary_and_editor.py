from __future__ import annotations

import json
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch

from app.config import AppConfigManager
from app.core.glossary import (
    export_glossary_file,
    format_glossary_text,
    merge_glossary_terms,
    parse_glossary_file,
    parse_glossary_text,
)
from app.gui.tab_editor import (
    SubtitleEditorTab,
    sync_segment_texts,
    sync_sub_to_tts_segments,
    sync_tts_to_sub_segments,
)
from app.gui.tab_settings import SettingsTab
from app.models import Segment


class TestGlossaryImportExport(unittest.TestCase):
    def test_parse_text_formats_headers_comments_and_invalids(self) -> None:
        raw = "\n".join(
            [
                "# comment line",
                "// another comment",
                "英文 / 原词\t规范中文译名",
                "",
                "Rigging = 骨骼绑定",
                "Weight Paint\t权重绘制",
                "Inverse Kinematics -> 反向动力学",
                "Forward Kinematics => 正向动力学",
                "Shader Node : 着色器节点",
                "Geometry Nodes：几何节点",
                "| Color Ramp | 颜色渐变 (Color Ramp) |",
                "| --- | --- |",
                '"Principled BSDF, v2", "原理化 BSDF, 第二版"',
                "Docs = https://example.com/docs",
                "Rigging = 绑定（覆盖重复）",
                "this line has no separator",
                "empty_target =   ",
            ]
        )
        res = parse_glossary_text(raw)
        self.assertTrue(res.skipped_header)
        self.assertEqual(res.detected_format, "text")
        self.assertEqual(res.duplicate_in_input, 1)
        self.assertEqual(res.terms["Rigging"], "绑定（覆盖重复）")
        self.assertEqual(res.terms["Weight Paint"], "权重绘制")
        self.assertEqual(res.terms["Inverse Kinematics"], "反向动力学")
        self.assertEqual(res.terms["Forward Kinematics"], "正向动力学")
        self.assertEqual(res.terms["Shader Node"], "着色器节点")
        self.assertEqual(res.terms["Geometry Nodes"], "几何节点")
        self.assertEqual(res.terms["Color Ramp"], "颜色渐变 (Color Ramp)")
        self.assertEqual(res.terms["Principled BSDF, v2"], "原理化 BSDF, 第二版")
        self.assertEqual(res.terms["Docs"], "https://example.com/docs")
        self.assertEqual(len(res.invalid_lines), 2)
        self.assertEqual(res.invalid_lines[0][0], 16)
        self.assertIn("no separator", res.invalid_lines[0][1])
        self.assertEqual(res.invalid_lines[1][0], 17)

    def test_parse_json_shapes(self) -> None:
        # 1. Flat dict
        flat = parse_glossary_text('{"Prompt": "提示词", "Token": "Token"}')
        self.assertEqual(flat.detected_format, "json")
        self.assertEqual(flat.terms, {"Prompt": "提示词", "Token": "Token"})
        self.assertIsNone(flat.multi_glossaries)

        # 2. Single glossary object
        single = parse_glossary_text(
            json.dumps({"description": "desc", "terms": {"Node": "节点", "Shader": "着色器"}}, ensure_ascii=False)
        )
        self.assertEqual(single.detected_format, "json")
        self.assertEqual(single.terms, {"Node": "节点", "Shader": "着色器"})

        # 3. List of dicts and pairs
        arr = parse_glossary_text(
            json.dumps(
                [
                    {"src": "Render", "zh": "渲染"},
                    {"source": "Viewport", "target": "视口"},
                    ["Keyframe", "关键帧"],
                ],
                ensure_ascii=False,
            )
        )
        self.assertEqual(arr.terms, {"Render": "渲染", "Viewport": "视口", "Keyframe": "关键帧"})

        # 4. Multi-glossary JSON matching presets/glossaries.json
        multi = parse_glossary_text(
            json.dumps(
                {
                    "表A": {"description": "A", "terms": {"Node": "节点"}},
                    "表B": {"description": "B", "terms": {"Shader": "着色器", "Node": "节点B"}},
                },
                ensure_ascii=False,
            )
        )
        self.assertEqual(multi.detected_format, "multi_glossary_json")
        self.assertIsNotNone(multi.multi_glossaries)
        assert multi.multi_glossaries is not None
        self.assertEqual(set(multi.multi_glossaries.keys()), {"表A", "表B"})
        self.assertEqual(multi.duplicate_in_input, 1)
        self.assertEqual(multi.terms, {"Node": "节点B", "Shader": "着色器"})

    def test_parse_files_with_encodings_and_export_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # UTF-8 BOM CSV
            csv_bom = root / "terms_bom.csv"
            csv_bom.write_text('src,zh\n"Node, A","节点, 甲"\nBake,烘焙\n', encoding="utf-8-sig")
            res_bom = parse_glossary_file(csv_bom)
            self.assertEqual(res_bom.detected_format, "csv")
            self.assertTrue(res_bom.skipped_header)
            self.assertEqual(res_bom.terms, {"Node, A": "节点, 甲", "Bake": "烘焙"})

            # GBK/GB18030 CSV (common Windows Excel export)
            csv_gbk = root / "terms_gbk.csv"
            csv_gbk.write_bytes("原词,译名\nLight Loop,灯光循环\nModifier,修改器\n".encode("gb18030"))
            res_gbk = parse_glossary_file(csv_gbk)
            self.assertTrue(res_gbk.skipped_header)
            self.assertEqual(res_gbk.terms, {"Light Loop": "灯光循环", "Modifier": "修改器"})

            # Export round-trip across csv, json, tsv, txt
            sample_terms = {"Color Ramp": "颜色渐变 (Color Ramp)", "Node, 1": "节点, 1"}
            for ext in (".csv", ".json", ".tsv", ".txt"):
                out_file = root / f"exported{ext}"
                count = export_glossary_file(out_file, sample_terms, description="导出测试")
                self.assertEqual(count, 2)
                if ext == ".csv":
                    self.assertTrue(out_file.read_bytes().startswith(b"\xef\xbb\xbf"))
                re_parsed = parse_glossary_file(out_file)
                self.assertEqual(re_parsed.terms, sample_terms, msg=f"Round-trip failed for {ext}")

            self.assertIn("Color Ramp = 颜色渐变 (Color Ramp)", format_glossary_text(sample_terms, fmt="txt"))

    def test_merge_glossary_terms_modes(self) -> None:
        existing = {"A": "旧A", "B": "不变B"}
        incoming = {"A": "新A", "B": "不变B", "C": "新C"}

        m_ov, st_ov = merge_glossary_terms(existing, incoming, mode="overwrite")
        self.assertEqual(m_ov, {"A": "新A", "B": "不变B", "C": "新C"})
        self.assertEqual((st_ov.added, st_ov.updated, st_ov.skipped_existing, st_ov.unchanged, st_ov.total_after), (1, 1, 0, 1, 3))

        m_sk, st_sk = merge_glossary_terms(existing, incoming, mode="skip")
        self.assertEqual(m_sk, {"A": "旧A", "B": "不变B", "C": "新C"})
        self.assertEqual((st_sk.added, st_sk.updated, st_sk.skipped_existing, st_sk.total_after), (1, 0, 2, 3))

        m_rp, st_rp = merge_glossary_terms(existing, incoming, mode="replace")
        self.assertEqual(m_rp, incoming)
        self.assertEqual((st_rp.added, st_rp.updated, st_rp.total_after), (3, 0, 3))

        # Ensure input dicts were not mutated
        self.assertEqual(existing, {"A": "旧A", "B": "不变B"})


class TestSubtitleBatchSync(unittest.TestCase):
    def test_sync_segment_texts_bidirectional_and_edge_cases(self) -> None:
        segs = [
            Segment(id=1, start_ms=0, end_ms=1000, tts_text="配音一", sub_text="字幕一"),
            Segment(id=2, start_ms=1000, end_ms=2000, tts_text="一致文本", sub_text="一致文本"),
            Segment(id=3, start_ms=2000, end_ms=3000, tts_text="   ", sub_text="保留的字幕"),
            Segment(id=4, start_ms=3000, end_ms=4000, tts_text="保留的配音", sub_text=""),
        ]

        # Forward sync with duplicate & out-of-range indices
        changed, unchanged, skipped = sync_tts_to_sub_segments(segs, [2, 0, 0, 1, 99, -1])
        self.assertEqual((changed, unchanged, skipped), (1, 1, 1))
        self.assertEqual(segs[0].sub_text, "配音一")
        self.assertEqual(segs[2].sub_text, "保留的字幕")
        self.assertEqual(segs[3].sub_text, "")  # unselected

        # Reverse sync
        segs[0].sub_text = "校对后字幕一"
        changed2, unchanged2, skipped2 = sync_sub_to_tts_segments(segs, [0, 1, 3])
        self.assertEqual((changed2, unchanged2, skipped2), (1, 1, 1))
        self.assertEqual(segs[0].tts_text, "校对后字幕一")
        self.assertEqual(segs[3].tts_text, "保留的配音")

        with self.assertRaises(ValueError):
            sync_segment_texts(segs, [0], direction="invalid")


class TestGuiIntegration(unittest.TestCase):
    def _create_root(self) -> tk.Tk:
        try:
            root = tk.Tk()
            root.withdraw()
            return root
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")

    def test_subtitle_editor_multiselect_and_bidirectional_batch_sync(self) -> None:
        root = self._create_root()
        try:
            with tempfile.TemporaryDirectory() as td:
                app_root = Path(td)
                cfg_mgr = AppConfigManager(app_root=app_root)
                job_dir = app_root / "jobs" / "job1"
                job_dir.mkdir(parents=True)

                segs = [
                    Segment(id=1, start_ms=0, end_ms=2000, slot_ms=2000, text_src="One", tts_text="配音1", sub_text="字幕1", raw_tts_ms=1800, speed_ratio=1.0),
                    Segment(id=2, start_ms=2000, end_ms=4000, slot_ms=2000, text_src="Two", tts_text="配音2", sub_text="字幕2", raw_tts_ms=2900, speed_ratio=1.45),
                    Segment(id=3, start_ms=4000, end_ms=6000, slot_ms=2000, text_src="Three", tts_text="相同3", sub_text="相同3", raw_tts_ms=1900, speed_ratio=1.0),
                    Segment(id=4, start_ms=6000, end_ms=8000, slot_ms=2000, text_src="Four", tts_text="配音4", sub_text="字幕4", raw_tts_ms=2800, speed_ratio=1.40),
                ]
                (job_dir / "segments_zh.json").write_text(
                    json.dumps([s.to_dict() for s in segs], ensure_ascii=False),
                    encoding="utf-8",
                )

                nb = ttk.Notebook(root)
                resumed_dirs: list[Path] = []
                logs: list[str] = []
                editor = SubtitleEditorTab(
                    nb,
                    cfg_mgr=cfg_mgr,
                    on_resume_from_tts=resumed_dirs.append,
                    log_fn=logs.append,
                )
                editor.load_job(job_dir, max_speed=1.28)
                root.update_idletasks()

                self.assertEqual(str(editor.tree.cget("selectmode")), "extended")

                # Multi-select rows 0 and 3
                editor.tree.selection_set(("0", "3"))
                editor._on_select()
                self.assertIsNone(editor.selected_idx)
                self.assertEqual(editor.selected_indices, [0, 3])
                self.assertEqual(str(editor.tts_text.cget("state")), "disabled")
                self.assertEqual(str(editor.apply_edit_btn.cget("state")), "disabled")
                self.assertEqual(str(editor.ai_compress_btn.cget("state")), "disabled")

                # Forward batch sync (tts -> sub) on rows 0 and 3
                editor._batch_sync_tts_to_sub()
                self.assertEqual(editor.segments[0].sub_text, "配音1")
                self.assertEqual(editor.segments[1].sub_text, "字幕2")  # untouched
                self.assertEqual(editor.segments[3].sub_text, "配音4")
                self.assertEqual(editor.selected_indices, [0, 3])

                persisted = json.loads((job_dir / "segments_zh.json").read_text(encoding="utf-8"))
                self.assertEqual(persisted[0]["sub_text"], "配音1")
                self.assertEqual(persisted[1]["sub_text"], "字幕2")
                self.assertEqual(persisted[3]["sub_text"], "配音4")

                # Save & resume while multi-selected must NOT overwrite any row with blank text
                editor._save_and_resume()
                self.assertEqual(resumed_dirs, [job_dir])
                self.assertEqual(editor.segments[0].tts_text, "配音1")
                self.assertEqual(editor.segments[3].tts_text, "配音4")

                # Quick select diff & overspeed
                editor._select_diff_tts_sub()
                self.assertEqual(editor.selected_indices, [1])
                editor._select_overspeed()
                self.assertEqual(editor.selected_indices, [1, 3])

                # Reverse batch sync (sub -> tts) on selected rows [1, 3]
                editor._batch_sync_sub_to_tts()
                self.assertEqual(editor.segments[1].tts_text, "字幕2")
                self.assertEqual(editor.segments[3].tts_text, "配音4")

                # Single row unsaved widget edit + sync
                editor.tree.selection_set(("2",))
                editor._on_select()
                self.assertEqual(editor.selected_idx, 2)
                editor.sub_text.delete("1.0", "end")
                editor.sub_text.insert("1.0", "修改后字幕3")
                editor._batch_sync_sub_to_tts()
                self.assertEqual(editor.segments[2].sub_text, "修改后字幕3")
                self.assertEqual(editor.segments[2].tts_text, "修改后字幕3")
                self.assertEqual(editor.tts_text.get("1.0", "end").strip(), "修改后字幕3")

                editor._select_all()
                self.assertEqual(editor.selected_indices, [0, 1, 2, 3])
                editor._clear_selection()
                self.assertEqual(editor.selected_indices, [])
        finally:
            root.destroy()

    def test_settings_tab_batch_import_export_and_multidelete(self) -> None:
        root = self._create_root()
        try:
            with tempfile.TemporaryDirectory() as td:
                app_root = Path(td)
                cfg_mgr = AppConfigManager(app_root=app_root)
                nb = ttk.Notebook(root)
                changed_calls = 0

                def on_changed() -> None:
                    nonlocal changed_calls
                    changed_calls += 1

                logs: list[str] = []
                with patch("app.gui.tab_settings.threading.Thread"):
                    tab = SettingsTab(nb, cfg_mgr=cfg_mgr, on_glossaries_changed=on_changed, log_fn=logs.append)

                parsed = parse_glossary_text("Rigging = 绑定\nWeight Paint = 权重绘制\n")
                stats_map = tab.apply_batch_import(parsed, "自定义动画", mode="overwrite", auto_save=True)
                self.assertEqual(stats_map["自定义动画"].added, 2)
                self.assertEqual(changed_calls, 1)
                self.assertTrue(cfg_mgr.user_glossary_path.is_file())
                self.assertEqual(tab.gloss_var.get(), "自定义动画")
                self.assertEqual(len(tab.g_tree.get_children()), 2)

                # Multi-glossary JSON import
                multi_res = parse_glossary_text(
                    json.dumps(
                        {
                            "自定义动画": {"description": "动画", "terms": {"Rigging": "骨骼绑定", "IK": "反向动力学"}},
                            "新领域": {"description": "新", "terms": {"Voxel": "体素"}},
                        },
                        ensure_ascii=False,
                    )
                )
                multi_stats = tab.apply_batch_import(
                    multi_res,
                    "自定义动画",
                    mode="overwrite",
                    import_multi_separately=True,
                    auto_save=True,
                )
                self.assertEqual(multi_stats["自定义动画"].updated, 1)
                self.assertEqual(multi_stats["自定义动画"].added, 1)
                self.assertEqual(multi_stats["新领域"].added, 1)
                self.assertEqual(changed_calls, 2)

                # Export and verify content
                tab.gloss_var.set("自定义动画")
                tab._refresh_glossary_table()
                export_path = app_root / "exported.csv"
                terms = tab.glossaries["自定义动画"]["terms"]
                export_glossary_file(export_path, terms)
                self.assertEqual(parse_glossary_file(export_path).terms, terms)

                # Multi-row delete
                children = tab.g_tree.get_children()
                self.assertEqual(len(children), 3)
                tab.g_tree.selection_set(children[:2])
                tab._delete_term()
                self.assertEqual(len(tab.g_tree.get_children()), 1)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
