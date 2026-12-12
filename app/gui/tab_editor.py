from __future__ import annotations

import json
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

from app.config import AppConfigManager
from app.core.translator import can_use_llm, compress_segments_with_llm
from app.models import Segment
from app.pipeline import load_segments_from_job, save_segments_to_job


def _fmt_mmss(ms: int) -> str:
    sec = max(0, ms) / 1000.0
    m = int(sec // 60)
    s = sec % 60
    return f"{m:02d}:{s:04.1f}"


class SubtitleEditorTab(ttk.Frame):
    def __init__(
        self,
        parent: ttk.Notebook,
        cfg_mgr: AppConfigManager,
        on_resume_from_tts: Callable[[Path], None],
        log_fn: Callable[[str], None],
    ) -> None:
        super().__init__(parent, padding=10)
        self.cfg_mgr = cfg_mgr
        self.on_resume_from_tts = on_resume_from_tts
        self.log_fn = log_fn

        self.current_job_dir: Path | None = None
        self.segments: list[Segment] = []
        self.selected_idx: int | None = None
        self.max_speed_warn: float = 1.28

        self._build_ui()

    def _build_ui(self) -> None:
        # Top toolbar
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 6))

        self.info_var = tk.StringVar(value="当前未加载任务译文。运行任务或加载历史断点后可在此审校修改。")
        ttk.Label(top, textvariable=self.info_var).pack(side="left", fill="x", expand=True)

        ttk.Button(top, text="导入译文 JSON", command=self._import_json).pack(side="right", padx=3)
        ttk.Button(top, text="导出译文 JSON", command=self._export_json).pack(side="right", padx=3)
        ttk.Button(top, text="保存并继续合成成片", command=self._save_and_resume).pack(side="right", padx=3)

        # Treeview table
        table_frame = ttk.Frame(self)
        table_frame.pack(fill="both", expand=True)

        cols = ("id", "time", "slot", "src", "tts", "sub", "speed")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", selectmode="browse")
        self.tree.heading("id", text="#")
        self.tree.heading("time", text="时间段")
        self.tree.heading("slot", text="窗口(s)")
        self.tree.heading("src", text="原文")
        self.tree.heading("tts", text="中文配音稿")
        self.tree.heading("sub", text="中文字幕稿")
        self.tree.heading("speed", text="语速")

        self.tree.column("id", width=42, anchor="center", stretch=False)
        self.tree.column("time", width=110, anchor="center", stretch=False)
        self.tree.column("slot", width=62, anchor="center", stretch=False)
        self.tree.column("src", width=260, anchor="w")
        self.tree.column("tts", width=250, anchor="w")
        self.tree.column("sub", width=250, anchor="w")
        self.tree.column("speed", width=64, anchor="center", stretch=False)

        self.tree.tag_configure("overspeed", background="#FFF0D6")

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        # Bottom edit panel
        edit_box = ttk.LabelFrame(self, text="单句编辑区（修改后点击「应用本句修改」，全部改完点击右上角「保存并继续合成成片」）", padding=8)
        edit_box.pack(fill="x", pady=(8, 0))

        edit_box.columnconfigure(1, weight=1)

        ttk.Label(edit_box, text="原文参考:").grid(row=0, column=0, sticky="nw", padx=(0, 8), pady=3)
        self.src_text = tk.Text(edit_box, height=2, wrap="word", state="disabled", bg="#F5F5F5")
        self.src_text.grid(row=0, column=1, columnspan=2, sticky="ew", pady=3)

        ttk.Label(edit_box, text="中文配音稿:").grid(row=1, column=0, sticky="nw", padx=(0, 8), pady=3)
        self.tts_text = tk.Text(edit_box, height=2, wrap="word")
        self.tts_text.grid(row=1, column=1, columnspan=2, sticky="ew", pady=3)

        ttk.Label(edit_box, text="中文字幕稿:").grid(row=2, column=0, sticky="nw", padx=(0, 8), pady=3)
        self.sub_text = tk.Text(edit_box, height=2, wrap="word")
        self.sub_text.grid(row=2, column=1, columnspan=2, sticky="ew", pady=3)

        btn_row = ttk.Frame(edit_box)
        btn_row.grid(row=3, column=1, columnspan=2, sticky="e", pady=(6, 0))
        ttk.Button(btn_row, text="同步配音稿到字幕稿", command=self._copy_tts_to_sub).pack(side="left", padx=4)
        ttk.Button(btn_row, text="单句 AI 润色压缩", command=self._ai_compress_selected).pack(side="left", padx=4)
        ttk.Button(btn_row, text="应用本句修改", command=self._apply_current_edit).pack(side="left", padx=4)

    def load_job(self, job_dir: Path, max_speed: float = 1.28) -> None:
        self.current_job_dir = job_dir
        self.max_speed_warn = max_speed
        self.segments = load_segments_from_job(job_dir)
        self.selected_idx = None
        self._refresh_tree()
        over = sum(1 for s in self.segments if s.speed_ratio > self.max_speed_warn)
        self.info_var.set(f"已加载任务: {job_dir.name} | 共 {len(self.segments)} 句 | 超速告警: {over} 句")

    def _refresh_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for idx, s in enumerate(self.segments):
            t_range = f"{_fmt_mmss(s.start_ms)}-{_fmt_mmss(s.end_ms)}"
            slot_s = f"{s.slot_ms/1000:.1f}"
            spd = f"{s.speed_ratio:.2f}x" if s.raw_tts_ms > 0 else "-"
            tags = ("overspeed",) if s.speed_ratio > self.max_speed_warn else ()
            self.tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(s.id, t_range, slot_s, s.text_src, s.tts_text, s.sub_text, spd),
                tags=tags,
            )

    def _on_select(self, _event: object = None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        self.selected_idx = idx
        seg = self.segments[idx]

        self.src_text.configure(state="normal")
        self.src_text.delete("1.0", "end")
        self.src_text.insert("1.0", seg.text_src)
        self.src_text.configure(state="disabled")

        self.tts_text.delete("1.0", "end")
        self.tts_text.insert("1.0", seg.tts_text)

        self.sub_text.delete("1.0", "end")
        self.sub_text.insert("1.0", seg.sub_text)

    def _copy_tts_to_sub(self) -> None:
        txt = self.tts_text.get("1.0", "end").strip()
        self.sub_text.delete("1.0", "end")
        self.sub_text.insert("1.0", txt)

    def _apply_current_edit(self) -> None:
        if self.selected_idx is None or self.selected_idx >= len(self.segments):
            return
        seg = self.segments[self.selected_idx]
        seg.tts_text = self.tts_text.get("1.0", "end").strip()
        seg.sub_text = self.sub_text.get("1.0", "end").strip() or seg.tts_text
        if self.current_job_dir:
            save_segments_to_job(self.current_job_dir, self.segments)
        self._refresh_tree()
        self.tree.selection_set(str(self.selected_idx))
        self.tree.see(str(self.selected_idx))
        self.log_fn(f"[Editor] 已保存句 #{seg.id} 的译文修改。")

    def _ai_compress_selected(self) -> None:
        if self.selected_idx is None or self.selected_idx >= len(self.segments):
            messagebox.showinfo("提示", "请先在表格中选择一条句段。")
            return
        app_cfg = self.cfg_mgr.load_config()
        trans_cfg = app_cfg.get("translation") or {}
        if not can_use_llm(trans_cfg):
            messagebox.showwarning("提示", "单句 AI 润色需要选择大模型翻译引擎并配置 API Key（或本地 Ollama）。")
            return
        seg = self.segments[self.selected_idx]
        proxy = str((app_cfg.get("network") or {}).get("proxy") or "")
        glossary_name = str((app_cfg.get("defaults") or {}).get("glossary_name") or "")
        glossary = self.cfg_mgr.get_glossary_terms(glossary_name)

        def worker() -> None:
            ratio = max(1.3, seg.speed_ratio)
            updated = compress_segments_with_llm([seg], {seg.id: ratio}, trans_cfg, glossary, proxy, self.log_fn)
            def finish() -> None:
                if updated > 0:
                    if self.current_job_dir:
                        save_segments_to_job(self.current_job_dir, self.segments)
                    self._refresh_tree()
                    if self.selected_idx is not None:
                        self.tree.selection_set(str(self.selected_idx))
                        self._on_select()
                else:
                    messagebox.showinfo("提示", "模型未进一步缩短该句，请手动微调。")

            self.after(0, finish)

        threading.Thread(target=worker, daemon=True).start()

    def _export_json(self) -> None:
        if not self.segments:
            messagebox.showinfo("提示", "当前没有可导出的句段。")
            return
        path = filedialog.asksaveasfilename(
            title="导出译文稿 JSON",
            defaultextension=".json",
            filetypes=[("JSON 文件", "*.json")],
        )
        if not path:
            return
        Path(path).write_text(
            json.dumps([s.to_dict() for s in self.segments], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.log_fn(f"[Editor] 已导出译文稿至: {path}")

    def _import_json(self) -> None:
        if not self.current_job_dir:
            messagebox.showinfo("提示", "请先加载或运行一个任务后再导入译文。")
            return
        path = filedialog.askopenfilename(title="导入译文稿 JSON", filetypes=[("JSON 文件", "*.json")])
        if not path:
            return
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            self.segments = [Segment.from_dict(x) for x in raw]
            save_segments_to_job(self.current_job_dir, self.segments)
            self._refresh_tree()
            self.log_fn(f"[Editor] 已导入 {len(self.segments)} 条译文并保存至任务目录。")
        except Exception as exc:
            messagebox.showerror("导入失败", f"JSON 格式有误: {exc}")

    def _save_and_resume(self) -> None:
        if not self.current_job_dir or not self.segments:
            messagebox.showinfo("提示", "请先加载任务译文。")
            return
        if self.selected_idx is not None:
            self._apply_current_edit()
        save_segments_to_job(self.current_job_dir, self.segments)
        self.on_resume_from_tts(self.current_job_dir)
