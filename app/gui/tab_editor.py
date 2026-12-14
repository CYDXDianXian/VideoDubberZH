from __future__ import annotations

import json
import sys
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


def sync_segment_texts(
    segments: list[Segment],
    indices: list[int],
    *,
    direction: str = "tts_to_sub",
) -> tuple[int, int, int]:
    """Batch-sync tts_text and sub_text for selected segment indices.

    Returns (changed, unchanged, skipped_empty). Empty source texts are skipped to
    prevent accidentally wiping existing counterpart text.
    """
    if direction not in ("tts_to_sub", "sub_to_tts"):
        raise ValueError(f"Unsupported sync direction: {direction}")

    valid_indices = sorted({i for i in indices if 0 <= i < len(segments)})
    changed = 0
    unchanged = 0
    skipped_empty = 0

    for idx in valid_indices:
        seg = segments[idx]
        if direction == "tts_to_sub":
            src_val = seg.tts_text.strip()
            if not src_val:
                skipped_empty += 1
                continue
            if seg.sub_text == src_val:
                unchanged += 1
            else:
                seg.sub_text = src_val
                changed += 1
        else:
            src_val = seg.sub_text.strip()
            if not src_val:
                skipped_empty += 1
                continue
            if seg.tts_text == src_val:
                unchanged += 1
            else:
                seg.tts_text = src_val
                changed += 1

    return changed, unchanged, skipped_empty


def sync_tts_to_sub_segments(segments: list[Segment], indices: list[int]) -> tuple[int, int, int]:
    """Copy tts_text into sub_text for selected indices."""
    return sync_segment_texts(segments, indices, direction="tts_to_sub")


def sync_sub_to_tts_segments(segments: list[Segment], indices: list[int]) -> tuple[int, int, int]:
    """Copy sub_text into tts_text for selected indices."""
    return sync_segment_texts(segments, indices, direction="sub_to_tts")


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
        self.selected_indices: list[int] = []
        self.max_speed_warn: float = 1.28
        self._mod_key = "Cmd" if sys.platform == "darwin" else "Ctrl"

        self._build_ui()
        self._update_selection_ui()
        self._set_single_editor_enabled(False)

    def _build_ui(self) -> None:
        # Top toolbar
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 6))

        self.info_var = tk.StringVar(value="当前未加载任务译文。运行任务或加载历史断点后可在此审校修改。")
        ttk.Label(top, textvariable=self.info_var).pack(side="left", fill="x", expand=True)

        ttk.Button(top, text="导入译文 JSON", command=self._import_json).pack(side="right", padx=3)
        ttk.Button(top, text="导出译文 JSON", command=self._export_json).pack(side="right", padx=3)
        ttk.Button(top, text="保存并继续合成成片", command=self._save_and_resume).pack(side="right", padx=3)

        # Batch selection & sync bar
        batch_bar = ttk.Frame(self)
        batch_bar.pack(fill="x", pady=(0, 6))

        ttk.Button(batch_bar, text="全选", width=6, command=self._select_all).pack(side="left", padx=(0, 3))
        ttk.Button(batch_bar, text="选差异句", width=8, command=self._select_diff_tts_sub).pack(side="left", padx=3)
        ttk.Button(batch_bar, text="选超速句", width=8, command=self._select_overspeed).pack(side="left", padx=3)
        ttk.Button(batch_bar, text="取消选择", width=8, command=self._clear_selection).pack(side="left", padx=3)

        self.sel_info_var = tk.StringVar(value="")
        ttk.Label(batch_bar, textvariable=self.sel_info_var, foreground="#555555").pack(side="left", padx=(10, 0))

        self.batch_sync_sub_btn = ttk.Button(
            batch_bar,
            text="批量: 字幕稿 → 配音稿",
            command=self._batch_sync_sub_to_tts,
        )
        self.batch_sync_sub_btn.pack(side="right", padx=(4, 0))

        self.batch_sync_tts_btn = ttk.Button(
            batch_bar,
            text="批量: 配音稿 → 字幕稿",
            command=self._batch_sync_tts_to_sub,
        )
        self.batch_sync_tts_btn.pack(side="right", padx=4)

        # Treeview table (multi-select enabled)
        table_frame = ttk.Frame(self)
        table_frame.pack(fill="both", expand=True)

        cols = ("id", "time", "slot", "src", "tts", "sub", "speed")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", selectmode="extended")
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
        for seq in ("<Control-a>", "<Control-A>", "<Command-a>", "<Command-A>"):
            self.tree.bind(seq, self._on_tree_select_all)
        self.tree.bind("<Escape>", self._on_tree_escape)

        # Right-click context menu on treeview
        self.tree_menu = tk.Menu(self.tree, tearoff=0)
        self.tree_menu.add_command(label="批量同步：配音稿 → 字幕稿", command=self._batch_sync_tts_to_sub)
        self.tree_menu.add_command(label="批量同步：字幕稿 → 配音稿", command=self._batch_sync_sub_to_tts)
        self.tree_menu.add_separator()
        self.tree_menu.add_command(label="全选", command=self._select_all)
        self.tree_menu.add_command(label="仅选配音与字幕差异句", command=self._select_diff_tts_sub)
        self.tree_menu.add_command(label="仅选超速句", command=self._select_overspeed)
        self.tree_menu.add_command(label="取消选择", command=self._clear_selection)

        self.tree.bind("<Button-3>", self._show_tree_menu)
        if sys.platform == "darwin":
            self.tree.bind("<Button-2>", self._show_tree_menu)
            self.tree.bind("<Control-Button-1>", self._show_tree_menu)

        # Bottom edit panel
        edit_box = ttk.LabelFrame(self, text="单句编辑区（单选时修改后点击「应用本句修改」，多选时请使用上方批量按钮）", padding=8)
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
        self.copy_tts_to_sub_btn = ttk.Button(btn_row, text="配音稿 → 字幕稿", command=self._copy_tts_to_sub)
        self.copy_tts_to_sub_btn.pack(side="left", padx=4)
        self.copy_sub_to_tts_btn = ttk.Button(btn_row, text="字幕稿 → 配音稿", command=self._copy_sub_to_tts)
        self.copy_sub_to_tts_btn.pack(side="left", padx=4)
        self.ai_compress_btn = ttk.Button(btn_row, text="单句 AI 润色压缩", command=self._ai_compress_selected)
        self.ai_compress_btn.pack(side="left", padx=4)
        self.apply_edit_btn = ttk.Button(btn_row, text="应用本句修改", command=self._apply_current_edit)
        self.apply_edit_btn.pack(side="left", padx=4)

    def _set_single_editor_enabled(self, enabled: bool) -> None:
        text_state = "normal" if enabled else "disabled"
        text_bg = "white" if enabled else "#F5F5F5"
        btn_state = "normal" if enabled else "disabled"

        for widget in (self.tts_text, self.sub_text):
            widget.configure(state=text_state, bg=text_bg)
        for btn in (self.copy_tts_to_sub_btn, self.copy_sub_to_tts_btn, self.ai_compress_btn, self.apply_edit_btn):
            btn.configure(state=btn_state)

    def _set_src_text(self, text: str) -> None:
        self.src_text.configure(state="normal")
        self.src_text.delete("1.0", "end")
        if text:
            self.src_text.insert("1.0", text)
        self.src_text.configure(state="disabled")

    def _clear_edit_inputs(self) -> None:
        for widget in (self.tts_text, self.sub_text):
            prev_state = str(widget.cget("state"))
            if prev_state != "normal":
                widget.configure(state="normal")
            widget.delete("1.0", "end")
            if prev_state != "normal":
                widget.configure(state=prev_state)

    def _update_selection_ui(self) -> None:
        n = len(self.selected_indices)
        total = len(self.segments)
        self.sel_info_var.set(f"已选 {n} / {total} 句（{self._mod_key} 多选，Shift 连选）")
        suffix = f" ({n})" if n > 0 else ""
        self.batch_sync_tts_btn.configure(text=f"批量: 配音稿 → 字幕稿{suffix}")
        self.batch_sync_sub_btn.configure(text=f"批量: 字幕稿 → 配音稿{suffix}")

    def load_job(self, job_dir: Path, max_speed: float = 1.28) -> None:
        self.current_job_dir = job_dir
        self.max_speed_warn = max_speed
        self.segments = load_segments_from_job(job_dir)
        self.selected_idx = None
        self.selected_indices = []
        self._refresh_tree()
        self._on_select()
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
        raw_sel = self.tree.selection()
        indices: list[int] = []
        for iid in raw_sel:
            try:
                idx = int(iid)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(self.segments):
                indices.append(idx)
        self.selected_indices = sorted(set(indices))
        self._update_selection_ui()

        if len(self.selected_indices) == 1:
            idx = self.selected_indices[0]
            self.selected_idx = idx
            seg = self.segments[idx]
            self._set_src_text(seg.text_src)
            self._set_single_editor_enabled(True)
            self.tts_text.delete("1.0", "end")
            self.tts_text.insert("1.0", seg.tts_text)
            self.sub_text.delete("1.0", "end")
            self.sub_text.insert("1.0", seg.sub_text)
        elif len(self.selected_indices) > 1:
            self.selected_idx = None
            self._set_src_text(
                f"已同时选中 {len(self.selected_indices)} 句（多选模式）。"
                "请使用上方「批量: 配音稿 → 字幕稿」或「批量: 字幕稿 → 配音稿」执行批量同步；"
                "单选 1 句可恢复逐字编辑。"
            )
            self._clear_edit_inputs()
            self._set_single_editor_enabled(False)
        else:
            self.selected_idx = None
            self._set_src_text("")
            self._clear_edit_inputs()
            self._set_single_editor_enabled(False)

    def _on_tree_select_all(self, _event: object = None) -> str:
        self._select_all()
        return "break"

    def _on_tree_escape(self, _event: object = None) -> str:
        self._clear_selection()
        return "break"

    def _show_tree_menu(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        row_iid = self.tree.identify_row(event.y)
        if row_iid:
            if row_iid not in self.tree.selection():
                self.tree.selection_set(row_iid)
                self._on_select()
        try:
            self.tree_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.tree_menu.grab_release()

    def _select_indices(self, indices: list[int]) -> None:
        valid = [str(i) for i in indices if 0 <= i < len(self.segments)]
        if valid:
            self.tree.selection_set(valid)
            self.tree.see(valid[0])
        else:
            self.tree.selection_remove(self.tree.selection())
        self._on_select()

    def _select_all(self) -> None:
        self._select_indices(list(range(len(self.segments))))

    def _select_diff_tts_sub(self) -> None:
        diff_indices = [i for i, s in enumerate(self.segments) if s.tts_text.strip() != s.sub_text.strip()]
        self._select_indices(diff_indices)
        if not diff_indices and self.segments:
            self.log_fn("[Editor] 当前所有句段的配音稿与字幕稿一致，无差异句。")

    def _select_overspeed(self) -> None:
        over_indices = [i for i, s in enumerate(self.segments) if s.speed_ratio > self.max_speed_warn]
        self._select_indices(over_indices)
        if not over_indices and self.segments:
            self.log_fn(f"[Editor] 当前没有超过 {self.max_speed_warn:.2f}x 语速告警阈值的句段。")

    def _clear_selection(self) -> None:
        self.tree.selection_remove(self.tree.selection())
        self._on_select()

    def _copy_tts_to_sub(self) -> None:
        if self.selected_idx is None:
            return
        txt = self.tts_text.get("1.0", "end").strip()
        self.sub_text.delete("1.0", "end")
        self.sub_text.insert("1.0", txt)

    def _copy_sub_to_tts(self) -> None:
        if self.selected_idx is None:
            return
        txt = self.sub_text.get("1.0", "end").strip()
        self.tts_text.delete("1.0", "end")
        self.tts_text.insert("1.0", txt)

    def _batch_sync_tts_to_sub(self) -> None:
        self._batch_sync_direction("tts_to_sub")

    def _batch_sync_sub_to_tts(self) -> None:
        self._batch_sync_direction("sub_to_tts")

    def _batch_sync_direction(self, direction: str) -> None:
        if not self.selected_indices:
            messagebox.showinfo(
                "提示",
                f"请先在表格中选择一条或多条句段（支持 Shift 连选、{self._mod_key} 多选或点击「全选」）。",
            )
            return

        widget_edited = False
        if len(self.selected_indices) == 1 and self.selected_idx == self.selected_indices[0]:
            seg = self.segments[self.selected_idx]
            if direction == "tts_to_sub":
                ed = self.tts_text.get("1.0", "end").strip()
                if ed and ed != seg.tts_text:
                    seg.tts_text = ed
                    widget_edited = True
            else:
                ed = self.sub_text.get("1.0", "end").strip()
                if ed and ed != seg.sub_text:
                    seg.sub_text = ed
                    widget_edited = True

        changed, unchanged, skipped_empty = sync_segment_texts(
            self.segments,
            self.selected_indices,
            direction=direction,
        )

        if self.current_job_dir and (changed > 0 or widget_edited):
            save_segments_to_job(self.current_job_dir, self.segments)

        y_pos = self.tree.yview()
        saved_iids = [str(i) for i in self.selected_indices]
        self._refresh_tree()
        if saved_iids:
            self.tree.selection_set(saved_iids)
        if y_pos:
            self.tree.yview_moveto(y_pos[0])
        self._on_select()

        dir_label = "配音稿 → 字幕稿" if direction == "tts_to_sub" else "字幕稿 → 配音稿"
        msg = (
            f"[Editor] 批量同步（{dir_label}）完成："
            f"选中 {len(saved_iids)} 句，更新 {changed} 句，{unchanged} 句原本一致"
        )
        if skipped_empty > 0:
            msg += f"，跳过 {skipped_empty} 句空文本"
        self.log_fn(msg + "。")

    def _apply_current_edit(self) -> None:
        if self.selected_idx is None or self.selected_idx >= len(self.segments):
            return
        seg = self.segments[self.selected_idx]
        seg.tts_text = self.tts_text.get("1.0", "end").strip()
        seg.sub_text = self.sub_text.get("1.0", "end").strip() or seg.tts_text
        if self.current_job_dir:
            save_segments_to_job(self.current_job_dir, self.segments)
        y_pos = self.tree.yview()
        saved_idx = self.selected_idx
        self._refresh_tree()
        self.tree.selection_set(str(saved_idx))
        if y_pos:
            self.tree.yview_moveto(y_pos[0])
        self.tree.see(str(saved_idx))
        self._on_select()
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
        target_idx = self.selected_idx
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
                    y_pos = self.tree.yview()
                    self._refresh_tree()
                    if 0 <= target_idx < len(self.segments):
                        self.tree.selection_set(str(target_idx))
                        if y_pos:
                            self.tree.yview_moveto(y_pos[0])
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
            self.selected_idx = None
            self.selected_indices = []
            save_segments_to_job(self.current_job_dir, self.segments)
            self._refresh_tree()
            self._on_select()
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
