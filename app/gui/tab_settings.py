from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Callable

from app import __version__
from app.config import AppConfigManager, LLM_PRESETS, apply_hf_endpoint_env
from app.core.glossary import (
    GlossaryMergeStats,
    GlossaryParseResult,
    export_glossary_file,
    merge_glossary_terms,
    parse_glossary_text,
    read_text_with_fallback,
)
from app.core.translator import test_llm_connection
from app.env import (
    get_app_root,
    get_environment_summary,
    get_whisper_models_dir,
    is_frozen_app,
    sanitize_filename,
    subprocess_no_window_kwargs,
)


class SettingsTab(ttk.Frame):
    def __init__(
        self,
        parent: ttk.Notebook,
        cfg_mgr: AppConfigManager,
        on_glossaries_changed: Callable[[], None],
        log_fn: Callable[[str], None],
        on_settings_saved: Callable[[dict[str, object]], None] | None = None,
        on_check_update: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent, padding=10)
        self.cfg_mgr = cfg_mgr
        self.on_glossaries_changed = on_glossaries_changed
        self.log_fn = log_fn
        self.on_settings_saved = on_settings_saved
        self.on_check_update = on_check_update

        self.app_cfg = self.cfg_mgr.load_config()
        self.glossaries = self.cfg_mgr.load_glossaries()
        self._build_ui()
        self._load_into_widgets()

    def _build_ui(self) -> None:
        # 1. Translation API section
        api_frame = ttk.LabelFrame(self, text="大模型翻译引擎与网络代理设置", padding=10)
        api_frame.pack(fill="x", pady=(0, 8))
        api_frame.columnconfigure(1, weight=1)
        api_frame.columnconfigure(3, weight=1)

        self.engine_var = tk.StringVar(value="llm")
        eng_row = ttk.Frame(api_frame)
        eng_row.grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 6))
        ttk.Radiobutton(eng_row, text="AI 大模型语境精翻（推荐）", variable=self.engine_var, value="llm").pack(side="left", padx=(0, 14))
        ttk.Radiobutton(eng_row, text="免费在线机翻（免 Key 兜底）", variable=self.engine_var, value="free").pack(side="left", padx=(0, 14))
        self.fallback_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(eng_row, text="未填 Key 时自动回退免费翻译", variable=self.fallback_var).pack(side="left")

        ttk.Label(api_frame, text="接口预设:").grid(row=1, column=0, sticky="w", pady=3)
        self.preset_var = tk.StringVar(value="DeepSeek")
        preset_cb = ttk.Combobox(api_frame, textvariable=self.preset_var, values=list(LLM_PRESETS.keys()), state="readonly")
        preset_cb.grid(row=1, column=1, sticky="ew", padx=(6, 14), pady=3)
        preset_cb.bind("<<ComboboxSelected>>", self._on_preset_selected)

        ttk.Label(api_frame, text="协议类型:").grid(row=1, column=2, sticky="w", pady=3)
        self.provider_var = tk.StringVar(value="openai")
        ttk.Combobox(api_frame, textvariable=self.provider_var, values=["openai", "gemini"], state="readonly").grid(
            row=1, column=3, sticky="ew", padx=(6, 0), pady=3
        )

        ttk.Label(api_frame, text="API Base URL:").grid(row=2, column=0, sticky="w", pady=3)
        self.base_var = tk.StringVar()
        ttk.Entry(api_frame, textvariable=self.base_var).grid(row=2, column=1, sticky="ew", padx=(6, 14), pady=3)

        ttk.Label(api_frame, text="模型名称:").grid(row=2, column=2, sticky="w", pady=3)
        self.model_var = tk.StringVar()
        ttk.Entry(api_frame, textvariable=self.model_var).grid(row=2, column=3, sticky="ew", padx=(6, 0), pady=3)

        ttk.Label(api_frame, text="API Key:").grid(row=3, column=0, sticky="w", pady=3)
        key_frame = ttk.Frame(api_frame)
        key_frame.grid(row=3, column=1, sticky="ew", padx=(6, 14), pady=3)
        self.key_var = tk.StringVar()
        self.key_entry = ttk.Entry(key_frame, textvariable=self.key_var, show="*")
        self.key_entry.pack(side="left", fill="x", expand=True)
        self._show_key = False
        ttk.Button(key_frame, text="显示", width=5, command=self._toggle_key).pack(side="left", padx=(4, 0))

        ttk.Label(api_frame, text="HTTP 代理(选填):").grid(row=3, column=2, sticky="w", pady=3)
        self.proxy_var = tk.StringVar()
        ttk.Entry(api_frame, textvariable=self.proxy_var).grid(row=3, column=3, sticky="ew", padx=(6, 0), pady=3)

        ttk.Label(api_frame, text="Whisper 模型源:").grid(row=4, column=0, sticky="w", pady=3)
        self.hf_endpoint_var = tk.StringVar(value="https://hf-mirror.com")
        ttk.Combobox(
            api_frame,
            textvariable=self.hf_endpoint_var,
            values=["https://hf-mirror.com", "https://huggingface.co"],
        ).grid(row=4, column=1, sticky="ew", padx=(6, 14), pady=3)

        ttk.Label(api_frame, text="Whisper 模型目录:").grid(row=4, column=2, sticky="w", pady=3)
        models_row = ttk.Frame(api_frame)
        models_row.grid(row=4, column=3, sticky="ew", padx=(6, 0), pady=3)
        self.models_dir_var = tk.StringVar(value=str(get_whisper_models_dir()))
        ttk.Entry(models_row, textvariable=self.models_dir_var, state="readonly").pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(models_row, text="打开目录", width=8, command=self._open_models_dir).pack(side="left", padx=(4, 0))

        btn_row = ttk.Frame(api_frame)
        btn_row.grid(row=5, column=0, columnspan=4, sticky="e", pady=(6, 0))
        ttk.Button(btn_row, text="测试 API 连接", command=self._test_api).pack(side="left", padx=4)
        ttk.Button(btn_row, text="保存全部设置", command=self._save_settings).pack(side="left", padx=4)

        # 2. Glossary section
        gloss_frame = ttk.LabelFrame(self, text="领域专业术语表管理（翻译时自动注入提示词并保护专有名词）", padding=10)
        gloss_frame.pack(fill="both", expand=True, pady=(0, 8))

        g_top = ttk.Frame(gloss_frame)
        g_top.pack(fill="x", pady=(0, 6))
        ttk.Label(g_top, text="当前术语表:").pack(side="left")
        self.gloss_var = tk.StringVar()
        self.gloss_cb = ttk.Combobox(g_top, textvariable=self.gloss_var, state="readonly", width=24)
        self.gloss_cb.pack(side="left", padx=6)
        self.gloss_cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_glossary_table())
        self.gloss_count_var = tk.StringVar(value="共 0 条")
        ttk.Label(g_top, textvariable=self.gloss_count_var, foreground="#555555").pack(side="left", padx=(0, 8))
        ttk.Button(g_top, text="新建术语表", command=self._new_glossary).pack(side="left", padx=3)
        ttk.Button(g_top, text="批量导入", command=self._open_batch_import_dialog).pack(side="left", padx=3)
        ttk.Button(g_top, text="导出术语表", command=self._export_glossary).pack(side="left", padx=3)
        ttk.Button(g_top, text="保存术语表", command=self._save_glossaries).pack(side="right", padx=3)

        g_mid = ttk.Frame(gloss_frame)
        g_mid.pack(fill="both", expand=True)
        self.g_tree = ttk.Treeview(g_mid, columns=("src", "zh"), show="headings", height=6)
        self.g_tree.heading("src", text="英文 / 原词")
        self.g_tree.heading("zh", text="规范中文译名")
        self.g_tree.column("src", width=260)
        self.g_tree.column("zh", width=340)
        vsb = ttk.Scrollbar(g_mid, orient="vertical", command=self.g_tree.yview)
        self.g_tree.configure(yscrollcommand=vsb.set)
        self.g_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.g_tree.bind("<<TreeviewSelect>>", self._on_glossary_row_select)

        g_add = ttk.Frame(gloss_frame)
        g_add.pack(fill="x", pady=(6, 0))
        ttk.Label(g_add, text="原词:").pack(side="left")
        self.term_src_var = tk.StringVar()
        ttk.Entry(g_add, textvariable=self.term_src_var, width=24).pack(side="left", padx=4)
        ttk.Label(g_add, text="译名:").pack(side="left")
        self.term_zh_var = tk.StringVar()
        ttk.Entry(g_add, textvariable=self.term_zh_var, width=28).pack(side="left", padx=4)
        ttk.Button(g_add, text="添加/更新", command=self._add_term).pack(side="left", padx=4)
        ttk.Button(g_add, text="删除选中", command=self._delete_term).pack(side="left", padx=4)

        # 3. Environment & Maintenance section
        env_frame = ttk.LabelFrame(self, text="运行环境状态与组件维护", padding=8)
        env_frame.pack(fill="x", pady=(0, 8))

        self.env_var = tk.StringVar(value="正在检测本地运行环境...")
        ttk.Label(env_frame, textvariable=self.env_var, wraplength=820, justify="left").pack(side="left", fill="x", expand=True)
        env_btns = ttk.Frame(env_frame)
        env_btns.pack(side="right")
        ttk.Button(env_btns, text="刷新检测", command=self._refresh_env).pack(side="left", padx=3)
        self.ytdlp_btn = ttk.Button(env_btns, text="升级 yt-dlp", command=self._upgrade_ytdlp)
        self.ytdlp_btn.pack(side="left", padx=3)
        self.whisper_btn = ttk.Button(env_btns, text="安装本地 Whisper", command=self._install_whisper)
        self.whisper_btn.pack(side="left", padx=3)
        if is_frozen_app():
            self.ytdlp_btn.configure(text="yt-dlp 已内置", state="disabled")

        # 4. Version & Auto-Update section
        upd_frame = ttk.LabelFrame(self, text="版本与自动更新", padding=8)
        upd_frame.pack(fill="x")

        upd_left = ttk.Frame(upd_frame)
        upd_left.pack(side="left", fill="x", expand=True)
        ttk.Label(upd_left, text=f"当前版本: v{__version__}").pack(side="left", padx=(0, 12))
        self.update_status_var = tk.StringVar(value="状态: 尚未检查")
        ttk.Label(upd_left, textvariable=self.update_status_var, foreground="#555555").pack(side="left")

        self.check_update_btn = ttk.Button(upd_frame, text="检查更新", command=self._on_check_update_clicked)
        self.check_update_btn.pack(side="right", padx=(8, 0))
        self.auto_check_update_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            upd_frame,
            text="启动时自动检查更新",
            variable=self.auto_check_update_var,
            command=self._on_auto_check_toggled,
        ).pack(side="right", padx=(0, 8))

    def _load_into_widgets(self) -> None:
        t = self.app_cfg.get("translation") or {}
        n = self.app_cfg.get("network") or {}
        self.engine_var.set(str(t.get("engine") or "llm"))
        self.fallback_var.set(bool(t.get("fallback_free_if_no_key", True)))
        self.preset_var.set(str(t.get("preset_name") or "DeepSeek"))
        self.provider_var.set(str(t.get("provider_type") or "openai"))
        self.base_var.set(str(t.get("api_base") or ""))
        self.model_var.set(str(t.get("model") or ""))
        self.key_var.set(str(t.get("api_key") or ""))
        self.proxy_var.set(str(n.get("proxy") or ""))
        hf_ep = str(n.get("hf_endpoint")) if "hf_endpoint" in n else "https://hf-mirror.com"
        self.hf_endpoint_var.set(hf_ep)
        apply_hf_endpoint_env(hf_ep)

        u = self.app_cfg.get("update") or {}
        self.auto_check_update_var.set(bool(u.get("auto_check", True)))

        names = list(self.glossaries.keys())
        self.gloss_cb["values"] = names
        if names:
            self.gloss_var.set(names[0])
            self._refresh_glossary_table()

        threading.Thread(target=self._refresh_env, daemon=True).start()

    def _on_preset_selected(self, _e: object = None) -> None:
        p = LLM_PRESETS.get(self.preset_var.get())
        if p:
            self.provider_var.set(p["provider_type"])
            self.base_var.set(p["api_base"])
            self.model_var.set(p["model"])

    def _toggle_key(self) -> None:
        self._show_key = not self._show_key
        self.key_entry.configure(show="" if self._show_key else "*")

    def _collect_trans_cfg(self) -> dict[str, object]:
        t = dict(self.app_cfg.get("translation") or {})
        t.update(
            {
                "engine": self.engine_var.get(),
                "fallback_free_if_no_key": self.fallback_var.get(),
                "preset_name": self.preset_var.get(),
                "provider_type": self.provider_var.get(),
                "api_base": self.base_var.get().strip(),
                "model": self.model_var.get().strip(),
                "api_key": self.key_var.get().strip(),
            }
        )
        return t

    def set_engine(self, engine: str) -> None:
        eng = "free" if str(engine).strip().lower() == "free" else "llm"
        self.engine_var.set(eng)
        self.app_cfg.setdefault("translation", {})["engine"] = eng

    def _save_settings(self) -> None:
        self.app_cfg = self.cfg_mgr.load_config()
        self.app_cfg["translation"] = self._collect_trans_cfg()
        net = self.app_cfg.setdefault("network", {})
        net["proxy"] = self.proxy_var.get().strip()
        net["hf_endpoint"] = self.hf_endpoint_var.get().strip()
        apply_hf_endpoint_env(str(net["hf_endpoint"]))
        self.app_cfg.setdefault("update", {})["auto_check"] = self.auto_check_update_var.get()
        self.cfg_mgr.save_config(self.app_cfg)
        if self.on_settings_saved:
            self.on_settings_saved(self.app_cfg)
        self.log_fn("[Settings] 翻译引擎、网络代理与模型源设置已保存。")
        messagebox.showinfo("已保存", "配置已保存至本地 config.json。")

    def _open_models_dir(self) -> None:
        models_dir = get_whisper_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt" and hasattr(os, "startfile"):
                os.startfile(str(models_dir))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(models_dir)])
            else:
                subprocess.Popen(["xdg-open", str(models_dir)])
        except Exception as exc:
            messagebox.showinfo("Whisper 模型目录", f"模型目录路径:\n{models_dir}\n(打开失败: {exc})")

    def _test_api(self) -> None:
        trans_cfg = self._collect_trans_cfg()
        proxy = self.proxy_var.get().strip()

        def worker() -> None:
            ok, msg = test_llm_connection(trans_cfg, proxy=proxy)
            self.after(0, lambda: (messagebox.showinfo if ok else messagebox.showerror)("API 连接测试", msg))

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_glossary_table(self) -> None:
        self.g_tree.delete(*self.g_tree.get_children())
        name = self.gloss_var.get()
        terms = (self.glossaries.get(name) or {}).get("terms") or {}
        for k, v in terms.items():
            self.g_tree.insert("", "end", values=(k, v))
        self.gloss_count_var.set(f"共 {len(terms)} 条")

    def _on_glossary_row_select(self, _event: object = None) -> None:
        sel = self.g_tree.selection()
        if len(sel) != 1:
            return
        vals = self.g_tree.item(sel[0], "values")
        if len(vals) >= 2:
            self.term_src_var.set(str(vals[0]))
            self.term_zh_var.set(str(vals[1]))

    def _new_glossary(self) -> None:
        name = simpledialog.askstring("新建术语表", "请输入新术语表名称（如：Unreal Engine / 财务课程）：")
        if not name or not name.strip():
            return
        name = name.strip()
        if name not in self.glossaries:
            self.glossaries[name] = {"description": "用户自定义术语表", "terms": {}}
        self.gloss_cb["values"] = list(self.glossaries.keys())
        self.gloss_var.set(name)
        self._refresh_glossary_table()

    def _add_term(self) -> None:
        name = self.gloss_var.get()
        if not name:
            return
        src = self.term_src_var.get().strip()
        zh = self.term_zh_var.get().strip()
        if not src or not zh:
            return
        self.glossaries.setdefault(name, {"description": "", "terms": {}})["terms"][src] = zh
        self.term_src_var.set("")
        self.term_zh_var.set("")
        self._refresh_glossary_table()

    def _delete_term(self) -> None:
        name = self.gloss_var.get()
        sel = self.g_tree.selection()
        if not name or not sel:
            return
        terms = (self.glossaries.get(name) or {}).get("terms") or {}
        for item_id in sel:
            vals = self.g_tree.item(item_id, "values")
            if vals:
                terms.pop(str(vals[0]), None)
        self._refresh_glossary_table()

    def apply_batch_import(
        self,
        result: GlossaryParseResult,
        target_name: str,
        *,
        mode: str = "overwrite",
        import_multi_separately: bool = False,
        auto_save: bool = True,
    ) -> dict[str, GlossaryMergeStats]:
        """Apply parsed glossary terms into one or multiple glossaries."""
        stats_by_name: dict[str, GlossaryMergeStats] = {}

        if import_multi_separately and result.multi_glossaries:
            first_name = ""
            for g_name, g_entry in result.multi_glossaries.items():
                entry = self.glossaries.setdefault(
                    g_name,
                    {"description": str(g_entry.get("description") or "用户自定义术语表"), "terms": {}},
                )
                if not entry.get("description") and g_entry.get("description"):
                    entry["description"] = str(g_entry["description"])
                existing = entry.get("terms") or {}
                merged, stats = merge_glossary_terms(existing, g_entry.get("terms") or {}, mode=mode)
                entry["terms"] = merged
                stats_by_name[g_name] = stats
                if not first_name:
                    first_name = g_name
            if first_name:
                self.gloss_var.set(first_name)
        else:
            clean_target = target_name.strip()
            if not clean_target:
                raise ValueError("目标术语表名称不能为空")
            entry = self.glossaries.setdefault(clean_target, {"description": "用户自定义术语表", "terms": {}})
            existing = entry.get("terms") or {}
            merged, stats = merge_glossary_terms(existing, result.terms, mode=mode)
            entry["terms"] = merged
            stats_by_name[clean_target] = stats
            self.gloss_var.set(clean_target)

        self.gloss_cb["values"] = list(self.glossaries.keys())
        self._refresh_glossary_table()

        if auto_save:
            self.cfg_mgr.save_glossaries(self.glossaries)
            self.on_glossaries_changed()

        total_added = sum(s.added for s in stats_by_name.values())
        total_updated = sum(s.updated for s in stats_by_name.values())
        total_skipped = sum(s.skipped_existing for s in stats_by_name.values())
        save_note = "并已保存生效" if auto_save else "（尚未保存，请记得点击保存术语表）"
        self.log_fn(
            f"[Settings] 批量导入完成（涉及 {len(stats_by_name)} 个术语表）："
            f"新增 {total_added} 条，更新 {total_updated} 条，跳过已有 {total_skipped} 条{save_note}。"
        )
        return stats_by_name

    def _open_batch_import_dialog(self) -> None:
        GlossaryBatchImportDialog(self)

    def _export_glossary(self) -> None:
        name = self.gloss_var.get()
        entry = self.glossaries.get(name) or {}
        terms = entry.get("terms") or {}
        if not name or not terms:
            messagebox.showinfo("提示", "当前术语表为空，暂无可导出的词汇。")
            return
        desc = str(entry.get("description") or "")
        safe_name = sanitize_filename(name, max_len=40)
        path = filedialog.asksaveasfilename(
            title="导出专业术语表",
            initialfile=f"{safe_name}.csv",
            defaultextension=".csv",
            filetypes=[
                ("CSV 表格 (*.csv)", "*.csv"),
                ("JSON 文件 (*.json)", "*.json"),
                ("纯文本 (*.txt)", "*.txt"),
                ("TSV 文件 (*.tsv)", "*.tsv"),
            ],
        )
        if not path:
            return
        try:
            count = export_glossary_file(Path(path), {str(k): str(v) for k, v in terms.items()}, description=desc)
            self.log_fn(f"[Settings] 已导出术语表「{name}」（{count} 条）至: {path}")
            messagebox.showinfo("导出成功", f"已导出术语表「{name}」共 {count} 条词汇至：\n{path}")
        except Exception as exc:
            messagebox.showerror("导出失败", f"导出术语表失败: {exc}")

    def _save_glossaries(self) -> None:
        self.cfg_mgr.save_glossaries(self.glossaries)
        self.on_glossaries_changed()
        self.log_fn("[Settings] 领域术语表已保存。")
        messagebox.showinfo("已保存", "术语表已保存并生效。")

    def _refresh_env(self) -> None:
        try:
            env = get_environment_summary()
            if env.get("frozen") and env.get("whisper"):
                whisper_status = "已内置"
            elif env.get("whisper"):
                whisper_status = "已安装"
            else:
                whisper_status = "未安装(可选)"
            txt = (
                f"Python {env['python']} | yt-dlp {env['yt_dlp']} | "
                f"NVENC GPU加速: {'可用' if env['nvenc'] else '不可用(使用CPU)'} | "
                f"本地Whisper: {whisper_status} | "
                f"JS引擎: {env['js_runtime']}"
            )
            self.after(0, lambda e=env, s=txt: self._apply_env_ui(e, s))
        except Exception as exc:
            txt = f"环境检测异常: {exc}"
            self.after(0, lambda s=txt: self.env_var.set(s))

    def _apply_env_ui(self, env: dict[str, object], txt: str) -> None:
        self.env_var.set(txt)
        if env.get("frozen"):
            self.ytdlp_btn.configure(text="yt-dlp 已内置", state="disabled")
            if env.get("whisper"):
                self.whisper_btn.configure(text="Whisper 已内置", state="disabled")
            else:
                self.whisper_btn.configure(text="未内置 Whisper", state="disabled")
        else:
            self.ytdlp_btn.configure(text="升级 yt-dlp", state="normal")
            if env.get("whisper"):
                self.whisper_btn.configure(text="Whisper 已安装", state="disabled")
            else:
                self.whisper_btn.configure(text="安装本地 Whisper", state="normal")

    def _run_pip_task(self, args: list[str], title: str) -> None:
        if is_frozen_app():
            messagebox.showinfo("提示", "当前为独立 EXE 运行模式，请在源码目录使用 Python 环境执行组件安装/升级。")
            return

        def worker() -> None:
            self.log_fn(f"[Maintenance] 正在执行: {title} ...")
            res = subprocess.run(
                [sys.executable, "-m", "pip", *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                **subprocess_no_window_kwargs(),
            )
            if res.returncode == 0:
                self.log_fn(f"[Maintenance] {title} 完成！")
                self._refresh_env()
                self.after(0, lambda: messagebox.showinfo("完成", f"{title} 已成功完成！"))
            else:
                self.log_fn(f"[Maintenance] {title} 失败:\n{res.stderr[-600:]}")
                self.after(0, lambda: messagebox.showerror("失败", f"{title} 失败，请查看运行日志。"))

        threading.Thread(target=worker, daemon=True).start()

    def _upgrade_ytdlp(self) -> None:
        self._run_pip_task(["install", "-U", "yt-dlp"], "升级 yt-dlp")

    def _install_whisper(self) -> None:
        req = get_app_root() / "requirements-asr.txt"
        if req.is_file():
            self._run_pip_task(["install", "-r", str(req)], "安装本地 Whisper GPU 组件")
        else:
            self._run_pip_task(["install", "faster-whisper"], "安装本地 Whisper 组件")

    def _on_auto_check_toggled(self) -> None:
        cfg = self.cfg_mgr.load_config()
        cfg.setdefault("update", {})["auto_check"] = bool(self.auto_check_update_var.get())
        self.cfg_mgr.save_config(cfg)
        self.app_cfg = cfg
        if self.on_settings_saved:
            self.on_settings_saved(self.app_cfg)
        state_txt = "开启" if self.auto_check_update_var.get() else "关闭"
        self.log_fn(f"[Update] 已{state_txt}启动时自动检查更新。")

    def _on_check_update_clicked(self) -> None:
        if self.on_check_update:
            self.on_check_update()

    def set_update_status(self, text: str, *, checking: bool = False) -> None:
        clean = (text or "").strip()
        self.update_status_var.set(clean if clean.startswith("状态:") else f"状态: {clean}")
        self.check_update_btn.configure(state="disabled" if checking else "normal")


class GlossaryBatchImportDialog(tk.Toplevel):
    """Modal dialog for batch-importing domain glossary terms from text or files."""

    def __init__(self, parent_tab: SettingsTab) -> None:
        super().__init__(parent_tab.winfo_toplevel())
        self.parent_tab = parent_tab
        self._loaded_format_hint = "auto"
        self._preview_job: str | None = None
        self._last_result = GlossaryParseResult()

        self.title("批量导入专业词汇")
        self.geometry("720x580")
        self.minsize(620, 500)
        self.transient(parent_tab.winfo_toplevel())
        self.grab_set()

        self._build_ui()
        self._update_preview()

    def _build_ui(self) -> None:
        container = ttk.Frame(self, padding=12)
        container.pack(fill="both", expand=True)

        # Row 1: Target glossary
        target_row = ttk.Frame(container)
        target_row.pack(fill="x", pady=(0, 6))
        ttk.Label(target_row, text="目标术语表:").pack(side="left")
        names = list(self.parent_tab.glossaries.keys())
        current = self.parent_tab.gloss_var.get() or (names[0] if names else "自定义术语表")
        if current not in names:
            names.append(current)
        self.target_var = tk.StringVar(value=current)
        self.target_cb = ttk.Combobox(target_row, textvariable=self.target_var, values=names, state="readonly", width=28)
        self.target_cb.pack(side="left", padx=6)
        self.target_cb.bind("<<ComboboxSelected>>", lambda _e: self._update_preview())
        ttk.Button(target_row, text="新建...", command=self._new_target_glossary).pack(side="left", padx=3)

        # Row 2: Multi-glossary JSON option (shown dynamically)
        self.multi_row = ttk.Frame(container)
        self.multi_mode_var = tk.BooleanVar(value=True)
        self.multi_rb_sep = ttk.Radiobutton(
            self.multi_row,
            text="按 JSON 原表名分别导入/合并",
            variable=self.multi_mode_var,
            value=True,
            command=self._update_preview,
        )
        self.multi_rb_sep.pack(side="left", padx=(0, 14))
        self.multi_rb_merge = ttk.Radiobutton(
            self.multi_row,
            text="全部合并到上方目标术语表",
            variable=self.multi_mode_var,
            value=False,
            command=self._update_preview,
        )
        self.multi_rb_merge.pack(side="left")

        # Row 3: File loader & toolbar
        self.file_row = ttk.Frame(container)
        self.file_row.pack(fill="x", pady=(0, 4))
        ttk.Button(self.file_row, text="从文件加载 (.txt/.csv/.tsv/.json)", command=self._load_file).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(self.file_row, text="清空内容", command=self._clear_input).pack(side="left", padx=(0, 10))
        self.file_info_var = tk.StringVar(value="可直接粘贴多行词汇或从文件加载")
        ttk.Label(self.file_row, textvariable=self.file_info_var, foreground="#555555").pack(side="left", fill="x", expand=True)

        # Row 4: Format guidance
        ttk.Label(
            container,
            text="支持格式：原词 = 译名、原词: 译名、原词 -> 译名、Excel/Tab 复制两列、CSV 表格、Markdown 表格或 JSON。",
            foreground="#666666",
            wraplength=680,
            justify="left",
        ).pack(fill="x", pady=(0, 6))

        # Row 5: Multi-line text input
        text_frame = ttk.Frame(container)
        text_frame.pack(fill="both", expand=True, pady=(0, 8))
        self.input_text = tk.Text(text_frame, wrap="none", font=("Consolas", 10))
        vsb = ttk.Scrollbar(text_frame, orient="vertical", command=self.input_text.yview)
        hsb = ttk.Scrollbar(text_frame, orient="horizontal", command=self.input_text.xview)
        self.input_text.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.input_text.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        text_frame.rowconfigure(0, weight=1)
        text_frame.columnconfigure(0, weight=1)
        self.input_text.bind("<KeyRelease>", self._schedule_preview)

        # Row 6: Live preview summary
        preview_row = ttk.Frame(container)
        preview_row.pack(fill="x", pady=(0, 8))
        self.preview_var = tk.StringVar(value="等待输入词汇内容...")
        ttk.Label(preview_row, textvariable=self.preview_var, foreground="#005FB8").pack(side="left", fill="x", expand=True)
        self.invalid_btn = ttk.Button(preview_row, text="查看异常行", command=self._show_invalid_lines, state="disabled")
        self.invalid_btn.pack(side="right")

        # Row 7: Merge mode & auto-save
        opt_frame = ttk.LabelFrame(container, text="冲突处理与保存选项", padding=8)
        opt_frame.pack(fill="x", pady=(0, 10))

        mode_row = ttk.Frame(opt_frame)
        mode_row.pack(fill="x", pady=(0, 4))
        ttk.Label(mode_row, text="遇到同名原词时:").pack(side="left", padx=(0, 8))
        self.mode_var = tk.StringVar(value="overwrite")
        for val, lbl in (
            ("overwrite", "覆盖已有译名（推荐）"),
            ("skip", "跳过已有原词"),
            ("replace", "清空当前表并替换"),
        ):
            ttk.Radiobutton(
                mode_row,
                text=lbl,
                variable=self.mode_var,
                value=val,
                command=self._update_preview,
            ).pack(side="left", padx=(0, 12))

        self.auto_save_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt_frame, text="导入后立即保存至本地并生效（同步刷新主页面选项）", variable=self.auto_save_var).pack(
            anchor="w"
        )

        # Row 8: Bottom buttons
        btn_row = ttk.Frame(container)
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="确认导入", command=self._confirm_import).pack(side="right", padx=(6, 0))
        ttk.Button(btn_row, text="取消", command=self._on_close).pack(side="right")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self) -> None:
        if self._preview_job is not None:
            try:
                self.after_cancel(self._preview_job)
            except Exception:
                pass
            self._preview_job = None
        self.destroy()

    def _new_target_glossary(self) -> None:
        name = simpledialog.askstring("新建目标术语表", "请输入新术语表名称：", parent=self)
        if not name or not name.strip():
            return
        name = name.strip()
        vals = list(self.target_cb["values"])
        if name not in vals:
            vals.append(name)
            self.target_cb["values"] = vals
        self.target_var.set(name)
        self._update_preview()

    def _load_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="选择术语表文件",
            filetypes=[
                ("支持的术语表文件", "*.txt *.csv *.tsv *.json *.md"),
                ("文本与表格 (*.txt;*.csv;*.tsv)", "*.txt *.csv *.tsv"),
                ("JSON 文件 (*.json)", "*.json"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        p = Path(path)
        try:
            content = read_text_with_fallback(p)
        except Exception as exc:
            messagebox.showerror("读取失败", f"无法读取文件: {exc}", parent=self)
            return

        suffix = p.suffix.lower()
        self._loaded_format_hint = {".json": "json", ".csv": "csv", ".tsv": "tsv"}.get(suffix, "auto")
        self.input_text.delete("1.0", "end")
        self.input_text.insert("1.0", content)
        self.file_info_var.set(f"已加载: {p.name}")
        self._update_preview()

    def _clear_input(self) -> None:
        self._loaded_format_hint = "auto"
        self.input_text.delete("1.0", "end")
        self.file_info_var.set("可直接粘贴多行词汇或从文件加载")
        self._update_preview()

    def _schedule_preview(self, _event: object = None) -> None:
        if self._preview_job is not None:
            try:
                self.after_cancel(self._preview_job)
            except Exception:
                pass
        self._preview_job = self.after(200, self._update_preview)

    def _update_preview(self) -> None:
        self._preview_job = None
        raw = self.input_text.get("1.0", "end")
        res = parse_glossary_text(raw, format_hint=self._loaded_format_hint)
        self._last_result = res

        if res.multi_glossaries:
            self.multi_rb_sep.configure(text=f"按 JSON 原表名分别导入/合并（共 {len(res.multi_glossaries)} 个表）")
            if not self.multi_row.winfo_manager():
                self.multi_row.pack(fill="x", pady=(0, 6), before=self.file_row)
        else:
            if self.multi_row.winfo_manager():
                self.multi_row.pack_forget()

        if not raw.strip():
            self.preview_var.set("等待输入词汇内容...")
            self.invalid_btn.configure(state="disabled")
            return

        mode = self.mode_var.get()
        if res.multi_glossaries and self.multi_mode_var.get():
            added = updated = skipped = 0
            for g_name, g_entry in res.multi_glossaries.items():
                existing = (self.parent_tab.glossaries.get(g_name) or {}).get("terms") or {}
                _, st = merge_glossary_terms(existing, g_entry.get("terms") or {}, mode=mode)
                added += st.added
                updated += st.updated
                skipped += st.skipped_existing
            detail = f"多表共 {len(res.multi_glossaries)} 个 | 预计新增 {added}、覆盖 {updated}、跳过 {skipped}"
        else:
            target = self.target_var.get().strip()
            existing = (self.parent_tab.glossaries.get(target) or {}).get("terms") or {}
            _, st = merge_glossary_terms(existing, res.terms, mode=mode)
            detail = f"预计新增 {st.added}、覆盖 {st.updated}、跳过已有 {st.skipped_existing}"

        fmt_label = {
            "json": "JSON",
            "multi_glossary_json": "多表 JSON",
            "csv": "CSV",
            "tsv": "TSV",
            "text": "文本分隔",
        }.get(res.detected_format, res.detected_format)

        extra_parts = [f"识别格式: {fmt_label}", f"有效 {len(res.terms)} 条（{detail}）"]
        if res.duplicate_in_input > 0:
            extra_parts.append(f"输入内重复 {res.duplicate_in_input}")
        if res.invalid_lines:
            extra_parts.append(f"异常行 {len(res.invalid_lines)}")
            self.invalid_btn.configure(state="normal")
        else:
            self.invalid_btn.configure(state="disabled")

        self.preview_var.set(" | ".join(extra_parts))

    def _show_invalid_lines(self) -> None:
        invalids = self._last_result.invalid_lines
        if not invalids:
            return
        preview = "\n".join(f"第 {ln} 行: {txt}" for ln, txt in invalids[:20])
        if len(invalids) > 20:
            preview += f"\n... 其余 {len(invalids) - 20} 行未展示"
        messagebox.showinfo("无法解析的行", preview, parent=self)

    def _confirm_import(self) -> None:
        self._update_preview()
        res = self._last_result
        if not res.terms:
            messagebox.showwarning("无法导入", "未解析出任何有效术语词条，请检查输入格式。", parent=self)
            return

        target = self.target_var.get().strip()
        mode = self.mode_var.get()
        use_multi = bool(res.multi_glossaries and self.multi_mode_var.get())

        if mode == "replace":
            if use_multi and res.multi_glossaries:
                non_empty = [
                    g for g in res.multi_glossaries if (self.parent_tab.glossaries.get(g) or {}).get("terms")
                ]
                if non_empty and not messagebox.askyesno(
                    "确认替换",
                    f"将清空并替换以下 {len(non_empty)} 个已有术语表中的原有词汇，是否继续？\n{', '.join(non_empty[:5])}",
                    parent=self,
                ):
                    return
            elif (self.parent_tab.glossaries.get(target) or {}).get("terms"):
                if not messagebox.askyesno(
                    "确认替换",
                    f"将清空「{target}」中现有的全部词汇并替换为本次导入内容，是否继续？",
                    parent=self,
                ):
                    return

        stats_map = self.parent_tab.apply_batch_import(
            res,
            target,
            mode=mode,
            import_multi_separately=use_multi,
            auto_save=self.auto_save_var.get(),
        )
        added = sum(s.added for s in stats_map.values())
        updated = sum(s.updated for s in stats_map.values())
        skipped = sum(s.skipped_existing for s in stats_map.values())
        invalid_note = f"\n忽略异常行：{len(res.invalid_lines)} 行" if res.invalid_lines else ""
        messagebox.showinfo(
            "批量导入完成",
            f"已导入 {len(stats_map)} 个术语表：\n新增 {added} 条，更新 {updated} 条，跳过已有 {skipped} 条。{invalid_note}",
            parent=self,
        )
        self._on_close()
