from __future__ import annotations

import os
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import Callable

from app.config import AppConfigManager, LLM_PRESETS, apply_hf_endpoint_env
from app.core.translator import test_llm_connection
from app.env import (
    get_app_root,
    get_environment_summary,
    get_whisper_models_dir,
    is_frozen_app,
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
    ) -> None:
        super().__init__(parent, padding=10)
        self.cfg_mgr = cfg_mgr
        self.on_glossaries_changed = on_glossaries_changed
        self.log_fn = log_fn
        self.on_settings_saved = on_settings_saved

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
        self.gloss_cb = ttk.Combobox(g_top, textvariable=self.gloss_var, state="readonly", width=26)
        self.gloss_cb.pack(side="left", padx=6)
        self.gloss_cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_glossary_table())
        ttk.Button(g_top, text="新建术语表", command=self._new_glossary).pack(side="left", padx=3)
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
        env_frame.pack(fill="x")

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
        src = str(self.g_tree.item(sel[0], "values")[0])
        terms = (self.glossaries.get(name) or {}).get("terms") or {}
        terms.pop(src, None)
        self._refresh_glossary_table()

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
