from __future__ import annotations

from datetime import datetime
import os
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

from app import __version__
from app.config import AppConfigManager, VOICES
from app.core.segmenter import detect_subtitle_language
from app.core.tts_align import preview_voice_to_file
from app.core.updater import UpdateCheckResult, check_for_updates as fetch_latest_update
from app.env import get_app_root, get_resource_root
from app.gui.tab_editor import SubtitleEditorTab
from app.gui.tab_settings import SettingsTab
from app.gui.update_dialog import UpdateDialog
from app.models import JobConfig, JobState, STAGE_LABELS, STAGE_ORDER
from app.pipeline import VideoDubbingPipeline, list_existing_jobs, load_job_state

SUBTITLE_MODES = [
    ("hard_zh", "纯中文硬字幕（描边+半透明底框）+ 独立 SRT"),
    ("hard_bilingual", "中英双语硬字幕 + 独立 SRT"),
    ("soft_zh", "软字幕封装（不重编码画面）+ 独立 SRT"),
    ("none", "仅导出配音视频 + 独立 SRT"),
]

AUDIO_MODES = [
    ("dual", "双音轨封装（音轨1默认中文 + 音轨2原声可切换）"),
    ("zh_only", "单音轨输出（仅保留中文配音）"),
    ("mix_duck", "混合音轨（原声压低作背景 + 中文配音）"),
]

ENCODER_MODES = [
    ("auto", "自动（优先 RTX NVENC GPU 硬件加速）"),
    ("nvenc", "强制 NVIDIA NVENC GPU 编码"),
    ("libx264", "CPU libx264 高质量压制 (CRF 18)"),
]

TRANSLATE_MODES = [
    ("auto", "自动识别（中文字幕自动跳过翻译）"),
    ("skip", "已是中文字幕（跳过翻译直接配音）"),
    ("translate", "始终翻译（强制调用翻译引擎）"),
]


def _make_root() -> tuple[tk.Tk, bool]:
    try:
        from tkinterdnd2 import TkinterDnD  # type: ignore

        return TkinterDnD.Tk(), True
    except Exception:
        return tk.Tk(), False


class VideoDubberApp:
    def __init__(self, root: tk.Tk, has_dnd: bool = False, auto_check_updates: bool = True) -> None:
        self.root = root
        self.has_dnd = has_dnd
        self.cfg_mgr = AppConfigManager()
        self.app_cfg = self.cfg_mgr.load_config()

        self.root.title(f"VideoDubberZH v{__version__} — 独立视频中文配音与字幕工具")
        self.root.geometry("1080x780")
        self.root.minsize(960, 680)
        icon_ico = get_resource_root() / "assets" / "app_icon.ico"
        if icon_ico.is_file():
            try:
                self.root.iconbitmap(str(icon_ico))
            except Exception:
                pass

        self.pipeline: VideoDubbingPipeline | None = None
        self.running = False
        self.active_job_dir: Path | None = None
        self.history_jobs: list[JobState] = []

        self._closing = False
        self._checking_updates = False
        self._update_check_after_id: str | None = None
        self._latest_update_result: UpdateCheckResult | None = None
        self._update_dialog: UpdateDialog | None = None
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_style()
        self._build_ui()
        self._load_defaults()
        self._refresh_history_jobs()

        if auto_check_updates and bool((self.app_cfg.get("update") or {}).get("auto_check", True)):
            self._update_check_after_id = self._safe_after(
                2500, lambda: self.check_for_updates(manual=False)
            )

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        for theme in ("vista", "clam", "default"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        style.configure("StagePending.TLabel", foreground="#666666")
        style.configure("StageRunning.TLabel", foreground="#005FB8", font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("StageDone.TLabel", foreground="#107C10", font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"))

    def _build_ui(self) -> None:
        # Non-intrusive top update notification banner (hidden by default)
        self.update_banner = tk.Frame(self.root, bg="#E8F3FF", padx=10, pady=6)
        self.update_banner_var = tk.StringVar(value="")
        tk.Label(
            self.update_banner,
            textvariable=self.update_banner_var,
            bg="#E8F3FF",
            fg="#004578",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left", fill="x", expand=True)
        ttk.Button(self.update_banner, text="关闭", width=6, command=self._hide_update_banner).pack(
            side="right", padx=(6, 0)
        )
        ttk.Button(self.update_banner, text="查看并更新", command=self.open_update_dialog).pack(side="right")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)

        # Tab 1: Main workflow
        self.tab_main = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.tab_main, text="  新建与运行  ")
        self._build_main_tab()

        # Tab 2: Subtitle & Dubbing Editor
        self.tab_editor = SubtitleEditorTab(
            self.notebook,
            cfg_mgr=self.cfg_mgr,
            on_resume_from_tts=self._resume_from_editor,
            log_fn=self.append_log,
        )
        self.notebook.add(self.tab_editor, text="  字幕与配音审校  ")

        # Tab 3: Settings & Glossaries
        self.tab_settings = SettingsTab(
            self.notebook,
            cfg_mgr=self.cfg_mgr,
            on_glossaries_changed=self._reload_glossary_choices,
            log_fn=self.append_log,
            on_settings_saved=self._on_settings_saved,
            on_check_update=lambda: self.check_for_updates(manual=True),
        )
        self.notebook.add(self.tab_settings, text="  翻译引擎与设置  ")

    def _build_main_tab(self) -> None:
        # Input/Output Frame
        io_frame = ttk.LabelFrame(self.tab_main, text="视频输入与输出目录（支持粘贴 YouTube/B站链接，或直接拖拽本地视频到输入框）", padding=8)
        io_frame.pack(fill="x", pady=(0, 8))
        io_frame.columnconfigure(1, weight=1)

        ttk.Label(io_frame, text="视频链接 / 文件:").grid(row=0, column=0, sticky="w", pady=3)
        self.input_var = tk.StringVar()
        self.input_entry = ttk.Entry(io_frame, textvariable=self.input_var)
        self.input_entry.grid(row=0, column=1, sticky="ew", padx=6, pady=3)
        ttk.Button(io_frame, text="选择本地视频", command=self._browse_video).grid(row=0, column=2, padx=3)

        if self.has_dnd:
            try:
                from tkinterdnd2 import DND_FILES  # type: ignore

                self.input_entry.drop_target_register(DND_FILES)
                self.input_entry.dnd_bind("<<Drop>>", self._on_drop_file)
            except Exception:
                pass

        ttk.Label(io_frame, text="外挂字幕(可选):").grid(row=1, column=0, sticky="w", pady=3)
        self.ext_sub_var = tk.StringVar()
        ttk.Entry(io_frame, textvariable=self.ext_sub_var).grid(row=1, column=1, sticky="ew", padx=6, pady=3)
        ttk.Button(io_frame, text="选择字幕", command=self._browse_sub).grid(row=1, column=2, padx=3)

        ttk.Label(io_frame, text="成品输出目录:").grid(row=2, column=0, sticky="w", pady=3)
        self.out_dir_var = tk.StringVar()
        ttk.Entry(io_frame, textvariable=self.out_dir_var).grid(row=2, column=1, sticky="ew", padx=6, pady=3)
        out_btns = ttk.Frame(io_frame)
        out_btns.grid(row=2, column=2, sticky="e")
        ttk.Button(out_btns, text="浏览", width=6, command=self._browse_out_dir).pack(side="left", padx=2)
        ttk.Button(out_btns, text="打开目录", width=8, command=self._open_out_dir).pack(side="left", padx=2)

        ttk.Label(io_frame, text="历史断点任务:").grid(row=3, column=0, sticky="w", pady=3)
        self.history_var = tk.StringVar()
        self.history_cb = ttk.Combobox(io_frame, textvariable=self.history_var, state="readonly")
        self.history_cb.grid(row=3, column=1, sticky="ew", padx=6, pady=3)
        ttk.Button(io_frame, text="加载该任务", command=self._load_selected_history).grid(row=3, column=2, padx=3)

        # Options Grid
        opt_frame = ttk.LabelFrame(self.tab_main, text="配音、字幕与压制参数配置", padding=8)
        opt_frame.pack(fill="x", pady=(0, 8))
        opt_frame.columnconfigure(1, weight=1)
        opt_frame.columnconfigure(3, weight=1)

        # Row 0: Run Mode & Glossary
        ttk.Label(opt_frame, text="运行模式:").grid(row=0, column=0, sticky="w", pady=3)
        mode_row = ttk.Frame(opt_frame)
        mode_row.grid(row=0, column=1, sticky="w", padx=6, pady=3)
        self.run_mode_var = tk.StringVar(value="auto")
        ttk.Radiobutton(mode_row, text="一键全自动成片", variable=self.run_mode_var, value="auto").pack(side="left", padx=(0, 10))
        ttk.Radiobutton(mode_row, text="翻译后暂停审校", variable=self.run_mode_var, value="pause_review").pack(side="left")

        ttk.Label(opt_frame, text="专业术语表:").grid(row=0, column=2, sticky="w", pady=3)
        self.glossary_var = tk.StringVar()
        self.glossary_cb = ttk.Combobox(opt_frame, textvariable=self.glossary_var, state="readonly")
        self.glossary_cb.grid(row=0, column=3, sticky="ew", padx=6, pady=3)

        # Row 1: Translation Engine Switch & Subtitle Translate Mode
        ttk.Label(opt_frame, text="翻译引擎:").grid(row=1, column=0, sticky="w", pady=3)
        eng_row = ttk.Frame(opt_frame)
        eng_row.grid(row=1, column=1, sticky="w", padx=6, pady=3)
        self.engine_var = tk.StringVar(value="llm")
        self.engine_llm_rb = ttk.Radiobutton(
            eng_row,
            text="AI 大模型精翻",
            variable=self.engine_var,
            value="llm",
            command=self._on_engine_switched,
        )
        self.engine_llm_rb.pack(side="left", padx=(0, 10))
        self.engine_free_rb = ttk.Radiobutton(
            eng_row,
            text="免费机翻",
            variable=self.engine_var,
            value="free",
            command=self._on_engine_switched,
        )
        self.engine_free_rb.pack(side="left")

        ttk.Label(opt_frame, text="字幕翻译模式:").grid(row=1, column=2, sticky="w", pady=3)
        self.translate_mode_var = tk.StringVar()
        self.translate_mode_cb = ttk.Combobox(
            opt_frame,
            textvariable=self.translate_mode_var,
            values=[lbl for _, lbl in TRANSLATE_MODES],
            state="readonly",
        )
        self.translate_mode_cb.grid(row=1, column=3, sticky="ew", padx=6, pady=3)
        self.translate_mode_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_translate_mode_changed())

        # Row 2: Voice & Rate/MaxSpeed
        ttk.Label(opt_frame, text="中文配音音色:").grid(row=2, column=0, sticky="w", pady=3)
        v_row = ttk.Frame(opt_frame)
        v_row.grid(row=2, column=1, sticky="ew", padx=6, pady=3)
        self.voice_var = tk.StringVar()
        self.voice_labels = [f"{label} [{vid}]" for vid, label in VOICES]
        self.voice_cb = ttk.Combobox(v_row, textvariable=self.voice_var, values=self.voice_labels, state="readonly")
        self.voice_cb.pack(side="left", fill="x", expand=True)
        ttk.Button(v_row, text="试听", width=6, command=self._preview_voice).pack(side="left", padx=(4, 0))

        ttk.Label(opt_frame, text="语速 / 倍速上限:").grid(row=2, column=2, sticky="w", pady=3)
        spd_row = ttk.Frame(opt_frame)
        spd_row.grid(row=2, column=3, sticky="ew", padx=6, pady=3)
        self.rate_var = tk.StringVar(value="+0%")
        ttk.Combobox(spd_row, textvariable=self.rate_var, values=["-10%", "-5%", "+0%", "+5%", "+10%"], width=7, state="readonly").pack(side="left")
        ttk.Label(spd_row, text="  最大倍速:").pack(side="left")
        self.max_speed_var = tk.DoubleVar(value=1.28)
        ttk.Spinbox(spd_row, from_=1.05, to=1.60, increment=0.05, textvariable=self.max_speed_var, width=6).pack(side="left", padx=4)
        self.auto_compress_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(spd_row, text="AI精简超速句", variable=self.auto_compress_var).pack(side="left")

        # Row 3: Subtitle mode & Audio mode
        ttk.Label(opt_frame, text="字幕呈现方式:").grid(row=3, column=0, sticky="w", pady=3)
        self.sub_mode_var = tk.StringVar()
        ttk.Combobox(
            opt_frame,
            textvariable=self.sub_mode_var,
            values=[lbl for _, lbl in SUBTITLE_MODES],
            state="readonly",
        ).grid(row=3, column=1, sticky="ew", padx=6, pady=3)

        ttk.Label(opt_frame, text="视频音轨封装:").grid(row=3, column=2, sticky="w", pady=3)
        self.audio_mode_var = tk.StringVar()
        ttk.Combobox(
            opt_frame,
            textvariable=self.audio_mode_var,
            values=[lbl for _, lbl in AUDIO_MODES],
            state="readonly",
        ).grid(row=3, column=3, sticky="ew", padx=6, pady=3)

        # Row 4: Video height & Encoder
        ttk.Label(opt_frame, text="画质 / 编码器:").grid(row=4, column=0, sticky="w", pady=3)
        vid_row = ttk.Frame(opt_frame)
        vid_row.grid(row=4, column=1, sticky="ew", padx=6, pady=3)
        self.height_var = tk.StringVar(value="1080p")
        ttk.Combobox(vid_row, textvariable=self.height_var, values=["1080p", "720p", "1440p", "最高原画"], width=9, state="readonly").pack(side="left")
        self.encoder_var = tk.StringVar()
        ttk.Combobox(
            vid_row,
            textvariable=self.encoder_var,
            values=[lbl for _, lbl in ENCODER_MODES],
            state="readonly",
        ).pack(side="left", fill="x", expand=True, padx=(6, 0))

        ttk.Label(opt_frame, text="字号 / 底部边距 / ASR:").grid(row=4, column=2, sticky="w", pady=3)
        misc_row = ttk.Frame(opt_frame)
        misc_row.grid(row=4, column=3, sticky="ew", padx=6, pady=3)
        self.font_size_var = tk.IntVar(value=48)
        ttk.Spinbox(misc_row, from_=28, to=72, textvariable=self.font_size_var, width=4).pack(side="left")
        ttk.Label(misc_row, text="px  边距:").pack(side="left")
        self.margin_v_var = tk.IntVar(value=48)
        ttk.Spinbox(misc_row, from_=20, to=160, textvariable=self.margin_v_var, width=4).pack(side="left")
        ttk.Label(misc_row, text="  Whisper:").pack(side="left")
        self.asr_var = tk.StringVar(value="small")
        ttk.Combobox(misc_row, textvariable=self.asr_var, values=["tiny", "base", "small", "medium", "large-v3-turbo"], width=12, state="readonly").pack(side="left", padx=4)
        self.trans_chap_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(misc_row, text="译章节", variable=self.trans_chap_var).pack(side="left")

        # Progress & Action Controls
        ctrl_frame = ttk.LabelFrame(self.tab_main, text="执行进度与阶段状态", padding=8)
        ctrl_frame.pack(fill="x", pady=(0, 8))

        stages_row = ttk.Frame(ctrl_frame)
        stages_row.pack(fill="x", pady=(0, 6))
        self.stage_labels: dict[str, ttk.Label] = {}
        for key in STAGE_ORDER:
            lbl = ttk.Label(stages_row, text=f"○ {STAGE_LABELS[key]}", style="StagePending.TLabel")
            lbl.pack(side="left", expand=True)
            self.stage_labels[key] = lbl

        prog_row = ttk.Frame(ctrl_frame)
        prog_row.pack(fill="x", pady=(0, 6))
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(prog_row, variable=self.progress_var, maximum=100.0)
        self.progress_bar.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(prog_row, textvariable=self.status_var, width=32, anchor="e").pack(side="right")

        btn_bar = ttk.Frame(ctrl_frame)
        btn_bar.pack(fill="x")
        self.start_btn = ttk.Button(btn_bar, text="▶ 开始制作中文视频", style="Accent.TButton", command=self._start_job)
        self.start_btn.pack(side="left", padx=(0, 8))
        self.resume_tts_btn = ttk.Button(btn_bar, text="从配音阶段续跑", command=self._resume_current_tts)
        self.resume_tts_btn.pack(side="left", padx=(0, 8))
        self.stop_btn = ttk.Button(btn_bar, text="■ 停止任务", command=self._stop_job, state="disabled")
        self.stop_btn.pack(side="left")
        ttk.Button(btn_bar, text="清空日志", command=self._clear_log).pack(side="right")

        # Log console
        log_frame = ttk.LabelFrame(self.tab_main, text="运行日志", padding=6)
        log_frame.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_frame, height=10, wrap="word", font=("Consolas", 9), state="disabled")
        log_vsb = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_vsb.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_vsb.pack(side="right", fill="y")

    def _reload_glossary_choices(self) -> None:
        names = ["不使用术语表"] + list(self.cfg_mgr.load_glossaries().keys())
        self.glossary_cb["values"] = names
        if self.glossary_var.get() not in names:
            self.glossary_var.set(names[1] if len(names) > 1 else names[0])

    def _load_defaults(self) -> None:
        d = self.app_cfg.get("defaults") or {}
        t = self.app_cfg.get("translation") or {}
        self.out_dir_var.set(str(self.cfg_mgr.resolve_output_dir(str(d.get("output_dir") or "output"))))
        self.run_mode_var.set(str(d.get("run_mode") or "auto"))
        eng = str(t.get("engine") or "llm").strip().lower()
        self.engine_var.set("free" if eng == "free" else "llm")
        t_mode_key = str(d.get("translate_mode") or "auto").strip().lower()
        self.translate_mode_var.set(dict(TRANSLATE_MODES).get(t_mode_key, TRANSLATE_MODES[0][1]))
        self._on_translate_mode_changed()

        self._reload_glossary_choices()
        g_name = str(d.get("glossary_name") or "Blender / 3D 渲染")
        if g_name in self.glossary_cb["values"]:
            self.glossary_var.set(g_name)

        voice_id = str(d.get("voice") or "zh-CN-YunyangNeural")
        for lbl in self.voice_labels:
            if f"[{voice_id}]" in lbl:
                self.voice_var.set(lbl)
                break
        if not self.voice_var.get():
            self.voice_var.set(self.voice_labels[0])

        self.rate_var.set(str(d.get("voice_rate") or "+0%"))
        self.max_speed_var.set(float(d.get("max_speed") or 1.28))
        self.font_size_var.set(int(d.get("font_size") or 48))
        self.margin_v_var.set(int(d.get("margin_v") or 48))
        self.asr_var.set(str(d.get("asr_model") or "small"))

        sub_key = str(d.get("subtitle_mode") or "hard_zh")
        self.sub_mode_var.set(dict(SUBTITLE_MODES).get(sub_key, SUBTITLE_MODES[0][1]))
        aud_key = str(d.get("audio_mode") or "dual")
        self.audio_mode_var.set(dict(AUDIO_MODES).get(aud_key, AUDIO_MODES[0][1]))
        enc_key = str(d.get("video_encoder") or "auto")
        self.encoder_var.set(dict(ENCODER_MODES).get(enc_key, ENCODER_MODES[0][1]))

    def _refresh_history_jobs(self) -> None:
        self.history_jobs = list_existing_jobs(self.cfg_mgr)
        labels = [
            f"{j.title or j.job_id} ({len(j.completed_stages)}/6阶段) [{j.job_id}]"
            for j in self.history_jobs
        ]
        self.history_cb["values"] = labels

    def _on_engine_switched(self) -> None:
        eng = "free" if self.engine_var.get() == "free" else "llm"
        self.tab_settings.set_engine(eng)
        cfg = self.cfg_mgr.load_config()
        cfg.setdefault("translation", {})["engine"] = eng
        self.cfg_mgr.save_config(cfg)
        self.app_cfg = cfg
        label = "AI 大模型精翻" if eng == "llm" else "免费在线机翻"
        self.append_log(f"[Settings] 已切换翻译引擎为: {label}")

    def _on_settings_saved(self, cfg: dict[str, object]) -> None:
        self.app_cfg = cfg
        trans = cfg.get("translation")
        eng = str(trans.get("engine") or "llm").strip().lower() if isinstance(trans, dict) else "llm"
        self.engine_var.set("free" if eng == "free" else "llm")

    def _on_translate_mode_changed(self) -> None:
        t_rev = {lbl: k for k, lbl in TRANSLATE_MODES}
        mode = t_rev.get(self.translate_mode_var.get(), "auto")
        if mode == "skip":
            self.engine_llm_rb.configure(state="disabled")
            self.engine_free_rb.configure(state="disabled")
            self.glossary_cb.configure(state="disabled")
        else:
            self.engine_llm_rb.configure(state="normal")
            self.engine_free_rb.configure(state="normal")
            self.glossary_cb.configure(state="readonly")

    def _inspect_external_subtitle(self, path_str: str) -> None:
        if not path_str:
            return
        try:
            det = detect_subtitle_language(Path(path_str))
        except Exception as exc:
            self.append_log(f"[Subtitle] 外挂字幕预检跳过: {exc}")
            return
        if det.is_chinese:
            self.append_log(f"[Subtitle] {det.reason}；若「字幕翻译模式」为自动或跳过，将直接跳过翻译并配音。")
            if not self.running:
                self.status_var.set("已识别中文字幕（自动跳过翻译）")
        elif det.kind == "non_zh":
            self.append_log(f"[Subtitle] {det.reason}。")
            if not self.running:
                self.status_var.set("已载入外挂字幕（需翻译）")

    def _on_drop_file(self, event: object) -> None:
        data = str(getattr(event, "data", "") or "").strip()
        if data.startswith("{") and data.endswith("}"):
            data = data[1:-1]
        if data.lower().endswith((".srt", ".vtt", ".json3")):
            self.ext_sub_var.set(data)
            self._inspect_external_subtitle(data)
        else:
            self.input_var.set(data)

    def _browse_video(self) -> None:
        p = filedialog.askopenfilename(
            title="选择本地视频文件",
            filetypes=[("视频文件", "*.mp4 *.mkv *.mov *.webm *.avi *.flv"), ("所有文件", "*.*")],
        )
        if p:
            self.input_var.set(p)

    def _browse_sub(self) -> None:
        p = filedialog.askopenfilename(
            title="选择外挂字幕文件",
            filetypes=[("字幕文件", "*.srt *.vtt *.json3"), ("所有文件", "*.*")],
        )
        if p:
            self.ext_sub_var.set(p)
            self._inspect_external_subtitle(p)

    def _browse_out_dir(self) -> None:
        d = filedialog.askdirectory(title="选择成品输出目录")
        if d:
            self.out_dir_var.set(d)

    def _open_out_dir(self) -> None:
        p = self.cfg_mgr.resolve_output_dir(self.out_dir_var.get() or "output")
        if os.name == "nt":
            os.startfile(str(p))

    def _selected_voice_id(self) -> str:
        val = self.voice_var.get()
        if "[" in val and "]" in val:
            return val.rsplit("[", 1)[1].rstrip("]")
        return "zh-CN-YunyangNeural"

    def _preview_voice(self) -> None:
        vid = self._selected_voice_id()
        rate = self.rate_var.get()
        proxy = str((self.cfg_mgr.load_config().get("network") or {}).get("proxy") or "")

        def worker() -> None:
            try:
                self.append_log(f"[Preview] 正在生成音色试听样本 ({vid})...")
                tmp = Path(tempfile.gettempdir()) / f"videodubber_preview_{vid}.mp3"
                preview_voice_to_file(vid, rate, tmp, proxy=proxy)
                if os.name == "nt":
                    os.startfile(str(tmp))
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("试听失败", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _build_job_config(self) -> JobConfig:
        sub_rev = {lbl: k for k, lbl in SUBTITLE_MODES}
        aud_rev = {lbl: k for k, lbl in AUDIO_MODES}
        enc_rev = {lbl: k for k, lbl in ENCODER_MODES}
        t_mode_rev = {lbl: k for k, lbl in TRANSLATE_MODES}
        h_map = {"1080p": 1080, "720p": 720, "1440p": 1440, "最高原画": 0}

        return JobConfig(
            input_source=self.input_var.get().strip(),
            output_dir=self.out_dir_var.get().strip() or "output",
            external_subtitle=self.ext_sub_var.get().strip(),
            translate_mode=t_mode_rev.get(self.translate_mode_var.get(), "auto"),
            translation_engine=self.engine_var.get(),
            run_mode=self.run_mode_var.get(),
            voice=self._selected_voice_id(),
            voice_rate=self.rate_var.get(),
            max_speed=float(self.max_speed_var.get()),
            auto_compress_overlong=self.auto_compress_var.get(),
            subtitle_mode=sub_rev.get(self.sub_mode_var.get(), "hard_zh"),
            font_size=int(self.font_size_var.get()),
            margin_v=int(self.margin_v_var.get()),
            audio_mode=aud_rev.get(self.audio_mode_var.get(), "dual"),
            max_height=h_map.get(self.height_var.get(), 1080),
            video_encoder=enc_rev.get(self.encoder_var.get(), "auto"),
            translate_chapters=self.trans_chap_var.get(),
            glossary_name=self.glossary_var.get(),
            asr_model=self.asr_var.get(),
        )

    def _load_selected_history(self) -> None:
        idx = self.history_cb.current()
        if idx < 0 or idx >= len(self.history_jobs):
            return
        st = self.history_jobs[idx]
        self.active_job_dir = Path(st.job_dir)
        self.input_var.set(st.source_input)
        self.tab_editor.load_job(self.active_job_dir, max_speed=float(self.max_speed_var.get()))
        for key in STAGE_ORDER:
            if key in st.completed_stages:
                self._update_stage_ui(key, "done", 1.0, "已完成")
            else:
                self._update_stage_ui(key, "pending", 0.0, "")
        self.append_log(f"[History] 已加载断点任务: {st.title or st.job_id} ({st.job_dir})")

    def append_log(self, msg: str) -> None:
        def _do() -> None:
            self.log_text.configure(state="normal")
            self.log_text.insert("end", msg + "\n")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

        self.root.after(0, _do)

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _update_stage_ui(self, stage_key: str, status: str, frac: float, msg: str) -> None:
        def _do() -> None:
            lbl = self.stage_labels.get(stage_key)
            if lbl:
                base = STAGE_LABELS[stage_key]
                if status == "done":
                    lbl.configure(text=f"✔ {base}", style="StageDone.TLabel")
                elif status == "running":
                    lbl.configure(text=f"● {base}", style="StageRunning.TLabel")
                else:
                    lbl.configure(text=f"○ {base}", style="StagePending.TLabel")
            if stage_key in STAGE_ORDER:
                idx = STAGE_ORDER.index(stage_key)
                overall = (idx + max(0.0, min(1.0, frac))) / len(STAGE_ORDER) * 100.0
                self.progress_var.set(overall)
            if msg:
                self.status_var.set(msg)

        self.root.after(0, _do)

    def _set_running_state(self, running: bool) -> None:
        self.running = running
        state_idle = "disabled" if running else "normal"
        self.start_btn.configure(state=state_idle)
        self.resume_tts_btn.configure(state=state_idle)
        self.stop_btn.configure(state="normal" if running else "disabled")

    def _launch_pipeline(self, resume_job_dir: Path | None = None, from_stage: str | None = None) -> None:
        if self.running:
            return
        job_cfg = self._build_job_config()
        if not job_cfg.input_source and not resume_job_dir:
            messagebox.showwarning("提示", "请先输入视频链接或选择本地视频文件。")
            return

        # Reset stage indicators when starting fresh
        if not from_stage:
            for k in STAGE_ORDER:
                self._update_stage_ui(k, "pending", 0.0, "")
            self.progress_var.set(0.0)

        self._set_running_state(True)
        self.pipeline = VideoDubbingPipeline(
            cfg_mgr=self.cfg_mgr,
            log_cb=self.append_log,
            stage_cb=self._update_stage_ui,
        )

        def worker() -> None:
            try:
                state, paused = self.pipeline.run(
                    job_cfg=job_cfg,
                    resume_job_dir=resume_job_dir,
                    from_stage=from_stage,
                )
                self.active_job_dir = Path(state.job_dir)

                def on_done() -> None:
                    self._set_running_state(False)
                    self._refresh_history_jobs()
                    self.tab_editor.load_job(Path(state.job_dir), max_speed=job_cfg.max_speed)
                    if paused:
                        self.status_var.set("已暂停：请审校译文")
                        self.notebook.select(self.tab_editor)
                        messagebox.showinfo("等待审校", "翻译已完成并暂停！请在「字幕与配音审校」页检查修改后点击「保存并继续合成成片」。")
                    else:
                        self.progress_var.set(100.0)
                        self.status_var.set("全部完成！")
                        messagebox.showinfo(
                            "制作完成",
                            f"中文配音与字幕视频已生成：\n\n视频: {state.output_mp4}\n字幕: {state.output_srt}",
                        )

                self.root.after(0, on_done)
            except InterruptedError:
                self.append_log("[Pipeline] 任务已被用户手动停止。")
                self.root.after(0, lambda: (self._set_running_state(False), self.status_var.set("已停止")))
            except Exception as exc:
                self.append_log(f"[ERROR] {exc}")
                self.root.after(
                    0,
                    lambda: (
                        self._set_running_state(False),
                        self.status_var.set("执行出错"),
                        messagebox.showerror("执行失败", str(exc)),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _start_job(self) -> None:
        self._launch_pipeline(resume_job_dir=None, from_stage=None)

    def _resume_current_tts(self) -> None:
        if not self.active_job_dir or not load_job_state(self.active_job_dir):
            messagebox.showinfo("提示", "请先运行一个任务或从「历史断点任务」中加载任务。")
            return
        self._launch_pipeline(resume_job_dir=self.active_job_dir, from_stage="tts_align")

    def _resume_from_editor(self, job_dir: Path) -> None:
        self.notebook.select(self.tab_main)
        self._launch_pipeline(resume_job_dir=job_dir, from_stage="tts_align")

    def _stop_job(self) -> None:
        if self.pipeline:
            self.pipeline.cancel()
            self.status_var.set("正在停止...")

    def _safe_after(self, delay_ms: int, callback: Callable[[], None]) -> str | None:
        if self._closing:
            return None
        try:
            if self.root.winfo_exists():
                return self.root.after(delay_ms, callback)
        except (tk.TclError, RuntimeError):
            pass
        return None

    def _on_close(self) -> None:
        self._closing = True
        if self._update_check_after_id is not None:
            try:
                self.root.after_cancel(self._update_check_after_id)
            except Exception:
                pass
            self._update_check_after_id = None
        try:
            self.root.destroy()
        except Exception:
            pass

    def _show_update_banner(self, result: UpdateCheckResult) -> None:
        self.update_banner_var.set(
            f"发现新版本 v{result.latest_version}（当前 v{result.current_version}），点击右侧「查看并更新」了解详情或一键升级。"
        )
        if not self.update_banner.winfo_manager():
            self.update_banner.pack(fill="x", padx=8, pady=(8, 0), before=self.notebook)

    def _hide_update_banner(self) -> None:
        if self.update_banner.winfo_manager():
            self.update_banner.pack_forget()

    def check_for_updates(self, manual: bool = False) -> None:
        if self._closing or self._checking_updates:
            return
        self._update_check_after_id = None
        self._checking_updates = True
        self.tab_settings.set_update_status("正在检查更新...", checking=True)
        cfg = self.cfg_mgr.load_config()
        proxy = str((cfg.get("network") or {}).get("proxy") or "")

        def worker() -> None:
            try:
                res = fetch_latest_update(proxy=proxy)
                self._safe_after(0, lambda r=res: self._handle_update_check_result(r, manual=manual))
            except Exception as exc:
                err_txt = str(exc)
                self._safe_after(0, lambda msg=err_txt: self._handle_update_check_error(msg, manual=manual))

        threading.Thread(target=worker, daemon=True).start()

    def _handle_update_check_result(self, result: UpdateCheckResult, *, manual: bool = False) -> None:
        self._checking_updates = False
        if self._closing:
            return

        cfg = self.cfg_mgr.load_config()
        cfg.setdefault("update", {})["last_check_at"] = datetime.now().isoformat(timespec="seconds")
        self.cfg_mgr.save_config(cfg)
        self.app_cfg = cfg

        if result.has_update:
            self._latest_update_result = result
            self.tab_settings.set_update_status(f"发现新版本 v{result.latest_version}", checking=False)
            self.append_log(
                f"[Update] 发现新版本 v{result.latest_version}（当前 v{result.current_version}）。"
            )
            skipped = str((cfg.get("update") or {}).get("skipped_version") or "")
            if manual:
                self._show_update_banner(result)
                self.open_update_dialog()
            elif skipped != result.latest_version:
                self._show_update_banner(result)
        else:
            self.tab_settings.set_update_status("已是最新版本", checking=False)
            self._hide_update_banner()
            if manual:
                messagebox.showinfo("检查更新", f"当前已是最新版本 (v{__version__})。")

    def _handle_update_check_error(self, err_txt: str, *, manual: bool = False) -> None:
        self._checking_updates = False
        if self._closing:
            return
        self.tab_settings.set_update_status("检查失败", checking=False)
        self.append_log(f"[Update] 检查更新失败: {err_txt}")
        if manual:
            messagebox.showerror("检查更新失败", err_txt)

    def open_update_dialog(self) -> None:
        if self._latest_update_result is None:
            return
        if self._update_dialog is not None:
            try:
                if self._update_dialog.winfo_exists():
                    self._update_dialog.lift()
                    self._update_dialog.focus_force()
                    return
            except tk.TclError:
                pass
        self._update_dialog = UpdateDialog(
            self.root,
            result=self._latest_update_result,
            cfg_mgr=self.cfg_mgr,
            is_busy_fn=lambda: self.running,
            on_restart_requested=self.request_update_restart,
            log_fn=self.append_log,
        )

    def request_update_restart(self, relaunch_source: bool = False) -> None:
        if relaunch_source:
            kwargs: dict[str, object] = {"cwd": str(get_app_root())}
            if os.name != "nt":
                kwargs["start_new_session"] = True
            subprocess.Popen([sys.executable, *sys.argv], **kwargs)  # type: ignore[arg-type]
        self._on_close()


def run_gui() -> None:
    root, has_dnd = _make_root()
    VideoDubberApp(root, has_dnd=has_dnd)
    root.mainloop()
