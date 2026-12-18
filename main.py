from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from app import __version__
from app.config import AppConfigManager
from app.env import get_environment_summary
from app.models import JobConfig, STAGE_ORDER
from app.pipeline import VideoDubbingPipeline


def _configure_stdio_utf8() -> None:
    """Ensure stdout/stderr can output UTF-8 characters (e.g. on cp1252 Windows runners/consoles)."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _run_self_check(require_whisper: bool = False) -> int:
    print(f"VideoDubberZH v{__version__} - Self Check")
    env = get_environment_summary()
    for k, v in env.items():
        print(f"  {k}: {v}")

    # Verify config manager
    mgr = AppConfigManager()
    cfg = mgr.load_config()
    gloss = mgr.load_glossaries()
    print(f"  glossaries loaded: {list(gloss.keys())}")
    assert "translation" in cfg and "defaults" in cfg

    if require_whisper:
        if not env.get("whisper"):
            raise RuntimeError("Whisper runtime check failed: faster_whisper not found.")
        import av  # type: ignore
        import ctranslate2  # type: ignore
        import faster_whisper  # type: ignore
        import huggingface_hub  # type: ignore
        import onnxruntime  # type: ignore
        import tokenizers  # type: ignore
        from faster_whisper import WhisperModel  # noqa: F401  # type: ignore

        assets_dir = Path(faster_whisper.__file__).resolve().parent / "assets"
        vad_assets = sorted(p.name for p in assets_dir.glob("*.onnx")) if assets_dir.is_dir() else []
        if not vad_assets:
            raise RuntimeError(f"Whisper VAD ONNX asset missing under: {assets_dir}")
        print(
            "  whisper runtime verified OK "
            f"(ctranslate2={getattr(ctranslate2, '__version__', 'unknown')}, "
            f"onnxruntime={getattr(onnxruntime, '__version__', 'unknown')}, "
            f"av={getattr(av, '__version__', 'unknown')}, "
            f"huggingface_hub={getattr(huggingface_hub, '__version__', 'unknown')}, "
            f"tokenizers={getattr(tokenizers, '__version__', 'unknown')}, "
            f"vad_assets={vad_assets})"
        )

    # Verify GUI widgets instantiate cleanly (without blocking mainloop)
    from app.gui.app_window import VideoDubberApp, _make_root

    root, has_dnd = _make_root()
    root.withdraw()
    app = VideoDubberApp(root, has_dnd=has_dnd, auto_check_updates=False)
    root.update_idletasks()
    print(f"  GUI initialized OK (tkinterdnd2={has_dnd}, tabs={app.notebook.index('end')})")
    root.destroy()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="VideoDubberZH",
        description="独立视频中文配音与中文字幕制作工具（不带参数直接运行将打开图形界面 GUI）",
    )
    p.add_argument("source", nargs="?", default="", help="视频链接 (YouTube/B站等) 或本地视频路径")
    p.add_argument("--gui", action="store_true", help="强制打开桌面图形界面")
    p.add_argument("--self-check", action="store_true", help="执行环境与界面自检后退出")
    p.add_argument("--check-update", action="store_true", help="检查是否有可用的最新版本并退出")
    p.add_argument("--require-whisper", action="store_true", help="自检时强制校验内置本地 Whisper 运行库完整性")
    p.add_argument("-o", "--output", default="output", help="成品输出目录 (默认: output)")
    p.add_argument("--sub", dest="external_subtitle", default="", help="可选外挂字幕文件路径 (.srt/.vtt/.json3)")
    p.add_argument(
        "--engine",
        choices=["llm", "free"],
        default="",
        help="翻译引擎覆盖: llm (AI大模型精翻) 或 free (免费在线机翻)",
    )
    p.add_argument(
        "--translate-mode",
        choices=["auto", "skip", "translate"],
        default="",
        help="字幕翻译模式: auto (中文字幕自动跳过) / skip (跳过翻译直接配音) / translate (强制翻译)",
    )
    p.add_argument(
        "--skip-translate",
        action="store_true",
        help="已是中文字幕，跳过翻译直接配音（等同于 --translate-mode skip）",
    )
    p.add_argument("--voice", default="", help="Edge-TTS 音色名 (默认: zh-CN-YunyangNeural)")
    p.add_argument("--rate", default="", help="基础语速微调 (如 +0%%, +5%%, -5%%)")
    p.add_argument("--max-speed", type=float, default=0.0, help="自动防重叠加速舒适上限 (默认: 1.28)")
    p.add_argument(
        "--subtitle",
        choices=["hard_zh", "hard_bilingual", "soft_zh", "none"],
        default="",
        help="字幕模式 (默认: hard_zh)",
    )
    p.add_argument(
        "--audio",
        choices=["dual", "zh_only", "mix_duck"],
        default="",
        help="音轨模式 (默认: dual 双音轨)",
    )
    p.add_argument("--max-height", type=int, default=-1, help="在线视频最高分辨率 (如 1080, 720, 0 表示原画)")
    p.add_argument("--encoder", choices=["auto", "nvenc", "libx264"], default="", help="视频编码器 (默认: auto)")
    p.add_argument("--glossary", default="", help="使用的术语表名称 (如 'Blender / 3D 渲染')")
    p.add_argument("--asr-model", default="", help="无字幕时的 Whisper 模型大小 (small/medium/large-v3-turbo)")
    p.add_argument("--proxy", default="", help="HTTP 代理地址 (如 http://127.0.0.1:7890)")
    p.add_argument("--pause-review", action="store_true", help="翻译完成后暂停，等待手动编辑 segments_zh.json")
    p.add_argument("--resume", default="", help="已有断点任务目录路径")
    p.add_argument("--from-stage", choices=STAGE_ORDER, default=None, help="指定从哪个阶段重新续跑")
    return p


def main(argv: list[str] | None = None) -> int:
    _configure_stdio_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_check:
        return _run_self_check(require_whisper=args.require_whisper)

    if args.check_update:
        from app.core.updater import GITHUB_RELEASES_URL, check_for_updates

        cfg_mgr = AppConfigManager()
        app_cfg = cfg_mgr.load_config()
        proxy = args.proxy or str((app_cfg.get("network") or {}).get("proxy") or "")
        try:
            res = check_for_updates(proxy=proxy)
        except Exception as exc:
            print(f"检查更新失败: {exc}", file=sys.stderr)
            return 1
        print(f"当前版本: v{res.current_version}")
        print(f"最新版本: v{res.latest_version}")
        if res.has_update:
            url = res.release.html_url if res.release else GITHUB_RELEASES_URL
            print(f"发现新版本！发布页: {url}")
            if res.asset:
                print(f"匹配安装包: {res.asset.name}")
        else:
            print("当前已是最新版本。")
        return 0

    if args.gui or (not args.source and not args.resume):
        from app.gui.app_window import run_gui

        run_gui()
        return 0

    cfg_mgr = AppConfigManager()
    app_cfg = cfg_mgr.load_config()
    d = app_cfg.get("defaults") or {}

    translate_mode = (
        "skip"
        if args.skip_translate
        else (args.translate_mode or str(d.get("translate_mode") or "auto"))
    )

    job_cfg = JobConfig(
        input_source=args.source,
        output_dir=args.output or str(d.get("output_dir") or "output"),
        external_subtitle=args.external_subtitle,
        translate_mode=translate_mode,
        translation_engine=args.engine,
        run_mode="pause_review" if args.pause_review else "auto",
        voice=args.voice or str(d.get("voice") or "zh-CN-YunyangNeural"),
        voice_rate=args.rate or str(d.get("voice_rate") or "+0%"),
        max_speed=args.max_speed if args.max_speed > 0 else float(d.get("max_speed") or 1.28),
        auto_compress_overlong=bool((app_cfg.get("translation") or {}).get("auto_compress_overlong", True)),
        subtitle_mode=args.subtitle or str(d.get("subtitle_mode") or "hard_zh"),
        font_name=str(d.get("font_name") or "Microsoft YaHei"),
        font_size=int(d.get("font_size") or 48),
        margin_v=int(d.get("margin_v") or 48),
        audio_mode=args.audio or str(d.get("audio_mode") or "dual"),
        max_height=args.max_height if args.max_height >= 0 else int(d.get("max_height") or 1080),
        video_encoder=args.encoder or str(d.get("video_encoder") or "auto"),
        translate_chapters=bool((app_cfg.get("translation") or {}).get("translate_chapters", True)),
        glossary_name=args.glossary or str(d.get("glossary_name") or "Blender / 3D 渲染"),
        asr_model=args.asr_model or str(d.get("asr_model") or "small"),
        proxy=args.proxy,
    )

    def stage_cb(stage_key: str, status: str, frac: float, msg: str) -> None:
        if status == "done":
            print(f"==> [{stage_key}] DONE: {msg}", flush=True)
        elif msg and int(frac * 100) % 25 == 0:
            print(f"    [{stage_key}] {frac*100:5.1f}% - {msg}", flush=True)

    pipeline = VideoDubbingPipeline(cfg_mgr=cfg_mgr, stage_cb=stage_cb)
    resume_dir = Path(args.resume) if args.resume else None
    state, paused = pipeline.run(job_cfg=job_cfg, resume_job_dir=resume_dir, from_stage=args.from_stage)

    if paused:
        print(f"\n任务已在翻译后暂停。译文文件位于: {Path(state.job_dir) / 'segments_zh.json'}")
        print(f"编辑完成后可使用以下命令续跑:\n  python main.py --resume \"{state.job_dir}\" --from-stage tts_align")
    else:
        print(f"\n全部完成！\n  成品视频: {state.output_mp4}\n  独立字幕: {state.output_srt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
