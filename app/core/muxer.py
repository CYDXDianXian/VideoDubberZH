from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from app.env import check_nvenc_available, get_ffmpeg_exe, subprocess_no_window_kwargs
from app.models import Chapter, JobConfig, JobState

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]


def _escape_ffmeta(val: str) -> str:
    return (
        val.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", " ")
        .strip()
    )


def write_chapters_ffmeta(chapters: list[Chapter], out_path: Path, use_zh: bool = True) -> None:
    lines = [";FFMETADATA1"]
    for ch in chapters:
        title = (ch.title_zh if (use_zh and ch.title_zh) else ch.title) or "Chapter"
        lines.append("[CHAPTER]")
        lines.append("TIMEBASE=1/1000")
        lines.append(f"START={max(0, int(ch.start_ms))}")
        lines.append(f"END={max(int(ch.start_ms) + 1, int(ch.end_ms))}")
        lines.append(f"title={_escape_ffmeta(title)}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_ffmpeg_with_progress(
    cmd: list[str],
    cwd: Path,
    duration_ms: int,
    progress: ProgressFn,
    cancel_check: Callable[[], bool],
) -> tuple[int, str]:
    total_us = max(1, duration_ms * 1000)
    with subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        **subprocess_no_window_kwargs(),
    ) as proc:
        assert proc.stdout is not None
        assert proc.stderr is not None
        try:
            for line in proc.stdout:
                if cancel_check():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise InterruptedError("任务已取消")
                line = line.strip()
                if line.startswith("out_time_us="):
                    val = line.split("=", 1)[1].strip()
                    if val.isdigit():
                        frac = min(0.99, int(val) / total_us)
                        progress(frac, f"视频压制混流中 {frac*100:.0f}%")
                elif line == "progress=end":
                    progress(0.99, "正在写入 MP4 索引 (faststart)...")
        finally:
            stderr_out = proc.stderr.read()
            rc = proc.wait()
    return rc, stderr_out


def run_mux_video(
    job_dir: Path,
    output_dir: Path,
    state: JobState,
    meta: dict[str, Any],
    cfg: JobConfig,
    log: LogFn,
    progress: ProgressFn,
    cancel_check: Callable[[], bool],
) -> Path:
    """Stage 6: Burn ASS subtitles (or mux soft subs), attach dual audio & chapters, output final MP4."""
    ffmpeg = get_ffmpeg_exe()
    video_src = Path(str(meta.get("video_path") or ""))
    if not video_src.is_file():
        raise FileNotFoundError(f"找不到源视频文件: {video_src}")

    dub_zh = job_dir / "dub_zh.m4a"
    orig_audio = job_dir / "source_orig.m4a"
    dub_mixed = job_dir / "dub_mixed.m4a"

    if cfg.audio_mode == "mix_duck" and dub_mixed.is_file():
        primary_audio = dub_mixed
    else:
        primary_audio = dub_zh

    if not primary_audio.is_file():
        raise FileNotFoundError(f"找不到中文配音音轨: {primary_audio}")

    chapters_file = job_dir / "chapters.ffmeta"
    has_chapters = bool(state.chapters)
    if has_chapters:
        write_chapters_ffmeta(state.chapters, chapters_file, use_zh=cfg.translate_chapters)

    hard_sub = cfg.subtitle_mode in ("hard_zh", "hard_bilingual")
    soft_sub = cfg.subtitle_mode == "soft_zh"

    # Decide video encoder
    use_nvenc = False
    if hard_sub:
        if cfg.video_encoder == "nvenc":
            use_nvenc = True
        elif cfg.video_encoder == "auto":
            use_nvenc = check_nvenc_available()

    def build_cmd(force_x264: bool = False) -> list[str]:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-progress",
            "pipe:1",
            "-nostats",
            "-i",
            str(video_src),  # input 0: video
            "-i",
            primary_audio.name,  # input 1: primary Chinese audio (relative inside job_dir)
        ]
        next_idx = 2
        orig_idx: int | None = None
        if cfg.audio_mode == "dual" and orig_audio.is_file():
            cmd.extend(["-i", orig_audio.name])
            orig_idx = next_idx
            next_idx += 1

        sub_idx: int | None = None
        if soft_sub and (job_dir / "subtitles_zh.srt").is_file():
            cmd.extend(["-i", "subtitles_zh.srt"])
            sub_idx = next_idx
            next_idx += 1

        chap_idx: int | None = None
        if has_chapters:
            cmd.extend(["-i", chapters_file.name])
            chap_idx = next_idx
            next_idx += 1

        # Stream mappings
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
        if orig_idx is not None:
            cmd.extend(["-map", f"{orig_idx}:a:0"])
        if sub_idx is not None:
            cmd.extend(["-map", f"{sub_idx}:s:0"])
        if chap_idx is not None:
            cmd.extend(["-map_metadata", str(chap_idx), "-map_chapters", str(chap_idx)])

        # Video codec & subtitle filter (relative path `subtitles_zh.ass` avoids Windows drive/Unicode bugs)
        if hard_sub:
            cmd.extend(["-vf", "ass=subtitles_zh.ass"])
            if use_nvenc and not force_x264:
                cmd.extend(
                    [
                        "-c:v",
                        "h264_nvenc",
                        "-preset",
                        "p5",
                        "-tune",
                        "hq",
                        "-rc",
                        "vbr",
                        "-cq",
                        "19",
                        "-b:v",
                        "0",
                        "-pix_fmt",
                        "yuv420p",
                    ]
                )
            else:
                cmd.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-crf",
                        "18",
                        "-preset",
                        "medium",
                        "-pix_fmt",
                        "yuv420p",
                    ]
                )
        else:
            if force_x264:
                cmd.extend(["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"])
            else:
                cmd.extend(["-c:v", "copy"])

        # Audio codecs & metadata
        cmd.extend(["-c:a", "copy"])
        zh_title = "中文配音 (含原声背景)" if cfg.audio_mode == "mix_duck" else "中文配音"
        cmd.extend(
            [
                "-metadata:s:a:0",
                "language=zho",
                "-metadata:s:a:0",
                f"title={zh_title}",
                "-disposition:a:0",
                "default",
            ]
        )
        if orig_idx is not None:
            orig_lang = (state.source_lang or "eng").split("-")[0]
            if orig_lang == "en":
                orig_lang = "eng"
            cmd.extend(
                [
                    "-metadata:s:a:1",
                    f"language={orig_lang}",
                    "-metadata:s:a:1",
                    "title=Original Audio",
                    "-disposition:a:1",
                    "0",
                ]
            )

        if sub_idx is not None:
            cmd.extend(
                [
                    "-c:s",
                    "mov_text",
                    "-metadata:s:s:0",
                    "language=zho",
                    "-metadata:s:s:0",
                    "title=中文字幕",
                    "-disposition:s:0",
                    "default",
                ]
            )

        cmd.extend(["-movflags", "+faststart", "final_out.mp4"])
        return cmd

    enc_label = (
        ("NVIDIA NVENC 硬件加速" if use_nvenc else "CPU libx264 (CRF 18)")
        if hard_sub
        else "无损直通拷贝 (Stream Copy)"
    )
    log(f"[Mux] 开始封装成品视频 -> 编码器: {enc_label} | 音轨模式: {cfg.audio_mode} | 字幕模式: {cfg.subtitle_mode}")

    cmd = build_cmd(force_x264=False)
    rc, err = _run_ffmpeg_with_progress(cmd, job_dir, state.duration_ms, progress, cancel_check)
    if rc != 0:
        log(f"[Mux] 首次封装返回异常 ({err.strip()[:240]})，自动回退至 CPU libx264 重新编码...")
        cmd = build_cmd(force_x264=True)
        rc, err = _run_ffmpeg_with_progress(cmd, job_dir, state.duration_ms, progress, cancel_check)
        if rc != 0:
            raise RuntimeError(f"FFmpeg 混流压制失败:\n{err.strip()}")

    temp_out = job_dir / "final_out.mp4"
    output_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = output_dir / f"{state.safe_stem}_中文配音字幕.mp4"
    shutil.move(str(temp_out), str(final_mp4))

    state.output_mp4 = str(final_mp4)
    size_mb = final_mp4.stat().st_size / (1024 * 1024)
    log(f"[Mux] 成品视频已输出: {final_mp4} ({size_mb:.1f} MB)")
    progress(1.0, "封装完成")
    return final_mp4
