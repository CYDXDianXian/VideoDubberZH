from __future__ import annotations

import importlib.util
import os
import re
import shutil
import site
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any


def is_frozen_app() -> bool:
    """Return True when running from a PyInstaller-frozen standalone bundle."""
    return bool(getattr(sys, "frozen", False))


def get_app_root() -> Path:
    """Writable directory for config.json, jobs/, and default output/."""
    if is_frozen_app():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_root() -> Path:
    """Read-only bundled resources directory (presets/, etc.)."""
    if is_frozen_app() and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent.parent


def get_whisper_models_dir() -> Path:
    """Writable directory for downloaded or offline Whisper CTranslate2 models."""
    return get_app_root() / "models" / "whisper"


def get_cuda_libs_dir() -> Path:
    """Optional external CUDA 12 DLL directory next to the executable."""
    return get_app_root() / "cuda_libs"


def sanitize_filename(name: str, max_len: int = 80) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().strip(".")
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = "video_output"
    return cleaned[:max_len].rstrip("_")


def subprocess_no_window_kwargs() -> dict[str, Any]:
    """Hide console popup windows on Windows when launched from GUI / .vbs."""
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return {
            "startupinfo": si,
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        }
    return {}


@lru_cache(maxsize=1)
def get_ffmpeg_exe() -> str:
    """Locate the best available FFmpeg binary."""
    candidates: list[Path] = [
        get_app_root() / "ffmpeg.exe",
        get_resource_root() / "ffmpeg.exe",
    ]
    for root in (get_app_root(), get_resource_root()):
        if root.is_dir():
            candidates.extend(sorted(root.glob("ffmpeg*.exe")))
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    try:
        import imageio_ffmpeg  # type: ignore

        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and Path(p).is_file():
            return p
    except Exception:
        pass

    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff

    win_fallback = Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe")
    if win_fallback.is_file():
        return str(win_fallback)

    raise RuntimeError("未找到可用的 FFmpeg，请确认已安装 imageio-ffmpeg 或系统 FFmpeg。")


@lru_cache(maxsize=1)
def get_js_runtime() -> tuple[str, str] | None:
    """Detect node or deno for yt-dlp YouTube JS extraction."""
    for name in ("node", "deno"):
        found = shutil.which(name)
        if found:
            return (name, found)
    win_node = Path(r"C:\Program Files\nodejs\node.exe")
    if win_node.is_file():
        return ("node", str(win_node))
    return None


@lru_cache(maxsize=1)
def check_nvenc_available() -> bool:
    """Verify h264_nvenc actually initializes on the local GPU."""
    try:
        ffmpeg = get_ffmpeg_exe()
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.1",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
            **subprocess_no_window_kwargs(),
        )
        return res.returncode == 0
    except Exception:
        return False


def check_whisper_installed() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


_CUDA_DLL_HANDLES: list[Any] = []


def inject_cuda_dlls() -> list[str]:
    """Add pip-installed or external CUDA DLL directories to Windows DLL search path."""
    added: list[str] = []
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return added

    candidate_dirs: list[Path] = []
    cuda_libs_dir = get_cuda_libs_dir()
    if cuda_libs_dir.is_dir():
        if any(cuda_libs_dir.glob("*.dll")):
            candidate_dirs.append(cuda_libs_dir)
        candidate_dirs.append(cuda_libs_dir / "bin")
        for sub in ("cublas", "cudnn", "cuda_runtime"):
            candidate_dirs.append(cuda_libs_dir / "nvidia" / sub / "bin")

    res_root = get_resource_root()
    candidate_dirs.append(res_root / "cuda_libs")
    for sub in ("cublas", "cudnn", "cuda_runtime"):
        candidate_dirs.append(res_root / "nvidia" / sub / "bin")

    roots: list[Path] = []
    try:
        roots.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            roots.append(Path(user_site))
    except Exception:
        pass
    for root in roots:
        nvidia_dir = root / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for sub in ("cublas", "cudnn", "cuda_runtime"):
            candidate_dirs.append(nvidia_dir / sub / "bin")

    seen: set[str] = set()
    for bin_dir in candidate_dirs:
        key = str(bin_dir).lower()
        if bin_dir.is_dir() and key not in seen:
            seen.add(key)
            try:
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(str(bin_dir)))
                os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
                added.append(str(bin_dir))
            except OSError:
                pass
    return added


def probe_media(media_path: str | Path) -> dict[str, Any]:
    """Probe media file using `ffmpeg -hide_banner -i` (works without ffprobe)."""
    ffmpeg = get_ffmpeg_exe()
    res = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(media_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        **subprocess_no_window_kwargs(),
    )
    text = res.stderr or ""
    info: dict[str, Any] = {
        "duration_ms": 0,
        "width": 1920,
        "height": 1080,
        "video_streams": [],
        "audio_streams": [],
        "subtitle_streams": [],
        "chapters": [],
    }

    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if m_dur:
        h, m, s = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
        info["duration_ms"] = int(round((h * 3600 + m * 60 + s) * 1000))

    for line in text.splitlines():
        s_line = line.strip()
        if s_line.startswith("Stream #0:"):
            m_stream = re.match(r"Stream #0:(\d+)(?:\[[^\]]+\])?(?:\(([^)]+)\))?:\s*(\w+):\s*(.+)", s_line)
            if not m_stream:
                continue
            idx = int(m_stream.group(1))
            lang = m_stream.group(2) or ""
            kind = m_stream.group(3)
            desc = m_stream.group(4)
            entry = {"index": idx, "lang": lang, "desc": desc}
            if kind == "Video":
                m_res = re.search(r"\b(\d{3,5})x(\d{3,5})\b", desc)
                if m_res:
                    info["width"] = int(m_res.group(1))
                    info["height"] = int(m_res.group(2))
                info["video_streams"].append(entry)
            elif kind == "Audio":
                info["audio_streams"].append(entry)
            elif kind == "Subtitle":
                info["subtitle_streams"].append(entry)

    # Parse chapters if present
    ch_matches = re.finditer(
        r"Chapter #0:(\d+):\s*start\s+([0-9.]+),\s*end\s+([0-9.]+)\s*\r?\n(?:\s*Metadata:\s*\r?\n\s*title\s*:\s*(.+))?",
        text,
    )
    for cm in ch_matches:
        start_ms = int(round(float(cm.group(2)) * 1000))
        end_ms = int(round(float(cm.group(3)) * 1000))
        title = (cm.group(4) or f"Chapter {int(cm.group(1)) + 1}").strip()
        info["chapters"].append({"title": title, "start_ms": start_ms, "end_ms": end_ms})

    return info


def get_environment_summary() -> dict[str, Any]:
    ff = get_ffmpeg_exe()
    js = get_js_runtime()
    nvenc = check_nvenc_available()
    whisper = check_whisper_installed()
    yt_dlp_ver = "unknown"
    try:
        import yt_dlp  # type: ignore

        yt_dlp_ver = getattr(yt_dlp.version, "__version__", "installed")
    except Exception:
        yt_dlp_ver = "missing"
    return {
        "python": sys.version.split()[0],
        "ffmpeg": ff,
        "js_runtime": f"{js[0]} ({js[1]})" if js else "未检测到 Node/Deno",
        "nvenc": nvenc,
        "whisper": whisper,
        "yt_dlp": yt_dlp_ver,
        "frozen": is_frozen_app(),
        "whisper_models_dir": str(get_whisper_models_dir()),
    }
