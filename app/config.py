from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from app.env import get_app_root, get_resource_root


VOICES: list[tuple[str, str]] = [
    ("zh-CN-YunyangNeural", "云扬 (男声·专业沉稳，适合技术教程)"),
    ("zh-CN-YunxiNeural", "云希 (男声·自然阳光，口语感强)"),
    ("zh-CN-YunjianNeural", "云健 (男声·浑厚有力)"),
    ("zh-CN-XiaoxiaoNeural", "晓晓 (女声·温暖清晰，通用推荐)"),
    ("zh-CN-XiaoyiNeural", "晓伊 (女声·活泼自然)"),
    ("zh-CN-YunxiaNeural", "云夏 (男声·年轻轻快)"),
    ("zh-CN-liaoning-XiaobeiNeural", "晓北 (女声·东北幽默风)"),
    ("zh-CN-shaanxi-XiaoniNeural", "晓妮 (女声·陕西明快风)"),
]

LLM_PRESETS: dict[str, dict[str, str]] = {
    "DeepSeek": {
        "provider_type": "openai",
        "api_base": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
    },
    "Google Gemini": {
        "provider_type": "gemini",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-3-flash-preview",
    },
    "OpenAI": {
        "provider_type": "openai",
        "api_base": "https://api.openai.com/v1",
        "model": "gpt-5-mini",
    },
    "硅基流动 (SiliconFlow)": {
        "provider_type": "openai",
        "api_base": "https://api.siliconflow.cn/v1",
        "model": "Qwen/Qwen3-32B",
    },
    "通义千问 (DashScope)": {
        "provider_type": "openai",
        "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus-latest",
    },
    "月之暗面 (Kimi)": {
        "provider_type": "openai",
        "api_base": "https://api.moonshot.cn/v1",
        "model": "kimi-k2-0905-preview",
    },
    "OpenRouter": {
        "provider_type": "openai",
        "api_base": "https://openrouter.ai/api/v1",
        "model": "google/gemini-3-flash-preview",
    },
    "本地 Ollama": {
        "provider_type": "openai",
        "api_base": "http://localhost:11434/v1",
        "model": "qwen3:14b",
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    "translation": {
        "engine": "llm",  # "llm" | "free"
        "provider_type": "openai",  # "openai" | "gemini"
        "preset_name": "DeepSeek",
        "api_base": "https://api.deepseek.com/v1",
        "api_key": "",
        "model": "deepseek-flash",
        "temperature": 0.3,
        "batch_size": 20,
        "auto_compress_overlong": True,
        "translate_chapters": True,
        "fallback_free_if_no_key": True,
    },
    "network": {
        "proxy": "",
        "hf_endpoint": "https://hf-mirror.com",
    },
    "defaults": {
        "output_dir": "output",
        "translate_mode": "auto",
        "run_mode": "auto",
        "voice": "zh-CN-YunyangNeural",
        "voice_rate": "+0%",
        "max_speed": 1.28,
        "subtitle_mode": "hard_zh",
        "font_name": "Microsoft YaHei",
        "font_size": 48,
        "margin_v": 48,
        "audio_mode": "dual",
        "max_height": 1080,
        "video_encoder": "auto",
        "glossary_name": "Blender / 3D 渲染",
        "asr_model": "small",
    },
    "update": {
        "auto_check": True,
        "skipped_version": "",
        "last_check_at": "",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class AppConfigManager:
    def __init__(self, app_root: Path | None = None) -> None:
        self.app_root = app_root or get_app_root()
        self.resource_root = get_resource_root()
        self.config_path = self.app_root / "config.json"
        self.user_glossary_path = self.app_root / "user_glossaries.json"
        self.preset_glossary_path = self.resource_root / "presets" / "glossaries.json"

    def load_config(self) -> dict[str, Any]:
        if self.config_path.is_file():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                return _deep_merge(DEFAULT_CONFIG, raw)
            except Exception:
                pass
        return copy.deepcopy(DEFAULT_CONFIG)

    def save_config(self, cfg: dict[str, Any]) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load_glossaries(self) -> dict[str, dict[str, Any]]:
        data: dict[str, dict[str, Any]] = {}
        if self.preset_glossary_path.is_file():
            try:
                data = json.loads(self.preset_glossary_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        if self.user_glossary_path.is_file():
            try:
                user_data = json.loads(self.user_glossary_path.read_text(encoding="utf-8"))
                for name, item in user_data.items():
                    data[name] = item
            except Exception:
                pass
        return data

    def save_glossaries(self, glossaries: dict[str, dict[str, Any]]) -> None:
        self.user_glossary_path.parent.mkdir(parents=True, exist_ok=True)
        self.user_glossary_path.write_text(
            json.dumps(glossaries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_glossary_terms(self, name: str) -> dict[str, str]:
        if not name or name == "不使用术语表":
            return {}
        glossaries = self.load_glossaries()
        entry = glossaries.get(name) or {}
        terms = entry.get("terms") or {}
        return {str(k): str(v) for k, v in terms.items() if str(k).strip()}

    def resolve_output_dir(self, output_dir: str) -> Path:
        p = Path(output_dir)
        if not p.is_absolute():
            p = self.app_root / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_jobs_root(self) -> Path:
        p = self.app_root / "jobs"
        p.mkdir(parents=True, exist_ok=True)
        return p


def apply_proxy_env(proxy: str) -> None:
    proxy = (proxy or "").strip()
    if proxy:
        os.environ["HTTP_PROXY"] = proxy
        os.environ["HTTPS_PROXY"] = proxy
    else:
        # Leave system proxy intact if user didn't override
        pass


def apply_hf_endpoint_env(hf_endpoint: str) -> None:
    """Configure HuggingFace mirror endpoint for faster-whisper model downloads."""
    endpoint = (hf_endpoint or "").strip().rstrip("/")
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
    else:
        os.environ.pop("HF_ENDPOINT", None)
