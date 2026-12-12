from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from app.models import Chapter, JobState, Segment

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]


def _build_opener(proxy: str) -> urllib.request.OpenerDirector:
    proxy = (proxy or "").strip()
    if proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener()


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    proxy: str = "",
    timeout: int = 90,
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    opener = _build_opener(proxy)
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _extract_json_block(text: str) -> Any:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Locate outermost [ ... ] or { ... }
        arr_start, arr_end = text.find("["), text.rfind("]")
        if arr_start != -1 and arr_end > arr_start:
            return json.loads(text[arr_start : arr_end + 1])
        obj_start, obj_end = text.find("{"), text.rfind("}")
        if obj_start != -1 and obj_end > obj_start:
            return json.loads(text[obj_start : obj_end + 1])
        raise


def _call_llm(
    trans_cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    proxy: str = "",
    timeout: int = 90,
) -> str:
    provider_type = str(trans_cfg.get("provider_type") or "openai").lower()
    api_base = str(trans_cfg.get("api_base") or "").rstrip("/")
    api_key = str(trans_cfg.get("api_key") or "").strip()
    model = str(trans_cfg.get("model") or "deepseek-flash").strip()
    temperature = float(trans_cfg.get("temperature", 0.3))

    if provider_type == "gemini":
        if not api_base:
            api_base = "https://generativelanguage.googleapis.com/v1beta"
        url = f"{api_base}/models/{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        headers = {"Content-Type": "application/json"}
        resp = _http_post_json(url, payload, headers, proxy=proxy, timeout=timeout)
        cands = resp.get("candidates") or []
        if not cands:
            raise RuntimeError(f"Gemini 未返回有效候选结果: {resp}")
        parts = cands[0].get("content", {}).get("parts", [])
        return "".join(str(p.get("text") or "") for p in parts)

    # OpenAI-compatible endpoint (DeepSeek, OpenAI, SiliconFlow, Qwen, Kimi, Ollama, etc.)
    if not api_base:
        api_base = "https://api.deepseek.com/v1"
    url = api_base if api_base.endswith("/chat/completions") else f"{api_base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    model_low = model.lower()
    if not (model_low.startswith(("gpt-5", "o1", "o3", "o4"))):
        payload["temperature"] = temperature
    resp = _http_post_json(url, payload, headers, proxy=proxy, timeout=timeout)
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"LLM API 未返回 choices: {resp}")
    return str(choices[0].get("message", {}).get("content") or "")


def test_llm_connection(trans_cfg: dict[str, Any], proxy: str = "") -> tuple[bool, str]:
    try:
        reply = _call_llm(
            trans_cfg,
            system_prompt="You are a concise API test assistant. Reply with JSON {\"status\":\"ok\"}.",
            user_prompt="Ping",
            proxy=proxy,
            timeout=25,
        )
        return True, f"连接成功！模型返回: {reply.strip()[:120]}"
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:200]
        return False, f"HTTP {e.code} 错误: {body}"
    except Exception as e:
        return False, f"连接失败: {e}"


def _free_google_translate_text(text: str, proxy: str = "") -> str:
    if not text.strip():
        return ""
    q = urllib.parse.quote(text)
    url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl=zh-CN&dt=t&q={q}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    opener = _build_opener(proxy)
    with opener.open(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    parts = data[0] if isinstance(data, list) and data else []
    return "".join(str(p[0]) for p in parts if isinstance(p, list) and p and p[0])


def _apply_glossary_free(text_src: str, glossary: dict[str, str], proxy: str = "") -> str:
    """Protect glossary terms with placeholders during free translation, then restore Chinese terms."""
    if not glossary:
        return _free_google_translate_text(text_src, proxy=proxy)

    # Sort longest terms first to prevent partial overlap
    sorted_terms = sorted(glossary.items(), key=lambda kv: len(kv[0]), reverse=True)
    protected = text_src
    placeholders: dict[str, str] = {}
    for idx, (src_term, zh_term) in enumerate(sorted_terms):
        pattern = re.compile(re.escape(src_term), re.IGNORECASE)
        if pattern.search(protected):
            token = f"ZXTERM{idx}XZ"
            protected = pattern.sub(token, protected)
            placeholders[token] = zh_term

    translated = _free_google_translate_text(protected, proxy=proxy)
    for token, zh_term in placeholders.items():
        translated = re.sub(re.escape(token), zh_term, translated, flags=re.IGNORECASE)
    return translated.strip()


def _sanitize_tts_text(text: str) -> str:
    # Remove parenthetical English glosses like "(Color Ramp)" from spoken TTS so voiceover sounds fluent,
    # while keeping numeric parentheticals like "(1)" or "(2026)" intact.
    cleaned = re.sub(r"[（(]\s*(?=[^)）]*[A-Za-z])[A-Za-z0-9 _\-/.]+\s*[)）]", "", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned or text.strip()


def can_use_llm(trans_cfg: dict[str, Any]) -> bool:
    if str(trans_cfg.get("engine") or "llm").lower() != "llm":
        return False
    api_key = str(trans_cfg.get("api_key") or "").strip()
    api_base = str(trans_cfg.get("api_base") or "").lower()
    if api_key:
        return True
    # Local Ollama / LM Studio do not require an API key
    if "localhost" in api_base or "127.0.0.1" in api_base:
        return True
    return False


def translate_chapters_titles(
    chapters: list[Chapter],
    trans_cfg: dict[str, Any],
    glossary: dict[str, str],
    proxy: str,
    log: LogFn,
) -> None:
    if not chapters:
        return
    if can_use_llm(trans_cfg):
        try:
            sys_prompt = (
                "你是专业视频本地化译者。请将视频章节标题列表翻译为简洁自然的中文，保留关键专业术语。"
                "只返回 JSON 数组 [{\"index\": 0, \"title_zh\": \"...\"}]。"
            )
            payload = [{"index": i, "title": ch.title} for i, ch in enumerate(chapters)]
            glossary_note = json.dumps(glossary, ensure_ascii=False) if glossary else "{}"
            user_prompt = f"术语表参考: {glossary_note}\n章节标题:\n{json.dumps(payload, ensure_ascii=False)}"
            raw = _call_llm(trans_cfg, sys_prompt, user_prompt, proxy=proxy, timeout=45)
            parsed = _extract_json_block(raw)
            if isinstance(parsed, list):
                for item in parsed:
                    idx = int(item.get("index", -1))
                    zh = str(item.get("title_zh") or "").strip()
                    if 0 <= idx < len(chapters) and zh:
                        chapters[idx].title_zh = zh
                log(f"[Translate] 已完成 {len(chapters)} 个视频章节标题的中文翻译。")
                return
        except Exception as exc:
            log(f"[Translate] 章节标题大模型翻译失败，回退免费翻译: {exc}")

    for ch in chapters:
        try:
            ch.title_zh = _apply_glossary_free(ch.title, glossary, proxy=proxy) or ch.title
        except Exception:
            ch.title_zh = ch.title


def compress_segments_with_llm(
    segments: list[Segment],
    target_ratios: dict[int, float],
    trans_cfg: dict[str, Any],
    glossary: dict[str, str],
    proxy: str,
    log: LogFn,
) -> int:
    """Ask LLM to tighten Chinese phrasing for overlong segments so TTS speed stays natural."""
    if not segments or not can_use_llm(trans_cfg):
        return 0

    sys_prompt = (
        "你是专业视频中文配音撰稿人。以下句子的中文配音语速偏快，请在不丢失核心技术含义与专业术语的前提下，"
        "将每句改写得更精炼、口语化，严格控制在目标字数以内。\n"
        "只输出 JSON 数组，每项包含 id, tts_text, sub_text。"
    )
    items = []
    for seg in segments:
        ratio = target_ratios.get(seg.id, 1.35)
        cur_len = max(6, len(seg.tts_text))
        target_chars = max(5, int(cur_len / max(ratio, 1.15) * 0.92))
        items.append(
            {
                "id": seg.id,
                "src": seg.text_src,
                "current_zh": seg.tts_text,
                "max_chars": target_chars,
            }
        )
    user_prompt = (
        f"术语表: {json.dumps(glossary, ensure_ascii=False)}\n"
        f"待精简句段:\n{json.dumps(items, ensure_ascii=False, indent=2)}"
    )

    try:
        raw = _call_llm(trans_cfg, sys_prompt, user_prompt, proxy=proxy, timeout=60)
        parsed = _extract_json_block(raw)
        if not isinstance(parsed, list):
            return 0
        by_id = {s.id: s for s in segments}
        updated = 0
        for row in parsed:
            sid = int(row.get("id", -1))
            if sid in by_id:
                new_tts = str(row.get("tts_text") or "").strip()
                new_sub = str(row.get("sub_text") or new_tts).strip()
                if new_tts and len(new_tts) < len(by_id[sid].tts_text):
                    by_id[sid].tts_text = _sanitize_tts_text(new_tts)
                    by_id[sid].sub_text = new_sub
                    updated += 1
        log(f"[Translate] AI 精简润色完成，成功压缩 {updated}/{len(segments)} 条超速句段。")
        return updated
    except Exception as exc:
        log(f"[Translate] 超速句 AI 精简失败（保留原译文）: {exc}")
        return 0


def run_translation(
    job_dir: Path,
    state: JobState,
    segments: list[Segment],
    meta: dict[str, Any],
    trans_cfg: dict[str, Any],
    glossary: dict[str, str],
    proxy: str,
    translate_chapters: bool,
    log: LogFn,
    progress: ProgressFn,
    cancel_check: Callable[[], bool],
) -> list[Segment]:
    """Stage 3: Translate source segments using configured LLM + glossary, or free fallback."""
    use_llm = can_use_llm(trans_cfg)
    if not use_llm:
        if str(trans_cfg.get("engine") or "llm").lower() == "llm" and not trans_cfg.get("fallback_free_if_no_key", True):
            raise RuntimeError("未配置大模型 API Key，请在「翻译引擎与设置」中填写 Key 或开启免费翻译兜底。")
        log("[Translate] 当前使用「免费在线翻译 + 术语表保护」模式。")
    else:
        log(
            f"[Translate] 使用大模型语境精翻: {trans_cfg.get('preset_name') or trans_cfg.get('provider_type')} "
            f"({trans_cfg.get('model')}) | 术语条数: {len(glossary)}"
        )

    total = len(segments)
    if total == 0:
        return segments

    if use_llm:
        batch_size = max(5, min(40, int(trans_cfg.get("batch_size", 20))))
        title = str(meta.get("title") or state.title)
        desc = str(meta.get("description") or "")[:400]
        glossary_str = json.dumps(glossary, ensure_ascii=False) if glossary else "无特定术语表"

        sys_prompt = (
            "你是一位资深中英双语技术视频本地化配音编剧。请将给定视频字幕句段意译为自然流畅、适合中文配音播报的口语化中文。\n"
            "必须遵守以下规则：\n"
            "1. 结合视频主题与前文上下文，杜绝生硬机翻腔。\n"
            "2. 严格遵守提供的术语表；若术语含括号英文标注（如 颜色渐变 (Color Ramp)），可在 sub_text 中保留，但 tts_text 中尽量去掉冗余括号英文使配音自然流畅。\n"
            "3. 参考每句的 slot_sec（可用播报秒数），将 tts_text 长度控制在约 slot_sec * 4.5 个汉字以内，确保配音不赶时间。\n"
            "4. 只返回一个 JSON 数组，不要输出任何额外解释。每项格式严格为：\n"
            '   {"id": 整数, "tts_text": "中文配音稿", "sub_text": "中文字幕稿"}'
        )

        prev_context: list[dict[str, str]] = []
        for start_idx in range(0, total, batch_size):
            if cancel_check():
                raise InterruptedError("任务已取消")
            batch = segments[start_idx : start_idx + batch_size]
            batch_payload = [
                {
                    "id": s.id,
                    "chapter": s.chapter,
                    "slot_sec": round(s.slot_ms / 1000.0, 2),
                    "src": s.text_src,
                }
                for s in batch
            ]
            ctx_text = json.dumps(prev_context[-3:], ensure_ascii=False) if prev_context else "无"
            user_prompt = (
                f"视频标题: {title}\n"
                f"视频简介: {desc}\n"
                f"专业术语表: {glossary_str}\n"
                f"前文参考(勿重复输出): {ctx_text}\n"
                f"请翻译以下 {len(batch)} 个句段:\n"
                f"{json.dumps(batch_payload, ensure_ascii=False)}"
            )

            parsed_map: dict[int, tuple[str, str]] = {}
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    raw = _call_llm(trans_cfg, sys_prompt, user_prompt, proxy=proxy, timeout=90)
                    parsed = _extract_json_block(raw)
                    if isinstance(parsed, dict):
                        for v in parsed.values():
                            if isinstance(v, list):
                                parsed = v
                                break
                    if not isinstance(parsed, list):
                        raise ValueError("模型未返回 JSON 数组")
                    for row in parsed:
                        if not isinstance(row, dict) or "id" not in row:
                            continue
                        sid = int(row["id"])
                        tts_t = str(row.get("tts_text") or row.get("zh") or "").strip()
                        sub_t = str(row.get("sub_text") or tts_t).strip()
                        if tts_t:
                            parsed_map[sid] = (_sanitize_tts_text(tts_t), sub_t)
                    break
                except Exception as exc:
                    last_err = exc
                    log(f"[Translate] 批次 {start_idx+1}-{start_idx+len(batch)} 第 {attempt+1} 次尝试失败: {exc}")
                    time.sleep(1.5 * (attempt + 1))

            # Fill batch results; any missing ID falls back to free translation
            for s in batch:
                if s.id in parsed_map:
                    s.tts_text, s.sub_text = parsed_map[s.id]
                else:
                    if last_err:
                        log(f"[Translate] 句 #{s.id} 触发免费翻译兜底。")
                    fb = _apply_glossary_free(s.text_src, glossary, proxy=proxy) or s.text_src
                    s.tts_text = _sanitize_tts_text(fb)
                    s.sub_text = fb
                prev_context.append({"src": s.text_src, "zh": s.sub_text})

            done = min(total, start_idx + len(batch))
            progress(done / total * 0.92, f"大模型精翻进度 {done}/{total}")
    else:
        # Free translation mode
        for idx, s in enumerate(segments, start=1):
            if cancel_check():
                raise InterruptedError("任务已取消")
            for attempt in range(3):
                try:
                    zh = _apply_glossary_free(s.text_src, glossary, proxy=proxy)
                    s.sub_text = zh or s.text_src
                    s.tts_text = _sanitize_tts_text(s.sub_text)
                    break
                except Exception as exc:
                    if attempt == 2:
                        log(f"[Translate] 句 #{s.id} 免费翻译失败，保留原文: {exc}")
                        s.sub_text = s.text_src
                        s.tts_text = s.text_src
                    else:
                        time.sleep(1.0)
            progress(idx / total * 0.92, f"免费翻译进度 {idx}/{total}")

    if translate_chapters and state.chapters:
        progress(0.95, "正在翻译视频章节标题...")
        translate_chapters_titles(state.chapters, trans_cfg, glossary, proxy, log)

    out_path = job_dir / "segments_zh.json"
    out_path.write_text(
        json.dumps([s.to_dict() for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    progress(1.0, f"翻译完成 ({total} 句)")
    log(f"[Translate] 已保存译文稿: {out_path.name}")
    return segments
