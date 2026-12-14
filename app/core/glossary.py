from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_HEADER_SRC_KEYS = {
    "src",
    "source",
    "en",
    "english",
    "term",
    "original",
    "key",
    "word",
    "原词",
    "英文",
    "英文原词",
    "英文 / 原词",
    "英文/原词",
    "术语",
    "源词",
    "原文",
}

_HEADER_ZH_KEYS = {
    "zh",
    "target",
    "cn",
    "chinese",
    "translation",
    "translated",
    "value",
    "meaning",
    "译名",
    "中文",
    "中文译名",
    "规范中文译名",
    "译文",
    "释义",
    "目标词",
}

_LIST_SRC_FIELDS = ("src", "source", "en", "english", "term", "original", "key", "原词", "英文")
_LIST_ZH_FIELDS = ("zh", "target", "cn", "chinese", "translation", "translated", "value", "译名", "中文")
_MD_SEP_RE = re.compile(r"^\|?[\s:|\-]+\|?$")
_ARROW_RE = re.compile(r"\s*(?:->|=>|→)\s*")
_COLON_RE = re.compile(r":(?!//)")


@dataclass
class GlossaryParseResult:
    """Result of parsing glossary text or file into term mappings."""

    terms: dict[str, str] = field(default_factory=dict)
    invalid_lines: list[tuple[int, str]] = field(default_factory=list)
    duplicate_in_input: int = 0
    skipped_header: bool = False
    detected_format: str = "text"
    multi_glossaries: dict[str, dict[str, Any]] | None = None


@dataclass
class GlossaryMergeStats:
    """Statistics produced when merging incoming terms into an existing glossary."""

    added: int = 0
    updated: int = 0
    skipped_existing: int = 0
    unchanged: int = 0
    total_after: int = 0


def read_text_with_fallback(path: Path) -> str:
    """Read a text file trying UTF-8 BOM, GB18030, and lossy UTF-8 in order."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _is_header_pair(src: str, zh: str) -> bool:
    return src.strip().lower() in _HEADER_SRC_KEYS and zh.strip().lower() in _HEADER_ZH_KEYS


def _clean_pair(src: Any, zh: Any) -> tuple[str, str]:
    return str(src).strip(), str(zh).strip()


def _is_scalar(val: Any) -> bool:
    return isinstance(val, (str, int, float, bool))


def _record_term(
    terms: dict[str, str],
    src: str,
    zh: str,
    result: GlossaryParseResult,
) -> None:
    if src in terms:
        result.duplicate_in_input += 1
    terms[src] = zh


def _parse_json_payload(data: Any) -> GlossaryParseResult:
    result = GlossaryParseResult(detected_format="json")

    if isinstance(data, dict):
        # Shape 1: single glossary object {"description": ..., "terms": {...}}
        if isinstance(data.get("terms"), dict):
            for k, v in data["terms"].items():
                if not _is_scalar(v):
                    result.invalid_lines.append((1, f"{k}: 非标量译名"))
                    continue
                src, zh = _clean_pair(k, v)
                if not src or not zh:
                    result.invalid_lines.append((1, f"{k!r}: {v!r}"))
                    continue
                _record_term(result.terms, src, zh, result)
            return result

        # Shape 2: multi-glossary object matching presets/glossaries.json
        non_empty_vals = [v for v in data.values() if v is not None]
        if non_empty_vals and all(isinstance(v, dict) and isinstance(v.get("terms"), dict) for v in non_empty_vals):
            result.detected_format = "multi_glossary_json"
            multi: dict[str, dict[str, Any]] = {}
            for g_name, entry in data.items():
                name_clean = str(g_name).strip()
                if not name_clean or not isinstance(entry, dict):
                    continue
                clean_terms: dict[str, str] = {}
                for k, v in (entry.get("terms") or {}).items():
                    if not _is_scalar(v):
                        result.invalid_lines.append((1, f"[{name_clean}] {k}: 非标量译名"))
                        continue
                    src, zh = _clean_pair(k, v)
                    if not src or not zh:
                        continue
                    clean_terms[src] = zh
                    _record_term(result.terms, src, zh, result)
                multi[name_clean] = {
                    "description": str(entry.get("description") or ""),
                    "terms": clean_terms,
                }
            result.multi_glossaries = multi
            return result

        # Shape 3: flat dict {"src": "zh", ...}
        for k, v in data.items():
            if not _is_scalar(v):
                result.invalid_lines.append((1, f"{k}: 非标量译名"))
                continue
            src, zh = _clean_pair(k, v)
            if not src or not zh:
                result.invalid_lines.append((1, f"{k!r}: {v!r}"))
                continue
            _record_term(result.terms, src, zh, result)
        return result

    if isinstance(data, list):
        # Shape 4: list of dicts or [src, zh] pairs
        for idx, item in enumerate(data, start=1):
            if isinstance(item, dict):
                src_val = next((item[k] for k in _LIST_SRC_FIELDS if k in item), None)
                zh_val = next((item[k] for k in _LIST_ZH_FIELDS if k in item), None)
                if src_val is None or zh_val is None or not _is_scalar(src_val) or not _is_scalar(zh_val):
                    result.invalid_lines.append((idx, json.dumps(item, ensure_ascii=False)))
                    continue
                src, zh = _clean_pair(src_val, zh_val)
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                if not _is_scalar(item[0]) or not _is_scalar(item[1]):
                    result.invalid_lines.append((idx, json.dumps(item, ensure_ascii=False)))
                    continue
                src, zh = _clean_pair(item[0], item[1])
            else:
                result.invalid_lines.append((idx, json.dumps(item, ensure_ascii=False)))
                continue

            if not src or not zh:
                result.invalid_lines.append((idx, json.dumps(item, ensure_ascii=False)))
                continue
            _record_term(result.terms, src, zh, result)
        return result

    result.invalid_lines.append((1, "JSON 根节点必须是对象或数组"))
    return result


def _parse_delimited_rows(text: str, delimiter: str, fmt_name: str) -> GlossaryParseResult:
    result = GlossaryParseResult(detected_format=fmt_name)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter, skipinitialspace=True)
    first_data_seen = False

    for line_no, row in enumerate(reader, start=1):
        if not row or all(not cell.strip() for cell in row):
            continue
        first_cell = row[0].strip()
        if first_cell.startswith("#") or first_cell.startswith("//"):
            continue
        if len(row) < 2:
            result.invalid_lines.append((line_no, delimiter.join(row)))
            continue
        src, zh = row[0].strip(), row[1].strip()
        if not src or not zh:
            result.invalid_lines.append((line_no, delimiter.join(row)))
            continue
        if not first_data_seen:
            first_data_seen = True
            if _is_header_pair(src, zh):
                result.skipped_header = True
                continue
        first_data_seen = True
        _record_term(result.terms, src, zh, result)

    return result


def _split_text_line(line: str) -> tuple[str, str] | None:
    if "\t" in line:
        a, b = line.split("\t", 1)
        return a.strip(), b.strip()

    if _ARROW_RE.search(line):
        parts = _ARROW_RE.split(line, maxsplit=1)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip()

    if "|" in line:
        stripped = line.strip().strip("|")
        cells = [c.strip() for c in stripped.split("|")]
        if len(cells) >= 2:
            return cells[0], cells[1]

    for eq in ("=", "＝"):
        if eq in line:
            a, b = line.split(eq, 1)
            return a.strip(), b.strip()

    if "：" in line:
        a, b = line.split("：", 1)
        return a.strip(), b.strip()

    if _COLON_RE.search(line):
        parts = _COLON_RE.split(line, maxsplit=1)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip()

    if "," in line:
        try:
            row = next(csv.reader([line], skipinitialspace=True))
            if len(row) >= 2:
                return row[0].strip(), row[1].strip()
        except Exception:
            a, b = line.split(",", 1)
            return a.strip(), b.strip()

    if "，" in line:
        a, b = line.split("，", 1)
        return a.strip(), b.strip()

    return None


def parse_glossary_text(text: str, *, format_hint: str = "auto") -> GlossaryParseResult:
    """Parse pasted text or file contents into glossary terms with diagnostics."""
    clean_text = (text or "").lstrip("\ufeff")
    hint = (format_hint or "auto").strip().lower()
    stripped = clean_text.strip()

    if not stripped:
        return GlossaryParseResult(detected_format="text" if hint == "auto" else hint)

    if hint == "json" or (hint == "auto" and stripped[0] in ("{", "[")):
        try:
            parsed = json.loads(stripped)
            return _parse_json_payload(parsed)
        except json.JSONDecodeError as exc:
            if hint == "json":
                return GlossaryParseResult(
                    detected_format="json",
                    invalid_lines=[(1, f"JSON 解析失败: {exc}")],
                )

    if hint in ("csv", "tsv"):
        return _parse_delimited_rows(clean_text, "\t" if hint == "tsv" else ",", hint)

    result = GlossaryParseResult(detected_format="text")
    first_pair_seen = False

    for line_no, raw_line in enumerate(clean_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if "|" in line and "-" in line and _MD_SEP_RE.match(line):
            continue

        pair = _split_text_line(line)
        if pair is None:
            result.invalid_lines.append((line_no, raw_line))
            continue

        src, zh = pair[0].strip(), pair[1].strip()
        if not src or not zh:
            result.invalid_lines.append((line_no, raw_line))
            continue

        if not first_pair_seen:
            first_pair_seen = True
            if _is_header_pair(src, zh):
                result.skipped_header = True
                continue
        first_pair_seen = True
        _record_term(result.terms, src, zh, result)

    return result


def parse_glossary_file(path: Path) -> GlossaryParseResult:
    """Read and parse a glossary file (.json, .csv, .tsv, .txt, .md)."""
    suffix = path.suffix.lower()
    hint_map = {".json": "json", ".csv": "csv", ".tsv": "tsv"}
    hint = hint_map.get(suffix, "auto")
    return parse_glossary_text(read_text_with_fallback(path), format_hint=hint)


def merge_glossary_terms(
    existing: dict[str, str],
    incoming: dict[str, str],
    mode: str = "overwrite",
) -> tuple[dict[str, str], GlossaryMergeStats]:
    """Merge incoming glossary terms into existing ones without mutating inputs."""
    if mode not in ("overwrite", "skip", "replace"):
        raise ValueError(f"Unsupported glossary merge mode: {mode}")

    if mode == "replace":
        merged = {str(k): str(v) for k, v in incoming.items()}
        stats = GlossaryMergeStats(
            added=len(merged),
            updated=0,
            skipped_existing=0,
            unchanged=0,
            total_after=len(merged),
        )
        return merged, stats

    merged = {str(k): str(v) for k, v in existing.items()}
    added = 0
    updated = 0
    skipped_existing = 0
    unchanged = 0

    for raw_k, raw_v in incoming.items():
        k, v = str(raw_k), str(raw_v)
        if mode == "skip":
            if k in merged:
                skipped_existing += 1
            else:
                merged[k] = v
                added += 1
        else:  # overwrite
            if k not in merged:
                merged[k] = v
                added += 1
            elif merged[k] == v:
                unchanged += 1
            else:
                merged[k] = v
                updated += 1

    stats = GlossaryMergeStats(
        added=added,
        updated=updated,
        skipped_existing=skipped_existing,
        unchanged=unchanged,
        total_after=len(merged),
    )
    return merged, stats


def format_glossary_text(terms: dict[str, str], fmt: str = "csv", *, description: str = "") -> str:
    """Serialize glossary terms to csv, tsv, json, or txt text."""
    fmt_low = fmt.strip().lower()
    if fmt_low == "json":
        payload = {"description": description, "terms": dict(terms)}
        return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    if fmt_low in ("csv", "tsv"):
        buf = io.StringIO()
        delimiter = "\t" if fmt_low == "tsv" else ","
        writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
        writer.writerow(["英文 / 原词", "规范中文译名"])
        for k, v in terms.items():
            writer.writerow([k, v])
        return buf.getvalue()

    if fmt_low == "txt":
        if not terms:
            return ""
        return "\n".join(f"{k} = {v}" for k, v in terms.items()) + "\n"

    raise ValueError(f"Unsupported glossary export format: {fmt}")


def export_glossary_file(path: Path, terms: dict[str, str], *, description: str = "") -> int:
    """Export glossary terms to a file inferred by suffix; returns exported term count."""
    suffix = path.suffix.lower()
    fmt = {".json": "json", ".csv": "csv", ".tsv": "tsv"}.get(suffix, "txt")
    content = format_glossary_text(terms, fmt=fmt, description=description)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if fmt == "csv" else "utf-8"
    path.write_text(content, encoding=encoding)
    return len(terms)
