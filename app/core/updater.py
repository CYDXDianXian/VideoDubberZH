from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import socket
import ssl
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from app import __version__
from app.env import get_app_root, is_frozen_app, subprocess_no_window_kwargs

GITHUB_REPO = "CYDXDianXian/VideoDubberZH"
GITHUB_API_LATEST_RELEASE = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
GITHUB_RELEASES_URL = f"https://github.com/{GITHUB_REPO}/releases"
PRESERVED_USER_ENTRIES = (
    "config.json",
    "user_glossaries.json",
    "jobs",
    "output",
    "models",
    "cuda_libs",
    ".env",
)

ProgressCb = Callable[[int, int, str], None]


@dataclass
class ReleaseAsset:
    name: str
    download_url: str
    size: int
    digest: str = ""


@dataclass
class ReleaseInfo:
    tag_name: str
    version: str
    name: str
    body: str
    html_url: str
    published_at: str
    prerelease: bool
    draft: bool
    assets: list[ReleaseAsset] = field(default_factory=list)


@dataclass
class UpdateCheckResult:
    current_version: str
    latest_version: str
    has_update: bool
    release: ReleaseInfo | None = None
    asset: ReleaseAsset | None = None
    checksum_asset: ReleaseAsset | None = None
    platform_target: str = ""
    install_mode: str = ""
    target_path: Path | None = None
    can_auto_update: bool = False
    auto_update_reason: str = ""


def normalize_version(raw: str) -> str:
    text = (raw or "").strip()
    if text[:1].lower() == "v":
        text = text[1:].strip()
    return text


def parse_version(
    raw: str,
) -> tuple[tuple[int, ...], int, tuple[tuple[int, int | str], ...]]:
    norm = normalize_version(raw)
    if not norm:
        raise ValueError(f"无效版本号: {raw!r}")

    core_and_pre = norm.split("+", 1)[0]
    if "-" in core_and_pre:
        core_str, pre_str = core_and_pre.split("-", 1)
    else:
        core_str, pre_str = core_and_pre, ""

    if not core_str:
        raise ValueError(f"无效版本号: {raw!r}")

    core_parts_raw = core_str.split(".")
    nums: list[int] = []
    for part in core_parts_raw:
        if not re.fullmatch(r"\d+", part):
            raise ValueError(f"无效版本号段落: {raw!r}")
        nums.append(int(part))
    if not nums:
        raise ValueError(f"无效版本号: {raw!r}")

    while len(nums) > 1 and nums[-1] == 0:
        nums.pop()

    if not pre_str:
        return (tuple(nums), 1, ())

    pre_parts_raw = re.split(r"[.\-]", pre_str)
    if any(not p for p in pre_parts_raw):
        raise ValueError(f"无效预发布版本后缀: {raw!r}")

    pre_parts: list[tuple[int, int | str]] = []
    for part in pre_parts_raw:
        if part.isdigit():
            pre_parts.append((0, int(part)))
        else:
            pre_parts.append((1, part.lower()))
    return (tuple(nums), 0, tuple(pre_parts))


def is_newer_version(latest: str, current: str) -> bool:
    try:
        return parse_version(latest) > parse_version(current)
    except ValueError:
        return False


def format_bytes(size: int) -> str:
    n = float(max(0, int(size)))
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(n)} B"
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{int(size)} B"


def detect_platform_target(
    sys_platform: str | None = None,
    machine: str | None = None,
) -> str:
    plat = (sys_platform or sys.platform).lower()
    mach = (machine or platform.machine()).lower()

    if plat in ("win32", "cygwin") or plat.startswith("win"):
        if mach in ("amd64", "x86_64", "x64"):
            return "win64"
        return ""
    if plat == "darwin":
        if mach in ("arm64", "aarch64"):
            return "macos-arm64"
        if mach in ("x86_64", "amd64", "x64"):
            return "macos-x64"
        return ""
    if plat.startswith("linux"):
        if mach in ("x86_64", "amd64", "x64"):
            return "linux-x64"
        return ""
    return ""


def select_release_asset(
    assets: list[ReleaseAsset],
    platform_target: str,
) -> ReleaseAsset | None:
    target_l = (platform_target or "").strip().lower()
    if not target_l:
        return None

    for asset in assets:
        name_l = asset.name.lower()
        if name_l.startswith("sha256sums") or name_l.endswith((".sha256", ".sig", ".asc", ".txt")):
            continue
        if target_l == "win64" or target_l.startswith("macos-"):
            if not name_l.endswith(".zip"):
                continue
        elif target_l.startswith("linux-"):
            if not name_l.endswith((".tar.gz", ".tgz")):
                continue
        else:
            continue

        if target_l in name_l:
            return asset
    return None


def find_checksum_asset(assets: list[ReleaseAsset]) -> ReleaseAsset | None:
    for asset in assets:
        if asset.name.strip().lower() == "sha256sums.txt":
            return asset
    return None


def detect_install_mode(
    frozen: bool | None = None,
    executable: Path | None = None,
    app_root: Path | None = None,
    sys_platform: str | None = None,
) -> tuple[str, Path]:
    is_frozen = is_frozen_app() if frozen is None else bool(frozen)
    plat = (sys_platform or sys.platform).lower()

    if is_frozen:
        exe = Path(executable) if executable is not None else Path(sys.executable).resolve()
        if plat == "darwin":
            if (
                exe.parent.name == "MacOS"
                and len(exe.parents) >= 3
                and exe.parents[1].name == "Contents"
                and exe.parents[2].suffix == ".app"
            ):
                return ("frozen_macos_app", exe.parents[2])
            return ("frozen_other", exe.parent)
        if plat in ("win32", "cygwin") or plat.startswith("win"):
            return ("frozen_win", exe.parent)
        if plat.startswith("linux"):
            return ("frozen_linux", exe.parent)
        return ("frozen_other", exe.parent)

    root = Path(app_root) if app_root is not None else get_app_root()
    if (root / ".git").exists() and shutil.which("git"):
        return ("source_git", root)
    return ("source_archive", root)


def get_writable_check_dir(install_mode: str, target_path: Path) -> Path:
    if install_mode == "frozen_macos_app":
        return target_path.parent
    return target_path


def is_dir_writable(path: Path) -> bool:
    if not path.is_dir():
        return False
    probe_name = f".videodubber_write_test_{os.getpid()}_{threading.get_ident()}"
    probe = path / probe_name
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        cafile = certifi.where()
        if cafile and Path(cafile).is_file():
            return ssl.create_default_context(cafile=cafile)
    except Exception:
        pass
    return ssl.create_default_context()


def _build_opener(proxy: str = "") -> urllib.request.OpenerDirector:
    handlers: list[urllib.request.BaseHandler] = [
        urllib.request.HTTPSHandler(context=_build_ssl_context()),
    ]
    proxy_clean = (proxy or "").strip()
    if proxy_clean:
        handlers.append(
            urllib.request.ProxyHandler({"http": proxy_clean, "https": proxy_clean})
        )
    return urllib.request.build_opener(*handlers)


def _validate_https_url(url: str) -> None:
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"仅允许使用 HTTPS 安全链接，拒绝访问: {url!r}")


def parse_release_payload(data: dict[str, Any]) -> ReleaseInfo:
    tag_name = str(data.get("tag_name") or "").strip()
    version = normalize_version(tag_name)
    assets: list[ReleaseAsset] = []
    for raw_asset in data.get("assets") or []:
        if not isinstance(raw_asset, dict):
            continue
        name = str(raw_asset.get("name") or "").strip()
        dl_url = str(raw_asset.get("browser_download_url") or "").strip()
        size = int(raw_asset.get("size") or 0)
        digest = str(raw_asset.get("digest") or "").strip()
        if name and dl_url:
            assets.append(
                ReleaseAsset(
                    name=name,
                    download_url=dl_url,
                    size=size,
                    digest=digest,
                )
            )

    return ReleaseInfo(
        tag_name=tag_name,
        version=version,
        name=str(data.get("name") or tag_name).strip(),
        body=str(data.get("body") or "").strip(),
        html_url=str(data.get("html_url") or GITHUB_RELEASES_URL).strip(),
        published_at=str(data.get("published_at") or "").strip(),
        prerelease=bool(data.get("prerelease", False)),
        draft=bool(data.get("draft", False)),
        assets=assets,
    )


def _evaluate_auto_update_capability(
    install_mode: str,
    platform_target: str,
    asset: ReleaseAsset | None,
) -> tuple[bool, str]:
    if install_mode == "source_git":
        return (True, "将通过 git pull --ff-only 更新源码并重启")
    if install_mode == "source_archive":
        return (False, "当前为源码压缩包运行（非 Git 仓库），请前往发布页手动下载更新")
    if install_mode in ("frozen_win", "frozen_macos_app", "frozen_linux"):
        if asset is not None:
            return (True, f"将自动下载 {asset.name} 校验并替换更新")
        return (
            False,
            f"未找到适配当前平台 ({platform_target or '未知'}) 的安装包，请前往发布页手动下载",
        )
    return (False, "当前运行环境不支持应用内自动更新，请前往发布页手动下载")


def check_for_updates(
    current_version: str | None = None,
    *,
    proxy: str = "",
    timeout: int = 12,
    repo: str = GITHUB_REPO,
    platform_target: str | None = None,
    install_mode: str | None = None,
    target_path: Path | None = None,
) -> UpdateCheckResult:
    cur_ver = normalize_version(current_version or __version__)
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    _validate_https_url(api_url)

    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"VideoDubberZH/{cur_ver}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method="GET",
    )
    opener = _build_opener(proxy)

    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429):
            raise RuntimeError("GitHub API 请求频率受限（HTTP 403/429），请稍后再试或配置代理。") from exc
        if exc.code == 404:
            raise RuntimeError("仓库暂未发布任何 Release 版本。") from exc
        raise RuntimeError(f"检查更新失败（GitHub HTTP {exc.code}）。") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise RuntimeError("连接 GitHub 检查更新超时，请检查网络或代理设置。") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接 GitHub 检查更新：{exc.reason}") from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("GitHub 更新响应解析失败，返回内容不是有效的 JSON。") from exc

    if not isinstance(payload, dict):
        raise RuntimeError("GitHub 更新响应格式异常。")

    release = parse_release_payload(payload)
    if not release.version:
        raise RuntimeError("未从 Release 信息中获取到有效版本号。")

    detected_target = detect_platform_target() if platform_target is None else platform_target
    if install_mode is None or target_path is None:
        det_mode, det_path = detect_install_mode()
        eff_mode = det_mode if install_mode is None else install_mode
        eff_path = det_path if target_path is None else target_path
    else:
        eff_mode = install_mode
        eff_path = target_path

    asset = select_release_asset(release.assets, detected_target)
    checksum_asset = find_checksum_asset(release.assets)
    has_update = is_newer_version(release.version, cur_ver)
    can_auto, reason = _evaluate_auto_update_capability(eff_mode, detected_target, asset)

    return UpdateCheckResult(
        current_version=cur_ver,
        latest_version=release.version,
        has_update=has_update,
        release=release,
        asset=asset,
        checksum_asset=checksum_asset,
        platform_target=detected_target,
        install_mode=eff_mode,
        target_path=eff_path,
        can_auto_update=can_auto,
        auto_update_reason=reason,
    )


def parse_sha256sums(text: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", stripped)
        if m:
            digest = m.group(1).lower()
            fname = Path(m.group(2).strip()).name
            if fname:
                mapping[fname] = digest
    return mapping


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def download_file(
    url: str,
    dest: Path,
    *,
    proxy: str = "",
    timeout: int = 30,
    expected_size: int = 0,
    progress_cb: ProgressCb | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    _validate_https_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    if part_path.exists():
        part_path.unlink(missing_ok=True)

    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"VideoDubberZH/{normalize_version(__version__)}"},
        method="GET",
    )
    opener = _build_opener(proxy)
    downloaded = 0
    total = int(expected_size or 0)
    last_cb_ts = 0.0

    try:
        with opener.open(req, timeout=timeout) as resp:
            if total <= 0:
                cl = resp.headers.get("Content-Length")
                if cl and str(cl).isdigit():
                    total = int(cl)
            with part_path.open("wb") as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("更新下载已取消")
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if progress_cb is not None and (now - last_cb_ts >= 0.1):
                        last_cb_ts = now
                        msg = (
                            f"正在下载更新包 ({format_bytes(downloaded)} / {format_bytes(total)})"
                            if total > 0
                            else f"正在下载更新包 ({format_bytes(downloaded)})"
                        )
                        progress_cb(downloaded, total, msg)
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("更新下载已取消")
        if progress_cb is not None:
            final_total = total if total > 0 else downloaded
            progress_cb(downloaded, final_total, f"下载完成 ({format_bytes(downloaded)})")
        os.replace(part_path, dest)
        return dest
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def fetch_expected_sha256(
    checksum_asset: ReleaseAsset,
    asset_name: str,
    *,
    proxy: str = "",
    timeout: int = 12,
) -> str | None:
    _validate_https_url(checksum_asset.download_url)
    req = urllib.request.Request(
        checksum_asset.download_url,
        headers={"User-Agent": f"VideoDubberZH/{normalize_version(__version__)}"},
        method="GET",
    )
    opener = _build_opener(proxy)
    with opener.open(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    sums = parse_sha256sums(text)
    return sums.get(asset_name) or sums.get(Path(asset_name).name)


def verify_downloaded_archive(
    archive_path: Path,
    asset: ReleaseAsset,
    expected_sha256: str | None = None,
) -> str:
    if not archive_path.is_file():
        raise RuntimeError(f"下载文件不存在: {archive_path}")

    actual_size = archive_path.stat().st_size
    if asset.size > 0 and actual_size != asset.size:
        raise RuntimeError(
            f"安装包大小校验失败：预期 {asset.size} 字节，实际 {actual_size} 字节。"
        )

    sha_from_sums = (expected_sha256 or "").strip().lower()
    sha_from_asset = ""
    if asset.digest.lower().startswith("sha256:"):
        sha_from_asset = asset.digest.split(":", 1)[1].strip().lower()

    if sha_from_sums and sha_from_asset and sha_from_sums != sha_from_asset:
        raise RuntimeError(
            "校验信息冲突：SHA256SUMS.txt 与 Release API 的文件摘要不一致，已中止更新。"
        )

    target_sha = sha_from_sums or sha_from_asset
    if target_sha:
        actual_sha = compute_file_sha256(archive_path)
        if actual_sha != target_sha:
            raise RuntimeError(
                f"安装包 SHA-256 校验失败：预期 {target_sha[:12]}...，实际 {actual_sha[:12]}...。"
            )
        return "sha256"
    return "size_only"


def _is_within_dir(base_dir: Path, target: Path) -> bool:
    try:
        target.relative_to(base_dir)
        return True
    except ValueError:
        return False


def _validate_zip_archive(zf: zipfile.ZipFile, extract_root: Path) -> None:
    for info in zf.infolist():
        raw_name = info.filename.replace("\\", "/")
        if not raw_name or raw_name.startswith("/"):
            raise RuntimeError(f"压缩包包含非法绝对路径: {info.filename}")
        pure = PurePosixPath(raw_name)
        if ".." in pure.parts or (pure.parts and ":" in pure.parts[0]):
            raise RuntimeError(f"压缩包包含不安全路径穿越: {info.filename}")
        target = (extract_root / pure.as_posix()).resolve()
        if not _is_within_dir(extract_root, target):
            raise RuntimeError(f"压缩包路径越界: {info.filename}")

        mode = (info.external_attr >> 16) & 0o170000
        if mode == stat.S_IFLNK:
            link_target = zf.read(info).decode("utf-8", errors="replace").strip()
            if not link_target or link_target.startswith("/") or "\\" in link_target:
                raise RuntimeError(f"压缩包包含不安全符号链接: {info.filename} -> {link_target}")
            resolved_link = (target.parent / link_target).resolve()
            if not _is_within_dir(extract_root, resolved_link):
                raise RuntimeError(f"压缩包符号链接越界: {info.filename} -> {link_target}")


def _validate_tar_archive(tf: tarfile.TarFile, extract_root: Path) -> None:
    for member in tf.getmembers():
        if member.isdev() or member.isfifo() or member.isblk() or member.ischr():
            raise RuntimeError(f"压缩包包含不支持的特殊文件节点: {member.name}")
        raw_name = member.name.replace("\\", "/")
        if not raw_name or raw_name.startswith("/"):
            raise RuntimeError(f"压缩包包含非法绝对路径: {member.name}")
        pure = PurePosixPath(raw_name)
        if ".." in pure.parts or (pure.parts and ":" in pure.parts[0]):
            raise RuntimeError(f"压缩包包含不安全路径穿越: {member.name}")
        target = (extract_root / pure.as_posix()).resolve()
        if not _is_within_dir(extract_root, target):
            raise RuntimeError(f"压缩包路径越界: {member.name}")

        if member.issym():
            link = member.linkname
            if not link or link.startswith("/"):
                raise RuntimeError(f"压缩包包含不安全符号链接: {member.name} -> {link}")
            resolved_link = (target.parent / link).resolve()
            if not _is_within_dir(extract_root, resolved_link):
                raise RuntimeError(f"压缩包符号链接越界: {member.name} -> {link}")
        elif member.islnk():
            link = member.linkname
            if not link or link.startswith("/"):
                raise RuntimeError(f"压缩包包含不安全硬链接: {member.name} -> {link}")
            resolved_link = (extract_root / link).resolve()
            if not _is_within_dir(extract_root, resolved_link):
                raise RuntimeError(f"压缩包硬链接越界: {member.name} -> {link}")


def _locate_extracted_payload(extract_root: Path, install_mode: str) -> Path:
    if install_mode == "frozen_macos_app":
        direct_app = extract_root / "VideoDubberZH.app"
        if direct_app.is_dir():
            return direct_app
        candidates: list[Path] = []
        for entry in sorted(extract_root.iterdir()):
            if entry.name == "__MACOSX":
                continue
            if entry.is_dir() and entry.suffix == ".app":
                candidates.append(entry)
            elif entry.is_dir():
                for sub in sorted(entry.iterdir()):
                    if sub.name != "__MACOSX" and sub.is_dir() and sub.suffix == ".app":
                        candidates.append(sub)
        if candidates:
            return candidates[0]
        raise RuntimeError("解压后的更新包中未找到 VideoDubberZH.app。")

    if install_mode == "frozen_win":
        if (extract_root / "VideoDubberZH.exe").is_file():
            return extract_root
        for entry in sorted(extract_root.iterdir()):
            if entry.name != "__MACOSX" and entry.is_dir() and (entry / "VideoDubberZH.exe").is_file():
                return entry
        raise RuntimeError("解压后的更新包中未找到 VideoDubberZH.exe。")

    if install_mode == "frozen_linux":
        if (extract_root / "VideoDubberZH").is_file():
            return extract_root
        for entry in sorted(extract_root.iterdir()):
            if entry.name != "__MACOSX" and entry.is_dir() and (entry / "VideoDubberZH").is_file():
                return entry
        raise RuntimeError("解压后的更新包中未找到 VideoDubberZH 可执行文件。")

    raise RuntimeError(f"不支持的独立更新模式: {install_mode}")


def extract_update_archive(
    archive_path: Path,
    extract_dir: Path,
    install_mode: str,
    *,
    sys_platform: str | None = None,
) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    extract_root = extract_dir.resolve()
    name_l = archive_path.name.lower()
    plat = (sys_platform or sys.platform).lower()

    if name_l.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            _validate_zip_archive(zf, extract_root)
            if plat == "darwin" and shutil.which("ditto"):
                res = subprocess.run(
                    ["ditto", "-x", "-k", str(archive_path), str(extract_root)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if res.returncode != 0:
                    raise RuntimeError(f"使用 ditto 解压更新包失败: {res.stderr.strip()}")
            else:
                for info in zf.infolist():
                    zf.extract(info, extract_root)
                    if os.name != "nt" and not info.is_dir():
                        unix_mode = (info.external_attr >> 16) & 0o777
                        if unix_mode:
                            out_path = extract_root / info.filename
                            if out_path.exists() and not out_path.is_symlink():
                                try:
                                    os.chmod(out_path, unix_mode)
                                except OSError:
                                    pass
    elif name_l.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            _validate_tar_archive(tf, extract_root)
            if hasattr(tarfile, "tar_filter"):
                tf.extractall(extract_root, filter="tar")
            else:
                tf.extractall(extract_root)
    else:
        raise RuntimeError(f"不支持的更新包格式: {archive_path.name}")

    return _locate_extracted_payload(extract_root, install_mode)


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def build_windows_update_script(
    parent_pid: int,
    target_dir: Path,
    payload_dir: Path,
    stage_dir: Path,
    log_path: Path,
    *,
    relaunch: bool = True,
) -> str:
    preserved_ps = ", ".join(_ps_quote(x) for x in PRESERVED_USER_ENTRIES)
    relaunch_block = (
        "    $ExePath = Join-Path $TargetDir 'VideoDubberZH.exe'\n"
        "    if (Test-Path -LiteralPath $ExePath) {\n"
        "        Start-Process -FilePath $ExePath -WorkingDirectory $TargetDir\n"
        "    }\n"
        if relaunch
        else "    Write-Log 'Relaunch disabled.'\n"
    )
    return f"""$ErrorActionPreference = 'Stop'
$ParentPid = {int(parent_pid)}
$TargetDir = {_ps_quote(str(target_dir))}
$PayloadDir = {_ps_quote(str(payload_dir))}
$StageDir = {_ps_quote(str(stage_dir))}
$LogPath = {_ps_quote(str(log_path))}
$BackupDir = Join-Path $TargetDir '_update_backup'
$Preserved = @({preserved_ps})

function Write-Log([string]$Msg) {{
    $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Add-Content -LiteralPath $LogPath -Value "[$ts] $Msg" -Encoding UTF8
}}

Write-Log "Starting Windows update helper (PID=$ParentPid)"
if ($ParentPid -gt 0) {{
    for ($i = 0; $i -lt 60; $i++) {{
        $proc = Get-Process -Id $ParentPid -ErrorAction SilentlyContinue
        if (-not $proc) {{ break }}
        Start-Sleep -Milliseconds 500
    }}
}}
Start-Sleep -Seconds 1

if (Test-Path -LiteralPath $BackupDir) {{
    Remove-Item -LiteralPath $BackupDir -Recurse -Force -ErrorAction SilentlyContinue
}}
New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null

$MovedToBackup = $false
try {{
    $existingItems = Get-ChildItem -LiteralPath $TargetDir -Force
    foreach ($item in $existingItems) {{
        if ($item.Name -eq '_update_backup' -or $Preserved -contains $item.Name) {{
            continue
        }}
        $destBackup = Join-Path $BackupDir $item.Name
        $moved = $false
        for ($retry = 0; $retry -lt 5; $retry++) {{
            try {{
                Move-Item -LiteralPath $item.FullName -Destination $destBackup -Force
                $moved = $true
                break
            }} catch {{
                Start-Sleep -Seconds 1
            }}
        }}
        if (-not $moved) {{
            throw "Failed to move existing item to backup: $($item.Name)"
        }}
    }}
    $MovedToBackup = $true

    $payloadItems = Get-ChildItem -LiteralPath $PayloadDir -Force
    foreach ($pItem in $payloadItems) {{
        $destTarget = Join-Path $TargetDir $pItem.Name
        if (($Preserved -contains $pItem.Name) -and (Test-Path -LiteralPath $destTarget)) {{
            continue
        }}
        Copy-Item -LiteralPath $pItem.FullName -Destination $destTarget -Recurse -Force
    }}

    Write-Log 'Update payload applied successfully.'
    Remove-Item -LiteralPath $BackupDir -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $StageDir -Recurse -Force -ErrorAction SilentlyContinue
{relaunch_block}}} catch {{
    Write-Log "Update failed: $_"
    if ($MovedToBackup) {{
        try {{
            $currentItems = Get-ChildItem -LiteralPath $TargetDir -Force
            foreach ($cur in $currentItems) {{
                if ($cur.Name -eq '_update_backup' -or $Preserved -contains $cur.Name) {{
                    continue
                }}
                Remove-Item -LiteralPath $cur.FullName -Recurse -Force -ErrorAction SilentlyContinue
            }}
            $backupItems = Get-ChildItem -LiteralPath $BackupDir -Force
            foreach ($bk in $backupItems) {{
                Move-Item -LiteralPath $bk.FullName -Destination (Join-Path $TargetDir $bk.Name) -Force
            }}
            Remove-Item -LiteralPath $BackupDir -Recurse -Force -ErrorAction SilentlyContinue
            Write-Log 'Rollback completed.'
        }} catch {{
            Write-Log "Rollback failed: $_"
        }}
    }}
    exit 1
}}
"""


def build_macos_app_update_script(
    parent_pid: int,
    target_app: Path,
    payload_app: Path,
    stage_dir: Path,
    log_path: Path,
    *,
    relaunch: bool = True,
) -> str:
    preserved_bash = " ".join(shlex.quote(x) for x in PRESERVED_USER_ENTRIES)
    relaunch_cmd = 'open -n "$TARGET_APP" >/dev/null 2>&1 &' if relaunch else 'echo "Relaunch disabled."'
    return f"""#!/usr/bin/env bash
set -u

PARENT_PID={int(parent_pid)}
TARGET_APP={shlex.quote(str(target_app))}
PAYLOAD_APP={shlex.quote(str(payload_app))}
STAGE_DIR={shlex.quote(str(stage_dir))}
LOG_PATH={shlex.quote(str(log_path))}
APP_BACKUP="${{TARGET_APP}}.update_backup"
PRESERVED_ITEMS=({preserved_bash})

exec >> "$LOG_PATH" 2>&1
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting macOS .app update helper (PID=$PARENT_PID)"

if [ "$PARENT_PID" -gt 0 ] 2>/dev/null; then
  for _ in $(seq 1 60); do
    if ! kill -0 "$PARENT_PID" 2>/dev/null; then
      break
    fi
    sleep 0.5
  done
fi
sleep 1

rm -rf "$APP_BACKUP"
if ! mv "$TARGET_APP" "$APP_BACKUP"; then
  echo "Failed to move existing app bundle to backup."
  exit 1
fi

apply_ok=0
if command -v ditto >/dev/null 2>&1; then
  if ditto "$PAYLOAD_APP" "$TARGET_APP"; then
    apply_ok=1
  fi
else
  if cp -a "$PAYLOAD_APP" "$TARGET_APP"; then
    apply_ok=1
  fi
fi

if [ "$apply_ok" -ne 1 ]; then
  echo "Failed to install new app bundle; rolling back."
  rm -rf "$TARGET_APP"
  mv "$APP_BACKUP" "$TARGET_APP" || true
  exit 1
fi

mkdir -p "$TARGET_APP/Contents/MacOS"
for item in "${{PRESERVED_ITEMS[@]}}"; do
  src="$APP_BACKUP/Contents/MacOS/$item"
  dst="$TARGET_APP/Contents/MacOS/$item"
  if [ -e "$src" ] || [ -L "$src" ]; then
    rm -rf "$dst"
    mv "$src" "$dst"
  fi
done

rm -rf "$APP_BACKUP" "$STAGE_DIR" || true
echo "macOS .app update applied successfully."
{relaunch_cmd}
"""


def build_linux_update_script(
    parent_pid: int,
    target_dir: Path,
    payload_dir: Path,
    stage_dir: Path,
    log_path: Path,
    *,
    relaunch: bool = True,
) -> str:
    preserved_bash = " ".join(shlex.quote(x) for x in PRESERVED_USER_ENTRIES)
    relaunch_cmd = (
        'nohup "$TARGET_DIR/VideoDubberZH" >/dev/null 2>&1 &'
        if relaunch
        else 'echo "Relaunch disabled."'
    )
    return f"""#!/usr/bin/env bash
set -u

PARENT_PID={int(parent_pid)}
TARGET_DIR={shlex.quote(str(target_dir))}
PAYLOAD_DIR={shlex.quote(str(payload_dir))}
STAGE_DIR={shlex.quote(str(stage_dir))}
LOG_PATH={shlex.quote(str(log_path))}
BACKUP_DIR="$TARGET_DIR/_update_backup"
PRESERVED_ITEMS=({preserved_bash})

exec >> "$LOG_PATH" 2>&1
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting Linux update helper (PID=$PARENT_PID)"

is_preserved() {{
  local name="$1"
  for p in "${{PRESERVED_ITEMS[@]}}"; do
    if [ "$name" = "$p" ]; then
      return 0
    fi
  done
  return 1
}}

rollback() {{
  echo "Rolling back Linux update..."
  shopt -s dotglob nullglob
  for cur in "$TARGET_DIR"/*; do
    local base
    base=$(basename "$cur")
    if [ "$base" = "_update_backup" ] || is_preserved "$base"; then
      continue
    fi
    rm -rf "$cur" || true
  done
  for bk in "$BACKUP_DIR"/*; do
    local base
    base=$(basename "$bk")
    mv "$bk" "$TARGET_DIR/$base" || true
  done
  rm -rf "$BACKUP_DIR" || true
}}

if [ "$PARENT_PID" -gt 0 ] 2>/dev/null; then
  for _ in $(seq 1 60); do
    if ! kill -0 "$PARENT_PID" 2>/dev/null; then
      break
    fi
    sleep 0.5
  done
fi
sleep 1

rm -rf "$BACKUP_DIR"
mkdir -p "$BACKUP_DIR"

shopt -s dotglob nullglob
for item in "$TARGET_DIR"/*; do
  base=$(basename "$item")
  if [ "$base" = "_update_backup" ] || is_preserved "$base"; then
    continue
  fi
  if ! mv "$item" "$BACKUP_DIR/$base"; then
    echo "Failed to move $base to backup."
    rollback
    exit 1
  fi
done

for pitem in "$PAYLOAD_DIR"/*; do
  base=$(basename "$pitem")
  dst="$TARGET_DIR/$base"
  if is_preserved "$base" && {{ [ -e "$dst" ] || [ -L "$dst" ]; }}; then
    continue
  fi
  if ! cp -a "$pitem" "$dst"; then
    echo "Failed to copy $base into target dir."
    rollback
    exit 1
  fi
done

chmod +x "$TARGET_DIR/VideoDubberZH" || true
rm -rf "$BACKUP_DIR" "$STAGE_DIR" || true
echo "Linux update applied successfully."
{relaunch_cmd}
"""


def launch_frozen_update_helper(
    install_mode: str,
    target_path: Path,
    payload_path: Path,
    stage_dir: Path,
    *,
    parent_pid: int | None = None,
    relaunch: bool = True,
) -> tuple[Path, Path]:
    pid = os.getpid() if parent_pid is None else int(parent_pid)
    log_path = Path(tempfile.gettempdir()) / f"videodubber_update_{pid}.log"

    if install_mode == "frozen_win":
        script_path = stage_dir / "apply_update.ps1"
        script_text = build_windows_update_script(
            pid, target_path, payload_path, stage_dir, log_path, relaunch=relaunch
        )
        script_path.write_text(script_text, encoding="utf-8-sig")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
            subprocess, "DETACHED_PROCESS", 0x00000008
        )
        subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
            close_fds=True,
        )
        return (script_path, log_path)

    if install_mode == "frozen_macos_app":
        script_path = stage_dir / "apply_update.sh"
        script_text = build_macos_app_update_script(
            pid, target_path, payload_path, stage_dir, log_path, relaunch=relaunch
        )
    elif install_mode == "frozen_linux":
        script_path = stage_dir / "apply_update.sh"
        script_text = build_linux_update_script(
            pid, target_path, payload_path, stage_dir, log_path, relaunch=relaunch
        )
    else:
        raise RuntimeError(f"当前运行模式不支持自动启动更新脚本: {install_mode}")

    script_path.write_text(script_text, encoding="utf-8")
    os.chmod(script_path, 0o755)
    subprocess.Popen(
        ["/bin/bash", str(script_path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    return (script_path, log_path)


def download_and_prepare_frozen_update(
    result: UpdateCheckResult,
    *,
    proxy: str = "",
    progress_cb: ProgressCb | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, Path]:
    if not result.can_auto_update or result.asset is None or result.target_path is None:
        raise RuntimeError(result.auto_update_reason or "当前环境不支持自动下载更新。")

    writable_dir = get_writable_check_dir(result.install_mode, result.target_path)
    if not is_dir_writable(writable_dir):
        raise RuntimeError(
            f"目标目录没有写入权限：{writable_dir}\n请以管理员权限运行或将程序移至可写目录后再试。"
        )

    stage_dir = Path(tempfile.mkdtemp(prefix="videodubber_update_"))
    try:
        archive_path = stage_dir / result.asset.name
        download_file(
            result.asset.download_url,
            archive_path,
            proxy=proxy,
            expected_size=result.asset.size,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

        expected_sha: str | None = None
        if result.checksum_asset is not None:
            if progress_cb is not None:
                progress_cb(0, 0, "正在获取并校验 SHA-256 摘要...")
            try:
                expected_sha = fetch_expected_sha256(
                    result.checksum_asset,
                    result.asset.name,
                    proxy=proxy,
                )
            except Exception as exc:
                raise RuntimeError(f"下载校验文件失败，已中止更新: {exc}") from exc

        if progress_cb is not None:
            progress_cb(0, 0, "正在校验安装包完整性...")
        verify_downloaded_archive(archive_path, result.asset, expected_sha256=expected_sha)

        if progress_cb is not None:
            progress_cb(0, 0, "正在解压更新包...")
        extract_dir = stage_dir / "extracted"
        payload_path = extract_update_archive(archive_path, extract_dir, result.install_mode)
        return (stage_dir, payload_path)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def apply_source_git_update(
    app_root: Path,
    *,
    proxy: str = "",
    progress_cb: ProgressCb | None = None,
) -> tuple[bool, str, bool]:
    env = os.environ.copy()
    proxy_clean = (proxy or "").strip()
    if proxy_clean:
        env["HTTP_PROXY"] = proxy_clean
        env["HTTPS_PROXY"] = proxy_clean

    no_win = subprocess_no_window_kwargs()

    if progress_cb is not None:
        progress_cb(0, 0, "正在检查本地 Git 工作区状态...")
    status_res = subprocess.run(
        ["git", "-C", str(app_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        env=env,
        **no_win,
    )
    if status_res.returncode != 0:
        return (
            False,
            f"检查 Git 状态失败：\n{(status_res.stderr or status_res.stdout).strip()}",
            False,
        )
    if status_res.stdout.strip():
        return (
            False,
            "检测到本地有未提交的代码修改，为避免覆盖您的改动，已取消自动更新。请先提交或暂存修改后重试。",
            False,
        )

    branch_res = subprocess.run(
        ["git", "-C", str(app_root), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        env=env,
        **no_win,
    )
    if branch_res.returncode != 0 or branch_res.stdout.strip() == "HEAD":
        return (
            False,
            "当前处于游离 HEAD 状态，请先切换到分支或手动检出目标版本标签。",
            False,
        )

    req_file = app_root / "requirements.txt"
    old_req_sha = compute_file_sha256(req_file) if req_file.is_file() else ""

    if progress_cb is not None:
        progress_cb(0, 0, "正在从远程仓库拉取版本信息...")
    fetch_res = subprocess.run(
        ["git", "-C", str(app_root), "fetch", "--tags", "origin"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=env,
        **no_win,
    )
    if fetch_res.returncode != 0:
        return (
            False,
            f"拉取远程仓库更新失败：\n{(fetch_res.stderr or fetch_res.stdout).strip()}",
            False,
        )

    if progress_cb is not None:
        progress_cb(0, 0, "正在快进合并最新代码 (git pull --ff-only)...")
    pull_res = subprocess.run(
        ["git", "-C", str(app_root), "pull", "--ff-only"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=env,
        **no_win,
    )
    if pull_res.returncode != 0:
        err_txt = (pull_res.stderr or pull_res.stdout).strip()
        return (
            False,
            f"无法快进合并更新（可能存在本地分叉提交或网络问题）：\n{err_txt}",
            False,
        )

    new_req_sha = compute_file_sha256(req_file) if req_file.is_file() else ""
    deps_changed = old_req_sha != new_req_sha
    return (True, "源码已更新至最新版本！", deps_changed)
