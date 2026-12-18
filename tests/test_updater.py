from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import tkinter as tk
import unittest
import urllib.error
import zipfile
from pathlib import Path
from tkinter import ttk
from unittest.mock import MagicMock, patch

import main as cli_main
from app import __version__
from app.config import AppConfigManager
from app.core.updater import (
    ReleaseAsset,
    ReleaseInfo,
    UpdateCheckResult,
    apply_source_git_update,
    build_linux_update_script,
    build_macos_app_update_script,
    build_windows_update_script,
    check_for_updates,
    compute_file_sha256,
    detect_install_mode,
    detect_platform_target,
    extract_update_archive,
    get_writable_check_dir,
    is_newer_version,
    parse_sha256sums,
    parse_version,
    select_release_asset,
    verify_downloaded_archive,
)
from app.gui.app_window import VideoDubberApp
from app.gui.tab_settings import SettingsTab


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class TestUpdaterVersionAndPlatform(unittest.TestCase):
    def test_version_parsing_and_comparison(self) -> None:
        self.assertEqual(parse_version("v1.1"), parse_version("1.1.0"))
        self.assertEqual(parse_version("V1.2.3+build.45"), parse_version("1.2.3"))
        self.assertTrue(is_newer_version("v1.2.0", "1.1.0"))
        self.assertTrue(is_newer_version("1.1.0", "1.1.0-beta.1"))
        self.assertTrue(is_newer_version("1.1.0-beta.2", "1.1.0-beta.1"))
        self.assertTrue(is_newer_version("1.1.0-rc.1", "1.1.0-beta.9"))
        self.assertFalse(is_newer_version("1.1.0", "v1.1"))
        self.assertFalse(is_newer_version("1.0.5", "1.1.0"))
        self.assertFalse(is_newer_version("invalid-ver", "1.1.0"))
        with self.assertRaises(ValueError):
            parse_version("")
        with self.assertRaises(ValueError):
            parse_version("1.a.0")

    def test_platform_target_and_asset_selection(self) -> None:
        self.assertEqual(detect_platform_target("win32", "AMD64"), "win64")
        self.assertEqual(detect_platform_target("darwin", "arm64"), "macos-arm64")
        self.assertEqual(detect_platform_target("darwin", "x86_64"), "macos-x64")
        self.assertEqual(detect_platform_target("linux", "x86_64"), "linux-x64")
        self.assertEqual(detect_platform_target("win32", "x86"), "")

        assets = [
            ReleaseAsset("SHA256SUMS.txt", "https://example.com/SHA256SUMS.txt", 128),
            ReleaseAsset("VideoDubberZH-v1.2.0-win64.zip", "https://example.com/win.zip", 1000),
            ReleaseAsset("VideoDubberZH-v1.2.0-macos-arm64.zip", "https://example.com/mac.zip", 1000),
            ReleaseAsset("VideoDubberZH-v1.2.0-linux-x64.tar.gz", "https://example.com/linux.tar.gz", 1000),
            ReleaseAsset("VideoDubberZH-v1.2.0-macos-arm64.zip.sha256", "https://example.com/mac.sha256", 64),
        ]
        self.assertEqual(select_release_asset(assets, "win64").name, "VideoDubberZH-v1.2.0-win64.zip")
        self.assertEqual(select_release_asset(assets, "macos-arm64").name, "VideoDubberZH-v1.2.0-macos-arm64.zip")
        self.assertIsNone(select_release_asset(assets, "macos-x64"))
        self.assertEqual(select_release_asset(assets, "linux-x64").name, "VideoDubberZH-v1.2.0-linux-x64.tar.gz")

    def test_install_mode_and_writable_dir(self) -> None:
        m_win, p_win = detect_install_mode(
            frozen=True,
            executable=Path("/opt/VideoDubberZH/VideoDubberZH.exe"),
            sys_platform="win32",
        )
        self.assertEqual(m_win, "frozen_win")
        self.assertEqual(get_writable_check_dir(m_win, p_win), p_win)

        m_mac, p_mac = detect_install_mode(
            frozen=True,
            executable=Path("/Applications/VideoDubberZH.app/Contents/MacOS/VideoDubberZH"),
            sys_platform="darwin",
        )
        self.assertEqual(m_mac, "frozen_macos_app")
        self.assertEqual(p_mac, Path("/Applications/VideoDubberZH.app"))
        self.assertEqual(get_writable_check_dir(m_mac, p_mac), Path("/Applications"))

        m_lin, p_lin = detect_install_mode(
            frozen=True,
            executable=Path("/opt/videodubber/VideoDubberZH"),
            sys_platform="linux",
        )
        self.assertEqual(m_lin, "frozen_linux")
        self.assertEqual(get_writable_check_dir(m_lin, p_lin), p_lin)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m_arch, _ = detect_install_mode(frozen=False, app_root=root)
            self.assertEqual(m_arch, "source_archive")

            (root / ".git").mkdir()
            with patch("app.core.updater.shutil.which", return_value="/usr/bin/git"):
                m_git, p_git = detect_install_mode(frozen=False, app_root=root)
                self.assertEqual(m_git, "source_git")
                self.assertEqual(p_git, root)


class TestUpdaterIntegrityAndExtraction(unittest.TestCase):
    def test_sha256_verification_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "pkg.zip"
            data = b"dummy-release-archive-bytes"
            f.write_bytes(data)
            actual_sha = hashlib.sha256(data).hexdigest()
            self.assertEqual(compute_file_sha256(f), actual_sha)

            sums = parse_sha256sums(f"{actual_sha}  pkg.zip\n{actual_sha} *other.tar.gz\n")
            self.assertEqual(sums["pkg.zip"], actual_sha)
            self.assertEqual(sums["other.tar.gz"], actual_sha)

            asset_ok = ReleaseAsset("pkg.zip", "https://example.com/pkg.zip", len(data), f"sha256:{actual_sha}")
            self.assertEqual(verify_downloaded_archive(f, asset_ok, expected_sha256=actual_sha), "sha256")

            asset_no_digest = ReleaseAsset("pkg.zip", "https://example.com/pkg.zip", len(data), "")
            self.assertEqual(verify_downloaded_archive(f, asset_no_digest, expected_sha256=None), "size_only")

            asset_bad_size = ReleaseAsset("pkg.zip", "https://example.com/pkg.zip", len(data) + 10, "")
            with self.assertRaises(RuntimeError):
                verify_downloaded_archive(f, asset_bad_size)

            with self.assertRaises(RuntimeError):
                verify_downloaded_archive(f, asset_ok, expected_sha256="0" * 64)

            with self.assertRaises(RuntimeError):
                verify_downloaded_archive(f, asset_no_digest, expected_sha256="0" * 64)

    def test_extract_archives_and_reject_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)

            # 1. Windows flat zip
            win_zip = base / "win.zip"
            with zipfile.ZipFile(win_zip, "w") as zf:
                zf.writestr("VideoDubberZH.exe", "exe-bin")
                zf.writestr("_internal/app.py", "print(1)")
            win_payload = extract_update_archive(win_zip, base / "out_win", "frozen_win", sys_platform="linux")
            self.assertEqual(win_payload, (base / "out_win").resolve())
            self.assertTrue((win_payload / "VideoDubberZH.exe").is_file())

            # 2. Linux wrapped tar.gz
            lin_tgz = base / "linux.tar.gz"
            with tarfile.open(lin_tgz, "w:gz") as tf:
                payload = b"elf-bin"
                ti = tarfile.TarInfo("VideoDubberZH/VideoDubberZH")
                ti.size = len(payload)
                ti.mode = 0o755
                tf.addfile(ti, io.BytesIO(payload))
            lin_payload = extract_update_archive(lin_tgz, base / "out_lin", "frozen_linux", sys_platform="linux")
            self.assertEqual(lin_payload, (base / "out_lin" / "VideoDubberZH").resolve())
            self.assertTrue((lin_payload / "VideoDubberZH").is_file())

            # 3. macOS .app zip
            mac_zip = base / "mac.zip"
            with zipfile.ZipFile(mac_zip, "w") as zf:
                zf.writestr("VideoDubberZH.app/Contents/MacOS/VideoDubberZH", "macho-bin")
                zf.writestr("VideoDubberZH.app/Contents/Info.plist", "<plist/>")
            mac_payload = extract_update_archive(mac_zip, base / "out_mac", "frozen_macos_app")
            self.assertEqual(mac_payload.name, "VideoDubberZH.app")
            self.assertTrue((mac_payload / "Contents" / "MacOS" / "VideoDubberZH").is_file())

            # 4. Zip Slip rejection
            evil_zip = base / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../../outside.txt", "evil")
            with self.assertRaises(RuntimeError):
                extract_update_archive(evil_zip, base / "out_evil_zip", "frozen_win", sys_platform="linux")

            # 5. Tar Slip & escaping symlink rejection
            evil_tar = base / "evil_tar.tar.gz"
            with tarfile.open(evil_tar, "w:gz") as tf:
                ti = tarfile.TarInfo("link_out")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "../../etc/passwd"
                tf.addfile(ti)
            with self.assertRaises(RuntimeError):
                extract_update_archive(evil_tar, base / "out_evil_tar", "frozen_linux")


class TestUpdaterNetworkAndScripts(unittest.TestCase):
    def test_check_for_updates_mocked_http(self) -> None:
        release_json = json.dumps(
            {
                "tag_name": "v1.2.0",
                "name": "VideoDubberZH v1.2.0",
                "body": "- 新增自动更新功能",
                "html_url": "https://github.com/CYDXDianXian/VideoDubberZH/releases/tag/v1.2.0",
                "published_at": "2026-12-20T10:00:00Z",
                "prerelease": False,
                "draft": False,
                "assets": [
                    {
                        "name": "VideoDubberZH-v1.2.0-win64.zip",
                        "browser_download_url": "https://github.com/CYDXDianXian/VideoDubberZH/releases/download/v1.2.0/VideoDubberZH-v1.2.0-win64.zip",
                        "size": 123456,
                        "digest": "sha256:" + ("a" * 64),
                    },
                    {
                        "name": "SHA256SUMS.txt",
                        "browser_download_url": "https://github.com/CYDXDianXian/VideoDubberZH/releases/download/v1.2.0/SHA256SUMS.txt",
                        "size": 100,
                    },
                ],
            }
        ).encode("utf-8")

        with patch("urllib.request.OpenerDirector.open", return_value=_FakeHTTPResponse(release_json)):
            res_new = check_for_updates(
                current_version="1.1.0",
                platform_target="win64",
                install_mode="frozen_win",
                target_path=Path("/opt/VideoDubberZH"),
            )
            self.assertTrue(res_new.has_update)
            self.assertEqual(res_new.latest_version, "1.2.0")
            self.assertTrue(res_new.can_auto_update)
            self.assertIsNotNone(res_new.asset)
            self.assertIsNotNone(res_new.checksum_asset)

            res_same = check_for_updates(
                current_version="1.2.0",
                platform_target="win64",
                install_mode="frozen_win",
                target_path=Path("/opt/VideoDubberZH"),
            )
            self.assertFalse(res_same.has_update)

        http_403 = urllib.error.HTTPError("https://api.github.com/...", 403, "Forbidden", {}, None)
        with patch("urllib.request.OpenerDirector.open", side_effect=http_403):
            with self.assertRaises(RuntimeError) as ctx:
                check_for_updates(current_version="1.1.0")
            self.assertIn("403", str(ctx.exception))

    def test_apply_source_git_update_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            req = root / "requirements.txt"
            req.write_text("yt-dlp>=2025.1.1\n", encoding="utf-8")

            # 1. Dirty working tree rejected
            with patch(
                "app.core.updater.subprocess.run",
                return_value=subprocess.CompletedProcess(["git"], 0, stdout=" M app/__init__.py\n", stderr=""),
            ):
                ok, msg, changed = apply_source_git_update(root)
                self.assertFalse(ok)
                self.assertIn("未提交", msg)
                self.assertFalse(changed)

            # 2. Detached HEAD rejected
            with patch(
                "app.core.updater.subprocess.run",
                side_effect=[
                    subprocess.CompletedProcess(["git"], 0, stdout="", stderr=""),
                    subprocess.CompletedProcess(["git"], 0, stdout="HEAD\n", stderr=""),
                ],
            ):
                ok, msg, _ = apply_source_git_update(root)
                self.assertFalse(ok)
                self.assertIn("游离 HEAD", msg)

            # 3. Clean fast-forward with unchanged requirements
            with patch(
                "app.core.updater.subprocess.run",
                side_effect=[
                    subprocess.CompletedProcess(["git"], 0, stdout="", stderr=""),
                    subprocess.CompletedProcess(["git"], 0, stdout="main\n", stderr=""),
                    subprocess.CompletedProcess(["git"], 0, stdout="", stderr=""),
                    subprocess.CompletedProcess(["git"], 0, stdout="Already up to date.\n", stderr=""),
                ],
            ):
                ok, _msg, changed = apply_source_git_update(root)
                self.assertTrue(ok)
                self.assertFalse(changed)

            # 4. Clean fast-forward with changed requirements
            def _fake_git_seq(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                if "pull" in cmd:
                    req.write_text("yt-dlp>=2026.1.1\n", encoding="utf-8")
                if "rev-parse" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="main\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch("app.core.updater.subprocess.run", side_effect=_fake_git_seq):
                ok, _msg, changed = apply_source_git_update(root)
                self.assertTrue(ok)
                self.assertTrue(changed)

    def test_update_scripts_and_posix_execution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "测试 目录 with spaces"
            base.mkdir(parents=True)

            # Windows PowerShell script content check (with apostrophe & Chinese path)
            win_ps = build_windows_update_script(
                999999,
                base / "O'Brien Tool",
                base / "stage" / "payload",
                base / "stage",
                base / "upd.log",
                relaunch=True,
            )
            self.assertIn("O''Brien Tool'", win_ps)
            self.assertIn("'config.json'", win_ps)
            self.assertIn("VideoDubberZH.exe", win_ps)

            if os.name == "nt":
                return

            # POSIX test 1: macOS .app update script execution
            mac_target = base / "VideoDubberZH.app"
            (mac_target / "Contents" / "MacOS" / "jobs" / "job1").mkdir(parents=True)
            (mac_target / "Contents" / "MacOS" / "output").mkdir(parents=True)
            (mac_target / "Contents" / "MacOS" / "VideoDubberZH").write_text("old-bin", encoding="utf-8")
            (mac_target / "Contents" / "MacOS" / "config.json").write_text('{"k":"user"}', encoding="utf-8")
            (mac_target / "Contents" / "MacOS" / "user_glossaries.json").write_text('{"g":{}}', encoding="utf-8")
            (mac_target / "Contents" / "MacOS" / "jobs" / "job1" / "state.json").write_text("{}", encoding="utf-8")
            (mac_target / "Contents" / "MacOS" / "output" / "out.mp4").write_text("mp4", encoding="utf-8")

            mac_stage = base / "mac_stage"
            mac_payload = mac_stage / "VideoDubberZH.app"
            (mac_payload / "Contents" / "MacOS").mkdir(parents=True)
            (mac_payload / "Contents" / "MacOS" / "VideoDubberZH").write_text("new-bin", encoding="utf-8")
            (mac_payload / "Contents" / "Info.plist").write_text("new-plist", encoding="utf-8")

            mac_log = base / "mac_update.log"
            mac_sh = base / "apply_mac.sh"
            mac_sh.write_text(
                build_macos_app_update_script(
                    999999, mac_target, mac_payload, mac_stage, mac_log, relaunch=False
                ),
                encoding="utf-8",
            )
            res_mac = subprocess.run(["/bin/bash", str(mac_sh)], capture_output=True, text=True)
            self.assertEqual(res_mac.returncode, 0, msg=mac_log.read_text(encoding="utf-8") if mac_log.is_file() else "")
            self.assertEqual((mac_target / "Contents" / "MacOS" / "VideoDubberZH").read_text(encoding="utf-8"), "new-bin")
            self.assertEqual((mac_target / "Contents" / "Info.plist").read_text(encoding="utf-8"), "new-plist")
            self.assertEqual((mac_target / "Contents" / "MacOS" / "config.json").read_text(encoding="utf-8"), '{"k":"user"}')
            self.assertTrue((mac_target / "Contents" / "MacOS" / "user_glossaries.json").is_file())
            self.assertTrue((mac_target / "Contents" / "MacOS" / "jobs" / "job1" / "state.json").is_file())
            self.assertTrue((mac_target / "Contents" / "MacOS" / "output" / "out.mp4").is_file())
            self.assertFalse(mac_stage.exists())

            # POSIX test 2: Linux directory update script execution
            lin_target = base / "VideoDubberZH_Linux"
            (lin_target / "jobs").mkdir(parents=True)
            (lin_target / "_internal").mkdir(parents=True)
            (lin_target / "_internal" / "old.txt").write_text("old", encoding="utf-8")
            (lin_target / "VideoDubberZH").write_text("old-linux-bin", encoding="utf-8")
            (lin_target / "config.json").write_text('{"keep":true}', encoding="utf-8")
            (lin_target / "jobs" / "j.txt").write_text("keep-job", encoding="utf-8")

            lin_stage = base / "lin_stage"
            lin_payload = lin_stage / "payload"
            (lin_payload / "_internal").mkdir(parents=True)
            (lin_payload / "_internal" / "new.txt").write_text("new", encoding="utf-8")
            (lin_payload / "VideoDubberZH").write_text("new-linux-bin", encoding="utf-8")
            (lin_payload / "config.json").write_text('{"keep":false}', encoding="utf-8")

            lin_log = base / "lin_update.log"
            lin_sh = base / "apply_lin.sh"
            lin_sh.write_text(
                build_linux_update_script(
                    999999, lin_target, lin_payload, lin_stage, lin_log, relaunch=False
                ),
                encoding="utf-8",
            )
            res_lin = subprocess.run(["/bin/bash", str(lin_sh)], capture_output=True, text=True)
            self.assertEqual(res_lin.returncode, 0, msg=lin_log.read_text(encoding="utf-8") if lin_log.is_file() else "")
            self.assertEqual((lin_target / "VideoDubberZH").read_text(encoding="utf-8"), "new-linux-bin")
            self.assertTrue((lin_target / "_internal" / "new.txt").is_file())
            self.assertFalse((lin_target / "_internal" / "old.txt").exists())
            self.assertEqual((lin_target / "config.json").read_text(encoding="utf-8"), '{"keep":true}')
            self.assertTrue((lin_target / "jobs" / "j.txt").is_file())
            self.assertFalse(lin_stage.exists())


class TestUpdaterGuiAndCliIntegration(unittest.TestCase):
    def test_version_and_cli_check_update_flag(self) -> None:
        self.assertEqual(__version__, "1.1.0")
        args = cli_main.build_parser().parse_args(["--check-update"])
        self.assertTrue(args.check_update)

        fake_res = UpdateCheckResult(
            current_version="1.1.0",
            latest_version="1.2.0",
            has_update=True,
            release=ReleaseInfo("v1.2.0", "1.2.0", "v1.2.0", "notes", "https://example.com/rel", "", False, False, []),
            asset=ReleaseAsset("VideoDubberZH-v1.2.0-macos-arm64.zip", "https://example.com/a.zip", 1024),
        )
        with patch("app.core.updater.check_for_updates", return_value=fake_res):
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main.main(["--check-update"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("1.1.0", out)
            self.assertIn("1.2.0", out)
            self.assertIn("VideoDubberZH-v1.2.0-macos-arm64.zip", out)

    def test_settings_tab_auto_check_persistence_and_banner(self) -> None:
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")

        try:
            with tempfile.TemporaryDirectory() as td:
                app_root = Path(td)
                cfg_mgr = AppConfigManager(app_root=app_root)
                nb = ttk.Notebook(root)
                check_calls = 0

                def on_check() -> None:
                    nonlocal check_calls
                    check_calls += 1

                with patch("app.gui.tab_settings.threading.Thread"):
                    tab = SettingsTab(
                        nb,
                        cfg_mgr=cfg_mgr,
                        on_glossaries_changed=lambda: None,
                        log_fn=lambda _m: None,
                        on_check_update=on_check,
                    )
                self.assertTrue(tab.auto_check_update_var.get())
                tab.auto_check_update_var.set(False)
                tab._on_auto_check_toggled()
                saved = cfg_mgr.load_config()
                self.assertFalse(saved["update"]["auto_check"])

                tab._on_check_update_clicked()
                self.assertEqual(check_calls, 1)

            with tempfile.TemporaryDirectory() as td2:
                app_cfg_mgr = AppConfigManager(app_root=Path(td2))
                with (
                    patch("app.gui.app_window.AppConfigManager", return_value=app_cfg_mgr),
                    patch("app.gui.tab_settings.threading.Thread"),
                ):
                    app = VideoDubberApp(root, has_dnd=False, auto_check_updates=False)

                self.assertIn("v1.1.0", root.title())
                self.assertEqual(app.notebook.index("end"), 3)
                self.assertFalse(bool(app.update_banner.winfo_manager()))

                fake_update = UpdateCheckResult(
                    current_version="1.1.0",
                    latest_version="1.2.0",
                    has_update=True,
                    release=ReleaseInfo("v1.2.0", "1.2.0", "v1.2.0", "body", "https://example.com", "", False, False, []),
                    install_mode="source_git",
                    can_auto_update=True,
                )
                app._handle_update_check_result(fake_update, manual=False)
                self.assertTrue(bool(app.update_banner.winfo_manager()))
                self.assertIn("1.2.0", app.tab_settings.update_status_var.get())

                up_to_date = UpdateCheckResult(
                    current_version="1.1.0",
                    latest_version="1.1.0",
                    has_update=False,
                )
                app._handle_update_check_result(up_to_date, manual=False)
                self.assertFalse(bool(app.update_banner.winfo_manager()))
                self.assertIn("最新", app.tab_settings.update_status_var.get())
        finally:
            try:
                root.destroy()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
