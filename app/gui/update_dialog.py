from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk
from typing import Callable

from app.config import AppConfigManager
from app.core.updater import (
    GITHUB_RELEASES_URL,
    UpdateCheckResult,
    apply_source_git_update,
    download_and_prepare_frozen_update,
    format_bytes,
    launch_frozen_update_helper,
)
from app.env import get_app_root, subprocess_no_window_kwargs

INSTALL_MODE_LABELS = {
    "frozen_win": "Windows 独立打包版",
    "frozen_macos_app": "macOS 独立应用 (.app)",
    "frozen_linux": "Linux 独立打包版",
    "source_git": "Git 源码运行模式",
    "source_archive": "源码压缩包运行模式",
    "frozen_other": "独立打包版（非标准目录结构）",
}


class UpdateDialog(tk.Toplevel):
    """Modal dialog showing release notes and executing in-app auto-updates."""

    def __init__(
        self,
        parent: tk.Misc,
        result: UpdateCheckResult,
        cfg_mgr: AppConfigManager,
        is_busy_fn: Callable[[], bool],
        on_restart_requested: Callable[[bool], None],
        log_fn: Callable[[str], None],
    ) -> None:
        super().__init__(parent)
        self.result = result
        self.cfg_mgr = cfg_mgr
        self.is_busy_fn = is_busy_fn
        self.on_restart_requested = on_restart_requested
        self.log_fn = log_fn

        self._updating = False
        self._helper_launched = False
        self._destroyed = False
        self._cancel_event = threading.Event()
        self._indeterminate = False

        self.title(f"发现新版本 v{result.latest_version}")
        self.geometry("620x500")
        self.minsize(540, 440)
        self.transient(parent.winfo_toplevel())
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._on_later)

        self._build_ui()

    def _safe_after(self, callback: Callable[[], None]) -> None:
        if self._destroyed:
            return
        try:
            if self.winfo_exists():
                self.after(0, callback)
        except (tk.TclError, RuntimeError):
            pass

    def _build_ui(self) -> None:
        container = ttk.Frame(self, padding=14)
        container.pack(fill="both", expand=True)

        # Header summary
        header = ttk.Frame(container)
        header.pack(fill="x", pady=(0, 8))

        ttk.Label(
            header,
            text=f"发现新版本：v{self.result.latest_version}（当前版本 v{self.result.current_version}）",
            font=("Microsoft YaHei UI", 11, "bold"),
        ).pack(anchor="w")

        pub_raw = self.result.release.published_at if self.result.release else ""
        pub_date = pub_raw[:10] if len(pub_raw) >= 10 else (pub_raw or "未知")
        mode_label = INSTALL_MODE_LABELS.get(self.result.install_mode, self.result.install_mode or "未知")

        meta_parts = [f"发布日期: {pub_date}", f"运行模式: {mode_label}"]
        if self.result.asset is not None:
            size_txt = format_bytes(self.result.asset.size) if self.result.asset.size > 0 else "未知大小"
            meta_parts.append(f"更新包: {self.result.asset.name} ({size_txt})")

        ttk.Label(
            header,
            text=" | ".join(meta_parts),
            foreground="#555555",
            wraplength=580,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        if not self.result.can_auto_update and self.result.auto_update_reason:
            ttk.Label(
                header,
                text=f"提示：{self.result.auto_update_reason}",
                foreground="#B25E09",
                wraplength=580,
                justify="left",
            ).pack(anchor="w", pady=(4, 0))

        # Release notes box
        notes_frame = ttk.LabelFrame(container, text="更新说明", padding=6)
        notes_frame.pack(fill="both", expand=True, pady=(0, 10))

        notes_text = tk.Text(notes_frame, wrap="word", font=("Microsoft YaHei UI", 9), height=10)
        vsb = ttk.Scrollbar(notes_frame, orient="vertical", command=notes_text.yview)
        notes_text.configure(yscrollcommand=vsb.set)
        notes_text.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        body = (self.result.release.body if self.result.release else "") or "暂无更新说明。"
        notes_text.insert("1.0", body)
        notes_text.configure(state="disabled")

        # Progress bar & status
        prog_frame = ttk.Frame(container)
        prog_frame.pack(fill="x", pady=(0, 10))

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(
            prog_frame,
            variable=self.progress_var,
            maximum=100.0,
            mode="determinate",
        )
        self.progress_bar.pack(fill="x", pady=(0, 4))

        self.status_var = tk.StringVar(
            value=self.result.auto_update_reason if self.result.can_auto_update else "请前往发布页手动下载安装包。"
        )
        ttk.Label(prog_frame, textvariable=self.status_var, foreground="#005FB8").pack(anchor="w")

        # Action buttons
        btn_row = ttk.Frame(container)
        btn_row.pack(fill="x")

        self.skip_btn = ttk.Button(btn_row, text="跳过此版本", command=self._on_skip_version)
        self.skip_btn.pack(side="left")

        self.open_page_btn = ttk.Button(btn_row, text="打开发布页", command=self._open_release_page)
        self.open_page_btn.pack(side="left", padx=(6, 0))

        self.update_btn = ttk.Button(
            btn_row,
            text="立即更新并重启",
            style="Accent.TButton",
            command=self._start_update,
            state="normal" if self.result.can_auto_update else "disabled",
        )
        self.update_btn.pack(side="right", padx=(6, 0))

        self.later_btn = ttk.Button(btn_row, text="稍后提醒", command=self._on_later)
        self.later_btn.pack(side="right")

    def _set_indeterminate(self, active: bool) -> None:
        if active and not self._indeterminate:
            self.progress_bar.configure(mode="indeterminate")
            self.progress_bar.start(12)
            self._indeterminate = True
        elif not active and self._indeterminate:
            self.progress_bar.stop()
            self.progress_bar.configure(mode="determinate")
            self._indeterminate = False

    def _update_progress_ui(self, downloaded: int, total: int, msg: str) -> None:
        def _apply() -> None:
            if self._destroyed:
                return
            if total > 0:
                self._set_indeterminate(False)
                pct = max(0.0, min(100.0, downloaded / total * 100.0))
                self.progress_var.set(pct)
            else:
                self._set_indeterminate(True)
            if msg:
                self.status_var.set(msg)

        self._safe_after(_apply)

    def _set_updating_state(self, updating: bool) -> None:
        self._updating = updating
        if updating:
            self.update_btn.configure(state="disabled")
            self.skip_btn.configure(state="disabled")
            self.later_btn.configure(text="取消下载" if self.result.install_mode != "source_git" else "稍后提醒")
        else:
            self._set_indeterminate(False)
            self.progress_var.set(0.0)
            self.update_btn.configure(state="normal" if self.result.can_auto_update else "disabled")
            self.skip_btn.configure(state="normal")
            self.later_btn.configure(text="稍后提醒", state="normal")

    def _close_dialog(self) -> None:
        self._destroyed = True
        try:
            if self._indeterminate:
                self.progress_bar.stop()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass

    def _open_release_page(self) -> None:
        url = self.result.release.html_url if self.result.release else GITHUB_RELEASES_URL
        webbrowser.open(url)

    def _on_skip_version(self) -> None:
        cfg = self.cfg_mgr.load_config()
        cfg.setdefault("update", {})["skipped_version"] = self.result.latest_version
        self.cfg_mgr.save_config(cfg)
        self.log_fn(f"[Update] 已设置跳过版本 v{self.result.latest_version} 的启动提醒。")
        self._close_dialog()

    def _on_later(self) -> None:
        if self._helper_launched:
            return
        if self._updating:
            if self.result.install_mode == "source_git":
                messagebox.showinfo("提示", "正在执行 Git 拉取更新，请等待完成。", parent=self)
                return
            if not self._cancel_event.is_set():
                if messagebox.askyesno("取消更新", "正在下载更新包，确定要取消此次更新吗？", parent=self):
                    self._cancel_event.set()
                    self.status_var.set("正在取消下载...")
                    self.later_btn.configure(state="disabled")
            return
        self._close_dialog()

    def _start_update(self) -> None:
        if self._updating:
            return
        if self.is_busy_fn():
            messagebox.showwarning(
                "任务运行中",
                "当前正在处理视频任务，请等待当前任务完成或手动停止后再执行更新。",
                parent=self,
            )
            return
        if not self.result.can_auto_update:
            return

        self._cancel_event.clear()
        self._set_updating_state(True)
        proxy = str((self.cfg_mgr.load_config().get("network") or {}).get("proxy") or "")

        if self.result.install_mode == "source_git":
            self._set_indeterminate(True)
            self.status_var.set("正在拉取源码更新...")
            threading.Thread(
                target=self._run_source_git_update,
                args=(proxy,),
                daemon=True,
            ).start()
        else:
            self.status_var.set("准备下载更新包...")
            threading.Thread(
                target=self._run_frozen_update,
                args=(proxy,),
                daemon=True,
            ).start()

    def _run_source_git_update(self, proxy: str) -> None:
        target_root = self.result.target_path or get_app_root()
        try:
            ok, msg, deps_changed = apply_source_git_update(
                target_root,
                proxy=proxy,
                progress_cb=self._update_progress_ui,
            )
        except Exception as exc:
            ok, msg, deps_changed = (False, f"执行源码更新时出现异常：{exc}", False)

        def on_git_done() -> None:
            if self._destroyed:
                return
            if not ok:
                self._set_updating_state(False)
                self.status_var.set("源码更新未完成")
                self.log_fn(f"[Update] {msg}")
                messagebox.showerror("更新失败", f"{msg}\n\n您也可以点击「打开发布页」手动查看。", parent=self)
                return

            self.log_fn(f"[Update] {msg}")
            if deps_changed:
                should_pip = messagebox.askyesno(
                    "检测到依赖变更",
                    "最新源码已更新完成，且 requirements.txt 有变化。\n是否立即执行 pip install -r requirements.txt 同步依赖后再重启？",
                    parent=self,
                )
                if should_pip:
                    self._set_indeterminate(True)
                    self.status_var.set("正在同步安装 Python 依赖...")
                    self.later_btn.configure(state="disabled")
                    threading.Thread(
                        target=self._install_requirements_then_restart,
                        args=(target_root,),
                        daemon=True,
                    ).start()
                    return

            self._finish_source_restart()

        self._safe_after(on_git_done)

    def _install_requirements_then_restart(self, app_root: Path) -> None:
        req_path = Path(app_root) / "requirements.txt"
        err_msg = ""
        try:
            res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r", str(req_path)],
                cwd=str(app_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                **subprocess_no_window_kwargs(),
            )
            if res.returncode != 0:
                err_msg = (res.stderr or res.stdout or "").strip()[-600:]
        except Exception as exc:
            err_msg = str(exc)

        def on_pip_done() -> None:
            if self._destroyed:
                return
            if err_msg:
                self.log_fn(f"[Update] 同步依赖失败: {err_msg}")
                messagebox.showwarning(
                    "依赖安装提示",
                    f"源码已更新，但自动安装依赖失败：\n{err_msg}\n\n程序仍将尝试重启，如有异常请手动运行 pip install -r requirements.txt。",
                    parent=self,
                )
            else:
                self.log_fn("[Update] Python 依赖已同步安装完成。")
            self._finish_source_restart()

        self._safe_after(on_pip_done)

    def _finish_source_restart(self) -> None:
        self._set_indeterminate(False)
        self.progress_var.set(100.0)
        self.status_var.set("更新完成，正在重启...")
        messagebox.showinfo(
            "更新完成",
            f"源码已更新至 v{self.result.latest_version}，点击确定后将重启程序以生效。",
            parent=self,
        )
        self._close_dialog()
        self.on_restart_requested(True)

    def _run_frozen_update(self, proxy: str) -> None:
        try:
            stage_dir, payload_path = download_and_prepare_frozen_update(
                self.result,
                proxy=proxy,
                progress_cb=self._update_progress_ui,
                cancel_event=self._cancel_event,
            )

            def on_ready() -> None:
                if self._destroyed:
                    return
                if self.is_busy_fn():
                    self._set_updating_state(False)
                    self.status_var.set("当前有任务正在运行，已暂缓应用更新")
                    messagebox.showwarning("任务运行中", "当前正在处理视频任务，无法立即重启替换。", parent=self)
                    return

                assert self.result.target_path is not None
                try:
                    _script_path, log_path = launch_frozen_update_helper(
                        self.result.install_mode,
                        self.result.target_path,
                        payload_path,
                        stage_dir,
                    )
                except Exception as exc:
                    self._set_updating_state(False)
                    self.status_var.set("启动更新脚本失败")
                    self.log_fn(f"[Update] 启动更新脚本失败: {exc}")
                    messagebox.showerror(
                        "更新失败",
                        f"启动后台更新程序失败：{exc}\n\n请点击「打开发布页」手动下载更新。",
                        parent=self,
                    )
                    return

                self._helper_launched = True
                self.later_btn.configure(state="disabled")
                self._set_indeterminate(False)
                self.progress_var.set(100.0)
                self.status_var.set("正在退出并完成覆盖更新，新版本将自动启动...")
                self.log_fn(f"[Update] 已启动后台更新脚本，更新日志: {log_path}")
                self._close_dialog()
                self.on_restart_requested(False)

            self._safe_after(on_ready)
        except InterruptedError:
            def on_cancelled() -> None:
                if self._destroyed:
                    return
                self._set_updating_state(False)
                self.status_var.set("已取消更新下载")
                self.log_fn("[Update] 用户已取消更新下载。")

            self._safe_after(on_cancelled)
        except Exception as exc:
            err_text = str(exc)

            def on_error() -> None:
                if self._destroyed:
                    return
                self._set_updating_state(False)
                self.status_var.set("更新失败")
                self.log_fn(f"[Update] 自动更新失败: {err_text}")
                messagebox.showerror(
                    "更新失败",
                    f"自动更新失败：\n{err_text}\n\n您也可以点击「打开发布页」手动下载安装包。",
                    parent=self,
                )

            self._safe_after(on_error)
