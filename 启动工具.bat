@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 VideoDubberZH 桌面界面...
python main.py --gui
if errorlevel 1 (
    echo.
    echo 程序异常退出，请查看上方报错信息。
    pause
)
