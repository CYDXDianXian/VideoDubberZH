<p align="center">
  <img src="assets/app_icon.png" alt="VideoDubberZH Logo" width="110" />
</p>

<h1 align="center">VideoDubberZH</h1>

<p align="center">
  <strong>独立视频中文配音与中文字幕全流程制作工具（桌面 GUI + 命令行 CLI）</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue" />
  <img alt="Platform" src="https://img.shields.io/badge/Platform-Windows-0078D6" />
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green" />
</p>

---

**VideoDubberZH** 是一套面向技术教程与外语视频的独立本地化工具，支持从 **YouTube / B站等在线链接** 或 **本地视频文件** 一键生成**时间轴精准同步的中文配音 + 专业描边底框硬字幕 + 中英双音轨 MP4 + 独立 `.srt` 字幕**。

## 核心特性

- **多源输入与原生音轨智能筛选**：支持粘贴在线视频链接或直接拖拽本地视频；自动避开 YouTube 多语种 AI 自动配音轨，精准提取 UP 主原声音轨、1080p/原画视频流、逐词时间轴字幕（`json3`/`vtt`/`srt`）及章节元数据。
- **可选本地 GPU 语音识别兜底**：遇到无原文字幕的视频或本地「生肉」视频时，可按需启用 `faster-whisper`（支持 NVIDIA CUDA GPU 加速与 CPU `int8` 自动回退）自动生成逐词时间轴。
- **语义完整句重组 + 多引擎语境精翻**：
  - 按标点、停顿与章节边界将碎片字幕重组为完整语义句段，避免机翻断句破碎；
  - 支持 **DeepSeek / Google Gemini / OpenAI / 硅基流动 / 通义千问 / Kimi / OpenRouter / 本地 Ollama** 大模型滑动上下文精翻，内置**领域术语表**（预置 Blender / 3D 渲染、AI 与软件开发、通用技术教程）；
  - 未配置 API Key 时自动启用**免 Key 免费在线翻译 + 术语保护兜底**。
- **自然无重叠中文配音与采样级对齐**：
  - 内置 Microsoft Edge Neural 多音色（默认云扬男声 `zh-CN-YunyangNeural`，支持界面一键试听）；
  - 单句 SHA-256 增量缓存、超速句 AI 自动精简口语、`atempo` 无变调微调、`48kHz` 采样级无漂移母带拼装（零重叠）及 EBU R128 (`-16 LUFS`) 响度均衡。
- **双层 ASS 专业硬字幕 + NVENC 硬件加速封装**：
  - 双层 ASS 同时渲染「微软雅黑粗体白字 + 清晰黑边描边 + 半透明深色底框」，适配复杂软件界面；
  - 自动优先启用 NVIDIA `h264_nvenc` GPU 加速压制（自动回退 `libx264`）；
  - 默认输出「音轨 1 中文配音 + 音轨 2 原声可切换」与完整章节标记，并同步导出独立 UTF-8 `.srt`。
- **可视化字幕审校与断点续跑**：支持「一键全自动成片」与「翻译后暂停人工审校」双模式；修改个别句段译文后仅增量合成变更句，无需重下重译。

---

## 界面预览

| 新建与运行（支持拖拽导入、音色试听与 6 阶段进度） |
| :---: |
| ![新建与运行](docs/screenshots/gui_main.png) |

| 双语字幕与配音审校（超速句高亮、单句 AI 润色压缩） | 翻译引擎、代理与专业术语表设置 |
| :---: | :---: |
| ![字幕与配音审校](docs/screenshots/gui_editor.png) | ![翻译引擎与设置](docs/screenshots/gui_settings.png) |

---

## 快速开始

### 1. 环境准备

- 推荐 **Windows 10/11 + Python 3.10+**（已在 Python 3.14 下完整测试通过）
- 若需下载 YouTube 视频，建议本机已安装 [Node.js](https://nodejs.org/)（供 `yt-dlp` 解析签名）

安装基础依赖（内置 `imageio-ffmpeg` 无需单独配置 FFmpeg）：

```powershell
pip install -r requirements.txt
```

> 可选：如需处理完全无自带字幕的本地/在线视频，可额外安装本地语音识别组件（也可直接在 GUI「翻译引擎与设置」页点击按钮一键安装）：
> ```powershell
> pip install -r requirements-asr.txt
> ```

### 2. 启动桌面图形界面（GUI）

- **无黑框直接启动**：双击 [启动工具.vbs](启动工具.vbs)
- **带控制台日志启动**：双击 [启动工具.bat](启动工具.bat)
- **命令行启动 GUI**：
  ```powershell
  python main.py
  ```

首次使用可在「翻译引擎与设置」页选择大模型预设、填入 API Key 并点击「测试 API 连接」（配置将保存在本地 `config.json`，不会被 Git 提交）。

### 3. 命令行批处理模式（CLI）

```powershell
# 一键全自动处理 YouTube 视频
python main.py "https://www.youtube.com/watch?v=0hE2wN2FyS4"

# 处理本地视频，指定音色、音轨与字幕模式
python main.py "D:\videos\demo.mp4" --voice zh-CN-YunxiNeural --audio dual --subtitle hard_zh -o output

# 翻译完成后暂停，手动编辑 segments_zh.json 后再续跑合成
python main.py "D:\videos\demo.mp4" --pause-review
python main.py --resume "jobs\local_demo_xxxxxxxx" --from-stage tts_align

# 运行环境与界面自检
python main.py --self-check
```

### 4. 打包为独立 `.exe` 程序

双击 [打包独立EXE.bat](打包独立EXE.bat)，脚本将自动调用 PyInstaller 把核心代码、预设术语表、图标、`tkinterdnd2` 与 FFmpeg 打包输出至 `dist/VideoDubberZH/VideoDubberZH.exe`。

---

## 项目结构

```text
.
├── main.py                 # GUI / CLI 统一入口
├── 启动工具.vbs             # Windows 无黑框快捷启动
├── 启动工具.bat             # Windows 控制台调试启动
├── 打包独立EXE.bat          # PyInstaller 一键打包脚本
├── config.example.json     # 配置文件模板
├── requirements.txt        # 基础运行依赖
├── requirements-asr.txt    # 可选本地 Whisper 语音识别依赖
├── assets/                 # 应用图标 (.ico / .png)
├── presets/                # 内置专业领域术语表 (glossaries.json)
├── app/
│   ├── config.py           # 配置与术语库管理
│   ├── env.py              # FFmpeg / Node / NVENC / CUDA 环境探测
│   ├── models.py           # 核心数据结构与阶段定义
│   ├── pipeline.py         # 6 阶段流水线与断点续跑编排
│   ├── core/               # ingest / asr / segmenter / translator / tts_align / subtitles / muxer / verifier
│   └── gui/                # 三标签页桌面界面
└── tests/                  # 单元测试与端到端集成测试
```

## 运行测试

```powershell
python -m unittest discover -s tests -v
```

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
