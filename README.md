# Translate Pipeline

基于 AI 的自动化视频/音频翻译工作流，支持从视频提取音频、语音识别、AI 翻译到生成 SRT 字幕的完整流程。

## 特性

- 🎬 视频/音频输入支持（自动音频提取）
- 🗣️ 基于 mlx-whisper 的语音识别 (Apple Silicon 优化)
- 🤖 基于 OpenAI API / Ollama 的智能翻译
- 📝 自动生成 SRT 字幕文件（原文/译文/双语）
- 🌐 长音频自动切分与智能处理
- 💾 断点续传支持（支持从任意步骤恢复）
- 🔍 翻译日志记录（便于调试翻译问题）

## 安装

```bash
# 使用 uv 安装依赖
uv sync

# 激活环境
source .venv/bin/activate
```

## 使用方法

### 命令行

```bash
# 完整流程（自动检测语言）
python -m src.cli process input.mp4

# 强制指定源语言（推荐，避免识别错误）
python -m src.cli process input.mp4 --source ja --target zh

# 使用特定模型
python -m src.cli process input.mp4 --model models/whisper-small-mlx

# 断点续传
python -m src.cli resume ./output/20240311_123456

# 查看任务列表
python -m src.cli list

# 查看任务状态
python -m src.cli status ./output/20240311_123456
```

### API 服务

```bash
uv run uvicorn api.main:app --reload
```

### Web 界面

```bash
# 启动服务后访问
open http://localhost:8000
```

## 配置

创建 `.env` 文件：

```bash
# 翻译后端: openai | ollama
TRANSLATOR_BACKEND=ollama

# OpenAI API 配置（云端 API）
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.siliconflow.cn/v1
OPENAI_MODEL=deepseek-ai/DeepSeek-V3.2

# Ollama 本地服务配置
OLLAMA_API_KEY=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:8b

# Whisper 配置
WHISPER_MODEL=models/whisper-large-v3-mlx
RELEASE_MEMORY_AFTER_TRANSCRIBE=true

# 输出目录
OUTPUT_DIR=./output
```

## 输出文件结构

```
./output/{timestamp}/
├── audio.wav              # 提取的音频文件
├── progress.log           # 进度日志（JSON Lines）
├── resume_state.json      # 恢复状态
├── state.json             # 当前状态快照
├── segments/              # 语音识别缓存
│   ├── segment_0000.json  # 分段识别结果
│   └── transcription.json # 合并后的识别结果
├── translate.cache        # 翻译缓存（增量保存）
├── translate_log/         # 翻译日志（调试用）
│   ├── chat_0001.md
│   ├── chat_0002.md
│   └── ...
├── subtitles_original.srt     # 原文字幕
├── subtitles_translated.srt   # 译文字幕
└── subtitles_bilingual.srt    # 双语字幕
```

## 依赖

- Python >= 3.10
- FFmpeg
- macOS with Apple Silicon (for mlx-whisper)

## 模型下载

### 语音识别模型 (Whisper)

模型文件下载到 `./models` 目录：

```bash
mkdir -p models

# Small 模型 (推荐，速度与准确率平衡)
git clone https://huggingface.co/mlx-community/whisper-small-mlx models/whisper-small-mlx

# Base 模型 (速度最快，适合快速测试)
git clone https://huggingface.co/mlx-community/whisper-base-mlx models/whisper-base-mlx

# Large 模型 (准确率最高，速度较慢)
git clone https://huggingface.co/mlx-community/whisper-large-v3-mlx models/whisper-large-v3-mlx
```

**模型选择建议：**

| 模型 | 大小 | 速度 | 适用场景 |
|------|------|------|----------|
| `whisper-base-mlx` | ~150MB | ⚡ 最快 | 快速测试、对准确率要求不高 |
| `whisper-small-mlx` | ~500MB | 🚀 快 | **推荐**，速度与准确率平衡 |
| `whisper-large-v3-mlx` | ~3GB | 🐢 慢 | 高准确率要求、专业用途 |

**配置：** 在 `.env` 文件中设置 `WHISPER_MODEL=models/whisper-small-mlx`

## 许可证

MIT
