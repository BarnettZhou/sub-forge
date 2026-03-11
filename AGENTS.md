# AI Translation Workflow (translate-pipline)

## Project Overview

An AI-powered automated video/audio translation workflow supporting the complete pipeline from video audio extraction, speech recognition, AI translation to SRT subtitle generation.

### Core Features

- 🎬 Video/audio input support (automatic audio extraction)
- 🗣️ Speech recognition based on mlx-whisper (Apple Silicon optimized)
- 🤖 AI translation supporting OpenAI API and Ollama local models
- 📝 Automatic SRT subtitle generation (original/translated/bilingual)
- 🌐 Long audio auto-splitting with intelligent processing
- 💾 Smart memory management to prevent OOM

---

## Tech Stack

| Component | Technology | Description |
|-----------|------------|-------------|
| Audio Processing | FFmpeg | Video audio extraction, format conversion |
| Speech Recognition | mlx-whisper | Apple Silicon optimized Whisper |
| AI Translation | OpenAI SDK | Supports OpenAI / SiliconFlow / Ollama |
| Models | Qwen3-VL / DeepSeek | Local or API translation |
| Package Management | uv | Fast Python package management |

---

## Architecture Design

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Input Layer │     │ Process Layer│     │ Output Layer │
├─────────────┤     ├─────────────┤     ├─────────────┤
│ • Video file │────▶│ • Extract   │────▶│ • SRT subs  │
│ • Audio file │     │   audio     │     │ • Bilingual │
│              │     │ • Split     │     │ • Translated│
│              │     │ • Recognize │     │   text      │
└─────────────┘     │ • Translate │     └─────────────┘
                    │ • Generate  │
                    └─────────────┘
```

---

## Directory Structure

```
.
├── AGENTS.md                    # Project architecture documentation
├── README.md                    # Usage instructions
├── pyproject.toml               # Project configuration
├── .env                         # Environment variables
├── .env.example                 # Environment variables example
├── src/
│   ├── __init__.py
│   ├── cli.py                   # CLI entry point with resume support
│   ├── config.py                # Configuration management (Pydantic)
│   ├── core/                    # Core processing
│   │   ├── __init__.py
│   │   ├── pipeline.py          # Main workflow with checkpointing
│   │   ├── progress.py          # Progress tracking and state management
│   │   └── worker.py            # Resume state persistence
│   ├── audio/                   # Audio processing
│   │   ├── __init__.py
│   │   ├── processor.py         # Audio extraction/conversion (FFmpeg)
│   │   └── splitter.py          # Audio splitting and merging
│   ├── speech/                  # Speech recognition
│   │   ├── __init__.py
│   │   └── recognition.py       # mlx-whisper recognition
│   ├── translate/               # Translation
│   │   ├── __init__.py
│   │   ├── translator.py        # AI translation (OpenAI/Ollama)
│   │   └── prompts/             # Prompt files
│   ├── subtitle/                # Subtitle generation
│   │   ├── __init__.py
│   │   └── generator.py         # SRT generation
│   └── utils/                   # Utilities
│       ├── __init__.py
│       └── helpers.py           # Memory management, etc.
├── tests/                       # Test scripts
└── output/                      # Output directory
```

---

## Core Module Design

### 1. Audio Module (`src/audio/`)

**processor.py** - Audio extraction and conversion:
- `extract_audio(video_path, output_path)`: Extract audio from video (16kHz, mono, PCM)
- `get_audio_duration(audio_path)`: Get audio duration
- `convert_audio_format()`: Format conversion

**splitter.py** - Audio splitting for long audio processing:
- `split_audio()`: Split audio into segments with overlap
- `merge_transcription_results()`: Merge recognition results with timestamp adjustment
- `cleanup_segments()`: Clean up temporary files

**Output Format**: WAV, 16kHz, 16bit, mono (optimal for Whisper)

---

### 2. Speech Module (`src/speech/`)

**recognition.py** - Speech recognition based on mlx-whisper:

```python
def transcribe(
    audio_path: str,
    model: str = "large-v3",
    language: str | None = None,   # None=auto detect
    verbose: bool = False,
    release_memory: bool = True
) -> TranscriptionResult
```

**Output Format**:
```python
{
    "text": "Full text",
    "language": "ja",  # Detected language
    "segments": [
        {
            "id": 0,
            "start": 0.0,      # Start time (seconds)
            "end": 4.0,        # End time (seconds)
            "text": "Text content"
        }
    ]
}
```

**Language Correction**:
1. **User forced**: If `language` parameter is passed, use it directly
2. **Auto correction**: Based on character features
   - Japanese kana count > 10 → correct to Japanese
   - Chinese characters count > 10 → correct to Chinese

**Memory Management**:
- `release_memory=True`: Release MLX cache after recognition
- Provides `release_mlx_memory()` utility function

---

### 3. Translate Module (`src/translate/`)

**translator.py** - AI translation supporting OpenAI API and Ollama:

**Backend Configuration** (unified OpenAI SDK):
- OpenAI official
- SiliconFlow (硅基流动)
- Ollama local service

**Core Functions**:

```python
# Single text translation
def translate_text(
    text: str,
    target_lang: str = "zh",
    source_lang: str | None = None,
    context: str | None = None
) -> str

# Batch translation (recommended)
def translate_segments(
    segments: list[dict],
    target_lang: str = "zh",
    source_lang: str | None = None,
    batch_size: int = 15,        # 15 for Ollama, 5 for API
    context_window: int = 8,      # 8 for Ollama, 5 for API
    progress_callback = None,     # Progress callback
    existing_context = None,      # Resume context
    log_callback = None,          # Debug logging
) -> list[TranslatedSegment]
```

**Batch Translation Flow**:
1. **Batch processing**: 15 segments per batch for Ollama, 5 for API
2. **Sliding window context**: Keep last N translated segments for coherence
3. **Prompt building** (Chinese prompts for better translation quality):
   ```
   已翻译内容（参考）：
   [40] Original -> Translated
   [41] Original -> Translated
   ...
   
   请翻译以下内容：
   [45] Text to translate
   [46] Text to translate
   ```
4. **Result parsing**: Supports multiple output formats (standard, arrow format)

**Prompt Management**:

Prompt files located in `src/translate/prompts/`, auto-selected by source language:
- `single_ja.md` / `batch_ja.md`: Japanese drama style
- `single_en.md` / `batch_en.md`: American drama style
- `single_default.md` / `batch_default.md`: General style
- `injection.md`: System injection (character settings)

---

### 4. Subtitle Module (`src/subtitle/`)

**generator.py** - SRT subtitle generation:
- `generate_srt(segments, output_path)`: Generate monolingual subtitle
- `generate_bilingual_srt(segments, output_path)`: Generate bilingual subtitle
- `srt_to_segments(srt_path)`: Parse SRT file

**Timestamp Format**: `HH:MM:SS,mmm` (hours:minutes:seconds,milliseconds)

---

### 5. Core Module (`src/core/`)

#### Checkpoint & Resume System

The pipeline supports **resumable execution** with checkpoint tracking:

```
./output/{timestamp}/
├── progress.log          # JSON lines of step progress
├── state.json            # Current state snapshot
├── resume_state.json     # Resume state with all step flags
├── segments/             # Transcription segments cache
│   ├── segment_0000.json # Individual segment results
│   ├── segment_0001.json
│   └── transcription.json
├── translate_log/        # Translation debug logs
│   └── chat_0001.md      # Per-batch translation logs
└── translate.cache       # Incremental translation results
```

**Key Features**:
- **Atomic Steps**: Each major step is atomic and can be resumed
- **Segment-level Checkpointing**: Transcription saves each audio segment separately
- **Batch-level Checkpointing**: Translation saves after each batch
- **Progress Logging**: Every step completion is logged with timestamp and metadata

**ResumeState** (`worker.py`):
```python
@dataclass
class ResumeState:
    input_file: str
    output_dir: str
    target_lang: str
    source_hint: str | None
    model: str
    
    # Step completion flags
    transcription_done: bool
    segments_count: int
    translation_done: bool
    translated_count: int
    srt_generated: bool
```

---

#### Pipeline with Resume Support

**pipeline.py** - Main workflow orchestration with checkpointing:

```python
def process_with_resume(
    file_path: str | Path,
    target_lang: str = "zh",
    output_dir: str | Path | None = None,
    progress_callback: Callable | None = None,
    model: str | None = None,
    source_hint: str | None = None,
    force_restart: bool = False,  # Force restart from beginning
    force_split: bool = False,     # Force audio splitting (for testing)
) -> PipelineResult
```

**Pipeline Steps with Checkpoints**:

| Step | Function | Checkpoint Files | Resumable |
|------|----------|------------------|-----------|
| 1 | `_step_get_audio()` | - | Yes (skip if audio exists) |
| 2 | `_step_transcribe()` | `segments/*.json` | Yes (per-segment) |
| 3 | `_step_translate()` | `translate.cache` | Yes (per-batch) |
| 4 | `_step_generate_srt()` | - | Yes (skip if all previous done) |

**Smart Audio Splitting Decision**:

```python
def should_split_audio(
    duration: float,
    model: str | None,
    memory_threshold_ratio: float = 0.6
) -> tuple[bool, int, str]:
    """
    Returns: (should_split, num_segments, reason)
    
    Logic:
    - Memory >= 32GB + Audio <= 60min: No split
    - Memory >= 16GB + Audio <= 30min: No split
    - Otherwise: Split into segments (5-10 min each)
    """
```

---

### 6. CLI Module (`src/cli.py`)

Command-line interface with **resume support**:

#### Process New File

```bash
# Process video with auto language detection
python -m src.cli process input.mp4

# Force Japanese source language
python -m src.cli process input.mp4 --source ja --target zh

# Use specific model
python -m src.cli process input.mp4 --model models/whisper-small-mlx

# Custom output directory
python -m src.cli process input.mp4 -o ./output/20240311_123456

# Force restart (ignore existing checkpoints)
python -m src.cli process input.mp4 --output ./output/20240311_123456 --restart
```

#### Resume Interrupted Task

```bash
# Resume from output directory
python -m src.cli resume ./output/20240311_123456
```

#### List All Tasks

```bash
python -m src.cli list
```

Output:
```
Tasks:
--------------------------------------------------------------------------------
Directory                   Status       Input                                   
--------------------------------------------------------------------------------
20240311_153245            ✓ completed  video.mp4
20240311_160832            ▶ running    audio.wav
20240311_163012            ✗ failed     long_video.mp4
--------------------------------------------------------------------------------
```

#### Check Task Status

```bash
python -m src.cli status ./output/20240311_123456
```

Output:
```
Task: 20240311_123456

State:
  Status: running
  Input: /path/to/video.mp4
  Target language: zh
  Last step: transcribe

Progress log:
  [2024-03-11T16:30:12] ✓ get_audio
  [2024-03-11T16:30:15] ▶ transcribe (150/300 segments)

Files:
  📁 segments/
  📄 progress.log
  📄 resume_state.json
  📄 state.json
```

---

## Configuration

### Environment Variables (.env)

```bash
# Translation backend: openai | ollama
TRANSLATOR_BACKEND=ollama

# OpenAI API configuration (for cloud API)
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.siliconflow.cn/v1
OPENAI_MODEL=deepseek-ai/DeepSeek-V3.2

# Ollama local service config
OLLAMA_API_KEY=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:8b

# Prompt injection
PROMPT_INJECTION_ENABLED=false

# Whisper configuration
WHISPER_MODEL=models/whisper-large-v3-mlx
RELEASE_MEMORY_AFTER_TRANSCRIBE=true

# Output directory
OUTPUT_DIR=./output
```

### Configuration Options

| Variable | Description | Example |
|------|------|------|
| `TRANSLATOR_BACKEND` | Translation backend type | `openai` / `ollama` |
| `OPENAI_API_KEY` | API Key | `sk-xxx` / `ollama` |
| `OPENAI_BASE_URL` | API Base URL | `https://api.siliconflow.cn/v1` |
| `OPENAI_MODEL` | Model name | `deepseek-ai/DeepSeek-V3.2` |
| `WHISPER_MODEL` | Whisper model path | `models/whisper-small-mlx` |
| `PROMPT_INJECTION_ENABLED` | Enable prompt injection | `true` / `false` |

---

## Usage

### Command Line

```bash
# Install dependencies
uv sync

# Process video (auto extract audio)
python -m src.cli input.mp4

# Process audio
python -m src.cli input.mp3

# Force source language (avoid recognition errors)
python -m src.cli input.mp3 --source ja

# Use different model
python -m src.cli input.mp4 --model models/whisper-base-mlx
```

### Python API

```python
from src.core.pipeline import process_with_resume

# Process file (fresh start)
result = process_with_resume(
    "input.mp4",
    target_lang="zh",
    source_hint="ja",  # Force specify Japanese
    progress_callback=lambda step, **kwargs: print(f"[{step}] {kwargs}")
)

print(result["output_files"]["srt_bilingual"])

# Resume from existing output directory
result = process_with_resume(
    "input.mp4",
    target_lang="zh",
    output_dir="./output/20240311_123456",
    force_restart=False,  # Will resume if checkpoints exist
)
```

---

## Performance Optimization

### Long Audio Processing

| Audio Duration | Segments | Estimated Time |
|---------------|----------|----------------|
| 10 minutes | 2 | ~2-3 min |
| 30 minutes | 4-5 | ~5-7 min |
| 60 minutes | 7-8 | ~10-15 min |

**Memory Management**:
- Each segment releases memory after recognition (prevent OOM)
- Full Whisper model memory released before translation
- For 36GB RAM: 60min audio processes without splitting

### Translation Optimization

| Backend | Batch Size | Context Window | Speed |
|---------|-----------|----------------|-------|
| Ollama (local) | 15 | 8 | ~0.9s/seg |
| OpenAI API | 5 | 5 | ~0.5s/seg |

---

## Model Recommendations

### Whisper Speech Recognition

| Model | Size | Speed | Use Case |
|-------|------|-------|----------|
| `whisper-base-mlx` | 137MB | ⚡ Fastest | Quick testing |
| `whisper-small-mlx` | 481MB | 🚀 Fast | **Recommended** |
| `whisper-large-v3` | ~1.5GB | 🐢 Slow | High accuracy |

### AI Translation

| Backend | Model | Speed | Features |
|---------|-------|-------|----------|
| Ollama | qwen3:8b | ⚡ Fast | Local, no thinking mode |
| Ollama | DeepSeek-R1 14B | 🐢 Slow | Thinking model, high quality |
| SiliconFlow | DeepSeek-V3.2 | ⚡ Fastest | API service |

---

## Notes

1. **Platform**: mlx-whisper only supports Apple Silicon (M1/M2/M3)
2. **Memory**: Monitor temperature during long audio processing
3. **Language**: Force specify source language for mixed-language audio
4. **Output**: Results saved to `./output/`
5. **Logs**: All logs in English for readability

---

## Architecture Changes Log

### 2024-03-11: Major Refactoring

**Before**: Flat structure with background task system
```
src/
├── audio_processor.py
├── audio_splitter.py
├── transcriber.py
├── translator.py
├── srt_generator.py
├── pipeline.py
├── pipeline_parallel.py
├── utils.py
├── cli.py (with task management)
└── tasks/ (background task system)
```

**After**: Modular structure, synchronous execution
```
src/
├── cli.py (simple synchronous CLI)
├── audio/
├── speech/
├── translate/
├── subtitle/
├── core/
└── utils/
```

**Key Changes**:
1. Merged `pipeline.py` and `pipeline_parallel.py` into `core/pipeline.py`
2. Moved `prompts/` into `translate/prompts/`
3. **Removed** background task management (tasks/ module)
4. Simplified CLI to synchronous execution
5. All Chinese strings converted to English
6. Added smart memory release after each recognition segment
7. Added `should_split_audio()` for intelligent splitting decisions

### 2024-03-11: Checkpoint & Resume System

**Added** atomic checkpoint system for resumable execution:

**New Files**:
- `src/core/progress.py` - Progress tracking with `ProgressTracker` class
- `src/core/worker.py` - Resume state management with `ResumeState` dataclass

**Key Features**:
1. **Step-level checkpointing**: Each major step (get_audio, transcribe, translate, generate_srt) is atomic
2. **Segment-level checkpointing**: Transcription saves each audio segment to `segments/segment_{index}.json`
3. **Batch-level checkpointing**: Translation saves incrementally to `translate.cache`
4. **Progress logging**: JSON lines format in `progress.log` with timestamps

**CLI Commands**:
```bash
python -m src.cli process input.mp4      # New processing
python -m src.cli resume ./output/...    # Resume interrupted task
python -m src.cli list                   # List all tasks
python -m src.cli status ./output/...    # Show task status
```

**Output Structure**:
```
./output/{timestamp}/
├── progress.log          # Progress history (JSON lines)
├── state.json            # Current state snapshot
├── resume_state.json     # Resume state with flags
├── segments/             # Transcription cache
│   ├── segment_0000.json
│   ├── segment_0001.json
│   └── transcription.json
├── translate.cache       # Translation cache
├── translate_log/        # Translation debug logs
│   ├── chat_0001.md
│   ├── chat_0002.md
│   └── ...
└── subtitles_*.srt      # Final output
```

**API Changes**:
- `process_with_progress()` → `process_with_resume()` (added `force_restart` parameter)
- Added `existing_context` parameter to `translate_segments()` for resuming translation

### 2024-03-11: Translation Debug Logging

**Added** translation request/response logging for debugging translation issues:

**New Feature**:
- `ProgressTracker.save_translate_log()` - Save each translation batch to markdown files
- Logs saved to `./output/{task_id}/translate_log/chat_{seq}.md`
- Contains: system prompt, user prompt, model response

**Usage**:
```python
# Logs are automatically saved during translation
# Check translate_log/ directory for debugging
```

### 2024-03-11: Translation Parsing Improvements

**Enhanced** translation result parsing to handle various model output formats:

**Supported Formats**:
1. Standard format: `[id] translation text`
2. Arrow format (multiline): 
   ```
   [id] original text
   → translation text
   ```
3. Arrow format (inline): `[id] original → translation`

**Changes**:
- `translate_segments()` now tries multiple parsing strategies
- Priority: next line with arrow → inline content → fallback to original text
- Falls back to single-segment translation if parsing fails

### 2024-03-11: Unified Segment File Format

**Unified** segment file format between split and non-split modes:

**Before**:
- Split mode: Multiple `segment_{index}.json` files, each containing multiple segments
- Non-split mode: Multiple `segment_{index}.json` files, each containing single segment

**After**:
- Both modes save to `segment_{index}.json` where index corresponds to audio segment index
- Non-split mode: Single `segment_0000.json` with all segments
- Split mode: Multiple `segment_{0..N-1}.json` files, one per audio segment
- All contain wrapped format: `{index, segments[], language}`
