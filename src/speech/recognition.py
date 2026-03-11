"""Speech recognition module - using mlx-whisper"""

import json
from pathlib import Path
from typing import TypedDict

import mlx_whisper

from src.config import settings
from src.utils import release_mlx_memory, print_memory_info


class Segment(TypedDict):
    """Speech recognition segment"""
    id: int
    start: float
    end: float
    text: str


class TranscriptionResult(TypedDict):
    """Speech recognition result"""
    text: str
    segments: list[Segment]
    language: str


def transcribe(
    audio_path: str | Path,
    model: str | None = None,
    language: str | None = None,
    verbose: bool = False,
    release_memory: bool = True
) -> TranscriptionResult:
    """Recognize speech text in audio
    
    Args:
        audio_path: 音频文件路径
        model: Whisper 模型名称，默认使用配置中的模型
        language: 语言代码 (如 'zh', 'en', 'ja')，None 表示自动检测
        verbose: 是否打印详细信息
        release_memory: 识别完成后是否释放模型内存（默认 True）
        
    Returns:
        Recognition result, containing full text and timestamped segments
        
    Example:
        >>> result = transcribe("audio.wav")
        >>> print(result["text"])
        >>> for seg in result["segments"]:
        ...     print(f"[{seg['start']:.2f} - {seg['end']:.2f}] {seg['text']}")
    """
    audio_path = Path(audio_path)
    
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    # 使用配置默认值
    if model is None:
        model = settings.whisper_model
    
    # 保存用户指定的语言（用于后处理修正）
    user_specified_language = language
    
    if language is None:
        language = settings.whisper_language
    
    # 构建模型路径或名称
    if model.startswith("/") or model.startswith(".") or "/" in model:
        # 传入的是本地路径
        model_path = model
    else:
        # 检查本地模型是否存在 (如 models/whisper-base)
        local_model_path = Path(f"models/whisper-{model}")
        if local_model_path.exists():
            model_path = str(local_model_path)
        else:
            # 使用 HuggingFace Hub 上的预训练模型
            model_path = f"mlx-community/whisper-{model}"
    
    # 调用 mlx-whisper 进行识别
    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model_path,
        language=language,
        verbose=verbose
    )
    
    # 格式化返回结果
    segments: list[Segment] = []
    for i, seg in enumerate(result.get("segments", [])):
        segments.append({
            "id": i,
            "start": float(seg["start"]),
            "end": float(seg["end"]),
            "text": seg["text"].strip()
        })
    
    # 语言检测后处理修正
    detected_language = result.get("language", "unknown")
    
    # 如果用户指定了语言，强制使用用户指定的语言
    if user_specified_language:
        if detected_language != user_specified_language:
            if verbose:
                print(f"⚠️ Language corrected: {detected_language} -> {user_specified_language}")
        detected_language = user_specified_language
    else:
        # 自动修正常见的语言检测错误
        # 基于文本内容判断真实语言
        all_text = result.get("text", "")
        
        # 日语特征检测
        ja_indicators = ['の', 'は', 'が', 'を', 'に', 'へ', 'で', 'と', 'です', 'ます', 'です', 'よう']
        ja_count = sum(1 for c in all_text if '\u3040' <= c <= '\u309f' or '\u30a0' <= c <= '\u30ff')
        
        # 中文特征检测
        zh_indicators = ['的', '了', '是', '我', '你', '他', '在', '有', '这', '个']
        zh_count = sum(1 for c in all_text if '\u4e00' <= c <= '\u9fff')
        
        # 根据字符数量判断
        if ja_count > 10 and detected_language not in ['ja', 'jp']:
            if verbose:
                print(f"⚠️ Language corrected: {detected_language} -> ja (Japanese characters detected)")
            detected_language = 'ja'
        elif zh_count > 10 and detected_language not in ['zh', 'cmn']:
            if verbose:
                print(f"⚠️ Language corrected: {detected_language} -> zh (Chinese characters detected)")
            detected_language = 'zh'
    
    # 释放模型内存
    if release_memory:
        mem_info = release_mlx_memory()
        if verbose:
            print(f"🧠 Memory released: {mem_info['released_mb']:.1f} MB")
    
    return {
        "text": result.get("text", "").strip(),
        "segments": segments,
        "language": detected_language
    }


def transcribe_to_json(
    audio_path: str | Path,
    output_path: str | Path | None = None,
    release_memory: bool = True,
    **kwargs
) -> Path:
    """识别音频并将结果保存为 JSON 文件
    
    Args:
        audio_path: 音频文件路径
        output_path: 输出 JSON 路径，默认为音频同名 .json 文件
        release_memory: 识别完成后是否释放模型内存（默认 True）
        **kwargs: 传递给 transcribe 的其他参数
        
    Returns:
        输出 JSON 文件路径
    """
    audio_path = Path(audio_path)
    
    if output_path is None:
        output_path = audio_path.with_suffix(".json")
    else:
        output_path = Path(output_path)
    
    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 执行识别（传递 release_memory 参数）
    result = transcribe(audio_path, release_memory=release_memory, **kwargs)
    
    # 保存为 JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    return output_path


def format_timestamp(seconds: float) -> str:
    """将秒数格式化为 SRT 时间戳格式 (HH:MM:SS,mmm)
    
    Args:
        seconds: 秒数
        
    Returns:
        格式化的时间字符串
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def segments_to_text(segments: list[Segment], include_timestamps: bool = True) -> str:
    """将片段列表转换为文本
    
    Args:
        segments: 片段列表
        include_timestamps: 是否包含时间戳
        
    Returns:
        格式化文本
    """
    lines = []
    for seg in segments:
        if include_timestamps:
            start_str = format_timestamp(seg["start"])
            end_str = format_timestamp(seg["end"])
            lines.append(f"[{start_str} -> {end_str}] {seg['text']}")
        else:
            lines.append(seg["text"])
    return "\n".join(lines)
