"""SRT subtitle generation module"""

from pathlib import Path
from typing import TypedDict


class SRTSegment(TypedDict):
    """SRT segment"""
    id: int
    start: float
    end: float
    text: str


def format_time(seconds: float) -> str:
    """将秒数格式化为 SRT 时间戳格式 (HH:MM:SS,mmm)
    
    Args:
        seconds: 秒数
        
    Returns:
        格式化的时间字符串，如 "00:01:23,456"
        
    Example:
        >>> format_time(83.456)
        '00:01:23,456'
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def generate_srt_content(segments: list[SRTSegment]) -> str:
    """生成 SRT 格式内容
    
    Args:
        segments: 片段列表，每个包含 id, start, end, text
        
    Returns:
        SRT 格式字符串
        
    Example:
        >>> segments = [
        ...     {"id": 1, "start": 0.0, "end": 4.0, "text": "Hello"}
        ... ]
        >>> print(generate_srt_content(segments))
        1
        00:00:00,000 --> 00:00:04,000
        Hello
    """
    lines = []
    
    for seg in segments:
        # 序号
        lines.append(str(seg["id"] + 1))  # SRT 从 1 开始
        
        # 时间轴
        start_str = format_time(seg["start"])
        end_str = format_time(seg["end"])
        lines.append(f"{start_str} --> {end_str}")
        
        # 文本
        lines.append(seg["text"])
        
        # 空行
        lines.append("")
    
    return "\n".join(lines)


def generate_srt(
    segments: list[dict],
    output_path: str | Path,
    text_key: str = "text"
) -> Path:
    """生成 SRT 字幕文件
    
    Args:
        segments: 片段列表
        output_path: Output file path
        text_key: 文本字段名，默认为 "text"
        
    Returns:
        输出文件路径
        
    Example:
        >>> segments = [
        ...     {"id": 0, "start": 0.0, "end": 4.0, "text": "Hello"}
        ... ]
        >>> generate_srt(segments, "output.srt")
        Path('output.srt')
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 转换为 SRT 格式
    srt_segments: list[SRTSegment] = []
    for seg in segments:
        srt_segments.append({
            "id": seg["id"],
            "start": seg["start"],
            "end": seg["end"],
            "text": seg[text_key]
        })
    
    # 生成内容
    content = generate_srt_content(srt_segments)
    
    # 保存文件
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    
    return output_path


def generate_bilingual_srt(
    segments: list[dict],
    output_path: str | Path,
    original_key: str = "original",
    translated_key: str = "translated",
    mode: str = "line_by_line"
) -> Path:
    """生成双语 SRT 字幕文件
    
    Args:
        segments: 片段列表，每个包含原文和译文
        output_path: 输出文件路径
        original_key: 原文字段名
        translated_key: 译文字段名
        mode: 显示模式
            - "line_by_line": 原文和译文各占一行
            - "original_first": original text on top, translation on bottom
            - "translated_first": translation on top, original text on bottom
            
    Returns:
        输出文件路径
        
    Example:
        >>> segments = [
        ...     {"id": 0, "start": 0.0, "end": 4.0, 
        ...      "original": "Hello", "translated": "Bonjour"}
        ... ]
        >>> generate_bilingual_srt(segments, "bilingual.srt")
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    srt_segments: list[SRTSegment] = []
    
    for seg in segments:
        original = seg.get(original_key, "").strip()
        translated = seg.get(translated_key, "").strip()
        
        if mode == "line_by_line":
            text = f"{original}\n{translated}"
        elif mode == "original_first":
            text = f"{original}\n{translated}"
        elif mode == "translated_first":
            text = f"{translated}\n{original}"
        else:
            text = f"{original}\n{translated}"
        
        srt_segments.append({
            "id": seg["id"],
            "start": seg["start"],
            "end": seg["end"],
            "text": text
        })
    
    content = generate_srt_content(srt_segments)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    
    return output_path


def srt_to_segments(srt_path: str | Path) -> list[SRTSegment]:
    """解析 SRT 文件为片段列表
    
    Args:
        srt_path: SRT 文件路径
        
    Returns:
        片段列表
        
    Example:
        >>> segments = srt_to_segments("input.srt")
        >>> for seg in segments:
        ...     print(f"[{seg['start']}] {seg['text']}")
    """
    srt_path = Path(srt_path)
    
    with open(srt_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    segments: list[SRTSegment] = []
    
    # 按空行分割块
    blocks = content.strip().split("\n\n")
    
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        
        # 第一行是序号
        try:
            seg_id = int(lines[0]) - 1  # 转为 0-based
        except ValueError:
            continue
        
        # 第二行是时间轴
        time_line = lines[1]
        if " --> " not in time_line:
            continue
        
        start_str, end_str = time_line.split(" --> ")
        start = parse_time(start_str)
        end = parse_time(end_str)
        
        # 剩余行是文本
        text = "\n".join(lines[2:])
        
        segments.append({
            "id": seg_id,
            "start": start,
            "end": end,
            "text": text
        })
    
    return segments


def parse_time(time_str: str) -> float:
    """解析 SRT 时间戳为秒数
    
    Args:
        time_str: 时间字符串，如 "00:01:23,456"
        
    Returns:
        秒数
        
    Example:
        >>> parse_time("00:01:23,456")
        83.456
    """
    # 支持 , 或 . 作为毫秒分隔符
    time_str = time_str.replace(".", ",")
    
    parts = time_str.split(":")
    hours = int(parts[0])
    minutes = int(parts[1])
    secs_millis = parts[2].split(",")
    seconds = int(secs_millis[0])
    millis = int(secs_millis[1]) if len(secs_millis) > 1 else 0
    
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def merge_short_segments(
    segments: list[SRTSegment],
    min_duration: float = 1.0,
    max_chars: int = 40
) -> list[SRTSegment]:
    """合并过短的片段，优化字幕显示
    
    Args:
        segments: 原始片段列表
        min_duration: 最小持续时间（秒）
        max_chars: 最大字符数，超过则强制分割
        
    Returns:
        合并后的片段列表
    """
    if not segments:
        return []
    
    merged: list[SRTSegment] = []
    current = segments[0].copy()
    
    for seg in segments[1:]:
        duration = seg["end"] - seg["start"]
        combined_text = current["text"] + " " + seg["text"]
        
        # 如果当前片段太短，且合并后字符数不超限，则合并
        if duration < min_duration and len(combined_text) <= max_chars:
            current["end"] = seg["end"]
            current["text"] = combined_text
        else:
            merged.append(current)
            current = seg.copy()
    
    merged.append(current)
    
    # 重新编号
    for i, seg in enumerate(merged):
        seg["id"] = i
    
    return merged
