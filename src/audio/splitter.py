"""Audio splitting module - split long audio into multiple segments"""

import subprocess
from pathlib import Path
from typing import TypedDict


class AudioSegment(TypedDict):
    """Audio segment info"""
    index: int
    file_path: str
    start_time: float  # Start time in original audio (seconds)
    end_time: float    # End time in original audio (seconds)
    duration: float    # Segment duration


def get_audio_duration(audio_path: str | Path) -> float:
    """Get audio duration (seconds)"""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return float(result.stdout.strip())


def split_audio(
    audio_path: str | Path,
    output_dir: str | Path,
    segment_length: float = 300.0,  # 5 minutes per segment
    overlap: float = 20.0,          # 20 seconds overlap
    max_segments: int | None = None
) -> list[AudioSegment]:
    """Split audio into multiple segments
    
    Args:
        audio_path: Input audio file path
        output_dir: Output directory
        segment_length: Target length per segment (seconds), default 5 min
        overlap: Overlap time between adjacent segments (seconds), default 20s
        max_segments: Maximum number of segments (for testing)
        
    Returns:
        List of audio segment information
        
    Example:
        >>> segments = split_audio("long.mp3", "output/split", segment_length=300, overlap=20)
        >>> # For 600s audio, you get:
        >>> # - Segment 0: 0-320s (0-300s content + 20s overlap)
        >>> # - Segment 1: 280-600s (280-600s content, includes 20s overlap from previous)
    """
    audio_path = Path(audio_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get total audio duration
    total_duration = get_audio_duration(audio_path)
    
    if total_duration <= segment_length:
        # No need to split
        return [{
            "index": 0,
            "file_path": str(audio_path),
            "start_time": 0.0,
            "end_time": total_duration,
            "duration": total_duration
        }]
    
    segments = []
    segment_index = 0
    current_start = 0.0
    
    while current_start < total_duration and (max_segments is None or segment_index < max_segments):
        # Calculate segment boundaries
        segment_end = min(current_start + segment_length + overlap, total_duration)
        actual_start = max(0, current_start - overlap) if segment_index > 0 else current_start
        
        # Generate output filename
        segment_filename = f"segment_{segment_index:04d}.wav"
        segment_path = output_dir / segment_filename
        
        # Use ffmpeg to extract segment
        cmd = [
            "ffmpeg",
            "-y",  # Overwrite
            "-i", str(audio_path),
            "-ss", str(actual_start),
            "-t", str(segment_end - actual_start),
            "-c", "copy",  # Copy codec, no re-encode
            str(segment_path)
        ]
        
        subprocess.run(cmd, check=True, capture_output=True)
        
        segments.append({
            "index": segment_index,
            "file_path": str(segment_path),
            "start_time": current_start,
            "end_time": min(current_start + segment_length, total_duration),
            "duration": min(current_start + segment_length, total_duration) - current_start
        })
        
        # Move to next segment (subtract overlap)
        current_start += segment_length
        segment_index += 1
    
    return segments


def merge_transcription_results(
    results: list[tuple[AudioSegment, dict]],
    overlap: float = 20.0
) -> dict:
    """Merge transcription results from multiple segments
    
    Args:
        results: List of (segment_info, transcription_result) tuples
        overlap: Overlap time between segments (seconds)
        
    Returns:
        Merged transcription result
    """
    # Sort by segment index
    results.sort(key=lambda x: x[0]["index"])
    
    all_segments = []
    segment_id = 0
    
    for i, (seg_info, result) in enumerate(results):
        for segment in result.get("segments", []):
            # Calculate actual timestamp (add segment offset)
            actual_start = seg_info["start_time"] + segment["start"]
            actual_end = seg_info["start_time"] + segment["end"]
            
            # Skip overlapping parts (except for first segment)
            if i > 0 and actual_start < seg_info["start_time"] + overlap:
                continue
            
            all_segments.append({
                "id": segment_id,
                "start": actual_start,
                "end": actual_end,
                "text": segment["text"].strip()
            })
            segment_id += 1
    
    # Merge text
    full_text = " ".join(seg["text"] for seg in all_segments)
    
    # Use language from first result
    language = results[0][1].get("language", "unknown") if results else "unknown"
    
    return {
        "text": full_text,
        "language": language,
        "segments": all_segments
    }


def cleanup_segments(segments: list[AudioSegment]):
    """Clean up temporary audio files
    
    Args:
        segments: List of segment information
    """
    for seg in segments:
        try:
            Path(seg["file_path"]).unlink(missing_ok=True)
        except Exception:
            pass  # Ignore cleanup errors
