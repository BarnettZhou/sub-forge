"""Audio processing module"""

import subprocess
from pathlib import Path


def extract_audio(video_path: str | Path, output_path: str | Path | None = None) -> Path:
    """Extract audio from video file
    
    Args:
        video_path: Video file path
        output_path: Output audio path, defaults to video name with .wav extension
        
    Returns:
        Output audio file path
    """
    video_path = Path(video_path)
    
    if output_path is None:
        output_path = video_path.with_suffix(".wav")
    else:
        output_path = Path(output_path)
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Use ffmpeg to extract audio
    cmd = [
        "ffmpeg",
        "-y",  # Overwrite output file
        "-i", str(video_path),
        "-vn",  # No video processing
        "-acodec", "pcm_s16le",  # PCM 16bit little-endian
        "-ar", "16000",  # Sample rate 16kHz
        "-ac", "1",  # Mono channel
        str(output_path)
    ]
    
    subprocess.run(cmd, check=True, capture_output=True)
    
    return output_path


def get_audio_duration(audio_path: str | Path) -> float:
    """Get audio duration in seconds
    
    Args:
        audio_path: Audio file path
        
    Returns:
        Audio duration in seconds
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path)
    ]
    
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return float(result.stdout.strip())


def convert_audio_format(
    audio_path: str | Path,
    output_path: str | Path,
    sample_rate: int = 16000,
    channels: int = 1
) -> Path:
    """Convert audio format
    
    Args:
        audio_path: Input audio path
        output_path: Output audio path
        sample_rate: Target sample rate
        channels: Target channel count
        
    Returns:
        Output audio file path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(audio_path),
        "-ar", str(sample_rate),
        "-ac", str(channels),
        str(output_path)
    ]
    
    subprocess.run(cmd, check=True, capture_output=True)
    
    return output_path
