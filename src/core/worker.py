"""Background task executor with resume support"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ResumeState:
    """State for resuming interrupted tasks"""
    
    # Input
    input_file: str = ""
    output_dir: str = ""
    target_lang: str = "zh"
    source_hint: str | None = None
    model: str = ""
    
    # Progress tracking
    audio_path: str | None = None
    duration: float = 0.0
    source_language: str | None = None
    
    # Step completion flags
    transcription_done: bool = False
    segments_count: int = 0
    
    translation_done: bool = False
    translated_count: int = 0
    
    srt_generated: bool = False
    
    # Status
    last_step: str = ""
    status: str = "pending"  # pending, running, completed, failed
    error: str | None = None
    
    def to_dict(self) -> dict:
        return {
            "input_file": self.input_file,
            "output_dir": self.output_dir,
            "target_lang": self.target_lang,
            "source_hint": self.source_hint,
            "model": self.model,
            "audio_path": self.audio_path,
            "duration": self.duration,
            "source_language": self.source_language,
            "transcription_done": self.transcription_done,
            "segments_count": self.segments_count,
            "translation_done": self.translation_done,
            "translated_count": self.translated_count,
            "srt_generated": self.srt_generated,
            "last_step": self.last_step,
            "status": self.status,
            "error": self.error,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "ResumeState":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
    
    def can_resume(self) -> bool:
        """Check if this state allows resuming"""
        if self.status == "completed":
            return False
        if self.status == "failed" and not self.error:
            return False
        return bool(self.input_file and self.output_dir)
    
    def mark_step(self, step: str):
        """Mark current step"""
        self.last_step = step
    
    def mark_completed(self):
        """Mark task as completed"""
        self.status = "completed"
        self.last_step = "completed"
    
    def mark_failed(self, error: str):
        """Mark task as failed"""
        self.status = "failed"
        self.error = error


def get_resume_state(output_dir: Path) -> ResumeState | None:
    """Load resume state from output directory"""
    state_file = output_dir / "resume_state.json"
    if not state_file.exists():
        return None
    
    try:
        with open(state_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ResumeState.from_dict(data)
    except (json.JSONDecodeError, IOError) as e:
        logger.warning(f"Failed to load resume state: {e}")
        return None


def save_resume_state(output_dir: Path, state: ResumeState):
    """Save resume state to output directory"""
    state_file = output_dir / "resume_state.json"
    
    try:
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(state.to_dict(), f, ensure_ascii=False, indent=2)
    except IOError as e:
        logger.warning(f"Failed to save resume state: {e}")
