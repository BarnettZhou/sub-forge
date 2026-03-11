"""Progress tracking and resume support module"""

import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TypedDict


class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class ProgressStep(TypedDict):
    step: str
    status: str
    timestamp: str
    details: dict


class ProgressTracker:
    """Track and manage task progress with resume support"""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.progress_file = self.output_dir / "progress.log"
        self.state_file = self.output_dir / "state.json"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load existing state if any
        self.state = self._load_state()
        self.steps: list[ProgressStep] = self._load_progress()
    
    def _load_state(self) -> dict:
        """Load persisted state"""
        if self.state_file.exists():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {}
    
    def _load_progress(self) -> list[ProgressStep]:
        """Load progress log"""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, "r", encoding="utf-8") as f:
                    return [json.loads(line) for line in f if line.strip()]
            except (json.JSONDecodeError, IOError):
                pass
        return []
    
    def _save_state(self):
        """Persist current state"""
        with open(self.state_file, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)
    
    def log_step(self, step: str, status: StepStatus, **details):
        """Log a progress step"""
        entry: ProgressStep = {
            "step": step,
            "status": status.value,
            "timestamp": datetime.now().isoformat(),
            "details": details
        }
        self.steps.append(entry)
        
        # Append to log file
        with open(self.progress_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        
        # Update state
        self.state[step] = {
            "status": status.value,
            "timestamp": entry["timestamp"],
            **details
        }
        self._save_state()
    
    def is_step_completed(self, step: str) -> bool:
        """Check if a step is already completed"""
        return self.state.get(step, {}).get("status") == StepStatus.COMPLETED.value
    
    def get_step_data(self, step: str) -> dict | None:
        """Get data from a completed step"""
        return self.state.get(step)
    
    def get_transcribed_segments(self) -> list[dict] | None:
        """Get already transcribed segments from cache"""
        segments_file = self.output_dir / "segments" / "transcription.json"
        if segments_file.exists():
            try:
                with open(segments_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return None
    
    def save_transcribed_segment(self, index: int, segment_data: dict):
        """Save a single transcribed segment"""
        segments_dir = self.output_dir / "segments"
        segments_dir.mkdir(exist_ok=True)
        
        segment_file = segments_dir / f"segment_{index:04d}.json"
        with open(segment_file, "w", encoding="utf-8") as f:
            json.dump(segment_data, f, ensure_ascii=False, indent=2)
    
    def get_translated_segments(self) -> list[dict] | None:
        """Get already translated segments from cache"""
        cache_file = self.output_dir / "translate.cache"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return None
    
    def save_translated_batch(self, segments: list[dict], append: bool = True):
        """Save translated batch incrementally"""
        cache_file = self.output_dir / "translate.cache"
        
        if append and cache_file.exists():
            existing = self.get_translated_segments() or []
            existing.extend(segments)
            data = existing
        else:
            data = segments
        
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def save_translate_log(self, batch_num: int, system_prompt: str, user_prompt: str, response: str):
        """Save translation request/response log for debugging"""
        log_dir = self.output_dir / "translate_log"
        log_dir.mkdir(exist_ok=True)
        
        # Find next available sequence number (avoid overwriting)
        existing_files = list(log_dir.glob("chat_*.md"))
        if existing_files:
            max_seq = max(int(f.stem.split("_")[1]) for f in existing_files)
            seq_num = max_seq + 1
        else:
            seq_num = 1
        
        log_file = log_dir / f"chat_{seq_num:04d}.md"
        
        content = f"""# Translation Batch {batch_num}

## System Prompt

```
{system_prompt}
```

## User Prompt

```
{user_prompt}
```

## Model Response

```
{response}
```
"""
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(content)


def check_existing_task(output_dir: Path) -> ProgressTracker | None:
    """Check if there's an existing task that can be resumed"""
    if not output_dir.exists():
        return None
    
    progress_file = output_dir / "progress.log"
    if not progress_file.exists():
        return None
    
    tracker = ProgressTracker(output_dir)
    
    # Check if task is already completed
    if tracker.is_step_completed("generate_srt"):
        return None  # Task fully completed, start fresh
    
    return tracker
