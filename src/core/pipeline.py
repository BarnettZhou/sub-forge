"""Main workflow orchestration module with checkpoint support"""

import gc
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from src.audio.processor import extract_audio
from src.audio.splitter import (
    cleanup_segments,
    get_audio_duration,
    merge_transcription_results,
    split_audio,
)
from src.config import settings as config
from src.core.progress import ProgressTracker, StepStatus
from src.core.worker import ResumeState, get_resume_state, save_resume_state
from src.speech.recognition import (
    TranscriptionResult,
    release_mlx_memory,
    transcribe,
)
from src.subtitle.generator import generate_bilingual_srt, generate_srt
from src.translate.translator import translate_segments

logger = logging.getLogger(__name__)

# Progress step names
STEP_GET_AUDIO = "get_audio"
STEP_TRANSCRIBE = "transcribe"
STEP_TRANSLATE = "translate"
STEP_GENERATE_SRT = "generate_srt"


def should_split_audio(
    duration: float,
    model: str | None,
    memory_threshold_ratio: float = 0.6,
    force_split: bool = False,
) -> tuple[bool, int, str]:
    """
    Decide whether to split audio based on system memory and duration.
    
    Args:
        duration: Audio duration in seconds
        model: Whisper model name
        memory_threshold_ratio: Memory threshold ratio
        force_split: Force audio splitting (for testing)
    
    Returns: (should_split, num_segments, reason)
    """
    import psutil
    
    # Force split for testing
    if force_split:
        target_segment_duration = 60  # 1 minute segments for short testing
        num_segments = max(2, int(duration / target_segment_duration))
        num_segments = min(num_segments, 20)
        return True, num_segments, f"Forced split into {num_segments} segments for testing"
    
    total_memory_gb = psutil.virtual_memory().total / (1024**3)
    
    # Conservative thresholds based on actual usage
    if total_memory_gb >= 32 and duration <= 3600:  # 32GB+, <=60min
        return False, 0, f"Memory {total_memory_gb:.1f}GB >= 32GB, audio {duration/60:.0f}min <= 60min"
    if total_memory_gb >= 16 and duration <= 1800:  # 16GB+, <=30min
        return False, 0, f"Memory {total_memory_gb:.1f}GB >= 16GB, audio {duration/60:.0f}min <= 30min"
    
    # Need to split - calculate optimal segment count
    target_segment_duration = 300  # 5 minutes
    num_segments = max(2, int(duration / target_segment_duration))
    num_segments = min(num_segments, 20)  # Max 20 segments
    
    reason = f"Memory {total_memory_gb:.1f}GB, audio {duration/60:.0f}min, split into {num_segments} segments"
    return True, num_segments, reason


def process_with_resume(
    file_path: str | Path,
    target_lang: str = "zh",
    output_dir: str | Path | None = None,
    progress_callback: Callable | None = None,
    model: str | None = None,
    source_hint: str | None = None,
    force_restart: bool = False,
    force_split: bool = False,
) -> dict:
    """
    Main workflow with checkpoint support for resume capability.
    
    Args:
        file_path: Input video/audio file
        target_lang: Target language for translation
        output_dir: Output directory (uses timestamp if not provided)
        progress_callback: Callback for progress updates
        model: Whisper model name
        source_hint: Source language hint
        force_restart: Force restart from beginning
        force_split: Force audio splitting for testing
    
    Returns:
        Dictionary with output file paths and metadata
    """
    file_path = Path(file_path)
    
    # Setup output directory with timestamp
    if output_dir is None:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("./output") / timestamp
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize progress tracker
    tracker = ProgressTracker(output_dir)
    
    # Check for existing task to resume
    if not force_restart:
        state = get_resume_state(output_dir)
        if state and state.can_resume():
            logger.info(f"Resuming task from {output_dir}")
            if progress_callback:
                progress_callback("resume", message=f"Resuming from {state.last_step}")
            return _resume_from_state(state, tracker, progress_callback, target_lang, force_split)
    
    # Fresh start - save initial state
    state = ResumeState(
        input_file=str(file_path.absolute()),
        output_dir=str(output_dir.absolute()),
        target_lang=target_lang,
        source_hint=source_hint,
        model=model or config.whisper.model,
    )
    save_resume_state(output_dir, state)
    
    # Execute pipeline with checkpoints
    try:
        # Step 1: Get audio file
        audio_path, duration, source_lang = _step_get_audio(
            file_path, tracker, progress_callback, state
        )
        
        # Step 2: Transcribe audio
        segments, source_lang = _step_transcribe(
            audio_path, duration, tracker, progress_callback, state, model, source_hint, force_split
        )
        
        # Step 3: Translate segments
        translated = _step_translate(
            segments, target_lang, source_lang, tracker, progress_callback, state
        )
        
        # Step 4: Generate SRT files
        output_files = _step_generate_srt(
            translated, tracker, progress_callback, state
        )
        
        return {
            "success": True,
            "output_dir": str(output_dir),
            "output_files": output_files,
            "segment_count": len(segments),
            "source_language": source_lang,
            "target_language": target_lang,
        }
        
    except Exception as e:
        tracker.log_step("error", StepStatus.FAILED, error=str(e))
        state.mark_failed(str(e))
        save_resume_state(output_dir, state)
        raise


def _step_get_audio(
    file_path: Path,
    tracker: ProgressTracker,
    progress_callback: Callable | None,
    state: ResumeState,
) -> tuple[Path, float, str | None]:
    """Step 1: Extract or get audio file"""
    
    # Check if already completed
    if tracker.is_step_completed(STEP_GET_AUDIO):
        logger.info(f"Step {STEP_GET_AUDIO} already completed, skipping")
        step_data = tracker.get_step_data(STEP_GET_AUDIO)
        audio_path = Path(step_data["audio_path"])
        duration = step_data["duration"]
        source_lang = step_data.get("source_language")
        
        # Update state
        state.audio_path = str(audio_path)
        state.duration = duration
        state.source_language = source_lang
        save_resume_state(Path(state.output_dir), state)
        
        if progress_callback:
            progress_callback(STEP_GET_AUDIO, status="completed", duration=duration)
        
        return audio_path, duration, source_lang
    
    # Execute
    tracker.log_step(STEP_GET_AUDIO, StepStatus.IN_PROGRESS)
    if progress_callback:
        progress_callback(STEP_GET_AUDIO, status="started")
    
    try:
        if file_path.suffix.lower() in ['.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v']:
            # Extract audio from video
            audio_path = tracker.output_dir / "audio.wav"
            if progress_callback:
                progress_callback("extract_audio", status="started")
            extract_audio(str(file_path), str(audio_path))
            if progress_callback:
                progress_callback("extract_audio", status="completed")
        else:
            # Use audio file directly
            audio_path = file_path
        
        duration = get_audio_duration(str(audio_path))
        
        # Log completion
        tracker.log_step(
            STEP_GET_AUDIO,
            StepStatus.COMPLETED,
            audio_path=str(audio_path),
            duration=duration,
        )
        
        # Update state
        state.audio_path = str(audio_path)
        state.duration = duration
        save_resume_state(Path(state.output_dir), state)
        
        if progress_callback:
            progress_callback(STEP_GET_AUDIO, status="completed", duration=duration)
        
        return audio_path, duration, None
        
    except Exception as e:
        tracker.log_step(STEP_GET_AUDIO, StepStatus.FAILED, error=str(e))
        raise


def _step_transcribe(
    audio_path: Path,
    duration: float,
    tracker: ProgressTracker,
    progress_callback: Callable | None,
    state: ResumeState,
    model: str | None,
    source_hint: str | None,
    force_split: bool = False,
) -> tuple[list[dict], str]:
    """Step 2: Transcribe audio with checkpointing"""
    
    # Check if already completed
    if tracker.is_step_completed(STEP_TRANSCRIBE):
        logger.info(f"Step {STEP_TRANSCRIBE} already completed, loading from cache")
        segments = tracker.get_transcribed_segments()
        step_data = tracker.get_step_data(STEP_TRANSCRIBE)
        source_lang = step_data.get("source_language", source_hint or "ja")
        
        if segments:
            state.transcription_done = True
            state.segments_count = len(segments)
            state.source_language = source_lang
            save_resume_state(Path(state.output_dir), state)
            
            if progress_callback:
                progress_callback(STEP_TRANSCRIBE, status="completed_from_cache", count=len(segments))
            
            return segments, source_lang
    
    # Check for partial progress
    segments_dir = tracker.output_dir / "segments"
    existing_segment_data = []
    if segments_dir.exists():
        segment_files = sorted(segments_dir.glob("segment_*.json"))
        for seg_file in segment_files:
            with open(seg_file, "r", encoding="utf-8") as f:
                existing_segment_data.append(json.load(f))
        if existing_segment_data:
            logger.info(f"Found {len(existing_segment_data)} existing segments")
    
    # Execute transcription
    tracker.log_step(STEP_TRANSCRIBE, StepStatus.IN_PROGRESS, total_segments=0)
    if progress_callback:
        progress_callback(STEP_TRANSCRIBE, status="started")
    
    model_name = model or config.whisper.model
    source_lang = source_hint
    
    # Extract actual segments from segment data (format: {index, segments, language})
    all_segments = []
    for seg_data in existing_segment_data:
        if isinstance(seg_data, dict) and "segments" in seg_data:
            all_segments.extend(seg_data["segments"])
        elif isinstance(seg_data, list):
            all_segments.extend(seg_data)
    
    try:
        # Check if we need to split audio
        should_split, num_segments, reason = should_split_audio(duration, model_name, force_split=force_split)
        
        if should_split and num_segments > 1:
            logger.info(f"Splitting audio: {reason}")
            if progress_callback:
                progress_callback("split_audio", reason=reason, segments=num_segments)
            
            # Split audio
            # Calculate segment length to get desired number of segments
            segment_length = duration / num_segments
            audio_segments_dir = tracker.output_dir / "audio_segments"
            segment_files = split_audio(
                str(audio_path), 
                str(audio_segments_dir),
                segment_length=segment_length,
                overlap=20.0,
            )
            total_segments = len(segment_files)
            
            tracker.log_step(
                STEP_TRANSCRIBE,
                StepStatus.IN_PROGRESS,
                total_segments=total_segments,
                split=True,
            )
            
            # Process each segment starting from where we left off
            start_index = len(existing_segment_data)
            for i, seg_file in enumerate(segment_files[start_index:], start=start_index):
                if progress_callback:
                    progress_callback(
                        "transcribe_segment",
                        current=i + 1,
                        total=total_segments,
                        status="started"
                    )
                
                result = transcribe(
                    seg_file["file_path"],
                    model=model_name,
                    language=source_hint,
                    release_memory=True,
                )
                
                # Adjust timestamps
                offset = i * (duration / num_segments)
                for seg in result["segments"]:
                    seg["start"] += offset
                    seg["end"] += offset
                
                # Save segment immediately
                segment_data = {
                    "index": i,
                    "segments": result["segments"],
                    "language": result["language"],
                }
                tracker.save_transcribed_segment(i, segment_data)
                all_segments.extend(result["segments"])
                
                # Update source language
                if source_lang is None:
                    source_lang = result["language"]
                
                # Update progress
                tracker.log_step(
                    STEP_TRANSCRIBE,
                    StepStatus.IN_PROGRESS,
                    current_segment=i + 1,
                    total_segments=total_segments,
                )
                
                if progress_callback:
                    progress_callback(
                        "transcribe_segment",
                        current=i + 1,
                        total=total_segments,
                        status="completed"
                    )
            
            # Cleanup temporary audio segment files
            cleanup_segments(segment_files)
            
        else:
            # Process whole audio
            logger.info(f"Processing audio as single file: {reason}")
            
            result = transcribe(
                str(audio_path),
                model=model_name,
                language=source_hint,
                release_memory=True,
            )
            
            all_segments = result["segments"]
            source_lang = result.get("language") or source_hint or "ja"
            
            # Save as single segment file (consistent with split mode)
            tracker.save_transcribed_segment(0, {
                "index": 0,
                "segments": all_segments,
                "language": source_lang,
            })
        
        # Release Whisper memory before translation
        release_mlx_memory()
        gc.collect()
        
        # Save combined transcription
        transcription_file = tracker.output_dir / "segments" / "transcription.json"
        transcription_file.parent.mkdir(exist_ok=True)
        with open(transcription_file, "w", encoding="utf-8") as f:
            json.dump(all_segments, f, ensure_ascii=False, indent=2)
        
        # Log completion
        tracker.log_step(
            STEP_TRANSCRIBE,
            StepStatus.COMPLETED,
            segment_count=len(all_segments),
            source_language=source_lang,
        )
        
        # Update state
        state.transcription_done = True
        state.segments_count = len(all_segments)
        state.source_language = source_lang
        save_resume_state(Path(state.output_dir), state)
        
        if progress_callback:
            progress_callback(STEP_TRANSCRIBE, status="completed", count=len(all_segments))
        
        return all_segments, source_lang
        
    except Exception as e:
        tracker.log_step(STEP_TRANSCRIBE, StepStatus.FAILED, error=str(e))
        raise


def _step_translate(
    segments: list[dict],
    target_lang: str,
    source_lang: str,
    tracker: ProgressTracker,
    progress_callback: Callable | None,
    state: ResumeState,
) -> list[dict]:
    """Step 3: Translate segments with incremental caching"""
    import json
    
    # Check if already completed
    if tracker.is_step_completed(STEP_TRANSLATE):
        logger.info(f"Step {STEP_TRANSLATE} already completed, loading from cache")
        translated = tracker.get_translated_segments()
        if translated:
            state.translation_done = True
            save_resume_state(Path(state.output_dir), state)
            
            if progress_callback:
                progress_callback(STEP_TRANSLATE, status="completed_from_cache", count=len(translated))
            
            return translated
    
    # Check for partial progress
    existing_translated = tracker.get_translated_segments() or []
    start_index = len(existing_translated)
    
    if start_index > 0:
        logger.info(f"Resuming translation from segment {start_index}")
        if progress_callback:
            progress_callback(STEP_TRANSLATE, status="resuming", from_segment=start_index)
    
    # Get remaining segments to translate
    remaining_segments = segments[start_index:]
    
    if not remaining_segments:
        # All done
        tracker.log_step(STEP_TRANSLATE, StepStatus.COMPLETED, segment_count=len(existing_translated))
        state.translation_done = True
        save_resume_state(Path(state.output_dir), state)
        return existing_translated
    
    # Execute translation
    tracker.log_step(
        STEP_TRANSLATE,
        StepStatus.IN_PROGRESS,
        total_segments=len(segments),
        completed_segments=start_index,
    )
    if progress_callback:
        progress_callback(STEP_TRANSLATE, status="started", total=len(segments), remaining=len(remaining_segments))
    
    try:
        # Use config batch sizes
        batch_size = config.translation.batch_size
        context_window = config.translation.context_window
        
        # Prepare segments with context for resume
        def translate_with_checkpoint(
            segs: list[dict],
            batch_sz: int,
            ctx_win: int,
            callback: Callable | None = None,
        ) -> list[dict]:
            """Translate with per-batch checkpointing"""
            from src.translate.translator import translate_text
            
            results = existing_translated.copy()
            total = len(segs) + start_index
            
            # Reconstruct context from existing translations
            context = []
            for t in existing_translated[-ctx_win:]:
                context.append({
                    "id": t.get("id", -1),
                    "start": t.get("start", 0),
                    "end": t.get("end", 0),
                    "original": t.get("original", ""),
                    "translated": t.get("translated", ""),
                })
            
            for i in range(0, len(segs), batch_sz):
                batch = segs[i:i + batch_sz]
                batch_num = (start_index + i) // batch_sz + 1
                total_batches = (total + batch_sz - 1) // batch_sz
                
                # Translate batch with context
                def log_callback(batch_num, sys_prompt, user_prompt, response):
                    tracker.save_translate_log(batch_num, sys_prompt, user_prompt, response)
                
                batch_results = translate_segments(
                    batch,
                    target_lang=target_lang,
                    source_lang=source_lang,
                    batch_size=batch_sz,
                    context_window=ctx_win,
                    progress_callback=None,  # We handle progress manually
                    existing_context=context,
                    log_callback=log_callback,
                )
                
                results.extend(batch_results)
                
                # Save checkpoint after each batch
                tracker.save_translated_batch(batch_results, append=True)
                
                # Update context
                context = context[-ctx_win:] + [
                    {
                        "id": r.get("id", -1),
                        "start": r.get("start", 0),
                        "end": r.get("end", 0),
                        "original": r.get("original", ""),
                        "translated": r.get("translated", ""),
                    }
                    for r in batch_results
                ]
                
                # Update progress
                current_count = len(results)
                tracker.log_step(
                    STEP_TRANSLATE,
                    StepStatus.IN_PROGRESS,
                    current_segment=current_count,
                    total_segments=total,
                    batch_num=batch_num,
                    total_batches=total_batches,
                )
                
                if callback:
                    callback(current_count, total, batch_num, total_batches)
                
                # Update state
                state.translated_count = current_count
                save_resume_state(Path(state.output_dir), state)
            
            return results
        
        def progress_wrapper(current, total, batch_num, total_batches):
            if progress_callback:
                progress_callback(
                    "translate_batch",
                    current=current,
                    total=total,
                    batch_num=batch_num,
                    total_batches=total_batches,
                )
        
        translated = translate_with_checkpoint(
            remaining_segments,
            batch_size,
            context_window,
            callback=progress_wrapper,
        )
        
        # Log completion
        tracker.log_step(
            STEP_TRANSLATE,
            StepStatus.COMPLETED,
            segment_count=len(translated),
        )
        
        # Update state
        state.translation_done = True
        save_resume_state(Path(state.output_dir), state)
        
        if progress_callback:
            progress_callback(STEP_TRANSLATE, status="completed", count=len(translated))
        
        return translated
        
    except Exception as e:
        tracker.log_step(STEP_TRANSLATE, StepStatus.FAILED, error=str(e))
        raise


def _step_generate_srt(
    translated: list[dict],
    tracker: ProgressTracker,
    progress_callback: Callable | None,
    state: ResumeState,
) -> dict:
    """Step 4: Generate SRT files"""
    
    # Check if already completed
    if tracker.is_step_completed(STEP_GENERATE_SRT):
        logger.info(f"Step {STEP_GENERATE_SRT} already completed")
        step_data = tracker.get_step_data(STEP_GENERATE_SRT)
        
        state.srt_generated = True
        save_resume_state(Path(state.output_dir), state)
        
        if progress_callback:
            progress_callback(STEP_GENERATE_SRT, status="completed_from_cache")
        
        return step_data.get("output_files", {})
    
    # Execute
    tracker.log_step(STEP_GENERATE_SRT, StepStatus.IN_PROGRESS)
    if progress_callback:
        progress_callback(STEP_GENERATE_SRT, status="started")
    
    try:
        output_dir = tracker.output_dir
        
        # Original language SRT
        srt_original = output_dir / "subtitles_original.srt"
        generate_srt(translated, str(srt_original), text_key="original")
        
        # Translated SRT
        srt_translated = output_dir / "subtitles_translated.srt"
        
        # Translated SRT - use translated key directly
        generate_srt(translated, str(srt_translated), text_key="translated")
        
        # Bilingual SRT
        srt_bilingual = output_dir / "subtitles_bilingual.srt"
        generate_bilingual_srt(translated, str(srt_bilingual))
        
        output_files = {
            "srt_original": str(srt_original),
            "srt_translated": str(srt_translated),
            "srt_bilingual": str(srt_bilingual),
        }
        
        # Log completion
        tracker.log_step(
            STEP_GENERATE_SRT,
            StepStatus.COMPLETED,
            output_files=output_files,
        )
        
        # Update state - mark as completed
        state.srt_generated = True
        state.mark_completed()
        save_resume_state(Path(state.output_dir), state)
        
        if progress_callback:
            progress_callback(STEP_GENERATE_SRT, status="completed", files=output_files)
        
        return output_files
        
    except Exception as e:
        tracker.log_step(STEP_GENERATE_SRT, StepStatus.FAILED, error=str(e))
        raise


def _resume_from_state(
    state: ResumeState,
    tracker: ProgressTracker,
    progress_callback: Callable | None,
    target_lang: str,
    force_split: bool = False,
) -> dict:
    """Resume pipeline from saved state"""
    
    logger.info(f"Resuming from step: {state.last_step}")
    
    # Determine where to resume
    if not state.transcription_done:
        # Resume from transcription
        if state.audio_path:
            audio_path = Path(state.audio_path)
            duration = state.duration or get_audio_duration(str(audio_path))
            
            segments, source_lang = _step_transcribe(
                audio_path,
                duration,
                tracker,
                progress_callback,
                state,
                state.model,
                state.source_hint,
                force_split,
            )
            
            translated = _step_translate(
                segments, target_lang, source_lang, tracker, progress_callback, state
            )
            
            output_files = _step_generate_srt(translated, tracker, progress_callback, state)
            
            return {
                "success": True,
                "output_dir": state.output_dir,
                "output_files": output_files,
                "segment_count": len(segments),
                "source_language": source_lang,
                "target_language": target_lang,
                "resumed": True,
            }
    
    elif not state.translation_done:
        # Resume from translation
        segments = tracker.get_transcribed_segments()
        if not segments:
            raise RuntimeError("Cannot resume: no transcribed segments found")
        
        source_lang = state.source_language or "ja"
        
        translated = _step_translate(
            segments, target_lang, source_lang, tracker, progress_callback, state
        )
        
        output_files = _step_generate_srt(translated, tracker, progress_callback, state)
        
        return {
            "success": True,
            "output_dir": state.output_dir,
            "output_files": output_files,
            "segment_count": len(segments),
            "source_language": source_lang,
            "target_language": target_lang,
            "resumed": True,
        }
    
    elif not state.srt_generated:
        # Resume from SRT generation
        translated = tracker.get_translated_segments()
        if not translated:
            raise RuntimeError("Cannot resume: no translated segments found")
        
        output_files = _step_generate_srt(translated, tracker, progress_callback, state)
        
        return {
            "success": True,
            "output_dir": state.output_dir,
            "output_files": output_files,
            "resumed": True,
        }
    
    else:
        # Task already completed
        step_data = tracker.get_step_data(STEP_GENERATE_SRT)
        return {
            "success": True,
            "output_dir": state.output_dir,
            "output_files": step_data.get("output_files", {}),
            "already_completed": True,
        }
