"""CLI with resume support for video/audio translation workflow"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

from src.core.pipeline import process_with_resume
from src.core.progress import ProgressTracker
from src.core.worker import get_resume_state


def print_colored(text: str, color: str = ""):
    """Print colored text"""
    colors = {
        "green": "\033[92m",
        "yellow": "\033[93m",
        "red": "\033[91m",
        "blue": "\033[94m",
        "cyan": "\033[96m",
        "reset": "\033[0m",
    }
    print(f"{colors.get(color, '')}{text}{colors['reset']}")


def show_progress(step: str, **kwargs):
    """Display progress updates"""
    status = kwargs.get("status", "")
    
    if step == "resume":
        print_colored(f"🔄 {kwargs.get('message', 'Resuming...')}", "cyan")
    
    elif step == "get_audio":
        if status == "started":
            print("⏳ [1/4] Getting audio file...")
        elif status == "completed":
            duration = kwargs.get("duration", 0)
            print_colored(f"   ✓ Audio ready ({duration:.1f}s)", "green")
        elif status == "completed_from_cache":
            print_colored("   ✓ Audio already prepared (from cache)", "green")
    
    elif step == "transcribe":
        if status == "started":
            print("⏳ [2/4] Transcribing audio...")
        elif status == "completed":
            count = kwargs.get("count", 0)
            print_colored(f"   ✓ Transcribed {count} segments", "green")
        elif status == "completed_from_cache":
            count = kwargs.get("count", 0)
            print_colored(f"   ✓ Transcription loaded from cache ({count} segments)", "green")
    
    elif step == "transcribe_segment":
        current = kwargs.get("current", 0)
        total = kwargs.get("total", 0)
        seg_status = kwargs.get("status", "")
        if seg_status == "started":
            sys.stdout.write(f"   Segment {current}/{total}...\r")
            sys.stdout.flush()
        elif seg_status == "completed":
            percent = (current / total) * 100 if total > 0 else 0
            sys.stdout.write(f"   Progress: [{current}/{total}] {percent:.0f}%   \n")
            sys.stdout.flush()
    
    elif step == "translate":
        if status == "started":
            total = kwargs.get("total", 0)
            print(f"⏳ [3/4] Translating {total} segments...")
        elif status == "resuming":
            from_seg = kwargs.get("from_segment", 0)
            print_colored(f"   Resuming from segment {from_seg}", "cyan")
        elif status == "completed":
            count = kwargs.get("count", 0)
            print_colored(f"   ✓ Translated {count} segments", "green")
        elif status == "completed_from_cache":
            count = kwargs.get("count", 0)
            print_colored(f"   ✓ Translation loaded from cache ({count} segments)", "green")
    
    elif step == "translate_batch":
        current = kwargs.get("current", 0)
        total = kwargs.get("total", 0)
        batch_num = kwargs.get("batch_num", 0)
        total_batches = kwargs.get("total_batches", 0)
        percent = (current / total) * 100 if total > 0 else 0
        sys.stdout.write(f"   Progress: [{current}/{total}] Batch {batch_num}/{total_batches} ({percent:.1f}%)\r")
        sys.stdout.flush()
    
    elif step == "generate_srt":
        if status == "started":
            print("⏳ [4/4] Generating SRT files...")
        elif status in ("completed", "completed_from_cache"):
            print_colored("   ✓ SRT files generated", "green")


def process_file(
    input_file: str,
    target_lang: str = "zh",
    source_hint: str | None = None,
    model: str | None = None,
    output_dir: str | None = None,
    force_restart: bool = False,
) -> dict:
    """Process a file with resume support"""
    
    input_path = Path(input_file).resolve()
    if not input_path.exists():
        print_colored(f"❌ Error: File not found: {input_file}", "red")
        sys.exit(1)
    
    # Check for existing task to resume
    if not force_restart and not output_dir:
        # Try to find existing task for this input file
        existing_output = find_existing_task(str(input_path))
        if existing_output:
            print_colored(f"📁 Found existing task: {existing_output}", "cyan")
            state = get_resume_state(existing_output)
            if state and state.can_resume():
                print_colored("🔄 This task can be resumed. Use --resume to continue.", "yellow")
                print(f"   Progress: {get_progress_summary(existing_output)}")
    
    # Determine output directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"./output/{timestamp}"
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📄 Input: {input_path}")
    print(f"📁 Output: {output_path.resolve()}")
    print()
    
    # Process with progress tracking
    start_time = datetime.now()
    
    try:
        result = process_with_resume(
            file_path=input_path,
            target_lang=target_lang,
            output_dir=output_path,
            progress_callback=show_progress,
            model=model,
            source_hint=source_hint,
            force_restart=force_restart,
        )
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        print()
        print_colored("=" * 50, "green")
        if result.get("resumed"):
            print_colored("✅ Processing completed (resumed from checkpoint)!", "green")
        elif result.get("already_completed"):
            print_colored("✅ Task already completed!", "green")
        else:
            print_colored("✅ Processing completed!", "green")
        print_colored("=" * 50, "green")
        print(f"⏱️  Time elapsed: {elapsed:.1f}s")
        print()
        print("📂 Output files:")
        for name, path in result["output_files"].items():
            print(f"   • {name}: {path}")
        
        return result
        
    except Exception as e:
        elapsed = (datetime.now() - start_time).total_seconds()
        print()
        print_colored("=" * 50, "red")
        print_colored(f"❌ Processing failed after {elapsed:.1f}s", "red")
        print_colored("=" * 50, "red")
        print(f"Error: {e}")
        print()
        print_colored("💡 Tip: You can resume this task later by running:", "cyan")
        print(f"   python -m src.cli resume {output_path}")
        raise


def find_existing_task(input_file: str) -> Path | None:
    """Find existing output directory for input file"""
    output_base = Path("./output")
    if not output_base.exists():
        return None
    
    input_file = Path(input_file).resolve()
    
    # Check all timestamped directories
    for task_dir in sorted(output_base.iterdir(), reverse=True):
        if not task_dir.is_dir():
            continue
        
        state_file = task_dir / "resume_state.json"
        if state_file.exists():
            try:
                with open(state_file, "r") as f:
                    state = json.load(f)
                if state.get("input_file") == str(input_file):
                    return task_dir
            except (json.JSONDecodeError, IOError):
                continue
    
    return None


def get_progress_summary(output_dir: Path) -> str:
    """Get a summary of task progress"""
    tracker = ProgressTracker(output_dir)
    
    parts = []
    if tracker.is_step_completed("get_audio"):
        parts.append("✓ audio")
    else:
        parts.append("○ audio")
    
    if tracker.is_step_completed("transcribe"):
        data = tracker.get_step_data("transcribe")
        parts.append(f"✓ transcribe({data.get('segment_count', '?')})")
    else:
        parts.append("○ transcribe")
    
    if tracker.is_step_completed("translate"):
        data = tracker.get_step_data("translate")
        parts.append(f"✓ translate({data.get('segment_count', '?')})")
    else:
        parts.append("○ translate")
    
    if tracker.is_step_completed("generate_srt"):
        parts.append("✓ srt")
    else:
        parts.append("○ srt")
    
    return " ".join(parts)


def list_tasks():
    """List all tasks and their status"""
    output_base = Path("./output")
    if not output_base.exists():
        print("No tasks found")
        return
    
    print("Tasks:")
    print("-" * 80)
    print(f"{'Directory':<25} {'Status':<12} {'Input':<40}")
    print("-" * 80)
    
    for task_dir in sorted(output_base.iterdir(), reverse=True):
        if not task_dir.is_dir():
            continue
        
        state_file = task_dir / "resume_state.json"
        if not state_file.exists():
            continue
        
        try:
            with open(state_file, "r") as f:
                state = json.load(f)
            
            status = state.get("status", "unknown")
            input_file = Path(state.get("input_file", "unknown")).name
            
            # Truncate if too long
            if len(input_file) > 37:
                input_file = "..." + input_file[-34:]
            
            # Status color indicator
            status_icon = {
                "completed": "✓",
                "failed": "✗",
                "running": "▶",
                "pending": "○",
            }.get(status, "?")
            
            print(f"{task_dir.name:<25} {status_icon} {status:<10} {input_file}")
            
        except (json.JSONDecodeError, IOError):
            continue
    
    print("-" * 80)


def resume_task(output_dir: str, **kwargs):
    """Resume a task from output directory"""
    output_path = Path(output_dir)
    
    if not output_path.exists():
        print_colored(f"❌ Error: Directory not found: {output_dir}", "red")
        sys.exit(1)
    
    state = get_resume_state(output_path)
    if not state:
        print_colored(f"❌ Error: No resume state found in {output_dir}", "red")
        sys.exit(1)
    
    if state.status == "completed":
        print_colored("✅ This task is already completed!", "green")
        return
    
    input_file = state.input_file
    if not Path(input_file).exists():
        print_colored(f"❌ Error: Input file not found: {input_file}", "red")
        sys.exit(1)
    
    print_colored(f"🔄 Resuming task from {output_dir}", "cyan")
    print(f"   Input: {input_file}")
    print(f"   Last step: {state.last_step or 'start'}")
    print()
    
    # Resume processing
    result = process_with_resume(
        file_path=input_file,
        target_lang=state.target_lang,
        output_dir=output_path,
        progress_callback=show_progress,
        model=state.model,
        source_hint=state.source_hint,
        force_restart=False,
    )
    
    return result


def show_task_status(output_dir: str):
    """Show detailed task status"""
    output_path = Path(output_dir)
    
    if not output_path.exists():
        print_colored(f"❌ Error: Directory not found: {output_dir}", "red")
        sys.exit(1)
    
    print(f"Task: {output_path.name}")
    print()
    
    # Show state
    state = get_resume_state(output_path)
    if state:
        print("State:")
        print(f"  Status: {state.status}")
        print(f"  Input: {state.input_file}")
        print(f"  Target language: {state.target_lang}")
        print(f"  Last step: {state.last_step}")
        if state.error:
            print_colored(f"  Error: {state.error}", "red")
        print()
    
    # Show progress log
    tracker = ProgressTracker(output_path)
    if tracker.steps:
        print("Progress log:")
        for step in tracker.steps:
            status = step.get("status", "unknown")
            timestamp = step.get("timestamp", "")[:19]
            details = step.get("details", {})
            
            icon = {
                "completed": "✓",
                "in_progress": "▶",
                "failed": "✗",
                "pending": "○",
            }.get(status, "?")
            
            detail_str = ""
            if "segment_count" in details:
                detail_str = f" ({details['segment_count']} segments)"
            elif "current_segment" in details:
                detail_str = f" ({details['current_segment']}/{details.get('total_segments', '?')})"
            
            print(f"  [{timestamp}] {icon} {step['step']}{detail_str}")
        print()
    
    # Show files
    files = list(output_path.iterdir())
    if files:
        print("Files:")
        for f in sorted(files):
            size = f.stat().st_size if f.is_file() else "-"
            if isinstance(size, int):
                size = f"{size / 1024:.1f}KB" if size > 1024 else f"{size}B"
            print(f"  {'📁' if f.is_dir() else '📄'} {f.name:<30} {size:>10}")


def main():
    parser = argparse.ArgumentParser(
        description="Video/Audio Translation CLI with resume support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a new file
  python -m src.cli process video.mp4
  
  # Process with specific language
  python -m src.cli process video.mp4 --source ja --target zh
  
  # Resume a task
  python -m src.cli resume ./output/20240311_123456
  
  # List all tasks
  python -m src.cli list
  
  # Check task status
  python -m src.cli status ./output/20240311_123456
  
  # Force restart a task
  python -m src.cli process video.mp4 --output ./output/20240311_123456 --restart
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Process command
    process_parser = subparsers.add_parser("process", help="Process a video/audio file")
    process_parser.add_argument("input", help="Input file path")
    process_parser.add_argument("--target", "-t", default="zh", help="Target language (default: zh)")
    process_parser.add_argument("--source", "-s", help="Source language hint")
    process_parser.add_argument("--model", "-m", help="Whisper model name")
    process_parser.add_argument("--output", "-o", help="Output directory")
    process_parser.add_argument("--restart", action="store_true", help="Force restart from beginning")
    
    # Resume command
    resume_parser = subparsers.add_parser("resume", help="Resume an interrupted task")
    resume_parser.add_argument("output_dir", help="Output directory of the task to resume")
    
    # List command
    subparsers.add_parser("list", help="List all tasks")
    
    # Status command
    status_parser = subparsers.add_parser("status", help="Show task status")
    status_parser.add_argument("output_dir", help="Output directory of the task")
    
    args = parser.parse_args()
    
    if args.command == "process":
        result = process_file(
            input_file=args.input,
            target_lang=args.target,
            source_hint=args.source,
            model=args.model,
            output_dir=args.output,
            force_restart=args.restart,
        )
    
    elif args.command == "resume":
        result = resume_task(args.output_dir)
    
    elif args.command == "list":
        list_tasks()
    
    elif args.command == "status":
        show_task_status(args.output_dir)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
