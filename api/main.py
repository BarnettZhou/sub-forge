"""FastAPI Web 服务"""

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.config import settings
from src.pipeline import process_with_progress

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="AI 翻译工作流")

# 挂载静态文件
app.mount("/static", StaticFiles(directory="web/static"), name="static")

# 存储活跃的任务
active_tasks: dict[str, dict] = {}


@app.get("/", response_class=HTMLResponse)
async def index():
    """主页"""
    return Path("web/index.html").read_text(encoding="utf-8")


@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    target_lang: str = Form("zh"),
    source_hint: str = Form("")
):
    """上传文件并创建任务"""
    task_id = str(uuid.uuid4())
    output_dir = Path(settings.output_dir) / task_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存上传的文件
    file_path = output_dir / file.filename
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    # 判断文件类型
    video_extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".m4v"}
    audio_extensions = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}
    
    ext = file_path.suffix.lower()
    is_video = ext in video_extensions
    is_audio = ext in audio_extensions
    
    if not (is_video or is_audio):
        return {"error": "不支持的文件格式", "supported": list(video_extensions | audio_extensions)}
    
    # 存储任务信息
    active_tasks[task_id] = {
        "id": task_id,
        "status": "pending",
        "filename": file.filename,
        "is_video": is_video,
        "target_lang": target_lang,
        "source_hint": source_hint,
        "output_dir": str(output_dir),
        "file_path": str(file_path),
        "progress": {},
        "result": None
    }
    
    logger.info(f"创建任务: {task_id}, 文件: {file.filename}, 视频: {is_video}")
    
    return {
        "task_id": task_id,
        "status": "pending",
        "is_video": is_video,
        "filename": file.filename
    }


@app.websocket("/ws/{task_id}")
async def websocket_endpoint(websocket: WebSocket, task_id: str):
    """WebSocket 进度推送"""
    await websocket.accept()
    logger.info(f"WebSocket 连接: {task_id}")
    
    if task_id not in active_tasks:
        logger.warning(f"任务未找到: {task_id}, 当前任务: {list(active_tasks.keys())}")
        await websocket.send_json({"type": "error", "error": "Task not found"})
        await websocket.close()
        return
    
    task = active_tasks[task_id]
    logger.info(f"开始处理任务: {task_id}")
    
    try:
        # 发送初始状态
        await websocket.send_json({
            "type": "status",
            "status": "processing",
            "filename": task["filename"],
            "is_video": task["is_video"]
        })
        
        # 更新任务状态为处理中
        task["status"] = "processing"
        
        # 创建进度回调
        def make_progress_callback():
            """创建进度回调函数"""
            def callback(step: str, **kwargs):
                logger.info(f"进度 [{task_id}] {step}: {kwargs}")
                asyncio.run_coroutine_threadsafe(
                    websocket.send_json({"type": "progress", "step": step, **kwargs}),
                    loop
                )
            return callback
        
        # 运行处理流程
        logger.info(f"启动处理流程: {task['file_path']}")
        
        # 使用线程池运行同步函数
        loop = asyncio.get_event_loop()
        progress_cb = make_progress_callback()
        
        result = await loop.run_in_executor(
            None,
            lambda: process_with_progress(
                file_path=task["file_path"],
                target_lang=task["target_lang"],
                output_dir=task["output_dir"],
                progress_callback=progress_cb,
                source_hint=task.get("source_hint")
            )
        )
        
        logger.info(f"处理完成: {task_id}, 成功: {result['success']}")
        
        # 更新任务结果
        task["status"] = "completed" if result["success"] else "error"
        task["result"] = result
        
        # 发送完成消息
        await websocket.send_json({
            "type": "completed" if result["success"] else "error",
            "task_id": task_id,
            "output_files": result.get("output_files", {}),
            "language": result.get("language"),
            "message": result.get("message", "")
        })
        
    except Exception as e:
        import traceback
        error_msg = str(e)
        logger.error(f"处理错误 [{task_id}]: {error_msg}\n{traceback.format_exc()}")
        task["status"] = "error"
        await websocket.send_json({
            "type": "error",
            "message": error_msg
        })
    finally:
        logger.info(f"WebSocket 关闭: {task_id}")
        await websocket.close()


@app.get("/api/download/{task_id}/{file_type}")
async def download_file(task_id: str, file_type: str):
    """下载结果文件"""
    if task_id not in active_tasks:
        return {"error": "Task not found"}
    
    task = active_tasks[task_id]
    output_files = task.get("result", {}).get("output_files", {})
    
    file_key = f"srt_{file_type}"
    if file_key not in output_files:
        return {"error": f"File type '{file_type}' not found"}
    
    file_path = Path(output_files[file_key])
    if not file_path.exists():
        return {"error": "File not found"}
    
    return FileResponse(
        file_path,
        filename=file_path.name,
        media_type="application/x-subrip"
    )


@app.get("/api/tasks/{task_id}")
async def get_task_status(task_id: str):
    """获取任务状态"""
    if task_id not in active_tasks:
        return {"error": "Task not found"}
    
    task = active_tasks[task_id]
    return {
        "id": task["id"],
        "status": task["status"],
        "filename": task["filename"],
        "target_lang": task["target_lang"],
        "result": task.get("result")
    }
