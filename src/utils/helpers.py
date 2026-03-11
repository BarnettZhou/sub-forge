"""Utility functions module"""

import gc
from contextlib import contextmanager

import mlx.core as mx


def get_memory_usage() -> dict[str, float]:
    """获取当前 MLX 内存使用情况
    
    Returns:
        内存使用信息（MB）
    """
    try:
        active = mx.get_active_memory() / (1024 ** 2)
        peak = mx.get_peak_memory() / (1024 ** 2)
    except AttributeError:
        # 兼容旧版本
        try:
            active = mx.metal.get_active_memory() / (1024 ** 2)
            peak = mx.metal.get_peak_memory() / (1024 ** 2)
        except AttributeError:
            active = peak = 0.0
    
    return {
        "active_mb": active,
        "peak_mb": peak
    }


def release_mlx_memory() -> dict[str, float]:
    """释放 MLX 内存
    
    在语音识别完成后调用，释放模型占用的 GPU/内存
    
    Returns:
        释放前后的内存使用情况
    """
    before = get_memory_usage()
    
    # 强制垃圾回收
    gc.collect()
    
    # 清除 MLX 缓存
    try:
        mx.clear_cache()
    except AttributeError:
        pass
    
    # 重置峰值内存统计
    try:
        mx.reset_peak_memory()
    except AttributeError:
        try:
            mx.metal.reset_peak_memory()
        except AttributeError:
            pass
    
    after = get_memory_usage()
    
    return {
        "before_mb": before["active_mb"],
        "after_mb": after["active_mb"],
        "released_mb": before["active_mb"] - after["active_mb"]
    }


@contextmanager
def memory_tracker(label: str = "operation"):
    """内存追踪上下文管理器
    
    用法:
        with memory_tracker("speech_recognition"):
            result = transcribe(audio_path)
    
    Args:
        label: 操作名称，用于日志输出
    """
    before = get_memory_usage()
    print(f"📊 [{label}] Memory before: {before['active_mb']:.1f} MB")
    
    yield
    
    after = get_memory_usage()
    print(f"📊 [{label}] Memory after: {after['active_mb']:.1f} MB (peak: {after['peak_mb']:.1f} MB)")


def print_memory_info(label: str = "current"):
    """Print memory usage info"""
    mem = get_memory_usage()
    print(f"🧠 {label} Memory usage: {mem['active_mb']:.1f} MB (peak: {mem['peak_mb']:.1f} MB)")
