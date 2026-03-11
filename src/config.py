"""Configuration management module"""

from pathlib import Path
from pydantic_settings import BaseSettings


class TranslationConfig:
    """Translation configuration based on backend"""
    
    def __init__(self, backend: str):
        self.backend = backend
    
    @property
    def batch_size(self) -> int:
        """Batch size for translation"""
        # Ollama local backend can handle larger batches
        return 15 if self.backend == "ollama" else 5
    
    @property
    def context_window(self) -> int:
        """Context window for translation coherence"""
        return 8 if self.backend == "ollama" else 5


class WhisperConfig:
    """Whisper configuration"""
    
    def __init__(self, model: str, language: str | None):
        self.model = model
        self.language = language


class Settings(BaseSettings):
    """Application configuration"""
    
    # 输出目录
    output_dir: Path = Path("./output")
    
    # Whisper 配置
    whisper_model: str = "large-v3"
    whisper_language: str | None = None  # None 表示自动检测
    
    @property
    def whisper(self) -> "WhisperConfig":
        return WhisperConfig(
            model=self.whisper_model,
            language=self.whisper_language,
        )
    
    # 翻译后端: openai | ollama
    translator_backend: str = "openai"
    
    # OpenAI API 配置（用于云端 API）
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-3.5-turbo"
    
    # Ollama 本地服务配置
    ollama_api_key: str = "ollama"  # Ollama 不需要 key，但保留兼容性
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    
    # 提示词注入配置
    prompt_injection_enabled: bool = False
    
    # VAD 配置
    vad_enabled: bool = False
    vad_threshold: float = 0.5
    vad_min_duration: float = 1.0
    
    # 内存管理
    release_memory_after_transcribe: bool = True  # 识别后释放模型内存
    
    # 翻译批处理配置
    @property
    def translation(self) -> "TranslationConfig":
        return TranslationConfig(self.translator_backend)
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
    
    def get_translator_config(self) -> dict:
        """获取当前翻译后端的配置
        
        Returns:
            包含 api_key, base_url, model 的字典
        """
        if self.translator_backend == "ollama":
            return {
                "api_key": self.ollama_api_key,
                "base_url": self.ollama_base_url,
                "model": self.ollama_model
            }
        else:  # openai
            return {
                "api_key": self.openai_api_key,
                "base_url": self.openai_base_url,
                "model": self.openai_model
            }


# 全局配置实例
settings = Settings()
