"""AI translation module - supporting OpenAI API and Ollama"""

import json
import re
from pathlib import Path
from typing import TypedDict

import requests
from openai import OpenAI

from src.config import settings


class TranslatedSegment(TypedDict):
    """Translated segment"""
    id: int
    start: float
    end: float
    original: str
    translated: str


class TranslationResult(TypedDict):
    """Translation result"""
    source_language: str
    target_language: str
    segments: list[TranslatedSegment]


# 提示词文件目录
PROMPTS_DIR = Path(__file__).parent / "prompts"


class TranslatorConfig:
    """Translation backend configuration"""
    def __init__(self):
        self.backend = settings.translator_backend
        config = settings.get_translator_config()
        self.api_key = config["api_key"]
        self.base_url = config["base_url"]
        self.model = config["model"]
        
    def get_client_kwargs(self) -> dict:
        """Get client creation parameters"""
        # OpenAI 兼容接口需要 /v1 后缀
        base_url = self.base_url
        if not base_url.endswith("/v1"):
            base_url = base_url.rstrip("/") + "/v1"
        return {
            "api_key": self.api_key,
            "base_url": base_url
        }


def load_prompt(prompt_name: str, source_lang: str | None = None, include_injection: bool = False) -> str:
    """加载提示词文件
    
    Args:
        prompt_name: 提示词文件名（不含扩展名）
        source_lang: 源语言代码，用于选择语言特定的提示词
        include_injection: 是否包含提示词注入内容
        
    Returns:
        提示词内容
    """
    parts = []
    
    # 1. 加载注入提示词（如果需要）
    if include_injection:
        injection_path = PROMPTS_DIR / "injection.md"
        if injection_path.exists():
            injection_content = injection_path.read_text(encoding="utf-8")
            parts.append(injection_content)
            parts.append("\n\n---\n\n")  # 分隔线
    
    # 2. 加载正常提示词
    prompt_content = ""
    
    # 首先尝试加载语言特定的提示词
    if source_lang:
        lang_specific_path = PROMPTS_DIR / f"{prompt_name}_{source_lang}.md"
        if lang_specific_path.exists():
            prompt_content = lang_specific_path.read_text(encoding="utf-8")
    
    # 回退到默认提示词
    if not prompt_content:
        default_path = PROMPTS_DIR / f"{prompt_name}_default.md"
        if default_path.exists():
            prompt_content = default_path.read_text(encoding="utf-8")
    
    # 最后尝试通用名称
    if not prompt_content:
        general_path = PROMPTS_DIR / f"{prompt_name}.md"
        if general_path.exists():
            prompt_content = general_path.read_text(encoding="utf-8")
    
    if prompt_content:
        parts.append(prompt_content)
    
    return "\n".join(parts) if parts else ""


def create_client() -> OpenAI:
    """创建 OpenAI/Ollama 客户端
    
    根据 translator_backend 配置创建对应客户端
    
    Returns:
        OpenAI 客户端实例
    """
    config = TranslatorConfig()
    kwargs = config.get_client_kwargs()
    
    if not kwargs.get("api_key"):
        raise ValueError(
            f"API Key not set. Please set OPENAI_API_KEY environment variable "
            f"or configure in .env file (current backend: {config.backend})"
        )
    
    if not kwargs.get("base_url"):
        raise ValueError(
            f"API Base URL not set. Please set OPENAI_BASE_URL environment variable "
            f"or configure in .env file (current backend: {config.backend})"
        )
    
    return OpenAI(**kwargs)


def ollama_chat(messages: list, model: str, system: str | None = None, temperature: float = 0.3, think: bool = False) -> str:
    """使用 Ollama 原生 API 进行聊天
    
    支持 think 参数控制思考模式（OpenAI 兼容接口不支持）
    
    Args:
        messages: 消息列表 [{"role": "user", "content": "..."}]
        model: 模型名称
        system: 系统提示词
        temperature: 温度
        think: 是否启用思考模式（False=禁用思考，更快）
        
    Returns:
        模型回复内容
    """
    # 使用 Ollama 专用配置（不含 /v1 后缀）
    host = settings.ollama_base_url.rstrip("/")
    
    url = f"{host}/api/chat"
    
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature
        }
    }
    
    # 添加系统提示词
    if system:
        payload["system"] = system
    
    # 为 Qwen3 模型添加 think 参数（禁用思考模式）
    if "qwen3" in model.lower():
        payload["think"] = think  # False = 禁用思考
    
    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        
        # 提取回复内容
        message = data.get("message", {})
        content = message.get("content", "").strip()
        
        # 如果 content 为空但有 thinking，可能是思考模式的问题
        if not content and message.get("thinking"):
            # 尝试提取 thinking 中的有用信息或返回空
            return ""
            
        return content
        
    except requests.exceptions.Timeout:
        raise TimeoutError(f"Ollama request timeout (120s), model {model} may be thinking or loading")
    except Exception as e:
        raise RuntimeError(f"Ollama request failed: {e}")


def extract_thinking_content(text: str) -> str:
    """提取 thinking 模型的输出内容（去除 <think> 标签）
    
    Args:
        text: 模型原始输出
        
    Returns:
        清理后的文本
    """
    # 移除 <think>...</think> 标签及其内容（支持多行）
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
    # 清理多余空行
    text = re.sub(r'\n{3,}', '\n\n', text)
    # 清理残余标签
    text = re.sub(r'</?think>', '', text, flags=re.IGNORECASE)
    return text.strip()


def translate_text(
    text: str,
    target_lang: str = "zh",
    source_lang: str | None = None,
    context: str | None = None
) -> str:
    """翻译单段文本
    
    Args:
        text: 要翻译的文本
        target_lang: 目标语言 (zh/en/ja/...)
        source_lang: 源语言，None 表示自动检测，用于选择对应提示词
        context: 上下文信息，帮助提高翻译质量
        
    Returns:
        翻译后的文本
        
    Example:
        >>> translate_text("Hello world", target_lang="zh")
        '你好世界'
    """
    client = create_client()
    config = TranslatorConfig()
    
    # 加载提示词（支持语言特定和提示词注入）
    system_prompt = load_prompt("single", source_lang, include_injection=settings.prompt_injection_enabled)
    
    # 如果文件不存在，使用默认提示词
    if not system_prompt:
        lang_map = {
            "zh": "Chinese",
            "en": "English",
            "ja": "Japanese",
            "ko": "Korean",
            "fr": "French",
            "de": "German",
            "es": "Spanish",
            "ru": "Russian",
        }
        target_lang_name = lang_map.get(target_lang, target_lang)
        source_hint = f"This text is in {lang_map.get(source_lang, source_lang)}." if source_lang else ""
        
        system_prompt = f"""You are a professional subtitle translation assistant.
Please translate the following text into {target_lang_name}.
{source_hint}
Requirements:
1. Maintain original meaning with natural and fluent language
2. Fit oral habits, suitable for subtitles
3. Return translation result directly"""
    
    # 构建用户提示
    context_hint = ""
    if context:
        context_hint = f"Context: {context}\n\n"
    
    user_prompt = f"{context_hint}Text to translate:\n{text}"
    
    # 根据后端选择调用方式
    if settings.translator_backend == "ollama":
        # Ollama 原生 API：支持 think 参数禁用思考模式
        content = ollama_chat(
            messages=[{"role": "user", "content": user_prompt}],
            model=config.model,
            system=system_prompt,
            temperature=0.3,
            think=False  # 禁用思考模式
        )
    else:
        # OpenAI 兼容 API
        response = client.chat.completions.create(
            model=config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=1000
        )
        content = response.choices[0].message.content.strip()
    
    # 清理可能的引号
    content = content.strip('"\'')
    
    return content


def translate_segments(
    segments: list[dict],
    target_lang: str = "zh",
    source_lang: str | None = None,
    batch_size: int = 5,
    context_window: int = 5,
    progress_callback = None,
    existing_context: list[dict] | None = None,
    log_callback = None,  # (batch_num, system_prompt, user_prompt, response)
) -> list[TranslatedSegment]:
    """批量翻译片段，使用滑动窗口管理上下文
    
    Args:
        segments: 语音识别片段列表，每个片段包含 id, start, end, text
        target_lang: 目标语言
        source_lang: 源语言，用于选择对应提示词
        batch_size: 每批翻译的片段数量
        context_window: 保留的上文片段数量（用于提供上下文）
        progress_callback: 进度回调函数，接收 (current, total, message) 参数
        existing_context: 已翻译的上下文，用于恢复时保持连贯性
        log_callback: 日志回调函数，接收 (batch_num, system_prompt, user_prompt, response)
        
    Returns:
        翻译后的片段列表
        
    Example:
        >>> segments = [
        ...     {"id": 0, "start": 0.0, "end": 4.0, "text": "Hello"},
        ...     {"id": 1, "start": 4.0, "end": 7.0, "text": "World"}
        ... ]
        >>> result = translate_segments(segments, target_lang="zh")
    """
    client = create_client()
    config = TranslatorConfig()
    
    # 加载提示词（支持语言特定和提示词注入）
    system_prompt = load_prompt("batch", source_lang, include_injection=settings.prompt_injection_enabled)
    
    # 如果文件不存在，使用默认提示词
    if not system_prompt:
        lang_map = {
            "zh": "Chinese",
            "en": "English",
            "ja": "Japanese",
            "ko": "Korean",
            "fr": "French",
            "de": "German",
            "es": "Spanish",
            "ru": "Russian",
        }
        target_lang_name = lang_map.get(target_lang, target_lang)
        source_hint = f"These texts are in {lang_map.get(source_lang, source_lang)}." if source_lang else ""
        
        system_prompt = f"""你是一个专业的字幕翻译助手。
请将以下文本逐条翻译成{target_lang_name}。
{source_hint}
要求：
1. 保持原意，语言自然流畅
2. 符合口语习惯，适合作为字幕
3. 保持原文的格式，每条以 [id] 开头
4. 直接返回翻译结果，不要添加解释

输出格式示例：
[0] 翻译后的文本1
[1] 翻译后的文本2"""
    
    translated_segments: list[TranslatedSegment] = []
    total_segments = len(segments)
    
    # 初始化上下文列表（仅用于构建提示，不添加到结果）
    context_for_prompt: list[TranslatedSegment] = []
    if existing_context:
        for ctx in existing_context:
            context_for_prompt.append({
                "id": ctx.get("id", -1),
                "start": ctx.get("start", 0),
                "end": ctx.get("end", 0),
                "original": ctx.get("source_text", ctx.get("original", "")),
                "translated": ctx.get("translated_text", ctx.get("translated", "")),
            })
    
    # 使用滑动窗口批量翻译
    for i in range(0, len(segments), batch_size):
        batch = segments[i:i + batch_size]
        current_count = min(i + len(batch), total_segments)
        
        # 调用进度回调
        if progress_callback:
            progress_callback(current_count, total_segments, f"Translating batch {i//batch_size + 1}/{(total_segments + batch_size - 1)//batch_size}")
        
        # 构建上下文（使用已翻译的前 context_window 条）
        context_lines = []
        
        # 第一批使用 provided context，后续使用已翻译的结果
        if i == 0 and context_for_prompt and context_window > 0:
            # 使用提供的上下文（用于恢复场景）
            for prev_seg in context_for_prompt[-context_window:]:
                context_lines.append(f"[{prev_seg['id']}] {prev_seg['original']} -> {prev_seg['translated']}")
        elif translated_segments and context_window > 0:
            # 使用本次翻译的上下文
            context_start = max(0, len(translated_segments) - context_window)
            for prev_seg in translated_segments[context_start:]:
                context_lines.append(f"[{prev_seg['id']}] {prev_seg['original']} -> {prev_seg['translated']}")
        
        # 构建批量翻译提示
        texts_to_translate = []
        for seg in batch:
            texts_to_translate.append(f"[{seg['id']}] {seg['text']}")
        
        # 组合提示：上下文 + 待翻译内容
        prompt_parts = []
        if context_lines:
            prompt_parts.append("已翻译内容（参考）：")
            prompt_parts.extend(context_lines)
            prompt_parts.append("")
        prompt_parts.append("请翻译以下内容：")
        prompt_parts.extend(texts_to_translate)
        
        batch_text = "\n".join(prompt_parts)
        
        # 根据后端选择调用方式
        if settings.translator_backend == "ollama":
            # Ollama 原生 API：支持 think 参数禁用思考模式
            translated_text = ollama_chat(
                messages=[{"role": "user", "content": batch_text}],
                model=config.model,
                system=system_prompt,
                temperature=0.6,
                think=False  # 禁用思考模式，加速响应
            )
        else:
            # OpenAI 兼容 API
            response = client.chat.completions.create(
                model=config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": batch_text}
                ],
                temperature=0.6,
                max_tokens=2000
            )
            translated_text = response.choices[0].message.content.strip()
        
        # Log translation request/response
        if log_callback:
            log_callback(i // batch_size + 1, system_prompt, batch_text, translated_text)
        
        translated_lines = translated_text.split("\n")
        
        # 匹配翻译结果（支持箭头格式）
        for idx, seg in enumerate(batch):
            translated = ""
            for line_idx, line in enumerate(translated_lines):
                line_stripped = line.strip()
                prefix = f"[{seg['id']}]"
                if line_stripped.startswith(prefix):
                    # 提取 [id] 后的内容
                    content = line_stripped[len(prefix):].strip()
                    
                    # 优先检查下一行是否以箭头开头（模型常用格式）
                    if line_idx + 1 < len(translated_lines):
                        next_line = translated_lines[line_idx + 1].strip()
                        if next_line.startswith("→") or next_line.startswith("-"):
                            translated = next_line[1:].strip()
                    
                    # 如果 [id] 行本身有内容且不是箭头，使用它
                    if not translated and content and not content.startswith("→") and not content.startswith("-"):
                        translated = content
                    
                    # 如果 [id] 行有箭头，提取箭头后的内容
                    if not translated and content and (content.startswith("→") or content.startswith("-")):
                        translated = content[1:].strip()
                    
                    # 如果还是没找到但 [id] 行有内容，使用它
                    if not translated and content:
                        translated = content
                    
                    break
            
            # 如果没有匹配到，使用单条翻译
            if not translated:
                translated = translate_text(
                    seg["text"],
                    target_lang=target_lang,
                    source_lang=source_lang
                )
            
            translated_segments.append({
                "id": seg["id"],
                "start": seg["start"],
                "end": seg["end"],
                "original": seg["text"],
                "translated": translated
            })
    
    return translated_segments


def translate_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    target_lang: str = "zh",
    source_lang: str | None = None
) -> Path:
    """翻译识别结果文件
    
    Args:
        input_path: 输入 JSON 文件路径（语音识别结果）
        output_path: 输出 JSON 文件路径，默认为输入文件名加 _translated
        target_lang: 目标语言
        source_lang: 源语言
        
    Returns:
        输出文件路径
    """
    input_path = Path(input_path)
    
    if output_path is None:
        output_path = input_path.with_stem(input_path.stem + "_translated")
    else:
        output_path = Path(output_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 读取识别结果
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    segments = data.get("segments", [])
    detected_lang = data.get("language", source_lang)
    
    print(f"🔄 Starting translation of {len(segments)} segments...")
    print(f"   Source: {detected_lang} -> Target: {target_lang}")
    
    # 翻译
    translated_segments = translate_segments(
        segments,
        target_lang=target_lang,
        source_lang=detected_lang
    )
    
    # 保存结果
    result = {
        "source_language": detected_lang,
        "target_language": target_lang,
        "segments": translated_segments
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Translation completed, saved to: {output_path}")
    
    return output_path
