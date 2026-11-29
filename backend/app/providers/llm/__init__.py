"""LLM provider abstractions and OpenAI-compatible / Ollama streaming client."""
from .base import LLMProvider, StreamDelta
from .openai_compat import (
    CloudLLMPlugin,
    OllamaNativeLLMPlugin,
    OpenAICompatLLMProvider,
    parse_llm_json,
)

__all__ = [
    "CloudLLMPlugin",
    "LLMProvider",
    "OllamaNativeLLMPlugin",
    "OpenAICompatLLMProvider",
    "StreamDelta",
    "parse_llm_json",
]
