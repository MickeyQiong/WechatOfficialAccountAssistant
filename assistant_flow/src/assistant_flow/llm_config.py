"""统一 LLM 配置 — 从环境变量读取模型与 API 配置，避免各处硬编码。"""

import os

from crewai import LLM

DEFAULT_MODEL = "deepseek-v4-pro"

# 模型名前缀特征 → provider 前缀（用于自动补全 provider）。
# 顺序很重要：先匹配更具体的 provider。
_PROVIDER_PREFIX_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("deepseek", ("deepseek-", "deepseek_")),
    ("anthropic", ("claude-", "anthropic.")),
    ("gemini", ("gemini-", "gemma-", "learnlm-")),
    ("openai", ("gpt-", "o1", "o3", "o4", "whisper-")),
)


def _resolve_model() -> str:
    """读取 MODEL 环境变量，自动补全 provider 前缀。

    规则：
      - 已含 "/" 前缀（如 deepseek/deepseek-chat）则原样返回；
      - 否则按模型名特征推断 provider：deepseek-* → deepseek，gpt-* → openai；
      - 无法推断时默认 openai 前缀。
    """
    model = os.getenv("MODEL", DEFAULT_MODEL).strip()
    if "/" in model:
        return model

    lower = model.lower()
    for provider, prefixes in _PROVIDER_PREFIX_HINTS:
        if lower.startswith(prefixes):
            return f"{provider}/{model}"

    return f"openai/{model}"


def get_llm(temperature: float = 0.7) -> LLM:
    """构建 CrewAI LLM 实例。

    读取环境变量：
      - MODEL                            模型名称（默认 deepseek-v4-pro）
      - OPENAI_API_KEY / DEEPSEEK_API_KEY  API Key
      - OPENAI_BASE_URL                   OpenAI 兼容 API 地址（可选）

    示例：
        MODEL=deepseek-v4-pro          → deepseek/deepseek-v4-pro
        MODEL=gpt-4o                   → openai/gpt-4o
        MODEL=deepseek/deepseek-chat   → 原样使用
    """
    kwargs: dict = {}

    # DeepSeek 等 provider 要求显式 api_key；同时兼容把 key 放在 OPENAI_API_KEY 里
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if api_key:
        kwargs["api_key"] = api_key

    # 使用 base_url（而非 api_base），使 DeepSeek 等 OpenAI 兼容 provider 也能生效
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url

    return LLM(
        model=_resolve_model(),
        temperature=temperature,
        **kwargs,
    )
