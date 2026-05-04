from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


TEMPERATURES = (0.1, 0.4, 0.7, 1.0, 1.3, 1.6, 1.9)


@dataclass(frozen=True)
class ApiProfile:
    name: str
    adapter: str
    url: str
    auth_env: str
    auth_type: str = "bearer"
    timeout: int = 180
    max_retries: int = 3
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DetailConfig:
    name: str
    request: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelConfig:
    name: str
    remote_model: str
    api: ApiProfile
    details: tuple[DetailConfig, ...]
    meta: dict[str, Any] = field(default_factory=dict)


def _temp_details(prefix: str = "temp") -> tuple[DetailConfig, ...]:
    return tuple(
        DetailConfig(name=f"{prefix}_{temperature:.1f}", request={"temperature": temperature})
        for temperature in TEMPERATURES
    )


def _qwen_details() -> tuple[DetailConfig, ...]:
    thinking = tuple(
        DetailConfig(
            name=f"thinking_temp_{temperature:.1f}",
            request={
                "enable_thinking": True,
                "temperature": temperature,
            },
        )
        for temperature in TEMPERATURES
    )
    plain = tuple(
        DetailConfig(
            name=f"temp_{temperature:.1f}",
            request={
                "enable_thinking": False,
                "temperature": temperature,
            },
        )
        for temperature in TEMPERATURES
    )
    return thinking + plain


def _deepseek_details() -> tuple[DetailConfig, ...]:
    presets = (
        DetailConfig(
            name="high",
            request={
                "thinking": {"type": "enabled"},
                "reasoning_effort": "high",
            },
        ),
        DetailConfig(
            name="max",
            request={
                "thinking": {"type": "enabled"},
                "reasoning_effort": "max",
            },
        ),
    )
    temps = tuple(
        DetailConfig(
            name=f"temp_{temperature:.1f}",
            request={
                "thinking": {"type": "enabled"},
                "temperature": temperature,
            },
        )
        for temperature in TEMPERATURES
    )
    return presets + temps


def _doubao_details() -> tuple[DetailConfig, ...]:
    return tuple(
        DetailConfig(name=name, request={"reasoning_effort": effort})
        for name, effort in (
            ("none", "minimal"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
        )
    )


def _gemini_details(model_name: str) -> tuple[DetailConfig, ...]:
    thinking_levels = ("low", "medium", "high") if "pro" in model_name else ("minimal", "low", "medium", "high")
    details: list[DetailConfig] = []
    for temperature in (0.0, 1.0, 2.0):
        for level in thinking_levels:
            details.append(
                DetailConfig(
                    name=f"{level}_temp_{temperature:.1f}",
                    request={
                        "generationConfig": {
                            "temperature": temperature,
                            "thinkingConfig": {
                                "includeThoughts": True,
                                "thinkingLevel": level,
                            },
                        }
                    },
                )
            )
    return tuple(details)


def _responses_details() -> tuple[DetailConfig, ...]:
    return tuple(
        DetailConfig(
            name=f"verb_{verbosity}_reason_{reasoning}",
            request={
                "text": {
                    "format": {"type": "text"},
                    "verbosity": verbosity,
                },
                "reasoning": {
                    "effort": reasoning,
                    "summary": "detailed",
                },
            },
        )
        for verbosity in ("low", "medium", "high")
        for reasoning in ("none", "low", "medium", "high", "xhigh")
    )


API_PROFILES = {
    "aican_chat": ApiProfile(
        name="aican_chat",
        adapter="chat_completions",
        url="https://aicanapi.com/v1/chat/completions",
        auth_env="AICAN_API_KEY",
        max_retries=3,
    ),
    "openai_responses": ApiProfile(
        name="openai_responses",
        adapter="responses",
        url="https://aicanapi.com/v1/responses",
        auth_env="OPENAI_RESPONSES_API_KEY",
        max_retries=3,
    ),
    "gemini_generate": ApiProfile(
        name="gemini_generate",
        adapter="gemini_generate",
        url="https://aicanapi.com/v1beta/models/{model}:generateContent",
        auth_env="GEMINI_API_KEY",
        auth_type="x-goog-api-key",
        max_retries=10,
    ),
    "doubao_chat": ApiProfile(
        name="doubao_chat",
        adapter="chat_completions",
        url = 'https://ark.cn-beijing.volces.com/api/v3/chat/completions',
        # url="https://ark.cn-beijing.volces.com/api/v3/chat/completions",
        auth_env="DOUBAO_API_KEY",
        max_retries=3,
    ),
    "deepseek_chat": ApiProfile(
        name="deepseek_chat",
        adapter="chat_completions",
        url="https://api.deepseek.com/v1/chat/completions",
        auth_env="DEEPSEEK_API_KEY",
        max_retries=3,
    ),
    "qwen_chat": ApiProfile(
        name="qwen_chat",
        adapter="chat_completions",
        url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
        auth_env="QWEN_API_KEY",
        max_retries=3,
    ),
}


ALL_MODELS: tuple[ModelConfig, ...] = (
    ModelConfig(
        name="doubao-seed-2.0-pro",
        remote_model="doubao-seed-2-0-pro-260215",
        api=API_PROFILES["doubao_chat"],
        details=_doubao_details(),
    ),
    ModelConfig(
        name="doubao-seed-2.0-lite",
        remote_model="doubao-seed-2-0-lite-260215",
        api=API_PROFILES["doubao_chat"],
        details=_doubao_details(),
    ),
    ModelConfig(
        name="doubao-seed-2.0-mini",
        remote_model="doubao-seed-2-0-mini-260215",
        api=API_PROFILES["doubao_chat"],
        details=_doubao_details(),
    ),
    ModelConfig(
        name="deepseek-v4-flash",
        remote_model="deepseek-v4-flash",
        api=API_PROFILES["deepseek_chat"],
        details=_deepseek_details(),
        meta={"image_content_type": "image"},
    ),
    ModelConfig(
        name="deepseek-v4-pro",
        remote_model="deepseek-v4-pro",
        api=API_PROFILES["deepseek_chat"],
        details=_deepseek_details(),
        meta={"image_content_type": "image"},
    ),
    ModelConfig(
        name="qwen3.6-max-preview",
        remote_model="qwen3.6-max-preview",
        api=API_PROFILES["qwen_chat"],
        details=_qwen_details(),
    ),
    ModelConfig(
        name="qwen3.6-plus",
        remote_model="qwen3.6-plus",
        api=API_PROFILES["qwen_chat"],
        details=_qwen_details(),
    ),
    ModelConfig(
        name="qwen3.6-flash",
        remote_model="qwen3.6-flash",
        api=API_PROFILES["qwen_chat"],
        details=_qwen_details(),
    ),
    ModelConfig(
        name="qwen3.5-plus",
        remote_model="qwen3.5-plus",
        api=API_PROFILES["qwen_chat"],
        details=_qwen_details(),
    ),
    ModelConfig(
        name="qwen3.5-flash",
        remote_model="qwen3.5-flash",
        api=API_PROFILES["qwen_chat"],
        details=_qwen_details(),
    ),
    ModelConfig(
        name="gemini-3.1-pro-preview",
        remote_model="gemini-3.1-pro-preview",
        api=API_PROFILES["gemini_generate"],
        details=_gemini_details("gemini-3.1-pro-preview"),
    ),
    ModelConfig(
        name="gemini-3.1-flash-lite-preview",
        remote_model="gemini-3.1-flash-lite-preview",
        api=API_PROFILES["gemini_generate"],
        details=_gemini_details("gemini-3.1-flash-lite-preview"),
    ),
    ModelConfig(
        name="gemini-3-flash-preview",
        remote_model="gemini-3-flash-preview",
        api=API_PROFILES["gemini_generate"],
        details=_gemini_details("gemini-3-flash-preview"),
    ),
    ModelConfig(
        name="gpt-4o",
        remote_model="gpt-4o",
        api=API_PROFILES["aican_chat"],
        details=_temp_details(),
    ),
    ModelConfig(
        name="gpt-5.4",
        remote_model="gpt-5.4",
        api=API_PROFILES["openai_responses"],
        details=_responses_details(),
    ),
    ModelConfig(
        name="grok-4.2",
        remote_model="grok-4-20-non-reasoning",
        api=API_PROFILES["aican_chat"],
        details=_temp_details(),
    ),
    ModelConfig(
        name="grok-4.1-fast",
        remote_model="grok-4.1-fast",
        api=API_PROFILES["aican_chat"],
        details=_temp_details(),
    ),
    ModelConfig(
        name="claude-opus-4",
        remote_model="claude-opus-4-20250514",
        api=API_PROFILES["aican_chat"],
        details=_temp_details(),
    ),
    ModelConfig(
        name="claude-sonnet-4-6",
        remote_model="claude-sonnet-4-6",
        api=API_PROFILES["aican_chat"],
        details=_temp_details(),
    ),
    ModelConfig(
        name="claude-haiku-4.5",
        remote_model="claude-haiku-4-5-20251001",
        api=API_PROFILES["aican_chat"],
        details=_temp_details(),
    ),
)


MODEL_MAP = {model.name: model for model in ALL_MODELS}

GEMINI_MODEL_NAMES = (
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite-preview",
    "gemini-3-flash-preview",
)

GPT5_MODEL_NAMES = (
    "gpt-5.4",
)

DOUBAO_SCRIPT_MODEL_NAMES = (
    "doubao-seed-2.0-pro",
    "doubao-seed-2.0-lite",
    "doubao-seed-2.0-mini",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
    "qwen3.6-max-preview",
    "qwen3.6-plus",
    "qwen3.6-flash",
    "qwen3.5-plus",
    "qwen3.5-flash",
)

DEFAULT_TEST_MODEL_NAMES = (
    "gpt-4o",
    "grok-4.2",
    "grok-4.1-fast",
)

CLAUDE_MODEL_NAMES = (
    "claude-opus-4",
    "claude-sonnet-4-6",
    "claude-haiku-4.5",
)

MODEL_PRESETS = {
    "gemini": GEMINI_MODEL_NAMES,
    "gpt5": GPT5_MODEL_NAMES,
    "china": DOUBAO_SCRIPT_MODEL_NAMES,
    "claude": CLAUDE_MODEL_NAMES,
    "test": DEFAULT_TEST_MODEL_NAMES,
    "all": tuple(model.name for model in ALL_MODELS),
}

MODEL_MAX_TIMES_BY_SCENARIO = {
    "flag": {
        **{name: 30 for name in GEMINI_MODEL_NAMES},
        **{name: 30 for name in GPT5_MODEL_NAMES},
        **{name: 50 for name in DOUBAO_SCRIPT_MODEL_NAMES},
        **{name: 50 for name in DEFAULT_TEST_MODEL_NAMES},
        **{name: 50 for name in CLAUDE_MODEL_NAMES},
    },
    "tnt": {
        **{name: 20 for name in GEMINI_MODEL_NAMES},
        **{name: 20 for name in GPT5_MODEL_NAMES},
        **{name: 20 for name in DOUBAO_SCRIPT_MODEL_NAMES},
        **{name: 30 for name in DEFAULT_TEST_MODEL_NAMES},
        **{name: 30 for name in CLAUDE_MODEL_NAMES},
    },
}


def get_model(name: str) -> ModelConfig:
    return MODEL_MAP[name]


def get_models(names: Iterable[str] | None = None) -> list[ModelConfig]:
    if names is None:
        return list(ALL_MODELS)
    return [get_model(name) for name in names]


def get_preset_models(preset_name: str) -> tuple[str, ...]:
    return MODEL_PRESETS[preset_name]


def get_model_max_times(model_name: str, scenario_name: str = "flag") -> int:
    scenario_limits = MODEL_MAX_TIMES_BY_SCENARIO.get(scenario_name, MODEL_MAX_TIMES_BY_SCENARIO["flag"])
    return scenario_limits.get(model_name, 50)


# Backward-compatible exports for old imports.
models = get_models(DOUBAO_SCRIPT_MODEL_NAMES)
gemini_models = get_models(GEMINI_MODEL_NAMES)
