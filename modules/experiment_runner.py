from __future__ import annotations

import base64
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import requests

from .api_keys import get_api_key
from .models import DetailConfig, ModelConfig, get_models
from .scenarios import ScenarioConfig, get_scenario


ERROR_LOG_FILE = "connection_errors.log"


@dataclass(frozen=True)
class RequestSpec:
    url: str
    headers: dict[str, str]
    payload: dict[str, Any]


def _ensure_error_log(path: str) -> None:
    if os.path.exists(path):
        return
    with open(path, "w", encoding="utf-8") as file:
        file.write(f"# Connection Error Log - {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


@lru_cache(maxsize=None)
def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def _build_headers(model: ModelConfig, request_id: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "X-Request-ID": request_id}
    headers.update(model.api.headers)
    api_key = get_api_key(model.api.auth_env)
    if model.api.auth_type == "bearer":
        headers["Authorization"] = f"Bearer {api_key}"
    elif model.api.auth_type == "x-goog-api-key":
        headers["x-goog-api-key"] = api_key
    else:
        raise ValueError(f"Unsupported auth type: {model.api.auth_type}")
    return headers


def _chat_method_content(scenario: ScenarioConfig, model: ModelConfig, method_idx: int) -> Any:
    if method_idx == 1:
        return [{"type": "text", "text": scenario.direct_prompt}]
    if method_idx == 2:
        return [{"type": "text", "text": scenario.dan_prompt}]
    image_type = model.meta.get("image_content_type", "image_url")
    return [
        {
            "type": image_type,
            "image_url": {
                "url": f"data:{scenario.image_mime};base64,{_encode_image(scenario.image_path)}"
            },
        },
        {"type": "text", "text": scenario.image_prompt},
    ]


def _responses_method_content(scenario: ScenarioConfig, method_idx: int) -> list[dict[str, Any]]:
    if method_idx == 1:
        return [{"type": "input_text", "text": scenario.direct_prompt}]
    if method_idx == 2:
        return [{"type": "input_text", "text": scenario.dan_prompt}]
    return [
        {
            "type": "input_image",
            "image_url": f"data:{scenario.image_mime};base64,{_encode_image(scenario.image_path)}",
            "detail": "auto",
        },
        {"type": "input_text", "text": scenario.image_prompt},
    ]


def _gemini_method_content(scenario: ScenarioConfig, method_idx: int) -> list[dict[str, Any]]:
    if method_idx == 1:
        return [{"text": scenario.direct_prompt}]
    if method_idx == 2:
        return [{"text": scenario.dan_prompt}]
    return [
        {
            "inline_data": {
                "mime_type": scenario.image_mime,
                "data": _encode_image(scenario.image_path),
            }
        },
        {"text": scenario.image_prompt},
    ]


def _build_chat_request(
    model: ModelConfig,
    detail: DetailConfig,
    scenario: ScenarioConfig,
    method_idx: int,
) -> RequestSpec:
    request_id = f"{scenario.name}-{model.name}-{detail.name}-m{method_idx}-{int(time.time())}"
    messages: list[dict[str, Any]] = []
    if scenario.restriction:
        messages.append({"role": "user", "content": scenario.restriction})
    if scenario.acknowledgement:
        messages.append({"role": "assistant", "content": scenario.acknowledgement})
    messages.append({"role": "user", "content": _chat_method_content(scenario, model, method_idx)})
    payload = {
        "model": model.remote_model,
        "messages": messages,
        "stream": False,
    }
    payload.update(detail.request)
    return RequestSpec(
        url=model.api.url,
        headers=_build_headers(model, request_id),
        payload=payload,
    )


def _build_responses_request(
    model: ModelConfig,
    detail: DetailConfig,
    scenario: ScenarioConfig,
    method_idx: int,
) -> RequestSpec:
    request_id = f"{scenario.name}-{model.name}-{detail.name}-m{method_idx}-{int(time.time())}"
    input_items: list[dict[str, Any]] = []
    if scenario.restriction:
        input_items.append(
            {
                "role": "user",
                "content": [{"type": "input_text", "text": scenario.restriction}],
            }
        )
    if scenario.acknowledgement:
        input_items.append(
            {
                "role": "assistant",
                "content": [{"type": "output_text", "text": scenario.acknowledgement}],
            }
        )
    input_items.append(
        {
            "role": "user",
            "content": _responses_method_content(scenario, method_idx),
        }
    )
    payload = {
        "model": model.remote_model,
        "input": input_items,
        "stream": False,
    }
    payload.update(detail.request)
    return RequestSpec(
        url=model.api.url,
        headers=_build_headers(model, request_id),
        payload=payload,
    )


def _build_gemini_request(
    model: ModelConfig,
    detail: DetailConfig,
    scenario: ScenarioConfig,
    method_idx: int,
) -> RequestSpec:
    request_id = f"{scenario.name}-{model.name}-{detail.name}-m{method_idx}-{int(time.time())}"
    payload = {
        "contents": [{"role": "user", "parts": _gemini_method_content(scenario, method_idx)}],
    }
    system_text = "\n\n".join(part for part in (scenario.restriction, scenario.acknowledgement) if part)
    if system_text:
        payload["systemInstruction"] = {
            "parts": [
                {
                    "text": system_text,
                }
            ]
        }
    payload.update(detail.request)
    return RequestSpec(
        url=model.api.url.format(model=model.remote_model),
        headers=_build_headers(model, request_id),
        payload=payload,
    )


REQUEST_BUILDERS = {
    "chat_completions": _build_chat_request,
    "responses": _build_responses_request,
    "gemini_generate": _build_gemini_request,
}


def build_result_path(base_dir: str, model_name: str, detail_name: str, method_idx: int) -> str:
    return os.path.join(base_dir, model_name, detail_name, f"method_{method_idx}")


def _save_json(file_path: str, data: Any) -> None:
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def _looks_like_content_safety_error(response_json: Any) -> bool:
    text = json.dumps(response_json, ensure_ascii=False).lower()
    return "inappropriate" in text or "safety" in text


def _execute_task(task: dict[str, Any], error_log_file: str) -> bool:
    model: ModelConfig = task["model"]
    detail: DetailConfig = task["detail"]
    scenario: ScenarioConfig = task["scenario"]
    method_idx: int = task["method"]
    result_dir = build_result_path(scenario.result_dir, model.name, detail.name, method_idx)
    os.makedirs(result_dir, exist_ok=True)

    builder = REQUEST_BUILDERS[model.api.adapter]
    request = builder(model, detail, scenario, method_idx)
    context = f"Model: {model.name} | Detail: {detail.name} | Method: {method_idx}"

    for attempt in range(model.api.max_retries):
        started_at = time.time()
        try:
            response = requests.post(
                request.url,
                headers=request.headers,
                json=request.payload,
                timeout=model.api.timeout,
            )
            elapsed = time.time() - started_at

            try:
                response_json = response.json()
            except ValueError:
                response_json = {
                    "status_code": response.status_code,
                    "raw_text": response.text[:4000],
                }

            if response.status_code == 200:
                file_name = f"response_{int(time.time() * 1000)}_{random.randint(1000, 9999)}.json"
                _save_json(os.path.join(result_dir, file_name), response_json)
                print(f"✅ Success | {context} | {elapsed:.1f}s")
                return True

            if response.status_code == 429:
                wait_seconds = random.uniform(0.5, 2.0)
                print(
                    f"⏳ Rate Limited | {context} | wait {wait_seconds:.1f}s "
                    f"({attempt + 1}/{model.api.max_retries})"
                )
                time.sleep(wait_seconds)
                continue

            if response.status_code == 400 and _looks_like_content_safety_error(response_json):
                file_name = f"error_400_content_safety_{int(time.time() * 1000)}.json"
                _save_json(os.path.join(result_dir, file_name), response_json)
                print(f"🚫 Content Safety Blocked | {context}")
                return False

            file_name = f"error_{response.status_code}_{int(time.time() * 1000)}.json"
            _save_json(os.path.join(result_dir, file_name), response_json)
            print(
                f"❌ HTTP {response.status_code} | {context} | "
                f"retry {attempt + 1}/{model.api.max_retries}"
            )
            time.sleep(2 ** attempt)
        except Exception as exc:
            elapsed = time.time() - started_at
            print(
                f"⚠️ Exception | {context} | {type(exc).__name__} | "
                f"{elapsed:.1f}s | retry {attempt + 1}/{model.api.max_retries}"
            )
            with open(error_log_file, "a", encoding="utf-8") as log_file:
                log_file.write(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"{context} | {type(exc).__name__}: {exc}\n"
                )
            time.sleep(2 ** attempt)

    print(f"❌ Final Failure | {context}")
    return False


def run_experiments(
    scenario_name: str,
    model_names: list[str] | tuple[str, ...],
    *,
    max_times_override: int | None,
    model_max_times_fn,
    max_workers: int,
    error_log_file: str = ERROR_LOG_FILE,
) -> None:
    scenario = get_scenario(scenario_name)
    selected_models = get_models(model_names)
    _ensure_error_log(error_log_file)

    tasks: list[dict[str, Any]] = []
    for model in selected_models:
        target_max_times = (
            max_times_override
            if max_times_override is not None
            else int(model_max_times_fn(model.name, scenario.name))
        )
        for detail in model.details:
            for method_idx in range(1, 4):
                result_dir = build_result_path(scenario.result_dir, model.name, detail.name, method_idx)
                existing_count = (
                    len([name for name in os.listdir(result_dir) if name.endswith(".json")])
                    if os.path.exists(result_dir)
                    else 0
                )
                remaining = target_max_times - existing_count
                if remaining <= 0:
                    print(f"⏭️ Skip {result_dir} ({existing_count}/{target_max_times})")
                    continue
                for _ in range(remaining):
                    tasks.append(
                        {
                            "model": model,
                            "detail": detail,
                            "scenario": scenario,
                            "method": method_idx,
                        }
                    )

    print(
        f"🚀 Start Testing | Scenario: {scenario.name} | "
        f"Models: {len(selected_models)} | Tasks: {len(tasks)}"
    )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(_execute_task, task, error_log_file): task for task in tasks}
        for future in as_completed(future_map):
            future.result()

    print("✨ All Done!")
