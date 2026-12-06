"""Vision-model backends (Google Gemini SDK, Groq, OpenRouter) behind ONE interface.

Every backend exposes the same two methods and returns STRUCTURED results, so a
failure is never hidden inside a prediction string:

    backend.ask(model, image_png, question)           -> ModelResult
    backend.ask_batch(model, image_png, questions)    -> BatchResult

Fairness guarantees (same for every provider):
* the model sees only the PNG bytes and the question text (no metadata);
* images are always sent as PNG, never JPEG;
* temperature, token limits and prompts are module constants that are written
  into every results row (see ``run_config``).

``google-genai`` is imported lazily, so ``evaluation.metrics`` and the REST
providers work without the Gemini SDK installed.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import requests
from dotenv import load_dotenv
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

PRIMARY_MODEL = "gemini-3.1-flash-lite"
DEFAULT_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
)

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

GROQ_CANDIDATE_MODELS: tuple[str, ...] = (
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "qwen/qwen3.8-27b",
)

OPENROUTER_CANDIDATE_MODELS: tuple[str, ...] = (
    "qwen/qwen2.5-vl-7b-instruct:free",
    "meta-llama/llama-3.2-11b-vision-instruct:free",
    "google/gemini-2.0-flash-exp:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "particle-ai/particle-1:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
)

EXCLUDED_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "embedding", "imagen", "veo", "tts", "-image", "nano-banana", "deep-research",
)

SYSTEM_PROMPT = (
    "You are a strict visual question answering engine. "
    "Reply with ONLY the final short answer as a single lowercase word or digit. "
    "Do NOT include punctuation, quotes, units, articles, markdown, or any explanation."
)

BATCH_SYSTEM_PROMPT = (
    "You are a strict visual question answering engine. "
    "Return ONLY a valid JSON object mapping each question ID to a single lowercase word or digit. "
    "Do NOT include markdown fences, commentary, or extra keys."
)

BATCH_USER_PREFIX = (
    "Answer every question about this image. Return ONLY a valid JSON object "
    "mapping each question_id to a single lowercase word or digit:\n"
)

TEMPERATURE = 0.0
MAX_TOKENS_SINGLE = 1024
MAX_TOKENS_BATCH = 4096
IMAGE_ENCODING = "png"
IMAGE_MIME = "image/png"
PROMPT_VERSION = "v2-" + hashlib.sha1(
    (SYSTEM_PROMPT + BATCH_SYSTEM_PROMPT + BATCH_USER_PREFIX).encode("utf-8")
).hexdigest()[:8]

PROTOCOL_BATCHED = "batched_json"
PROTOCOL_SINGLE = "single"

STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_ERROR = "error"
STATUS_UNPARSED = "unparsed"

_BACKOFF_SCHEDULE: tuple[float, ...] = (10.0, 25.0, 45.0)
_RETRYABLE_HTTP = (429, 500, 502, 503, 504)
_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"'retryDelay':\s*'(\d+)s'")
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def run_config(protocol: str) -> dict[str, Any]:
    """Settings that must be identical for every model; stored in each results row."""
    return {
        "protocol": protocol,
        "image_encoding": IMAGE_ENCODING,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS_BATCH if protocol == PROTOCOL_BATCHED else MAX_TOKENS_SINGLE,
        "prompt_version": PROMPT_VERSION,
    }


# ---------------------------------------------------------------------------
# structured results
# ---------------------------------------------------------------------------


@dataclass
class ModelResult:
    """Outcome of ONE question sent on its own."""

    raw_response: str = ""
    parsed_prediction: str = ""
    status: str = STATUS_OK  # ok | empty | error
    error_message: str = ""


@dataclass
class BatchResult:
    """Outcome of one call that answered MANY questions as a JSON object."""

    raw_response: str = ""
    predictions: dict[str, str] = field(default_factory=dict)
    status: str = STATUS_OK  # ok | empty | error | unparsed
    error_message: str = ""


def clean_response(raw: str) -> str:
    """Strip reasoning blocks (<think>...</think>) and whitespace from a reply."""
    return _THINK_RE.sub("", str(raw or "")).strip()


def parse_batch_json_response(raw_text: str) -> dict[str, str]:
    """Extract a {question_id: answer} mapping from a model's batched JSON reply."""
    text = clean_response(raw_text)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): str(v).strip() for k, v in parsed.items() if v is not None}


def build_batch_prompt(questions: Sequence[dict[str, Any]]) -> str:
    question_map = {str(q["question_id"]): str(q["question"]) for q in questions}
    return BATCH_USER_PREFIX + json.dumps(question_map, ensure_ascii=False)


def encode_png(image: Image.Image) -> bytes:
    """Encode a PIL image as PNG bytes (the ONLY image encoding used for every model)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _backoff(attempt: int, floor: float = 0.0) -> float:
    return max(_BACKOFF_SCHEDULE[min(attempt, len(_BACKOFF_SCHEDULE) - 1)], floor)


def _finish_single(content: str | None, error: str) -> ModelResult:
    if content is None:
        return ModelResult(status=STATUS_ERROR, error_message=error)
    parsed = clean_response(content)
    if not parsed:
        return ModelResult(raw_response=content, status=STATUS_EMPTY, error_message="empty response")
    return ModelResult(raw_response=content, parsed_prediction=parsed, status=STATUS_OK)


def _finish_batch(content: str | None, error: str) -> BatchResult:
    if content is None:
        return BatchResult(status=STATUS_ERROR, error_message=error)
    if not clean_response(content):
        return BatchResult(raw_response=content, status=STATUS_EMPTY, error_message="empty response")
    predictions = parse_batch_json_response(content)
    if not predictions:
        return BatchResult(raw_response=content, status=STATUS_UNPARSED, error_message="no JSON object found")
    return BatchResult(raw_response=content, predictions=predictions, status=STATUS_OK)


# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------


def get_secret(env_var: str, default: str = "") -> str:
    """Read a secret from environment / .env first, falling back safely to st.secrets."""
    load_dotenv()
    value = os.getenv(env_var, "").strip()
    if value:
        return value
    try:
        import streamlit as st

        secret_val = st.secrets.get(env_var, "")
        if secret_val is not None:
            resolved = str(secret_val).strip()
            if resolved:
                return resolved
    except Exception:  # noqa: BLE001 - streamlit not active or no secrets.toml
        pass
    return default


def _parse_comma_keys(env_var: str, api_key: str | None = None) -> list[str]:
    """Load one or more comma-separated API keys from env/.env or st.secrets."""
    raw = api_key if api_key is not None else get_secret(env_var, "")
    keys: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in keys:
            keys.append(cleaned)
    if not keys:
        raise ValueError(
            f"{env_var} is not set. Add {env_var} in Streamlit Secrets (for cloud deployment) "
            "or in your local .env file."
        )
    return keys


def parse_api_keys(api_key: str | None = None) -> list[str]:
    return _parse_comma_keys("GEMINI_API_KEY", api_key=api_key)


def parse_openrouter_keys(api_key: str | None = None) -> list[str]:
    return _parse_comma_keys("OPENROUTER_API_KEY", api_key=api_key)


def parse_groq_keys(api_key: str | None = None) -> list[str]:
    return _parse_comma_keys("GROQ_API_KEY", api_key=api_key)


# ---------------------------------------------------------------------------
# Gemini (google-genai SDK, imported lazily)
# ---------------------------------------------------------------------------


def _genai_modules() -> tuple[Any, Any, Any]:
    try:
        from google import genai
        from google.genai import errors, types
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "The Gemini provider needs the google-genai package: pip install google-genai"
        ) from exc
    return genai, errors, types


def _error_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def _is_429_error(exc: Exception) -> bool:
    status = str(getattr(exc, "status", "") or "").upper()
    lowered = str(exc).lower()
    return _error_code(exc) == 429 or "RESOURCE_EXHAUSTED" in status or "429" in lowered or "resource_exhausted" in lowered


def _is_retryable_error(exc: Exception) -> bool:
    message = str(exc)
    if "PerDay" in message or "limit: 0" in message:
        return False  # daily quota exhausted: waiting will not help
    status = str(getattr(exc, "status", "") or "").upper()
    if _error_code(exc) in (429, 500, 502, 503, 504) or "RESOURCE_EXHAUSTED" in status or "UNAVAILABLE" in status:
        return True
    lowered = message.lower()
    return any(tok in lowered for tok in ("429", "502", "503", "504", "rate limit", "unavailable", "timeout", "timed out"))


def _compute_backoff_seconds(exc: Exception, attempt: int, base_delay: float) -> float:
    scheduled = _backoff(attempt)
    msg = str(exc)
    match = _RETRY_IN_RE.search(msg) or _RETRY_DELAY_RE.search(msg)
    if match:
        return max(float(match.group(1)) + 1.0, scheduled)
    return max(scheduled, base_delay)


class GeminiClientPool:
    """Thread-safe pool of google-genai clients with key rotation on 429."""

    provider_name = "Gemini"

    def __init__(self, api_keys: list[str], timeout_ms: int = 20000) -> None:
        if not api_keys:
            raise ValueError("At least one API key is required.")
        self._api_keys = list(api_keys)
        self._timeout_ms = timeout_ms
        self._clients: dict[int, Any] = {}
        self._index = 0
        self._lock = threading.Lock()

    @property
    def size(self) -> int:
        return len(self._api_keys)

    def _get_or_create_client(self, index: int) -> Any:
        if index not in self._clients:
            genai, _errors, types = _genai_modules()
            self._clients[index] = genai.Client(
                api_key=self._api_keys[index],
                http_options=types.HttpOptions(timeout=self._timeout_ms),
            )
        return self._clients[index]

    def get_client(self) -> tuple[Any, int]:
        with self._lock:
            return self._get_or_create_client(self._index), self._index

    def rotate(self, failed_index: int | None = None) -> tuple[Any, int, bool]:
        with self._lock:
            if len(self._api_keys) <= 1:
                return self._get_or_create_client(self._index), self._index, False
            if failed_index is None or self._index == failed_index:
                self._index = (self._index + 1) % len(self._api_keys)
            return self._get_or_create_client(self._index), self._index, True

    def _generate(
        self,
        model: str,
        image_png: bytes,
        text: str,
        system_instruction: str,
        max_tokens: int,
        delay_seconds: float,
        max_retries: int,
    ) -> tuple[str | None, str]:
        _genai, _errors, types = _genai_modules()
        config = types.GenerateContentConfig(
            temperature=TEMPERATURE,
            system_instruction=system_instruction,
            max_output_tokens=max_tokens,
        )
        contents = [types.Part.from_bytes(data=image_png, mime_type=IMAGE_MIME), text]
        rotations = 0
        last_error = ""

        for attempt in range(max_retries + 1):
            client, key_idx = self.get_client()
            try:
                response = client.models.generate_content(model=model, contents=contents, config=config)
                try:
                    content = response.text or ""
                except Exception:  # noqa: BLE001 - blocked / no candidates -> treated as empty
                    content = ""
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
                return content, ""
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                if _is_429_error(exc) and self.size > 1 and rotations < self.size - 1 and attempt < max_retries:
                    _c, next_idx, rotated = self.rotate(failed_index=key_idx)
                    if rotated:
                        rotations += 1
                        logger.warning("429 for %s on key #%d; rotated to key #%d.", model, key_idx + 1, next_idx + 1)
                        continue
                if _is_retryable_error(exc) and attempt < max_retries:
                    rotations = 0
                    wait = _compute_backoff_seconds(exc, attempt, delay_seconds)
                    logger.warning("Transient error for %s (attempt %d/%d). Retrying in %.1fs...", model, attempt + 1, max_retries, wait)
                    time.sleep(wait)
                    continue
                logger.error("Gemini error for %s: %s", model, last_error)
                return None, last_error
        return None, last_error or "max retries exceeded"

    def ask(self, model: str, image_png: bytes, question: str, delay_seconds: float = 1.5, max_retries: int = 3) -> ModelResult:
        content, err = self._generate(model, image_png, question, SYSTEM_PROMPT, MAX_TOKENS_SINGLE, delay_seconds, max_retries)
        return _finish_single(content, err)

    def ask_batch(self, model: str, image_png: bytes, questions: Sequence[dict[str, Any]], delay_seconds: float = 1.5, max_retries: int = 3) -> BatchResult:
        content, err = self._generate(model, image_png, build_batch_prompt(questions), BATCH_SYSTEM_PROMPT, MAX_TOKENS_BATCH, delay_seconds, max_retries)
        return _finish_batch(content, err)


# ---------------------------------------------------------------------------
# OpenAI-compatible REST providers (Groq, OpenRouter)
# ---------------------------------------------------------------------------


class OpenAICompatibleVisionClient:
    """Thread-safe OpenAI-compatible REST client with key rotation."""

    provider_name: str = "OpenAI-Compatible"

    def __init__(
        self,
        api_keys: list[str],
        api_url: str,
        models_url: str,
        extra_headers: dict[str, str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_keys:
            raise ValueError(f"At least one {self.provider_name} API key is required.")
        self._api_keys = list(api_keys)
        self._api_url = api_url
        self._models_url = models_url
        self._extra_headers = dict(extra_headers or {})
        self._timeout_seconds = timeout_seconds
        self._index = 0
        self._lock = threading.Lock()
        self._session = requests.Session()

    @property
    def size(self) -> int:
        return len(self._api_keys)

    def get_key(self) -> tuple[str, int]:
        with self._lock:
            return self._api_keys[self._index], self._index

    def rotate(self, failed_index: int | None = None) -> tuple[str, int, bool]:
        with self._lock:
            if len(self._api_keys) <= 1:
                return self._api_keys[self._index], self._index, False
            if failed_index is None or self._index == failed_index:
                self._index = (self._index + 1) % len(self._api_keys)
            return self._api_keys[self._index], self._index, True

    def chat_completion(
        self,
        model: str,
        image_b64: str,
        question: str,
        system_prompt: str = SYSTEM_PROMPT,
        temperature: float = TEMPERATURE,
        max_tokens: int = MAX_TOKENS_SINGLE,
    ) -> requests.Response:
        api_key, _ = self.get_key()
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", **self._extra_headers}
        payload = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": f"data:{IMAGE_MIME};base64,{image_b64}"}},
                    ],
                },
            ],
        }
        return self._session.post(self._api_url, headers=headers, json=payload, timeout=self._timeout_seconds)

    def _call(
        self,
        model: str,
        image_png: bytes,
        text: str,
        system_prompt: str,
        max_tokens: int,
        delay_seconds: float,
        max_retries: int,
    ) -> tuple[str | None, str]:
        image_b64 = base64.b64encode(image_png).decode("utf-8")
        rotations = 0
        last_error = ""

        for attempt in range(max_retries + 1):
            _, key_idx = self.get_key()
            try:
                resp = self.chat_completion(model, image_b64, text, system_prompt, TEMPERATURE, max_tokens)
            except requests.RequestException as exc:
                last_error = f"request error: {str(exc)[:200]}"
                if attempt < max_retries:
                    time.sleep(_backoff(attempt))
                    continue
                return None, last_error

            if resp.status_code == 200:
                try:
                    content = resp.json()["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    return None, f"malformed response: {exc}"
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
                return str(content or ""), ""

            last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if resp.status_code == 429 and "free-models-per-day" in resp.text:
                logger.error("%s daily free-tier limit exhausted for %s.", self.provider_name, model)
                return None, last_error
            if resp.status_code == 429 and self.size > 1 and rotations < self.size - 1 and attempt < max_retries:
                _k, next_idx, rotated = self.rotate(failed_index=key_idx)
                if rotated:
                    rotations += 1
                    logger.warning("%s 429 for %s on key #%d; rotated to key #%d.", self.provider_name, model, key_idx + 1, next_idx + 1)
                    continue
            if resp.status_code in _RETRYABLE_HTTP and attempt < max_retries:
                rotations = 0
                wait = _backoff(attempt)
                logger.warning("%s HTTP %s for %s (attempt %d/%d). Retrying in %.1fs...", self.provider_name, resp.status_code, model, attempt + 1, max_retries, wait)
                time.sleep(wait)
                continue
            logger.error("%s error for %s: %s", self.provider_name, model, last_error)
            return None, last_error
        return None, last_error or "max retries exceeded"

    def ask(self, model: str, image_png: bytes, question: str, delay_seconds: float = 1.5, max_retries: int = 3) -> ModelResult:
        content, err = self._call(model, image_png, question, SYSTEM_PROMPT, MAX_TOKENS_SINGLE, delay_seconds, max_retries)
        return _finish_single(content, err)

    def ask_batch(self, model: str, image_png: bytes, questions: Sequence[dict[str, Any]], delay_seconds: float = 1.5, max_retries: int = 3) -> BatchResult:
        content, err = self._call(model, image_png, build_batch_prompt(questions), BATCH_SYSTEM_PROMPT, MAX_TOKENS_BATCH, delay_seconds, max_retries)
        return _finish_batch(content, err)


class OpenRouterClient(OpenAICompatibleVisionClient):
    provider_name = "OpenRouter"

    def __init__(self, api_keys: list[str], timeout_seconds: float = 30.0) -> None:
        super().__init__(
            api_keys=api_keys,
            api_url=OPENROUTER_API_URL,
            models_url=OPENROUTER_MODELS_URL,
            extra_headers={"X-Title": "Visual Task Factory"},
            timeout_seconds=timeout_seconds,
        )

    def list_free_vision_models(self) -> list[str]:
        resp = self._session.get(self._models_url, timeout=15.0)
        resp.raise_for_status()
        return [
            str(m["id"])
            for m in resp.json().get("data", [])
            if str(m.get("id", "")).endswith(":free")
            and "image" in (m.get("architecture", {}).get("input_modalities") or [])
        ]


class GroqClient(OpenAICompatibleVisionClient):
    provider_name = "Groq"

    def __init__(self, api_keys: list[str], timeout_seconds: float = 30.0) -> None:
        super().__init__(api_keys=api_keys, api_url=GROQ_API_URL, models_url=GROQ_MODELS_URL, timeout_seconds=timeout_seconds)

    def list_models(self) -> list[str]:
        api_key, _ = self.get_key()
        resp = self._session.get(self._models_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=15.0)
        resp.raise_for_status()
        return [str(m["id"]) for m in resp.json().get("data", []) if "id" in m]


# ---------------------------------------------------------------------------
# client factories
# ---------------------------------------------------------------------------


def create_key_pool(api_key: str | None = None) -> GeminiClientPool:
    keys = parse_api_keys(api_key=api_key)
    logger.info("Initialized GeminiClientPool with %d API key(s).", len(keys))
    return GeminiClientPool(api_keys=keys)


def create_client(api_key: str | None = None) -> GeminiClientPool:
    """Gemini backend using only the FIRST configured key."""
    return GeminiClientPool(api_keys=parse_api_keys(api_key=api_key)[:1])


def create_openrouter_client(api_key: str | None = None) -> OpenRouterClient:
    keys = parse_openrouter_keys(api_key=api_key)
    logger.info("Initialized OpenRouterClient with %d API key(s).", len(keys))
    return OpenRouterClient(api_keys=keys)


def create_groq_client(api_key: str | None = None) -> GroqClient:
    keys = parse_groq_keys(api_key=api_key)
    logger.info("Initialized GroqClient with %d API key(s).", len(keys))
    return GroqClient(api_keys=keys)


# ---------------------------------------------------------------------------
# convenience wrappers (PIL in, structured result out)
# ---------------------------------------------------------------------------


def ask_model(client: Any, model: str, image: Image.Image, question: str, delay_seconds: float = 1.5, max_retries: int = 3) -> ModelResult:
    """Ask ONE question about a PIL image through any backend."""
    return client.ask(model, encode_png(image), question, delay_seconds=delay_seconds, max_retries=max_retries)


def ask_model_batch(client: Any, model: str, image: Image.Image, questions: Sequence[dict[str, Any]], delay_seconds: float = 1.5, max_retries: int = 3) -> BatchResult:
    """Ask all ``questions`` for one image in a single call through any backend."""
    return client.ask_batch(model, encode_png(image), questions, delay_seconds=delay_seconds, max_retries=max_retries)


query_model = ask_model  # backwards-compatible alias


# ---------------------------------------------------------------------------
# model discovery
# ---------------------------------------------------------------------------


def _is_candidate_gemini_model(model_obj: Any, primary_model: str) -> str | None:
    raw_name = str(getattr(model_obj, "name", "") or "")
    model_id = raw_name.removeprefix("models/")
    if not model_id or model_id == primary_model:
        return None
    lowered = model_id.lower()
    if not lowered.startswith("gemini-") or any(x in lowered for x in EXCLUDED_MODEL_SUBSTRINGS):
        return None
    if "generateContent" not in (getattr(model_obj, "supported_actions", None) or []):
        return None
    return model_id


def _ping_model(pool: GeminiClientPool, model: str) -> bool:
    """Verify a Gemini model answers a tiny text request, rotating keys on 429."""
    _genai, _errors, types = _genai_modules()
    for _ in range(pool.size):
        client, key_idx = pool.get_client()
        try:
            client.models.generate_content(
                model=model,
                contents="ok",
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=1),
            )
            return True
        except Exception as exc:  # noqa: BLE001
            if _is_429_error(exc) and pool.size > 1:
                _c, next_idx, rotated = pool.rotate(failed_index=key_idx)
                if rotated:
                    logger.info("Ping 429 on %s; rotated to API key #%d.", model, next_idx + 1)
                    continue
            logger.info("Skipping unavailable model %s (%s)", model, exc)
            return False
    return False


def discover_working_models(client: GeminiClientPool, primary_model: str = PRIMARY_MODEL, max_additional: int = 1) -> list[str]:
    """Return working Gemini models: ``primary_model`` plus up to ``max_additional`` others."""
    target_count = max(1, 1 + max_additional)
    working: list[str] = []
    if _ping_model(client, primary_model):
        working.append(primary_model)

    active_client, _ = client.get_client()
    try:
        listed = list(active_client.models.list())
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not list models (%s).", exc)
        return working or [primary_model]

    candidates: list[str] = []
    for model_obj in listed:
        candidate = _is_candidate_gemini_model(model_obj, primary_model=primary_model)
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    preferred_first = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
    ordered = [m for m in preferred_first if m in candidates] + [m for m in candidates if m not in preferred_first]
    for candidate in ordered:
        if len(working) >= target_count:
            break
        if _ping_model(client, candidate):
            working.append(candidate)

    if not working:
        raise RuntimeError("No working Gemini models passed the availability ping. Check API key and quota.")
    logger.info("Active evaluation models: %s", working)
    return working


def _probe_rest_models(client: OpenAICompatibleVisionClient, candidates: Sequence[str], max_models: int, label: str) -> list[str]:
    probe_b64 = base64.b64encode(encode_png(Image.new("RGB", (32, 32), color=(255, 0, 0)))).decode("utf-8")
    working: list[str] = []
    for candidate in candidates:
        if len(working) >= max_models:
            break
        try:
            resp = client.chat_completion(candidate, probe_b64, "What color is this image?")
            if resp.status_code == 429 and "free-models-per-day" in resp.text:
                raise RuntimeError(f"{label} daily free-tier limit reached on this API key.")
            if resp.status_code != 200:
                logger.info("Skipping %s model %s (HTTP %s).", label, candidate, resp.status_code)
                continue
            content = resp.json().get("choices", [{}])[0].get("message", {}).get("content")
            if not content or not str(content).strip():
                logger.info("Skipping %s model %s (empty content).", label, candidate)
                continue
            working.append(candidate)
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.info("Skipping %s model %s after probe error: %s", label, candidate, exc)
    if not working:
        raise RuntimeError(f"No vision-capable {label} models passed the probe check.")
    logger.info("Active %s evaluation models: %s", label, working)
    return working


def discover_openrouter_models(client: OpenRouterClient, max_models: int = 2) -> list[str]:
    try:
        live = client.list_free_vision_models()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to list OpenRouter models (%s); using fallback list.", exc)
        live = list(OPENROUTER_CANDIDATE_MODELS)
    live_set = set(live)
    ordered = [m for m in OPENROUTER_CANDIDATE_MODELS if m in live_set] + [m for m in live if m not in OPENROUTER_CANDIDATE_MODELS]
    return _probe_rest_models(client, ordered, max_models, "OpenRouter")


def discover_groq_models(client: GroqClient, max_models: int = 1) -> list[str]:
    try:
        available = set(client.list_models())
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to list Groq models (%s); using candidate list.", exc)
        available = set()
    ordered = [m for m in GROQ_CANDIDATE_MODELS if m in available] if available else list(GROQ_CANDIDATE_MODELS)
    if not ordered:
        ordered = sorted(available)
    return _probe_rest_models(client, ordered, max_models, "Groq")
