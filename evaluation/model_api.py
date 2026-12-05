"""Multi-provider vision API wrapper supporting OpenRouter REST and Google Gemini SDK."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import threading
import time
from typing import Any, Sequence

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from PIL import Image

logger = logging.getLogger(__name__)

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
    "embedding",
    "imagen",
    "veo",
    "tts",
    "-image",
    "nano-banana",
    "deep-research",
)

SYSTEM_PROMPT = (
    "You are a strict visual question answering engine. "
    "Reply with ONLY the final short answer as a single lowercase word or digit. "
    "Do NOT include punctuation, quotes, units, articles, markdown, or any explanation."
)

_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"'retryDelay':\s*'(\d+)s'")
_BACKOFF_SCHEDULE: tuple[float, ...] = (10.0, 25.0, 45.0)


def _parse_comma_keys(env_var: str, api_key: str | None = None) -> list[str]:
    """Load and parse one or more comma-separated API keys from .env."""
    load_dotenv()
    raw = api_key if api_key is not None else os.getenv(env_var, "")
    keys: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in keys:
            keys.append(cleaned)
    if not keys:
        raise ValueError(
            f"{env_var} is not set. Add {env_var}=your_key (or key1,key2) to .env."
        )
    return keys


def parse_api_keys(api_key: str | None = None) -> list[str]:
    """Load and parse comma-separated GEMINI_API_KEY values from .env."""
    return _parse_comma_keys("GEMINI_API_KEY", api_key=api_key)


def parse_openrouter_keys(api_key: str | None = None) -> list[str]:
    """Load and parse comma-separated OPENROUTER_API_KEY values from .env."""
    return _parse_comma_keys("OPENROUTER_API_KEY", api_key=api_key)


def parse_groq_keys(api_key: str | None = None) -> list[str]:
    """Load and parse comma-separated GROQ_API_KEY values from .env."""
    return _parse_comma_keys("GROQ_API_KEY", api_key=api_key)


class GeminiClientPool:
    """Thread-safe pool of google-genai Clients with automatic rotation on 429."""

    def __init__(self, api_keys: list[str], timeout_ms: int = 20000) -> None:
        if not api_keys:
            raise ValueError("At least one API key is required.")
        self._api_keys = list(api_keys)
        self._timeout_ms = timeout_ms
        self._clients: dict[int, genai.Client] = {}
        self._index = 0
        self._lock = threading.Lock()

    @property
    def size(self) -> int:
        return len(self._api_keys)

    def _get_or_create_client(self, index: int) -> genai.Client:
        if index not in self._clients:
            self._clients[index] = genai.Client(
                api_key=self._api_keys[index],
                http_options=types.HttpOptions(timeout=self._timeout_ms),
            )
        return self._clients[index]

    def get_client(self) -> tuple[genai.Client, int]:
        """Return the currently active (client, key_index)."""
        with self._lock:
            return self._get_or_create_client(self._index), self._index

    def rotate(self, failed_index: int | None = None) -> tuple[genai.Client, int, bool]:
        """Advance to the next API key when rate-limited and return (client, idx, rotated)."""
        with self._lock:
            if len(self._api_keys) <= 1:
                return self._get_or_create_client(self._index), self._index, False
            if failed_index is None or self._index == failed_index:
                self._index = (self._index + 1) % len(self._api_keys)
            return self._get_or_create_client(self._index), self._index, True


class OpenAICompatibleVisionClient:
    """Thread-safe OpenAI-compatible REST client (OpenRouter / Groq) with key rotation."""

    provider_name: str = "OpenAI-Compatible"

    def __init__(
        self,
        api_keys: list[str],
        api_url: str,
        models_url: str,
        image_mime: str = "image/png",
        extra_headers: dict[str, str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_keys:
            raise ValueError(f"At least one {self.provider_name} API key is required.")
        self._api_keys = list(api_keys)
        self._api_url = api_url
        self._models_url = models_url
        self._image_mime = image_mime
        self._extra_headers = dict(extra_headers or {})
        self._timeout_seconds = timeout_seconds
        self._index = 0
        self._lock = threading.Lock()
        self._session = requests.Session()

    @property
    def size(self) -> int:
        return len(self._api_keys)

    @property
    def image_mime(self) -> str:
        return self._image_mime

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
        temperature: float = 0.0,
    ) -> requests.Response:
        """Send an OpenAI-compatible multimodal chat completion request."""
        api_key, _ = self.get_key()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **self._extra_headers,
        }
        payload = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{self._image_mime};base64,{image_b64}"},
                        },
                    ],
                },
            ],
        }
        return self._session.post(
            self._api_url,
            headers=headers,
            json=payload,
            timeout=self._timeout_seconds,
        )


class OpenRouterClient(OpenAICompatibleVisionClient):
    """OpenRouter REST client for OpenAI-compatible multimodal chat."""

    provider_name = "OpenRouter"

    def __init__(self, api_keys: list[str], timeout_seconds: float = 30.0) -> None:
        super().__init__(
            api_keys=api_keys,
            api_url=OPENROUTER_API_URL,
            models_url=OPENROUTER_MODELS_URL,
            image_mime="image/png",
            extra_headers={"X-Title": "Visual Task Factory"},
            timeout_seconds=timeout_seconds,
        )

    def list_free_vision_models(self) -> list[str]:
        """Fetch currently active :free image-capable model IDs from OpenRouter."""
        resp = self._session.get(self._models_url, timeout=15.0)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        return [
            str(m["id"])
            for m in data
            if str(m.get("id", "")).endswith(":free")
            and "image" in (m.get("architecture", {}).get("input_modalities") or [])
        ]


class GroqClient(OpenAICompatibleVisionClient):
    """Groq OpenAI-compatible REST client for vision chat completions."""

    provider_name = "Groq"

    def __init__(self, api_keys: list[str], timeout_seconds: float = 30.0) -> None:
        super().__init__(
            api_keys=api_keys,
            api_url=GROQ_API_URL,
            models_url=GROQ_MODELS_URL,
            image_mime="image/jpeg",
            timeout_seconds=timeout_seconds,
        )

    def list_models(self) -> list[str]:
        """Fetch model IDs available on the active Groq API key."""
        api_key, _ = self.get_key()
        resp = self._session.get(
            self._models_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15.0,
        )
        resp.raise_for_status()
        return [str(m["id"]) for m in resp.json().get("data", []) if "id" in m]


def create_client(api_key: str | None = None) -> genai.Client:
    """Load the first GEMINI_API_KEY from .env and initialize a google-genai Client."""
    keys = parse_api_keys(api_key=api_key)
    return genai.Client(
        api_key=keys[0],
        http_options=types.HttpOptions(timeout=20000),
    )


def create_key_pool(api_key: str | None = None) -> GeminiClientPool:
    """Load comma-separated GEMINI_API_KEY values from .env into a GeminiClientPool."""
    keys = parse_api_keys(api_key=api_key)
    logger.info("Initialized GeminiClientPool with %d API key(s).", len(keys))
    return GeminiClientPool(api_keys=keys)


def create_openrouter_client(api_key: str | None = None) -> OpenRouterClient:
    """Load OPENROUTER_API_KEY from .env into an OpenRouterClient."""
    keys = parse_openrouter_keys(api_key=api_key)
    logger.info("Initialized OpenRouterClient with %d API key(s).", len(keys))
    return OpenRouterClient(api_keys=keys)


def create_groq_client(api_key: str | None = None) -> GroqClient:
    """Load GROQ_API_KEY from .env into a GroqClient."""
    keys = parse_groq_keys(api_key=api_key)
    logger.info("Initialized GroqClient with %d API key(s).", len(keys))
    return GroqClient(api_keys=keys)


def _encode_pil_png_base64(image: Image.Image) -> str:
    """Encode a PIL.Image to a base64 PNG string in memory."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _encode_pil_jpeg_base64(
    image: Image.Image,
    max_dim: int = 1024,
    quality: int = 92,
) -> str:
    """Resize image cleanly to max_dim and encode as JPEG base64 under Groq's 4MB limit."""
    rgb = image.convert("RGB")
    if max(rgb.size) > max_dim:
        rgb = rgb.copy()
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _encode_image_for_rest_client(
    client: OpenAICompatibleVisionClient,
    image: Image.Image,
) -> str:
    """Encode PIL.Image appropriately for the REST client (JPEG resized for Groq)."""
    if isinstance(client, GroqClient):
        return _encode_pil_jpeg_base64(image, max_dim=1024, quality=92)
    return _encode_pil_png_base64(image)


def _resolve_client(client_or_pool: Any) -> tuple[Any, int | None]:
    """Return (genai.Client, key_index_or_None) from either a Client or GeminiClientPool."""
    if isinstance(client_or_pool, GeminiClientPool):
        return client_or_pool.get_client()
    return client_or_pool, None


def _is_429_error(exc: Exception) -> bool:
    """Return True if the error indicates 429 RESOURCE_EXHAUSTED / rate limit."""
    if isinstance(exc, errors.APIError):
        status = str(exc.status or "").upper()
        if exc.code == 429 or "RESOURCE_EXHAUSTED" in status:
            return True
    lowered = str(exc).lower()
    return "429" in lowered or "resource_exhausted" in lowered


def _is_retryable_error(exc: Exception) -> bool:
    """Return True if an API error is transient (429, 5xx, or timeout)."""
    message = str(exc)
    if "PerDay" in message or "limit: 0" in message:
        return False
    if isinstance(exc, errors.APIError):
        status = str(exc.status or "").upper()
        if exc.code in (429, 503) or "RESOURCE_EXHAUSTED" in status or "UNAVAILABLE" in status:
            return True
    lowered = message.lower()
    return (
        "429" in lowered
        or "502" in lowered
        or "503" in lowered
        or "504" in lowered
        or "rate limit" in lowered
        or "unavailable" in lowered
        or "timeout" in lowered
        or "timed out" in lowered
    )


def _compute_backoff_seconds(exc: Exception, attempt: int, base_delay: float) -> float:
    """Use explicit (10s, 25s, 45s) backoff schedule or server retryDelay if larger."""
    scheduled = _BACKOFF_SCHEDULE[min(attempt, len(_BACKOFF_SCHEDULE) - 1)]
    msg = str(exc)
    match = _RETRY_IN_RE.search(msg) or _RETRY_DELAY_RE.search(msg)
    if match:
        server_delay = float(match.group(1)) + 1.0
        return max(server_delay, scheduled)
    return max(scheduled, base_delay)


def _is_candidate_gemini_model(model_obj: types.Model, primary_model: str) -> str | None:
    """Return normalized model ID if it is a valid generateContent Gemini candidate."""
    raw_name = str(getattr(model_obj, "name", "") or "")
    model_id = raw_name.removeprefix("models/")
    if not model_id or model_id == primary_model:
        return None

    lowered = model_id.lower()
    if not lowered.startswith("gemini-"):
        return None

    if any(excluded in lowered for excluded in EXCLUDED_MODEL_SUBSTRINGS):
        return None

    actions = getattr(model_obj, "supported_actions", None) or []
    if "generateContent" not in actions:
        return None

    return model_id


def _ping_model(client_or_pool: Any, model: str) -> bool:
    """Verify a Gemini model responds to a quick 1-token text ping, rotating keys on 429."""
    attempts = client_or_pool.size if isinstance(client_or_pool, GeminiClientPool) else 1
    for _ in range(attempts):
        active_client, key_idx = _resolve_client(client_or_pool)
        try:
            active_client.models.generate_content(
                model=model,
                contents="ok",
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=1,
                ),
            )
            return True
        except errors.APIError as exc:
            if _is_429_error(exc) and isinstance(client_or_pool, GeminiClientPool):
                _, next_idx, rotated = client_or_pool.rotate(failed_index=key_idx)
                if rotated:
                    logger.info(
                        "Ping 429 on %s; rotated to API key #%d.", model, next_idx + 1
                    )
                    continue
            logger.info("Skipping unavailable model %s (%s %s)", model, exc.code, exc.status)
            return False
        except Exception as exc:  # noqa: BLE001
            logger.info("Skipping model %s after ping failure: %s", model, exc)
            return False
    return False


def discover_working_models(
    client: Any,
    primary_model: str = PRIMARY_MODEL,
    max_additional: int = 1,
) -> list[str]:
    """Return working Gemini models, prioritizing primary_model plus up to max_additional."""
    target_count = max(1, 1 + max_additional)
    working: list[str] = []

    if _ping_model(client, primary_model):
        working.append(primary_model)

    active_client, _ = _resolve_client(client)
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

    preferred_first = [
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]
    ordered_candidates = [m for m in preferred_first if m in candidates] + [
        m for m in candidates if m not in preferred_first
    ]

    for candidate in ordered_candidates:
        if len(working) >= target_count:
            break
        if _ping_model(client, candidate):
            working.append(candidate)

    if not working:
        raise RuntimeError(
            "No working Gemini models passed the availability ping. Check API key and quota."
        )

    logger.info("Active evaluation models: %s", working)
    return working


def discover_openrouter_models(
    client: OpenRouterClient,
    max_models: int = 2,
) -> list[str]:
    """Discover up to max_models live, responsive :free vision models on OpenRouter."""
    try:
        live_free_vision = client.list_free_vision_models()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to list OpenRouter models (%s); using fallback list.", exc)
        live_free_vision = list(OPENROUTER_CANDIDATE_MODELS)

    live_set = set(live_free_vision)
    ordered_candidates = [m for m in OPENROUTER_CANDIDATE_MODELS if m in live_set] + [
        m for m in live_free_vision if m not in OPENROUTER_CANDIDATE_MODELS
    ]

    # Quick 1-image probe to exclude models returning 400/404/429 or empty content.
    probe_img = Image.new("RGB", (32, 32), color=(255, 0, 0))
    probe_b64 = _encode_pil_png_base64(probe_img)
    working: list[str] = []

    for candidate in ordered_candidates:
        if len(working) >= max_models:
            break
        try:
            resp = client.chat_completion(
                model=candidate,
                image_b64=probe_b64,
                question="What color is this image?",
            )
            if resp.status_code == 429 and "free-models-per-day" in resp.text:
                raise RuntimeError(
                    "OpenRouter daily free-tier limit (50 requests/day) reached on OPENROUTER_API_KEY."
                )
            if resp.status_code != 200:
                logger.info(
                    "Skipping OpenRouter model %s (HTTP %s).",
                    candidate,
                    resp.status_code,
                )
                continue
            content = (
                resp.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content")
            )
            if not content or not str(content).strip():
                logger.info("Skipping OpenRouter model %s (empty content).", candidate)
                continue
            working.append(candidate)
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.info("Skipping OpenRouter model %s after probe error: %s", candidate, exc)

    if not working:
        raise RuntimeError(
            "No live OpenRouter :free vision models passed the probe check."
        )

    logger.info("Active OpenRouter evaluation models: %s", working)
    return working


def discover_groq_models(
    client: GroqClient,
    max_models: int = 1,
) -> list[str]:
    """Discover up to max_models live vision-capable models on Groq."""
    try:
        available = set(client.list_models())
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to list Groq models (%s); using candidate list.", exc)
        available = set()

    ordered = (
        [m for m in GROQ_CANDIDATE_MODELS if m in available]
        if available
        else list(GROQ_CANDIDATE_MODELS)
    )
    if not ordered:
        ordered = sorted(available)

    probe_b64 = _encode_pil_jpeg_base64(Image.new("RGB", (32, 32), color=(255, 0, 0)))
    working: list[str] = []

    for candidate in ordered:
        if len(working) >= max_models:
            break
        try:
            resp = client.chat_completion(
                model=candidate,
                image_b64=probe_b64,
                question="What color is this image?",
            )
            if resp.status_code != 200:
                logger.info("Skipping Groq model %s (HTTP %s).", candidate, resp.status_code)
                continue
            content = (
                resp.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content")
            )
            if not content or not str(content).strip():
                logger.info("Skipping Groq model %s (empty content).", candidate)
                continue
            working.append(candidate)
        except Exception as exc:  # noqa: BLE001
            logger.info("Skipping Groq model %s after probe error: %s", candidate, exc)

    if not working:
        raise RuntimeError(
            "No vision-capable Groq models passed the probe check on GROQ_API_KEY."
        )

    logger.info("Active Groq evaluation models: %s", working)
    return working


def _ask_rest_client(
    client: OpenAICompatibleVisionClient,
    model: str,
    image: Image.Image,
    question: str,
    delay_seconds: float = 1.5,
    max_retries: int = 3,
) -> str:
    """Query Groq/OpenRouter multimodal chat completions with base64 image and retry/backoff."""
    image_b64 = _encode_image_for_rest_client(client, image)
    key_rotations_used = 0

    for attempt in range(max_retries + 1):
        _, key_idx = client.get_key()
        try:
            resp = client.chat_completion(
                model=model,
                image_b64=image_b64,
                question=question,
                system_prompt=SYSTEM_PROMPT,
                temperature=0.0,
            )
            if resp.status_code == 200:
                content = (
                    resp.json()
                    .get("choices", [{}])[0]
                    .get("message", {})
                    .get("content")
                )
                prediction = str(content or "").strip()
                if not prediction:
                    raise ValueError(f"Empty response content from {model}")
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
                return prediction

            if resp.status_code == 429 and client.size > 1:
                if key_rotations_used < client.size - 1 and attempt < max_retries:
                    _, next_idx, rotated = client.rotate(failed_index=key_idx)
                    if rotated:
                        key_rotations_used += 1
                        logger.warning(
                            "%s 429 for %s on key #%d; rotated to key #%d.",
                            client.provider_name,
                            model,
                            key_idx + 1,
                            next_idx + 1,
                        )
                        continue

            if resp.status_code == 429 and "free-models-per-day" in resp.text and client.size <= 1:
                logger.error("%s daily free-tier limit exhausted for %s.", client.provider_name, model)
                return "ERROR: 429 free-models-per-day"

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                backoff = _BACKOFF_SCHEDULE[min(attempt, len(_BACKOFF_SCHEDULE) - 1)]
                logger.warning(
                    "%s HTTP %s for %s (attempt %d/%d). Retrying in %.1fs...",
                    client.provider_name,
                    resp.status_code,
                    model,
                    attempt + 1,
                    max_retries,
                    backoff,
                )
                key_rotations_used = 0
                time.sleep(backoff)
                continue

            logger.error(
                "%s error for %s: HTTP %s %s",
                client.provider_name,
                model,
                resp.status_code,
                resp.text[:200],
            )
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return f"ERROR: {resp.status_code}"
        except Exception as exc:  # noqa: BLE001
            if attempt < max_retries:
                backoff = _BACKOFF_SCHEDULE[min(attempt, len(_BACKOFF_SCHEDULE) - 1)]
                logger.warning(
                    "%s request error for %s (attempt %d/%d): %s. Retrying in %.1fs...",
                    client.provider_name,
                    model,
                    attempt + 1,
                    max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
                continue
            logger.error("%s request failed for %s: %s", client.provider_name, model, exc)
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return f"ERROR: {exc}"

    return "ERROR: Max retries exceeded"


def ask_model(
    client: Any,
    model: str,
    image: Image.Image,
    question: str,
    delay_seconds: float = 1.5,
    max_retries: int = 3,
) -> str:
    """Send ONLY a PIL image and question text to Groq, OpenRouter, or Gemini."""
    if isinstance(client, OpenAICompatibleVisionClient):
        return _ask_rest_client(
            client=client,
            model=model,
            image=image,
            question=question,
            delay_seconds=delay_seconds,
            max_retries=max_retries,
        )

    config = types.GenerateContentConfig(
        temperature=0.0,
        system_instruction=SYSTEM_PROMPT,
    )

    key_rotations_used = 0
    pool_size = client.size if isinstance(client, GeminiClientPool) else 1

    for attempt in range(max_retries + 1):
        active_client, key_idx = _resolve_client(client)
        try:
            response = active_client.models.generate_content(
                model=model,
                contents=[image, question],
                config=config,
            )
            prediction = (response.text or "").strip()
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return prediction
        except errors.APIError as exc:
            if _is_429_error(exc) and isinstance(client, GeminiClientPool) and pool_size > 1:
                if key_rotations_used < pool_size - 1 and attempt < max_retries:
                    _, next_idx, rotated = client.rotate(failed_index=key_idx)
                    if rotated:
                        key_rotations_used += 1
                        logger.warning(
                            "429 RESOURCE_EXHAUSTED for %s on key #%s; rotated to key #%d.",
                            model,
                            (key_idx + 1) if key_idx is not None else "?",
                            next_idx + 1,
                        )
                        continue

            if _is_retryable_error(exc) and attempt < max_retries:
                backoff = _compute_backoff_seconds(exc, attempt, delay_seconds)
                logger.warning(
                    "Rate limit/transient error for %s (attempt %d/%d). Retrying in %.1fs...",
                    model,
                    attempt + 1,
                    max_retries,
                    backoff,
                )
                key_rotations_used = 0
                time.sleep(backoff)
                continue

            logger.error("Gemini API error for %s: %s", model, exc)
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return f"ERROR: {exc.code} {exc.status or exc.message}"
        except Exception as exc:  # noqa: BLE001
            if _is_retryable_error(exc) and attempt < max_retries:
                backoff = _compute_backoff_seconds(exc, attempt, delay_seconds)
                logger.warning(
                    "Transient error for %s (attempt %d/%d): %s. Retrying in %.1fs...",
                    model,
                    attempt + 1,
                    max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
                continue
            logger.error("Unexpected error querying %s: %s", model, exc)
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return f"ERROR: {exc}"

    return "ERROR: Max retries exceeded"


# Backwards-compatible alias
query_model = ask_model


_BATCH_SYSTEM_PROMPT = (
    "You are a strict visual question answering engine. "
    "Return ONLY a valid JSON object mapping each question ID to a single lowercase word or digit. "
    "Do NOT include markdown fences, commentary, or extra keys."
)


def parse_batch_json_response(raw_text: str) -> dict[str, str]:
    """Extract a {question_id: answer} mapping from a model's batched JSON reply."""
    text = str(raw_text or "").strip()
    if text.upper().startswith("ERROR:"):
        return {}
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


def ask_model_batch(
    client: Any,
    model: str,
    image: Image.Image,
    questions: Sequence[dict[str, Any]],
    delay_seconds: float = 1.5,
    max_retries: int = 3,
) -> dict[str, str]:
    """Evaluate all questions for one image in a single API call returning JSON."""
    question_map = {str(q["question_id"]): str(q["question"]) for q in questions}
    prompt_text = (
        "Answer every question about this image. Return ONLY a valid JSON object "
        "mapping each question_id to a single lowercase word or digit:\n"
        + json.dumps(question_map, ensure_ascii=False)
    )

    if isinstance(client, OpenAICompatibleVisionClient):
        image_b64 = _encode_image_for_rest_client(client, image)
        key_rotations_used = 0
        for attempt in range(max_retries + 1):
            _, key_idx = client.get_key()
            try:
                resp = client.chat_completion(
                    model=model,
                    image_b64=image_b64,
                    question=prompt_text,
                    system_prompt=_BATCH_SYSTEM_PROMPT,
                    temperature=0.0,
                )
                if resp.status_code == 200:
                    content = (
                        resp.json()
                        .get("choices", [{}])[0]
                        .get("message", {})
                        .get("content")
                    )
                    if delay_seconds > 0:
                        time.sleep(delay_seconds)
                    return parse_batch_json_response(str(content or ""))
                if resp.status_code == 429 and client.size > 1 and key_rotations_used < client.size - 1:
                    _, _, rotated = client.rotate(failed_index=key_idx)
                    if rotated:
                        key_rotations_used += 1
                        continue
                if resp.status_code == 429 and "free-models-per-day" in resp.text and client.size <= 1:
                    logger.error("%s daily free-tier limit exhausted for %s.", client.provider_name, model)
                    return {}
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    time.sleep(_BACKOFF_SCHEDULE[min(attempt, len(_BACKOFF_SCHEDULE) - 1)])
                    continue
                logger.error(
                    "%s batch error for %s: HTTP %s %s",
                    client.provider_name,
                    model,
                    resp.status_code,
                    resp.text[:200],
                )
                return {}
            except Exception as exc:  # noqa: BLE001
                if attempt < max_retries:
                    time.sleep(_BACKOFF_SCHEDULE[min(attempt, len(_BACKOFF_SCHEDULE) - 1)])
                    continue
                logger.error("%s batch error for %s: %s", client.provider_name, model, exc)
                return {}
        return {}

    # Gemini SDK fallback (also supports mocked client in offline tests)
    config = types.GenerateContentConfig(
        temperature=0.0,
        system_instruction=_BATCH_SYSTEM_PROMPT,
    )
    for attempt in range(max_retries + 1):
        active_client, _ = _resolve_client(client)
        try:
            response = active_client.models.generate_content(
                model=model,
                contents=[image, prompt_text],
                config=config,
            )
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return parse_batch_json_response(str(response.text or ""))
        except Exception as exc:  # noqa: BLE001
            if _is_retryable_error(exc) and attempt < max_retries:
                time.sleep(_compute_backoff_seconds(exc, attempt, delay_seconds))
                continue
            logger.error("Batch error for %s: %s", model, exc)
            return {}
    return {}
