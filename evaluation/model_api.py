"""Gemini API client wrapper using the official google-genai SDK."""

from __future__ import annotations

import logging
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from PIL import Image

logger = logging.getLogger(__name__)

PRIMARY_MODEL = "gemini-4-hydrogen"
DEFAULT_MODELS: tuple[str, ...] = (PRIMARY_MODEL,)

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


def create_client(api_key: str | None = None) -> genai.Client:
    """Load GEMINI_API_KEY from .env and initialize a google-genai Client."""
    load_dotenv()
    resolved_key = (
        api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
    ).strip()
    if not resolved_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=your_key to the .env file."
        )
    return genai.Client(api_key=resolved_key)


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if an API error represents a rate limit or quota exhaustion."""
    if isinstance(exc, errors.APIError):
        status = str(exc.status or "").upper()
        if exc.code == 429 or "RESOURCE_EXHAUSTED" in status:
            return True
    message = str(exc).lower()
    return "429" in message or "rate limit" in message or "quota" in message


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


def _ping_model(client: genai.Client, model: str) -> bool:
    """Verify a model responds to a quick 1-token text ping without 404/API errors."""
    try:
        client.models.generate_content(
            model=model,
            contents="ok",
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=1,
            ),
        )
        return True
    except errors.APIError as exc:
        logger.info("Skipping unavailable model %s (%s %s)", model, exc.code, exc.status)
        return False
    except Exception as exc:  # noqa: BLE001
        logger.info("Skipping model %s after ping failure: %s", model, exc)
        return False


def discover_working_models(
    client: genai.Client,
    primary_model: str = PRIMARY_MODEL,
    max_additional: int = 2,
) -> list[str]:
    """Return primary_model plus up to max_additional valid Gemini models.

    Queries client.models.list(), filters out embedding/imagen/veo/tts/image-gen
    models, and checks each candidate with a 1-token text ping so models that
    return 404 NOT_FOUND (e.g. gemini-4-argon) are excluded automatically.
    """
    working: list[str] = [primary_model]
    if max_additional <= 0:
        return working

    try:
        listed = list(client.models.list())
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not list models (%s); using primary model only.", exc)
        return working

    candidates: list[str] = []
    for model_obj in listed:
        candidate = _is_candidate_gemini_model(model_obj, primary_model=primary_model)
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    # Prefer well-known fast Flash / newer Gemini variants first, preserving list order otherwise.
    preferred_first = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]
    ordered_candidates = [m for m in preferred_first if m in candidates] + [
        m for m in candidates if m not in preferred_first
    ]

    for candidate in ordered_candidates:
        if len(working) >= 1 + max_additional:
            break
        if _ping_model(client, candidate):
            working.append(candidate)

    logger.info("Active evaluation models: %s", working)
    return working


def ask_model(
    client: genai.Client,
    model: str,
    image: Image.Image,
    question: str,
    delay_seconds: float = 1.0,
    max_retries: int = 3,
) -> str:
    """Send ONLY a PIL image and question text to a Gemini model.

    Uses temperature=0.0 and a strict system prompt forcing a single lowercase
    word or digit output, sleeps between requests, and retries rate limits.
    """
    config = types.GenerateContentConfig(
        temperature=0.0,
        system_instruction=SYSTEM_PROMPT,
    )

    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[image, question],
                config=config,
            )
            prediction = (response.text or "").strip()
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return prediction
        except errors.APIError as exc:
            if _is_rate_limit_error(exc) and attempt < max_retries:
                backoff = max(delay_seconds, 1.0) * (2**attempt)
                logger.warning(
                    "Rate limit hit for %s (attempt %d/%d). Retrying in %.1fs...",
                    model,
                    attempt + 1,
                    max_retries,
                    backoff,
                )
                time.sleep(backoff)
                continue

            logger.error("Gemini API error for %s: %s", model, exc)
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return f"ERROR: {exc.code} {exc.status or exc.message}"
        except Exception as exc:  # noqa: BLE001
            logger.error("Unexpected error querying %s: %s", model, exc)
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return f"ERROR: {exc}"

    return "ERROR: Max retries exceeded"


# Backwards-compatible alias
query_model = ask_model
