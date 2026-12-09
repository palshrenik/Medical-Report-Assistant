import os
import re
import threading
import time

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

# Primary (Gemini) and fallback (Groq) providers/models for text generation
PRIMARY_PROVIDER = "gemini"
PRIMARY_MODEL = "gemini-3.8-flash"
GEMINI_SECONDARY_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")

FALLBACK_PROVIDER = "groq"
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b")
GROQ_SECONDARY_MODELS = ("openai/gpt-oss-20b", "qwen/qwen3.8-27b")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

PRIMARY_COOLDOWN_SECONDS = 300
RATE_LIMIT_COOLDOWN_SECONDS = 30
REQUEST_TIMEOUT_SECONDS = 15.0
OCR_TIMEOUT_SECONDS = 35.0
API_UNAVAILABLE_MESSAGE = (
    "Sorry, both AI models are currently unavailable. "
    "Please try again later."
)

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_groq_api_key_here",
}

_client = None
_client_api_key = None
_cooldown_lock = threading.Lock()
_primary_cooldown_until = 0.0
_model_cooldowns = {}


def _get_configured_api_key(env_name):
    """Return a trimmed API key from environment, or None if unset/placeholder."""
    value = os.getenv(env_name, "").strip()
    if value in _PLACEHOLDER_KEYS:
        return None
    return value


def _build_all_candidates(groq_model=None):
    """Build ordered list of all configured (provider, model) candidates."""
    target_groq_model = groq_model or os.getenv("GROQ_FALLBACK_MODEL", FALLBACK_MODEL)
    candidates = [
        (PRIMARY_PROVIDER, PRIMARY_MODEL),
        (PRIMARY_PROVIDER, GEMINI_SECONDARY_MODEL),
        (FALLBACK_PROVIDER, target_groq_model),
    ]
    for sec in GROQ_SECONDARY_MODELS:
        pair = (FALLBACK_PROVIDER, sec)
        if pair not in candidates:
            candidates.append(pair)
    return candidates


def _get_provider_order(groq_model=None):
    """Return (provider, model) pairs ordered so healthy models run before cooled-down ones."""
    candidates = _build_all_candidates(groq_model=groq_model)
    now = time.monotonic()

    with _cooldown_lock:
        # Keep compatibility with _primary_cooldown_until while tracking per-model cooldowns.
        if now < _primary_cooldown_until and (PRIMARY_PROVIDER, PRIMARY_MODEL) not in _model_cooldowns:
            _model_cooldowns[(PRIMARY_PROVIDER, PRIMARY_MODEL)] = _primary_cooldown_until

        ready = []
        cooled = []
        for pair in candidates:
            until = _model_cooldowns.get(pair, 0.0)
            if pair == (PRIMARY_PROVIDER, PRIMARY_MODEL):
                until = max(until, _primary_cooldown_until)
            if now < until:
                cooled.append((until, pair))
            else:
                ready.append(pair)

    cooled.sort(key=lambda item: item[0])
    return tuple(ready + [pair for _, pair in cooled])


def _get_model_order():
    """Return ordered model names for backwards compatibility."""
    return tuple(model for _, model in _get_provider_order())


def _record_model_failure(provider, model_name, cooldown_seconds=None):
    global _primary_cooldown_until
    duration = (
        cooldown_seconds
        if cooldown_seconds is not None
        else (PRIMARY_COOLDOWN_SECONDS if provider == PRIMARY_PROVIDER else RATE_LIMIT_COOLDOWN_SECONDS)
    )
    until = time.monotonic() + duration
    with _cooldown_lock:
        _model_cooldowns[(provider, model_name)] = until
        if provider == PRIMARY_PROVIDER and model_name == PRIMARY_MODEL:
            _primary_cooldown_until = until


def _record_primary_failure():
    _record_model_failure(PRIMARY_PROVIDER, PRIMARY_MODEL, PRIMARY_COOLDOWN_SECONDS)


def reset_primary_cooldown():
    """Reset provider/model cooldown state (useful for testing)."""
    global _primary_cooldown_until
    with _cooldown_lock:
        _primary_cooldown_until = 0.0
        _model_cooldowns.clear()


def get_gemini_client():
    """Return a lazily initialized Gemini client using GEMINI_API_KEY."""
    global _client, _client_api_key

    api_key = _get_configured_api_key("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment or .env file.")

    if _client is not None and _client_api_key == api_key:
        return _client

    _client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=int(REQUEST_TIMEOUT_SECONDS * 1000)),
    )
    _client_api_key = api_key
    return _client


def _post_groq_chat_completion(messages, model_name):
    """Call Groq's OpenAI-compatible chat completions endpoint and return text."""
    api_key = _get_configured_api_key("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment or .env file.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_name,
        "messages": messages,
    }

    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        response = client.post(GROQ_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

    choices = data.get("choices") or []
    if not choices:
        raise ValueError("Groq response contained no choices.")

    content = ((choices[0].get("message") or {}).get("content") or "").strip()
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
    if not content:
        raise ValueError("Groq returned an empty response.")
    return content


def generate_with_groq(prompt, model_name=None):
    """Generate a text response using Groq fallback."""
    target_model = model_name or os.getenv("GROQ_FALLBACK_MODEL", FALLBACK_MODEL)
    return _post_groq_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        model_name=target_model,
    )


def generate_with_model(prompt, model_name):
    """Generate a response using Gemini or Groq depending on the target model."""
    if model_name == PRIMARY_MODEL or model_name.startswith("gemini"):
        client = get_gemini_client()
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        text = (response.text or "").strip()
        if not text:
            raise ValueError(f"Gemini model ({model_name}) returned an empty response.")
        return text

    return generate_with_groq(prompt, model_name=model_name)


def _classify_gemini_cooldown(err_str):
    """Return 300s cooldown for daily quota/auth errors and 30s for transient spikes/timeouts."""
    lower = err_str.lower()
    if (
        "perday" in lower
        or "per day" in lower
        or "api_key_invalid" in lower
        or "api key not valid" in lower
        or "401" in lower
        or "403" in lower
    ):
        return PRIMARY_COOLDOWN_SECONDS
    return RATE_LIMIT_COOLDOWN_SECONDS


def generate_response(prompt):
    """Try primary Gemini model and fall back to Groq on failure or missing Gemini key."""
    providers_to_try = _get_provider_order()

    for index, (provider, model_name) in enumerate(providers_to_try):
        label = "primary" if index == 0 else "fallback"
        print(f"Trying {label} model ({provider}): {model_name}")

        try:
            if provider == PRIMARY_PROVIDER:
                return generate_with_model(prompt, model_name)
            return generate_with_groq(prompt, model_name=model_name)

        except Exception as error:
            print(f"{label.capitalize()} model ({provider}/{model_name}) failed: {error}")
            err_str = str(error)
            if provider == PRIMARY_PROVIDER:
                _record_model_failure(provider, model_name, _classify_gemini_cooldown(err_str))
            elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Too Many Requests" in err_str:
                _record_model_failure(provider, model_name, RATE_LIMIT_COOLDOWN_SECONDS)

    return API_UNAVAILABLE_MESSAGE


OCR_TRANSCRIPTION_PROMPT = """
Transcribe ALL visible text, section headings, numbers, units, and tables from this medical report page image verbatim.

Rules:
- Output ONLY the transcribed text, preserving headings and table rows cleanly.
- Do NOT explain, summarize, diagnose, or add commentary.
- Do NOT guess or invent unreadable text; write [illegible] if a word or number is unclear.
- If the page is blank or contains no readable text, output an empty response.
""".strip()


def extract_text_from_image_bytes(image_bytes, mime_type="image/png"):
    """
    Use Gemini multimodal vision to transcribe text from a rendered PDF page image.
    Returns transcribed string on success, or None if offline / unavailable so
    pdf_extractor can fall back directly to local Tesseract OCR.
    """
    if not image_bytes:
        return None

    try:
        client = get_gemini_client()
    except ValueError as config_error:
        print(f"Gemini Vision OCR unavailable (config): {config_error}")
        return None

    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type,
    )
    ocr_config = types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=int(OCR_TIMEOUT_SECONDS * 1000))
    )

    for gemini_model in (PRIMARY_MODEL, GEMINI_SECONDARY_MODEL):
        with _cooldown_lock:
            until = _model_cooldowns.get((PRIMARY_PROVIDER, gemini_model), 0.0)
            if gemini_model == PRIMARY_MODEL:
                until = max(until, _primary_cooldown_until)
            in_cooldown = time.monotonic() < until
        if in_cooldown:
            continue
        try:
            response = client.models.generate_content(
                model=gemini_model,
                contents=[OCR_TRANSCRIPTION_PROMPT, image_part],
                config=ocr_config,
            )
            return (response.text or "").strip()
        except Exception as error:
            print(f"Gemini Vision OCR failed on {gemini_model}: {error}")
            _record_model_failure(PRIMARY_PROVIDER, gemini_model, _classify_gemini_cooldown(str(error)))

    return None


if __name__ == "__main__":

    prompt = "Explain what an MRI scan is in simple language."

    print("Sending request to AI...\n")

    answer = generate_response(prompt)

    print("\n" + "=" * 50)
    print("AI RESPONSE")
    print("=" * 50)

    print(answer)
