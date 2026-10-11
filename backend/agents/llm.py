"""
LLM Client — shared local model access for every agent
=======================================================
All model work (classification, OCR, visual field extraction, reasoning, chat)
runs on a local vision-language model served by Ollama — free, no API key,
works offline. One model replaces the CLIP / TrOCR / BLIP-2 / Mistral chain,
whose free HuggingFace endpoints were retired.

Setup:
  brew install ollama && ollama serve
  ollama pull qwen2.5vl:7b

Configuration (environment variables, all optional):
  OLLAMA_URL    — default http://localhost:11434
  OLLAMA_MODEL  — default qwen2.5vl:7b

Failures are raised as LLMError so the pipeline reports them instead of
silently returning empty results.
"""

import base64
import io
import json
import os
from typing import Optional

import httpx
from PIL import Image

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5vl:7b"

# Longest image edge sent to the model. Larger images cost much more time on a
# local GPU with little accuracy gain for receipts and documents.
MAX_IMAGE_EDGE = 1280

# Local generation is slow compared with hosted APIs; allow long requests.
REQUEST_TIMEOUT = httpx.Timeout(300.0, connect=5.0)


class LLMError(RuntimeError):
    """Raised when a model call fails or returns an unusable response."""


def base_url() -> str:
    return (os.environ.get("OLLAMA_URL") or DEFAULT_URL).rstrip("/")


def model_name() -> str:
    return os.environ.get("OLLAMA_MODEL") or DEFAULT_MODEL


def prepare_image(image_bytes: bytes) -> str:
    """
    Normalise any uploaded image (BMP, WEBP, huge photos, ...) into a
    downsized PNG and return it base64-encoded, as Ollama expects.
    """
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception as e:
        raise LLMError(f"Could not read image: {e}") from e

    if max(img.size) > MAX_IMAGE_EDGE:
        img.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE))
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def status() -> dict:
    """Report whether Ollama is reachable and the configured model is installed."""
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(f"{base_url()}/api/tags")
            resp.raise_for_status()
            installed = [m.get("name") for m in resp.json().get("models", [])]
    except Exception:
        return {"reachable": False, "model_installed": False}
    return {"reachable": True, "model_installed": model_name() in installed}


async def _chat(messages: list, schema: Optional[dict] = None, max_tokens: int = 2048) -> str:
    payload = {
        "model": model_name(),
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "num_predict": max_tokens},
    }
    if schema:
        payload["format"] = schema

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.post(f"{base_url()}/api/chat", json=payload)
    except httpx.ConnectError as e:
        raise LLMError(f"Ollama is not running at {base_url()} — start it with `ollama serve`") from e
    except httpx.TimeoutException as e:
        raise LLMError("Local model timed out — try a smaller image or a lighter OLLAMA_MODEL") from e

    if resp.status_code == 404:
        raise LLMError(f"Model '{model_name()}' is not installed — run `ollama pull {model_name()}`")
    if resp.status_code != 200:
        try:
            detail = resp.json().get("error", resp.text)
        except ValueError:
            detail = resp.text
        raise LLMError(f"Ollama error ({resp.status_code}): {detail}")

    data = resp.json()
    if data.get("done_reason") == "length":
        raise LLMError("Model response was cut off (output token limit reached)")
    return data.get("message", {}).get("content", "")


async def json_call(
    prompt: str,
    schema: dict,
    image_b64: Optional[str] = None,
    system: Optional[str] = None,
    max_tokens: int = 2048,
) -> dict:
    """Run one request whose response is constrained to `schema`; returns the parsed JSON."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    user = {"role": "user", "content": prompt}
    if image_b64:
        user["images"] = [image_b64]
    messages.append(user)

    text = await _chat(messages, schema=schema, max_tokens=max_tokens)
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"Model returned invalid JSON: {e}") from e


async def chat_call(system: str, messages: list, max_tokens: int = 1024) -> str:
    """Plain-text multi-turn chat completion."""
    return await _chat([{"role": "system", "content": system}, *messages], max_tokens=max_tokens)
