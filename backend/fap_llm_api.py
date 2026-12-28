"""OpenAI-compatible prompt requests. No model downloads or local ML dependencies."""
from __future__ import annotations

import base64
import io
import json
import http.client
import re
import socket
import time
import threading
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit


PROVIDERS = ("LM Studio", "Unsloth", "Other")
DEFAULT_URLS = {"LM Studio": "http://127.0.0.1:1234/v1", "Unsloth": "http://127.0.0.1:8888/v1"}
_ALIAS_LOCK = threading.Lock()
_UNSLOTH_ALIASES = {}
NON_CHAT_TASKS = {"text-to-image", "image-to-image", "text-to-video", "image-to-video",
                  "automatic-speech-recognition", "text-to-speech", "audio-to-audio",
                  "feature-extraction", "embedding", "embeddings", "diffusion"}


@dataclass(frozen=True)
class Connection:
    provider: str
    base_url: str
    api_key: str = field(default="", repr=False)

    @property
    def identity(self):
        return self.provider + "|" + self.base_url


def connection(provider, base_url="", api_key=""):
    if provider not in PROVIDERS:
        raise ValueError("Choose a supported server in Forge Settings → LLM Promt.")
    url = str(base_url or "").strip() or DEFAULT_URLS.get(provider, "")
    if not url:
        raise ValueError("Enter the API address in Forge Settings → LLM Promt.")
    parts = urlsplit(url)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username
            or parts.password or parts.query or parts.fragment):
        raise ValueError("API address must be an HTTP(S) base URL, without credentials or query parameters.")
    # Validate malformed ports before passing the URL to the HTTP client.
    _ = parts.port
    path = parts.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    return Connection(provider, urlunsplit((parts.scheme, parts.netloc, path, "", "")),
                      str(api_key or "").strip())


class RequestTimeout(RuntimeError):
    """Distinguish a network wait from authentication or HTTP errors."""


def _request(conn, method, endpoint, payload=None, *, read_timeout=None, native=False):
    headers = {"Accept": "application/json"}
    if conn.api_key:
        headers["Authorization"] = "Bearer " + conn.api_key
    if payload is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
    parts = urlsplit(conn.base_url)
    path = (parts.path.removesuffix("/v1") if native else parts.path) + endpoint
    url = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
    wait = read_timeout if read_timeout is not None else (600 if payload is not None else 15)
    tick = time.monotonic()
    stage = "connect"
    print(f"[LLM Promt] {method} {url} (response timeout {wait:g}s)", flush=True)
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    client = cls(parts.hostname, port=parts.port, timeout=5)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    try:
        # Direct HTTP(S) to the explicitly configured host. No proxy or redirect,
        # and HTTPS uses the standard verified TLS context.
        client.connect()
        client.sock.settimeout(wait)
        stage = "send request"
        client.request(method, path, body=body, headers=headers)
        stage = "wait for response headers"
        response = client.getresponse()
        stage = "read response body"
        raw = response.read(16 * 1024 * 1024 + 1)
        print(f"[LLM Promt] HTTP {response.status} {path} in {time.monotonic()-tick:.1f}s", flush=True)
        if len(raw) > 16 * 1024 * 1024:
            raise RuntimeError("The server response exceeded 16 MiB.")
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError):
            raise RuntimeError(f"{conn.provider} returned invalid JSON (HTTP {response.status}).") from None
        if not isinstance(data, dict):
            raise RuntimeError(f"{conn.provider} returned an unexpected response.")
        error = data.get("error") or data.get("_deferred_error")
        if not 200 <= response.status < 300 or error:
            message = error or data.get("detail") or response.reason
            if isinstance(message, dict):
                message = message.get("message") or message.get("detail") or "Request rejected"
            message = str(message)[:600]
            if conn.api_key:
                message = message.replace(conn.api_key, "[redacted]")
            raise RuntimeError(f"{conn.provider} HTTP {response.status}: {message}")
        return data
    except (TimeoutError, socket.timeout):
        raise RequestTimeout(f"{conn.provider}: {method} {url} timed out during {stage} after {time.monotonic()-tick:.1f}s.") from None
    except (OSError, http.client.HTTPException):
        raise RuntimeError(f"{conn.provider}: {method} {url} failed during {stage}. Check the server and address.") from None
    finally:
        client.close()


def _model_ids(data):
    items = data.get("data")
    if not isinstance(items, list):
        raise RuntimeError("The server did not return an OpenAI-compatible model list.")
    return sorted({item["id"].strip()
                   for item in items if isinstance(item, dict)
                   and isinstance(item.get("id"), str) and item["id"].strip()
                   and str(item.get("task", "")).lower() not in NON_CHAT_TASKS
                   and str(item.get("type", "")).lower() not in NON_CHAT_TASKS},
                  key=str.casefold)


def list_models(conn, *, timeout=None):
    if timeout is None:
        timeout = 90 if conn.provider == "Unsloth" else 15
    data = _request(conn, "GET", "/models", read_timeout=timeout)
    models = _model_ids(data)
    if conn.provider == "Unsloth":
        # Public aliases aren't necessarily the identifiers the native unload
        # route recognizes. Scope the names to this exact server and credential.
        aliases = {row["id"]: row["alias_for"] for row in data["data"]
                   if isinstance(row, dict) and isinstance(row.get("id"), str)
                   and isinstance(row.get("alias_for"), str) and row["alias_for"].strip()}
        key = (conn.identity, hash(conn.api_key))
        with _ALIAS_LOCK:
            if key not in _UNSLOTH_ALIASES and len(_UNSLOTH_ALIASES) >= 16:
                _UNSLOTH_ALIASES.pop(next(iter(_UNSLOTH_ALIASES)))
            _UNSLOTH_ALIASES[key] = aliases
    return models


def discover_models(conn, *, full_timeout=None):
    """Return (ids, source), falling back only for Unsloth catalog timeouts/empty lists.

    Its native endpoint avoids walking the local model catalog, see
    studio/backend/routes/inference.py: loaded_inference_models.
    """
    full_error = None
    try:
        models = list_models(conn, timeout=full_timeout)
        if models or conn.provider != "Unsloth":
            return models, "catalog"
    except RequestTimeout as exc:
        if conn.provider != "Unsloth":
            raise
        full_error = exc
        print(f"[LLM Promt] {exc} Trying loaded Unsloth chat models.", flush=True)
    try:
        models = _model_ids(_request(conn, "GET", "/api/inference/loaded-models",
                                     read_timeout=15, native=True))
        return models, "loaded"
    except RuntimeError as exc:
        if full_error:
            raise RuntimeError(f"{full_error} Loaded-model fallback: {exc}") from None
        raise RuntimeError(f"Empty catalog; loaded-model fallback: {exc}") from None


def unload_model(conn, model):
    """Ask Unsloth to unload just the selected chat model, never cancel active chats."""
    if conn.provider != "Unsloth":
        raise ValueError("Manual unload is supported only for Unsloth.")
    target = str(model or "").strip()
    if not target:
        raise ValueError("Choose a model to unload.")
    with _ALIAS_LOCK:
        target = _UNSLOTH_ALIASES.get((conn.identity, hash(conn.api_key)), {}).get(target, target)
    data = _request(conn, "POST", "/api/inference/unload",
                    {"model_path": target, "force_cancel_active": False},
                    read_timeout=60, native=True)
    if data.get("status") != "unloaded":
        raise RuntimeError("Unsloth did not confirm the unload request.")
    return target


def _image_url(image):
    from PIL import ImageOps
    image = ImageOps.exif_transpose(image).convert("RGB")
    # Keep full useful visual detail while limiting oversized HTTP payloads.
    image.thumbnail((2048, 2048))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=94)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def generate(conn, model, prompt, system_prompt, image, max_tokens, temperature, top_k, top_p, thinking):
    if not str(model or "").strip():
        raise ValueError("Refresh the model list and select a model first.")
    if not str(prompt or "").strip():
        raise ValueError("Enter a prompt or upload a reference image.")
    messages = []
    if (system_prompt or "").strip():
        messages.append({"role": "system", "content": system_prompt})
    content = prompt if image is None else [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": _image_url(image)}}]
    messages.append({"role": "user", "content": content})
    payload = {"model": model, "messages": messages, "stream": False,
               "max_tokens": int(max_tokens), "temperature": float(temperature),
               "top_p": float(top_p)}
    # Nonstandard controls are sent only to known providers. Other servers get
    # the standard API fields. Unsloth exposes enable_thinking; LM Studio
    # exposes reasoning_effort on compatible reasoning models, not universally.
    if conn.provider in ("LM Studio", "Unsloth"):
        payload["top_k"] = int(top_k)
    if conn.provider == "Unsloth":
        payload["enable_thinking"] = bool(thinking)
        # Even with an unload-capable key, prompt generation needs no server tools.
        payload["enable_tools"] = False
    elif conn.provider == "LM Studio" and thinking:
        payload["reasoning_effort"] = "medium"
    data = _request(conn, "POST", "/chat/completions", payload)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError("The server returned no generated choices.")
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        raise RuntimeError("The server returned an invalid generated message.")
    answer = message.get("content")
    if isinstance(answer, list):
        answer = "\n".join(part["text"] for part in answer if isinstance(part, dict)
                           and isinstance(part.get("text"), str))
    if not isinstance(answer, str):
        answer = ""
    # Only use final answer, never separate reasoning_content.
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL | re.IGNORECASE).strip()
    if not answer or answer.lower().startswith("<think>"):
        raise RuntimeError("The server returned no final text. Increase Max tokens or adjust Thinking in the server/model.")
    return answer
