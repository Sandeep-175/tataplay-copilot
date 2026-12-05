"""A small, reliable client for an OpenRouter-style chat-completion API.

By default every call goes to the offline mock (mock_llm.post). Set the environment variable
LLM_MODE=live to send the same request to the real endpoint with requests.post; the key is then
read from OPENROUTER_API_KEY (keep it in a .env file, which is git-ignored). No key is ever
written in this code.
"""
import os
import time
import warnings

import mock_llm

MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
BASE_DELAY = 0.05
MAX_RETRIES = 3

# Counters a caller can read (and reset) to report what happened
STATS = {"posts": 0, "rate_limited_recovered": 0, "length_truncations": 0}


class LLMError(RuntimeError):
    """Raised for a non-retryable HTTP status (400, 401, 404, ...) or when retries run out."""

    def __init__(self, status_code, message):
        """Keep the HTTP status code so callers can inspect it."""
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


def reset_stats():
    """Set every counter in STATS back to zero."""
    for k in STATS:
        STATS[k] = 0


def _mode():
    """Return 'live' when LLM_MODE=live is set, otherwise 'mock'."""
    return "live" if os.environ.get("LLM_MODE", "mock").lower() == "live" else "mock"


def _api_key():
    """Read the API key from the environment (live mode) or use a placeholder (mock mode)."""
    if _mode() == "live":
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise LLMError(401, "LLM_MODE=live but OPENROUTER_API_KEY is not set")
        return key
    return "mock-key"


def _post(url, headers, payload):
    """Send one request with the transport that matches the current mode."""
    STATS["posts"] += 1
    if _mode() == "live":
        import requests  # only needed for the optional live mode
        return requests.post(url, headers=headers, json=payload, timeout=60)
    return mock_llm.post(url, headers=headers, json=payload)


def build_headers(api_key):
    """Authorization and Content-Type headers for a chat-completion request."""
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def build_payload(messages, temperature=0.0, max_tokens=300, model=None):
    """The JSON body: model, messages, temperature and max_tokens."""
    return {"model": model or os.environ.get("LLM_MODEL", MODEL), "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens}


def call_llm_full(messages, temperature=0.0, max_tokens=300, url=None, headers=None):
    """Call the chat API and return {'text', 'finish_reason', 'usage'}.

    Retries only on 429 (at most 3 retries, waiting BASE_DELAY * 2**n before retry n).
    Raises LLMError at once, without retrying, for 400, 401, 404 or any other non-200 status.
    `url` and `headers` can be overridden (used to demonstrate the 401 / 404 behaviour).
    """
    if url is None:
        url = LIVE_URL if _mode() == "live" else mock_llm.URL
    if headers is None:
        headers = build_headers(_api_key())
    payload = build_payload(messages, temperature, max_tokens)
    for attempt in range(MAX_RETRIES + 1):
        resp = _post(url, headers, payload)
        if resp.status_code == 200:
            if attempt > 0:
                STATS["rate_limited_recovered"] += 1
            body = resp.json()
            choice = body["choices"][0]
            finish = choice.get("finish_reason")
            if finish == "length":
                STATS["length_truncations"] += 1
                warnings.warn(f"reply was cut off at max_tokens={max_tokens} (finish_reason='length')")
            return {"text": choice["message"]["content"], "finish_reason": finish, "usage": body.get("usage")}
        if resp.status_code == 429 and attempt < MAX_RETRIES:
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        try:
            msg = resp.json().get("error", {}).get("message", "")
        except Exception:  # a real server may not send JSON
            msg = getattr(resp, "text", "")
        raise LLMError(resp.status_code, msg or "request failed")
    raise LLMError(429, "still rate limited after retries")


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return only the reply text of a chat call (see call_llm_full for the behaviour)."""
    return call_llm_full(messages, temperature, max_tokens)["text"]


def lc_to_dicts(prompt_value_or_messages):
    """Turn a LangChain prompt value or message list into [{'role', 'content'}] dicts."""
    msgs = prompt_value_or_messages
    if hasattr(msgs, "to_messages"):
        msgs = msgs.to_messages()
    role = {"system": "system", "human": "user", "ai": "assistant"}
    out = []
    for m in msgs:
        if isinstance(m, dict):
            out.append(m)
        else:
            out.append({"role": role[m.type], "content": m.content})
    return out


def chat_step(prompt_value):
    """The plain function placed between a prompt and a parser: prompt value in, reply text out."""
    return call_llm(lc_to_dicts(prompt_value))
