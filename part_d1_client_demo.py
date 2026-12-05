"""Part D task 1 -- demonstrate the behaviour of llm_client.call_llm against the mock.

Run: python part_d1_client_demo.py
"""
import warnings

import mock_llm
from llm_client import STATS, LLMError, build_headers, call_llm, call_llm_full, reset_stats

HELLO = [{"role": "user", "content": "Hello"}]


def demo_errors():
    """(a) A missing Authorization header gives 401 and a wrong URL gives 404 -- no retry."""
    for label, kwargs in [("no Authorization header", {"headers": {"Content-Type": "application/json"}}),
                          ("wrong URL", {"url": "https://openrouter.ai/api/v1/wrong"})]:
        mock_llm.reset()
        try:
            call_llm_full(HELLO, **kwargs)
        except LLMError as e:
            print(f"(a) {label}: status {e.status_code} -> {e}")


def demo_length():
    """(b) max_tokens=3 cuts the reply and finish_reason is 'length'."""
    mock_llm.reset()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = call_llm_full(HELLO, max_tokens=3)
    print(f"(b) finish_reason={r['finish_reason']!r}, text={r['text']!r}, warning={str(w[0].message) if w else None}")


def demo_memory():
    """(c) The model has no memory: history must be sent in the same messages list."""
    mock_llm.reset()
    alone = call_llm([{"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    with_history = call_llm([{"role": "user", "content": "My name is Asha."},
                             {"role": "assistant", "content": "Nice to meet you, Asha."},
                             {"role": "user", "content": "What is my name?"}])
    print(f"(c) alone: {alone!r} | with history: {with_history!r}")


def demo_rate_limit():
    """(d) 30 calls after a reset: 3 rate-limited responses recovered, 33 posts in total."""
    mock_llm.reset()
    reset_stats()
    for _ in range(30):
        call_llm(HELLO)
    print(f"(d) 30 calls -> rate-limited responses recovered: {STATS['rate_limited_recovered']}, "
          f"posts: {STATS['posts']}, mock counter: {mock_llm._state['calls']}")


if __name__ == "__main__":
    print("headers example:", build_headers("<key from environment>"))
    demo_errors()
    demo_length()
    demo_memory()
    demo_rate_limit()
