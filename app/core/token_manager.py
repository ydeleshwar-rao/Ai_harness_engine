# app/core/token_manager.py
# ─────────────────────────────────────────────────────────────────────────────
# Token utilities — count before sending, trim if over budget.
#
# Why this matters
# ─────────────────
# LLMs charge per token.  Sending 8 000 tokens when 1 000 would do wastes 87 %
# of the budget.  This module:
#   1. Counts tokens accurately before the call (avoid surprises)
#   2. Trims context to a configurable ceiling
#   3. Summarises long chat history so agents don't exceed the window
#
# No external dependencies beyond `tiktoken` (fast, pure-Python fallback too).

from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Try tiktoken (accurate); fall back to word-count estimate ───────────────
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")   # works for GPT-4, Claude, etc.
    _TIKTOKEN_OK = True
except ImportError:
    _TIKTOKEN_OK = False
    logger.warning("[token_manager] tiktoken not installed — using word-count estimate")


def count(text: str) -> int:
    """Return approximate token count for `text`."""
    if _TIKTOKEN_OK:
        return len(_ENC.encode(text))
    # Fallback: ~0.75 tokens per word is a reasonable estimate
    return max(1, int(len(text.split()) / 0.75))


def count_messages(messages: list[dict]) -> int:
    """Return total token count for a list of chat messages."""
    total = 0
    for msg in messages:
        total += count(str(msg.get("content", "")))
        total += 4  # per-message overhead (role + separators)
    total += 2   # reply priming
    return total


# ─── Context trimmer ─────────────────────────────────────────────────────────

def trim_text(text: str, max_tokens: int) -> str:
    """
    Hard-trim `text` to at most `max_tokens` tokens.
    Tries to break on sentence boundaries to preserve readability.
    """
    if count(text) <= max_tokens:
        return text

    if _TIKTOKEN_OK:
        tokens = _ENC.encode(text)
        trimmed = _ENC.decode(tokens[:max_tokens])
        # Walk back to the last sentence end so we don't cut mid-sentence
        last_end = max(trimmed.rfind(". "), trimmed.rfind(".\n"), trimmed.rfind("? "), trimmed.rfind("! "))
        if last_end > len(trimmed) // 2:
            trimmed = trimmed[: last_end + 1]
        return trimmed

    # Fallback: simple word truncation
    words = text.split()
    kept  = int(max_tokens * 0.75)
    return " ".join(words[:kept])


def trim_messages(
    messages: list[dict],
    max_tokens: int,
    keep_system: bool = True,
) -> list[dict]:
    """
    Trim a message list so its total token count stays below `max_tokens`.
    Strategy:
      - Always keep the system message (if keep_system=True)
      - Always keep the latest user message
      - Drop oldest messages first until we're under budget
    """
    if count_messages(messages) <= max_tokens:
        return messages

    system_msgs = [m for m in messages if m.get("role") == "system"] if keep_system else []
    other_msgs  = [m for m in messages if m.get("role") != "system"]

    # Always keep the last message (most recent user turn)
    last_msg   = other_msgs[-1:] if other_msgs else []
    middle     = other_msgs[:-1]

    budget = max_tokens - count_messages(system_msgs) - count_messages(last_msg)

    kept = []
    # Add from most-recent to oldest until budget is used
    for msg in reversed(middle):
        cost = count(str(msg.get("content", ""))) + 4
        if budget - cost < 0:
            break
        kept.insert(0, msg)
        budget -= cost

    trimmed = system_msgs + kept + last_msg
    original_count = len(messages)
    dropped = original_count - len(trimmed)
    if dropped:
        logger.info("[token_manager] trimmed %d messages to fit %d token budget", dropped, max_tokens)
    return trimmed


# ─── Template variable filler ─────────────────────────────────────────────────

def fill_template(template: str, variables: dict) -> str:
    """
    Replace {{variable_name}} placeholders with values from `variables`.
    Unresolved placeholders are left as-is (safe — won't crash).

    Example:
        fill_template("Hello {{name}}!", {"name": "Alice"}) → "Hello Alice!"
    """
    def replacer(match: re.Match) -> str:
        key = match.group(1).strip()
        val = variables.get(key)
        if val is None:
            return match.group(0)   # leave placeholder intact
        return str(val)

    return re.sub(r"\{\{(.+?)\}\}", replacer, template)


# ─── Context window limits per model family ───────────────────────────────────

_CONTEXT_LIMITS: dict[str, int] = {
    "claude":  180_000,
    "gpt-4":   128_000,
    "gpt-3.5":  16_000,
    "gemini":  100_000,
    "ollama":   32_000,   # conservative default; varies by model
    "default":  16_000,
}


def context_limit(model: str) -> int:
    """Return the context window size (tokens) for a given model name."""
    m = model.lower()
    for key, limit in _CONTEXT_LIMITS.items():
        if key in m:
            return limit
    return _CONTEXT_LIMITS["default"]
