import hashlib
import re

# Complete <think>...</think> blocks, plus an unclosed trailing <think>...
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = "<think>"


def generate_user_id(first_name: str, last_name: str, pin: str = "") -> str:
    """Stable user ID from the name, optionally separated by a secret PIN.

    Without a PIN the ID is the same as in v1, so existing memories still work.
    The PIN is a light separation between people with the same name, it is NOT
    real authentication.
    """
    base = re.sub(r"\W+", "", f"{first_name}{last_name}".lower()) or "default_user"
    pin = (pin or "").strip()
    if pin:
        digest = hashlib.sha256(f"{base}:{pin}".encode()).hexdigest()[:10]
        return f"{base}_{digest}"
    return base


def strip_think(text) -> str:
    """Remove Qwen3 <think> reasoning blocks from model output."""
    return _THINK_RE.sub("", text or "").strip()


def visible_text(raw: str) -> str:
    """Text safe to show while streaming: hides <think> blocks and a half-typed '<thi'."""
    text = _THINK_RE.sub("", raw or "")
    lowered = text.lower()
    for i in range(len(_THINK_OPEN) - 1, 0, -1):
        if lowered.endswith(_THINK_OPEN[:i]):
            text = text[:-i]
            break
    return text.lstrip()
