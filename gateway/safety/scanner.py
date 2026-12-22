import re
from typing import Any, Literal

from gateway.core.errors import GatewayError
from gateway.usage.tokens import message_texts

PiiMode = Literal["off", "redact", "block"]

_PATTERNS = {
    "SECRET": re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----"
        r"|\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}"
        r"|AIza[0-9A-Za-z_-]{35})",
        re.DOTALL,
    ),
    "EMAIL": re.compile(r"\b[\w.+-]{1,64}@(?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24}\b"),
    "CARD": re.compile(r"(?<![\d.])\d(?:[ -]?\d){12,18}(?![\d.]?\d)"),
    "SSN": re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])"),
    "PHONE": re.compile(
        r"(?<![\w.])(?:\+\d{1,3}[ .-]?(?:\(?\d{2,5}\)?[ .-]?){2,4}\d{2,4}"
        r"|\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4})(?![\w-])"
    ),
}


class SafetyScanner:
    """Checks message text before it reaches the cache or a provider.

    Pattern matching catches common formats, not every way to write private data. Images,
    tool definitions, tool call arguments, and replies are not scanned.
    """

    def __init__(self, pii_mode: PiiMode, blocked_terms: list[str]) -> None:
        self._pii_mode = pii_mode
        self._blocked_terms = [term.casefold() for term in blocked_terms if term.strip()]

    def apply(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """Return the messages to send on, and how many values were redacted."""
        if self._blocked_terms:
            text = "\n".join(message_texts(messages)).casefold()
            if any(term in text for term in self._blocked_terms):
                raise _blocked("a blocked term")
        if self._pii_mode == "off":
            return messages, 0

        total = 0
        cleaned = []
        for message in messages:
            content, count = _redact_content(message.get("content"))
            total += count
            cleaned.append({**message, "content": content} if count else message)
        if total and self._pii_mode == "block":
            raise _blocked("private data")
        return cleaned, total


def _blocked(reason: str) -> GatewayError:
    return GatewayError(
        400,
        f"The request was blocked because it contains {reason}.",
        error_type="invalid_request_error",
        code="content_blocked",
        param="messages",
    )


def _redact_content(content: Any) -> tuple[Any, int]:
    if isinstance(content, str):
        return redact(content)
    if not isinstance(content, list):
        return content, 0
    total = 0
    parts = []
    for part in content:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            text, count = redact(part["text"])
            total += count
            part = {**part, "text": text}
        parts.append(part)
    return parts, total


def redact(text: str) -> tuple[str, int]:
    """Replace each private value with a label such as ``[EMAIL]``."""
    count = 0
    for label, pattern in _PATTERNS.items():

        def replace(match: re.Match[str], label: str = label) -> str:
            nonlocal count
            if label == "CARD" and not _passes_luhn(match.group()):
                return match.group()
            count += 1
            return f"[{label}]"

        text = pattern.sub(replace, text)
    return text, count


def _passes_luhn(number: str) -> bool:
    digits = [int(char) for char in reversed(number) if char.isdigit()]
    doubled = (d * 2 - 9 if d > 4 else d * 2 for d in digits[1::2])
    return (sum(digits[::2]) + sum(doubled)) % 10 == 0
