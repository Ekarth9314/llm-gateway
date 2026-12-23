from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    cached_tokens: int = 0  # The part of prompt_tokens the provider bills at its cached rate.
    completion_tokens: int = 0
    estimated: bool = False

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def message_texts(messages: list[dict[str, Any]]) -> list[str]:
    """Return the text of each message, including the text parts of mixed content."""
    texts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts += [
                part["text"]
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
    return texts


def read_usage(usage: object) -> Usage | None:
    """Read an OpenAI ``usage`` object, or return None if there isn't one."""
    if not isinstance(usage, dict) or not isinstance(usage.get("prompt_tokens"), int):
        return None
    completion = usage.get("completion_tokens") or 0
    total = usage.get("total_tokens")
    if isinstance(total, int):
        # Gemini bills thinking tokens as output, but reports them only in the total.
        completion = max(completion, total - usage["prompt_tokens"])
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return Usage(
        prompt_tokens=usage["prompt_tokens"],
        cached_tokens=cached or 0,
        completion_tokens=completion,
    )


def estimate_usage(messages: list[dict[str, Any]], completion_characters: int) -> Usage:
    """Guess at four characters per token, for replies that ended before usage arrived."""
    prompt_characters = sum(len(text) for text in message_texts(messages))
    return Usage(
        prompt_tokens=-(-prompt_characters // 4),
        completion_tokens=-(-completion_characters // 4),
        estimated=True,
    )
