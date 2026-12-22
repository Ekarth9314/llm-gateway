import json
from pathlib import Path

from pydantic import BaseModel, Field

from gateway.usage.tokens import Usage

PRICES_FILE = Path(__file__).with_name("prices.json")


class Rate(BaseModel):
    """USD per million tokens."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached_input: float | None = Field(default=None, ge=0)


class LongContextRate(Rate):
    above_tokens: int


class ModelPrice(Rate):
    long_context: LongContextRate | None = None


FREE = ModelPrice(input=0, output=0)


class PriceBook:
    """Looks up prices by ``provider/model``."""

    def __init__(self, overrides: dict[str, ModelPrice]) -> None:
        models = json.loads(PRICES_FILE.read_text(encoding="utf-8"))["models"]
        self._prices = {name: ModelPrice.model_validate(price) for name, price in models.items()}
        self._prices |= overrides

    def find(self, model: str) -> ModelPrice | None:
        # Ollama models run on your own hardware.
        return self._prices.get(model) or (FREE if model.startswith("ollama/") else None)

    def cost(self, model: str, usage: Usage) -> float | None:
        """Return the cost in USD, or None if the model has no known price."""
        price = self.find(model)
        if price is None:
            return None
        rate: Rate = price
        if price.long_context and usage.prompt_tokens > price.long_context.above_tokens:
            rate = price.long_context
        cached_rate = rate.input if rate.cached_input is None else rate.cached_input
        return (
            (usage.prompt_tokens - usage.cached_tokens) * rate.input
            + usage.cached_tokens * cached_rate
            + usage.completion_tokens * rate.output
        ) / 1_000_000
