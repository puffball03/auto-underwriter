"""Cost from token counts and ``config/pricing.yaml``: the source of truth for ``cost_usd``.

LiteLLM's own reported cost is kept alongside (``litellm_cost_usd``) for comparison only, because
a custom deployment name may not match LiteLLM's price map. Each call is priced on its own: a
long-context tier (Haiku 5.5 over 100K input tokens) depends on that request's prompt length.
"""

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

_PER_TOKEN = 1e-6  # prices are per million tokens


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LongContextPrice(_Strict):
    above_input_tokens: int = Field(gt=0)
    input_per_mtok: float = Field(ge=0.0)
    output_per_mtok: float = Field(ge=0.0)


class ModelPrice(_Strict):
    input_per_mtok: float = Field(ge=0.0)
    output_per_mtok: float = Field(ge=0.0)
    long_context: LongContextPrice | None = None

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        rates: ModelPrice | LongContextPrice = self
        if self.long_context is not None and tokens_in > self.long_context.above_input_tokens:
            rates = self.long_context
        return (tokens_in * rates.input_per_mtok + tokens_out * rates.output_per_mtok) * _PER_TOKEN


class PricingTable(_Strict):
    as_of: date
    source: str
    models: dict[str, ModelPrice]

    def price_for(self, model: str | None) -> ModelPrice | None:
        if model is None:
            return None
        return self.models.get(model) or self.models.get(model.rsplit("/", 1)[-1])

    def cost(self, model: str | None, *, tokens_in: int, tokens_out: int) -> float | None:
        """USD for one call; None when the model is not priced. A call with no tokens is free."""
        if tokens_in == 0 and tokens_out == 0:
            return 0.0  # e.g. a timeout: nothing was billed, and no model was reported
        price = self.price_for(model)
        return price.cost(tokens_in, tokens_out) if price else None


def load_pricing(path: Path) -> PricingTable:
    return PricingTable.model_validate(yaml.safe_load(path.read_text()))
