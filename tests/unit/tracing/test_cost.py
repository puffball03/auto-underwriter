"""Cost from traced token counts and ``config/pricing.yaml`` (the source of truth for cost).

The rule tests use a small inline table with round prices so every expected cost can be checked
by hand. The guard tests at the bottom pin the real pricing file to Anthropic's published
standard rates and to the models the router actually calls.
"""

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from underwriting.adapters.litellm_client import load_routes
from underwriting.tracing.cost import PricingTable, load_pricing

CONFIG = Path(__file__).parents[3] / "config"
PRICING = load_pricing(CONFIG / "pricing.yaml")
ROUTED_MODELS = [
    entry["litellm_params"]["model"]
    for entry in load_routes(CONFIG / "llm_routes.yaml")["model_list"]
]
ANTHROPIC_PRICING_URL = "https://platform.claude.com/docs/en/about-claude/pricing"

TABLE_DATA: dict[str, Any] = {
    "as_of": "2026-12-03",
    "source": "https://example.test/pricing",
    "models": {
        "small-model": {
            "input_per_mtok": 1.0,
            "output_per_mtok": 5.0,
            # Prompts over 1,000 input tokens pay the higher rates (like Haiku 5.5 over 100K).
            "long_context": {
                "above_input_tokens": 1_000,
                "input_per_mtok": 2.0,
                "output_per_mtok": 10.0,
            },
        },
        "big-model": {"input_per_mtok": 3.0, "output_per_mtok": 15.0},
    },
}
TABLE = PricingTable.model_validate(TABLE_DATA)
WITHOUT_AS_OF = {"source": TABLE_DATA["source"], "models": TABLE_DATA["models"]}


def _with_model(**price: object) -> dict[str, Any]:
    return {**TABLE_DATA, "models": {"odd-model": price}}


# ---------- cost ----------
def test_cost_charges_input_and_output_at_their_per_million_rates():
    assert TABLE.cost("big-model", tokens_in=1_000_000, tokens_out=1_000_000) == pytest.approx(18.0)


@pytest.mark.parametrize(
    ("tokens_in", "tokens_out", "expected"),
    [
        (410, 202, 410 * 3e-6 + 202 * 15e-6),
        (100, 20, 100 * 3e-6 + 20 * 15e-6),
        (2_487, 0, 2_487 * 3e-6),
        (0, 529, 529 * 15e-6),
    ],
    ids=["good-answer", "malformed-answer", "input-only", "output-only"],
)
def test_cost_of_known_token_counts(tokens_in: int, tokens_out: int, expected: float):
    assert TABLE.cost("big-model", tokens_in=tokens_in, tokens_out=tokens_out) == pytest.approx(
        expected
    )


def test_cost_of_zero_tokens_is_zero():
    assert TABLE.cost("big-model", tokens_in=0, tokens_out=0) == 0.0


def test_cost_ignores_the_litellm_provider_prefix():
    # The router is configured with azure_ai/<deployment>; Foundry reports the bare name.
    assert TABLE.cost("azure_ai/big-model", tokens_in=1_000_000, tokens_out=0) == pytest.approx(3.0)


def test_cost_at_the_long_context_threshold_uses_base_rates():
    assert TABLE.cost("small-model", tokens_in=1_000, tokens_out=1_000) == pytest.approx(
        1_000 * 1e-6 + 1_000 * 5e-6
    )


def test_cost_above_the_long_context_threshold_uses_long_context_rates():
    assert TABLE.cost("small-model", tokens_in=1_001, tokens_out=1_000) == pytest.approx(
        1_001 * 2e-6 + 1_000 * 10e-6
    )


def test_cost_of_an_unpriced_model_is_none():
    assert TABLE.cost("mystery-model", tokens_in=10, tokens_out=10) is None


def test_cost_without_a_model_is_none():
    assert TABLE.cost(None, tokens_in=10, tokens_out=10) is None


def test_cost_of_a_call_that_used_no_tokens_is_zero_even_without_a_model():
    # A timed-out call never reports a model, and is not billed.
    assert TABLE.cost(None, tokens_in=0, tokens_out=0) == 0.0


# ---------- validation ----------
def test_pricing_rejects_a_negative_price():
    with pytest.raises(ValidationError):
        PricingTable.model_validate(_with_model(input_per_mtok=-1.0, output_per_mtok=5.0))


def test_pricing_rejects_a_misspelled_field():
    with pytest.raises(ValidationError):
        PricingTable.model_validate(_with_model(input_per_mtk=1.0, output_per_mtok=5.0))


def test_pricing_requires_an_as_of_date():
    with pytest.raises(ValidationError):
        PricingTable.model_validate(WITHOUT_AS_OF)


# ---------- config/pricing.yaml ----------
def test_pricing_file_has_an_as_of_date():
    assert isinstance(PRICING.as_of, date)


def test_pricing_file_cites_anthropic_standard_pricing():
    assert PRICING.source == ANTHROPIC_PRICING_URL


@pytest.mark.parametrize("model", ROUTED_MODELS, ids=ROUTED_MODELS)
def test_pricing_file_prices_every_routed_model(model: str):
    assert PRICING.cost(model, tokens_in=1, tokens_out=1) is not None


@pytest.mark.parametrize(
    ("model", "tokens_in", "tokens_out", "expected"),
    [
        # 100,000 input tokens is the largest prompt still at Haiku's base rate.
        ("claude-haiku-5-5", 100_000, 0, 100_000 * 0.10e-6),
        ("claude-haiku-5-5", 0, 1_000_000, 0.50),
        ("claude-haiku-5-5", 200_000, 0, 200_000 * 0.50e-6),
        ("claude-haiku-5-5", 200_000, 1_000_000, 200_000 * 0.50e-6 + 2.50),
        ("claude-sonnet-5-5", 1_000_000, 0, 2.00),
        ("claude-sonnet-5-5", 0, 1_000_000, 10.00),
    ],
    ids=[
        "haiku-input",
        "haiku-output",
        "haiku-long-context-input",
        "haiku-long-context-output",
        "sonnet-input",
        "sonnet-output",
    ],
)
def test_pricing_file_matches_anthropic_standard_rates(
    model: str, tokens_in: int, tokens_out: int, expected: float
):
    assert PRICING.cost(model, tokens_in=tokens_in, tokens_out=tokens_out) == pytest.approx(
        expected
    )


def test_pricing_file_agrees_with_litellm_on_a_live_intake_call():
    # Live APP-0001 intake on 2026-12-03: 2,487 in / 529 out; LiteLLM reported $0.0005132.
    assert PRICING.cost("claude-haiku-5-5", tokens_in=2_487, tokens_out=529) == pytest.approx(
        0.0005132
    )
