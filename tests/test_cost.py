"""Cost maths, against examples worked by hand from the pricing page."""

from __future__ import annotations

from decimal import Decimal

import pytest

from agent_trace import cost
from agent_trace.cost import CLAUDE_PRICES, ModelPrice, PriceTable, Usage

table = PriceTable(CLAUDE_PRICES)


def usd(model: str, **counts: int) -> Decimal:
    priced = table.cost(model, Usage(**counts))
    assert priced is not None
    return priced.usd


def test_input_and_output_at_list_prices() -> None:
    # 1,000 in x $4 + 500 out x $20, per million.
    assert usd("claude-opus-5-5", input_tokens=1000, output_tokens=500) == Decimal("0.014")


def test_the_pricing_pages_worked_example_with_cache_reads() -> None:
    # Opus 5.5, 50,000 input of which 40,000 are cache reads at 0.05x, and 15,000 output:
    # 10,000 x $4 + 40,000 x $0.20 + 15,000 x $20 = $0.04 + $0.008 + $0.30.
    counts = {"input_tokens": 50_000, "cache_read_tokens": 40_000, "output_tokens": 15_000}
    got = usd("claude-opus-5-5", **counts)
    assert got == Decimal("0.348")


def test_cache_writes_split_by_duration() -> None:
    # Sonnet 5.5: 2,000 uncached x $2, 1,000 5-minute writes x $2.50, 1,000 1-hour writes x $4.
    got = usd(
        "claude-sonnet-5-5",
        input_tokens=4000,
        cache_write_tokens=2000,
        cache_write_5m_tokens=1000,
        cache_write_1h_tokens=1000,
    )
    assert got == Decimal("0.0105")


def test_cache_writes_of_unknown_duration_are_priced_as_5_minute_and_say_so() -> None:
    priced = table.cost("claude-sonnet-5-5", Usage(input_tokens=2000, cache_write_tokens=2000))
    assert priced is not None
    assert priced.usd == Decimal("0.005")
    assert priced.assumptions == ("cache writes of unknown duration priced as 5-minute writes",)


def test_cache_reads_have_each_models_multiplier() -> None:
    reads = {"input_tokens": 1_000_000, "cache_read_tokens": 1_000_000}
    assert usd("claude-fable-5-2", **reads) == Decimal("0.20")  # 0.025 x $8
    assert usd("claude-sonnet-5-5", **reads) == Decimal("0.10")  # 0.05 x $2
    assert usd("claude-sonnet-4-6", **reads) == Decimal("0.30")  # 0.1 x $3


def test_haiku_5_5_pays_its_higher_prices_over_100000_input_tokens() -> None:
    at_limit = usd("claude-haiku-5-5", input_tokens=100_000, output_tokens=1000)
    assert at_limit == Decimal("0.0105")  # 100,000 x $0.10 + 1,000 x $0.50
    over = usd("claude-haiku-5-5", input_tokens=100_001, output_tokens=1000)
    assert over == Decimal("0.0525005")  # 100,001 x $0.50 + 1,000 x $2.50


def test_cache_tokens_count_towards_haikus_threshold() -> None:
    # 1,000 uncached + 100,000 cache reads is over the threshold, so the read is $0.05 a million.
    got = usd("claude-haiku-5-5", input_tokens=101_000, cache_read_tokens=100_000)
    assert got == Decimal("0.0055")  # 1,000 x $0.50 + 100,000 x $0.05


def test_a_dated_model_id_is_priced_as_the_model() -> None:
    priced = table.cost("claude-opus-5-5-20261101", Usage(input_tokens=1_000_000))
    assert priced is not None
    assert priced.priced_as == "claude-opus-5-5"
    assert priced.usd == Decimal("4")


@pytest.mark.parametrize(
    "model", ["gpt-9", "anthropic.claude-opus-5-5", "claude-opus-5-5-fast", "claude", ""]
)
def test_an_unknown_model_has_no_price(model: str) -> None:
    assert table.cost(model, Usage(input_tokens=10, output_tokens=10)) is None
    assert table.cost(None, Usage(input_tokens=10)) is None


def test_a_model_is_not_priced_as_a_longer_or_shorter_name() -> None:
    assert usd("claude-opus-5", input_tokens=1_000_000) == Decimal("5")
    assert usd("claude-opus-5-5", input_tokens=1_000_000) == Decimal("4")


def test_prices_for_other_models_can_be_added() -> None:
    sim = ModelPrice(input=Decimal("15"), output=Decimal("75"))
    merged = table.merged({"sim-frontier": sim})
    priced = merged.cost("sim-frontier", Usage(input_tokens=100, output_tokens=10))
    assert priced is not None and priced.usd == Decimal("0.00225")
    assert "claude-opus-5-5" in merged


def test_a_model_without_cache_prices_prices_cache_reads_as_input_and_says_so() -> None:
    merged = table.merged({"local": ModelPrice(input=Decimal("1"), output=Decimal("2"))})
    priced = merged.cost("local", Usage(input_tokens=2000, cache_read_tokens=1000))
    assert priced is not None
    assert priced.usd == Decimal("0.002")
    assert priced.assumptions == ("no cache-read price; priced as input",)


def test_usage_adds_up() -> None:
    total = Usage(input_tokens=10, output_tokens=1, cache_write_5m_tokens=2) + Usage(
        input_tokens=5, output_tokens=2
    )
    assert total == Usage(input_tokens=15, output_tokens=3, cache_write_5m_tokens=2)


def test_the_global_table_takes_extra_prices_and_resets() -> None:
    try:
        cost.set_prices({"sim": ModelPrice(input=Decimal("1"), output=Decimal("1"))})
        assert cost.cost_of("sim", Usage(input_tokens=1_000_000)) is not None
    finally:
        cost.set_prices(None)
    assert cost.cost_of("sim", Usage(input_tokens=1)) is None


def test_every_price_has_input_output_and_cache_prices() -> None:
    assert len(CLAUDE_PRICES) == 15
    for name, price in CLAUDE_PRICES.items():
        assert name.startswith("claude-")
        assert price.cache_read is not None and price.cache_read < price.input
        assert price.cache_write_5m == price.input * Decimal("1.25")
        assert price.cache_write_1h == price.input * 2
