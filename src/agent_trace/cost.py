"""Tokens to dollars, so every model call carries what it cost.

The table holds Claude's prices on the Claude API, in US dollars per million tokens, copied on
3 December 2026 from https://platform.claude.com/docs/en/about-claude/pricing. The model ids, and
the input and output prices, match the model table in Anthropic's ``claude-api`` skill (cached
3 November 2026); cache prices and Claude Haiku 5.5's long-prompt prices come from the pricing page.

What is priced, and how:

- input not from the cache × the input price, cache reads × the cache-read price, 5-minute and
  1-hour cache writes × their prices, output × the output price;
- cache writes whose duration isn't known are priced as 5-minute writes, and the result says so;
- Claude Haiku 5.5 prompts over 100,000 input tokens (cache included) pay its higher prices for
  every token of that request;
- a model id with a date suffix (``-20261101``) is priced as the model without it. Any other unknown
  model has **no** price, never a guess.

What isn't: the Batch API's 50% discount, fast mode, the 1.1x for US-only inference, and server
tools such as web search ($10 per 1,000 searches). Claude on Amazon Bedrock and Vertex AI is billed
by those platforms at their own prices, so their ids (``anthropic.claude-…``) are not in the table.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

PRICES_AS_OF = "2026-12-03"
PRICES_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
MILLION = Decimal(1_000_000)


class Usage(BaseModel):
    """Token counts for one model call, in the conventions' sense.

    ``input_tokens`` is the **total** input, cache reads and writes included (Anthropic's own
    ``usage.input_tokens`` excludes them; ``extract.py`` adds them up).
    """

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    #: The split of cache writes by duration, when the provider reports it.
    cache_write_5m_tokens: int | None = Field(default=None, ge=0)
    cache_write_1h_tokens: int | None = Field(default=None, ge=0)
    reasoning_output_tokens: int | None = Field(default=None, ge=0)

    def __add__(self, other: Usage) -> Usage:
        def both(a: int | None, b: int | None) -> int | None:
            return None if a is None and b is None else (a or 0) + (b or 0)

        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cache_write_5m_tokens=both(self.cache_write_5m_tokens, other.cache_write_5m_tokens),
            cache_write_1h_tokens=both(self.cache_write_1h_tokens, other.cache_write_1h_tokens),
            reasoning_output_tokens=both(
                self.reasoning_output_tokens, other.reasoning_output_tokens
            ),
        )


class Rates(BaseModel):
    """USD per million tokens. Cache prices may be left out for models that don't cache."""

    model_config = ConfigDict(frozen=True)

    input: Decimal
    output: Decimal
    cache_read: Decimal | None = None
    cache_write_5m: Decimal | None = None
    cache_write_1h: Decimal | None = None


class ModelPrice(Rates):
    #: Higher rates for a request whose total input is over ``long_context_above`` tokens.
    long_context_above: int | None = None
    long_context: Rates | None = None

    def rates_for(self, input_tokens: int) -> Rates:
        if (
            self.long_context is not None
            and self.long_context_above is not None
            and input_tokens > self.long_context_above
        ):
            return self.long_context
        return self


class Cost(BaseModel):
    model_config = ConfigDict(frozen=True)

    usd: Decimal
    #: The table entry that priced it, such as ``claude-opus-5-5`` for a dated id.
    priced_as: str
    #: Anything the figure rests on that the usage didn't say.
    assumptions: tuple[str, ...] = ()


def _rates(i: str, w5: str, w1: str, r: str, o: str) -> Rates:
    return Rates(
        input=Decimal(i),
        cache_write_5m=Decimal(w5),
        cache_write_1h=Decimal(w1),
        cache_read=Decimal(r),
        output=Decimal(o),
    )


def _price(
    i: str, w5: str, w1: str, r: str, o: str, *, above: int | None = None, then: Rates | None = None
) -> ModelPrice:
    base = _rates(i, w5, w1, r, o)
    return ModelPrice(**base.model_dump(), long_context_above=above, long_context=then)


#: input, 5-minute cache write, 1-hour cache write, cache read, output; USD per million tokens.
CLAUDE_PRICES: dict[str, ModelPrice] = {
    "claude-fable-5-2": _price("8", "10", "16", "0.20", "40"),
    "claude-mythos-5-2": _price("8", "10", "16", "0.20", "40"),
    "claude-fable-5-1": _price("10", "12.50", "20", "0.25", "50"),
    "claude-mythos-5-1": _price("10", "12.50", "20", "0.25", "50"),
    "claude-fable-5": _price("10", "12.50", "20", "1", "50"),
    "claude-opus-5-5": _price("4", "5", "8", "0.20", "20"),
    "claude-opus-5": _price("5", "6.25", "10", "0.50", "25"),
    "claude-opus-4-8": _price("5", "6.25", "10", "0.50", "25"),
    "claude-opus-4-7": _price("5", "6.25", "10", "0.50", "25"),
    "claude-opus-4-6": _price("5", "6.25", "10", "0.50", "25"),
    "claude-sonnet-5-5": _price("2", "2.50", "4", "0.10", "10"),
    "claude-sonnet-5": _price("2", "2.50", "4", "0.20", "10"),
    "claude-sonnet-4-6": _price("3", "3.75", "6", "0.30", "15"),
    "claude-haiku-5-5": _price(
        "0.10",
        "0.125",
        "0.20",
        "0.01",
        "0.50",
        above=100_000,
        then=_rates("0.50", "0.625", "1", "0.05", "2.50"),
    ),
    "claude-haiku-4-5": _price("1", "1.25", "2", "0.10", "5"),
}

_DATE_SUFFIX = re.compile(r"[-@]\d{8}$")


class PriceTable:
    def __init__(self, prices: Mapping[str, ModelPrice]) -> None:
        self._prices = dict(prices)

    def __contains__(self, model: object) -> bool:
        return isinstance(model, str) and self.lookup(model) is not None

    def items(self) -> list[tuple[str, ModelPrice]]:
        return list(self._prices.items())

    def merged(self, extra: Mapping[str, ModelPrice]) -> PriceTable:
        """This table with ``extra`` added; an entry in ``extra`` wins."""
        return PriceTable({**self._prices, **extra})

    def lookup(self, model: str) -> tuple[str, ModelPrice] | None:
        if model in self._prices:
            return model, self._prices[model]
        undated = _DATE_SUFFIX.sub("", model)
        if undated != model and undated in self._prices:
            return undated, self._prices[undated]
        return None

    def cost(self, model: str | None, usage: Usage) -> Cost | None:
        """What a call cost, or ``None`` when the model has no price here."""
        found = self.lookup(model) if model else None
        if found is None:
            return None
        name, price = found
        rates = price.rates_for(usage.input_tokens)
        assumptions: list[str] = []

        uncached = usage.input_tokens - usage.cache_read_tokens - usage.cache_write_tokens
        if uncached < 0:
            assumptions.append("input_tokens was less than the cache tokens; counted as 0")
            uncached = 0

        write_5m, write_1h = usage.cache_write_5m_tokens, usage.cache_write_1h_tokens
        if usage.cache_write_tokens and (write_5m is None and write_1h is None):
            write_5m, write_1h = usage.cache_write_tokens, 0
            assumptions.append("cache writes of unknown duration priced as 5-minute writes")
        write_5m, write_1h = write_5m or 0, write_1h or 0

        def rate(value: Decimal | None, what: str) -> Decimal:
            if value is None:
                assumptions.append(f"no {what} price; priced as input")
                return rates.input
            return value

        dollars = uncached * rates.input + usage.output_tokens * rates.output
        if usage.cache_read_tokens:
            dollars += usage.cache_read_tokens * rate(rates.cache_read, "cache-read")
        if write_5m:
            dollars += write_5m * rate(rates.cache_write_5m, "5-minute cache-write")
        if write_1h:
            dollars += write_1h * rate(rates.cache_write_1h, "1-hour cache-write")
        return Cost(usd=dollars / MILLION, priced_as=name, assumptions=tuple(assumptions))


_table = PriceTable(CLAUDE_PRICES)


def current_table() -> PriceTable:
    return _table


def set_prices(extra: Mapping[str, ModelPrice] | None) -> None:
    """Price these models too (or, with ``None``, go back to Claude's table alone)."""
    global _table
    _table = PriceTable(CLAUDE_PRICES).merged(extra or {})


def cost_of(model: str | None, usage: Usage) -> Cost | None:
    return _table.cost(model, usage)
