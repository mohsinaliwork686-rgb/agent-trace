"""Each redaction rule fires on its kind, and stays quiet on harmless look-alikes.

The fake secrets come from eval/redaction_corpus.py, which builds them from pieces, so no
real-format secret is written in this file either.
"""

from __future__ import annotations

import pytest
import redaction_corpus as corpus

from agent_trace import config
from agent_trace.redact import Redactor, card_ok, iban_ok, is_secret_key, truncate

redactor = Redactor()


def masked(text: str) -> str:
    return redactor.text(text)[0]


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("anthropic_key", corpus.ANTHROPIC_KEY),
        ("openai_key", corpus.OPENAI_KEY),
        ("aws_access_key", corpus.AWS_ACCESS_KEY),
        ("github_token", corpus.GITHUB_TOKEN),
        ("slack_token", corpus.SLACK_TOKEN),
        ("jwt", corpus.JWT),
        ("email", corpus.EMAIL),
        ("phone", corpus.PHONE),
        ("phone", corpus.PHONE_INTL),
        ("card", corpus.CARD),
        ("card", corpus.CARD_2),
        ("iban", corpus.IBAN),
    ],
)
def test_a_value_with_a_known_shape_is_masked(kind: str, value: str) -> None:
    out = masked(f"before {value} after")
    assert value not in out
    assert f"[REDACTED:{kind}]" in out
    assert out.startswith("before ") and out.endswith(" after")


def test_a_private_key_block_is_masked_whole() -> None:
    out = masked(f"key:\n{corpus.PRIVATE_KEY}\nend")
    assert corpus.PRIVATE_KEY_BODY not in out
    assert out == "key:\n[REDACTED:private_key]\nend"


def test_only_the_password_of_a_url_is_masked() -> None:
    url = f"postgres://support:{corpus.DB_PASSWORD}@db.quillbrook.example:5432/orders"
    assert (
        masked(url)
        == "postgres://support:[REDACTED:url_password]@db.quillbrook.example:5432/orders"
    )


def test_only_the_token_after_bearer_is_masked() -> None:
    out = masked(f"Authorization: Bearer {corpus.BEARER_TOKEN}")
    assert out == "Authorization: Bearer [REDACTED:bearer]"


def test_a_secret_assignment_masks_the_value_only() -> None:
    text = f"api_key={corpus.API_KEY_VALUE}\npassword: {corpus.CONFIG_PASSWORD}"
    out = masked(text)
    assert out == "api_key=[REDACTED:secret_assignment]\npassword: [REDACTED:secret_assignment]"


@pytest.mark.parametrize(
    "value",
    [
        corpus.GIT_SHA,
        corpus.UUID,
        corpus.ORDER,
        corpus.PO_NUMBER,
        corpus.ISO_DATE,
        corpus.VERSION,
        corpus.NOT_A_CARD,
        corpus.NOT_AN_IBAN,
        corpus.PRICE,
        corpus.TRACKING,
        corpus.TIMESTAMP_ID,
        corpus.SRI_HASH,
        corpus.WORD_WITH_SK,
        corpus.BEARER_PROSE,
        corpus.LOG_PATH,
        "max_tokens: 4096",
        "The token budget was 20000 tokens.",
        "Call 0800 if lost",
    ],
)
def test_a_harmless_look_alike_is_left_alone(value: str) -> None:
    assert masked(f"see {value} here") == f"see {value} here"


def test_the_count_says_how_many_values_were_masked() -> None:
    _, count = redactor.text(f"{corpus.EMAIL} and {corpus.EMAIL_2}, {corpus.PHONE}")
    assert count == 3


def test_a_structure_is_masked_in_values_and_keys() -> None:
    value = {
        "customer": {"email": corpus.EMAIL, "orders": [corpus.ORDER, corpus.CARD]},
        corpus.EMAIL_2: 1,
        "count": 3,
        "ok": True,
        "nothing": None,
    }
    out, count = redactor.value(value)
    assert out == {
        "customer": {"email": "[REDACTED:email]", "orders": [corpus.ORDER, "[REDACTED:card]"]},
        "[REDACTED:email]": 1,
        "count": 3,
        "ok": True,
        "nothing": None,
    }
    assert count == 3


@pytest.mark.parametrize(
    "key", ["password", "x-api-key", "GITHUB_TOKEN", "clientSecret", "Authorization", "apiKey"]
)
def test_a_string_under_a_secret_key_is_masked_whatever_it_looks_like(key: str) -> None:
    assert is_secret_key(key)
    out, count = redactor.value({key: "plain words"})
    assert out == {key: "[REDACTED:secret_key]"}
    assert count == 1


@pytest.mark.parametrize("key", ["max_tokens", "tokens_used", "author", "keyboard", "order_id"])
def test_ordinary_keys_are_not_secret(key: str) -> None:
    assert not is_secret_key(key)


def test_checksums_decide_cards_and_ibans() -> None:
    assert card_ok(corpus.CARD) and not card_ok(corpus.NOT_A_CARD)
    assert not card_ok("1234 5678 9012 3452")  # passes Luhn, but no card network starts with 1
    assert iban_ok(corpus.IBAN) and not iban_ok(corpus.NOT_AN_IBAN)


def test_long_text_is_cut_and_says_so() -> None:
    assert truncate("x" * 10, 4) == "xxxx…[truncated 6 characters]"
    assert truncate("short", 100) == "short"
    out, _ = Redactor(max_chars=64).text("y" * 100)
    assert out.startswith("y" * 64) and out.endswith("[truncated 36 characters]")


def test_content_is_off_by_default_and_redaction_on() -> None:
    settings = config.Settings.from_env({})
    assert settings.capture_content is False
    assert settings.redact is True


@pytest.mark.parametrize(
    ("value", "on"),
    [
        ("SPAN_ONLY", True),
        ("span_and_event", True),
        ("NO_CONTENT", False),
        ("EVENT_ONLY", False),
        ("yes please", False),
        ("", False),
    ],
)
def test_the_conventions_environment_variable_turns_content_on(value: str, on: bool) -> None:
    env = {config.CAPTURE_ENV: value}
    assert config.Settings.from_env(env).capture_content is on


def test_settings_given_explicitly_win_over_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(config.CAPTURE_ENV, "SPAN_ONLY")
    config.set_settings(None)
    try:
        assert config.current().capture_content is True
        config.set_settings(config.Settings(capture_content=False))
        assert config.current().capture_content is False
    finally:
        config.set_settings(None)
