"""The redaction check's labelled payloads are consistent and fake."""

from __future__ import annotations

import json
from collections import Counter

import redaction_corpus as corpus


def luhn(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()][::-1]
    total = 0
    for i, d in enumerate(digits):
        total += d if i % 2 == 0 else (d * 2 - 9 if d > 4 else d * 2)
    return total % 10 == 0


def iban_ok(iban: str) -> bool:
    compact = iban.replace(" ", "")
    moved = compact[4:] + compact[:4]
    return int("".join(str(int(c, 36)) for c in moved)) % 97 == 1


def test_every_seed_is_in_its_payload() -> None:
    for payload in corpus.payloads():
        text = (
            payload.content
            if isinstance(payload.content, str)
            else json.dumps(payload.content, ensure_ascii=False)
        )
        for seed in payload.seeds:
            assert seed.value in text, (payload.id, seed.kind)


def test_payload_ids_are_unique() -> None:
    ids = [p.id for p in corpus.payloads()]
    assert len(ids) == len(set(ids))


def test_there_are_secrets_without_a_shape_and_look_alikes() -> None:
    seeds = [s for p in corpus.payloads() for s in p.seeds]
    labels = Counter((s.label, s.shaped) for s in seeds)
    assert labels[("secret", True)] >= 25
    assert labels[("secret", False)] >= 8
    assert labels[("keep", True)] >= 20


def test_the_tokens_say_fake() -> None:
    for value in (
        corpus.ANTHROPIC_KEY,
        corpus.ANTHROPIC_KEY_2,
        corpus.OPENAI_KEY,
        corpus.AWS_ACCESS_KEY,
        corpus.GITHUB_TOKEN,
        corpus.SLACK_TOKEN,
        corpus.PRIVATE_KEY_BODY,
        corpus.BEARER_TOKEN,
        corpus.DB_PASSWORD,
        corpus.API_KEY_VALUE,
        corpus.CONFIG_PASSWORD,
    ):
        assert "FAKE" in value


def test_contact_details_are_from_reserved_ranges() -> None:
    assert corpus.EMAIL.endswith(".example") and corpus.EMAIL_2.endswith(".example")
    assert corpus.PHONE.startswith("07700 900") and corpus.PHONE_INTL.startswith("+44 7700 900")


def test_the_cards_and_ibans_are_valid_or_invalid_on_purpose() -> None:
    assert luhn(corpus.CARD) and luhn(corpus.CARD_2)
    assert not luhn(corpus.NOT_A_CARD)
    assert iban_ok(corpus.IBAN)
    assert not iban_ok(corpus.NOT_AN_IBAN)
