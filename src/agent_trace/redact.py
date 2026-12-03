"""Masking secrets and personal data before content goes on a span.

Each rule finds one kind of value by its shape and replaces it with ``[REDACTED:kind]``. Card
numbers must also pass the Luhn check and IBANs their mod-97 checksum, so order numbers and
timestamps that happen to be long runs of digits are left alone. In structured values (tool
arguments and results), a string under a key that names a secret (``password``, ``api_key``,
``GITHUB_TOKEN``, ``Authorization``) is masked whatever it looks like.

This only finds what has a shape. A name, a street address or a password said in a sentence has
none, which is why content capture is off by default (see config.py).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MASK = "[REDACTED:{kind}]"


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()][::-1]
    total = 0
    for i, digit in enumerate(digits):
        if i % 2:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


def card_ok(candidate: str) -> bool:
    """13 to 19 digits, a card network's first digits, and the Luhn check."""
    digits = "".join(c for c in candidate if c.isdigit())
    if not 13 <= len(digits) <= 19:
        return False
    first4 = int(digits[:4])
    network = digits[0] in "3456" or 2221 <= first4 <= 2720
    return network and luhn_ok(digits)


def iban_ok(candidate: str) -> bool:
    """ISO 13616: move the first four characters to the end, letters to numbers, mod 97 is 1."""
    compact = candidate.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34:
        return False
    moved = compact[4:] + compact[:4]
    try:
        return int("".join(str(int(c, 36)) for c in moved)) % 97 == 1
    except ValueError:
        return False


@dataclass(frozen=True)
class Rule:
    kind: str
    pattern: re.Pattern[str]
    #: Mask only this group of the match (0 is the whole match).
    group: int = 0
    #: An extra check the matched text must pass, such as a checksum.
    check: Callable[[str], bool] | None = None


def _rule(
    kind: str,
    pattern: str,
    *,
    group: int = 0,
    check: Callable[[str], bool] | None = None,
    flags: int = 0,
) -> Rule:
    return Rule(kind, re.compile(pattern, flags), group, check)


#: In order: blocks and URLs first, so their pieces aren't half-matched by the later rules.
RULES: tuple[Rule, ...] = (
    _rule(
        "private_key",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        flags=re.DOTALL,
    ),
    _rule("url_password", r"(?<=://)[^/\s:@]+:([^/\s@]+)@", group=1),
    _rule("bearer", r"\bbearer\s+([A-Za-z0-9._~+/=-]{16,})", group=1, flags=re.IGNORECASE),
    _rule("jwt", r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    _rule("anthropic_key", r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    _rule("openai_key", r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}"),
    _rule("aws_access_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    _rule("github_token", r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"),
    _rule("slack_token", r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    _rule(
        "secret_assignment",
        r"\b(?:password|passwd|pwd|secret|client[_-]?secret|api[_-]?key|access[_-]?token"
        r"|auth[_-]?token|token)\b\s*[:=]\s*[\"']?([^\s\"',;]{4,})",
        group=1,
        flags=re.IGNORECASE,
    ),
    _rule("email", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
    _rule(
        "iban",
        r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b",
        check=iban_ok,
    ),
    _rule("card", r"\b(?:\d[ -]?){12,18}\d\b", check=card_ok),
    _rule("phone", r"(?<![\w+])\+\d{1,3}[ -]?\d{2,4}(?:[ -]?\d{2,4}){2,4}\b"),
    _rule("phone", r"\b0\d{2,4}[ -]?\d{3,4}[ -]?\d{3,4}\b"),
)

_SECRET_WORDS = frozenset(
    {"password", "passwd", "pwd", "secret", "token", "apikey", "authorization", "cookie"}
)
_SECRET_PAIRS = frozenset(
    {("api", "key"), ("access", "key"), ("private", "key"), ("client", "secret")}
)
_KEY_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


def is_secret_key(key: str) -> bool:
    """``password``, ``x-api-key``, ``GITHUB_TOKEN``, ``clientSecret``; not ``max_tokens``."""
    words = [w.lower() for w in _KEY_WORD.findall(key)]
    if any(w in _SECRET_WORDS for w in words):
        return True
    return any(pair in _SECRET_PAIRS for pair in zip(words, words[1:], strict=False))


class Redactor:
    def __init__(self, rules: Sequence[Rule] = RULES, max_chars: int | None = None) -> None:
        self._rules = tuple(rules)
        self._max_chars = max_chars

    def text(self, value: str) -> tuple[str, int]:
        """The masked string and how many values were masked in it."""
        count = 0
        for rule in self._rules:
            value, n = _apply(rule, value)
            count += n
        return truncate(value, self._max_chars), count

    def value(self, value: Any) -> tuple[Any, int]:
        """The same for a structure of strings, numbers, lists and mappings. Keys are masked too."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            count = 0
            for key, item in value.items():
                masked_key, n = self.text(str(key))
                count += n
                if isinstance(item, str) and item and is_secret_key(str(key)):
                    out[masked_key] = MASK.format(kind="secret_key")
                    count += 1
                else:
                    out[masked_key], n = self.value(item)
                    count += n
            return out, count
        if isinstance(value, list | tuple):
            items = []
            count = 0
            for item in value:
                masked, n = self.value(item)
                items.append(masked)
                count += n
            return items, count
        return value, 0


def _apply(rule: Rule, text: str) -> tuple[str, int]:
    count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal count
        if rule.check is not None and not rule.check(match.group(0)):
            return match.group(0)
        count += 1
        whole = match.group(0)
        if rule.group == 0:
            return MASK.format(kind=rule.kind)
        start, end = match.span(rule.group)
        offset = match.start()
        return whole[: start - offset] + MASK.format(kind=rule.kind) + whole[end - offset :]

    return rule.pattern.sub(replace, text), count


def truncate(text: str, max_chars: int | None) -> str:
    if max_chars is None or len(text) <= max_chars:
        return text
    cut = len(text) - max_chars
    return f"{text[:max_chars]}…[truncated {cut} characters]"
