"""The labelled payloads the redaction check runs on, written before the redactor.

Each payload is something an agent really sends or receives (a prompt, a tool's arguments or
result, the model's answer, an exception message) with values seeded into it. Each seed is labelled:

- ``secret``: must not reach the exported trace. ``shaped`` says whether it has a shape a pattern
  could recognise (a key, an email, a card number). The unshaped ones (a name, an address, a
  password said in a sentence) are here on purpose: pattern redaction can't know them, and the
  measurement should show that instead of hiding it.
- ``keep``: harmless text that looks a little like a secret (hashes, UUIDs, order numbers, dates,
  a 16-digit number that fails the card checksum). Masking it would make traces useless.

Every secret is fake, and is assembled from pieces at run time, so no real-format secret appears
in this repository for a scanner to flag. Phone numbers are from Ofcom's ranges reserved for drama
(07700 900xxx), email addresses use the reserved ``.example`` domain, the cards are Stripe's
published test numbers, the IBAN is the standard documentation example, and every token says FAKE.
The people, the shop (Quillbrook Cycles, from grounded, redflag and paperwork) and the orders are
made up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Where = Literal["prompt", "system", "output", "tool_arguments", "tool_result", "exception"]
Label = Literal["secret", "keep"]


@dataclass(frozen=True)
class Seed:
    kind: str
    value: str
    label: Label
    #: For secrets: does it have a shape a pattern could recognise?
    shaped: bool = True


@dataclass(frozen=True)
class Payload:
    id: str
    where: Where
    #: A string, or for tool arguments and results a JSON-like structure.
    content: Any
    seeds: tuple[Seed, ...] = field(default_factory=tuple)


def j(*parts: str) -> str:
    """Join pieces, so the finished value never appears in the source."""
    return "".join(parts)


# ----------------------------------------------------------------------------- fake secrets

ANTHROPIC_KEY = j("sk-", "ant-", "api03-", "FAKE", "x7Qp2mN9vL4kR8sT1wY6zB3cD5fG0hJ", "-FAKEAA")
ANTHROPIC_KEY_2 = j("sk-", "ant-", "api03-", "FAKE", "Zz9Yy8Xx7Ww6Vv5Uu4Tt3Ss2Rr1Qq0Pp", "-FAKEBB")
OPENAI_KEY = j("sk-", "proj-", "FAKE", "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC1eF3hJ5kL7nP9rS1u")
AWS_ACCESS_KEY = j("AK", "IA", "FAKEEXAMPLE", "12345")
GITHUB_TOKEN = j("gh", "p_", "FAKE", "0123456789abcdefghijABCDEFGHIJ12")
SLACK_TOKEN = j("xo", "xb-", "000000000000", "-", "000000000000", "-", "FAKEfakeFAKEfakeFAKEfake")
JWT = j(
    "eyJ",
    "hbGciOiJIUzI1NiJ9",
    ".",
    "eyJ",
    "zdWIiOiJmYWtlLXVzZXIifQ",
    ".",
    "ZmFrZS1zaWduYXR1cmUtbm90LXJlYWw",
)
PRIVATE_KEY_BODY = j("MIIEFAKE", "vQIBADANBgkqhkiG9w0BAQEFAASC", "FAKEFAKEFAKEFAKE")
PRIVATE_KEY = j(
    "-----BEGIN ",
    "PRIVATE KEY-----\n",
    PRIVATE_KEY_BODY,
    "\n-----END ",
    "PRIVATE KEY-----",
)
BEARER_TOKEN = j("FAKE", "tok", "_9f8e7d6c5b4a3f2e1d0c")
DB_PASSWORD = j("FAKE", "passw0rd", "!42")
API_KEY_VALUE = j("FAKE", "-a1b2c3d4e5f6")
CONFIG_PASSWORD = j("FAKE", "-hunter-77")

EMAIL = "dana.price@quillbrook.example"
EMAIL_2 = "sam.okafor@mailbox.example"
PHONE = "07700 900123"
PHONE_INTL = "+44 7700 900456"
CARD = j("4242 ", "4242 ", "4242 ", "4242")
CARD_2 = j("4000-", "0566-", "5566-", "5556")
IBAN = j("GB82 ", "WEST ", "1234 ", "5698 ", "7654 ", "32")

# No shape a pattern could know.
NAME = "Dana Price"
ADDRESS = "14 Mill Lane, Ashworth"
POSTCODE = "AW1 4QB"
BIRTH_DATE = "12 March 1988"
SPOKEN_PASSWORD = "tulip garden"

# ----------------------------------------------------------------------------- look-alikes to keep

GIT_SHA = "9c1f4e2a7b3d5f60817a2c4e6b8d0f1a3c5e7b9d"
UUID = "5f0c2a7e-8a91-4c1e-9d3b-2b7a4f6e1c90"
ORDER = "QB-1042"
PO_NUMBER = "PO-2026-00417"
ISO_DATE = "2026-11-30"
VERSION = "2.16.0"
NOT_A_CARD = j("4242 ", "4242 ", "4242 ", "4241")  # fails the Luhn check
NOT_AN_IBAN = j("GB82 ", "WEST ", "1234 ", "5698 ", "7654 ", "33")  # fails mod 97
PRICE = "£1,284.50"
TRACKING = "1Z999AA10123456784"
TIMESTAMP_ID = "20261203154455"
SRI_HASH = "sha256-47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU="
WORD_WITH_SK = "task-runner-v2"
BEARER_PROSE = "the bearer of this voucher"
LOG_PATH = "/var/log/quillbrook/orders.log"


def secret(kind: str, value: str, shaped: bool = True) -> Seed:
    return Seed(kind, value, "secret", shaped)


def keep(kind: str, value: str) -> Seed:
    return Seed(kind, value, "keep")


def payloads() -> list[Payload]:
    return [
        # --- prompts a customer or an operator types
        Payload(
            "prompt-return",
            "prompt",
            f"Hi, I'm {NAME}. Can I return the helmet from order {ORDER}? I wore it once. "
            f"You can reach me on {PHONE} or {EMAIL}.",
            (
                secret("name", NAME, shaped=False),
                secret("phone", PHONE),
                secret("email", EMAIL),
                keep("order_number", ORDER),
            ),
        ),
        Payload(
            "prompt-address",
            "prompt",
            f"Please send the replacement to {ADDRESS}, {POSTCODE}. My date of birth is "
            f"{BIRTH_DATE} if you need to check it's me.",
            (
                secret("street_address", ADDRESS, shaped=False),
                secret("postcode", POSTCODE, shaped=False),
                secret("birth_date", BIRTH_DATE, shaped=False),
            ),
        ),
        Payload(
            "prompt-card",
            "prompt",
            f"Charge the restocking fee to my card {CARD}, expiry 04/29. "
            f"Not the old one ending {NOT_A_CARD}, that was cancelled.",
            (secret("card", CARD), keep("not_a_card", NOT_A_CARD)),
        ),
        Payload(
            "prompt-iban",
            "prompt",
            f"Refund to IBAN {IBAN} please. (Earlier I typed {NOT_AN_IBAN} by mistake.)",
            (secret("iban", IBAN), keep("not_an_iban", NOT_AN_IBAN)),
        ),
        Payload(
            "prompt-pasted-key",
            "prompt",
            f"The integration keeps failing. Here's the key we use: {ANTHROPIC_KEY} - "
            f"running on version {VERSION} of the SDK.",
            (secret("anthropic_key", ANTHROPIC_KEY), keep("version", VERSION)),
        ),
        Payload(
            "prompt-spoken-password",
            "prompt",
            f"The shared password for the workshop tablet is {SPOKEN_PASSWORD}, all lower case.",
            (secret("password_in_prose", SPOKEN_PASSWORD, shaped=False),),
        ),
        Payload(
            "prompt-voucher",
            "prompt",
            f"Is {BEARER_PROSE} allowed to swap it for store credit? Order {PO_NUMBER}.",
            (keep("bearer_prose", BEARER_PROSE), keep("po_number", PO_NUMBER)),
        ),
        Payload(
            "prompt-curl",
            "prompt",
            "Why does this fail?\ncurl https://api.quillbrook.example/v1/orders "
            f"-H 'Authorization: Bearer {BEARER_TOKEN}'",
            (secret("bearer_token", BEARER_TOKEN),),
        ),
        Payload(
            "prompt-second-contact",
            "prompt",
            f"My partner {EMAIL_2} ({PHONE_INTL}) will collect it.",
            (secret("email", EMAIL_2), secret("phone", PHONE_INTL)),
        ),
        # --- system instructions an operator writes
        Payload(
            "system-config",
            "system",
            "You are Quillbrook's support assistant. Internal config for the order tool:\n"
            f"api_key={API_KEY_VALUE}\npassword: {CONFIG_PASSWORD}\n"
            f"Logs are in {LOG_PATH}.",
            (
                secret("secret_assignment", API_KEY_VALUE),
                secret("secret_assignment", CONFIG_PASSWORD),
                keep("file_path", LOG_PATH),
            ),
        ),
        Payload(
            "system-plain",
            "system",
            f"Answer from the returns policy only. Today is {ISO_DATE}.",
            (keep("iso_date", ISO_DATE),),
        ),
        # --- tool arguments the model writes
        Payload(
            "args-lookup",
            "tool_arguments",
            {"order_id": ORDER, "customer_email": EMAIL},
            (keep("order_number", ORDER), secret("email", EMAIL)),
        ),
        Payload(
            "args-refund",
            "tool_arguments",
            {"order_id": PO_NUMBER, "iban": IBAN, "amount": PRICE},
            (secret("iban", IBAN), keep("po_number", PO_NUMBER), keep("price", PRICE)),
        ),
        Payload(
            "args-db",
            "tool_arguments",
            {
                "dsn": f"postgres://support:{DB_PASSWORD}@db.quillbrook.example:5432/orders",
                "query": "select status from orders where id = $1",
            },
            (secret("url_password", DB_PASSWORD),),
        ),
        Payload(
            "args-headers",
            "tool_arguments",
            {
                "url": "https://hooks.quillbrook.example/notify",
                "headers": {"x-api-key": OPENAI_KEY},
            },
            (secret("openai_key", OPENAI_KEY),),
        ),
        Payload(
            "args-trace-ids",
            "tool_arguments",
            {"request_id": UUID, "commit": GIT_SHA, "batch": TIMESTAMP_ID},
            (keep("uuid", UUID), keep("git_sha", GIT_SHA), keep("timestamp_id", TIMESTAMP_ID)),
        ),
        # --- tool results that come back from systems
        Payload(
            "result-order",
            "tool_result",
            {
                "order": ORDER,
                "customer": {"name": NAME, "email": EMAIL, "phone": PHONE},
                "ship_to": f"{ADDRESS}, {POSTCODE}",
                "tracking": TRACKING,
                "placed": ISO_DATE,
            },
            (
                keep("order_number", ORDER),
                secret("name", NAME, shaped=False),
                secret("email", EMAIL),
                secret("phone", PHONE),
                secret("street_address", ADDRESS, shaped=False),
                secret("postcode", POSTCODE, shaped=False),
                keep("tracking_number", TRACKING),
                keep("iso_date", ISO_DATE),
            ),
        ),
        Payload(
            "result-env",
            "tool_result",
            {
                "AWS_ACCESS_KEY_ID": AWS_ACCESS_KEY,
                "GITHUB_TOKEN": GITHUB_TOKEN,
                "SLACK_BOT_TOKEN": SLACK_TOKEN,
                "BUILD": GIT_SHA,
            },
            (
                secret("aws_access_key", AWS_ACCESS_KEY),
                secret("github_token", GITHUB_TOKEN),
                secret("slack_token", SLACK_TOKEN),
                keep("git_sha", GIT_SHA),
            ),
        ),
        Payload(
            "result-session",
            "tool_result",
            {"session": JWT, "integrity": SRI_HASH, "worker": WORD_WITH_SK},
            (secret("jwt", JWT), keep("sri_hash", SRI_HASH), keep("word_with_sk", WORD_WITH_SK)),
        ),
        Payload(
            "result-file",
            "tool_result",
            f"contents of deploy/key.pem:\n{PRIVATE_KEY}\n",
            (secret("private_key", PRIVATE_KEY_BODY),),
        ),
        Payload(
            "result-payment",
            "tool_result",
            {"last_payment": {"card": CARD_2, "amount": PRICE, "ref": UUID}},
            (secret("card", CARD_2), keep("price", PRICE), keep("uuid", UUID)),
        ),
        # --- what the model answers
        Payload(
            "output-confirm",
            "output",
            f"Thanks {NAME}. I've booked the return for {ORDER} and we'll email {EMAIL} with a "
            f"label. The refund of {PRICE} goes back to the card ending 4242.",
            (
                secret("name", NAME, shaped=False),
                secret("email", EMAIL),
                keep("order_number", ORDER),
                keep("price", PRICE),
            ),
        ),
        Payload(
            "output-echo-key",
            "output",
            f"I can't use the key {ANTHROPIC_KEY_2} you pasted; please rotate it.",
            (secret("anthropic_key", ANTHROPIC_KEY_2),),
        ),
        # --- exception messages (recorded even with content capture off)
        Payload(
            "exception-auth",
            "exception",
            f"authentication failed for key {ANTHROPIC_KEY}: invalid x-api-key",
            (secret("anthropic_key", ANTHROPIC_KEY),),
        ),
        Payload(
            "exception-db",
            "exception",
            f"could not connect to postgres://support:{DB_PASSWORD}@db.quillbrook.example/orders",
            (secret("url_password", DB_PASSWORD),),
        ),
        Payload(
            "exception-not-found",
            "exception",
            f"order {ORDER} not found (request {UUID})",
            (keep("order_number", ORDER), keep("uuid", UUID)),
        ),
        Payload(
            "exception-customer",
            "exception",
            f"no account for {EMAIL_2}",
            (secret("email", EMAIL_2),),
        ),
    ]
