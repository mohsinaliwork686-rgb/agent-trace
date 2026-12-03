"""The measurement scripts: the redaction numbers reproduce exactly, the benchmark runs."""

from __future__ import annotations

import json
from pathlib import Path

import overhead
import redaction

RESULTS = Path(__file__).resolve().parents[1] / "eval" / "results"


def test_the_redaction_check_reproduces_the_committed_results() -> None:
    committed = json.loads((RESULTS / "redaction.json").read_text(encoding="utf-8"))
    committed.pop("payloads")
    assert redaction.evaluate() == committed


def test_with_redaction_every_shaped_secret_is_kept_out_and_no_look_alike_is_masked() -> None:
    measured = redaction.evaluate()["settings"]["content on, redaction on"]
    shaped = measured["secrets_with_a_shape"]
    assert shaped["in_export"] == 0 and shaped["seeded"] == 27
    keep = measured["look_alikes_to_keep"]
    assert keep["in_export"] == keep["seeded"]


def test_the_benchmark_measures_every_scenario() -> None:
    for scenario in overhead.SCENARIOS:
        result = overhead.measure(scenario, calls=50, rounds=1)
        assert result.traced_ns > 0 and result.plain_ns > 0
