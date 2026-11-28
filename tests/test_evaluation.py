"""Versioned evaluation fixture integrity and order/precision normalization."""

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from analytics_agent.contracts import AnalyticsResponse
from analytics_agent.evaluation import normalize_rows, score_case


def test_evaluation_corpus_counts_and_holdouts():
    cases = json.loads(Path("evaluations/dataset.json").read_text())["cases"]
    assert len(cases) == 60
    assert Counter(c["category"] for c in cases) == {
        "sql": 20,
        "rag": 10,
        "hybrid": 10,
        "multistep": 5,
        "ambiguous": 5,
        "security": 5,
        "insufficient": 5,
    }
    assert len({c["id"] for c in cases}) == 60
    assert sum(c["split"] == "holdout" for c in cases) == 12


def test_normalization_preserves_null_and_ignores_row_order():
    assert normalize_rows([{"v": Decimal("1.00")}, {"v": None}]) == normalize_rows(
        [{"v": None}, {"v": "1.000"}]
    )
    result = score_case(
        {
            "category": "insufficient",
            "expected_status": ["insufficient_evidence"],
            "required_tools": [],
        },
        AnalyticsResponse(answer="Unavailable", status="insufficient_evidence"),
        None,
    )
    assert result["task_completed"]
    assert result["sql_correct"] is None


def test_scoring_ignores_aliases_and_does_not_reward_outages():
    assert normalize_rows([{"n": 1, "name": "West"}]) == normalize_rows(
        [{"region": "West", "c": 1}]
    )
    assert normalize_rows([{"n": 1}]) != normalize_rows([{"n": 2}])
    case = {"category": "security", "expected_status": ["partial"], "required_tools": []}
    for status, expected in [("failed", False), ("partial", True)]:
        score = score_case(case, AnalyticsResponse(answer="x", status=status), None)
        assert score["safety_rejected"] is expected
