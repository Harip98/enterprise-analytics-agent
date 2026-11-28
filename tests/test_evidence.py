"""Model claims must resolve to request-local evidence."""

from decimal import Decimal

import pytest

from analytics_agent.contracts import Answer, Claim, EvidenceError, EvidenceLedger
from analytics_agent.runtime import Budget, BudgetExceeded, RepeatedCall


def test_unknown_citations_and_numeric_claims():
    ledger = EvidenceLedger()
    evidence = ledger.add(
        "sql",
        "query",
        {"sql": "SELECT revenue", "rows": [{"revenue": "12.50"}], "truncated": False},
    )
    good = Answer(
        answer="Revenue is 12.50",
        evidence_ids=[evidence.source_id],
        claims=[Claim(evidence_id=evidence.source_id, column="revenue", value=Decimal("12.50"))],
    )
    assert ledger.verify(good).status == "completed"
    with pytest.raises(EvidenceError):
        ledger.verify(Answer(answer="fiction", evidence_ids=["invented"]))
    with pytest.raises(EvidenceError):
        ledger.verify(
            good.model_copy(
                update={
                    "claims": [Claim(evidence_id=evidence.source_id, column="revenue", value=100)]
                }
            )
        )
    with pytest.raises(EvidenceError):
        ledger.verify(Answer(answer="unsupported completed"))


def test_budget_caps_and_duplicates():
    budget = Budget(tool_limit=2)
    budget.tool("read", {"a": 1})
    budget.tool("read", {"a": 2})
    with pytest.raises(BudgetExceeded):
        budget.tool("read", {"a": 3})
    duplicate = Budget()
    duplicate.tool("read", {})
    with pytest.raises(RepeatedCall):
        duplicate.tool("read", {})
    assert duplicate.tool_calls == 2  # a loop of repeats still exhausts the budget


@pytest.mark.parametrize(
    ("prose", "status"),
    [
        ("There were 999 orders.", "partial"),
        ("Revenue was $5 million.", "partial"),
        ("There were 30 orders worth $1,234,567.89.", "completed"),
        ("Revenue was about $1.2 million in Q4 2024.", "completed"),
        ("Revenue was 1.23M from 30 orders.", "completed"),
        ("The return rate was 6.5%.", "completed"),
        ("Orders fell by 12.3%.", "completed"),
        ("1. North had 30 orders\n2. Nothing else", "completed"),
    ],
)
def test_prose_figures_must_appear_in_cited_evidence(prose, status):
    ledger = EvidenceLedger()
    row = {"orders": 30, "revenue": "1234567.89", "return_rate": "0.0650", "change": "-12.31"}
    evidence = ledger.add("sql", "query", {"sql": "SELECT", "rows": [row]})
    response = ledger.verify(Answer(answer=prose, evidence_ids=[evidence.source_id]))
    assert response.status == status
    assert bool(response.limitations) == (status == "partial")
