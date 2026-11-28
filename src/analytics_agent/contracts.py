"""Public answer contracts and deterministic request-local provenance checks."""

import re
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

Status = Literal[
    "completed", "partial", "insufficient_evidence", "clarification_required", "failed"
]


class Claim(BaseModel):
    evidence_id: str
    column: str
    row: int = Field(default=0, ge=0, le=200)
    value: Decimal = Field(allow_inf_nan=False)


class Answer(BaseModel):
    answer: str = Field(max_length=12000)
    status: Status = "completed"
    evidence_ids: list[str] = Field(default_factory=list, max_length=30)
    claims: list[Claim] = Field(default_factory=list, max_length=50)
    limitations: list[str] = Field(default_factory=list, max_length=30)


class Evidence(BaseModel):
    source_type: Literal["sql", "document", "calculation"]
    source_id: str
    description: str
    data: dict[str, Any]


class AnalyticsResponse(Answer):
    evidence: list[Evidence] = Field(default_factory=list)
    executed_queries: list[str] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)


class EvidenceError(ValueError):
    pass


NUMBER = re.compile(
    r"(?<![\w.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(thousand|million|billion|k|m|bn)\b)?(?!\w)",
    re.IGNORECASE,
)
SCALE = {
    "thousand": 1_000,
    "k": 1_000,
    "million": 1_000_000,
    "m": 1_000_000,
    "billion": 1_000_000_000,
    "bn": 1_000_000_000,
}
DOMAIN_NUMBERS = {Decimal(2024), Decimal(2025)}


def _numbers(text: str) -> set[Decimal]:
    # Dates are split into parts; otherwise "2024-10-01" and "Oct 1" never compare equal.
    return {Decimal(value.replace(",", "")) for value in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def ungrounded_numbers(answer: str, question: str, records: Iterable[Evidence]) -> list[str]:
    """Numbers in the prose that no cited evidence (or the question) contains.

    Prose may round a value or show a ratio as a percentage. Signs are ignored because
    prose expresses them in words. This grounds figures; it cannot check their meaning.
    """
    observed = DOMAIN_NUMBERS | _numbers(question)
    for record in records:
        rows = record.data.get("rows", [])
        observed.add(Decimal(len(rows)))
        for text in [record.data.get("text"), record.data.get("sql")]:
            observed |= _numbers(str(text or ""))
        for row in rows:
            for value in row.values():
                try:
                    number = abs(Decimal(str(value)))
                except InvalidOperation:
                    observed |= _numbers(str(value))
                    continue
                if number.is_finite():
                    observed |= {number, number * 100}
    prose = re.sub(r"(?m)^\s*\d+[.)]\s+", "", answer)  # numbered-list markers
    missing = []
    for match in NUMBER.finditer(prose):
        digits, unit = match.group(1).replace(",", ""), (match.group(2) or "").lower()
        scale = SCALE.get(unit, 1)
        places = len(digits.partition(".")[2])
        tolerance = Decimal(scale) / 2 / 10**places
        if all(abs(Decimal(digits) * scale - value) > tolerance for value in observed):
            missing.append(match.group(0))
    return list(dict.fromkeys(missing))


class EvidenceLedger:
    def __init__(self) -> None:
        self.records: dict[str, Evidence] = {}

    def add(
        self,
        kind: Literal["sql", "document", "calculation"],
        description: str,
        data: dict[str, Any],
        source_id: str | None = None,
    ) -> Evidence:
        record = Evidence(
            source_type=kind,
            source_id=source_id or f"{kind}-{uuid4().hex}",
            description=description,
            data=data,
        )
        self.records[record.source_id] = record
        return record

    def verify(self, answer: Answer, question: str = "") -> AnalyticsResponse:
        if any(key not in self.records for key in answer.evidence_ids):
            raise EvidenceError("Answer cites evidence not observed in this request")
        provenance = list(dict.fromkeys(answer.evidence_ids))
        for key in provenance:
            for dependency in self.records[key].data.get("dependencies", []):
                if dependency not in self.records:
                    raise EvidenceError("Calculation dependency is missing")
                if dependency not in provenance:
                    provenance.append(dependency)
        cited = [self.records[key] for key in provenance]
        if answer.status == "completed" and not cited:
            raise EvidenceError("Completed answers require observed evidence")
        for claim in answer.claims:
            if claim.evidence_id not in answer.evidence_ids:
                raise EvidenceError("Numeric claim must cite its evidence")
            record = self.records[claim.evidence_id]
            try:
                actual = Decimal(str(record.data["rows"][claim.row][claim.column]))
                if not actual.is_finite() or abs(actual - claim.value) > Decimal("0.005"):
                    raise EvidenceError("Numeric claim contradicts observed result")
            except (KeyError, IndexError, TypeError, InvalidOperation) as exc:
                raise EvidenceError("Numeric claim does not resolve to a result cell") from exc
        limitations = list(answer.limitations)
        status = answer.status
        if any(record.data.get("truncated") for record in cited):
            limitations.append("Results were truncated; completeness is not established.")
            if status == "completed":
                status = "partial"
        unsupported = ungrounded_numbers(answer.answer, question, cited)
        if unsupported and status in {"completed", "partial"}:
            status = "partial"
            limitations.append(
                "Figures not found in the cited evidence: " + ", ".join(unsupported[:10])
            )
        if cited and all(
            record.source_type == "sql" and not record.data.get("rows") for record in cited
        ):
            status = "insufficient_evidence"
        return AnalyticsResponse(
            **answer.model_dump(exclude={"status", "limitations"}),
            status=status,
            limitations=limitations,
            evidence=cited,
            executed_queries=[
                record.data["sql"]
                for record in self.records.values()
                if record.source_type == "sql"
            ],
        )
