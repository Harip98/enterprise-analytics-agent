"""Deterministic business invariants, independent of model credentials."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, event
from sqlalchemy.exc import IntegrityError

from analytics_agent.schema import metadata, orders, returns
from analytics_agent.seed import database_net_revenue, generate, seed_database
from analytics_agent.settings import Settings


@pytest.fixture(scope="module")
def dataset():
    return generate()


def test_full_seed_is_reproducible_and_matches_reviewed_fixture(dataset):
    assert dataset.tables == generate().tables
    expected = json.loads(Path("tests/fixtures/metrics.json").read_text())
    assert dataset.metrics() == expected
    assert dataset.tables != generate(seed=43).tables


def test_dates_and_designed_patterns(dataset):
    rows = dataset.tables["orders"]
    assert len(rows) == 10000
    assert min(r["ordered_at"] for r in rows) == date(2024, 1, 1)
    assert max(r["ordered_at"] for r in rows) == date(2024, 12, 31)
    west_q3 = sum(r["region_id"] == 4 and 7 <= r["ordered_at"].month <= 9 for r in rows)
    west_q4 = sum(r["region_id"] == 4 and r["ordered_at"].month >= 10 for r in rows)
    assert west_q4 < west_q3
    assert len(dataset.tables["sales_targets"]) == 48


def test_independent_database_aggregate_and_idempotent_seed(dataset):
    engine = create_engine("sqlite://")
    event.listen(engine, "connect", lambda dbapi, _: dbapi.execute("PRAGMA foreign_keys=ON"))
    metadata.create_all(engine)
    seed_database(engine, dataset)
    expected = Decimal(dataset.metrics()["net_revenue"])
    assert database_net_revenue(engine) == expected
    seed_database(engine, dataset)
    assert database_net_revenue(engine) == expected
    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(
            orders.insert().values(
                id=10001, customer_id=99999, region_id=1, ordered_at=date(2024, 1, 1)
            )
        )
    bad_return = dict(dataset.tables["returns"][0])
    bad_return["refund_amount"] += Decimal("0.01")
    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(returns.delete().where(returns.c.id == bad_return["id"]))
        connection.execute(returns.insert().values(**bad_return))
    assert database_net_revenue(engine) == expected
    engine.dispose()


def test_refund_and_foreign_key_consistency(dataset):
    items = {r["id"]: r for r in dataset.tables["order_items"]}
    for row in dataset.tables["returns"]:
        item = items[row["order_item_id"]]
        assert 0 < row["quantity"] <= item["quantity"]
        assert (
            row["refund_amount"] <= item["quantity"] * item["unit_price"] - item["discount_amount"]
        )
    assert len({r["order_item_id"] for r in dataset.tables["returns"]}) == len(
        dataset.tables["returns"]
    )


def test_settings_validate_and_hide_credentials():
    settings = Settings(_env_file=None, database_url="postgresql://example:private@localhost/demo")
    assert "private" not in repr(settings)
    assert settings.reference_date == date(2025, 1, 1)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, order_count=0)
    with pytest.raises(ValueError):
        generate(order_count=0)


def test_synthetic_corpus_has_unique_metadata_and_revenue_definition():
    documents = list(Path("data/documents").glob("*.md"))
    assert 10 <= len(documents) <= 15
    ids = []
    for path in documents:
        text = path.read_text(encoding="utf-8")
        assert "Synthetic" in text
        assert "version: 1" in text
        ids.append(next(line for line in text.splitlines() if line.startswith("document_id:")))
    assert len(ids) == len(set(ids))
    policy = Path("data/documents/revenue-policy.md").read_text()
    assert "gross revenue - discounts - refunds" in policy
