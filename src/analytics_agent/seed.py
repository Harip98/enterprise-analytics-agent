"""Deterministic synthetic retail data, with exact monetary arithmetic."""

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from random import Random
from typing import Any

from sqlalchemy import Engine, func, select

from analytics_agent.schema import metadata, order_items, returns

DATASET_VERSION = "retail-2024-v1"
CENT = Decimal("0.01")


def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass
class Dataset:
    tables: dict[str, list[dict[str, Any]]]

    def metrics(self) -> dict[str, str | int]:
        items = self.tables["order_items"]
        gross = sum((row["quantity"] * row["unit_price"] for row in items), Decimal(0))
        discounts = sum((row["discount_amount"] for row in items), Decimal(0))
        refunds = sum((row["refund_amount"] for row in self.tables["returns"]), Decimal(0))
        return {
            "dataset_version": DATASET_VERSION,
            "orders": len(self.tables["orders"]),
            "items": len(items),
            "gross_revenue": str(money(gross)),
            "discounts": str(money(discounts)),
            "refunds": str(money(refunds)),
            "net_revenue": str(money(gross - discounts - refunds)),
            "units_sold": sum(row["quantity"] for row in items),
            "units_returned": sum(row["quantity"] for row in self.tables["returns"]),
        }


def generate(seed: int = 42, order_count: int = 10_000) -> Dataset:
    if not 1 <= order_count <= 100_000:
        raise ValueError("order_count must be between 1 and 100000")
    rng = Random(seed)
    rows: dict[str, list[dict[str, Any]]] = {table.name: [] for table in metadata.sorted_tables}
    rows["regions"] = [
        {"id": i, "name": name} for i, name in enumerate(["North", "South", "East", "West"], 1)
    ]
    rows["customers"] = [
        {"id": i, "segment": rng.choice(["consumer", "business", "enterprise"])}
        for i in range(1, 501)
    ]
    catalogue = [
        ("Studio Headphones", "Electronics", "120.00"),
        ("Travel Speaker", "Electronics", "75.00"),
        ("Desk Lamp", "Home", "45.00"),
        ("Ergonomic Chair", "Home", "240.00"),
        ("Trail Backpack", "Outdoor", "90.00"),
        ("Steel Bottle", "Outdoor", "30.00"),
    ]
    rows["products"] = [
        {"id": i, "name": n, "category": c, "list_price": Decimal(p)}
        for i, (n, c, p) in enumerate(catalogue, 1)
    ]
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(366)]
    weights = [1.6 if d.month in (11, 12) else 1.0 for d in days]
    for order_id in range(1, order_count + 1):
        day = rng.choices(days, weights=weights, k=1)[0]
        # A designed West Q4 volume drop; no claim about a real business cause.
        region = rng.choices([1, 2, 3, 4], weights=[3, 2, 2, 0.7 if day.month >= 10 else 3])[0]
        rows["orders"].append(
            {
                "id": order_id,
                "customer_id": rng.randint(1, 500),
                "region_id": region,
                "ordered_at": day,
            }
        )
        for _ in range(rng.randint(1, 3)):
            product = rng.choices(
                rows["products"], weights=[2, 1, 1, 1, 3 if day.month >= 7 else 1, 2]
            )[0]
            quantity = rng.randint(1, 4)
            price = product["list_price"]
            discount = money(
                price * quantity * rng.choice([Decimal("0"), Decimal("0.05"), Decimal("0.10")])
            )
            item = {
                "id": len(rows["order_items"]) + 1,
                "order_id": order_id,
                "product_id": product["id"],
                "quantity": quantity,
                "unit_price": price,
                "discount_amount": discount,
            }
            rows["order_items"].append(item)
            if rng.random() < (0.12 if product["category"] == "Electronics" else 0.04):
                returned = rng.randint(1, quantity)
                rows["returns"].append(
                    {
                        "id": len(rows["returns"]) + 1,
                        "order_item_id": item["id"],
                        "sold_quantity": quantity,
                        "unit_price": price,
                        "discount_amount": discount,
                        "quantity": returned,
                        "refund_amount": money((quantity * price - discount) * returned / quantity),
                    }
                )
    for region in range(1, 5):
        for month in range(1, 13):
            rows["sales_targets"].append(
                {
                    "id": len(rows["sales_targets"]) + 1,
                    "region_id": region,
                    "month": date(2024, month, 1),
                    "target_amount": money(
                        Decimal("100000") * (Decimal("1.5") if month >= 11 else Decimal(1))
                    ),
                }
            )
    return Dataset(rows)


def seed_database(engine: Engine, dataset: Dataset) -> None:
    """Atomically replace only the seven managed tables, retaining grants/schema."""
    with engine.begin() as connection:
        for table in reversed(metadata.sorted_tables):
            connection.execute(table.delete())
        for table in metadata.sorted_tables:
            if dataset.tables[table.name]:
                connection.execute(table.insert(), dataset.tables[table.name])


def database_net_revenue(engine: Engine) -> Decimal:
    """Independent aggregate avoids fan-out when joining item and return rows."""
    with engine.connect() as connection:
        sales = connection.scalar(
            select(
                func.coalesce(
                    func.sum(
                        order_items.c.quantity * order_items.c.unit_price
                        - order_items.c.discount_amount
                    ),
                    0,
                )
            )
        )
        refunds = connection.scalar(select(func.coalesce(func.sum(returns.c.refund_amount), 0)))
    if sales is None or refunds is None:
        raise RuntimeError("Revenue aggregate unexpectedly returned NULL")
    return money(Decimal(sales) - Decimal(refunds))
