"""Portable business schema; production permissions live in PostgreSQL bootstrap."""

from sqlalchemy import (
    CheckConstraint,
    Column,
    Date,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    MetaData,
    Numeric,
    String,
    Table,
    UniqueConstraint,
)

metadata = MetaData()
regions = Table(
    "regions",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("name", String(30), nullable=False, unique=True),
)
customers = Table(
    "customers",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("segment", String(20), nullable=False),
    CheckConstraint("segment IN ('consumer', 'business', 'enterprise')"),
)
products = Table(
    "products",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("name", String(80), nullable=False, unique=True),
    Column("category", String(30), nullable=False),
    Column("list_price", Numeric(12, 2), nullable=False),
    CheckConstraint("list_price > 0"),
)
orders = Table(
    "orders",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("customer_id", ForeignKey("customers.id"), nullable=False),
    Column("region_id", ForeignKey("regions.id"), nullable=False, index=True),
    Column("ordered_at", Date, nullable=False, index=True),
)
order_items = Table(
    "order_items",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("order_id", ForeignKey("orders.id"), nullable=False, index=True),
    Column("product_id", ForeignKey("products.id"), nullable=False, index=True),
    Column("quantity", Integer, nullable=False),
    Column("unit_price", Numeric(12, 2), nullable=False),
    Column("discount_amount", Numeric(12, 2), nullable=False),
    CheckConstraint("quantity > 0 AND unit_price > 0"),
    CheckConstraint("discount_amount >= 0 AND discount_amount <= quantity * unit_price"),
    UniqueConstraint("id", "quantity", "unit_price", "discount_amount"),
)
returns = Table(
    "returns",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("order_item_id", Integer, nullable=False, unique=True),
    # Composite FK and checks enforce original quantities, prices and discount basis.
    Column("sold_quantity", Integer, nullable=False),
    Column("unit_price", Numeric(12, 2), nullable=False),
    Column("discount_amount", Numeric(12, 2), nullable=False),
    Column("quantity", Integer, nullable=False),
    Column("refund_amount", Numeric(12, 2), nullable=False),
    ForeignKeyConstraint(
        ["order_item_id", "sold_quantity", "unit_price", "discount_amount"],
        [
            "order_items.id",
            "order_items.quantity",
            "order_items.unit_price",
            "order_items.discount_amount",
        ],
    ),
    CheckConstraint("quantity > 0 AND quantity <= sold_quantity"),
    CheckConstraint(
        "refund_amount = round((sold_quantity * unit_price - discount_amount) "
        "* quantity / (sold_quantity * 1.0), 2)"
    ),
)
sales_targets = Table(
    "sales_targets",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("region_id", ForeignKey("regions.id"), nullable=False),
    Column("month", Date, nullable=False),
    Column("target_amount", Numeric(14, 2), nullable=False),
    CheckConstraint("target_amount > 0"),
    UniqueConstraint("region_id", "month"),
)
