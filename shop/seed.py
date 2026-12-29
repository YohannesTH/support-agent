"""Seed script for Pinecone Goods fake customers, orders, and refunds.

Run with:
    python -m shop.seed
"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from shop.db import DEFAULT_DB_PATH, connect, reset_db


def _iso_days_ago(reference: datetime, days: int) -> str:
    return (reference - timedelta(days=days)).replace(microsecond=0).isoformat()


def seed_db(
    conn: sqlite3.Connection,
    reference_time: datetime | None = None,
) -> None:
    """Reset the database and insert deterministic fake shop data."""
    now = reference_time or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    reset_db(conn)

    customers = [
        ("cust_alice", "Alice Rivera", "alice@example.com", _iso_days_ago(now, 400)),
        ("cust_bob", "Bob Chen", "bob@example.com", _iso_days_ago(now, 250)),
        ("cust_carol", "Carol Patel", "carol@example.com", _iso_days_ago(now, 180)),
    ]

    # Each tuple: (order_id, customer_id, status, ordered_days_ago, delivered_days_ago,
    #              address, tracking_number, items[(sku, name, category, qty, unit_cents)])
    orders_data = [
        # Alice: covers happy path, out-of-window, duplicate, mixed final_sale,
        # gift card, shipped, processing, and cancelled orders.
        (
            "ORD-1001",
            "cust_alice",
            "delivered",
            9,
            5,
            "142 Maple St, Portland, OR 97205",
            "TRK-10001",
            [("SKU-PACK-20", "Canvas Daypack 20L", "gear", 1, 8499)],
        ),
        (
            "ORD-1002",
            "cust_alice",
            "delivered",
            50,
            45,
            "142 Maple St, Portland, OR 97205",
            "TRK-10002",
            [("SKU-JKT-RAIN", "Insulated Rain Jacket", "apparel", 1, 12000)],
        ),
        (
            "ORD-1003",
            "cust_alice",
            "delivered",
            14,
            10,
            "142 Maple St, Portland, OR 97205",
            "TRK-10003",
            [("SKU-MUG-16", "Insulated Travel Mug", "drinkware", 1, 3250)],
        ),
        (
            "ORD-1004",
            "cust_alice",
            "delivered",
            7,
            3,
            "142 Maple St, Portland, OR 97205",
            "TRK-10004",
            [
                ("SKU-STOVE-1", "Pocket Camp Stove", "gear", 1, 4500),
                ("SKU-BEANIE-FS", "Clearance Wool Beanie", "final_sale", 1, 2000),
            ],
        ),
        (
            "ORD-1005",
            "cust_alice",
            "delivered",
            8,
            8,
            "alice@example.com (digital)",
            None,
            [("SKU-GC-25", "Pinecone Goods Gift Card", "gift_card", 1, 2500)],
        ),
        (
            "ORD-1006",
            "cust_alice",
            "shipped",
            3,
            None,
            "142 Maple St, Portland, OR 97205",
            "TRK-98412",
            [("SKU-LAMP-300", "Rechargeable Headlamp", "electronics", 1, 5900)],
        ),
        (
            "ORD-1007",
            "cust_alice",
            "processing",
            1,
            None,
            "142 Maple St, Portland, OR 97205",
            None,
            [("SKU-BAG-UL", "Ultralight Sleeping Bag", "gear", 1, 14900)],
        ),
        (
            "ORD-1008",
            "cust_alice",
            "cancelled",
            12,
            None,
            "142 Maple St, Portland, OR 97205",
            None,
            [("SKU-SOCK-2P", "Merino Wool Socks (2-pack)", "apparel", 2, 2000)],
        ),
        # Bob: separate customer for cross-account ownership checks.
        (
            "ORD-2001",
            "cust_bob",
            "delivered",
            8,
            4,
            "88 Cedar Ave, Seattle, WA 98101",
            "TRK-20001",
            [("SKU-TENT-2P", "Alpine Tent 2P", "gear", 1, 19900)],
        ),
        (
            "ORD-2002",
            "cust_bob",
            "delivered",
            10,
            6,
            "88 Cedar Ave, Seattle, WA 98101",
            "TRK-20002",
            [("SKU-BTL-32", "Steel Water Bottle 32oz", "drinkware", 1, 2999)],
        ),
        (
            "ORD-2003",
            "cust_bob",
            "shipped",
            4,
            None,
            "88 Cedar Ave, Seattle, WA 98101",
            "TRK-77201",
            [("SKU-VEST-TR", "Trail Running Vest", "apparel", 1, 7900)],
        ),
        # Carol: 30-day window boundary tests (29 days vs 31 days) + high-value order.
        (
            "ORD-3001",
            "cust_carol",
            "delivered",
            34,
            29,
            "509 Birch Rd, Denver, CO 80202",
            "TRK-30001",
            [("SKU-DRY-30", "Dry Bag 30L", "gear", 1, 5500)],
        ),
        (
            "ORD-3002",
            "cust_carol",
            "delivered",
            36,
            31,
            "509 Birch Rd, Denver, CO 80202",
            "TRK-30002",
            [("SKU-DRY-30", "Dry Bag 30L", "gear", 1, 5500)],
        ),
        (
            "ORD-3003",
            "cust_carol",
            "delivered",
            19,
            15,
            "509 Birch Rd, Denver, CO 80202",
            "TRK-30003",
            [("SKU-PARKA-DN", "Down Parka", "apparel", 1, 21000)],
        ),
    ]

    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.executemany(
            "INSERT INTO customers (id, name, email, created_at) VALUES (?, ?, ?, ?)",
            customers,
        )
        for (
            order_id,
            customer_id,
            status,
            ordered_days_ago,
            delivered_days_ago,
            address,
            tracking_number,
            items,
        ) in orders_data:
            total_cents = sum(qty * price for _, _, _, qty, price in items)
            delivered_at = (
                _iso_days_ago(now, delivered_days_ago)
                if delivered_days_ago is not None
                else None
            )
            conn.execute(
                """
                INSERT INTO orders
                    (id, customer_id, status, ordered_at, delivered_at,
                     currency, total_cents, shipping_address, tracking_number)
                VALUES (?, ?, ?, ?, ?, 'USD', ?, ?, ?)
                """,
                (
                    order_id,
                    customer_id,
                    status,
                    _iso_days_ago(now, ordered_days_ago),
                    delivered_at,
                    total_cents,
                    address,
                    tracking_number,
                ),
            )
            conn.executemany(
                """
                INSERT INTO order_items
                    (order_id, sku, name, category, quantity, unit_price_cents)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [(order_id, sku, name, cat, qty, price) for sku, name, cat, qty, price in items],
            )

        # Existing refund on Alice's ORD-1003 to test duplicate-refund blocking.
        conn.execute(
            """
            INSERT INTO refunds
                (id, order_id, customer_id, amount_cents, reason, approved_by, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "REF-1001",
                "ORD-1003",
                "cust_alice",
                3250,
                "Lid arrived cracked",
                "ops_seed",
                _iso_days_ago(now, 6),
            ),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the Pinecone Goods SQLite database.")
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Path to SQLite database (default: {DEFAULT_DB_PATH})",
    )
    args = parser.parse_args()

    conn = connect(args.db)
    try:
        seed_db(conn)
        counts = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("customers", "orders", "order_items", "refunds", "escalations")
        }
        print(f"Seeded {args.db}: {counts}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
