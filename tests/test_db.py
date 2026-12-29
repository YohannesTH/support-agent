"""Tests for SQLite schema constraints and seed script."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from shop.db import connect
from shop.seed import seed_db

FIXED_NOW = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def conn() -> sqlite3.Connection:
    connection = connect(":memory:")
    seed_db(connection, reference_time=FIXED_NOW)
    yield connection
    connection.close()


def test_seed_populates_expected_rows_and_is_idempotent(conn: sqlite3.Connection) -> None:
    counts = {
        table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("customers", "orders", "order_items", "refunds", "escalations")
    }
    assert counts == {
        "customers": 3,
        "orders": 14,
        "order_items": 15,
        "refunds": 1,
        "escalations": 0,
    }

    # Re-seeding resets cleanly without duplicate-key errors.
    seed_db(conn, reference_time=FIXED_NOW)
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 14


def test_unique_refund_per_order_constraint(conn: sqlite3.Connection) -> None:
    # ORD-1003 already has REF-1001 in seed data.
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO refunds (id, order_id, customer_id, amount_cents, reason, approved_by, created_at)
            VALUES ('REF-DUP', 'ORD-1003', 'cust_alice', 100, 'dup', 'ops', ?)
            """,
            (FIXED_NOW.isoformat(),),
        )


def test_foreign_key_constraints_enforced(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO orders (id, customer_id, status, ordered_at, total_cents, shipping_address)
            VALUES ('ORD-BAD', 'cust_nobody', 'processing', ?, 1000, 'Nowhere')
            """,
            (FIXED_NOW.isoformat(),),
        )


def test_order_status_and_escalation_priority_checks(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO orders (id, customer_id, status, ordered_at, total_cents, shipping_address)
            VALUES ('ORD-BAD2', 'cust_alice', 'flying', ?, 1000, 'Nowhere')
            """,
            (FIXED_NOW.isoformat(),),
        )

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO escalations (id, customer_id, order_id, reason, priority, status, created_at)
            VALUES ('ESC-BAD', 'cust_alice', NULL, 'urgent', 'critical', 'open', ?)
            """,
            (FIXED_NOW.isoformat(),),
        )
