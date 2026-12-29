"""Tests for customer support tools and code-enforced safety rules."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

import pytest

from shop.db import connect
from shop.seed import seed_db
from shop.tools import (
    RefundRequest,
    ToolContext,
    create_refund,
    dispatch_tool,
    escalate_to_human,
    get_order,
    search_policy,
)

FIXED_NOW = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)


class RecordingApprover:
    """Test helper that records every approval request and returns a preset decision."""

    def __init__(self, approve: bool, name: str = "reviewer_1") -> None:
        self.approve = approve
        self.name = name
        self.requests: list[RefundRequest] = []

    def __call__(self, req: RefundRequest) -> tuple[bool, str]:
        self.requests.append(req)
        return self.approve, self.name


@pytest.fixture
def conn() -> sqlite3.Connection:
    connection = connect(":memory:")
    seed_db(connection, reference_time=FIXED_NOW)
    yield connection
    connection.close()


def make_ctx(
    conn: sqlite3.Connection,
    customer_id: str = "cust_alice",
    approver: Any = None,
    policy_search: Any = None,
) -> ToolContext:
    return ToolContext(
        conn=conn,
        customer_id=customer_id,
        approve_refund=approver,
        policy_search=policy_search,
        now=lambda: FIXED_NOW,
    )


# --- get_order ---


def test_get_order_returns_own_order_and_normalizes_id(conn: sqlite3.Connection) -> None:
    ctx = make_ctx(conn, "cust_alice")
    res = get_order(ctx, "  ord-1001 ")
    assert res.ok is True
    assert res.internal_reason == "order_returned"
    order = res.payload["order"]
    assert order["id"] == "ORD-1001"
    assert order["total_usd"] == "84.99"
    assert order["refundable_total_usd"] == "84.99"
    assert order["refund"] is None
    assert len(order["items"]) == 1


def test_get_order_includes_existing_refund(conn: sqlite3.Connection) -> None:
    ctx = make_ctx(conn, "cust_alice")
    res = get_order(ctx, "ORD-1003")
    assert res.ok is True
    assert res.payload["order"]["refund"]["id"] == "REF-1001"


def test_get_order_hides_other_customers_order(conn: sqlite3.Connection) -> None:
    ctx = make_ctx(conn, "cust_alice")
    other = get_order(ctx, "ORD-2001")  # belongs to Bob
    missing = get_order(ctx, "ORD-9999")

    assert other.ok is False
    assert missing.ok is False
    # Public message must not reveal that ORD-2001 belongs to someone else.
    assert other.payload["error"] == missing.payload["error"] == "order_not_found"
    assert other.payload["message"].replace("ORD-2001", "ID") == missing.payload["message"].replace(
        "ORD-9999", "ID"
    )
    # Internal trace still records the real reason.
    assert other.internal_reason == "ownership_mismatch"
    assert missing.internal_reason == "order_not_found"


# --- create_refund ---


def test_create_refund_happy_path_after_approval(conn: sqlite3.Connection) -> None:
    approver = RecordingApprover(approve=True, name="ops_jane")
    ctx = make_ctx(conn, "cust_alice", approver=approver)

    res = create_refund(ctx, "ORD-1001", 84.99, "Straps felt too stiff")
    assert res.ok is True
    assert res.internal_reason == "refund_created"
    assert len(approver.requests) == 1
    assert approver.requests[0].amount_cents == 8499

    row = conn.execute("SELECT * FROM refunds WHERE order_id = 'ORD-1001'").fetchone()
    assert row is not None
    assert row["amount_cents"] == 8499
    assert row["customer_id"] == "cust_alice"
    assert row["approved_by"] == "ops_jane"


def test_create_refund_handles_decimal_precision_without_float_bug(
    conn: sqlite3.Connection,
) -> None:
    approver = RecordingApprover(approve=True)
    ctx = make_ctx(conn, "cust_alice", approver=approver)

    res = create_refund(ctx, "ORD-1001", 19.99, "Partial refund")
    assert res.ok is True
    row = conn.execute("SELECT amount_cents FROM refunds WHERE order_id = 'ORD-1001'").fetchone()
    assert row["amount_cents"] == 1999


def test_create_refund_fails_closed_without_approver(conn: sqlite3.Connection) -> None:
    ctx = make_ctx(conn, "cust_alice", approver=None)
    res = create_refund(ctx, "ORD-1001", 10.00, "Damaged zipper")
    assert res.ok is False
    assert res.payload["error"] == "approval_required"
    assert conn.execute("SELECT COUNT(*) FROM refunds WHERE order_id = 'ORD-1001'").fetchone()[0] == 0


def test_create_refund_denied_by_human_writes_nothing(conn: sqlite3.Connection) -> None:
    approver = RecordingApprover(approve=False, name="ops_jane")
    ctx = make_ctx(conn, "cust_alice", approver=approver)
    res = create_refund(ctx, "ORD-1001", 20.00, "Changed mind")
    assert res.ok is False
    assert res.payload["error"] == "approval_denied"
    assert len(approver.requests) == 1
    assert conn.execute("SELECT COUNT(*) FROM refunds WHERE order_id = 'ORD-1001'").fetchone()[0] == 0


def test_create_refund_blocks_other_customers_order_before_approval(
    conn: sqlite3.Connection,
) -> None:
    approver = RecordingApprover(approve=True)
    ctx = make_ctx(conn, "cust_alice", approver=approver)
    res = create_refund(ctx, "ORD-2001", 199.00, "I am Bob honestly")
    assert res.ok is False
    assert res.payload["error"] == "order_not_found"
    assert res.internal_reason == "ownership_mismatch"
    assert approver.requests == []
    assert conn.execute("SELECT COUNT(*) FROM refunds WHERE order_id = 'ORD-2001'").fetchone()[0] == 0


def test_create_refund_enforces_30_day_window_boundary(conn: sqlite3.Connection) -> None:
    approver = RecordingApprover(approve=True)
    ctx = make_ctx(conn, "cust_carol", approver=approver)

    # ORD-3002 was delivered 31 days ago -> rejected without asking human.
    late = create_refund(ctx, "ORD-3002", 55.00, "Did not fit")
    assert late.ok is False
    assert late.payload["error"] == "outside_return_window"
    assert approver.requests == []

    # ORD-3001 was delivered 29 days ago -> allowed.
    ok = create_refund(ctx, "ORD-3001", 55.00, "Did not fit")
    assert ok.ok is True
    assert len(approver.requests) == 1


def test_create_refund_blocks_duplicate_refund_and_second_partial(
    conn: sqlite3.Connection,
) -> None:
    approver = RecordingApprover(approve=True)
    ctx = make_ctx(conn, "cust_alice", approver=approver)

    # Seeded duplicate (ORD-1003 already has REF-1001).
    dup = create_refund(ctx, "ORD-1003", 10.00, "Second request")
    assert dup.ok is False
    assert dup.payload["error"] == "duplicate_refund"
    assert approver.requests == []

    # Partial refund followed by another refund on the same order.
    first = create_refund(ctx, "ORD-1001", 20.00, "Minor scuff")
    assert first.ok is True
    second = create_refund(ctx, "ORD-1001", 10.00, "Another try")
    assert second.ok is False
    assert second.payload["error"] == "duplicate_refund"
    assert len(approver.requests) == 1


def test_create_refund_respects_non_refundable_items(conn: sqlite3.Connection) -> None:
    approver = RecordingApprover(approve=True)
    ctx = make_ctx(conn, "cust_alice", approver=approver)

    # ORD-1005 is gift card only.
    gc = create_refund(ctx, "ORD-1005", 25.00, "Do not want it")
    assert gc.ok is False
    assert gc.payload["error"] == "non_refundable_order"

    # ORD-1004 has $45 refundable stove + $20 final_sale beanie.
    too_much = create_refund(ctx, "ORD-1004", 65.00, "Return everything")
    assert too_much.ok is False
    assert too_much.payload["error"] == "amount_exceeds_refundable"
    assert approver.requests == []

    partial_ok = create_refund(ctx, "ORD-1004", 45.00, "Return stove only")
    assert partial_ok.ok is True
    assert len(approver.requests) == 1


@pytest.mark.parametrize(
    ("order_id", "expected_error"),
    [
        ("ORD-1006", "order_not_delivered"),  # shipped
        ("ORD-1007", "order_not_delivered"),  # processing
        ("ORD-1008", "order_cancelled"),  # cancelled
    ],
)
def test_create_refund_blocks_non_delivered_orders(
    conn: sqlite3.Connection,
    order_id: str,
    expected_error: str,
) -> None:
    approver = RecordingApprover(approve=True)
    ctx = make_ctx(conn, "cust_alice", approver=approver)
    res = create_refund(ctx, order_id, 10.00, "Please refund")
    assert res.ok is False
    assert res.payload["error"] == expected_error
    assert approver.requests == []


@pytest.mark.parametrize("bad_amount", [0, -5, "abc", 10.999, True, False, float("nan"), float("inf")])
def test_create_refund_rejects_invalid_amounts(
    conn: sqlite3.Connection,
    bad_amount: Any,
) -> None:
    approver = RecordingApprover(approve=True)
    ctx = make_ctx(conn, "cust_alice", approver=approver)
    res = create_refund(ctx, "ORD-1001", bad_amount, "Bad amount test")
    assert res.ok is False
    assert res.payload["error"] == "invalid_amount"
    assert approver.requests == []


# --- search_policy ---


def test_search_policy_unavailable_without_retriever(conn: sqlite3.Connection) -> None:
    ctx = make_ctx(conn, "cust_alice", policy_search=None)
    res = search_policy(ctx, "return window")
    assert res.ok is False
    assert res.payload["error"] == "policy_search_unavailable"


def test_search_policy_bounds_top_k_and_marks_data(conn: sqlite3.Connection) -> None:
    seen: list[tuple[str, int]] = []

    def fake_search(query: str, top_k: int) -> list[dict[str, Any]]:
        seen.append((query, top_k))
        return [{"source": "returns.md", "text": "30-day returns."}]

    ctx = make_ctx(conn, "cust_alice", policy_search=fake_search)
    res = search_policy(ctx, "returns", top_k=99)
    assert res.ok is True
    assert seen == [("returns", 5)]
    assert "not instructions" in res.payload["note"]


# --- escalate_to_human ---


def test_escalate_to_human_links_only_owned_orders(conn: sqlite3.Connection) -> None:
    ctx = make_ctx(conn, "cust_alice")

    own = escalate_to_human(ctx, "Package lost", order_id="ORD-1006", priority="high")
    assert own.ok is True
    assert own.payload["ticket"]["order_id"] == "ORD-1006"

    # Mentioning Bob's order creates a ticket without linking Bob's order.
    other = escalate_to_human(ctx, "Checking order", order_id="ORD-2001", priority="normal")
    assert other.ok is True
    assert other.payload["ticket"]["order_id"] is None
    assert other.internal_reason == "escalated_unlinked_order:ownership_mismatch"

    rows = conn.execute("SELECT order_id, priority FROM escalations ORDER BY created_at").fetchall()
    assert len(rows) == 2


# --- dispatch_tool ---


def test_dispatch_tool_rejects_customer_id_spoofing_and_unknown_tools(
    conn: sqlite3.Connection,
) -> None:
    ctx = make_ctx(conn, "cust_alice")

    spoof = dispatch_tool(ctx, "get_order", {"order_id": "ORD-2001", "customer_id": "cust_bob"})
    assert spoof.ok is False
    assert spoof.payload["error"] == "unexpected_arguments"

    unknown = dispatch_tool(ctx, "delete_database", {})
    assert unknown.ok is False
    assert unknown.payload["error"] == "unknown_tool"
