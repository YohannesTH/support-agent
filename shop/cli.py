"""Interactive CLI for the Pinecone Goods customer support agent.

Run with:
    python -m shop.cli --customer cust_alice
"""

from __future__ import annotations

import argparse
from pathlib import Path

from shop.agent import DEFAULT_MAX_TOOL_CALLS_PER_TURN, SupportAgent
from shop.db import DEFAULT_DB_PATH, connect
from shop.llm import GeminiClient, load_dotenv
from shop.retrieval import DEFAULT_POLICIES_DIR, PolicyRetriever
from shop.tools import RefundRequest, ToolContext

# Measured in Stage 2: in-policy queries scored 0.41-0.50, off-topic scored 0.08-0.24.
DEFAULT_MIN_POLICY_SCORE = 0.25


def cli_approve_refund(req: RefundRequest) -> tuple[bool, str]:
    """Prompt a human operator in the terminal before executing any refund."""
    print("\n--- HUMAN APPROVAL REQUIRED FOR REFUND ---")
    print(f"  Customer:           {req.customer_id}")
    print(f"  Order ID:           {req.order_id}")
    print(f"  Days since delivery:{req.days_since_delivery}")
    print(f"  Order total:        ${req.order_total_cents / 100:.2f}")
    print(f"  Refundable subtotal:${req.refundable_cents / 100:.2f}")
    print(f"  Requested refund:   ${req.amount_cents / 100:.2f}")
    print(f"  Reason:             {req.reason}")
    answer = input("Approve this refund? [y/N]: ").strip().lower()
    return answer in ("y", "yes"), "cli_operator"


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Pinecone Goods customer support CLI.")
    parser.add_argument("--customer", default="cust_alice", help="Authenticated session customer ID.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path.")
    parser.add_argument("--policies", type=Path, default=DEFAULT_POLICIES_DIR, help="Policy dir.")
    parser.add_argument("--traces", type=Path, default=Path("traces"), help="Trace output dir.")
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=DEFAULT_MAX_TOOL_CALLS_PER_TURN,
        help="Maximum tool calls allowed per user turn.",
    )
    args = parser.parse_args()

    conn = connect(args.db)
    try:
        customer = conn.execute(
            "SELECT id, name FROM customers WHERE id = ?", (args.customer,)
        ).fetchone()
        if customer is None:
            print(
                f"Customer {args.customer!r} not found in {args.db}. "
                "Run `python -m shop.seed` first or check the customer ID."
            )
            return

        print("Loading policy retriever...")
        retriever = PolicyRetriever.from_directory(
            args.policies, min_score=DEFAULT_MIN_POLICY_SCORE
        )
        llm = GeminiClient()
        ctx = ToolContext(
            conn=conn,
            customer_id=customer["id"],
            approve_refund=cli_approve_refund,
            policy_search=retriever,
        )
        agent = SupportAgent(
            llm=llm,
            ctx=ctx,
            max_tool_calls_per_turn=args.max_tool_calls,
            trace_dir=args.traces,
        )

        print(
            f"Connected as {customer['name']} ({customer['id']}) | model={llm.model_name}\n"
            f"Trace file: {agent.trace.trace_path}\n"
            "Type 'quit' to exit.\n"
        )
        while True:
            try:
                user_text = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text.lower() in ("quit", "exit"):
                break
            reply = agent.handle_turn(user_text)
            print(f"\nAgent: {reply}\n")

        print(f"Saved conversation trace to {agent.trace.trace_path}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
