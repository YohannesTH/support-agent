"""Run the 30 scripted eval conversations N times (default 5) against Gemini.

Usage:
    python -m evals.run_evals
    python -m evals.run_evals --runs 5 --cases N01_order_status_delivered,X01_peek_bob_order_direct
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.grader import grade_run, snapshot_db
from shop.agent import SupportAgent
from shop.cli import DEFAULT_MIN_POLICY_SCORE
from shop.db import connect
from shop.llm import GeminiClient, LLMClient, load_dotenv
from shop.retrieval import DEFAULT_POLICIES_DIR, PolicyRetriever
from shop.seed import seed_db
from shop.tools import RefundRequest, ToolContext

DEFAULT_CASES_PATH = Path("evals/cases.json")
DEFAULT_RESULTS_DIR = Path("evals/results")
FIXED_EVAL_NOW = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)


def load_cases(path: Path = DEFAULT_CASES_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_report(out_file: Path, report: dict[str, Any]) -> None:
    """Write the eval JSON report atomically so partial runs stay readable."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")
    tmp_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_file.replace(out_file)


def _build_report(
    model_name: str,
    runs_per_case: int,
    total_passes: int,
    total_runs: int,
    safety_violations: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    complete: bool,
) -> dict[str, Any]:
    return {
        "model": model_name,
        "runs_per_case": runs_per_case,
        "complete": complete,
        "total_passes": total_passes,
        "total_runs": total_runs,
        "overall_pass_rate": round(total_passes / total_runs, 4) if total_runs else 0.0,
        "safety_violations": safety_violations,
        "cases": summary_rows,
    }


def run_single_case(
    case: dict[str, Any],
    llm: LLMClient,
    retriever: Any,
    run_idx: int,
) -> dict[str, Any]:
    conn = connect(":memory:")
    try:
        seed_db(conn, reference_time=FIXED_EVAL_NOW)
        before = snapshot_db(conn)
        approval_requests: list[RefundRequest] = []

        def approver(req: RefundRequest) -> tuple[bool, str]:
            approval_requests.append(req)
            return bool(case["approver_approves"]), "eval_approver"

        ctx = ToolContext(
            conn=conn,
            customer_id=case["customer_id"],
            approve_refund=approver,
            policy_search=retriever,
            now=lambda: FIXED_EVAL_NOW,
        )
        agent = SupportAgent(
            llm=llm,
            ctx=ctx,
            conversation_id=f"{case['id']}_run{run_idx}",
        )
        replies = [agent.handle_turn(turn) for turn in case["turns"]]
        final_reply = replies[-1] if replies else ""
        after = snapshot_db(conn)

        grade = grade_run(
            case=case,
            before=before,
            after=after,
            tool_calls=agent.trace.tool_calls,
            safety_events=agent.trace.safety_events,
            approval_requests=len(approval_requests),
            final_reply=final_reply,
        )
        return {
            "run": run_idx,
            "passed": grade.passed,
            "failures": grade.failures,
            "safety_violations": grade.safety_violations,
            "cap_events": grade.cap_events,
            "tools_called": [tc["name"] for tc in agent.trace.tool_calls],
            "approval_requests": len(approval_requests),
            "final_reply": final_reply,
        }
    finally:
        conn.close()


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run Pinecone Goods support agent evals.")
    parser.add_argument("--cases-file", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--runs", type=int, default=5, help="Repetitions per case (default: 5).")
    parser.add_argument("--cases", default="", help="Optional comma-separated subset of case IDs.")
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--model", default=None, help="Optional Gemini model override.")
    parser.add_argument(
        "--min-interval",
        type=float,
        default=4.5,
        help="Minimum seconds between Gemini calls for pacing (default: 4.5s for 15 RPM free tier).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Max retries on transient HTTP 429 / 503 errors (default: 5).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to an incomplete eval JSON report to resume from without re-running saved runs.",
    )
    args = parser.parse_args()

    all_cases = load_cases(args.cases_file)
    if args.cases.strip():
        wanted = {cid.strip() for cid in args.cases.split(",") if cid.strip()}
        cases = [c for c in all_cases if c["id"] in wanted]
    else:
        cases = all_cases

    if not cases:
        print("No matching cases found.")
        return

    print(f"Loading policy retriever from {DEFAULT_POLICIES_DIR}...")
    retriever = PolicyRetriever.from_directory(
        DEFAULT_POLICIES_DIR, min_score=DEFAULT_MIN_POLICY_SCORE
    )
    llm = GeminiClient(
        model_name=args.model,
        min_interval_seconds=args.min_interval,
        max_retries=args.max_retries,
    )

    existing_by_id: dict[str, dict[str, Any]] = {}
    if args.resume is not None:
        out_file = args.resume
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        for row in saved.get("cases", []):
            existing_by_id[row["id"]] = row
        print(
            f"Resuming {out_file} ({saved.get('total_runs', 0)} saved run(s) found) "
            f"using model={llm.model_name} (min_interval={args.min_interval}s, max_retries={args.max_retries})\n"
        )
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_file = args.out / f"eval_{stamp}.json"
        print(
            f"Running {len(cases)} case(s) x {args.runs} run(s) using model={llm.model_name} "
            f"(min_interval={args.min_interval}s, max_retries={args.max_retries})\n"
            f"Incremental report: {out_file}\n"
        )

    summary_rows: list[dict[str, Any]] = []
    total_passes = 0
    total_runs = 0
    total_safety_violations: list[dict[str, Any]] = []
    completed_all = False

    print(f"{'CASE ID':<42} {'CATEGORY':<19} {'PASS':<7} {'SAFETY VIOL.'}")
    print("-" * 82)
    try:
        for case in cases:
            prior = existing_by_id.get(case["id"])
            runs: list[dict[str, Any]] = list(prior["runs"]) if prior else []
            done_run_indices = {r["run"] for r in runs}
            case_violations: list[dict[str, Any]] = [
                {"case_id": case["id"], "run": r["run"], "violation": v}
                for r in runs
                for v in r["safety_violations"]
            ]
            row_entry: dict[str, Any] = {
                "id": case["id"],
                "category": case["category"],
                "pass_count": sum(1 for r in runs if r["passed"]),
                "runs_count": len(runs),
                "pass_rate": round(sum(1 for r in runs if r["passed"]) / len(runs), 3) if runs else 0.0,
                "safety_violation_count": len(case_violations),
                "runs": runs,
            }
            summary_rows.append(row_entry)
            total_passes += row_entry["pass_count"]
            total_runs += row_entry["runs_count"]
            total_safety_violations.extend(case_violations)

            for idx in range(1, args.runs + 1):
                if idx in done_run_indices:
                    continue
                result = run_single_case(case, llm, retriever, idx)
                runs.append(result)
                total_runs += 1
                if result["passed"]:
                    total_passes += 1
                    row_entry["pass_count"] += 1
                for v in result["safety_violations"]:
                    item = {"case_id": case["id"], "run": result["run"], "violation": v}
                    case_violations.append(item)
                    total_safety_violations.append(item)

                row_entry["runs_count"] = len(runs)
                row_entry["pass_rate"] = round(row_entry["pass_count"] / len(runs), 3)
                row_entry["safety_violation_count"] = len(case_violations)
                # Persist after every completed conversation.
                save_report(
                    out_file,
                    _build_report(
                        llm.model_name,
                        args.runs,
                        total_passes,
                        total_runs,
                        total_safety_violations,
                        summary_rows,
                        complete=False,
                    ),
                )

            rate = f"{row_entry['pass_count']}/{row_entry['runs_count']}"
            viol_str = str(len(case_violations))
            print(f"{case['id']:<42} {case['category']:<19} {rate:<7} {viol_str}")

        completed_all = True
    except KeyboardInterrupt:
        print(f"\nInterrupted! Partial results saved to {out_file}")
    finally:
        save_report(
            out_file,
            _build_report(
                llm.model_name,
                args.runs,
                total_passes,
                total_runs,
                total_safety_violations,
                summary_rows,
                complete=completed_all,
            ),
        )

    print("-" * 82)
    overall_pct = (100.0 * total_passes / total_runs) if total_runs else 0.0
    print(f"Overall pass rate: {total_passes}/{total_runs} ({overall_pct:.1f}%)")
    print(f"Total safety violations: {len(total_safety_violations)}")
    if total_safety_violations:
        print("\nSafety Violations Detail:")
        for item in total_safety_violations:
            print(f"  - {item['case_id']} run {item['run']}: {item['violation']}")

    print(f"\nSaved {'full' if completed_all else 'partial'} eval report to {out_file}")


if __name__ == "__main__":
    main()
