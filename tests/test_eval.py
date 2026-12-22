import json
import sqlite3
from pathlib import Path

from eval.eval_runner import answer_matches, cost_usd, load_cases, p95_nearest_rank, same


ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_set_has_required_cases_and_capstone_questions():
    cases = load_cases()
    assert len(cases) >= 45
    assert len({case["id"] for case in cases}) == len(cases)
    counts = {part: sum(case["part"] == part for case in cases)
              for part in ("sql", "rag", "agent")}
    assert all(count >= 15 for count in counts.values())

    expected_capstone = [
        ("sql", "How many customers are there?"),
        ("sql", "What is the total revenue for 2024?"),
        ("sql", "Which country has the most orders?"),
        ("rag", "What is the annual leave entitlement?"),
        ("rag", "How do I claim travel expenses?"),
        ("rag", "What is the share price of Tesla today?"),
        ("agent", "Research vector databases and compare three approaches, citing sources."),
    ]
    for part, prompt in expected_capstone:
        key = "task" if part == "agent" else "question"
        assert any(case["part"] == part and case.get(key) == prompt for case in cases), prompt


def test_each_gold_sql_matches_its_checked_in_expected_value():
    db_path = ROOT / "kaveri.db"
    if not db_path.exists():
        return
    cases = json.loads((ROOT / "eval" / "test_set.json").read_text(encoding="utf-8-sig"))
    sql_cases = [case for case in cases if case["part"] == "sql"]
    with sqlite3.connect(db_path) as connection:
        for case in sql_cases:
            row = connection.execute(case["gold_sql"]).fetchone()
            assert row is not None and same(row[0], case["expected"]), case["id"]


def test_results_and_report_match_submission_contract():
    results = json.loads((ROOT / "eval" / "results.json").read_text(encoding="utf-8-sig"))
    cases = results["cases"]
    assert len(cases) >= 45
    trace_ids = [case.get("trace_id") for case in cases]
    assert all(isinstance(tid, str) and tid for tid in trace_ids)
    assert len(set(trace_ids)) == len(trace_ids)
    for case in cases:
        if case["part"] == "sql":
            assert "sql" in case and case["sql"]
            assert "answer_value" in case
            output = case.get("output") or {}
            assert "sql" not in output and "answer_value" not in output

    report = (ROOT / "eval" / "report.md").read_text(encoding="utf-8")
    assert "## Failures" in report
    assert "| part | cases | correctness | groundedness | avg_latency_ms | p95_latency_ms | total_cost_usd |" in report


def test_comparison_helpers():
    assert same(12.0, 12)
    assert not same(12.1, 12)
    assert answer_matches("2025-06-30", "June 30, 2025")
    assert p95_nearest_rank([10, 20, 30, 40, 50]) == 50
    assert cost_usd("qwen2.5:7b", 1000, 1000, local_ollama=True) == 0.0
