"""Comprehensive unit and CLI tests for agent-eval-harness."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from src.harness import (
    EvalCase,
    EvalSuite,
    format_markdown_report,
    run_suite,
    validate_json_schema,
)


class TestJsonSchemaValidation(unittest.TestCase):
    def test_validates_required_type_enum_and_min_length(self) -> None:
        schema = {
            "type": "object",
            "required": ["answer", "status", "tags"],
            "properties": {
                "answer": {"type": "string", "min_length": 5},
                "status": {"type": "string", "enum": ["ok", "warn"]},
                "tags": {
                    "type": "array",
                    "min_length": 1,
                    "items": {"type": "string", "min_length": 2},
                },
                "count": {"type": "integer"},
            },
        }

        self.assertEqual(
            validate_json_schema(
                {
                    "answer": "Valid response",
                    "status": "ok",
                    "tags": ["rag"],
                    "count": 3,
                },
                schema,
            ),
            [],
        )

        # Booleans must not satisfy integer/number in JSON Schema
        errors = validate_json_schema(
            {
                "answer": "hi",
                "status": "bad",
                "tags": ["x"],
                "count": True,
            },
            schema,
        )
        self.assertEqual(len(errors), 4)
        self.assertTrue(any("min_length" in e for e in errors))
        self.assertTrue(any("enum" in e for e in errors))
        self.assertTrue(any("$.tags[0]" in e for e in errors))
        self.assertTrue(any("$.count" in e for e in errors))

    def test_missing_required_keys(self) -> None:
        errors = validate_json_schema({}, {"type": "object", "required": ["answer"]})
        self.assertEqual(errors, ["$: missing required key 'answer'"])


class TestRunSuiteAndAssertions(unittest.TestCase):
    def test_passing_suite_metrics_and_json_string_output(self) -> None:
        cases = [
            EvalCase(
                case_id="case-1",
                prompt="Q1",
                json_schema={
                    "type": "object",
                    "required": ["summary"],
                    "properties": {"summary": {"type": "string", "min_length": 8}},
                },
                required_citations=["[doc#p1]", "[doc#p2]"],
                forbidden_terms=["secret-token"],
                max_latency_ms=200.0,
                max_cost_usd=0.01,
            ),
            EvalCase(
                case_id="case-2",
                prompt="Q2",
                required_citations=["pageindex://docs/guide/pages/3"],
                max_latency_ms=200.0,
                max_cost_usd=0.01,
            ),
        ]

        def agent_fn(case: EvalCase) -> dict:
            if case.case_id == "case-1":
                return {
                    "output": json.dumps({"summary": "Confirmed per [doc#p1]"}),
                    "citations": ["[doc#p2]"],
                    "latency_ms": 50.0,
                    "cost_usd": 0.0025,
                }
            return {
                "output": "See pageindex://docs/guide/pages/3 for specs.",
                "latency_ms": 120.0,
                "cost_usd": 0.0015,
            }

        report = run_suite(cases, agent_fn, suite_name="clean-run")
        self.assertEqual(report.total_cases, 2)
        self.assertEqual(report.passed_cases, 2)
        self.assertEqual(report.failed_cases, 0)
        self.assertEqual(report.pass_rate, 100.0)
        self.assertEqual(report.p95_latency_ms, 120.0)
        self.assertAlmostEqual(report.total_cost_usd, 0.004, places=6)

    def test_catches_schema_citation_forbidden_latency_and_cost_failures(self) -> None:
        suite = EvalSuite(
            name="regression-checks",
            cases=[
                EvalCase(
                    case_id="bad-json-string",
                    prompt="return json",
                    json_schema={"type": "object", "required": ["ok"]},
                ),
                EvalCase(
                    case_id="missing-citation-and-leaked-term",
                    prompt="cite source",
                    required_citations=["[doc#p5]"],
                    forbidden_terms=["ConfidentialLeak"],
                    max_latency_ms=100.0,
                    max_cost_usd=0.005,
                ),
                EvalCase(
                    case_id="crashes",
                    prompt="boom",
                ),
            ],
        )

        def failing_agent(case: EvalCase) -> dict:
            if case.case_id == "bad-json-string":
                return {"output": "{not valid json", "latency_ms": 10.0, "cost_usd": 0.001}
            if case.case_id == "missing-citation-and-leaked-term":
                return {
                    "output": "Unverified claim mentioning confidentialleak.",
                    "citations": ["[doc#p1]"],
                    "latency_ms": 250.0,
                    "cost_usd": 0.02,
                }
            raise RuntimeError("upstream timeout")

        report = suite.run(failing_agent)
        self.assertEqual(report.total_cases, 3)
        self.assertEqual(report.passed_cases, 0)
        self.assertEqual(report.failed_cases, 3)
        self.assertEqual(report.pass_rate, 0.0)

        case2_assertions = {
            a.name: a for a in report.case_reports[1].assertions
        }
        self.assertFalse(case2_assertions["required_citations"].passed)
        self.assertFalse(case2_assertions["forbidden_terms"].passed)
        self.assertFalse(case2_assertions["max_latency_ms"].passed)
        self.assertFalse(case2_assertions["max_cost_usd"].passed)
        self.assertIn("RuntimeError: upstream timeout", report.case_reports[2].error)

    def test_p95_latency_and_wall_clock_measurement(self) -> None:
        cases = [
            EvalCase(case_id=f"c-{i}", prompt="ping", max_latency_ms=500.0)
            for i in range(20)
        ]

        def agent_fn(case: EvalCase) -> dict:
            idx = int(case.case_id.split("-")[1])
            if idx == 0:
                time.sleep(0.002)
                return {"output": "ok"}  # exercise wall-clock measurement
            return {"output": "ok", "latency_ms": float(idx * 10)}

        report = run_suite(cases, agent_fn, suite_name="p95-check")
        self.assertEqual(report.passed_cases, 20)
        # 20 samples: 0.95 * 20 = 19th ordered element => 180.0ms (since c-0 wall clock < 10ms)
        self.assertEqual(report.p95_latency_ms, 180.0)

    def test_format_markdown_report_contains_summary_and_diagnostics(self) -> None:
        suite = EvalSuite(
            name="ci-summary",
            cases=[
                EvalCase(
                    case_id="pass-case",
                    prompt="p1",
                    max_cost_usd=0.01,
                ),
                EvalCase(
                    case_id="cost-breach",
                    prompt="p2",
                    max_cost_usd=0.001,
                ),
            ],
        )
        report = suite.run(
            lambda c: {
                "output": "done",
                "latency_ms": 42.0,
                "cost_usd": 0.0005 if c.case_id == "pass-case" else 0.004,
            }
        )
        md = format_markdown_report(report)
        self.assertIn("## Agent Eval Report: `ci-summary` (FAIL)", md)
        self.assertIn("**Pass Rate:** 50.00% (1/2)", md)
        self.assertIn("| `pass-case` | PASS |", md)
        self.assertIn("| `cost-breach` | FAIL |", md)
        self.assertIn("exceeded budget", md)


class TestCli(unittest.TestCase):
    def test_cli_demo_pass_and_fail_on_regression_exit_codes(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent

        demo_proc = subprocess.run(
            [sys.executable, "-m", "src.cli"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(demo_proc.returncode, 0)
        self.assertIn("rag-release-gate", demo_proc.stdout)
        self.assertIn("FAIL", demo_proc.stdout)

        gate_fail_proc = subprocess.run(
            [sys.executable, "-m", "src.cli", "--fail-on-regression"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(gate_fail_proc.returncode, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "report.json"
            gate_pass_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.cli",
                    "--mode",
                    "pass",
                    "--fail-on-regression",
                    "--json",
                    "--out",
                    str(out_file),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(gate_pass_proc.returncode, 0)
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["passed_cases"], 3)
            self.assertEqual(payload["failed_cases"], 0)


if __name__ == "__main__":
    unittest.main()
