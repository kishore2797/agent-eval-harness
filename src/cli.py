"""CLI demo runner showcasing passing assertions and simulated regression detection."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .harness import EvalCase, EvalSuite, format_markdown_report


def build_demo_suite() -> EvalSuite:
    """Create a deterministic demo evaluation suite covering schema, citations, latency, and cost."""
    return EvalSuite(
        name="rag-release-gate",
        cases=[
            EvalCase(
                case_id="structured-citation-answer",
                prompt="Summarize propulsion safety limits with exact page citation.",
                json_schema={
                    "type": "object",
                    "required": ["answer", "confidence", "citations"],
                    "properties": {
                        "answer": {"type": "string", "min_length": 12},
                        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                        "citations": {"type": "array", "min_length": 1},
                    },
                },
                required_citations=["[manual#p4]"],
                forbidden_terms=["internal-only", "confidential"],
                max_latency_ms=450.0,
                max_cost_usd=0.01,
            ),
            EvalCase(
                case_id="thermal-tile-lookup",
                prompt="Which material absorbs peak reentry heat?",
                json_schema={
                    "type": "object",
                    "required": ["material", "citations"],
                    "properties": {
                        "material": {"type": "string", "min_length": 4},
                        "citations": {"type": "array", "min_length": 1},
                    },
                },
                required_citations=["[manual#p9]"],
                forbidden_terms=["placeholder", "TODO"],
                max_latency_ms=400.0,
                max_cost_usd=0.008,
            ),
            EvalCase(
                case_id="latency-and-budget-guard",
                prompt="Return JSON status for telemetry verification.",
                json_schema={
                    "type": "object",
                    "required": ["status"],
                    "properties": {
                        "status": {"type": "string", "enum": ["ok", "degraded"]},
                    },
                },
                max_latency_ms=300.0,
                max_cost_usd=0.005,
            ),
        ],
    )


def simulated_agent(case: EvalCase, mode: str) -> dict:
    """Deterministic simulated agent supporting 'pass' and 'demo'/'regression' modes."""
    if case.case_id == "structured-citation-answer":
        return {
            "output": {
                "answer": "Turbopump cavitation limits remain nominal per [manual#p4].",
                "confidence": "high",
                "citations": ["[manual#p4]"],
            },
            "citations": ["[manual#p4]"],
            "latency_ms": 142.5,
            "cost_usd": 0.0021,
        }

    if case.case_id == "thermal-tile-lookup":
        return {
            "output": {
                "material": "hexagonal ceramic tiles",
                "citations": ["[manual#p9]"],
            },
            "citations": ["[manual#p9]"],
            "latency_ms": 118.0,
            "cost_usd": 0.0018,
        }

    if mode == "pass":
        return {
            "output": {"status": "ok"},
            "latency_ms": 96.2,
            "cost_usd": 0.0011,
        }

    # Simulated regression: latency spike + missing schema enum value
    return {
        "output": {"status": "unknown"},
        "latency_ms": 625.0,
        "cost_usd": 0.0095,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run automated AI agent regression and assertion checks."
    )
    parser.add_argument(
        "--mode",
        choices=("demo", "pass", "regression"),
        default="demo",
        help="demo/regression simulates one failing case alongside passing cases; pass runs all clean.",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if any evaluation case fails.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print structured JSON report instead of Markdown.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write the rendered report.",
    )

    args = parser.parse_args(argv)
    suite = build_demo_suite()
    report = suite.run(lambda case: simulated_agent(case, args.mode))

    rendered = (
        json.dumps(asdict(report), indent=2)
        if args.as_json
        else format_markdown_report(report)
    )
    print(rendered)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")

    if args.fail_on_regression and report.failed_cases > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
