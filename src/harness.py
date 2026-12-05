"""Core assertion, latency/cost tracking, and reporting engine for agent evaluations."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import time
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class AssertionResult:
    """Result of evaluating a single assertion on an agent output."""

    name: str
    passed: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalCase:
    """Single evaluation case with expected schema, citations, and SLA budgets."""

    case_id: str
    prompt: str
    input_data: dict[str, Any] | None = None
    json_schema: dict[str, Any] | None = None
    required_citations: tuple[str, ...] | list[str] = ()
    forbidden_terms: tuple[str, ...] | list[str] = ()
    max_latency_ms: float | None = None
    max_cost_usd: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseReport:
    """Execution outcome and assertion diagnostics for one EvalCase."""

    case_id: str
    passed: bool
    latency_ms: float
    cost_usd: float
    assertions: list[AssertionResult]
    error: str | None = None
    output: Any = None


@dataclass
class SuiteReport:
    """Aggregated evaluation suite summary and per-case reports."""

    suite_name: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    p95_latency_ms: float
    total_cost_usd: float
    case_reports: list[CaseReport]


def _matches_json_type(value: Any, expected_type: str) -> bool:
    """Check Python value against JSON Schema primitive/container type names."""
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "null":
        return value is None
    raise ValueError(f"Unsupported JSON schema type: {expected_type!r}")


def validate_json_schema(
    value: Any,
    schema: dict[str, Any],
    path: str = "$",
) -> list[str]:
    """Validate a Python object against a subset of JSON Schema.

    Supports `type`, `required`, `enum`, `min_length` / `minLength`,
    `max_length` / `maxLength`, `properties`, and `items`.
    Returns a list of human-readable validation error strings (empty when valid).
    """
    errors: list[str] = []

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = (
            expected_type if isinstance(expected_type, list) else [expected_type]
        )
        if not any(_matches_json_type(value, t) for t in allowed_types):
            errors.append(
                f"{path}: expected type {expected_type!r}, got {type(value).__name__}"
            )
            return errors

    if "enum" in schema:
        allowed = schema["enum"]
        if value not in allowed:
            errors.append(f"{path}: value {value!r} not in enum {allowed!r}")

    min_length = schema.get("min_length", schema.get("minLength"))
    if min_length is not None and isinstance(value, (str, list, dict)):
        if len(value) < min_length:
            errors.append(
                f"{path}: length {len(value)} is less than min_length {min_length}"
            )

    max_length = schema.get("max_length", schema.get("maxLength"))
    if max_length is not None and isinstance(value, (str, list, dict)):
        if len(value) > max_length:
            errors.append(
                f"{path}: length {len(value)} exceeds max_length {max_length}"
            )

    if isinstance(value, dict):
        required_keys = schema.get("required", [])
        for key in required_keys:
            if key not in value:
                errors.append(f"{path}: missing required key {key!r}")

        properties = schema.get("properties", {})
        for prop_key, prop_schema in properties.items():
            if prop_key in value:
                errors.extend(
                    validate_json_schema(
                        value[prop_key], prop_schema, f"{path}.{prop_key}"
                    )
                )

    if isinstance(value, list) and "items" in schema:
        item_schema = schema["items"]
        for idx, item in enumerate(value):
            errors.extend(
                validate_json_schema(item, item_schema, f"{path}[{idx}]")
            )

    return errors


def _extract_response_envelope(
    raw_result: Any, measured_latency_ms: float
) -> tuple[Any, str, list[str], float, float]:
    """Normalize diverse agent_fn return shapes into a unified envelope."""
    if isinstance(raw_result, dict):
        output = raw_result.get("output", raw_result)
        text = raw_result.get("text")
        if text is None:
            text = (
                output
                if isinstance(output, str)
                else json.dumps(output, ensure_ascii=False, sort_keys=True)
            )
        raw_citations = raw_result.get("citations") or []
        citations = [str(c) for c in raw_citations]
        latency_ms = float(raw_result.get("latency_ms", measured_latency_ms))
        cost_usd = float(raw_result.get("cost_usd", 0.0))
        return output, str(text), citations, latency_ms, cost_usd

    text = raw_result if isinstance(raw_result, str) else json.dumps(raw_result)
    return raw_result, text, [], measured_latency_ms, 0.0


def _evaluate_json_schema(output: Any, schema: dict[str, Any]) -> AssertionResult:
    """Validate structured output (or JSON-encoded string) against schema."""
    candidate = output
    if isinstance(output, str):
        try:
            candidate = json.loads(output)
        except json.JSONDecodeError as exc:
            return AssertionResult(
                name="json_schema",
                passed=False,
                message=f"Output is not valid JSON: {exc.msg}",
            )

    errors = validate_json_schema(candidate, schema)
    if errors:
        return AssertionResult(
            name="json_schema",
            passed=False,
            message="; ".join(errors),
            details={"errors": errors},
        )
    return AssertionResult(
        name="json_schema",
        passed=True,
        message="Output satisfies JSON schema",
    )


def _evaluate_citations(
    required_citations: Iterable[str],
    text: str,
    citations: list[str],
) -> AssertionResult:
    """Verify every required citation appears in structured citations or response text."""
    required = list(required_citations)
    citation_blob = "\n".join(citations)
    missing = [
        cite
        for cite in required
        if cite not in citations and cite not in citation_blob and cite not in text
    ]
    if missing:
        return AssertionResult(
            name="required_citations",
            passed=False,
            message=f"Missing required citations: {', '.join(missing)}",
            details={"missing": missing},
        )
    return AssertionResult(
        name="required_citations",
        passed=True,
        message=f"All {len(required)} required citation(s) present",
    )


def _evaluate_forbidden_terms(
    forbidden_terms: Iterable[str],
    text: str,
) -> AssertionResult:
    """Check response text for forbidden/leaked terms (case-insensitive)."""
    lowered = text.lower()
    hits = [term for term in forbidden_terms if term.lower() in lowered]
    if hits:
        return AssertionResult(
            name="forbidden_terms",
            passed=False,
            message=f"Forbidden term(s) detected: {', '.join(hits)}",
            details={"matched": hits},
        )
    return AssertionResult(
        name="forbidden_terms",
        passed=True,
        message="Zero forbidden terms detected",
    )


def _compute_p95(latencies: list[float]) -> float:
    """Compute nearest-rank 95th percentile latency in milliseconds."""
    if not latencies:
        return 0.0
    ordered = sorted(latencies)
    rank = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[rank], 3)


def run_suite(
    cases: Iterable[EvalCase],
    agent_fn: Callable[[EvalCase], Any],
    suite_name: str = "default",
) -> SuiteReport:
    """Execute evaluation cases through `agent_fn` and aggregate pass/latency/cost metrics."""
    case_list = list(cases)
    case_reports: list[CaseReport] = []

    for case in case_list:
        started = time.perf_counter()
        try:
            raw_result = agent_fn(case)
            measured_ms = (time.perf_counter() - started) * 1000.0
        except Exception as exc:
            measured_ms = (time.perf_counter() - started) * 1000.0
            case_reports.append(
                CaseReport(
                    case_id=case.case_id,
                    passed=False,
                    latency_ms=round(measured_ms, 3),
                    cost_usd=0.0,
                    assertions=[
                        AssertionResult(
                            name="agent_execution",
                            passed=False,
                            message=f"Unhandled exception: {type(exc).__name__}: {exc}",
                        )
                    ],
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        output, text, citations, latency_ms, cost_usd = _extract_response_envelope(
            raw_result, measured_ms
        )
        assertions: list[AssertionResult] = []

        if case.json_schema is not None:
            assertions.append(_evaluate_json_schema(output, case.json_schema))

        if case.required_citations:
            assertions.append(
                _evaluate_citations(case.required_citations, text, citations)
            )

        if case.forbidden_terms:
            assertions.append(
                _evaluate_forbidden_terms(case.forbidden_terms, text)
            )

        if case.max_latency_ms is not None:
            passed_latency = latency_ms <= case.max_latency_ms
            assertions.append(
                AssertionResult(
                    name="max_latency_ms",
                    passed=passed_latency,
                    message=(
                        f"Latency {latency_ms:.2f}ms <= {case.max_latency_ms:.2f}ms"
                        if passed_latency
                        else f"Latency {latency_ms:.2f}ms exceeded ceiling {case.max_latency_ms:.2f}ms"
                    ),
                )
            )

        if case.max_cost_usd is not None:
            passed_cost = cost_usd <= case.max_cost_usd
            assertions.append(
                AssertionResult(
                    name="max_cost_usd",
                    passed=passed_cost,
                    message=(
                        f"Cost ${cost_usd:.6f} <= ${case.max_cost_usd:.6f}"
                        if passed_cost
                        else f"Cost ${cost_usd:.6f} exceeded budget ${case.max_cost_usd:.6f}"
                    ),
                )
            )

        passed = all(a.passed for a in assertions)
        case_reports.append(
            CaseReport(
                case_id=case.case_id,
                passed=passed,
                latency_ms=round(latency_ms, 3),
                cost_usd=round(cost_usd, 6),
                assertions=assertions,
                output=output,
            )
        )

    total_cases = len(case_reports)
    passed_cases = sum(1 for r in case_reports if r.passed)
    failed_cases = total_cases - passed_cases
    pass_rate = round((passed_cases / total_cases) * 100.0, 2) if total_cases else 0.0
    p95_latency = _compute_p95([r.latency_ms for r in case_reports])
    total_cost = round(sum(r.cost_usd for r in case_reports), 6)

    return SuiteReport(
        suite_name=suite_name,
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        pass_rate=pass_rate,
        p95_latency_ms=p95_latency,
        total_cost_usd=total_cost,
        case_reports=case_reports,
    )


@dataclass
class EvalSuite:
    """Named collection of evaluation cases."""

    name: str
    cases: list[EvalCase]

    def run(self, agent_fn: Callable[[EvalCase], Any]) -> SuiteReport:
        """Execute all cases in this suite against `agent_fn`."""
        return run_suite(self.cases, agent_fn, suite_name=self.name)


def format_markdown_report(report: SuiteReport) -> str:
    """Format a SuiteReport as a CI-friendly Markdown summary and case table."""
    status_badge = "PASS" if report.failed_cases == 0 else "FAIL"
    lines = [
        f"## Agent Eval Report: `{report.suite_name}` ({status_badge})",
        "",
        f"- **Pass Rate:** {report.pass_rate:.2f}% ({report.passed_cases}/{report.total_cases})",
        f"- **p95 Latency:** {report.p95_latency_ms:.2f} ms",
        f"- **Total Spend:** ${report.total_cost_usd:.6f}",
        "",
        "| Case ID | Status | Latency (ms) | Cost (USD) | Diagnostics |",
        "| :--- | :---: | ---: | ---: | :--- |",
    ]

    for case in report.case_reports:
        status = "PASS" if case.passed else "FAIL"
        failures = [a for a in case.assertions if not a.passed]
        if failures:
            diag = "; ".join(f"`{a.name}`: {a.message}" for a in failures)
        else:
            diag = f"All {len(case.assertions)} check(s) passed"
        safe_diag = diag.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{case.case_id}` | {status} | {case.latency_ms:.2f} | ${case.cost_usd:.6f} | {safe_diag} |"
        )

    return "\n".join(lines)
