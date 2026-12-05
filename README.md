# agent-eval-harness

Zero-dependency **Python 3** automated regression and assertion harness for AI agents and RAG pipelines.

Evaluates agent responses deterministically across **structured JSON Schema contracts**, **required page/document citations**, **forbidden-term guardrails**, **latency ceilings (with p95 tracking)**, and **USD cost budgets**, generating CI-ready Markdown or JSON reports.

---

## Architecture

```mermaid
flowchart LR
  Cases["EvalSuite / EvalCase[]<br/>(Schema, Citations, Forbidden Terms, SLA)"] --> Runner["run_suite(cases, agent_fn)"]
  Runner --> Agent["Target Agent / RAG Pipeline"]
  Agent --> Checks["Assertion Engine<br/>json_schema · required_citations · forbidden_terms · max_latency_ms · max_cost_usd"]
  Checks --> Report["SuiteReport<br/>(Pass Rate, p95 Latency, Total USD Spend)"]
  Report --> MD["format_markdown_report() / CLI Gate (--fail-on-regression)"]
```

---

## Features

- **Zero external dependencies**: Pure Python standard library (`dataclasses`, `json`, `math`, `time`, `argparse`, `unittest`).
- **JSON Schema Validation (`validate_json_schema`)**: Enforces `type`, `required`, `enum`, `min_length` / `max_length`, nested `properties`, and `items` (and parses JSON-encoded string responses automatically).
- **Groundedness & Guardrail Checks**:
  - `required_citations`: Verifies every expected citation tag or URI appears in `citations` or response text.
  - `forbidden_terms`: Case-insensitive scan ensuring banned or leaked terms never appear in outputs.
- **Performance & Cost SLAs**:
  - `max_latency_ms` per case plus suite-level **p95 latency**.
  - `max_cost_usd` per case plus aggregate **total USD spend**.
- **CI Regression Gate**: CLI returns exit code `1` when `--fail-on-regression` detects any failed assertion.

---

## Quick Start

### Python API

```python
from src.harness import EvalCase, EvalSuite, format_markdown_report

suite = EvalSuite(
    name="nightly-rag-eval",
    cases=[
        EvalCase(
            case_id="citation-and-schema",
            prompt="Summarize telemetry downlink protocol.",
            json_schema={
                "type": "object",
                "required": ["answer", "citations"],
                "properties": {
                    "answer": {"type": "string", "min_length": 10},
                    "citations": {"type": "array", "min_length": 1},
                },
            },
            required_citations=["[manual#p2]"],
            forbidden_terms=["TODO", "confidential"],
            max_latency_ms=400.0,
            max_cost_usd=0.01,
        )
    ],
)

def my_agent(case: EvalCase) -> dict:
    return {
        "output": {
            "answer": "Telemetry uses S-band Reed-Solomon framing [manual#p2].",
            "citations": ["[manual#p2]"],
        },
        "citations": ["[manual#p2]"],
        "latency_ms": 115.0,
        "cost_usd": 0.0018,
    }

report = suite.run(my_agent)
print(format_markdown_report(report))
```

### CLI Demo & CI Gate

```bash
# Run demo showing passing cases + catching a simulated regression (exits 0)
python3 -m src.cli

# Enforce regression gate in CI (exits 1 if any case fails)
python3 -m src.cli --fail-on-regression

# Clean passing mode + JSON export
python3 -m src.cli --mode pass --fail-on-regression --json --out report.json
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

[MIT](./LICENSE)
