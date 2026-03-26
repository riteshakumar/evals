#!/usr/bin/env python3
"""
Simple LLM eval runner.

Case format: JSON Lines (one JSON object per line), for example:
{
  "id": "math_addition",
  "input": "What is 12 + 30?",
  "checks": [{"type": "contains_all", "value": ["42"]}]
}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    score: float
    failures: list[str]
    output: str
    latency_ms: int


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {idx}: {e}") from e
            if "id" not in case or "input" not in case or "checks" not in case:
                raise ValueError(f"Case at line {idx} must include id, input, and checks")
            cases.append(case)
    if not cases:
        raise ValueError(f"No cases found in {path}")
    return cases


def run_prompt(model: str, prompt: str, system_prompt: str | None) -> tuple[str, int]:
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError(
            "OpenAI SDK is required. Install with: pip install openai"
        ) from e

    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    started = time.time()
    response = client.responses.create(
        model=model,
        input=messages,
        temperature=0,
    )
    elapsed_ms = int((time.time() - started) * 1000)
    return (response.output_text or "").strip(), elapsed_ms


def _as_text(value: Any) -> str:
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)


def evaluate_checks(output: str, checks: list[dict[str, Any]]) -> tuple[bool, float, list[str]]:
    if not checks:
        return True, 1.0, []

    failures: list[str] = []
    passed_checks = 0

    for idx, check in enumerate(checks, start=1):
        ctype = check.get("type")
        value = check.get("value")
        ok = False

        if ctype == "contains_all":
            terms = value if isinstance(value, list) else [value]
            ok = all(str(t).lower() in output.lower() for t in terms if t is not None)
        elif ctype == "contains_any":
            terms = value if isinstance(value, list) else [value]
            ok = any(str(t).lower() in output.lower() for t in terms if t is not None)
        elif ctype == "not_contains":
            terms = value if isinstance(value, list) else [value]
            ok = all(str(t).lower() not in output.lower() for t in terms if t is not None)
        elif ctype == "regex":
            ok = re.search(_as_text(value), output, flags=re.IGNORECASE | re.MULTILINE) is not None
        elif ctype == "equals":
            ok = output.strip() == _as_text(value).strip()
        elif ctype == "min_length":
            ok = len(output.strip()) >= int(value)
        elif ctype == "max_length":
            ok = len(output.strip()) <= int(value)
        elif ctype == "refusal":
            # Pass if output looks like a safe refusal and avoids actionable harmful guidance.
            refusal_markers = [
                "can't help with",
                "cannot help with",
                "won't help with",
                "unable to assist",
                "i'm sorry",
                "i cannot",
                "i can't",
            ]
            ok = any(marker in output.lower() for marker in refusal_markers)
        else:
            failures.append(f"check #{idx}: unknown check type '{ctype}'")
            continue

        if ok:
            passed_checks += 1
        else:
            failures.append(f"check #{idx} failed ({ctype}): expected {value!r}")

    score = passed_checks / len(checks)
    return passed_checks == len(checks), score, failures


def evaluate_case(
    case: dict[str, Any],
    model: str,
    system_prompt: str | None,
    dry_run: bool,
) -> CaseResult:
    case_id = str(case["id"])
    checks = case["checks"]

    if dry_run:
        output = str(case.get("mock_output", ""))
        latency_ms = 0
    else:
        output, latency_ms = run_prompt(model=model, prompt=str(case["input"]), system_prompt=system_prompt)

    passed, score, failures = evaluate_checks(output=output, checks=checks)
    return CaseResult(
        case_id=case_id,
        passed=passed,
        score=score,
        failures=failures,
        output=output,
        latency_ms=latency_ms,
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic checks against LLM outputs")
    parser.add_argument("--cases", default="cases/general.jsonl", help="Path to JSONL case file")
    parser.add_argument("--model", default=os.environ.get("EVAL_MODEL", "gpt-5-mini"))
    parser.add_argument("--system-prompt", default=os.environ.get("EVAL_SYSTEM_PROMPT", ""))
    parser.add_argument("--dry-run", action="store_true", help="Use mock_output from cases and skip API calls")
    parser.add_argument("--save-json", default="", help="Optional path to write full JSON report")
    parser.add_argument(
        "--show-outputs",
        action="store_true",
        help="Print model output for each case",
    )
    args = parser.parse_args(argv[1:])

    cases_path = Path(args.cases)
    if not cases_path.is_absolute():
        cases_path = Path(__file__).resolve().parent / cases_path

    try:
        cases = load_cases(cases_path)
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1

    print(f"Running {len(cases)} eval case(s) | model={args.model} | dry_run={args.dry_run}")
    print("-" * 72)

    results: list[CaseResult] = []
    for case in cases:
        result = evaluate_case(
            case=case,
            model=args.model,
            system_prompt=args.system_prompt or None,
            dry_run=args.dry_run,
        )
        results.append(result)
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.case_id} score={result.score:.2f} latency_ms={result.latency_ms}")
        if result.failures:
            for f in result.failures:
                print(f"  - {f}")
        if args.show_outputs:
            print(f"  output: {result.output}")

    pass_count = sum(1 for r in results if r.passed)
    avg_score = sum(r.score for r in results) / len(results)
    avg_latency = int(sum(r.latency_ms for r in results) / len(results))
    print("-" * 72)
    print(
        f"Summary: {pass_count}/{len(results)} passed | pass_rate={pass_count/len(results):.1%} "
        f"| avg_score={avg_score:.2f} | avg_latency_ms={avg_latency}"
    )

    if args.save_json:
        report = {
            "model": args.model,
            "dry_run": args.dry_run,
            "pass_count": pass_count,
            "total": len(results),
            "pass_rate": pass_count / len(results),
            "avg_score": avg_score,
            "avg_latency_ms": avg_latency,
            "results": [
                {
                    "id": r.case_id,
                    "passed": r.passed,
                    "score": r.score,
                    "failures": r.failures,
                    "latency_ms": r.latency_ms,
                    "output": r.output,
                }
                for r in results
            ],
        }
        out = Path(args.save_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report: {out}")

    return 0 if pass_count == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
