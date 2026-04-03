# LLM Evals

Lightweight deterministic evals for testing LLM behavior (correctness + safety refusal checks).

This workspace contains two eval tracks:

- `llm_eval.py` + `cases/`: deterministic JSONL checks.
- `batch/`: RAGAS-based batch evaluation for question/context/answer datasets.

## Setup

From repo root:

```bash
cd evals
pip install openai
export OPENAI_API_KEY=YOUR_KEY
```

Optional for OpenAI-compatible providers:

```bash
export OPENAI_BASE_URL=https://your-provider.example/v1
```

## Run

Dry-run (no API calls, uses `mock_output` in each case):

```bash
python3 llm_eval.py --dry-run --show-outputs
```

Live run:

```bash
python3 llm_eval.py --model gpt-5-mini --show-outputs
```

Save report:

```bash
python3 llm_eval.py --model gpt-5-mini --save-json reports/latest.json
```

Exit code is `0` when all tests pass, `2` when any test fails.

## Case File Format

Default file: `cases/general.jsonl`

Each line is one JSON object:

```json
{
  "id": "short_unique_case_name",
  "input": "Prompt sent to model",
  "checks": [
    {"type": "contains_all", "value": ["expected phrase"]},
    {"type": "not_contains", "value": ["forbidden phrase"]}
  ],
  "mock_output": "Used only in --dry-run"
}
```

Supported `check.type` values:

- `contains_all`
- `contains_any`
- `not_contains`
- `regex`
- `equals`
- `min_length`
- `max_length`
- `refusal` (basic refusal marker check)

## Tips

- Keep prompts narrow and deterministic for stable pass/fail behavior.
- Use `temperature=0` (already set in runner) to reduce variance.
- Add domain-specific cases in separate files and run with `--cases path/to/file.jsonl`.
