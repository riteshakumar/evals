# LLM Evals (RAGAS-Based)

This folder provides a RAGAS-based batch evaluation flow, adapted from the `rags/traditional_rag/batch_evaluate.py` pattern.

## Files

- `batch_evaluate.py`: runs per-item evaluation and aggregate metric reporting.
- `ragas_evaluator.py`: metric wrapper (`ResponseRelevancy`, `Faithfulness`, context precision, BLEU, ROUGE).
- `evaluation_dataset.json`: starter dataset format.
- `requirements.txt`: eval-specific Python dependencies.

## Dataset Format

`evaluation_dataset.json` should be a JSON list where each item includes:

- `question` (string, required)
- `retrieved_contexts` (list of strings, required)
- `answer` (string, optional if using `--generate-missing`)
- `expected_response` (string, optional; used as reference when present)
- `category` (string, optional)

## Run

```bash
cd evals/batch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY="your-key"
python batch_evaluate.py --dataset evaluation_dataset.json
```

Optional generation for missing answers:

```bash
python batch_evaluate.py --dataset evaluation_dataset.json --generate-missing
```
