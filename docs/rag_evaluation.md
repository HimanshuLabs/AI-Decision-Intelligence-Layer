# RAG Evaluation

Project 5 includes a deterministic local evaluation layer for retrieval and grounded answer behavior.

This evaluation layer is not a benchmark against a live LLM. It is a data-platform quality gate for checking whether retrieval returns the expected evidence and whether answer behavior stays grounded in that evidence.

## Implemented

Implemented locally:

- deterministic evaluation dataset
- evaluation case contract
- expected evidence contract
- retrieval metric scoring
- answer behavior metric scoring
- aggregate metric summary
- command-line evaluation runner
- tests for retrieval and answer metric behavior

The implementation lives in:

```text
evaluation/datasets/rag_eval_cases.jsonl
src/project5_ai/evaluation/dataset.py
src/project5_ai/evaluation/metrics.py
scripts/run_rag_evaluation.py
tests/test_rag_eval_dataset.py
tests/test_rag_eval_metrics.py
```

## Evaluation dataset

The current dataset is intentionally small and deterministic.

It contains:

- two positive Project 1 streaming event cases
- one negative Project 4 insufficient-evidence case

Each case records:

- `eval_case_id`
- natural-language `query`
- expected answer status
- expected citation behavior
- expected evidence identity
- metadata filters
- `top_k`
- `min_score`
- tags

Expected evidence is identified by:

```text
source_project
source_entity
source_record_id
```

These are stable lineage fields. They are enough to evaluate whether the retrieved evidence matches the expected source record without relying on answer text.

## Retrieval metrics

The retrieval metric module computes:

| Metric | Meaning |
|---|---|
| `precision_at_k` | Fraction of top-k retrieved slots that match expected evidence. |
| `recall_at_k` | Fraction of expected evidence records found in the top-k retrieval set. |
| `reciprocal_rank` | `1 / rank` of the first relevant result, or `0.0` if no relevant result appears. |
| `retrieval_latency_ms` | Optional latency carried into the metric case when already captured. |

For negative insufficient-evidence cases, empty retrieval is treated as correct recall behavior. Returning irrelevant chunks for a negative case lowers retrieval quality.

## Answer metrics

The answer metric module computes:

| Metric | Meaning |
|---|---|
| `citation_coverage` | Fraction of expected evidence covered by observed citations. |
| `unsupported_answer` | Whether answer behavior is unsupported by expected evidence or grounding status. |
| `insufficient_evidence_correct` | Whether an expected insufficient-evidence case returned insufficient evidence. |
| `generation_latency_ms` | Optional generation latency carried into the metric case when already captured. |

Unsupported answer detection is deterministic. It can flag obvious failures such as:

- answered response for a case expected to be insufficient evidence
- missing required citation
- failed grounding validator result
- citation present when citations are not expected

It does not perform semantic entailment. It does not prove that every sentence in an answer is logically supported. This is outside the current deterministic evaluation scope.

## Aggregate summary

The aggregate summary computes:

- average precision@K
- average recall@K
- mean reciprocal rank
- average citation coverage
- unsupported-answer rate
- insufficient-evidence accuracy
- min/average/max retrieval latency when present
- min/average/max generation latency when present

## Local-first behavior

The evaluation metrics do not require:

- Ollama
- OpenAI
- paid APIs
- cloud services
- external vector databases
- Prometheus
- Grafana
- PostgreSQL

The current implementation is deterministic Python code with unit tests.

## Current limitations

Current local boundaries:

- persisted evaluation run records
- evaluation API endpoint
- trend history across commits
- CI evaluation report artifact
- semantic entailment scoring
- LLM-as-judge scoring
- human feedback loop
- Grafana dashboard panels for evaluation metrics

These capabilities are outside the current local implementation and must not be described as implemented.

## Validation

Run:

```bash
python -m pytest tests/test_rag_eval_dataset.py -q -W error
python -m pytest tests/test_rag_eval_metrics.py -q -W error
python -m pytest -q
python -m ruff check .
```

Current validation state changes as implementation and documentation evolve. Use the commands above rather than a historical fixed repository-wide test count.

## Architecture role

RAG evaluation protects the retrieval-first architecture.

The LLM is not the database. Retrieval is the evidence layer. Evaluation checks whether that evidence layer returns the expected source records and whether the answer layer behaves correctly when evidence is present or absent.

This keeps Project 5 aligned with the platform rule:

```text
retrieve first
answer only from retrieved context
return insufficient evidence when context is missing
```
