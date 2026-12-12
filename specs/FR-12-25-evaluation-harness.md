# Spec 14: FR-12 & FR-25 — Evaluation CLI, Metrics & Baseline Regression Gate

- **Functional Requirements**: FR-12 (CLI command to run full eval suite), FR-25 (retrieval + local judge generation metrics & CI regression gate)
- **Non-Functional Requirements**: NFR-2 (baseline latency reporting), NFR-3 (seeded deterministic evaluation)
- **Phase**: Phase 6 — Evaluation & Hardening

---

## 1. Scope

1. Define `GoldenExample`, `GenerationScores`, `EvalSummaryMetrics`, `EvalBaseline`, and `EvalReport` models.
2. Compute deterministic retrieval metrics (`recall@k`, `MRR`) and refusal accuracy over a golden dataset (JSON or JSONL).
3. Evaluate generation metrics (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) using a local `OllamaJudgeEvaluator` (`ChatClient` with `temperature=0.0`, `seed=42`).
4. Measure per-query latency (`mean_latency_ms`, NFR-2).
5. Compare evaluated metrics against a persisted `EvalBaseline` (`tolerance` default `0.0`) and fail with exit code `1` when any metric regresses below baseline.
6. Expose `rag-assistant eval [--profile eval] [--golden-set ...] [--baseline-file ...] [--update-baseline] [--skip-health-check]`.

---

## 2. Public Contracts (`rag_assistant.eval`)

- `compute_recall_at_k(retrieved: Sequence[str], expected: Sequence[str], k: int) -> float`
- `compute_mrr(retrieved: Sequence[str], expected: Sequence[str]) -> float`
- `OllamaJudgeEvaluator(chat_client: ChatClient).evaluate(example, answer, contexts, *, declined) -> GenerationScores`
- `run_evaluation(settings, examples, *, retriever, chat_client, judge=None, baseline=None, k=None) -> EvalReport`
- `compare_against_baseline(metrics: EvalSummaryMetrics, baseline: EvalBaseline) -> list[str]`

---

## 3. Deterministic Invariants

1. **Retrieval Metric Semantics**:
   - When `expected_chunk_ids` is non-empty on a `GoldenExample`, retrieval metrics score against `chunk_id`s; otherwise they score against `source` names (`expected_sources`).
   - Negative examples (`should_decline=True` with empty expected items) score `recall@k=1.0`, `mrr=1.0`, and check `declined == True` for `refusal_accuracy`.
2. **Baseline Gate**:
   - Checked metrics: `recall_at_k`, `mrr`, `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`, `refusal_accuracy`.
   - Any metric `< baseline_value - tolerance` appends a regression message and sets `report.passed = False`.
3. **CLI Exit Codes**:
   - `rag-assistant eval` exits `0` when `report.passed is True` (or when `--update-baseline` writes a new baseline), and exits `1` when regressions are detected or startup/dataset loading fails.

---

## 4. Acceptance Tests (`tests/test_eval.py`)

1. `compute_recall_at_k` and `compute_mrr` compute exact fractional/reciprocal scores across hits, misses, and empty expectations.
2. `OllamaJudgeEvaluator` scores grounded responses, handles negative refusal cases deterministically, and degrades safely on malformed judge JSON.
3. End-to-end `run_evaluation` evaluates an indexed Qdrant corpus over positive and refusal `GoldenExample`s and records `mean_latency_ms`.
4. `compare_against_baseline` passes when metrics match/exceed baseline and fails with exact regression descriptions when any metric drops.
5. CLI `rag-assistant eval` exits `0` on passing/baseline update and `1` on metric regression.

