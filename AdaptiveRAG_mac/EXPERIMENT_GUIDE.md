# AdaptiveBioRAG improvement experiments (Apple Silicon)

This patch keeps the existing BM25 + BGE dense retrieval + RRF + coverage-aware selection + Qwen/MLX architecture. New behaviour is configurable so baseline and reranker runs can be compared.

## Changes in this version

1. **Optional MedCPT cross-encoder reranking** after BM25/dense RRF. It defaults to CPU to avoid adding another PyTorch model to MPS unified-memory pressure. The reranker scores the fused candidates; raw RRF scores are not mixed with cross-encoder logits.
2. **Simple-path evidence sufficiency check**. A simple query is promoted to the complex path when the selected evidence is not judged sufficient.
3. **Conservative sufficiency parsing**. Missing or malformed JSON verdicts remain unresolved; they are never silently treated as sufficient.
4. **Decomposition validation**. Empty, repeated, malformed, overlong, and obviously unrelated subquestions are rejected; the original question is the safe fallback.
5. **Balanced evidence assembly**. The final context first tries to retain one non-duplicate passage per subquestion, then fills remaining slots round-robin.
6. **Adaptive retrieval depth**. Complex-path retrieval expands its candidate depth over iterations (30, 40, then up to 50 with the defaults).
7. **Improved diagnostics**. Outputs include sufficiency checks, simple-to-complex escalations, unresolved subquestions, reranker configuration, and corpus-source warnings.

Claim-level citation entailment is not implemented in this patch. Citation validation still verifies citation IDs/ranges, not whether each cited passage logically entails the claim.

## Baseline vs MedCPT

Run both on the same dataset, limit, and configuration. Distinct run names prevent the prediction and metric files from overwriting each other.

```bash
# Baseline: no neural reranker
./.venv/bin/python3.15 run.py \
  --dataset pubmedqa --limit 10 --device mps --llm_backend mlx \
  --reranker_enabled false --run_name pubmedqa_10_baseline

# MedCPT reranker (downloaded model is loaded from the Hugging Face cache)
./.venv/bin/python3.15 run.py \
  --dataset pubmedqa --limit 10 --device mps --llm_backend mlx \
  --reranker_enabled true \
  --reranker_model ncbi/MedCPT-Cross-Encoder \
  --reranker_device cpu --reranker_top_k 50 --reranker_batch_size 4 \
  --run_name pubmedqa_10_medcpt
```

Compare:

- `outputs/pubmedqa_10_baseline_metrics.json`
- `outputs/pubmedqa_10_medcpt_metrics.json`

The first run may take longer because corpus embeddings and models may need to load. Subsequent runs can reuse the embedding cache.

## Important PubMedQA evaluation limitation

When `--corpus_path` is omitted, this project's PubMedQA loader builds its retrieval corpus from the contexts attached to the same benchmark questions being evaluated. This can expose a question's own gold context to retrieval and make retrieval/answering performance optimistic. The metrics file records this as `benchmark_provided_context_pool` and includes a warning. Treat such runs as development diagnostics, not an independent retrieval benchmark.

For a leakage-controlled retrieval experiment, provide an independently assembled biomedical corpus in JSONL format:

```bash
./.venv/bin/python3.15 run.py \
  --dataset pubmedqa --data_path unused --corpus_path /path/to/independent_pubmed_corpus.jsonl \
  --limit 10 --device mps --llm_backend mlx --reranker_enabled true
```

Each JSONL row should contain an `id`, optional `title`, and one of `contents`, `content`, or `text`. Confirm that the corpus does not contain evaluation-answer leakage through annotations or question-specific gold context.

## Suggested experiment order

1. Run baseline and MedCPT on the same small sample (e.g. 10) to verify the full path.
2. Run both on a larger fixed sample (e.g. 100 or 500), keeping all other settings unchanged.
3. Compare accuracy, macro-F1, citation validity, average passages, sufficiency pass rate, escalations, and runtime.
4. Inspect individual errors before changing embedding models, chunking, or prompts. Change one variable at a time.

Do not interpret a 10-question score as a reliable benchmark result.
