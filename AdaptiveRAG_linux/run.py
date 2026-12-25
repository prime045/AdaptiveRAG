"""AdaptiveBioRAG entry point.

Example (single GPU, Linux):
  CUDA_VISIBLE_DEVICES=0 python run.py --dataset pubmedqa --limit 300 --run_name my_run
Example (4 GPUs):
  python run.py --dataset pubmedqa --limit 200 --num_gpus 4 --tp_size 4
  python run.py --dataset bioasq --data_path BioASQ-training.json --corpus_path pubmed_chunks.jsonl
  python run.py --dataset mirage --data_path benchmark.json --corpus_path medcorp.jsonl --mode complex_only
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


# vLLM must spawn (not fork) its workers once CUDA has been touched in this process.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _register_project_package():
    """Allow `python run.py` from this repository even if its folder isn't named adaptive_biorag."""
    if "adaptive_biorag" in sys.modules:
        return
    root = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "adaptive_biorag", root / "__init__.py", submodule_search_locations=[str(root)]
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load project package from {root}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["adaptive_biorag"] = module
    spec.loader.exec_module(module)


_register_project_package()


def parse():
    from adaptive_biorag.config import Config
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["pubmedqa", "bioasq", "mirage"])
    p.add_argument("--data_path", help="bioasq/mirage file; for pubmedqa: saved pqa_labeled folder "
                                       "(default data/PubMedQA/pqa_labeled)")
    p.add_argument("--corpus_path", help="jsonl corpus; default = pool of benchmark contexts")
    p.add_argument("--mirage_subsets", nargs="*")
    p.add_argument("--limit", type=int)
    p.add_argument("--output_dir", default="outputs")
    p.add_argument("--run_name", default=None, help="Optional experiment name to avoid overwriting outputs")
    p.add_argument("--cache_dir", default=".cache")
    d = Config()
    for f in dataclasses.fields(Config):
        t = f.type
        v = getattr(d, f.name)
        if isinstance(v, bool):
            p.add_argument(f"--{f.name}", type=lambda x: x.lower() in ("1", "true", "yes"), default=v)
        else:
            p.add_argument(f"--{f.name}", type=type(v) if v is not None else int, default=v)
    return p.parse_args()


def main():
    args = parse()
    from adaptive_biorag.config import Config
    cfg = Config(**{f.name: getattr(args, f.name) for f in dataclasses.fields(Config)})

    from adaptive_biorag.data import load_dataset_and_corpus
    from adaptive_biorag.evaluate import evaluate
    from adaptive_biorag.gpu_utils import get_device, get_gpu_ids
    from adaptive_biorag.llm import LLM
    from adaptive_biorag.pipeline import AdaptiveBioRAG
    from adaptive_biorag.retrieval import (BM25Retriever, HashDenseIndex, HybridRetriever,
                                           PassageStore, QueryEncoder, embed_corpus)
    from adaptive_biorag.utils import chunks

    selected_device = get_device(cfg.device)
    print(f"Compute device: {selected_device}")
    print(f"CUDA GPUs: {get_gpu_ids(cfg.num_gpus)}")
    if selected_device.type == "mps":
        import torch
        print(f"Apple GPU: {torch.backends.mps.get_name() if hasattr(torch.backends.mps, 'get_name') else 'MPS'}")
    if selected_device.type == "cuda":
        import torch
        for g in get_gpu_ids(cfg.num_gpus):
            print(f"  cuda:{g} = {torch.cuda.get_device_name(g)}")
    print(f"LLM backend: {cfg.llm_backend} (auto selects vLLM on CUDA)")
    items, passages = load_dataset_and_corpus(args, cfg)
    store = PassageStore(passages)
    print(f"{len(items)} questions, {len(store)} passages")
    if not args.corpus_path and args.dataset == "pubmedqa":
        print("WARNING: retrieval corpus is pooled from the evaluated PubMedQA questions' own contexts. "
              "Treat retrieval/accuracy results as a development diagnostic, not an independent retrieval benchmark. "
              "For a leakage-controlled experiment, supply an independently constructed corpus with --corpus_path.")

    # Order matters for memory: create cached corpus embeddings first, then load the
    # generator, query encoder, and dense index. On Apple Silicon these share unified memory.
    store.vecs = embed_corpus(store, cfg, args.cache_dir)
    llm = LLM(cfg)
    qenc = QueryEncoder(cfg)
    dense = HashDenseIndex(store.vecs, cfg)
    bm25 = BM25Retriever(store)
    retriever = HybridRetriever(cfg, bm25, dense, qenc, store=store)
    pipe = AdaptiveBioRAG(cfg, store, retriever, llm)

    traces, t0 = [], time.time()
    for i, batch in enumerate(chunks(items, cfg.batch_size)):
        traces += pipe.run(batch)
        print(f"batch {i + 1}: {len(traces)}/{len(items)}  ({time.time() - t0:.0f}s)")

    os.makedirs(args.output_dir, exist_ok=True)
    default_tag = f"{args.dataset}_{cfg.mode}" + ("_medcpt" if cfg.reranker_enabled else "")
    tag = args.run_name or default_tag
    with open(os.path.join(args.output_dir, f"{tag}_predictions.jsonl"), "w") as f:
        for t in traces:
            f.write(json.dumps({
                "qid": t.item.qid, "question": t.item.question, "gold": t.item.gold, "route": t.route,
                "subquestions": t.subquestions, "evidence_state": t.state.to_dict(),
                "iterations": t.iterations,
                "passages": [{"cite": f"Doc-{i + 1}", "doc_id": store.passages[p].doc_id}
                             for i, p in enumerate(t.final_pids)],
                "answer": t.answer, "explanation": t.explanation, "raw": t.raw_answer,
                "valid_citations": t.cited, "invalid_citations": t.invalid_cited,
                "citation_ok": t.citation_ok, "gen_retried": t.gen_retried,
                "simple_escalated": t.simple_escalated,
                "sufficiency_verdicts": t.sufficiency_verdicts}, default=str) + "\n")
    metrics = evaluate(traces)
    metrics["config"] = cfg.to_dict()
    metrics["evaluation_context"] = {
        "corpus_source": "external_jsonl" if args.corpus_path else "benchmark_provided_context_pool",
        "retrieval_independence": (
            "external corpus supplied; verify its construction separately"
            if args.corpus_path else
            "WARNING: corpus is built from contexts belonging to the evaluated benchmark questions; "
            "retrieval results may be optimistic due to question-context leakage"
        ),
        "reranker": cfg.reranker_model if cfg.reranker_enabled else "disabled",
    }
    json.dump(metrics, open(os.path.join(args.output_dir, f"{tag}_metrics.json"), "w"), indent=2, default=str)
    print(json.dumps({k: v for k, v in metrics.items() if k != "config"}, indent=2, default=str))


if __name__ == "__main__":      # required: the multi-GPU embedding pool spawns worker processes
    main()
