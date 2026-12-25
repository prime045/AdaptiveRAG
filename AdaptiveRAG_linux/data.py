
"""Dataset + corpus loaders for PubMedQA, BioASQ and MIRAGE."""
from __future__ import annotations

import json
import os

from .core import Passage, QAItem


# ---------------------------------------------------------------------------
# Corpus helpers
# ---------------------------------------------------------------------------

def chunk_text(text: str, words: int = 200, overlap: int = 40) -> list:
    w = text.split()

    if len(w) <= words:
        return [text]

    out = []
    step = words - overlap

    for s in range(0, len(w), step):
        out.append(" ".join(w[s:s + words]))

        if s + words >= len(w):
            break

    return out


def load_corpus_jsonl(
    path: str,
    chunk_words: int = 200,
    preserve_passages: bool = False,
) -> list:
    """Load JSONL corpus rows, optionally preserving original passage boundaries."""
    passages = []

    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f):
            r = json.loads(line)

            body = (
                r.get("contents")
                or r.get("content")
                or r.get("text")
                or ""
            )

            if not body.strip():
                continue

            doc_id = str(r.get("id", ln))
            title = r.get("title", "")

            chunks = [body] if preserve_passages else chunk_text(body, chunk_words)

            for c, chunk in enumerate(chunks):
                passage_id = doc_id if preserve_passages else f"{doc_id}#{c}"

                passages.append(
                    Passage(
                        len(passages),
                        passage_id,
                        title,
                        chunk
                    )
                )

    return passages


class _Pool:
    """Build a de-duplicated corpus from benchmark-provided contexts."""

    def __init__(self):
        self.passages = []
        self._seen = set()

    def add(self, doc_id, title, text):
        text = str(text).strip()

        if text and text not in self._seen:
            self._seen.add(text)

            self.passages.append(
                Passage(
                    len(self.passages),
                    str(doc_id),
                    title,
                    text
                )
            )


# ---------------------------------------------------------------------------
# PubMedQA - Hugging Face dataset
# ---------------------------------------------------------------------------

def load_pubmedqa(
    path: str = "data/PubMedQA/pqa_labeled",
    split_name: str = "pqa_labeled",
    limit: int | None = None
):
    """
    Load PubMedQA from Hugging Face save_to_disk() format.

    Expected source:
        qiaojin/PubMedQA

    Expected local directory:
        data/PubMedQA/pqa_labeled

    Expected fields:
        pubid
        question
        context
        long_answer
        final_decision

    The context field is a dictionary containing:
        contexts
        labels
        meshes
    """

    from datasets import load_from_disk

    print(f"Loading PubMedQA from: {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"PubMedQA dataset not found at: {path}\n"
            "Download pqa_labeled using Hugging Face load_dataset() "
            "and save_to_disk()."
        )

    from datasets import Dataset, DatasetDict

    dataset = load_from_disk(path)

    # Correctly handle DatasetDict and Dataset.
    if isinstance(dataset, DatasetDict):
        if "train" in dataset:
            dataset = dataset["train"]
        else:
            raise ValueError(
                "Could not find the train split in the saved PubMedQA dataset. "
                f"Available splits: {list(dataset.keys())}"
            )

    if not isinstance(dataset, Dataset):
        raise TypeError(
            f"Expected Hugging Face Dataset, got {type(dataset).__name__}"
        )


    print(f"PubMedQA records available: {len(dataset)}")
    print(f"Dataset columns: {dataset.column_names}")

    required = {
        "pubid",
        "question",
        "context",
        "long_answer",
        "final_decision"
    }

    missing = required - set(dataset.column_names)

    if missing:
        raise ValueError(
            f"Unexpected PubMedQA schema. Missing columns: {missing}\n"
            f"Available columns: {dataset.column_names}"
        )

    items = []
    pool = _Pool()

    records = dataset if limit is None else dataset.select(
        range(min(limit, len(dataset)))
    )

    for r in records:

        pubid = str(r["pubid"])
        question = str(r["question"]).strip()
        gold = str(r["final_decision"]).strip().lower()
        long_answer = str(r["long_answer"]).strip()

        if not question or gold not in {"yes", "no", "maybe"}:
            continue

        # Hugging Face PubMedQA stores context as a dictionary.
        context_data = r["context"]

        if isinstance(context_data, dict):
            contexts = context_data.get("contexts", [])
        elif isinstance(context_data, list):
            contexts = context_data
        else:
            contexts = []

        context_ids = []

        for i, context in enumerate(contexts):

            if isinstance(context, dict):
                context = (
                    context.get("text")
                    or context.get("content")
                    or ""
                )

            if not isinstance(context, str):
                continue

            for j, chunk in enumerate(chunk_text(context)):

                passage_id = f"{pubid}_{i}_{j}"

                pool.add(
                    passage_id,
                    f"PubMed {pubid}",
                    chunk
                )

                context_ids.append(passage_id)

        items.append(
            QAItem(
                pubid,
                question,
                "pubmedqa",
                "pubmedqa",
                gold=gold,
                meta={
                    "long_answer": long_answer,
                    "context_passage_ids": context_ids
                }
            )
        )

    print(f"Loaded QA questions: {len(items)}")
    print(f"Loaded unique passages: {len(pool.passages)}")

    if not items:
        raise ValueError(
            "No valid PubMedQA questions were loaded. "
            "Check the dataset schema and final_decision values."
        )

    if not pool.passages:
        raise ValueError(
            "No PubMedQA contexts were loaded. "
            "Check the context field in the downloaded dataset."
        )

    return items, pool.passages


# ---------------------------------------------------------------------------
# BioASQ
# ---------------------------------------------------------------------------

def load_bioasq(path: str, limit: int | None = None):
    """Load BioASQ training/test JSON."""

    data = json.load(open(path))["questions"]

    items = []
    pool = _Pool()

    for r in data:

        for s in r.get("snippets", []):
            pool.add(
                s.get("document", "snippet"),
                "",
                s["text"]
            )

        items.append(
            QAItem(
                r["id"],
                r["body"],
                "bioasq",
                r["type"],
                gold={
                    "exact": r.get("exact_answer"),
                    "ideal": r.get("ideal_answer")
                }
            )
        )

    return (items[:limit] if limit else items), pool.passages


# ---------------------------------------------------------------------------
# MIRAGE
# ---------------------------------------------------------------------------

def load_mirage(
    path: str,
    subsets: list | None = None,
    limit: int | None = None
):
    """Load MIRAGE benchmark JSON."""

    data = json.load(open(path))
    items = []

    for sub, qs in data.items():

        if subsets and sub not in subsets:
            continue

        for qid, r in qs.items():

            items.append(
                QAItem(
                    f"{sub}/{qid}",
                    r["question"],
                    "mirage",
                    "mcq",
                    options=r["options"],
                    gold=r["answer"],
                    meta={"source": sub}
                )
            )

    return (items[:limit] if limit else items), None


# ---------------------------------------------------------------------------
# Main dataset loader
# ---------------------------------------------------------------------------

def load_dataset_and_corpus(args, cfg):

    if args.dataset == "pubmedqa":

        items, passages = load_pubmedqa(
            path=args.data_path or "data/PubMedQA/pqa_labeled",
            limit=args.limit
        )

    elif args.dataset == "bioasq":

        items, passages = load_bioasq(
            args.data_path,
            limit=args.limit
        )

    elif args.dataset == "mirage":

        items, passages = load_mirage(
            args.data_path,
            args.mirage_subsets,
            args.limit
        )

    else:
        raise ValueError(args.dataset)

    if args.corpus_path:
        passages = load_corpus_jsonl(
            args.corpus_path,
            preserve_passages=(args.dataset == "mirage")
        )

    if not passages:
        raise SystemExit(
            "No retrieval passages available. "
            "MIRAGE needs --corpus_path (e.g. MedCorp JSONL)."
        )

    return items, passages
