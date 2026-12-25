
"""Hybrid retrieval: BM25 (sparse) + hashing dense retrieval fused by RRF."""
from __future__ import annotations

import hashlib
import os

import numpy as np

from .config import Config
from .core import Passage
from .gpu_utils import free_memory, get_device, get_gpu_ids


# ---------------------------------------------------------------------------
# Passage store
# ---------------------------------------------------------------------------

class PassageStore:
    def __init__(self, passages: list):
        self.passages: list = passages
        self.vecs: np.ndarray | None = None
        self._terms: dict = {}

    def __len__(self):
        return len(self.passages)

    def text(self, pid: int) -> str:
        p = self.passages[pid]
        return f"{p.title}. {p.text}" if p.title else p.text

    def get_vectors(self, pids) -> np.ndarray:
        return np.asarray(self.vecs[list(pids)], dtype=np.float32)

    def terms(self, pid: int) -> set:
        from .utils import content_terms

        if pid not in self._terms:
            self._terms[pid] = content_terms(self.text(pid))

        return self._terms[pid]


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def embed_corpus(store: PassageStore, cfg: Config, cache_dir: str) -> np.ndarray:
    """Encode and cache the corpus."""

    os.makedirs(cache_dir, exist_ok=True)

    # Hash every passage so corpus edits invalidate the cache.
    digest = hashlib.sha256()
    digest.update(cfg.embed_model.encode("utf-8"))
    digest.update(str(cfg.max_seq_length).encode("ascii"))

    for i in range(len(store)):
        digest.update(store.text(i).encode("utf-8", errors="replace"))
        digest.update(b"\0")

    sig = digest.hexdigest()[:20]
    path = os.path.join(cache_dir, f"emb_{sig}.npy")

    if os.path.exists(path):
        return np.load(path, mmap_mode="r")

    import torch
    from sentence_transformers import SentenceTransformer

    device = get_device(cfg.device)
    texts = [store.text(i) for i in range(len(store))]

    gpu_ids = get_gpu_ids(cfg.num_gpus) if device.type == "cuda" else []

    try:
        if device.type == "cuda" and len(gpu_ids) == 1:

            # Single GPU: encode in-process (no worker pool needed).
            model = SentenceTransformer(
                cfg.embed_model,
                device=f"cuda:{gpu_ids[0]}",
                model_kwargs={"torch_dtype": torch.float16},
            )

            model.max_seq_length = cfg.max_seq_length

            try:
                emb = model.encode(
                    texts,
                    batch_size=max(1, cfg.embed_batch_size),
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=True,
                )
            finally:
                del model

        elif device.type == "cuda":

            # Multiple GPUs: one worker process per GPU.
            model_cpu = SentenceTransformer(
                cfg.embed_model,
                device="cpu",
                model_kwargs={"torch_dtype": torch.float16},
            )

            model_cpu.max_seq_length = cfg.max_seq_length

            devices = [f"cuda:{i}" for i in gpu_ids] or ["cpu"]

            pool = model_cpu.start_multi_process_pool(devices)

            try:
                emb = model_cpu.encode_multi_process(
                    texts,
                    pool,
                    batch_size=cfg.embed_batch_size,
                    chunk_size=max(1024, cfg.embed_batch_size * 8),
                    normalize_embeddings=True,
                )
            finally:
                SentenceTransformer.stop_multi_process_pool(pool)

            del model_cpu

        else:

            model_kwargs = (
                {"torch_dtype": torch.float16}
                if device.type == "mps"
                else {}
            )

            model = SentenceTransformer(
                cfg.embed_model,
                device=str(device),
                model_kwargs=model_kwargs,
            )

            model.max_seq_length = cfg.max_seq_length

            # Keep MPS memory usage modest.
            if device.type == "mps":
                batch_size = min(cfg.embed_batch_size, 16)
            else:
                batch_size = min(cfg.embed_batch_size, 64)

            try:
                emb = model.encode(
                    texts,
                    batch_size=max(1, batch_size),
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=True,
                )
            finally:
                del model

    finally:
        free_memory()

    emb = np.asarray(emb, dtype=np.float16)

    np.save(path, emb)

    return np.load(path, mmap_mode="r")


class QueryEncoder:

    def __init__(self, cfg: Config):
        import torch
        from sentence_transformers import SentenceTransformer

        self.cfg = cfg
        self.device = get_device(cfg.device)

        model_kwargs = (
            {"torch_dtype": torch.float16}
            if self.device.type in {"cuda", "mps"}
            else {}
        )

        self.model = SentenceTransformer(
            cfg.embed_model,
            device=str(self.device),
            model_kwargs=model_kwargs,
        )

        self.model.max_seq_length = cfg.max_seq_length

    def encode(self, queries: list) -> np.ndarray:

        if not queries:
            return np.empty(
                (
                    0,
                    self.model.get_sentence_embedding_dimension(),
                ),
                dtype=np.float32,
            )

        q = [
            self.cfg.query_prefix + x
            for x in queries
        ]

        batch_size = min(
            32,
            max(1, self.cfg.embed_batch_size),
        )

        return self.model.encode(
            q,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)


# ---------------------------------------------------------------------------
# BM25 sparse retrieval
# ---------------------------------------------------------------------------

class BM25Retriever:

    def __init__(
        self,
        store: PassageStore,
        k1: float = 1.2,
        b: float = 0.75,
    ):
        import bm25s

        self.bm25s = bm25s

        try:
            import Stemmer
            self.stemmer = Stemmer.Stemmer("english")
        except ImportError:
            self.stemmer = None

        self.n = len(store)

        self.ret = bm25s.BM25(k1=k1, b=b)

        self.ret.index(
            self._tok(
                [store.text(i) for i in range(self.n)]
            ),
            show_progress=False,
        )

    def _tok(self, texts):

        toks = self.bm25s.tokenize(
            texts,
            stopwords="en",
            stemmer=self.stemmer,
            return_ids=False,
            show_progress=False,
        )

        return [
            t if t else ["__empty__"]
            for t in toks
        ]

    def search(self, queries: list, k: int):

        k = min(k, self.n)

        docs, scores = self.ret.retrieve(
            self._tok(queries),
            k=k,
            show_progress=False,
        )

        return [
            [
                (int(d), float(s))
                for d, s in zip(dr, sr)
                if s > 0
            ]
            for dr, sr in zip(docs, scores)
        ]


# ---------------------------------------------------------------------------
# Dense retrieval using random-projection hashing
# ---------------------------------------------------------------------------

class HashDenseIndex:
    """Dense retrieval using hashing and exact rescoring."""

    def __init__(self, emb: np.ndarray, cfg: Config):
        import torch

        self.torch = torch
        self.cfg = cfg

        selected_device = get_device(cfg.device)

        if selected_device.type == "cuda":
            gpus = get_gpu_ids(cfg.num_gpus)

            devs = [
                torch.device(f"cuda:{g}")
                for g in gpus
            ] or [selected_device]

        else:
            devs = [selected_device]

        n, d = emb.shape

        bounds = np.linspace(
            0,
            n,
            len(devs) + 1,
        ).astype(int)

        planes = torch.randn(
            d,
            cfg.hash_bits,
            generator=torch.Generator().manual_seed(
                cfg.hash_seed
            ),
        )

        self.shards = []

        dt = (
            torch.float16
            if devs[0].type in {"cuda", "mps"}
            else torch.float32
        )

        for dev, lo, hi in zip(
            devs,
            bounds[:-1],
            bounds[1:],
        ):

            emb_chunk = np.array(
                emb[lo:hi],
                dtype=np.float32,
                order="C",
                copy=True,
            )

            e = torch.from_numpy(emb_chunk).to(
                device=dev,
                dtype=dt,
            )

            sh = {
                "dev": dev,
                "lo": int(lo),
                "emb": e,
                "codes": None,
                "planes": None,
            }

            if cfg.use_hashing:

                pl = planes.to(dev, dt)

                codes = torch.empty(
                    hi - lo,
                    cfg.hash_bits,
                    dtype=dt,
                    device=dev,
                )

                for s in range(0, hi - lo, 65536):

                    codes[s:s + 65536] = (
                        (e[s:s + 65536] @ pl > 0)
                        .to(dt) * 2 - 1
                    )

                sh["codes"] = codes
                sh["planes"] = pl

            self.shards.append(sh)

        self.dt = dt

    def search(
        self,
        q: np.ndarray,
        k: int,
        chunk: int = 128,
    ):

        s_all = []
        i_all = []

        for st in range(0, len(q), chunk):

            s, i = self._search(
                q[st:st + chunk],
                k,
            )

            s_all.append(s)
            i_all.append(i)

        return (
            np.concatenate(s_all),
            np.concatenate(i_all),
        )

    def _search(self, q: np.ndarray, k: int):

        torch = self.torch

        pend = []

        with torch.no_grad():

            for sh in self.shards:

                qt = torch.from_numpy(q).to(
                    sh["dev"],
                    self.dt,
                )

                n = sh["emb"].shape[0]
                kk = min(k, n)

                if sh["codes"] is not None:

                    qc = (
                        (qt @ sh["planes"] > 0)
                        .to(self.dt) * 2 - 1
                    )

                    approx = qc @ sh["codes"].T

                    c = min(
                        kk * self.cfg.rescore_mult,
                        n,
                    )

                    cidx = approx.topk(
                        c,
                        dim=1,
                    ).indices

                    exact = torch.einsum(
                        "bd,bcd->bc",
                        qt,
                        sh["emb"][cidx],
                    )

                    sc, pos = exact.topk(
                        kk,
                        dim=1,
                    )

                    idx = cidx.gather(1, pos)

                else:

                    sc, idx = (
                        qt @ sh["emb"].T
                    ).topk(
                        kk,
                        dim=1,
                    )

                pend.append(
                    (
                        sc,
                        idx + sh["lo"],
                    )
                )

            scores = torch.cat(
                [
                    p[0].float().cpu()
                    for p in pend
                ],
                dim=1,
            )

            ids = torch.cat(
                [
                    p[1].cpu()
                    for p in pend
                ],
                dim=1,
            )

            top, pos = scores.topk(
                min(k, scores.shape[1]),
                dim=1,
            )

            return (
                top.numpy(),
                ids.gather(1, pos).numpy(),
            )


# ---------------------------------------------------------------------------
# Neural cross-encoder reranker
# ---------------------------------------------------------------------------

class CrossEncoderReranker:
    """Biomedical cross-encoder reranker using MedCPT."""

    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        batch_size: int = 4,
        max_length: int = 512,
    ):
        import torch

        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.torch = torch
        self.device = torch.device(device)

        self.batch_size = max(1, int(batch_size))
        self.max_length = int(max_length)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(model_name)
        )

        self.model.to(self.device)
        self.model.eval()

        print(
            f"Loaded cross-encoder reranker: "
            f"{model_name} on {self.device}"
        )

    def predict(
        self,
        query: str,
        passages: list[str],
    ) -> np.ndarray:

        if not passages:
            return np.empty(
                (0,),
                dtype=np.float32,
            )

        scores = []

        with self.torch.inference_mode():

            for start in range(
                0,
                len(passages),
                self.batch_size,
            ):

                batch = passages[
                    start:start + self.batch_size
                ]

                encoded = self.tokenizer(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

                encoded = {
                    k: v.to(self.device)
                    for k, v in encoded.items()
                }

                logits = self.model(**encoded).logits

                if (
                    logits.ndim == 2
                    and logits.shape[-1] == 1
                ):

                    batch_scores = logits[:, 0]

                elif (
                    logits.ndim == 2
                    and logits.shape[-1] > 1
                ):

                    batch_scores = (
                        self.torch.softmax(
                            logits,
                            dim=-1,
                        )[:, -1]
                    )

                else:

                    batch_scores = logits.reshape(-1)

                scores.extend(
                    batch_scores.float()
                    .cpu()
                    .tolist()
                )

        return np.asarray(
            scores,
            dtype=np.float32,
        )


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def rrf_fuse(rank_lists: list, k: int = 60) -> list:
    """Reciprocal Rank Fusion."""

    score = {}

    for lst in rank_lists:

        for r, pid in enumerate(
            lst,
            start=1,
        ):

            score[pid] = (
                score.get(pid, 0.0)
                + 1.0 / (k + r)
            )

    return sorted(
        score.items(),
        key=lambda x: -x[1],
    )


# ---------------------------------------------------------------------------
# Hybrid retriever
# ---------------------------------------------------------------------------

class HybridRetriever:

    def __init__(
        self,
        cfg: Config,
        bm25: BM25Retriever,
        dense: HashDenseIndex,
        qenc: QueryEncoder,
        store: PassageStore | None = None,
    ):

        self.cfg = cfg
        self.bm25 = bm25
        self.dense = dense
        self.qenc = qenc
        self.store = store

        self.reranker = None

        if cfg.reranker_enabled:

            if store is None:
                raise ValueError(
                    "PassageStore is required when "
                    "reranker_enabled=True"
                )

            self.reranker = CrossEncoderReranker(
                cfg.reranker_model,
                device=cfg.reranker_device,
                batch_size=cfg.reranker_batch_size,
                max_length=cfg.reranker_max_length,
            )

    def encode(self, queries: list) -> np.ndarray:
        return self.qenc.encode(queries)

    def search(
        self,
        queries: list,
        qvecs: np.ndarray,
        exclude: list | None = None,
        top_k: int | None = None,
    ) -> list:
        """Return best-first (pid, score) pairs."""

        sparse = self.bm25.search(
            queries,
            self.cfg.bm25_k,
        )

        _, dense_ids = self.dense.search(
            qvecs,
            self.cfg.dense_k,
        )

        limit = max(
            1,
            int(top_k or self.cfg.fused_k),
        )

        out = []

        for i in range(len(queries)):

            fused = rrf_fuse(
                [
                    [p for p, _ in sparse[i]],
                    [int(x) for x in dense_ids[i]],
                ],
                self.cfg.rrf_k,
            )

            if exclude is not None:
                fused = [
                    x for x in fused
                    if x[0] not in exclude[i]
                ]

            candidates = fused[:limit]

            if self.reranker is not None and candidates:

                # Number of candidates scored by MedCPT.
                rerank_k = min(
                    len(candidates),
                    max(
                        0,
                        int(self.cfg.reranker_top_k),
                    ),
                )

                if rerank_k == 0:
                    out.append(candidates)
                    continue

                rerank_candidates = candidates[:rerank_k]

                pids = [
                    pid
                    for pid, _ in rerank_candidates
                ]

                texts = [
                    self.store.text(pid)
                    for pid in pids
                ]

                scores = self.reranker.predict(
                    queries[i],
                    texts,
                )

                if len(scores) != len(pids):
                    raise RuntimeError(
                        "Cross-encoder returned a different "
                        "number of scores than candidate passages"
                    )

                reranked = sorted(
                    zip(
                        pids,
                        scores.tolist(),
                    ),
                    key=lambda x: x[1],
                    reverse=True,
                )

                # Retain the candidates not scored by MedCPT.
                reranked_pids = {
                    pid for pid, _ in reranked
                }

                lowest_score = reranked[-1][1]

                remaining_candidates = [
                    (pid, float(lowest_score))
                    for pid, _ in candidates
                    if pid not in reranked_pids
                ]

                final_candidates = (
                    reranked + remaining_candidates
                )

                out.append(
                    final_candidates[:limit]
                )

            else:
                # Original RRF baseline.
                out.append(candidates)

        return out
