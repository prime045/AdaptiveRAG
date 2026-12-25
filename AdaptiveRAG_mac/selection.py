
"""Coverage-aware passage selection."""
from __future__ import annotations

import numpy as np

from .config import Config
from .retrieval import PassageStore
from .utils import content_terms


def select_passages(
    cands: list,
    fused: dict,
    qvec: np.ndarray,
    query: str,
    store: PassageStore,
    cfg: Config,
    budget: int,
    relevance_mode: str = "rrf",
) -> list:
    """Greedy marginal-utility passage selection.

    relevance_mode="rrf":
        Blend normalized dense cosine and normalized RRF scores.

    relevance_mode="cross_encoder":
        Use normalized cross-encoder scores directly.
    """

    if not cands or budget <= 0:
        return []

    if relevance_mode not in {
        "rrf",
        "cross_encoder",
    }:
        raise ValueError(
            f"Unknown relevance_mode={relevance_mode!r}"
        )

    V = store.get_vectors(cands)

    # Dense cosine similarity.
    cos = V @ qvec

    # Scores returned by the retriever.
    scores = np.array(
        [
            fused.get(p, 0.0)
            for p in cands
        ],
        dtype=np.float32,
    )

    def minmax(values: np.ndarray) -> np.ndarray:

        span = float(
            values.max() - values.min()
        )

        if span < 1e-9:
            return (
                np.ones_like(values, dtype=np.float32)
                * 0.5
            )

        return (
            (values - values.min()) / span
        ).astype(np.float32)

    if relevance_mode == "cross_encoder":

        # MedCPT relevance is used directly.
        # Do not mix it with dense cosine similarity.
        rel = minmax(scores)

    else:

        # Original baseline scoring.
        cos_n = minmax(cos)
        rrf_n = minmax(scores)

        rel = 0.5 * cos_n + 0.5 * rrf_n

    # Pairwise passage similarity.
    sim = V @ V.T

    q_terms = content_terms(query)

    covered: set = set()
    chosen: list = []

    remaining = list(range(len(cands)))

    while remaining and len(chosen) < budget:

        best = None
        best_u = -1e9

        for i in remaining:

            red = max(
                (
                    sim[i, j]
                    for j in chosen
                ),
                default=0.0,
            )

            # Remove near-duplicate passages.
            if red >= cfg.dup_threshold:
                continue

            new_terms = (
                store.terms(cands[i]) & q_terms
            ) - covered

            gain = (
                len(new_terms)
                / max(1, len(q_terms))
            )

            utility = (
                cfg.alpha_rel * rel[i]
                + cfg.beta_gain * gain
                - cfg.gamma_red * max(red, 0.0)
            )

            if utility > best_u:
                best = i
                best_u = utility

        if (
            best is None
            or best_u < cfg.min_utility
        ):
            break

        chosen.append(best)

        covered |= (
            store.terms(cands[best]) & q_terms
        )

        remaining.remove(best)

    return [
        cands[i]
        for i in chosen
    ]


def assemble_evidence(
    sub_evidence: dict,
    question: str,
    qvec: np.ndarray,
    store: PassageStore,
    cfg: Config,
) -> list:
    """Assemble evidence with one best passage per sub-question,
    then round-robin extras.
    """

    if not sub_evidence:
        return []

    all_pids = list(
        dict.fromkeys(
            p
            for values in sub_evidence.values()
            for p in values
        )
    )

    if not all_pids:
        return []

    vectors = store.get_vectors(all_pids)

    positions = {
        pid: i
        for i, pid in enumerate(all_pids)
    }

    relevance = {
        pid: float(
            vectors[positions[pid]] @ qvec
        )
        for pid in all_pids
    }

    vector_by_pid = {
        pid: vectors[positions[pid]]
        for pid in all_pids
    }

    # Sort each sub-question's evidence by relevance
    # to the original question.
    ranked_lists = []

    for values in sub_evidence.values():

        unique = list(
            dict.fromkeys(values)
        )

        ranked_lists.append(
            sorted(
                unique,
                key=lambda pid: relevance.get(
                    pid,
                    -1.0,
                ),
                reverse=True,
            )
        )

    chosen = []

    # First pass: retain the strongest evidence
    # from every sub-question.
    for ranked in ranked_lists:

        for pid in ranked:

            if (
                pid not in chosen
                and all(
                    float(
                        vector_by_pid[pid]
                        @ vector_by_pid[old]
                    ) < cfg.dup_threshold
                    for old in chosen
                )
            ):
                chosen.append(pid)
                break

        if len(chosen) >= cfg.max_context:
            break

    # Round-robin remaining evidence across sub-questions.
    depth = 1

    while len(chosen) < cfg.max_context:

        added = False

        for ranked in ranked_lists:

            if depth >= len(ranked):
                continue

            pid = ranked[depth]

            if pid in chosen:
                continue

            pv = vector_by_pid[pid]

            if all(
                float(
                    pv @ vector_by_pid[old]
                ) < cfg.dup_threshold
                for old in chosen
            ):

                chosen.append(pid)
                added = True

                if len(chosen) >= cfg.max_context:
                    break

        if (
            not added
            and all(
                depth >= len(ranked)
                for ranked in ranked_lists
            )
        ):
            break

        depth += 1

    return chosen
