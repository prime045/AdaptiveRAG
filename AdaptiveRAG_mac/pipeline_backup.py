
"""AdaptiveBioRAG pipeline."""
from __future__ import annotations

import re
from collections import defaultdict

from .config import Config
from .core import EvidenceState, QAItem, Trace
from .llm import LLM
from .prompts import gen_msgs
from .reasoning import (
    ComplexityRouter,
    assess_batch,
    decompose_batch,
)
from .retrieval import HybridRetriever, PassageStore
from .selection import (
    assemble_evidence,
    select_passages,
)
from .utils import validate_citations


class AdaptiveBioRAG:

    def __init__(
        self,
        cfg: Config,
        store: PassageStore,
        retriever: HybridRetriever,
        llm: LLM,
    ):

        self.cfg = cfg
        self.store = store
        self.ret = retriever
        self.llm = llm

        self.router = ComplexityRouter(
            cfg,
            llm,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self, items: list) -> list:

        traces = [
            Trace(item=it)
            for it in items
        ]

        self._route(traces)

        self._simple_path(
            [
                t for t in traces
                if t.route == "simple"
            ]
        )

        self._complex_path(
            [
                t for t in traces
                if t.route == "complex"
            ]
        )

        self._generate(traces)

        return traces

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def _route(self, traces):

        if self.cfg.mode == "simple_only":

            labels = [
                "simple"
                for _ in traces
            ]

        elif self.cfg.mode == "complex_only":

            labels = [
                "complex"
                for _ in traces
            ]

        else:

            labels = self.router.classify(
                [
                    t.item.question
                    for t in traces
                ]
            )

        for t, label in zip(traces, labels):
            t.route = label

    # ------------------------------------------------------------------
    # Simple retrieval path
    # ------------------------------------------------------------------

    def _simple_path(self, ts):

        if not ts:
            return

        qs = [
            t.item.question
            for t in ts
        ]

        qv = self.ret.encode(qs)

        hits = self.ret.search(
            qs,
            qv,
        )

        assessment_jobs = []
        assessment_traces = []

        # Select evidence for simple questions.
        for t, q, v, h in zip(
            ts,
            qs,
            qv,
            hits,
        ):

            fused = dict(h)

            relevance_mode = (
                "cross_encoder"
                if self.ret.reranker is not None
                else "rrf"
            )

            t.final_pids = select_passages(
                [p for p, _ in h],
                fused,
                v,
                q,
                self.store,
                self.cfg,
                self.cfg.simple_budget,
                relevance_mode=relevance_mode,
            )

            if self.cfg.simple_sufficiency_check:

                assessment_traces.append(t)

                assessment_jobs.append(
                    (
                        q,
                        q,
                        [
                            self.store.text(pid)[
                                :self.cfg.passage_char_limit
                            ]
                            for pid in t.final_pids
                        ],
                    )
                )

            else:

                t.state = EvidenceState(
                    covered=[q] if t.final_pids else [],
                    unresolved=[],
                    stop_reason="single_step_check_disabled",
                )

        escalated = []

        if assessment_jobs:

            verdicts = assess_batch(
                self.llm,
                assessment_jobs,
            )

            for t, q, (ok, missing) in zip(
                assessment_traces,
                [
                    t.item.question
                    for t in assessment_traces
                ],
                verdicts,
            ):

                t.sufficiency_verdicts.append(
                    {
                        "subquestion": q,
                        "sufficient": ok,
                        "missing": missing,
                        "stage": "simple",
                    }
                )

                if ok:

                    t.state = EvidenceState(
                        covered=[q],
                        unresolved=[],
                        stop_reason="single_step_sufficient",
                    )

                else:

                    # Escalate simple questions when
                    # evidence is insufficient.
                    t.route = "complex"
                    t.simple_escalated = True

                    escalated.append(t)

        if escalated:
            self._complex_path(escalated)

    # ------------------------------------------------------------------
    # Complex retrieval path
    # ------------------------------------------------------------------

    def _complex_path(self, ts):

        if not ts:
            return

        cfg = self.cfg

        subs = decompose_batch(
            self.llm,
            [
                t.item
                for t in ts
            ],
            cfg,
        )

        for t, s in zip(ts, subs):

            t.subquestions = s

            t.state = EvidenceState(
                covered=[],
                unresolved=list(s),
                stop_reason=None,
            )

            t.sub_evidence = {
                x: []
                for x in s
            }

        # Iterative retrieval.
        for it in range(cfg.max_iterations):

            jobs = [
                (t, s)
                for t in ts
                if t.state.stop_reason is None
                for s in t.state.unresolved
            ]

            if not jobs:
                break

            queries = [
                (
                    s + " " + t.missing.get(s, "")
                ).strip()
                for t, s in jobs
            ]

            qv = self.ret.encode(queries)

            if cfg.adaptive_retrieval_depth:

                candidate_k = min(
                    cfg.fused_k
                    + it * cfg.retrieval_depth_step,
                    cfg.fused_k_max,
                )

            else:

                candidate_k = cfg.fused_k

            hits = self.ret.search(
                queries,
                qv,
                exclude=[
                    set(t.sub_evidence[s])
                    for t, s in jobs
                ],
                top_k=candidate_k,
            )

            gained = defaultdict(int)

            # Select new evidence for each sub-question.
            for (t, s), q, v, h in zip(
                jobs,
                queries,
                qv,
                hits,
            ):

                relevance_mode = (
                    "cross_encoder"
                    if self.ret.reranker is not None
                    else "rrf"
                )

                sel = select_passages(
                    [p for p, _ in h],
                    dict(h),
                    v,
                    q,
                    self.store,
                    cfg,
                    cfg.per_sub_budget,
                    relevance_mode=relevance_mode,
                )

                new = [
                    p for p in sel
                    if p not in t.sub_evidence[s]
                ]

                t.sub_evidence[s].extend(new)

                gained[id(t)] += len(new)

            # Check evidence sufficiency.
            verdicts = assess_batch(
                self.llm,
                [
                    (
                        t.item.question,
                        s,
                        [
                            self.store.text(p)[
                                :cfg.passage_char_limit
                            ]
                            for p in t.sub_evidence[s]
                        ],
                    )
                    for t, s in jobs
                ],
            )

            for (t, s), (ok, missing) in zip(
                jobs,
                verdicts,
            ):

                t.sufficiency_verdicts.append(
                    {
                        "subquestion": s,
                        "sufficient": ok,
                        "missing": missing,
                        "stage": "complex",
                    }
                )

                if ok:

                    t.state.unresolved.remove(s)
                    t.state.covered.append(s)

                    t.missing.pop(s, None)

                else:

                    t.missing[s] = missing

            # Stop criteria.
            active = {
                id(t): t
                for t, _ in jobs
            }

            for t in active.values():

                t.iterations += 1

                if not t.state.unresolved:

                    t.state.stop_reason = "all_covered"

                elif gained[id(t)] == 0:

                    t.state.stop_reason = "no_new_evidence"

                elif it == cfg.max_iterations - 1:

                    t.state.stop_reason = "max_iterations"

        for t in ts:

            if t.state.stop_reason is None:
                t.state.stop_reason = "max_iterations"

        # Final evidence assembly.
        qv = self.ret.encode(
            [
                t.item.question
                for t in ts
            ]
        )

        for t, v in zip(ts, qv):

            t.final_pids = assemble_evidence(
                t.sub_evidence,
                t.item.question,
                v,
                self.store,
                cfg,
            )

    # ------------------------------------------------------------------
    # Generation and citation validation
    # ------------------------------------------------------------------

    def _generate(self, traces):

        cfg = self.cfg

        ptxt = {
            id(t): [
                self.store.text(p)
                for p in t.final_pids
            ]
            for t in traces
        }

        outs = self.llm.chat(
            [
                gen_msgs(
                    t.item,
                    ptxt[id(t)],
                    cfg.passage_char_limit,
                )
                for t in traces
            ],
            max_tokens=cfg.max_new_tokens,
        )

        for t, o in zip(traces, outs):
            self._finalise(t, o)

        # One citation repair attempt.
        retry = [
            t for t in traces
            if t.final_pids and not t.cited
        ]

        if retry:

            outs = self.llm.chat(
                [
                    gen_msgs(
                        t.item,
                        ptxt[id(t)],
                        cfg.passage_char_limit,
                        retry=True,
                    )
                    for t in retry
                ],
                max_tokens=cfg.max_new_tokens,
            )

            for t, o in zip(retry, outs):

                t.gen_retried = True

                self._finalise(t, o)

    def _finalise(self, t: Trace, raw: str):

        t.raw_answer = raw

        cleaned, valid, invalid = validate_citations(
            raw,
            len(t.final_pids),
        )

        t.cited = valid
        t.invalid_cited = invalid

        t.citation_ok = (
            bool(valid)
            and not invalid
        )

        m = re.search(
            r"Answer:\s*(.*?)(?:\n\s*Explanation:|\Z)",
            cleaned,
            re.S | re.I,
        )

        t.answer = (
            m.group(1)
            if m
            else cleaned
        ).strip()

        e = re.search(
            r"Explanation:\s*(.*)",
            cleaned,
            re.S | re.I,
        )

        t.explanation = (
            e.group(1).strip()
            if e
            else ""
        )
