"""LLM-driven components: complexity estimation, decomposition, evidence sufficiency."""
from __future__ import annotations

import re

from .config import Config
from .core import QAItem
from .llm import LLM
from .prompts import decompose_msgs, router_msgs, sufficiency_msgs
from .utils import content_terms, extract_json

_COMPLEX_CUES = re.compile(
    r"\b(compare|compared|versus|vs\.?|difference|differences|relationship|mechanism|mechanisms|"
    r"why|how does|how do|both|respectively|in addition|as well as|which of the following|"
    r"impact|interplay|combination|pathway|pathways|risk factors|complications)\b", re.I)


def heuristic_complexity(q: str) -> float:
    """Cheap score in [0, 1]; higher = more likely to need multi-step retrieval."""
    words = len(q.split())
    s = 0.0
    s += min(words / 60.0, 0.4)
    s += 0.15 * min(len(_COMPLEX_CUES.findall(q)), 2)
    s += 0.10 * min(len(re.findall(r"\b(and|or)\b", q, re.I)), 3)
    s += 0.10 * max(q.count("?") - 1, 0)
    s += 0.05 * min(q.count(","), 3)
    return min(s, 1.0)


class ComplexityRouter:
    def __init__(self, cfg: Config, llm: LLM | None):
        self.cfg, self.llm = cfg, llm
        self.lo, self.hi = 0.25, 0.60

    def classify(self, questions: list) -> list:
        mode = self.cfg.router_mode
        scores = [heuristic_complexity(q) for q in questions]
        labels = [None] * len(questions)
        need_llm = []
        for i, s in enumerate(scores):
            if mode == "heuristic" or (mode == "hybrid" and (s <= self.lo or s >= self.hi)):
                labels[i] = "complex" if s >= (self.hi if mode == "hybrid" else 0.45) else "simple"
            else:
                need_llm.append(i)
        if need_llm and self.llm is not None:
            outs = self.llm.chat([router_msgs(questions[i]) for i in need_llm], max_tokens=4)
            for i, o in zip(need_llm, outs):
                labels[i] = "complex" if "COMPLEX" in o.upper() else "simple"
        return [l or "simple" for l in labels]


def _valid_subquestions(question: str, candidates: list, max_subquestions: int) -> list:
    """Conservatively reject malformed, empty, repetitive or excessively long outputs."""
    cleaned = []
    seen = set()
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        value = re.sub(r"\s+", " ", candidate).strip(" \t\r\n-•")
        key = value.casefold()
        if len(value.split()) < 3 or len(value.split()) > 60 or key in seen:
            continue
        if key in {"what is the answer", "answer the question", "unknown"}:
            continue
        # Reject obviously unrelated generated sub-questions. This is deliberately
        # a low bar because biomedical synonyms may not share many surface words.
        q_terms = content_terms(question)
        sub_terms = content_terms(value)
        if q_terms and sub_terms and not (q_terms & sub_terms):
            continue
        seen.add(key)
        cleaned.append(value)
        if len(cleaned) >= max_subquestions:
            break
    # A single validated question is safer than fabricated/irrelevant decomposition.
    return cleaned or [question]


def decompose_batch(llm: LLM, items: list, cfg: Config) -> list:
    outs = llm.chat([decompose_msgs(it, cfg.max_subquestions) for it in items], max_tokens=300)
    res = []
    for it, o in zip(items, outs):
        data = extract_json(o)
        if isinstance(data, dict):
            raw = data.get("subquestions", [])
        elif isinstance(data, list):
            raw = data
        else:
            raw = []
        res.append(_valid_subquestions(it.question, raw, cfg.max_subquestions))
    # Defensive fallback if the backend returned fewer outputs than inputs.
    while len(res) < len(items):
        res.append([items[len(res)].question])
    return res


def assess_batch(llm: LLM, jobs: list) -> list:
    """Return conservative evidence verdicts; malformed model output is never sufficient.

    jobs: [(question, subquestion, [passage_text,...])] -> [(sufficient, missing)]
    A malformed/missing verdict remains unresolved so the caller can retrieve again
    or stop explicitly as unresolved rather than silently accepting weak evidence.
    """
    verdicts = [(False, "no relevant evidence retrieved") for _ in jobs]
    todo = [i for i, (_, _, passages) in enumerate(jobs) if passages]
    if not todo:
        return verdicts
    outs = llm.chat([sufficiency_msgs(*jobs[i]) for i in todo], max_tokens=100)
    for pos, i in enumerate(todo):
        if pos >= len(outs):
            verdicts[i] = (False, "sufficiency response missing; retrieve more evidence")
            continue
        data = extract_json(outs[pos])
        if not isinstance(data, dict) or "sufficient" not in data:
            verdicts[i] = (False, "sufficiency response malformed; retrieve more evidence")
            continue
        raw = data["sufficient"]
        if isinstance(raw, bool):
            sufficient = raw
        elif isinstance(raw, str) and raw.strip().lower() in {"true", "false"}:
            sufficient = raw.strip().lower() == "true"
        else:
            verdicts[i] = (False, "sufficiency verdict invalid; retrieve more evidence")
            continue
        missing = str(data.get("missing", "") or "").strip()
        if not sufficient and not missing:
            missing = "specific evidence needed to answer this sub-question"
        verdicts[i] = (sufficient, missing)
    return verdicts
