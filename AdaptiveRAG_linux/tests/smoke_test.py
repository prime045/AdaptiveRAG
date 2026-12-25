"""CPU-only logic test with a mock LLM / retriever (no GPU, no model downloads)."""
import re, zlib
import importlib.util
import sys, os
from pathlib import Path
import numpy as np

# Load the repository root as the package expected by its relative imports.
project_root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "adaptive_biorag", project_root / "__init__.py",
    submodule_search_locations=[str(project_root)],
)
package = importlib.util.module_from_spec(spec)
sys.modules["adaptive_biorag"] = package
spec.loader.exec_module(package)

from adaptive_biorag.config import Config
from adaptive_biorag.core import Passage, QAItem
from adaptive_biorag.pipeline import AdaptiveBioRAG
from adaptive_biorag.retrieval import HybridRetriever, PassageStore, rrf_fuse
from adaptive_biorag.evaluate import evaluate
from adaptive_biorag.utils import validate_citations, extract_json
from adaptive_biorag.reasoning import assess_batch

DIM = 64
def embed(text):
    v = np.zeros(DIM, np.float32)
    for w in re.findall(r"[a-z]+", text.lower()):
        v[zlib.crc32(w.encode()) % DIM] += 1
    return v / (np.linalg.norm(v) + 1e-9)

texts = ["metformin lowers blood glucose in type 2 diabetes", "metformin lowers blood glucose in type 2 diabetes patients",
         "statins reduce LDL cholesterol and cardiovascular risk", "aspirin inhibits platelet aggregation",
         "BRCA1 mutations raise breast cancer risk", "insulin resistance drives type 2 diabetes"]
store = PassageStore([Passage(i, str(i), "", t) for i, t in enumerate(texts)])
store.vecs = np.stack([embed(t) for t in texts]).astype(np.float16)

class FakeRet:
    reranker = None          # pipeline checks this attribute (MedCPT reranker disabled)
    def encode(self, qs): return np.stack([embed(q) for q in qs])
    def search(self, qs, qv, exclude=None, top_k=None):
        out = []
        for i, v in enumerate(qv):
            sc = store.vecs.astype(np.float32) @ v
            r = [(int(p), 1 / (60 + k + 1)) for k, p in enumerate(np.argsort(-sc)) if not exclude or p not in exclude[i]]
            out.append(r[:(top_k or 5)])
        return out

class FakeLLM:
    def chat(self, convs, max_tokens=0, temperature=0.0):
        outs = []
        for c in convs:
            sys_, user = c[0]["content"], c[1]["content"]
            if "triage" in sys_: outs.append("COMPLEX" if "and" in user else "SIMPLE")
            elif "decompose" in sys_: outs.append('{"subquestions": ["What does metformin do?", "What drives type 2 diabetes?"]}')
            elif "sufficiency" in sys_: outs.append('{"sufficient": true, "missing": ""}')
            else: outs.append("Answer: yes\nExplanation: Supported [Doc-1] and bogus [Doc-99].")
        return outs

cfg = Config(mode="adaptive", router_mode="hybrid")
pipe = AdaptiveBioRAG(cfg, store, FakeRet(), FakeLLM())
items = [QAItem("1", "Does metformin lower glucose?", "pubmedqa", "pubmedqa", gold="yes"),
         QAItem("2", "How does metformin work and what drives type 2 diabetes, and why does insulin resistance matter?",
                "pubmedqa", "pubmedqa", gold="yes")]
tr = pipe.run(items)
for t in tr:
    print(t.route, t.state.to_dict(), t.final_pids, t.answer, t.cited, t.invalid_cited)
assert tr[1].route == "complex" and tr[1].state.stop_reason == "all_covered"
assert tr[0].invalid_cited == [99] and 99 not in tr[0].cited  # bogus citation flagged
assert '[Doc-99]' not in tr[0].explanation
assert len(set(tr[0].final_pids)) == len(tr[0].final_pids)
assert not ({0, 1} <= set(tr[0].final_pids))                  # near-duplicate removed
print(rrf_fuse([[1, 2, 3], [3, 1, 4]])[:2], validate_citations("x [Doc-1, Doc-7] y", 3), extract_json('```json\n{"a":1}\n```'))
print(evaluate(tr)["diagnostics"])

# Regression: malformed sufficiency output must remain unresolved, never become True.
class MalformedLLM:
    def chat(self, convs, max_tokens=0, temperature=0.0):
        return ["I think this is enough, but no JSON verdict." for _ in convs]

assert assess_batch(MalformedLLM(), [("question", "subquestion", ["some passage text"])])[0][0] is False

# Regression: a simple query with insufficient selected evidence is promoted to complex retrieval.
class EscalatingLLM(FakeLLM):
    def __init__(self):
        self.suff_calls = 0
    def chat(self, convs, max_tokens=0, temperature=0.0):
        outs = []
        for c in convs:
            sys_, user = c[0]["content"], c[1]["content"]
            if "sufficiency" in sys_:
                self.suff_calls += 1
                outs.append('{"sufficient": false, "missing": "specific outcome evidence"}'
                            if self.suff_calls == 1 else '{"sufficient": true, "missing": ""}')
            elif "decompose" in sys_:
                outs.append('{"subquestions": ["What does metformin do?"]}')
            elif "triage" in sys_:
                outs.append("SIMPLE")
            else:
                outs.append("Answer: yes\nExplanation: Supported [Doc-1].")
        return outs

escalating_llm = EscalatingLLM()
escalating_cfg = Config(mode="simple_only", simple_sufficiency_check=True)
escalated_trace = AdaptiveBioRAG(escalating_cfg, store, FakeRet(), escalating_llm).run([
    QAItem("3", "Does metformin lower glucose?", "pubmedqa", "pubmedqa", gold="yes")
])[0]
assert escalated_trace.simple_escalated is True
assert escalated_trace.route == "complex"
assert escalated_trace.state.stop_reason == "all_covered"

# Regression: the optional cross-encoder ranking is applied after RRF and its scores
# determine the final order (without requiring a downloaded model in this unit test).
class DummyBM25:
    def search(self, queries, k):
        return [[(0, 0.02), (1, 0.01)]]
class DummyDense:
    def search(self, qvecs, k):
        return np.asarray([[0.9, 0.8]], dtype=np.float32), np.asarray([[0, 1]])
class DummyQEnc:
    def encode(self, queries):
        return np.zeros((len(queries), DIM), dtype=np.float32)
class DummyReranker:
    def predict(self, query, passages):
        return np.asarray([-3.0, 8.0], dtype=np.float32)

rerank_cfg = Config(reranker_enabled=False, fused_k=2)
rerank_ret = HybridRetriever(rerank_cfg, DummyBM25(), DummyDense(), DummyQEnc(), store=store)
rerank_ret.reranker = DummyReranker()
reranked = rerank_ret.search(["query"], np.zeros((1, DIM), dtype=np.float32), top_k=2)
assert reranked[0][0][0] == 1 and reranked[0][1][0] == 0
print("SMOKE OK")
