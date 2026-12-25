from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # ---- models -----------------------------------------------------------
    embed_model: str = "BAAI/bge-large-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    max_seq_length: int = 512
    embed_batch_size: int = 256          # capped automatically on Apple Silicon
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    mlx_model: str = "mlx-community/Qwen2.5-7B-Instruct-4bit"
    llm_backend: str = "auto"            # auto | mlx | vllm | hf
    device: str = "auto"                 # auto | cuda | mps | cpu
    num_gpus: int | None = None          # None -> use every visible GPU
    tp_size: int | None = None           # vLLM tensor-parallel size; None -> num_gpus
    gpu_mem_util: float = 0.80           # leave ~20% free for dense-index shards + query encoder
    max_model_len: int = 4096            # conservative default for 16-GB unified-memory Macs
    dtype: str = "bfloat16"

    # ---- retrieval ----------------------------------------------------------
    bm25_k: int = 100
    dense_k: int = 100
    rrf_k: int = 60                      # RRF constant
    fused_k: int = 30                    # candidates passed to selection
    adaptive_retrieval_depth: bool = True
    fused_k_max: int = 50
    retrieval_depth_step: int = 10
    reranker_enabled: bool = True       # enable MedCPT after RRF
    reranker_model: str = "ncbi/MedCPT-Cross-Encoder"
    reranker_top_k: int = 50
    reranker_batch_size: int = 4
    reranker_max_length: int = 512
    reranker_device: str = "cpu"         # keep separate from MLX unified-memory use
    use_hashing: bool = True             # sign-random-projection codes + exact re-scoring
    hash_bits: int = 1024
    hash_seed: int = 13
    rescore_mult: int = 8                # re-score top (k * mult) Hamming candidates exactly

    # ---- selection ----------------------------------------------------------
    alpha_rel: float = 1.0               # relevance weight
    beta_gain: float = 0.6               # new query-term coverage weight
    gamma_red: float = 0.8               # redundancy penalty
    dup_threshold: float = 0.93          # cosine above which two passages are duplicates
    min_utility: float = 0.20            # stop adding passages below this marginal utility
    simple_budget: int = 5
    simple_sufficiency_check: bool = True
    per_sub_budget: int = 3
    max_context: int = 8                 # passages given to the generator

    # ---- routing / iteration -----------------------------------------------
    mode: str = "adaptive"               # adaptive | simple_only | complex_only
    router_mode: str = "hybrid"          # heuristic | llm | hybrid
    max_subquestions: int = 4
    max_iterations: int = 3

    # ---- generation ---------------------------------------------------------
    max_new_tokens: int = 384
    passage_char_limit: int = 1200
    batch_size: int = 16                 # questions processed in lock-step per batch

    def to_dict(self):
        return asdict(self)
