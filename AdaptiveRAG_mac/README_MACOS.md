# Running AdaptiveBioRAG on Apple Silicon (M1–M5)

This setup uses PyTorch MPS for embedding and dense retrieval, and MLX-LM for local LLM generation. It does **not** use CUDA or vLLM. The original `requirements.txt` remains intended for the existing NVIDIA/Linux environment.

## 1. Create an isolated environment

Use native ARM64 Python (not an x86 Python running under Rosetta). Python 3.11 is a good compatibility choice.

```bash
uname -m                         # should print arm64
xcode-select --install           # if command-line tools are not installed
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
pip install -r requirements-macos.txt
```

## 2. Verify Apple GPU and MLX

```bash
python check_macos.py
```

The important line is `MPS available: True`. The M5 GPU is exposed to PyTorch as `mps`; it is not exposed as an NVIDIA CUDA device.

## 3. Run the CPU-only logic test

```bash
python tests/smoke_test.py
```

## 4. Run a small real-model test

The Mac defaults select the `mlx` backend automatically on Apple Silicon and use the 4-bit model `mlx-community/Qwen2.5-7B-Instruct-4bit`. The first run downloads model weights from Hugging Face.

```bash
python run.py --dataset pubmedqa --limit 10 --device mps --llm_backend mlx
```

Then increase the sample size after confirming the run completes:

```bash
python run.py --dataset pubmedqa --limit 100 --device mps --llm_backend mlx
```

For an explicitly smaller model / lower memory test, use an MLX-compatible smaller checkpoint and pass its repository with `--mlx_model`.

## 5. Important memory notes for a 16-GB M5

- Unified memory is shared by macOS, the embedding model, dense index, LLM weights, and generation cache.
- The default Mac LLM is a 4-bit MLX Qwen2.5-7B checkpoint (about 4.3 GB of weights on the Hub); this is much more practical than loading the full 7B model in FP16.
- The default question `batch_size` is 16. `max_model_len=4096` applies to the Transformers/HF backend; MLX-LM uses the loaded model/tokenizer context handling.
- Corpus embedding on MPS is single-process and caps the effective embedding batch at 16. It does not spawn CUDA workers.
- If memory pressure occurs, close memory-heavy apps, lower `batch_size`, lower `embed_batch_size`, or use a smaller MLX model.
- Keep `--use_hashing true` initially. Hashing reduces the cost of scanning the dense index.

## 6. Backend selection

```bash
# Apple Silicon: MLX LLM + MPS retrieval (recommended)
python run.py --dataset pubmedqa --device mps --llm_backend mlx

# Apple Silicon: Transformers LLM on MPS (not recommended for full-precision 7B on 16 GB)
python run.py --dataset pubmedqa --device mps --llm_backend hf

# NVIDIA/Linux: existing CUDA + vLLM route
python run.py --dataset pubmedqa --device cuda --llm_backend vllm --num_gpus 1

# CPU fallback
python run.py --dataset pubmedqa --device cpu --llm_backend hf
```

## 7. Data and outputs

Keep your dataset files and corpus paths as before. Predictions and metrics are written under `outputs/`; embedding cache files are written under `.cache/`.

The embedding cache key now hashes the complete passage text and embedding configuration, so changing any passage invalidates the old corpus embedding cache.

## 8. Optional MedCPT reranking and evidence checks

See `EXPERIMENT_GUIDE.md` for reproducible baseline-vs-MedCPT commands and the PubMedQA corpus-independence caveat. MedCPT reranking is disabled by default; enable it with `--reranker_enabled true`. On Apple Silicon, keep `--reranker_device cpu` initially.

The updated pipeline also checks evidence sufficiency on the simple path, escalates insufficient cases to multi-step retrieval, rejects malformed sufficiency verdicts, validates decomposition output, balances final evidence across subquestions, and increases candidate depth over complex-path iterations. These behaviours can be disabled or tuned through the corresponding `Config` command-line flags.
