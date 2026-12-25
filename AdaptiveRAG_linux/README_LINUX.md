# AdaptiveBioRAG on a Linux GPU server (CUDA + vLLM)

## 1. Environment
```bash
conda create -n adaptivebiorag python=3.10 -y     # skip if it already exists
conda activate adaptivebiorag
nvidia-smi                                        # pick a GPU with enough free memory
pip install vllm                                  # installs the matching torch
pip install -r requirements.txt
python check_gpu.py
```

## 2. One-time downloads (needs internet)
```bash
python download_data.py          # PubMedQA -> data/PubMedQA/pqa_labeled + HF models
```

## 3. Tests
```bash
python tests/smoke_test.py                 # CPU logic test, prints SMOKE OK
bash run_linux.sh 10 test10                # 10 real questions end-to-end
```

## 4. Real runs
```bash
bash run_linux.sh 300 pubmedqa_300_v2_1                         # baseline adaptive
bash run_linux.sh 300 pubmedqa_300_medcpt --reranker_enabled true
GPU=1 bash run_linux.sh 300 other_run                           # use GPU 1
```
Outputs: `outputs/<run_name>/pubmedqa_adaptive_{predictions.jsonl,metrics.json}`, logs in `logs/<run_name>.log`.

Long runs: `tmux new -s rag` (or `nohup bash run_linux.sh 300 name > /dev/null 2>&1 &`).

## 5. Analysis
```bash
python analyze_v2_errors.py outputs/<run_name>/pubmedqa_adaptive_predictions.jsonl
```

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Free memory ... less than desired GPU memory utilization` | GPU is shared: add `--gpu_mem_util 0.5` (or pick another GPU) |
| CUDA out of memory | lower `--gpu_mem_util`, `--batch_size 8`, `--max_model_len 4096` |
| vLLM install/start fails | `--llm_backend hf` (slower, same results logic) |
| No internet on the server | run `download_data.py` elsewhere, copy `data/` and `~/.cache/huggingface`, then `export HF_HUB_OFFLINE=1` |
