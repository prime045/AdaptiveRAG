"""One-time downloads for the Linux server (needs internet access).

  python download_data.py            # PubMedQA + all models
  python download_data.py --data     # PubMedQA only
  python download_data.py --models   # models only

Run this on a machine WITH internet. If the GPU server has no internet, run it
elsewhere and copy `data/` and `~/.cache/huggingface` to the server.
"""
import argparse
import os

ap = argparse.ArgumentParser()
ap.add_argument("--data", action="store_true")
ap.add_argument("--models", action="store_true")
ap.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
ap.add_argument("--embed", default="BAAI/bge-large-en-v1.5")
ap.add_argument("--reranker", default="ncbi/MedCPT-Cross-Encoder")
args = ap.parse_args()
do_all = not (args.data or args.models)

if args.data or do_all:
    from datasets import load_dataset
    out = "data/PubMedQA/pqa_labeled"
    if os.path.exists(out):
        print(f"[skip] {out} already exists")
    else:
        ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        ds.save_to_disk(out)
        print(f"[ok] saved PubMedQA -> {out}  ({ds})")

if args.models or do_all:
    from huggingface_hub import snapshot_download
    for repo in (args.llm, args.embed, args.reranker):
        print(f"[download] {repo}")
        snapshot_download(repo_id=repo)
    print("[ok] models cached in ~/.cache/huggingface")
