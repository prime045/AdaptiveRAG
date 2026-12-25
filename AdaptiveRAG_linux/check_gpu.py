"""Sanity-check the Linux GPU environment before a real run."""
import platform
import sys

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())

import torch
print("PyTorch:", torch.__version__, "| built for CUDA", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("CUDA is NOT available - check the NVIDIA driver / CUDA_VISIBLE_DEVICES / torch build.")

for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    print(f"  cuda:{i}  {torch.cuda.get_device_name(i)}  "
          f"free {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
x = torch.randn(2048, 2048, device="cuda")
torch.cuda.synchronize()
print("CUDA matmul OK", tuple((x @ x).shape))
print("bf16 supported:", torch.cuda.is_bf16_supported())

for mod in ("vllm", "transformers", "sentence_transformers", "bm25s", "datasets"):
    try:
        m = __import__(mod)
        print(f"{mod}: {getattr(m, '__version__', 'installed')}")
    except Exception as e:
        print(f"{mod}: NOT importable -> {e!r}")
