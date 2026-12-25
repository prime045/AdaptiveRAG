"""Check that the Python environment can use Apple Silicon MPS and MLX-LM."""
import platform
import sys

print("Python:", sys.version.split()[0])
print("Architecture:", platform.machine())
print("Platform:", platform.platform())

try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("MPS built:", torch.backends.mps.is_built())
    print("MPS available:", torch.backends.mps.is_available())
    if torch.backends.mps.is_available():
        x = torch.randn(512, 512, device="mps")
        y = x @ x
        torch.mps.synchronize()
        print("MPS matrix multiplication: OK", tuple(y.shape))
except Exception as exc:
    print("PyTorch/MPS check failed:", repr(exc))
    raise

try:
    import mlx
    import mlx_lm
    print("MLX:", getattr(mlx, "__version__", "installed"))
    print("mlx_lm: installed")
except ImportError as exc:
    print("MLX-LM not installed:", exc)
    print("Install with: pip install -r requirements-macos.txt")
