from __future__ import annotations


def get_device(device: str = "auto"):
    """Return a PyTorch device: CUDA, Apple MPS, or CPU.

    `auto` prefers CUDA when available, then Apple Silicon MPS, then CPU.
    """
    import torch

    requested = (device or "auto").lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' was requested, but CUDA is unavailable.")
    if requested == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise RuntimeError(
                "device='mps' was requested, but PyTorch MPS is unavailable. "
                "Install an Apple-Silicon PyTorch build and check torch.backends.mps.is_available()."
            )
    if requested not in {"cuda", "mps", "cpu"}:
        raise ValueError("device must be one of: auto, cuda, mps, cpu")
    return torch.device(requested)


def get_gpu_ids(num_gpus: int | None = None) -> list[int]:
    """Visible CUDA device ids. Apple MPS is a single-device backend, not CUDA."""
    try:
        import torch
        total = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        total = 0
    ids = list(range(total))
    return ids[:num_gpus] if num_gpus else ids


def free_memory():
    """Collect Python objects and release unused CUDA/MPS allocator cache."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


# Backwards-compatible name used by earlier project versions.
def free_cuda():
    free_memory()
