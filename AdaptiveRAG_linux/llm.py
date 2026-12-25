
"""LLM backends: vLLM for NVIDIA/Linux (default on CUDA), Hugging Face for generic
PyTorch (fallback), and MLX-LM for Apple Silicon Macs (not used on Linux)."""

from __future__ import annotations

import platform

from .config import Config
from .gpu_utils import get_device, get_gpu_ids
from .utils import chunks


class LLM:

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = get_device(cfg.device)
        self.backend = cfg.llm_backend.lower()

        # Automatically select the best backend.
        if self.backend == "auto":

            if (
                platform.system() == "Darwin"
                and platform.machine() in {"arm64", "aarch64"}
            ):
                self.backend = "mlx"

            elif self.device.type == "cuda":
                self.backend = "vllm"

            else:
                self.backend = "hf"

        # ---------------------------------------------------------
        # MLX backend - Apple Silicon
        # ---------------------------------------------------------

        if self.backend == "mlx":

            if (
                platform.system() != "Darwin"
                or platform.machine() not in {"arm64", "aarch64"}
            ):
                raise RuntimeError(
                    "The mlx backend requires an Apple-Silicon Mac."
                )

            try:
                from mlx_lm import load
                from mlx_lm.sample_utils import make_sampler

            except ImportError as exc:
                raise ImportError(
                    "Install MLX dependencies using: "
                    "pip install -r requirements-macos.txt"
                ) from exc

            self.make_sampler = make_sampler

            print(f"Loading MLX model: {cfg.mlx_model}")

            self.model, self.tok = load(cfg.mlx_model)

            print("MLX model loaded successfully.")

        # ---------------------------------------------------------
        # vLLM backend - NVIDIA GPU
        # ---------------------------------------------------------

        elif self.backend == "vllm":

            if self.device.type != "cuda":
                raise RuntimeError(
                    "vLLM requires a supported NVIDIA CUDA environment. "
                    "Use --llm_backend mlx on Apple Silicon."
                )

            import os

            os.environ.setdefault(
                "VLLM_WORKER_MULTIPROC_METHOD",
                "spawn"
            )

            try:
                from vllm import LLM as VLLM
            except ImportError as exc:
                raise ImportError(
                    "vLLM is not installed. Install it with `pip install vllm` "
                    "or run with --llm_backend hf (slower)."
                ) from exc

            gpus = get_gpu_ids(cfg.num_gpus)
            tp = cfg.tp_size or max(1, len(gpus))

            print(
                f"Loading vLLM model: {cfg.llm_model} "
                f"(tp={tp}, dtype={cfg.dtype}, "
                f"gpu_mem_util={cfg.gpu_mem_util}, "
                f"max_model_len={cfg.max_model_len})"
            )

            self.engine = VLLM(
                model=cfg.llm_model,
                tensor_parallel_size=tp,
                dtype=cfg.dtype,
                gpu_memory_utilization=cfg.gpu_mem_util,
                max_model_len=cfg.max_model_len,
                enable_prefix_caching=True,
                trust_remote_code=True,
            )

            print("vLLM model loaded successfully.")

        # ---------------------------------------------------------
        # Hugging Face backend - PyTorch
        # ---------------------------------------------------------

        elif self.backend == "hf":

            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer
            )

            self.tok = AutoTokenizer.from_pretrained(
                cfg.llm_model,
                padding_side="left",
                trust_remote_code=True
            )

            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token

            dtype = getattr(
                torch,
                cfg.dtype,
                torch.float16
            )

            if (
                self.device.type == "mps"
                and dtype == torch.bfloat16
            ):
                dtype = torch.float16

            self.model = AutoModelForCausalLM.from_pretrained(
                cfg.llm_model,
                torch_dtype=dtype,
                device_map=str(self.device),
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            ).eval()

        else:

            raise ValueError(
                f"Unknown llm_backend {self.backend!r}; "
                "use auto, mlx, vllm, or hf"
            )

    # -------------------------------------------------------------
    # Main chat interface
    # -------------------------------------------------------------

    def chat(
        self,
        conversations: list,
        max_tokens: int = 384,
        temperature: float = 0.0
    ) -> list:

        """Accept chat conversations and return one string per conversation."""

        if not conversations:
            return []

        if self.backend == "vllm":

            from vllm import SamplingParams

            sp = SamplingParams(
                temperature=temperature,
                max_tokens=max_tokens
            )

            outs = self.engine.chat(
                conversations,
                sp,
                use_tqdm=False
            )

            return [
                o.outputs[0].text.strip()
                for o in outs
            ]

        if self.backend == "mlx":

            return self._mlx_chat(
                conversations,
                max_tokens,
                temperature
            )

        return self._hf_chat(
            conversations,
            max_tokens,
            temperature
        )

    # -------------------------------------------------------------
    # MLX generation - corrected for current MLX-LM API
    # -------------------------------------------------------------

    def _mlx_chat(
        self,
        conversations,
        max_tokens,
        temperature
    ):

        from mlx_lm import generate

        results = []

        # Create a sampler using the requested temperature.
        sampler = self.make_sampler(
            temp=temperature
        )

        for conversation in conversations:

            prompt = self.tok.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True
            )

            answer = generate(
                self.model,
                self.tok,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False
            )

            results.append(answer.strip())

        return results

    # -------------------------------------------------------------
    # Hugging Face generation
    # -------------------------------------------------------------

    def _hf_chat(
        self,
        conversations,
        max_tokens,
        temperature,
        bs: int = 1
    ):

        import torch

        results = []

        # Small batches are safer on Apple MPS; CUDA can batch.
        if self.device.type == "mps":
            bs = 1
        elif self.device.type == "cuda":
            bs = max(bs, 8)

        for batch in chunks(conversations, bs):

            prompts = [
                self.tok.apply_chat_template(
                    c,
                    tokenize=False,
                    add_generation_prompt=True
                )
                for c in batch
            ]

            enc = self.tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max(
                    32,
                    self.cfg.max_model_len - max_tokens
                ),
            ).to(self.device)

            with torch.inference_mode():

                out = self.model.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=(
                        temperature if temperature > 0 else None
                    ),
                    pad_token_id=self.tok.pad_token_id,
                )

            generated = out[
                :,
                enc["input_ids"].shape[1]:
            ]

            results.extend(
                t.strip()
                for t in self.tok.batch_decode(
                    generated,
                    skip_special_tokens=True
                )
            )

        return results
