# Looped-Qwen3.8-27B (`v3.1` recurrent-depth sidecar)

Recurrent-depth architectural sidecar (`kind: "sidecar"`) for frozen [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), published by Jason Titus at [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/tree/689aa0f7a9ed2e07dae9e56843da45991111a3fa).

- **Name derivation (Rule 4):** Derived directly from the author's namespace (`sliderforthewin`) and published heading `"Looped Qwen3.8-27B"` ([upstream README](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/blob/689aa0f7a9ed2e07dae9e56843da45991111a3fa/README.md)).

## ⚠️ Requires a looped-transformer runtime plugin (NOT stock `llama.cpp` / Ollama)

- **Cannot be loaded with `llama.cpp --lora`, `Ollama`, `LM Studio`, or plain `PeftModel`.**
- **Supported runtimes (zero-fork plugins):**
  - **NVIDIA CUDA:** official `vLLM` (`0.34+`) + [`vllm_looped_qwen38`](https://github.com/jasontitus/loopedqwen) (`pip install "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"`).
  - **Apple Silicon:** `mlx-serve` (`v26.11.4+`) + the author's plugin from [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (supports 8-bit, 4-bit, and 1.76-bit Bonsai; `.dylib` binaries are excluded from Weightspace Index under Rule 8).

## What it does

- Leaves `Qwen/Qwen3.8-27B` base weights 100% frozen; wraps middle layers `24..39` in a 62.8M-parameter (**240 MB**) `gated_workspace` sidecar (`WorkspaceEntry` + `CrossPassMixer` + pass-gated rank-16 LoRA) scaling effective depth from 64 to 80 (`T=2`) or 96 (`T=3`) layers at runtime.
- `v1` indexes the author's default `v3.1/ckpt_200.safetensors` (`251,489,886` bytes) + `v3.1/ckpt_200.json` (`528` bytes), which is also the default checkpoint loaded by `vllm_looped_qwen38`.
- Upstream also provides `ckpt_final.safetensors` (`v3`) and the optional 810 MB calibrated BF16 MTP speculative drafter (`model-mtp.safetensors`) in the same pinned revision.
