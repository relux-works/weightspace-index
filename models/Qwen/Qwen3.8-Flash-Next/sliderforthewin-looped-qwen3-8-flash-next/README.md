# Looped-Qwen3.8-Flash-Next (Unified Merged `T=2` sidecar)

Unified merged recurrent-depth architectural sidecar (`kind: "sidecar"`) for frozen [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and [`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8), published at [`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next/tree/a54edcdd16e8336bb41bb128c9a1451f8b56bc1b).

- **Name derivation (Rule 4):** Derived directly from the publisher namespace (`sliderforthewin`) and published heading `"Looped Qwen3.8-Flash-Next"` ([upstream README](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next/blob/a54edcdd16e8336bb41bb128c9a1451f8b56bc1b/README.md)).

## ⚠️ Requires a looped-transformer runtime plugin (NOT stock `llama.cpp` / Ollama)

- **Cannot be loaded with `llama.cpp --lora`, `Ollama`, `LM Studio`, or plain `PeftModel`.**
- **Supported runtimes:**
  - **NVIDIA CUDA:** `vLLM` (`0.34+`) + [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next) plugin (or [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)) using `ckpt_final.safetensors` + `ckpt_final.json`.
  - **Apple Silicon (64 GB+ unified memory):** [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next) MLX runtime using the pre-folded BF16 sidecar `loop_adapter_mlx.safetensors` + `loop_adapter_mlx.json` (`mlx/default_t2/`).

## What it does

- Loops middle layers `L16..31` twice (`T=2` default) over 100% frozen `Qwen3.8-Flash-Next` weights (keeping Prelude `L0..15` with the 51.2B 3-gram PLE table and Coda `L32..47` single-pass).
- Combines `@superalesha`'s GSPO RLVR `<think>` recurrence scaffold with readout-protected Direct continual tuning (`dflash_bridges.*` preserved), reaching `+23.33 pp` AIME 2025, `+22.50 pp` LiveCodeBench v6, and `+12.00 pp` GPQA-Diamond while cutting tokens by `31.5%–38.3%`.
