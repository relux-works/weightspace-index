# Looped-Qwen4-35B-A3B (T=3 pure-recurrence sidecar)

Pure-recurrence architectural sidecar (`kind: "sidecar"`) for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), published by Jason Titus at [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6).

- **Name derivation (Rule 4):** Derived directly from the author's namespace (`sliderforthewin`) and published model card heading: `"Looped-Qwen4-35B-A3B"` ([upstream README](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/blob/7b08957d6bf36562a825e3c248285c37f6c361b6/README.md)).

## What it does

- Leaves **100% of `Qwen4-35B-A3B` base weights frozen** and uses **zero layer LoRA weights** (`lora_b == 0.0`, `strip_zero_loras: true`).
- Loops the middle 16 layers (`L12..27`, four `[3 GDN + 1 QSA]` macro-blocks) for `T=2` or `T=3` passes while Prelude `L0..11` and Coda `L28..39` run once per token (effective depth `72` layers at `T=3`).
- Adds only 4-stream HyperConnection `HCWorkspaceEntry` (`rank=128`, `s_hat_mode="rms_match"`) and four QSA boundary `HCCrossPassMixers` (`L15, 19, 23, 27`, `rank=128`, `mixer_source="core_exit"`).

## Indexed artifacts (`v1`, pinned rev `7b08957`)

- `loop_adapter_mlx.safetensors` (`23,923,960` bytes) + `loop_adapter_mlx.json` (`799` bytes): pre-folded 22.8 MB BF16 `T=3` sidecar (`loop/` and identical `sushi/default_t3/` upstream) for [`beamivalice/sushi`](https://github.com/jasontitus/loopedqwen-next/blob/main/docs/SUSHI_QWEN4_35B.md) (`v1.9.1+`).
- `ckpt_best_alesha_v3.safetensors` (`104,617,112` bytes) + `ckpt_best_alesha_v3.json` (`1,240` bytes): canonical `alesha_v3` multi-horizon (`T=1..8`) sidecar for the zero-fork `vLLM` plugin [`vllm_looped_qwen38`](https://github.com/jasontitus/loopedqwen).
- Upstream also provides `mlx/default_t3/` (`24,515,568` bytes, Hibana `v4` / `delta_rms_match`) and `T=2` exports in the same pinned commit.

## Runtime caveats

- **Not a PEFT or GGUF LoRA:** This sidecar modifies the runtime forward graph (recurrent looping + cross-pass HyperConnection mixers) and cannot be loaded with `llama.cpp --lora`, `Ollama`, or plain `PeftModel`.
- **Supported runtimes:**
  - **Apple Silicon:** `beamivalice/sushi` (`v1.9.1+`) with `--loop <sidecar-dir> --loop-depth 3` on a `Qwen4-35B-A3B` Cooler pack (STQ or BF16).
  - **NVIDIA GPU:** official `vLLM` (`0.19.1rc1+` with `qwen4_moe`) + the zero-fork `vllm_looped_qwen38` plugin from [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen).
- **Safe formats only:** Only `.safetensors` and `.json` files are indexed; no Python or native plugin binaries are hosted or referenced by locators.
