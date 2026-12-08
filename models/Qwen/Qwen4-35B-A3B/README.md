# Qwen/Qwen4-35B-A3B

Generated from the files in this folder by `weightspace generate`; do not edit.

## Profiles

| Profile | Source | Files |
|---|---|---|
| `bf16` | [Qwen/Qwen4-35B-A3B@849378c](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) | 33 |
| `fp8` | [Qwen/Qwen4-35B-A3B-FP8@4d35041](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) | 33 |

## Patches

| Patch | Kind | Latest | Summary |
|---|---|---|---|
| [akkikiki-ja-no-foreign-leak](akkikiki-ja-no-foreign-leak/) | lora | v2 | Training-free closed-form LCMV edit on lm_head and layer 37 linear_attn.out_proj (2.05 MB v4 / 4.06 MB v5 PEFT LoRA extracted from akkikiki's 60 GB FP8 checkpoints) suppressing Chinese, English, and other stray foreign words in Japanese answers. |
| [kabe0515-memt-qwen4-35b-a3b](kabe0515-memt-qwen4-35b-a3b/) | sidecar | v1 | 20.1 MiB MemT v2 list-ft sidecar GGUF over frozen Qwen4-35B-A3B (10 full-attention layers, ~5 MiB portable state file): 11/20 spot-20 recall on UD-IQ3_XXS and 3/3 memory-dependent coding after restart (vs 0/3 cleared). Requires Linux x86_64 + NVIDIA CUDA custom llama.cpp-qwen4-memt build — not stock llama.cpp. |
| [sliderforthewin-looped-qwen4-35b-a3b](sliderforthewin-looped-qwen4-35b-a3b/) | sidecar | v1 | 22.8 MB pure-recurrence sidecar (0 LoRA weights, 100% frozen Qwen4-35B-A3B base) looping layers 12-27 for T=3 passes: +18.3 pp LiveCodeBench v6, +6.7 pp AIME 2024, +5.7 pp 8-suite macro average with zero regressions. |

## Results

Latest active version of each patch, against the baseline run on the same profile.

| Patch | Profile | Metric | Baseline | Patched |
|---|---|---|---|---|
| akkikiki-ja-no-foreign-leak v2 | `fp8` | not measured | | | |
| kabe0515-memt-qwen4-35b-a3b v1 | `bf16` | not measured | | | |
| sliderforthewin-looped-qwen4-35b-a3b v1 | `fp8` | not measured | | | |
