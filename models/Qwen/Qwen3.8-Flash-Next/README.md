# Qwen/Qwen3.8-Flash-Next

Generated from the files in this folder by `weightspace generate`; do not edit.

## Profiles

| Profile | Source | Files |
|---|---|---|
| `bf16` | [Qwen/Qwen3.8-Flash-Next@812d96e](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) | 131 |
| `fp8` | [Qwen/Qwen3.8-Flash-Next-FP8@7fb48d7](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/tree/7fb48d708ca6cd8eeed8f4db0433be18af96984f) | 131 |

## Patches

| Patch | Kind | Latest | Summary |
|---|---|---|---|
| [sliderforthewin-looped-qwen3-8-flash-next](sliderforthewin-looped-qwen3-8-flash-next/) | sidecar | v1 | Unified merged recurrent-depth sidecar (131.8 MB MLX / 268 MB vLLM, 100% frozen Qwen3.8-Flash-Next base) looping layers L16-31 (T=2): +23.3 pp AIME 2025, +22.5 pp LiveCodeBench v6, +12.0 pp GPQA-Diamond with 31-38% fewer tokens. Requires loopedqwen-next MLX or vLLM 0.34+ / Strata plugin — not stock llama.cpp. |

## Results

Latest active version of each patch, against the baseline run on the same profile.

| Patch | Profile | Metric | Baseline | Patched |
|---|---|---|---|---|
| sliderforthewin-looped-qwen3-8-flash-next v1 | `fp8` | not measured | | | |
