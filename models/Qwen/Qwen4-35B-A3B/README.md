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
| [sliderforthewin-looped-qwen4-35b-a3b](sliderforthewin-looped-qwen4-35b-a3b/) | sidecar | v1 | 22.8 MB pure-recurrence sidecar (0 LoRA weights, 100% frozen Qwen4-35B-A3B base) looping layers 12-27 for T=3 passes: +18.3 pp LiveCodeBench v6, +6.7 pp AIME 2024, +5.7 pp 8-suite macro average with zero regressions. |

## Results

Latest active version of each patch, against the baseline run on the same profile.

| Patch | Profile | Metric | Baseline | Patched |
|---|---|---|---|---|
| sliderforthewin-looped-qwen4-35b-a3b v1 | `fp8` | not measured | | | |
