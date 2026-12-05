# deepseek-ai/DeepSeek-V4.1-Flash-1017

Generated from the files in this folder by `weightspace generate`; do not edit.

## Profiles

| Profile | Source | Files |
|---|---|---|
| `mxfp4` | [deepseek-ai/DeepSeek-V4.1-Flash-1017@08c8657](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) | 48 |

## Patches

| Patch | Kind | Latest | Summary |
|---|---|---|---|
| [sliderforthewin-looped-deepseek-v4-1-flash](sliderforthewin-looped-deepseek-v4-1-flash/) | sidecar | v1 | 126 MiB recurrent-depth sidecar (~33M params, 0.006% of 552B, 100% frozen DeepSeek-V4.1-Flash-1017 base) looping layers L24-35 (T=3 + LoopCD): 84.9% LiveCodeBench v6 @ 32k (+5.7 pp), 90.6% @ 64k (-37.4% median tokens), 90.0% on disjoint hard20 (+10.0 pp). Requires beamivalice/sushi or vLLM + dsv41_loop plugin — not stock llama.cpp. |

## Results

Latest active version of each patch, against the baseline run on the same profile.

| Patch | Profile | Metric | Baseline | Patched |
|---|---|---|---|---|
| sliderforthewin-looped-deepseek-v4-1-flash v1 | `mxfp4` | not measured | | | |
