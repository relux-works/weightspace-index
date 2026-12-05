# Qwen/Qwen3.8-27B

Generated from the files in this folder by `weightspace generate`; do not edit.

## Profiles

| Profile | Source | Files |
|---|---|---|
| `bf16` | [Qwen/Qwen3.8-27B@3756181](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) | 18 |

## Patches

| Patch | Kind | Latest | Summary |
|---|---|---|---|
| [harness-hub-hermes](harness-hub-hermes/) | lora | v1 | RL-trained LoRA for Hermes Agent: +14.1 pp on Terminal-Bench 2.1 and +13.7 pp on SWE-bench Pro with thinking off. |
| [harness-hub-opencode](harness-hub-opencode/) | lora | v1 | RL-trained LoRA for the OpenCode harness: matches base xhigh thinking accuracy with thinking off and 6–8x fewer tokens. |
| [harness-hub-pi](harness-hub-pi/) | lora | v1 | RL-trained LoRA for the pi coding agent: matches base xhigh thinking accuracy with thinking off and ~4.5x fewer tokens. |
| [harness-hub-super-adapter](harness-hub-super-adapter/) | lora | v1 | Training-free rank-96 merge of the pi, Hermes and OpenCode LoRAs: improves thinking-on pass@1 across harnesses with 19–48% fewer tool calls. |
| [harness-hub-think-pi](harness-hub-think-pi/) | lora | v1 | RL-trained rank-32 LoRA for pi with thinking enabled (xhigh): 76.5% SWE-bench Pro (+2.0 pp over base thinking) with 35–42% fewer output tokens. |
| [kabe0515-memt-qwen3-8-27b](kabe0515-memt-qwen3-8-27b/) | sidecar | v1 | 160 MB dynamic memory-block sidecar (41.7M params, 100% frozen Qwen3.8-27B base) that commits facts into a portable 16.8 MB state file across server restarts (81.5% held-out dev-200 recall). Requires kabedayo/llama.cpp-memt fork — not stock llama.cpp. |
| [sliderforthewin-looped-qwen3-8-27b](sliderforthewin-looped-qwen3-8-27b/) | sidecar | v1 | 240 MB gated-workspace recurrent-depth sidecar (62.8M params, 100% frozen Qwen3.8-27B base) looping layers 24-39 for T=2/3 passes: +6.3 pp LiveCodeBench v6 (80k, -52% tokens), +3.4 pp AIME 2024, +16.7 pp AIME 2025 (24k + LoopCD). Runs via zero-fork vLLM or mlx-serve plugins — not stock llama.cpp. |
| [superqwen-swe-lora](superqwen-swe-lora/) | lora | v1 | Rank-16 SFT LoRA trained on 1,200 resolved SWE-smith trajectories (`bash`, `str_replace_editor`, `submit`); next-action tool match jumps 65% → 97.5%. |

## Results

Latest active version of each patch, against the baseline run on the same profile.

| Patch | Profile | Metric | Baseline | Patched |
|---|---|---|---|---|
| harness-hub-hermes v1 | `bf16` | not measured | | | |
| harness-hub-opencode v1 | `bf16` | not measured | | | |
| harness-hub-pi v1 | `bf16` | not measured | | | |
| harness-hub-super-adapter v1 | `bf16` | not measured | | | |
| harness-hub-think-pi v1 | `bf16` | not measured | | | |
| kabe0515-memt-qwen3-8-27b v1 | `bf16` | not measured | | | |
| sliderforthewin-looped-qwen3-8-27b v1 | `bf16` | not measured | | | |
| superqwen-swe-lora v1 | `bf16` | not measured | | | |
