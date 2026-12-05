# thinkingmachines/Inkling-2-Mini

Generated from the files in this folder by `weightspace generate`; do not edit.

## Profiles

| Profile | Source | Files |
|---|---|---|
| `nvfp4` | [thinkingmachines/Inkling-2-Mini@c9d0283](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195) | 2 |

## Patches

| Patch | Kind | Latest | Summary |
|---|---|---|---|
| [ex0bit-inkblot-2-mini](ex0bit-inkblot-2-mini/) | replacement | v1 | Edits 327 BF16/FP32 loop-control and routing weights in Inkling-2-Mini to stabilize multi-pass looping and improve math and code reasoning while leaving all 24.4B quantized experts untouched. |
| [harness-hub-codex](harness-hub-codex/) | lora | v1 | RL-trained rank-32 LoRA for Codex CLI at high reasoning effort: +14.0 pp SWE-bench Pro avg@3 (46.7% → 60.7%) with 33–44% fewer output tokens. |
| [harness-hub-hermes](harness-hub-hermes/) | lora | v1 | RL-trained rank-32 LoRA for Hermes Agent at high reasoning effort: +12.0 pp SWE-bench Pro pass@3 (72.0% → 84.0%) with 37–40% fewer output tokens. |
| [harness-hub-pi](harness-hub-pi/) | lora | v1 | RL-trained rank-32 LoRA for the pi coding agent at high reasoning effort: +12.7 pp Terminal-Bench 2.1 (1 h avg@3) with 22–33% fewer tool calls and ~40% fewer output tokens. |

## Results

Latest active version of each patch, against the baseline run on the same profile.

| Patch | Profile | Metric | Baseline | Patched |
|---|---|---|---|---|
| ex0bit-inkblot-2-mini v1 | `nvfp4` | not measured | | | |
| harness-hub-codex v1 | `nvfp4` | not measured | | | |
| harness-hub-hermes v1 | `nvfp4` | not measured | | | |
| harness-hub-pi v1 | `nvfp4` | not measured | | | |
