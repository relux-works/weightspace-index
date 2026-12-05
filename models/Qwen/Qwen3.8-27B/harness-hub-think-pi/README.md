# Harbor pi coding agent LoRA (thinking)

RL-trained rank-32 LoRA adapter for `Qwen/Qwen3.8-27B` trained **with thinking on** for the [pi](https://github.com/earendil-works/pi) coding agent — the thinking counterpart of `harness-hub-pi`.

## Highlights

- Trained with TRL asynchronous GRPO inside sandboxed `pi` sessions with thinking mode active (`xhigh`).
- Reaches 76.5% on SWE-bench Pro (hard 51, vs. 74.5% base thinking) and stays within noise on Terminal-Bench 2.1 (57.5% vs. 60.9% base thinking), using 35–42% fewer output tokens on mutually solved tasks.
- Ships both native PEFT weights (`adapter_model.safetensors`, 638 MB) and an upstream F16 GGUF LoRA (`Qwen3.8-27B-think-pi-adapted-lora-F16.gguf`, 319 MB) for `llama.cpp`.

## Upstream

- PEFT: [harness-hub/Qwen3.8-27B-think-pi-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-think-pi-adapted)
- GGUF LoRA: [harness-hub/Qwen3.8-27B-think-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-think-pi-adapted-GGUF)
