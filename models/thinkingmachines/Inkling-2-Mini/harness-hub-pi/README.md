# Harbor pi coding agent LoRA

RL-trained rank-32 LoRA adapter for `thinkingmachines/Inkling-2-Mini` built for the [pi](https://github.com/earendil-works/pi) coding agent at the default `high` reasoning effort.

## Highlights

- Trained with TRL asynchronous GRPO on `harness-hub/UltraTerminal` inside sandboxed `pi` sessions.
- Under a 1-hour per-task limit on Terminal-Bench 2.1, lifts avg@3 from 44.2% to 56.9% (+12.7 ± 6.4 pp) and pass@3 from 56.2% to 70.8% (+14.6 ± 8.0 pp), while cutting tool calls by 22–33% and output tokens by ~40% on mutually solved tasks.
- Ships both native PEFT weights (`adapter_model.safetensors`, 53.5 MB) and an upstream F16 GGUF LoRA (`Inkling-2-Mini-pi-adapted-lora-F16.gguf`, 26.8 MB) for `llama.cpp`.

## Upstream

- PEFT: [harness-hub/Inkling-2-Mini-pi-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted)
- GGUF LoRA: [harness-hub/Inkling-2-Mini-pi-adapted-GGUF](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF)
