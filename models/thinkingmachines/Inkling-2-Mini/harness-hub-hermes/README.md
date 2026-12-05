# Harbor Hermes Agent coding LoRA

RL-trained rank-32 LoRA adapter for `thinkingmachines/Inkling-2-Mini` built for [Hermes Agent](https://github.com/NousResearch/hermes-agent) at the default `high` reasoning effort.

## Highlights

- Trained with TRL asynchronous GRPO inside sandboxed Hermes Agent sessions.
- Lifts SWE-bench Pro (hard 51, 2 h) pass@3 from 72.0% to 84.0% (+12.0 ± 10.7 pp), while cutting output tokens by 37–40% and tool calls by 22–25% on mutually solved tasks.
- Ships both native PEFT weights (`adapter_model.safetensors`, 53.5 MB) and an upstream F16 GGUF LoRA (`Inkling-2-Mini-hermes-adapted-lora-F16.gguf`, 26.8 MB) for `llama.cpp`.

## Upstream

- PEFT: [harness-hub/Inkling-2-Mini-hermes-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-hermes-adapted)
- GGUF LoRA: [harness-hub/Inkling-2-Mini-hermes-adapted-GGUF](https://huggingface.co/harness-hub/Inkling-2-Mini-hermes-adapted-GGUF)
