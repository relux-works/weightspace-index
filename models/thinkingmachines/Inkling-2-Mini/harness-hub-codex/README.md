# Harbor Codex CLI coding agent LoRA

RL-trained rank-32 LoRA adapter for `thinkingmachines/Inkling-2-Mini` built for [Codex CLI](https://github.com/openai/codex) at the default `high` reasoning effort.

## Highlights

- Trained with TRL asynchronous GRPO inside sandboxed Codex CLI sessions.
- Lifts SWE-bench Pro (hard 51, 2 h) avg@3 from 46.7% to 60.7% (+14.0 ± 9.9 pp) and pass@3 from 66.0% to 74.0%, while reducing output tokens by 33% on SWE-bench Pro and 44% on Terminal-Bench 2.1 on mutually solved tasks.
- Ships both native PEFT weights (`adapter_model.safetensors`, 53.5 MB) and an upstream F16 GGUF LoRA (`Inkling-2-Mini-codex-adapted-lora-F16.gguf`, 26.8 MB) for `llama.cpp`.

## Upstream

- PEFT: [harness-hub/Inkling-2-Mini-codex-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted)
- GGUF LoRA: [harness-hub/Inkling-2-Mini-codex-adapted-GGUF](https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted-GGUF)
