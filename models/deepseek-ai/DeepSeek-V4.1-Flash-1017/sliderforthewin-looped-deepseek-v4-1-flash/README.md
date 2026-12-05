# Looped-DeepSeek-V4.1-Flash (`v4.1` Open-Channel sidecar)

Recurrent-depth architectural sidecar (`kind: "sidecar"`) for frozen [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (and Apple Silicon `sushi` STQ packs), published by Jason Titus at [`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash/tree/d5e365f06811171207f852a415678db3db4d2b28).

- **Name derivation (Rule 4):** Derived directly from the author's namespace (`sliderforthewin`) and published heading `"Looped DeepSeek-V4.1-Flash"` ([upstream README](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash/blob/d5e365f06811171207f852a415678db3db4d2b28/README.md)).

## ⚠️ Requires `sushi` or `vLLM` + `dsv41_loop` plugin (NOT stock `llama.cpp` / Ollama)

- **Cannot be loaded with `llama.cpp --lora`, `Ollama`, `LM Studio`, or plain `vLLM --enable-lora`.**
- **Supported runtimes:**
  - **Apple Silicon:** [`beamivalice/sushi`](https://github.com/beamivalice/sushi) (`--loop <dir> --loop-depth 3 --loopcd-omega 0.3 --loopcd-ref prev`, macOS 26.2+, STQ-1.75bpw or STQ-2.7bpw packs).
  - **NVIDIA CUDA:** `vLLM >= 0.34.1rc1` + zero-fork `dsv41_loop` plugin from [`jasontitus/dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval) (`4× 94GB+` GPUs or `8× H100`).

## Directory layout note

Upstream stores the `v4.1` root checkpoint across `entry.safetensors`, `loop.json`, `core/{adapter.safetensors,adapter_config.json}`, and `coda/{adapter.safetensors,adapter_config.json}`. Because contract-v1 file names are single-segment, `v1/version.json` records the nested files as `core_adapter.safetensors`, `core_adapter_config.json`, `coda_adapter.safetensors`, and `coda_adapter_config.json` with locators pointing at their exact upstream paths; the runtime setup tabs reconstruct the expected `core/` and `coda/` folder layout automatically.
