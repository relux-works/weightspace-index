# MemT v2 — Persistent Episodic Memory Sidecar (`Qwen3.8-27B`)

Persistent episodic-memory architectural sidecar (`kind: "sidecar"`) for frozen [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), authored by [`kabe0515`](https://huggingface.co/kabe0515).

- **Name derivation (Rule 4):** Derived directly from the author's namespace (`kabe0515`) and published repository / heading `"MemT — Qwen3.8-27B"` ([GGUF repo README](https://huggingface.co/kabe0515/memt-Qwen3.8-27b-nf4-gguf/blob/9819ed9c19dfd0d1ca832fb4823f0cfdcf73d918/README.md), [safetensors repo README](https://huggingface.co/kabe0515/memt-Qwen3.8-27b-nf4/blob/bccd69397fc96b02ea2dc7d66ca34443ecad185c/README.md)).

## ⚠️ Requires a patched `llama.cpp` fork (NOT stock `llama.cpp` / Ollama)

- **Stock `llama.cpp` will NOT activate MemT:** loading a base GGUF in stock `llama.cpp` runs plain `Qwen3.8-27B` with no memory (and rejects `--memt`).
- **Required runtime:** [`kabedayo/llama.cpp-memt`](https://github.com/kabedayo/llama.cpp-memt) (build from source, or grab the author's prebuilt Linux/Windows CUDA archives from [`kabe0515/memt-Qwen3.8-27b-nf4-gguf`](https://huggingface.co/kabe0515/memt-Qwen3.8-27b-nf4-gguf)). Prebuilt binaries and Python files are intentionally excluded from Weightspace Index under Rule 8.

## What it does

- Attaches one `MemTv2Block` (41.7M trained parameters total) to each of the 16 full-attention layers (`3, 7, …, 63`) of frozen `Qwen3.8-27B` (all 48 DeltaNet layers remain untouched).
- During conversation, learned delta-rule write blocks commit facts into a portable **16.8 MB** per-layer state file (`state.gguf`), which persists across server restarts and is queried at `/memt` without re-sending conversation history.
- Upstream also provides `sample_state_gon.gguf` (a tiny demo episode about a bird named Gon) for a 10-second recall test via `--memt-state-file sample_state_gon.gguf`.

## Provenance note (`step-01500` vs `step-02000`)

- `v1` pins **`step-01500`** (`kabe0515/memt-Qwen3.8-27b-nf4 @ bccd69397f`) alongside its matching GGUF conversion `memt.gguf` (`kabe0515/memt-Qwen3.8-27b-nf4-gguf @ 9819ed9c19`) so the `derived_from` lineage is exact.
- Author-reported recall on `step-01500` (held-out synthetic `dev-200`, context removed): **81.5%** overall (`163/200`: basic `76.7%`, overwrite `97.8%`, mixed `60.0%`, unrelated `100%`, empty `80.0%`); `spot-20` recall `16/20` on `Q8_0` and `15/20` on `Q4_K_M`.
- Note: the upstream safetensors repository later added a `step-02000` centering-trained update (`339784ede3`, `memtv2.safetensors` with EMA centering `mu` buffers), which does not yet have an updated `memt.gguf` build.
