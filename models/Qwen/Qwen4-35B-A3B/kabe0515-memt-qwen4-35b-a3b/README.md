# MemT v2 — Persistent Episodic Memory Sidecar (`Qwen4-35B-A3B`)

Persistent episodic-memory sidecar (`kind: "sidecar"`) for frozen [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), published by [`kabe0515`](https://huggingface.co/kabe0515) at [`kabe0515/memt-Qwen4-35b-a3b`](https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b/tree/9f4d622049b80cfc59ec42b59568293625abda4d).

- **Name derivation (Rule 4):** Derived directly from the author's namespace (`kabe0515`) and published repository / heading `"MemT for Qwen4-35B-A3B"` ([upstream README](https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b/blob/9f4d622049b80cfc59ec42b59568293625abda4d/README.md)).

## ⚠️ Strict Runtime & Platform Requirement

- **Stock `llama.cpp`, `Ollama`, and `LM Studio` CANNOT run MemT blocks.**
- **Linux `x86_64` + NVIDIA GPU ONLY (`sm_70–sm_90`):** Does **not** run on macOS, Windows, or AMD GPUs. Requires the author's `llama.cpp-qwen4-memt-linux-x64-cuda12.9.zip` build from [`kabe0515/memt-Qwen4-35b-a3b`](https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b) (excluded from Weightspace Index under Rule 8).

## What it does

- Attaches MemT memory blocks (170 tensors, **20.11 MiB** GGUF sidecar `memt-qwen4-35b-listft-step1450.gguf`) to the 10 full-attention layers of frozen `Qwen4-35B-A3B`.
- Writes conversation facts into a separate **~5 MiB** state file that survives server restarts bit-exact (author verified SHA-256 match and `max logit diff = 0` across save/restart/reload).
- Author-reported results: `spot-20` `11/20` on `UD-IQ3_XXS` in `llama.cpp-qwen4-memt` (`13/20` in PyTorch list-ft vs `0/20` no-memory floor), `66.67%` long-form recall (219 questions), and `3/3` memory-dependent coding tasks after restart with zero context (vs `0/3` with state cleared).
- **Honest limitation (from author):** exact exclusion/list-diff queries ("what's left?") rely on the runtime's Layer-③ ledger, not the MemT state alone (`0/12` state-only exclusion recall).
