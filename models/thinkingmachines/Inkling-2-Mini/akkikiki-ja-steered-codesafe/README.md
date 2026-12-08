# Japanese Steering (Code-Safe, Rank-1) for Inkling-2-Mini

This entry packages the training-free rank-1 weight edit by **Yoshinari Fujinuma ([`akkikiki`](https://huggingface.co/akkikiki))** from [`akkikiki/Inkling-2-Mini-ja-steered-codesafe-preview`](https://huggingface.co/akkikiki/Inkling-2-Mini-ja-steered-codesafe-preview/tree/16d58fdfa3326d5f687d83abf07e1a20e40b8399) as a **21.3 KB PEFT LoRA** (`r=1`, `lora_alpha=1`) pinned to [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195) instead of redistributing the full `20.16 GB` checkpoint (**~948,000× smaller**).

## What changed and extraction accuracy

Only a single `BF16` matrix (`[2304, 3072]`, `14.16 MB`) differs from the pinned base checkpoint:
- Raw checkpoint key: `model.llm.layers.17.attn.wo_ud.weight`
- Transformers / PEFT module path: `model.language_model.layers.17.self_attn.o_proj.linear`

SVD on `W_edited − W_base` confirms a clean rank-1 edit (`σ₁ = 8.8651`, `σ₂ = 0.00511`, a **1,733×** singular-value drop into BF16 rounding noise):

| Metric | Value |
|---|---|
| Adapter file size (`adapter_model.safetensors`, F32) | `21,816` bytes (`21.3 KB`) |
| Exact BF16 bit match (`bf16(W + B @ A) == W_edited`) | `96.68%` (`6,842,893 / 7,077,888`) |
| Within `≤ 1 ULP` BF16 | `99.55%` |
| Relative Frobenius error `‖recon − W_edited‖_F / ‖W_edited‖_F` | `0.041%` (`max abs = 4.88e-4`) |

Because the factors were recovered via SVD from the post-BF16-rounded checkpoint, ~3.3% of boundary entries round to an adjacent BF16 bin (`≤ 1 ULP`). If the author publishes the pre-rounding `u, v` vectors, a subsequent release can reproduce the checkpoint 100% bit-identically.

## Evidence boundary

The author's published model card reports `95%` English prompts answered in Japanese with `0 / 119` code answers containing Japanese identifiers on the full published checkpoint. Because this entry distributes a maintainer-extracted SVD LoRA rather than the author's full checkpoint, **author claims are intentionally not filed as `claims/`** and this adapter should be evaluated independently in your runtime.

## License and attribution

Both `thinkingmachines/Inkling-2-Mini` and `akkikiki/Inkling-2-Mini-ja-steered-codesafe-preview` are licensed under **Apache-2.0**. See [notices/ATTRIBUTION.md](notices/ATTRIBUTION.md) and [notices/Apache-2.0.txt](notices/Apache-2.0.txt).
