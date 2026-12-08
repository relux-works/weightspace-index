# Attribution and changes

Original weight edit: Yoshinari Fujinuma ([`akkikiki`](https://huggingface.co/akkikiki)), published as [`akkikiki/Inkling-2-Mini-ja-steered-codesafe-preview`](https://huggingface.co/akkikiki/Inkling-2-Mini-ja-steered-codesafe-preview/tree/16d58fdfa3326d5f687d83abf07e1a20e40b8399) under Apache-2.0. PEFT LoRA extraction submitted by `ivanopcode` (`reluxworks`). No endorsement by the author or Thinking Machines Lab, Inc. is implied.

Base weights: `thinkingmachines/Inkling-2-Mini` (`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`), Apache-2.0. The full Apache License 2.0 text is preserved in [Apache-2.0.txt](Apache-2.0.txt).

## Change marking

On 2026-12-08, maintainers extracted a rank-1 `F32` PEFT LoRA (`adapter_model.safetensors`, `21,816` bytes, SHA-256 `74f51d23320d945e1ba32b5ed7aa386ec4e20206997dc021b04d38dbe29f3897`) via truncated SVD of `W_edited − W_base` on `model.llm.layers.17.attn.wo_ud.weight` (mapped to PEFT module `model.language_model.layers.17.self_attn.o_proj.linear`), achieving `0.041%` relative Frobenius error (`99.55%` within `≤ 1 ULP` BF16). This is a maintainer-extracted derivative adapter, not an author-published LoRA file.
