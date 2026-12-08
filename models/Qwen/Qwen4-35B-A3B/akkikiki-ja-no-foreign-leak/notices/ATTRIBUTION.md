# Attribution and changes

Original weight edits: Yoshinari Fujinuma ([`akkikiki`](https://huggingface.co/akkikiki)), published as [`akkikiki/Qwen4-35B-A3B-FP8-ja-no-foreign-leak-v4`](https://huggingface.co/akkikiki/Qwen4-35B-A3B-FP8-ja-no-foreign-leak-v4/tree/f1c8a6ce6cc106d87930a032d4e35a8d142500e9) and [`akkikiki/Qwen4-35B-A3B-FP8-ja-no-foreign-leak-v5`](https://huggingface.co/akkikiki/Qwen4-35B-A3B-FP8-ja-no-foreign-leak-v5/tree/be62ed7a9313a0d5b9a41169ee41b42c4c343772) under Apache-2.0. PEFT LoRA extractions submitted by `ivanopcode` (`reluxworks`). No endorsement by the author or Alibaba Cloud / Qwen is implied.

Base weights: `Qwen/Qwen4-35B-A3B-FP8` (`4d35041fcd017a5608bd83bb65388757919d029c`), Apache-2.0. The full Apache License 2.0 text is preserved in [Apache-2.0.txt](Apache-2.0.txt).

## Change marking

On 2026-12-08, maintainers extracted low-rank `F32` PEFT LoRA adapters via truncated SVD of `W_edited − W_base` on the two modified `BF16` tensors (`lm_head.weight` and `model.language_model.layers.37.linear_attn.out_proj.weight`) in shard 32:
- `v1` (from upstream `v4`): rank-2 on `lm_head` + rank-2 on layer 37 (`2,052,616` bytes, SHA-256 `bd958b455af80c18f18ef137ad40c4ae71aa32927cb18471d380759fd45f919a`).
- `v2` (from upstream `v5`): rank-4 on `lm_head` + rank-2 on layer 37 (`4,055,560` bytes, SHA-256 `d388d027e643669bc3e65b495a54cb7cbf43fdca405173ad75b6b1d124e36787`).

These are maintainer-extracted derivative adapters, not author-published LoRA files.
