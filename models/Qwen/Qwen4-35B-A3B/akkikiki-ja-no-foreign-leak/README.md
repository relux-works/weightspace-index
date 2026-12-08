# Japanese No-Foreign-Leak LCMV Edit (v4 / v5) for Qwen4-35B-A3B

This entry packages the training-free closed-form LCMV weight edits by **Yoshinari Fujinuma ([`akkikiki`](https://huggingface.co/akkikiki))** as compact PEFT LoRA adapters (**2.05 MB** for upstream `v4`, **4.06 MB** for upstream `v5`) instead of redistributing `60.17 GB` (FP8) or `113.65 GB` (BF16) full checkpoints (**14,800×–55,300× smaller**).

## Versions and extraction accuracy

Across all 33 shards of [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c), **32 of 33 shards are byte-identical**. Only two `BF16` tensors inside `model-00032-of-00033.safetensors` change (both sit in `modules_to_not_convert`, so they remain unquantized `BF16` in both FP8 and BF16 base checkpoints):
- `lm_head.weight` (`[248320, 2048]`)
- `model.language_model.layers.37.linear_attn.out_proj.weight` (`[2048, 4096]`)

| Index version | Upstream checkpoint (pinned) | Exact rank (`lm_head` + `L37`) | LoRA size (`F32`) | `lm_head` BF16 match | `lm_head` `rel_err_W` |
|---|---|---|---:|---|---|
| **v1** | [`akkikiki/Qwen4-35B-A3B-FP8-ja-no-foreign-leak-v4`](https://huggingface.co/akkikiki/Qwen4-35B-A3B-FP8-ja-no-foreign-leak-v4/tree/f1c8a6ce6cc106d87930a032d4e35a8d142500e9) | `rank-2` + `rank-2` (`σ₂=36.65`, `σ₃=0.033`, 1,100× drop) | `2.05 MB` | `91.55%` exact, `97.90% ≤ 1 ULP` | `0.043%` (`max 4.88e-4`) |
| **v2** *(latest)* | [`akkikiki/Qwen4-35B-A3B-FP8-ja-no-foreign-leak-v5`](https://huggingface.co/akkikiki/Qwen4-35B-A3B-FP8-ja-no-foreign-leak-v5/tree/be62ed7a9313a0d5b9a41169ee41b42c4c343772) | `rank-4` + `rank-2` (`σ₄=9.94`, `σ₅=0.043`, 229× drop) | `4.06 MB` | `89.11%` exact, `97.44% ≤ 1 ULP` | `0.050%` (`max 4.88e-4`) |

Because the factors are recovered via SVD from post-BF16-rounded checkpoints, boundary values can differ by `1 ULP` BF16. If the author publishes pre-rounding LCMV factors, a future version can match the checkpoint 100% bit-identically.

## Runtime notes

- Uses PEFT `rank_pattern` (`lm_head` + `model.language_model.layers.37.linear_attn.out_proj`). Note that some inference engines restrict LoRA on `lm_head` or require merging the LoRA into a local copy (`PeftModel.merge_and_unload()`) before serving.
- Because both edited tensors remain in `BF16` (`modules_to_not_convert`), the same low-rank edit applies to `Qwen/Qwen4-35B-A3B-FP8` and shares identical tensor geometry with `Qwen/Qwen4-35B-A3B` (`bf16`).

## Evidence boundary

The author's model cards report strong reductions in stray Chinese, English, Hangul, and other foreign-language leakage on Japanese prompts (e.g., on the author's 100×2 Japanese evaluation, stray Chinese drops from `58.3%` to `7.0%` in v4 and `3.5%` in v5, with non-JIS X 0213 simplified Han characters dropping from `46.4%` to `0.0%` in v5). Because this entry hosts maintainer-extracted SVD LoRA adapters rather than the author's full checkpoints, **author metrics are intentionally not filed as `claims/`** and this adapter requires independent evaluation.

## License and attribution

Both `Qwen/Qwen4-35B-A3B-FP8` and `akkikiki`'s edited checkpoints are published under **Apache-2.0**. See [notices/ATTRIBUTION.md](notices/ATTRIBUTION.md) and [notices/Apache-2.0.txt](notices/Apache-2.0.txt).
