# MoE Run Record

## Summary

This run used the dedicated MoE config:

- `configs/optional/tiny_moe.yaml`

The model used:

- standard attention: `mha`
- positional encoding: `sinusoidal`
- normalization: `layernorm`
- norm position: `pre`
- FFN type: `moe`
- number of experts: `4`
- top-k experts per token: `2`
- auxiliary MoE loss weight: `0.01`

This run was completed as:

1. a 1-epoch smoke run to verify the new MoE path
2. a resumed run to reach 2 total epochs

## Configuration and Runtime

Training config highlights:

- model parameters: `11,567,632`
- non-embedding parameters: `9,470,480`
- batch size: `16`
- learning rate: `3e-4`
- weight decay: `0.01`
- scheduler: `warmup_cosine`
- warmup steps: `200`
- max grad norm: `1.0`
- mixed precision: `false`
- checkpoint dir: `checkpoints/tiny_moe`

Dataset/runtime:

- tokenizer path: `assets/tokenizers/english_bytebpe_8k.json`
- packed dataset dir: `output/packed/tinystories_tiny`
- train examples: `48,264`
- val examples: `242`
- train batches: `3,017`
- val batches: `16`
- device: `cuda`
- GPU: `NVIDIA GeForce RTX 4090`
- GPU memory reported by script: `25.25 GB`

## Resume Path

Resume command used to finish the 2-epoch run:

```bash
python scripts/train_model.py \
  --config configs/optional/tiny_moe.yaml \
  --resume_from checkpoints/tiny_moe/checkpoint_epoch_1.pt \
  --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_moe/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Resume metadata observed in training:

- resumed from epoch: `1`
- resumed from step: `3017`

Generation checkpoint metadata:

- loaded from epoch: `1`
- loaded from step: `6034`

## Final Metrics

Final observed metrics after the resumed 2-epoch run:

- train loss: `3.5765`
- train perplexity: `36.1236`
- train accuracy: `0.3220`
- train top-5 accuracy: `0.5582`
- train MoE aux loss: `0.1800`
- train total loss: `3.5782`

- val loss: `3.4429`
- val perplexity: `31.5763`
- val accuracy: `0.3441`
- val top-5 accuracy: `0.5813`
- val MoE aux loss: `0.2129`
- val total loss: `3.4450`

Artifacts:

- `checkpoints/tiny_moe/checkpoint_epoch_1.pt`
- `checkpoints/tiny_moe/checkpoint_epoch_2.pt`
- `checkpoints/tiny_moe/best_model.pt`

Note:

- the full checkpoint artifacts for this run were kept outside the git-tracked
  source history because they exceed GitHub's standard file-size limit

## Greedy Sample

```text
Once upon a time,, a little girl named Lily. She loved to play with her toys and play with her friends. One day, she saw a big, red man named Lily. She wanted to play with her mom.

Lily's mom said, "I'm sorry, Lily. I'm sorry, Lily. I'm very pretty and I can play with the park."

Lily was sad and said, "I'm sorry, Lily. I'm sorry, Lily. I'm very happy and I
```

## Interpretation

The full MoE path is now working end to end:

- MoE training resumed correctly from checkpoint
- auxiliary load-balancing loss stayed finite in both training and validation
- checkpoints saved successfully
- generation worked from the saved MoE checkpoint

In terms of quality, this 2-epoch MoE run does not beat the stronger optional
architecture results such as RoPE or the modern combined run, but it does prove
that the MoE implementation is functional and trainable in this repo.
