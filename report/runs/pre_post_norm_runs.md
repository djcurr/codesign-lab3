# Pre-Norm vs Post-Norm Runs

## Summary

These two runs use the shared experiment base from:

- `configs/optional/experiment_configs.yaml`

This makes them a cleaner pairwise comparison than mixing them with the
separate `tiny_*.yaml` optional runs.

Shared setup:

- model size: `d_model=256`, `num_layers=4`, `num_heads=4`, `d_ff=1024`
- max sequence length: `256`
- attention type: `mha`
- positional encoding: `sinusoidal`
- normalization type: `layernorm`
- FFN type: `standard`
- activation: `gelu`
- dataset path: `output/english_data/tinystories_train_50k.jsonl`
- tokenizer path: `assets/tokenizers/english_bytebpe_8k.json`
- split ratio: `[0.9, 0.05, 0.05]`
- batch size: `32`
- learning rate: `3e-4`
- weight decay: `0.01`
- warmup steps: `500`
- epochs: `2`
- device: `cuda`
- GPU: `NVIDIA GeForce RTX 4090`

Loaded dataset sizes for both runs:

- train examples: `36,764`
- val examples: `2,042`
- train batches: `1,149`
- val batches: `64`

## Results Table

| Run | Val loss | Val ppl | Val acc | Val top-5 acc | Greedy sample quality |
|---|---:|---:|---:|---:|---|
| Post-norm | 3.9451 | 51.8477 | 0.2875 | 0.5050 | noticeably repetitive and unstable |
| Pre-norm | 3.7497 | 42.6486 | 0.3151 | 0.5359 | better than post-norm, but still repetitive |

## Post-Norm

Training command:

```bash
python scripts/train_model.py --config configs/optional/experiment_configs.yaml --experiment post_norm --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/exp_post_norm/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Final metrics:

- train loss: `4.1865`
- train perplexity: `66.3463`
- train accuracy: `0.2525`
- train top-5 accuracy: `0.4697`
- val loss: `3.9451`
- val perplexity: `51.8477`
- val accuracy: `0.2875`
- val top-5 accuracy: `0.5050`

Greedy sample:

```text
Once upon a time, a little girl named Lily. She loved to play with her toys. One day, she saw a big park. She was very very very very very very very very very very very very very very very very, but she wanted to play.

Lily said, "I'm you can want to play."

Lily said, "I'm you can want to play."

Lily's mom said, "I can can can can can can be you can be you can be."
```

## Pre-Norm

Training command:

```bash
python scripts/train_model.py --config configs/optional/experiment_configs.yaml --experiment pre_norm --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/exp_pre_norm/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Final metrics:

- train loss: `3.9772`
- train perplexity: `54.0639`
- train accuracy: `0.2863`
- train top-5 accuracy: `0.5044`
- val loss: `3.7497`
- val perplexity: `42.6486`
- val accuracy: `0.3151`
- val top-5 accuracy: `0.5359`

Greedy sample:

```text
Once upon a time, two friends, there was a little girl named Lily. She loved to play with her toys. One day, she saw a big tree. She was very big, but she was very big, she was very excited.

The little girl was very excited. She was very happy and she was very happy. She was so happy and she was very happy. She was so happy and she was so happy.

The little girl was so happy and she was so happy. She was so
```

## Interpretation

Under the shared experiment-config setup:

- `pre-norm` beat `post-norm` on every recorded validation metric
- `pre-norm` also produced the stronger greedy sample
- `post-norm` showed much heavier repetition and weaker overall stability

For this repo and setup, `pre-norm` appears to be the better default.
