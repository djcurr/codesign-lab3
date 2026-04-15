# Modern Architecture Run

## Summary

This run used the built-in `modern` experiment from:

- `configs/optional/experiment_configs.yaml`

It should be compared primarily against:

- `pre_norm` from `report/pre_post_norm_runs.md`

because both runs share the same experiment-config base:

- `d_model=256`
- `num_layers=4`
- `num_heads=4`
- `max_seq_len=256`
- dataset path: `output/english_data/tinystories_train_50k.jsonl`
- tokenizer path: `assets/tokenizers/english_bytebpe_8k.json`
- batch size: `32`
- learning rate: `3e-4`
- warmup steps: `500`
- epochs: `2`

## Configuration

Training command:

```bash
python scripts/train_model.py --config configs/optional/experiment_configs.yaml --experiment modern --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/exp_modern/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Resolved model configuration:

- norm type: `rmsnorm`
- attention type: `gqa`
- num KV heads: `2`
- positional encoding: `rope`
- norm position: `pre`
- FFN type: `swiglu`
- activation: `silu`

## Runtime Facts

- device: `cuda`
- GPU: `NVIDIA GeForce RTX 4090`
- GPU memory reported by script: `25.25 GB`
- vocabulary size: `8192`
- model parameters: `6,043,904`
- non-embedding parameters: `3,946,752`
- train examples: `36,764`
- val examples: `2,042`
- train batches: `1,149`
- val batches: `64`

## Results

Final metrics:

- train loss: `2.7058`
- train perplexity: `15.0372`
- train accuracy: `0.4481`
- train top-5 accuracy: `0.6985`
- val loss: `2.5693`
- val perplexity: `13.1046`
- val accuracy: `0.4682`
- val top-5 accuracy: `0.7166`

Artifacts:

- `checkpoints/exp_modern/checkpoint_epoch_1.pt`
- `checkpoints/exp_modern/checkpoint_epoch_2.pt`
- `checkpoints/exp_modern/best_model.pt`

Loaded generation checkpoint metadata:

- loaded from epoch: `1`
- loaded from step: `2298`

## Greedy Sample

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, scary dog. The dog was scared and didn't know what to do.

Lily asked her mom, "What is that?" Her mom said, "I'm not sure, but it's not nice to be scared."

Lily thought about it for a moment and then said, "I'm sorry, I didn't want to be scared."

Her
```

## Comparison vs Pre-Norm

Reference pre-norm metrics from `report/pre_post_norm_runs.md`:

- pre-norm val loss: `3.7497`
- pre-norm val perplexity: `42.6486`
- pre-norm val accuracy: `0.3151`
- pre-norm val top-5 accuracy: `0.5359`

Modern run metrics:

- modern val loss: `2.5693`
- modern val perplexity: `13.1046`
- modern val accuracy: `0.4682`
- modern val top-5 accuracy: `0.7166`

Observed comparison:

- modern is much better than pre-norm on every recorded validation metric
- the greedy sample is also noticeably stronger and less repetitive
- the improvement is large enough that the combined modern stack appears to work well in this setup

## Interpretation

This run is the strongest result so far within the `experiment_configs.yaml`
family.

The combined `modern` architecture:

- improves substantially over the plain `pre_norm` configuration
- gives much stronger validation loss and perplexity
- improves token accuracy materially
- produces a more coherent greedy sample

This makes `modern` a strong candidate for any later bonus/runtime follow-up
such as quantization.
