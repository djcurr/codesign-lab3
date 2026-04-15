# Small Plus Run

## Summary

This run used the default stronger English config:

- `configs/small_plus.yaml`

It is a scale-up run rather than an architecture-ablation run.

## Configuration

Training command:

```bash
python scripts/train_model.py --config configs/small_plus.yaml
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/small_plus/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

## Runtime Facts

- device: `cuda`
- vocabulary size: `8192`
- model parameters: `29,414,400`
- train batches: `6,033`
- val batches: `31`

## Results

Final training metrics:

- train loss: `4.0231`
- train perplexity: `128.5629`
- train accuracy: `0.2821`
- train top-5 accuracy: `0.5035`

Final validation metrics:

- val loss: `3.1641`
- val perplexity: `24.2867`
- val accuracy: `0.3791`
- val top-5 accuracy: `0.6216`

Artifacts:

- `checkpoints/small_plus/checkpoint_epoch_1.pt`
- `checkpoints/small_plus/best_model.pt`

Note:

- the full checkpoint artifacts for this run were kept outside the git-tracked
  source history because they exceed GitHub's standard file-size limit

Loaded generation checkpoint metadata:

- loaded from epoch: `0`
- loaded from step: `6033`

## Greedy Sample

```text
Once upon a time, was a little girl named Lily. She loved to play with her toys and play with her toys. One day, she saw a big box in the park. She wanted to play with it, but it was too heavy.

"Look, Lily, can I play with me?" Lily said.

"Sure, Lily. I want to play with you." Lily said.

"I want to play with you," Lily said.

"I want to play with you
```

## Interpretation

This run shows that the `small_plus` config trains and generates successfully
end to end.

After one epoch, the model is clearly functional but still fairly repetitive in
greedy decoding. It looks like a solid candidate for a longer training run if
the goal is stronger final quality from the default config family.
