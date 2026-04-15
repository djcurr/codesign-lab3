# Optional Runs Record

## Summary

These runs were trained on the same packed English baseline dataset:

- config family: `configs/optional/tiny_*.yaml`
- tokenizer path: `assets/tokenizers/english_bytebpe_8k.json`
- packed dataset dir: `output/packed/tinystories_tiny`
- device: `cuda`
- GPU: `NVIDIA GeForce RTX 4090`
- GPU memory reported by script: `25.25 GB`
- train examples: `48,264`
- val examples: `242`
- train batches: `3,017`
- val batches: `16`
- epochs per run: `2`
- prompt for greedy generation checks: `"Once upon a time,"`

## Results Table

| Run | Params | Val loss | Val ppl | Val acc | Val top-5 acc | Notes |
|---|---:|---:|---:|---:|---:|---|
| RMSNorm | 5,254,400 | 3.4425 | 31.5613 | 0.3435 | 0.5780 | slightly fewer params than baseline |
| GQA | 4,993,536 | 3.3402 | 28.5186 | 0.3563 | 0.5947 | fewest params of this set |
| XSA | 5,256,704 | 3.2603 | 26.3028 | 0.3624 | 0.6075 | custom attention variant, same parameter count as baseline |
| RoPE | 5,256,704 | 2.4419 | 11.6212 | 0.4723 | 0.7356 | strongest metrics by a large margin |
| SwiGLU | 6,309,376 | 3.2310 | 25.5604 | 0.3657 | 0.6093 | most params of this set |
| AMP | 5,256,704 | 3.3519 | 28.8298 | 0.3519 | 0.5933 | same architecture as baseline, mixed precision on |
| Bucketed | 5,256,704 | 3.3413 | 28.5028 | 0.3557 | 0.5932 | same architecture as baseline, bucketed dataloader on |

## Per-Run Records

### RMSNorm

Training command:

```bash
python scripts/train_model.py --config configs/optional/tiny_rmsnorm.yaml --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_rmsnorm/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Final metrics:

- train loss: `3.5615`
- train perplexity: `35.5144`
- train accuracy: `0.3213`
- train top-5 accuracy: `0.5576`
- val loss: `3.4425`
- val perplexity: `31.5613`
- val accuracy: `0.3435`
- val top-5 accuracy: `0.5780`

Greedy sample:

```text
Once upon a time, little girl named Lucy. She loved to play with her toys and explore her mom. One day, she went to the park with her friends. She was so excited and she wanted to play with her friends.

One day, she saw a big, a big tree. She was so excited and she wanted to play with her friends. She was so happy and she had to be careful. She was so happy and she had to go to the park.

The little girl was so
```

### GQA

Training command:

```bash
python scripts/train_model.py --config configs/optional/tiny_gqa.yaml --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_gqa/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Final metrics:

- train loss: `3.4457`
- train perplexity: `31.6020`
- train accuracy: `0.3340`
- train top-5 accuracy: `0.5760`
- val loss: `3.3402`
- val perplexity: `28.5186`
- val accuracy: `0.3563`
- val top-5 accuracy: `0.5947`

Greedy sample:

```text
Once upon a time,, there was a little girl named Lily. She loved to play with her friends. One day, she went to the park with her friends. She was so excited to see the ball.

"Look, Lily, can I can I have to play with you."

Lily said, "I'm sorry, Lily. I'm so happy to play with you."

Lily was so happy and said, "I'm sorry, Lily. I'm so happy to play with you
```

### XSA

Training command:

```bash
python scripts/train_model.py --config configs/optional/tiny_xsa.yaml --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_xsa/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Final metrics:

- train loss: `3.3566`
- train perplexity: `28.9110`
- train accuracy: `0.3440`
- train top-5 accuracy: `0.5890`
- val loss: `3.2603`
- val perplexity: `26.3028`
- val accuracy: `0.3624`
- val top-5 accuracy: `0.6075`

Greedy sample:

```text
Once upon a time, was very excited. He was very excited to go to the park and explore the park. He was so excited to see what was.

One day, he saw a little girl named Lucy. She was so excited to see what was. She wanted to be careful. She asked her mom if she could help her.

The next day, she went to the park and saw a big, a big, a little girl named Lily. She was so happy and said, "I'm
```

### RoPE

Training command:

```bash
python scripts/train_model.py --config configs/optional/tiny_rope.yaml --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_rope/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Final metrics:

- train loss: `2.4903`
- train perplexity: `12.1486`
- train accuracy: `0.4610`
- train top-5 accuracy: `0.7266`
- val loss: `2.4419`
- val perplexity: `11.6212`
- val accuracy: `0.4723`
- val top-5 accuracy: `0.7356`

Greedy sample:

```text
Once upon a time, was a little girl named Lily. She loved to play with her toys and her toys. One day, she found a big box in the box. She picked it up and put it in her pocket.

Lily's mom said, "Lily, you need to clean up your toys. You can make a mess." Lily was happy and said, "Thank you, Mommy. I love you."

Her mom said, "You're welcome, Lily. You are a good friend."
```

### SwiGLU

Training command:

```bash
python scripts/train_model.py --config configs/optional/tiny_swiglu.yaml --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_swiglu/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Final metrics:

- train loss: `3.3401`
- train perplexity: `28.4258`
- train accuracy: `0.3463`
- train top-5 accuracy: `0.5914`
- val loss: `3.2310`
- val perplexity: `25.5604`
- val accuracy: `0.3657`
- val top-5 accuracy: `0.6093`

Greedy sample:

```text
Once upon a time,, there was a little girl named Lily. She loved to play with her toys and play with her friends. One day, Lily's mom came to the park to the park. She saw a big, a big, a big dog named Lily. Lily was very happy and said, "I'm sorry, Lily. I'm sorry, Lily. I'm sorry, but I have to play with you."

Lily was sad and said, "I'm sorry, Lily. I'm sorry
```

### AMP

Training command:

```bash
python scripts/train_model.py --config configs/optional/tiny_amp.yaml --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_amp/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Final metrics:

- train loss: `3.4626`
- train perplexity: `32.1649`
- train accuracy: `0.3322`
- train top-5 accuracy: `0.5736`
- val loss: `3.3519`
- val perplexity: `28.8298`
- val accuracy: `0.3519`
- val top-5 accuracy: `0.5933`

Greedy sample:

```text
Once upon a time, was a little girl named Lily. She loved to play with her toys and play with her friends. One day, Lily's mom came to the park to the park. Lily was very happy and wanted to play with her friends.

Lily's mom said, "I'm sorry, Lily. I'm sorry to play with you."

Lily was so happy and said, "I'm sorry, Lily. I'm sorry to be careful."

Lily was so happy and said,
```

### Bucketed

Training command:

```bash
python scripts/train_model.py --config configs/optional/tiny_bucketed.yaml --bucketed --num_epochs 2
```

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_bucketed/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

Final metrics:

- train loss: `3.4424`
- train perplexity: `31.6334`
- train accuracy: `0.3369`
- train top-5 accuracy: `0.5776`
- val loss: `3.3413`
- val perplexity: `28.5028`
- val accuracy: `0.3557`
- val top-5 accuracy: `0.5932`

Greedy sample:

```text
Once upon a time, was a little girl named Lily. She loved to play with her toys and play with her friends. One day, Lily's mom told her to play with her toys. Lily was so excited to play with her toys.

Lily's mom said, "Lily, Lily. I want to play with the park."

Lily said, "I'm sorry, Lily. I'm sorry, but I can't worry."

Lily was so happy. She asked her mom to her mom
```

## Beam Search Recommendation

Use beam search on:

- `checkpoints/tiny_rope/best_model.pt`

Reason:

- it has the best validation loss by a large margin: `2.4419`
- it has the best validation perplexity: `11.6212`
- it has the best validation accuracy: `0.4723`
- its greedy sample is also the strongest of the runs recorded here

Recommended beam-search command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_rope/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --beam_width 5 \
  --max_new_tokens 100
```

Observed beam-search sample:

```text
Once upon a time, was a little girl named Lily. She loved to play with her toys, especially her toys. One day, she went to the park with her mommy and daddy. They saw a big slide and wanted to play with it.

Lily asked her mommy, "Can I play with it?" Her mommy said, "Sure, but be careful. Let's go to the park and play with it." Lily was happy and said, "Okay, but be careful. Let's go to the park
```

## Current Takeaway

Among the optional runs recorded so far:

- `RoPE` is the clear best performer
- `GQA`, `AMP`, and `bucketed` form a tight middle group with similar metrics
- `SwiGLU` improved over the plain 2-epoch baseline-style runs, but not as much as `RoPE`
- `RMSNorm` helped compared with the weakest runs here, but it was not competitive with `RoPE`
