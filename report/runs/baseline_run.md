# Baseline Run Record

## Summary

- baseline config: `configs/tiny.yaml`
- tokenizer path: `assets/tokenizers/english_bytebpe_8k.json`
- packed dataset dir: `output/packed/tinystories_tiny`
- checkpoint dir: `checkpoints/tiny`
- best checkpoint path: `checkpoints/tiny/best_model.pt`
- device: `cuda`
- GPU: `NVIDIA GeForce RTX 4090`
- GPU memory reported by script: `25.25 GB`
- visible GPUs: `1`
- model parameters: `5,256,704`
- non-embedding parameters: `3,159,552`

## Data Preparation

Packed dataset command:

```bash
python scripts/prepare_packed_dataset.py \
  --input_path output/english_data/tinystories_train_50k.jsonl \
  --tokenizer_path assets/tokenizers/english_bytebpe_8k.json \
  --output_dir output/packed/tinystories_tiny \
  --max_seq_len 512 \
  --max_examples 50000 \
  --no_add_special_tokens
```

Packed dataset result:

- format: `packed_lm_v1`
- vocab size: `8192`
- token dtype: `uint16`
- max seq len: `512`
- add special tokens: `false`
- kept examples: `48,507`
- total tokens: `9,941,233`
- split ratio: `[0.995, 0.005, 0.0]`
- split seed: `42`
- skipped too short: `0`
- skipped too long: `1,481`

## Initial 1-Epoch Baseline

Training command:

```bash
python scripts/train_model.py --config configs/tiny.yaml --num_epochs 1
```

Training configuration highlights:

- batch size: `16`
- learning rate: `3e-4`
- weight decay: `0.01`
- epochs: `1`
- scheduler: `warmup_cosine`
- warmup steps: `200`
- mixed precision: `false`
- gradient accumulation steps: `1`
- max grad norm: `1.0`

Loaded dataset sizes:

- train examples: `48,264`
- val examples: `242`
- train batches: `3,017`
- val batches: `16`

Final training metrics:

- train loss: `4.7052`
- train perplexity: `232.56`
- train accuracy: `0.2056`
- train top-5 accuracy: `0.4078`

Final validation metrics:

- val loss: `3.9781`
- val perplexity: `53.86`
- val accuracy: `0.2820`
- val top-5 accuracy: `0.5004`

Artifacts produced:

- `checkpoints/tiny/checkpoint_epoch_1.pt`
- `checkpoints/tiny/best_model.pt`

## Initial Generation Check

Generation command:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100
```

Observed sample:

```text
Once upon a time, little girl loved out to play together. Every day fun, until she noticed the bag out of drawings. Every day, her, so excited chasing the biggest tail.

The puppy started to his idea at medicine for him. She found up at bored a because she knocked to hardly she played the candle, but he turned by in the signs.

The man put a while the dog, looking with fun people and the yard around the tubune paper and saw out to go to show.
```

## Interpretation

This run is a successful baseline because:

- the packed dataset was created successfully
- training completed for one epoch without crashing
- train and validation metrics stayed finite
- checkpoints were saved
- text generation from the saved checkpoint worked end to end

The generated text is not polished, but it is coherent enough to show that the
baseline pipeline is functioning. That is acceptable for a first 1-epoch tiny
baseline run.

## Resumed No-Extension Run to 4 Epochs

Resume command:

```bash
python scripts/train_model.py \
  --config configs/tiny.yaml \
  --resume_from checkpoints/tiny/checkpoint_epoch_1.pt \
  --num_epochs 4
```

Final observed metrics from the resumed run:

- epoch 3 train loss: `3.0766`
- epoch 3 train perplexity: `21.68`
- epoch 3 train accuracy: `0.3772`
- epoch 3 train top-5 accuracy: `0.6302`
- epoch 3 val loss: `3.0096`
- epoch 3 val perplexity: `20.5004`
- epoch 3 val accuracy: `0.3906`
- epoch 3 val top-5 accuracy: `0.6433`

- epoch 4 train loss: `3.0558`
- epoch 4 train perplexity: `21.36`
- epoch 4 train accuracy: `0.3789`
- epoch 4 train top-5 accuracy: `0.6320`
- epoch 4 val loss: `3.0096`
- epoch 4 val perplexity: `20.5004`
- epoch 4 val accuracy: `0.3906`
- epoch 4 val top-5 accuracy: `0.6433`

Artifacts after the resumed run:

- `checkpoints/tiny/checkpoint_epoch_2.pt`
- `checkpoints/tiny/checkpoint_epoch_3.pt`
- `checkpoints/tiny/checkpoint_epoch_4.pt`
- `checkpoints/tiny/best_model.pt`

Important note:

- `best_model.pt` was not overwritten at epoch 4 because the trainer only updates
  the best checkpoint when validation loss is strictly lower
- epoch 4 matched epoch 3 validation loss rather than improving it
- as a result, `best_model.pt` still points to the best earlier checkpoint from
  the epoch-3 stage of training

## Stronger Baseline Generation Check

Generation commands used after the resumed run:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100
```

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --top_k 50
```

Greedy sample from the stronger baseline:

```text
Once upon a time, old man called Jack. He was three years old and loved to explore the world. One day, Jack was walking in the park when he saw a big, shiny tree. He was so excited to see what it was.

"What is you doing?" asked.

"I'm going to the tree," said the rabbit.

"I'm looking for you," said the rabbit.

"I'm sorry, but I'm here to help you. I'm here
```

Sampled output from the stronger baseline:

```text
Once upon a time, boy was very adventurous. He loved threecuuning his friends and all the children.

One day, the boy went to their dad and asked her that the family was excited with the little boy. The boy said he could lend the boy a hug and try to the two bations of tears for the nearest field.

Srois decided to help both of the day. He showed his hands and jokes for hours the same adventure. He said to his bedroom because he did
```

## Current Baseline Interpretation

The no-extension baseline is now validated in two stages:

- a 1-epoch end-to-end run proving the full baseline path works
- a stronger resumed run through 4 epochs showing substantially better
  validation metrics and more coherent generation

The stronger no-extension checkpoint is a good reference point before starting
extension-based experiments.

## Matched 2-Epoch Baseline for Optional Comparisons

To create a fairer baseline for the 2-epoch `tiny_*` optional runs, I also ran
an isolated 2-epoch no-extension baseline in a separate checkpoint directory:

```bash
python scripts/train_model.py \
  --config configs/tiny.yaml \
  --num_epochs 2 \
  --checkpoint_dir checkpoints/tiny_2epoch
```

Observed runtime context:

- device: `cuda`
- GPU: `NVIDIA GeForce RTX 3080`
- GPU memory reported by script: `10.36 GB`

Final metrics for the matched 2-epoch baseline:

- train loss: `3.4430`
- train perplexity: `31.5364`
- train accuracy: `0.3350`
- train top-5 accuracy: `0.5764`
- val loss: `3.3357`
- val perplexity: `28.3742`
- val accuracy: `0.3565`
- val top-5 accuracy: `0.5928`

Artifacts:

- `checkpoints/tiny_2epoch/checkpoint_epoch_1.pt`
- `checkpoints/tiny_2epoch/checkpoint_epoch_2.pt`
- `checkpoints/tiny_2epoch/best_model.pt`

This 2-epoch checkpoint is the fairest no-extension baseline match for:

- `checkpoints/tiny_rope/best_model.pt`
- `checkpoints/tiny_gqa/best_model.pt`

because those optional runs were also trained for 2 epochs on the same `tiny`
family setup.
