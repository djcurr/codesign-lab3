# Lab 3 Report

## Summary

* baseline command: `python scripts/train_model.py --config configs/tiny.yaml --num_epochs 2 --checkpoint_dir checkpoints/tiny_2epoch`
* baseline config: `configs/tiny.yaml`
* tokenizer path: `assets/tokenizers/english_bytebpe_8k.json`
* checkpoint path: `checkpoints/tiny_2epoch/best_model.pt`
* device / hardware: `cuda`, `NVIDIA GeForce RTX 3080`, `10.36 GB`
* baseline model size: `5,256,704` parameters
* experiment 1 changed variable: positional encoding (`sinusoidal` -> `rope`)
* experiment 2 changed variable: attention rule (`mha` -> `xsa`)

This focuses on two controlled architectural changes to a baseline tiny transformer trained on the same tokenizer, dataset, and general optimization setup. The main comparisons used a matched 2-epoch baseline so that the experiments shared the same training budget.

The two main experiments improved the model by very different amounts. RoPE produced a large quality improvement across every recorded validation metric, making it the most successful of the experiments. XSA also improved every recorded validation metric, but by a smaller amount, so its result is a modest but positive refinement. The optional runs show that multiple modern transformer design choices stack well, especially in the combined `modern` architecture.

Some large trained checkpoint files were excluded from the git source because weight files exceeded GitHub's file size limit.

## Baseline

### Baseline Setup

The baseline used:

* config: `configs/tiny.yaml`
* tokenizer: `assets/tokenizers/english_bytebpe_8k.json`
* packed dataset: `output/packed/tinystories_tiny`
* model family: decoder-only transformer
* attention: `mha`
* positional encoding: `sinusoidal`
* normalization: `layernorm`
* norm position: `pre`
* FFN: `standard`
* activation: `gelu`

Packed dataset preparation:

```bash
python scripts/prepare_packed_dataset.py \
  --input_path output/english_data/tinystories_train_50k.jsonl \
  --tokenizer_path assets/tokenizers/english_bytebpe_8k.json \
  --output_dir output/packed/tinystories_tiny \
  --max_seq_len 512 \
  --max_examples 50000 \
  --no_add_special_tokens
```

Training configuration:

* batch size: `16`
* learning rate: `3e-4`
* weight decay: `0.01`
* scheduler: `warmup_cosine`
* warmup steps: `200`
* gradient accumulation: `1`
* AMP: `false`

Hardware context:

* device: `cuda`
* GPU: `NVIDIA GeForce RTX 3080`
* reported GPU memory: `10.36 GB`

For the main report comparisons, I trained a matched 2-epoch baseline:

```bash
python scripts/train_model.py \
  --config configs/tiny.yaml \
  --num_epochs 2 \
  --checkpoint_dir checkpoints/tiny_2epoch
```

Final baseline metrics used in this report:

| Metric             |  Baseline |
| ------------------ | --------: |
| Parameters         | 5,256,704 |
| Val loss           |    3.3357 |
| Val perplexity     |   28.3742 |
| Val accuracy       |    0.3565 |
| Val top-5 accuracy |    0.5928 |

This baseline ran on:

* device: `cuda`
* GPU: `NVIDIA GeForce RTX 3080`
* GPU memory: `10.36 GB`

The baseline checkpoint used for the two experiments is:

* `checkpoints/tiny_2epoch/best_model.pt`

Greedy generation check for the longer baseline:

```text
Once upon a time, old man called Jack. He was three years old and loved to explore the world. One day, Jack was walking in the park when he saw a big, shiny tree. He was so excited to see what it was.

"What is you doing?" asked.

"I'm going to the tree," said the rabbit.

"I'm looking for you," said the rabbit.

"I'm sorry, but I'm here to help you. I'm here
```

The sample is not polished, but it is coherent enough to show the baseline pipeline is functioning end to end.

## Metrics and Evidence

Model quality is evaluated using:

* validation loss
* validation perplexity
* token-level accuracy
* top-5 accuracy

Validation perplexity is the most important metric in this report because it shows language model prediction quality. Accuracy and top-5 accuracy give more evidence about token prediction performance and help show whether a gain is consistent across metrics. Greedy text generation is used as evidence to check whether changes in the validation metrics align with visible differences in coherence, repetition, and sentence stability.

## Experiment 1: RoPE vs Baseline

### Question

Does replacing sinusoidal positional encoding with RoPE improve language model quality under the same small model training setup?

### Changed Variable

* baseline: `pos_encoding_type = sinusoidal`
* experiment: `pos_encoding_type = rope`

### Controlled Variables

* `tiny` config family
* same tokenizer: `english_bytebpe_8k.json`
* same packed dataset: `output/packed/tinystories_tiny`
* same batch size: `16`
* same learning rate: `3e-4`
* same number of epochs for the comparison run: `2`
* same optimizer, scheduler family, and checkpointing path style

### Commands

Training:

```bash
python scripts/train_model.py --config configs/optional/tiny_rope.yaml --num_epochs 2
```

Generation:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_rope/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

### Metrics

| Metric             |  Baseline |      RoPE |
| ------------------ | --------: | --------: |
| Parameters         | 5,256,704 | 5,256,704 |
| Val loss           |    3.3357 |    2.4419 |
| Val perplexity     |   28.3742 |   11.6212 |
| Val accuracy       |    0.3565 |    0.4723 |
| Val top-5 accuracy |    0.5928 |    0.7356 |

### Generation Comparison

RoPE greedy sample:

```text
Once upon a time, was a little girl named Lily. She loved to play with her toys and her toys. One day, she found a big box in the box. She picked it up and put it in her pocket.

Lily's mom said, "Lily, you need to clean up your toys. You can make a mess." Lily was happy and said, "Thank you, Mommy. I love you."

Her mom said, "You're welcome, Lily. You are a good friend."
```

Compared with the baseline sample, the RoPE output is more coherent, less broken at the sentence level, and better at maintaining a simple story structure. It still has repetition, but it is much stronger than the baseline.

### Conclusion

RoPE was the strongest single architecture change I tested in the tiny config. It improved validation loss, perplexity, accuracy, and top-5 accuracy while keeping the parameter count unchanged. The size of the perplexity reduction is large, from `28.3742` to `11.6212`, showing a large shift in quality. The generation sample supports this qualitatively, the output still isn't perfect but much more coherent and stable than the baseline sample.

The trade-off is very favorable. RoPE improves quality without increasing parameter count, and there is no clear downside in the reported metrics or hardware context. Of the controlled experiments in this report, RoPE is the clearest success.

### Limitation

The comparison is still based on short runs on a small model, so the result is not a conclusion about all scales or all datasets. Generation quality is also shown with only a small number of samples, so the strongest evidence comes from the validation metrics. Within this setup, the evidence for RoPE is strong because both the quantitative and qualitative results show significant improvement.

## Experiment 2: XSA vs Baseline

### Question

Can a custom exclusive self-attention rule improve quality over standard multi-head attention with the same tiny training setup?

### Changed Variable

* baseline: `attention_type = mha`
* experiment: `attention_type = xsa`

### Controlled Variables

* `tiny` config family
* same tokenizer: `english_bytebpe_8k.json`
* same packed dataset: `output/packed/tinystories_tiny`
* same batch size: `16`
* same learning rate: `3e-4`
* same optimizer/scheduler family
* same training duration for the comparison run: `2` epochs

### Commands

Training:

```bash
python scripts/train_model.py --config configs/optional/tiny_xsa.yaml --num_epochs 2
```

Generation:

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/tiny_xsa/best_model.pt \
  --tokenizer assets/tokenizers/english_bytebpe_8k.json \
  --prompt "Once upon a time," \
  --max_new_tokens 100 \
  --greedy
```

### Metrics

| Metric             |  Baseline |       XSA |
|--------------------|----------:|----------:|
| Parameters         | 5,256,704 | 5,256,704 |
| Val loss           |    3.3357 |    3.2603 |
| Val perplexity     |   28.3742 |   26.3028 |
| Val accuracy       |    0.3565 |    0.3624 |
| Val top-5 accuracy |    0.5928 |    0.6075 |

### Motivation

XSA is a recent attention modification by Zhai. The idea is to constrain the attention output so that it captures only information orthogonal to the token’s own value vector. This should promote better context modeling, not partially repeating information already present at the current position. Let y_i be the standard attention output and v_i be the self value vector at position i. XSA computes a new output z_i by subtracting from y_i its projection onto v_i. It removes the component of the attention output that is in the direction of the self value vector.

In the XSA paper, Zhai shows that this modification helps Transformer sequence modeling performance relative to standard self-attention, with improvements across model sizes up to 2.7B parameters and larger gains at longer sequence lengths. The result here is less significant than the paper’s large model findings, but it still shows XSA can give a positive effect in this smaller experiment.

### Generation Comparison

XSA greedy sample:

```text
Once upon a time, was very excited. He was very excited to go to the park and explore the park. He was so excited to see what was.

One day, he saw a little girl named Lucy. She was so excited to see what was. She wanted to be careful. She asked her mom if she could help her.

The next day, she went to the park and saw a big, a big, a little girl named Lily. She was so happy and said, "I'm
```

The sample is still repetitive and not perfect, but it is functioning and is consistent with the small metric improvement over the baseline.

### Conclusion

XSA produced a small but consistent improvement over the 2-epoch baseline on every validation metric while keeping the same parameter count. The change is narrow, conceptually motivated by prior work, and quantitatively positive in this scenario, but the gains here are much smaller than the results reported in the original XSA paper.

### Reference

Zhai, Shuangfei. *Exclusive Self Attention*. arXiv preprint arXiv:2603.09078, 2026.

### Limitation

XSA is a custom modification, not a standard widely used variant like RoPE or GQA, so the result is more exploratory. The improvements are also much smaller than the RoPE gains, so a longer training would be useful to test how robust the improvement is. The sample is still rough, so the validation metrics are more important than the generation output.

## Generation Comparison

Across the experiments, the qualitative results mostly agree with the validation metrics. The baseline sample is coherent enough to show that the pipeline works, but is repetitive and unstable. The RoPE sample is the strongest, it still contains repetition, but it has a clearer story structure and generates more natural sentence progression. The XSA sample is functional and slightly improved over the baseline, but is still repetitive and less polished than the RoPE output.

## Trade-offs

The two main experiments in this report study different kinds of architectural trade-offs, even though neither one changes the overall parameter count. RoPE tests whether changing positional encoding can substantially improve language-model quality under a fixed small-model setup. XSA tests whether a narrower modification to the attention computation can improve performance without changing the scale of the model. RoPE is studying a high impact architectural change, and XSA is studying a more local attention refinement.

The results show these are not equal. RoPE gives a large and clear quality improvement, especially in perplexity, and its sample is clearly more coherent than the baseline. XSA also improves the validation metrics, but only slightly, and is still fairly repetitive. In this training setting, positional encoding is a much more effective design choice than XSA.

## Optional and Bonus Results

In addition to the two controlled experiments, I completed optional runs to test whether other architectural and runtime changes were beneficial. Some of these runs come from different configs, different parameter counts, or different training budgets, so they are not all strict comparisons with the baseline.

I completed the following optional extensions beyond the two required experiments:

* `GQA`
* `RMSNorm`
* `XSA`
* `SwiGLU`
* AMP
* bucketed batching
* beam search
* pre-norm vs post-norm
* `modern` combined architecture
* `MoE`
* quantization comparison

Notable findings:

* within the tiny family runs, RoPE was the strongest single change
* XSA gave a smaller but consistent gain over the matched baseline
* `pre-norm` was better than `post-norm`
* beam search was implemented and tested as an inference-time decoding extension; on the RoPE checkpoint it produced a coherent sample and worked end to end
* the `modern` stack was the strongest run within the `experiment_configs.yaml` family
* scaling the modern stack up to a larger model and longer training budget gave the strongest quality metrics overall
* the combined `GQA+XSA` large model run was also very strong, but its greedy sample still showed repetition
* the full MoE path worked end to end but did not beat RoPE or `modern`

Recorded beam-search sample on the `RoPE` checkpoint:

```text
Once upon a time, was a little girl named Lily. She loved to play with her toys, especially her toys. One day, she went to the park with her mommy and daddy. They saw a big slide and wanted to play with it.

Lily asked her mommy, "Can I play with it?" Her mommy said, "Sure, but be careful. Let's go to the park and play with it." Lily was happy and said, "Okay, but be careful. Let's go to the park
```

### Optional Run Summary


| Run            | Family               |     Params | Epochs | Val loss | Val ppl | Main note                                  |
|----------------|----------------------|-----------:|-------:|---------:|--------:|--------------------------------------------|
| Baseline       | `tiny`               |  5,256,704 |      2 |   3.3357 | 28.3742 | matched no-extension reference             |
| RMSNorm        | `tiny_*`             |  5,254,400 |      2 |   3.4425 | 31.5613 | slightly worse than baseline               |
| GQA            | `tiny_*`             |  4,993,536 |      2 |   3.3402 | 28.5186 | lower parameter count, nearly same quality |
| XSA            | `tiny_*`             |  5,256,704 |      2 |   3.2603 | 26.3028 | custom attention variant, modest gain      |
| RoPE           | `tiny_*`             |  5,256,704 |      2 |   2.4419 | 11.6212 | strongest tiny-family result               |
| SwiGLU         | `tiny_*`             |  6,309,376 |      2 |   3.2310 | 25.5604 | better quality, more parameters            |
| AMP            | `tiny_*`             |  5,256,704 |      2 |   3.3519 | 28.8298 | runtime-oriented variant                   |
| Bucketed       | `tiny_*`             |  5,256,704 |      2 |   3.3413 | 28.5028 | data-loader efficiency variant             |
| Pre-norm       | `experiment_configs` |  5,256,704 |      2 |   3.7497 | 42.6486 | better than post-norm                      |
| Post-norm      | `experiment_configs` |  5,256,704 |      2 |   3.9451 | 51.8477 | more unstable and repetitive               |
| Modern         | `experiment_configs` |  6,043,904 |      2 |   2.5693 | 13.1046 | strongest in that family                   |
| MoE            | `tiny_moe`           | 11,567,632 |      2 |   3.4429 | 31.5763 | functional, not quality-leading            |
| Small Plus     | `small_plus`         | 29,414,400 |      1 |   3.1641 | 24.2867 | scale-up run, not matched                  |
| Modern Plus    | larger modern family | 35,709,440 |     10 |   1.7308 |  5.7499 | strongest non-XSA large-model run          |
| Modern GQA+XSA | larger modern family | 35,709,440 |      2 |   1.9450 |  7.1207 | custom combined attention variant          |

### Quantization

Using `checkpoints/exp_modern/best_model.pt`, I compared `fp32`, `fp16`, `bf16`, and `int8` with `scripts/quantization_bonus.py`.

Hardware:

* GPU: `NVIDIA GeForce RTX 3080`
* GPU memory: `10.36 GB`

Results:

| Format | Device | Latency (ms) | State size (MB) |
|--------|--------|-------------:|----------------:|
| fp32   | cuda   |        6.644 |          23.078 |
| fp16   | cuda   |        6.219 |          11.550 |
| bf16   | cuda   |        6.197 |          11.550 |
| int8   | cpu    |        6.023 |          13.845 |

The quantization results show a clear memory trade-off across formats. Both `fp16` and `bf16` reduce the model state size by around half compared to `fp32`, and they are also slightly faster in this setup. The `int8` result also reduces state size compared to `fp32`, but the script runs on CPU, so it's not directly comparable to the CUDA timings. The quality from this comparison is limited but still useful. The top predicted next token stayed the same across formats for the prompt, so reduced precision did not significantly change the prediction behavior. This is not full output equivalence, but does show quantization works for this model.

## Limitations and Next Steps

The main limitation of this project is that many of the runs were short, especially the optional ones. Two epochs is enough to show differences between architectures, but some changes could be better or worse after longer training. Another limitation is the generation samples are useful qualitative evidence, but they are not strong enough on their own to support a claim without the validation metrics.

The most useful next steps would be a longer baseline to XSA comparison since that is where the current gain is positive but still low. Longer `small_plus` or `modern` runs would also help show how the strongest architectural choices react with more training. A third useful extension would be a more systematic generation comparison across multiple prompts so that qualitative differences could be discussed with more confidence instead of a single sample per run.

## Final Takeaway

The baseline transformer path is complete and works end to end. Of the two experiments, RoPE was the clearest win, but XSA showed that a small attention modification could produce a consistent gain over the baseline. The optional results also show that more modern transformer design choices stack well, especially in the combined `modern` run. Together, these results show that architectural choices matter a lot even at small scale, but they do not all matter equally.

For submission packaging, I chose the stronger `modern` checkpoint since it shows the strongest model behavior during the project.
