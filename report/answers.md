# Lab 3 Short Answers

Answer the required questions from `docs/LAB_QUESTIONS.md` here.
Focus on conceptual or methodological reasoning. Put full empirical detail in
`report/main.md`.

## Q1

We mask attention logits before softmax because softmax normalizes across all positions so if masked positions are still present they take some probability and modify the distribution over the valid positions. By setting masked logits to a very large negative value first their probability becomes essentially zero and only legal positions are normalized. If masking happened after softmax, the probabilities would no longer sum to 1 unless they were renormalized, and some probability would already have been used on illegal positions. In a decoder only model this is especially important for causal masking because future tokens should not affect the normalization step at all. The same logic applies to padding masks, padded tokens should receive no attention probability.

## Q2

When moving from MHA to GQA, the main change is that not every query head has its own key and value head. In MHA, each attention head has separate Q, K, and V projections, but in GQA multiple query heads share a smaller number of key/value heads. This reduces parameter count because the K and V projections are smaller, and it also lowers inference time memory use because the KV cache stores fewer key and value heads as sequence length grows. So GQA is mainly an efficiency change. The trade-off is that the model has less capacity in the key/value path, so quality can drop slightly compared with full MHA. In my runs, GQA reduced parameter count and remained functional, but it did not outperform the baseline checkpoint on quality.

## Q3

The main implementation difference between sinusoidal positional encoding and RoPE is where position information is applied. With sinusoidal encoding, you create a position dependent vector and add it to the token embedding before the transformer layers. With RoPE, you do not add a separate position vector to the embedding. You rotate the query and key vectors inside attention using position dependent sine/cosine factors. So RoPE changes the attention scores directly, because the query-key dot products now depend on position in a more direct way. I expected RoPE to improve quality without changing parameter count, and that is what happened. In my tiny runs, RoPE gave much better validation loss, perplexity, accuracy, and qualitative quality than the baseline while keeping model size the same.

## Q4

Token level perplexity is not directly comparable across different tokenizers because the tokenizer changes what a token actually is. One tokenizer may split text into many short pieces and another may use larger subwords and need fewer prediction steps for the same sentence. So the prediction problem changes and per token difficulty is not comparable across tokenizers. Because of that, a lower perplexity with one tokenizer does not mean the model is better in a sentence or semantic way. The tokens, segmentation choices, and average sequence length all affect the metric. If I were comparing tokenizers directly, I would care more about sequence length efficiency, time under a fixed context window, memory use, and qualitative quality.

## Q5

The dataset uses shifted input/target pairs because next token modeling trains the model to predict token `t+1` from tokens up to `t`. So if the sequence is `[x1, x2, x3, x4]`, the model input is usually `[x1, x2, x3]` and the target is `[x2, x3, x4]`. That matches the objective used at generation time. If input and target were identical the model would be trained to reproduce the current token instead of predicting the next one. In a decoder only transformer that creates a shortcut because each token can attend to itself so the model could learn to copy the token at the same position and make training loss look too good. That would be a bug because generation would no longer match training, at inference time the future token is not already in the input. The shifted tokens keep training aligned with how the model is used.

## Q6

One generation sample is weak evidence because generation is noisy and depends heavily on the prompt and decoding settings. A single sample can make a model look much better or much worse than it is usually, and it does not show whether the result is consistent across prompts or whether it was just a lucky example. A stronger analysis comes from combining multiple forms of evidence. The most important is validation metrics under a consistent setup, because those are less sensitive to prompt choice. I would also want multiple generation samples, matched prompts, and clear control over what variable actually changed. If the claim is about efficiency, I would also want parameter count, runtime, memory, or artifact size under a certain hardware setup. The most trustworthy claim is the one supported by both quantitative and repeated qualitative evidence.

## Optional Q7

In the quantization comparison, the biggest savings came from reduced model state size. FP16 and BF16 cut the stored model size in half compared with FP32, and in my tests they also gave slightly lower inference time on GPU, so they were the best practical trade-off. INT8 was also smaller than FP32, but in the script it used dynamic quantization on CPU, so it was not the same kind of comparison as the GPU runs. The top predicted next token stayed the same across formats, which means the quality change for that prompt was small, but the probabilities changed more under INT8 than FP16 or BF16. So the trade-off was lower storage cost and sometimes better runtime, but with some probability drift, and for INT8 in this script, a change in execution device.

## Optional Q8

In SFT only the response tokens should contribute to the loss. The prompt, instruction, and formatting tokens should still be visible to the model because they provide the context for the answer, but they should not be scored. The point of SFT is not to teach the model to repeat the prompt back, but to generate the right answer conditioned on that prompt. The standard way to do this is to build one combined prompt response sequence for the decoder, but mask the labels for the prompt tokens so their loss is ignored. That lets the model attend to the prompt while focusing optimization on the response behavior we want. If prompt tokens also contributed to the loss, the objective would turn into a copying task and the model would spend capacity reproducing text that is already given instead of improving the answer itself.