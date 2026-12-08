# Day 36 — Transformer Blocks, GPT Decoder, LLM Training, and Vision

**Previously studied:** Your recorded progress includes Transformer blocks, GPT decoder architecture and high-level LLM training. This chapter consolidates that work and bridges language Transformers to ViT and SAM.

## 1. Encoder-style vs decoder-style Transformers
A Transformer encoder commonly uses bidirectional self-attention: each token can attend to other allowed tokens in the input. A causal decoder uses a mask so position t cannot attend to future positions t+1 onward. This supports autoregressive next-token prediction.

A GPT-style block commonly contains:
- causal masked multi-head self-attention;
- residual connection and normalization;
- feed-forward MLP;
- another residual/normalization path.

Modern GPT variants may use pre-normalization, rotary position embeddings, grouped-query attention, gated MLPs and other changes. Do not assume every GPT has exactly the original Transformer paper's layout.

## 2. Next-token training objective
Given tokens [t1,t2,...,tL], inputs and labels are shifted:
- input: t1, t2, ..., t(L-1)
- target: t2, t3, ..., tL

The model is trained to predict the next token at each position. Cross-entropy measures the difference between predicted vocabulary probabilities and the correct next token. During generation, the model repeatedly predicts a next-token distribution, selects a token, appends it and runs again. KV caching can avoid recomputing previous key/value states.

## 3. High-level LLM training stages
- Data preparation: collect, filter, deduplicate and tokenize data.
- Pretraining: optimize next-token prediction on large corpora.
- Supervised fine-tuning: train on curated instruction/response examples.
- Preference alignment: use preference data and a suitable optimization method to improve response behavior.
- Evaluation/deployment: test quality, safety, latency, throughput and memory.

This is a high-level pattern, not a universal recipe. Training pipelines vary.

## 4. Why vision Transformers are related but not identical
A ViT turns image patches into tokens. Transformer machinery processes those tokens. Unlike text, the input has 2D spatial structure, so patchification and positional information matter. Vision models may use encoder-only stacks, hybrid CNN/Transformer structures, windowed attention or specialized image encoders.

## 5. SAM connection
SAM uses a ViT-family image encoder in the original architecture, but SAM is not simply GPT for images. It is a promptable segmentation system:
- image encoder creates image features;
- prompt encoder represents points, boxes and mask prompts;
- mask decoder fuses image and prompt information to predict masks and quality scores.

The image embedding can be reused for multiple prompts on the same image. This avoids rerunning the expensive image encoder for each interaction.

## 6. Interview questions
1. Why causal masking in GPT? Prevent future-token leakage during autoregressive prediction.
2. What is next-token prediction? Predict token t(i+1) from preceding context.
3. Why shift labels? Output at position i is trained against the next token.
4. Why does ViT need patch embeddings? Convert image regions into a token sequence.
5. Is SAM a generative language model? No, it is a promptable vision segmentation model.
6. Benefit of caching SAM image embeddings? Avoid recomputing image features for each prompt on the same image.

## Self-check
Explain causal masking versus bidirectional encoder attention. Draw the shifted next-token training example. Then draw the SAM image encoder → prompt encoder + image embedding → mask decoder pipeline.

## Next lesson
The next section begins detailed SAM architecture study: image encoder, prompt encoder, mask decoder, tensor interfaces and prompt handling.
