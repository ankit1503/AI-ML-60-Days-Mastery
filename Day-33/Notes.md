# Day 33 — Transformer Encoder and Decoder Blocks

**Previously studied:** You have studied Transformer blocks and GPT decoder architecture. This is the detailed architecture reference.

## 1. What a Transformer block does
An attention sublayer mixes information across token positions. An MLP then transforms each token representation independently (the same MLP weights are applied at every position). Residual connections preserve a path for the original representation, and normalization stabilizes optimization.

A common pre-normalization encoder block is:

    x = x + SelfAttention(LayerNorm(x))
    x = x + MLP(LayerNorm(x))

Exact ordering differs across architectures. The original Transformer used a post-norm arrangement; many modern models use pre-norm.

## 2. Residual connection
A residual connection adds a sublayer's output to its input. The input and output shapes must match for direct addition. Residual paths help information and gradients flow through deep networks.

## 3. Layer normalization
LayerNorm normalizes feature values within each token's feature dimension (in a typical Transformer configuration), then applies learned scale and bias. It is different from BatchNorm, which uses batch/spatial statistics in common configurations.

## 4. Feed-forward network (MLP)
A common Transformer MLP expands feature width, applies a nonlinearity, then projects back:

    MLP(x) = W2 * activation(W1*x + b1) + b2

For d_model=768 and hidden width 3072, the MLP expands four times then returns to 768. Modern variants may use gated activations such as SwiGLU.

## 5. Encoder vs decoder
Encoder self-attention is commonly bidirectional: a token can attend to all allowed input positions. Decoder self-attention is often causal: position t cannot see future positions. Encoder-decoder architectures may also use cross-attention, where decoder queries attend to encoder outputs.

## 6. GPT decoder and next-token prediction
Given tokens [t1,t2,t3,t4], training input may be [t1,t2,t3] and targets [t2,t3,t4]. The causal mask prevents position t from using future tokens. Cross-entropy compares predicted next-token distributions with targets.

## 7. PyTorch encoder example
    import torch
    import torch.nn as nn

    layer = nn.TransformerEncoderLayer(
        d_model=32, nhead=4, batch_first=True
    )
    encoder = nn.TransformerEncoder(layer, num_layers=2)
    x = torch.randn(2, 12, 32)
    y = encoder(x)
    print(y.shape)  # (2,12,32)

This is a reference implementation, not a byte-for-byte reproduction of GPT or SAM blocks.

## 8. Interview questions
1. Why residual connections? Preserve information and improve gradient flow.
2. What does LayerNorm normalize? Feature values within each token in common Transformer usage.
3. What does MLP do? Applies a learned nonlinear transformation independently at each token.
4. Why causal mask? Prevent future-token leakage.
5. Encoder vs decoder attention? Encoder commonly bidirectional; decoder commonly causal.
6. What is cross-attention? Queries attend to keys/values from another representation sequence.
7. Why can pre-norm help? It often improves optimization stability in deep Transformer stacks.

## Practical task
Draw a pre-norm block and label both residual additions. Then explain why the MLP does not mix token positions while attention does.

## Next lesson
Day 34 applies this architecture to images by turning image patches into tokens.
