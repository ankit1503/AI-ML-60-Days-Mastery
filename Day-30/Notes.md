# Day 30 — Scaled Dot-Product Attention, Step by Step

**Previously studied:** QK transpose, scaling, softmax and weighted aggregation. This chapter expands the numerical derivation and masking details.

## 1. The complete operation
Attention(Q,K,V) = softmax((QKᵀ / √d_k) + M)V

Operations:
1. Compare each query with every key using dot products.
2. Divide scores by √d_k.
3. Add an optional mask M.
4. Apply softmax across the key axis.
5. Use the weights to compute a weighted sum of value vectors.

## 2. Numerical example
Use q=[1,0], k1=[1,0], k2=[0,1], values v1=10 and v2=20, and d_k=2.

Raw dot products are [1,0]. Scaled scores are [1/√2,0], approximately [0.7071,0].
Softmax gives approximately [0.670,0.330].
Output = 0.670×10 + 0.330×20 = 13.30.

The query prefers key 1, but key 2 still contributes. Attention is a weighted combination, not necessarily a hard selection.

## 3. Why divide by √d_k?
If query and key components have roughly zero mean and unit variance, their dot product is a sum of d_k terms. Its variance tends to grow with d_k. Large scores can make softmax very peaked, yielding small gradients for most positions. Scaling helps keep score magnitudes manageable.

## 4. Softmax
For score vector s, softmax(s_i) = exp(s_i) / sum_j exp(s_j). It converts scores into nonnegative weights summing to one. Numerically stable implementations subtract the maximum score before exponentiation; this does not change the result.

## 5. Runnable PyTorch implementation
    import math
    import torch

    B, Lq, Lk, dk, dv = 2, 3, 4, 8, 6
    q = torch.randn(B, Lq, dk)
    k = torch.randn(B, Lk, dk)
    v = torch.randn(B, Lk, dv)

    scores = q @ k.transpose(-2, -1) / math.sqrt(dk)
    # (B,Lq,dk) @ (B,dk,Lk) -> (B,Lq,Lk)
    weights = torch.softmax(scores, dim=-1)
    out = weights @ v
    # (B,Lq,Lk) @ (B,Lk,dv) -> (B,Lq,dv)
    print(scores.shape, weights.shape, out.shape)

Expected shapes: (2,3,4), (2,3,4), (2,3,6).

## 6. Masks
A mask prevents selected query-key pairs from receiving attention. A common implementation adds zero to allowed positions and a very negative value to blocked positions before softmax. Blocked positions then receive approximately zero weight.
- Padding mask: ignore padding tokens.
- Causal mask: prevent a token from looking at future tokens.
- Application-specific mask: restrict attention according to architecture rules.

Be explicit about mask shape and broadcasting. A wrong axis order can silently block the wrong positions.

## 7. Complexity
For sequence length L, dense self-attention computes an L×L score matrix per head. Doubling L roughly quadruples the pairwise score count. This matters for high-resolution images because patch count can become large.

## 8. Debugging failures
- Matrix multiplication shape error: inspect inner dimensions.
- Softmax on wrong dimension: weights may sum to one across features instead of keys.
- NaNs: inspect inputs, dtype, masking values and numerical stability.
- Incorrect causal mask: print the matrix for a tiny sequence and verify future positions are blocked.

## 9. Interview questions
1. Why is attention scaled? To control score variance as key dimension grows.
2. Along which axis is softmax applied? Over keys for each query.
3. What does each row represent? One query's distribution over key positions.
4. What does causal masking enforce? No access to future positions.
5. What is the score shape? (B,Lq,Lk) per head.
6. Why is attention quadratic in sequence length? It forms pairwise query-key scores.

## Practice
Change Lk from 4 to 8. Which dimensions change?
**Answer:** Scores/weights change from (2,3,4) to (2,3,8); output remains (2,3,6) if V has 8 positions and value width 6.

## Next lesson
Day 31 explains self-attention, multiple heads, head splitting/merging and the full multi-head projection path.
