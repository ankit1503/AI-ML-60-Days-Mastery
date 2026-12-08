# Day 31 — Self-Attention and Multi-Head Attention

**Previously studied:** You have studied self-attention and multi-head attention. This is the expanded chapter for concepts, tensor shapes and implementation details.

## 1. Self-attention
In self-attention, a sequence attends to itself. Given X, the model projects it into Q, K and V. Each token's query compares against the keys of all tokens, then uses the resulting weights to aggregate their values.

Each token can incorporate contextual information from other positions. The representation after attention is context-aware: the same token can produce a different output depending on its surrounding sequence.

## 2. Why multiple heads?
A single attention operation learns pairwise relationships in one projected space. Multi-head attention runs several attention operations in parallel. Different heads can learn different relationships, though specialization is learned rather than manually assigned.

head_i = Attention(XW_i^Q, XW_i^K, XW_i^V)
MHA(X) = Concat(head_1,...,head_h)W^O

If d_model=768 and h=12, a common design uses d_head=64. Concatenation returns width 12×64=768.

## 3. Shape walkthrough
Input: (B,L,d_model) = (2,10,768).
After Q/K/V projection and head split: (B,h,L,d_head) = (2,12,10,64).
Scores per head: (2,12,10,10).
Weighted values: (2,12,10,64).
Merge heads: (2,10,768).
Output projection: (2,10,768).

The number of heads changes how representation is partitioned; it does not necessarily increase total model width.

## 4. Head splitting and merging
    import torch

    B, L, D, H = 2, 10, 768, 12
    Dh = D // H
    q = torch.randn(B, L, D)
    q = q.view(B, L, H, Dh).transpose(1, 2)
    print(q.shape)  # (B,H,L,Dh)

    merged = q.transpose(1, 2).contiguous().view(B, L, D)
    print(merged.shape)  # (B,L,D)

After transpose, contiguous() creates a contiguous representation when needed for view. reshape may return a view or a copy depending on layout.

## 5. PyTorch reference implementation
    import torch
    import torch.nn as nn

    mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
    x = torch.randn(2, 10, 64)
    out, weights = mha(x, x, x, need_weights=True)
    print(out.shape)  # (2,10,64)

Weights are commonly averaged over heads by default. In supported PyTorch versions, average_attn_weights=False returns per-head weights; check the installed API.

## 6. Cost and limitations
Dense attention score computation is approximately proportional to B × h × L² × d_head. The score matrix itself has B × h × L² entries. Increasing image resolution or reducing patch size can make ViT attention expensive.

## 7. Common misconceptions
- Multiple heads are not multiple independent models; they are parallel subspaces within one layer.
- Heads are not guaranteed to correspond to human-readable concepts.
- Attention weights are not automatically explanations of model decisions.
- Head concatenation is normally designed to return d_model width, but variants can differ.

## 8. Interview questions
1. Purpose of multiple heads? Learn relationships in multiple representation subspaces.
2. Why split d_model across heads? Control total width while parallelizing attention.
3. Output shape before merging? (B,H,L,d_head).
4. Why contiguous after transpose? Ensure compatible memory layout for view.
5. Main sequence-length cost? Quadratic pairwise interactions.
6. Is one head always interpretable? No.

## Practice
For d_model=512 and h=8, calculate d_head. For batch 4 and sequence length 20, give split Q shape.
**Answer:** d_head=64; Q shape=(4,8,20,64).

## Next lesson
Day 32 adds position information. Without it, attention alone does not inherently encode order or spatial arrangement.
