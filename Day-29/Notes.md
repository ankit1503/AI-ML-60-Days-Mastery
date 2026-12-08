# Day 29 — Embeddings and Query, Key, Value (Q/K/V)

**Previously studied:** You have studied embeddings, Q/K/V and self-attention. This is the detailed consolidation chapter; later lessons extend it to attention computation, multiple heads and Transformer blocks.

## Learning outcomes
Explain why embeddings are needed; derive Q/K/V projections; identify tensor shapes; distinguish self-attention from cross-attention; and implement the projection stage in PyTorch.

## 1. Why embeddings?
A token ID or image patch is discrete input. Neural networks operate on numeric vectors. An embedding maps each item to a learned dense representation of width d_model.

For a text sequence of length L, the embedded input commonly has shape (B,L,d_model). For a Vision Transformer, each image patch becomes a token with the same embedding width. The model can then process text tokens or image tokens using similar sequence operations.

## 2. What are Q, K and V?
Think of a searchable library:
- Query (Q): what the current token is looking for.
- Key (K): the searchable description associated with each token.
- Value (V): the information that token contributes if selected.

This is an intuition, not the literal implementation. Q/K/V are learned projections of input representations:

Q = XW_Q, K = XW_K, V = XW_V

If X has shape (B,L,d_model), a common configuration produces Q and K of shape (B,L,d_k), and V of shape (B,L,d_v). The dimensions depend on the architecture.

## 3. Why three projections?
The same token representation needs three roles. Query expresses the relationship it wants to compute; key expresses how other tokens can be matched; value carries the content to aggregate. Learned matrices allow these roles to be different even though they originate from the same X.

In cross-attention, Q may come from one sequence while K and V come from another.

## 4. Worked shape example
Let B=2, L=5, d_model=8 and one head width d_k=d_v=4.
- X: (2,5,8)
- W_Q: (8,4) in the mathematical convention
- Q=XW_Q: (2,5,4)
- K: (2,5,4)
- V: (2,5,4)
- QK transpose: (2,5,5), because each of 5 query positions scores all 5 key positions.
- Attention output: (2,5,4).

For batched tensors, transpose only the final two dimensions: K.transpose(-2,-1). A plain transpose can swap batch and sequence axes by mistake.

## 5. Runnable PyTorch projection example
    import torch
    import torch.nn as nn

    B, L, d_model, d_head = 2, 5, 8, 4
    x = torch.randn(B, L, d_model)
    q_proj = nn.Linear(d_model, d_head, bias=False)
    k_proj = nn.Linear(d_model, d_head, bias=False)
    v_proj = nn.Linear(d_model, d_head, bias=False)

    q = q_proj(x)
    k = k_proj(x)
    v = v_proj(x)
    print(x.shape, q.shape, k.shape, v.shape)
    # [2,5,8] [2,5,4] [2,5,4] [2,5,4]

The weights are randomly initialized here. Training adjusts them so useful matching and aggregation patterns emerge.

## 6. Self-attention vs cross-attention
- Self-attention: Q, K and V are derived from the same sequence. Tokens exchange information with other tokens in that sequence.
- Cross-attention: Q comes from a target/query sequence; K and V come from a source/context sequence.

In encoder-decoder models, decoder queries can attend to encoder outputs. In SAM, prompt-related representations and image features interact in the mask decoder; inspect the exact implementation for the direction and order of its attention blocks rather than assuming every block is identical.

## 7. Common mistakes
- Treating Q/K/V as three different input modalities. Usually they are learned projections.
- Confusing token count L with embedding width d_model.
- Forgetting that attention scores are pairwise token relationships and therefore have two sequence axes.
- Assuming all architectures use identical Q/K/V dimensions or biases.

## 8. Interview questions
1. Why project X into Q/K/V instead of using X directly? To learn distinct matching and content spaces.
2. What is the shape of self-attention scores? Usually (B,L,L) per head.
3. Can Q and K lengths differ? Yes, in cross-attention.
4. What does a key represent? A learned feature used to score compatibility with a query.
5. What does a value represent? The content aggregated according to attention weights.
6. Why are embeddings needed? To map discrete symbols or patches into continuous vector spaces.

## Practice with solution
For B=4, L=12, d_model=64 and d_head=16, calculate Q, K, V and score shapes.
**Solution:** Q/K/V are (4,12,16); scores are (4,12,12) per head.

## Next lesson
Day 30 derives scaled dot-product attention numerically, including matrix multiplication, scaling, softmax and weighted value aggregation.
