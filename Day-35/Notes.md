# Day 35 — Attention Maps: Reading, Visualizing, and Interpreting Them

**Previously studied:** You completed the attention-map chapter in your earlier ViT study. This expanded reference makes tensor interpretation and limitations explicit.

## 1. What an attention map contains
For one attention head, weights typically have shape (B,L_query,L_key); retaining heads gives (B,H,L_query,L_key). Each query row is a distribution over key positions after softmax.

For ViT with L=196 patch tokens, one head's map is (196,196). Row i indicates how query patch i weights each key patch.

## 2. Extract and reshape one row
    # attn: (B, heads, tokens, tokens)
    one_head = attn[0, 0]          # (L,L)
    query_weights = one_head[20]   # (L,)
    patch_grid = query_weights.reshape(14, 14)

If a class token exists, token indices and grid size must account for it. Remove the class-token row/column before reshaping patch-to-patch weights. Do not reshape 197 tokens directly into a 14×14 grid.

## 3. What visualization does and does not mean
Attention maps help inspect information routing. They do not prove that a region caused a prediction, nor do they equal object boundaries. A model combines attention with MLP transformations, residual pathways and multiple layers. Different heads and layers may show different patterns.

Useful inspection:
- inspect individual heads and layers;
- compare early and late layers;
- average heads only when losing head-specific detail is acceptable;
- compare attention with input images and ground-truth masks;
- use perturbation or attribution methods for stronger causal questions.

## 4. Practical cautions
Attention weights may be unavailable from optimized inference graphs if export omits them. Capturing them can increase memory and runtime. In a mobile app, attention visualization is usually a debugging/research feature, not a production requirement.

## 5. Interview questions
1. Shape of one ViT attention matrix? (L,L) per head.
2. Why reshape to a 2D grid? Patch tokens correspond to a spatial patch grid.
3. Why remove a class token? It is not an image patch.
4. Are attention weights explanations? Useful diagnostics, but not complete causal explanations.
5. Why might mobile exports not expose attention? Optimized graphs may retain only required outputs.

## Exercise
For a 16×16 patch grid, how many tokens and what is one head's attention matrix size?
**Answer:** 256 tokens; (256,256). With an extra class token, sequence length is 257 and patch-only weights must be sliced before reshaping.

## Next lesson
Day 36 connects Transformer vision encoders to SAM's image encoder and the promptable segmentation pipeline.
