# Day 32 — Positional Information and ViT Patch Embeddings

**Previously studied:** Your earlier study included ViT foundations, patch embedding and the need for positional information. This chapter connects sequence modeling to a 2D image grid.

## 1. Why position is needed
Self-attention compares content vectors. If input tokens are permuted and the same permutation is applied to Q/K/V, standard self-attention follows that permutation. It does not inherently know that one token was first or that an image patch was top-left.

For language, order changes meaning. For images, location matters. Positional information supplies this missing structure.

## 2. Absolute and relative position
- Absolute position represents a token's location/index directly, using fixed sinusoidal values or learned embeddings.
- Relative position represents the offset or relationship between two positions.
- 2D position encodes row and column or uses a spatial scheme for image patches.

A ViT commonly adds positional embeddings to patch embeddings before Transformer blocks.

## 3. Sinusoidal encoding
PE(pos,2i) = sin(pos / 10000^(2i/d))
PE(pos,2i+1) = cos(pos / 10000^(2i/d))

Different dimensions use sine/cosine waves at different frequencies. Nearby positions have related encodings; multiple frequencies help distinguish positions over a range. Learned positional embeddings instead store trainable vectors for positions.

## 4. From image to patch tokens
For an RGB image of 224×224 and patch size 16×16:
- Patches per side: 224/16 = 14.
- Number of patches: 14×14 = 196.
- Flattened RGB patch length: 16×16×3 = 768.
- A learned projection maps each patch vector to d_model.
- Token sequence shape is (B,196,d_model), before any optional class token.

    Image (224×224 RGB)
          |
    split into 16×16 patches
          |
    14×14 = 196 patches
          |
    flatten each patch (768 values)
          |
    learned linear projection
          |
    196 token embeddings
          |
    add position information
          |
    Transformer encoder

## 5. Shape and compute calculation
For image H×W and square patch size P (assuming divisibility), token count is (H/P)×(W/P). If image dimensions double while patch size stays fixed, token count becomes four times larger. Dense attention's pairwise matrix then becomes roughly sixteen times larger.

## 6. Minimal patchification example
    import torch

    B, C, H, W, P = 2, 3, 224, 224, 16
    image = torch.randn(B, C, H, W)
    patches = image.unfold(2, P, P).unfold(3, P, P)
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
    patches = patches.view(B, 14 * 14, C * P * P)
    print(patches.shape)  # (2,196,768)

This extracts patches; it does not include the learned patch projection or positional embedding layer.

## 7. Connection to attention maps
With 196 patch tokens, one head's attention matrix can be (196,196). To visualize one query patch's attention over the image, select its row and reshape the 196 weights to 14×14. This is a patch-grid visualization, not a pixel-accurate segmentation mask.

## 8. Interview questions
1. Why positional information? Standard self-attention alone does not encode sequence order/spatial location.
2. How many 16×16 patches in 224×224? 196.
3. Flattened RGB patch length? 768.
4. Why is higher resolution expensive? More patches cause quadratic attention-score growth.
5. Absolute vs relative position? Absolute encodes a position; relative encodes relationships/offsets.
6. Is an attention map a segmentation mask? No, it visualizes attention weights.

## Next lesson
Day 33 moves from patch tokens into the full Transformer encoder block: attention, residual connections, normalization and MLP.
