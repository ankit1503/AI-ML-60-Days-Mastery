# Day 13 — Neurons, Perceptrons, Weights, and Bias

**Previously studied:** Your earlier beginner lesson introduced a neuron as a weighted sum plus bias and connected trainable weights to Transformer and LoRA parameters. This is the expanded reference chapter.

## 1. The artificial neuron
A neuron multiplies each input by a learned weight, adds the results and a bias, then applies an activation:

    z = w1*x1 + w2*x2 + ... + wn*xn + b
    a = activation(z)

Weights control each input's contribution. Bias shifts the pre-activation value independently of the input.

## 2. Numerical example
Let x=[2,-1], w=[0.5,3], b=1.
- Products: 0.5×2=1 and 3×(-1)=-3.
- Sum plus bias: 1-3+1=-1.
- ReLU output: max(0,-1)=0.

If bias becomes 3, z=1 and ReLU output becomes 1. Bias shifts the activation threshold.

## 3. Perceptron vs modern neuron
A classic perceptron uses a threshold activation for a binary decision. Modern networks commonly use differentiable activations such as ReLU, GELU, sigmoid or tanh, enabling gradient-based learning.

## 4. From one neuron to a layer
For batch matrix X of shape (B,in_features) and mathematical weight matrix W of shape (in_features,out_features):

    Y = XW + b

Output shape is (B,out_features). Each output column corresponds to one neuron. PyTorch nn.Linear stores weights as (out_features,in_features), so its implementation uses the equivalent transposed convention.

## 5. PyTorch example
    import torch
    import torch.nn as nn

    layer = nn.Linear(2, 3)
    x = torch.tensor([[2.0, -1.0], [0.0, 4.0]])
    y = layer(x)
    print(y.shape)            # (2,3)
    print(layer.weight.shape) # (3,2)
    print(layer.bias.shape)   # (3,)

## 6. Connection to Transformers and LoRA
Transformer projections are linear layers. For input embedding X:
Q=XW_Q, K=XW_K, V=XW_V.

LoRA adapts a frozen weight matrix by learning a low-rank update. A common form is W' = W + (alpha/r)BA. The base weight remains fixed; smaller A and B matrices are trainable. Understanding a simple neuron and linear layer is therefore a prerequisite for understanding parameter-efficient fine-tuning.

## 7. Check your understanding
- If all weights are zero but bias is nonzero, can output be nonzero? Yes.
- Does a weight of 0.9 always mean an input is important? No; scaling, other weights and network context matter.
- Why use nonlinear activations? Stacked linear layers without nonlinearities collapse to one linear transformation.

## 8. Interview questions
1. What does bias do? Shifts pre-activation independently of input.
2. Why nonlinear activations? They let networks represent nonlinear functions.
3. Parameter vs hyperparameter? Parameters are learned; hyperparameters are configured.
4. How do Transformers use linear layers? Q/K/V projections, output projections and MLPs.
5. How does LoRA relate to weights? It adds a trainable low-rank update to selected frozen matrices.

## Next lesson
Continue with forward propagation and activation functions, then derive how gradients update weights.
