# 60-Day AI/ML Learning Roadmap

**Target:** Build foundations from zero, then specialize in computer vision, SAM, and mobile inference. Suggested effort: 2–3 hours daily.

## Phase 1 — Mathematics and Python (Days 1–6)
| Day | Topic | Outcome |
|---|---|---|
| 01 | AI, ML, and Deep Learning | Explain the hierarchy and examples |
| 02 | Numbers, vectors, matrices, tensors | Understand shapes and operations |
| 03 | Linear algebra | Dot product, matrix multiplication, norms |
| 04 | Probability and statistics | Distributions, mean, variance |
| 05 | Derivatives and gradients | Understand slope and gradient descent |
| 06 | Python, NumPy, Pandas, Matplotlib | Load, transform, and plot data |

## Phase 2 — Machine Learning (Days 7–12)
| Day | Topic | Outcome |
|---|---|---|
| 07 | Supervised, unsupervised, reinforcement learning | Classify problem types |
| 08 | Datasets, features, labels, train/validation/test | Build safe data splits |
| 09 | Regression and classification | Train baseline models |
| 10 | Overfitting, underfitting, bias, variance | Diagnose generalization |
| 11 | Loss functions and gradient descent | Explain learning |
| 12 | Accuracy, precision, recall, F1, IoU | Choose evaluation metrics |

## Phase 3 — Deep Learning and PyTorch (Days 13–21)
| Day | Topic | Outcome |
|---|---|---|
| 13 | Neurons and perceptrons | Calculate a neuron output |
| 14 | Activations: ReLU, sigmoid, softmax | Compare activations |
| 15 | Neural-network architecture | Design a feed-forward network |
| 16 | Forward propagation | Trace tensors |
| 17 | Backpropagation and chain rule | Explain gradient flow |
| 18 | SGD and Adam | Compare optimizers |
| 19 | Regularization, dropout, batch normalization | Reduce overfitting |
| 20 | PyTorch tensors, autograd, nn.Module | Build a model |
| 21 | Training loop and checkpointing | Train and save a model |

## Phase 4 — Computer Vision (Days 22–27)
| Day | Topic | Outcome |
|---|---|---|
| 22 | Images as tensors: pixels, channels, RGB/BGR | Inspect image data |
| 23 | Preprocessing and augmentation | Resize and normalize |
| 24 | Convolution and CNNs | Explain filters and feature maps |
| 25 | Classification and object detection | Compare vision tasks |
| 26 | Semantic, instance, panoptic segmentation | Distinguish outputs |
| 27 | Masks, bounding boxes, IoU, Dice | Evaluate predictions |

## Phase 5 — Transformers and ViT (Days 28–36)
| Day | Topic | Outcome |
|---|---|---|
| 28 | RNN and LSTM intuition | Understand sequence context |
| 29 | Attention: query, key, value | Explain Q/K/V |
| 30 | Scaled dot-product attention | Calculate a small example |
| 31 | Self-attention and multi-head attention | Explain token interactions |
| 32 | Positional encoding | Represent order |
| 33 | Transformer encoder and decoder | Trace architecture |
| 34 | ViT patches and embeddings | Convert patches to tokens |
| 35 | ViT attention maps | Interpret spatial attention |
| 36 | Transformers in vision and SAM | Connect attention to segmentation |

## Phase 6 — SAM and LoRA (Days 37–45)
| Day | Topic | Outcome |
|---|---|---|
| 37 | Segmentation and SAM overview | Explain purpose and architecture |
| 38 | SAM image encoder | Understand image embeddings |
| 39 | SAM prompt encoder | Understand point, box, mask prompts |
| 40 | SAM mask decoder | Trace image-prompt interaction |
| 41 | SAM inference pipeline | Run inference and inspect logits/masks |
| 42 | Mask post-processing and quality | Threshold logits; calculate IoU/Dice |
| 43 | BCE, Dice, focal losses | Explain segmentation objectives |
| 44 | HQ-SAM, MobileSAM, efficiency trade-offs | Compare variants |
| 45 | Fine-tuning and LoRA | Explain low-rank adaptation |

## Phase 7 — Export and Mobile Deployment (Days 46–54)
| Day | Topic | Outcome |
|---|---|---|
| 46 | PyTorch checkpoints and state_dict | Load and inspect weights |
| 47 | Export and graph capture concepts | Understand deployment graphs |
| 48 | ONNX graph and operators | Export and inspect a model |
| 49 | FP32, FP16, INT8 quantization | Explain trade-offs |
| 50 | Pruning, distillation, operator fusion | Identify optimization methods |
| 51 | CPU, GPU, NPU and runtimes | Understand execution backends |
| 52 | Qualcomm QNN / DLC concepts | Understand conversion and runtime |
| 53 | Android integration: JNI, C++, Java/Kotlin | Design app-to-inference bridge |
| 54 | End-to-end mobile pipeline and profiling | Plan latency and memory |

## Phase 8 — Interview Preparation (Days 55–60)
| Day | Topic | Outcome |
|---|---|---|
| 55 | ML interview revision | Answer core ML questions |
| 56 | Deep learning and PyTorch interview | Explain training and debugging |
| 57 | CNN, segmentation, and metrics | Discuss vision evaluation |
| 58 | Transformers, ViT, and SAM | Explain architecture and attention |
| 59 | Deployment and system design | Design on-device segmentation |
| 60 | Mock interview and project walkthrough | Present project and identify gaps |

## Milestones
- Day 06: Explain tensors and basic Python array operations.
- Day 12: Train a baseline ML model and choose metrics.
- Day 21: Implement a neural network in PyTorch.
- Day 27: Explain CNNs and segmentation metrics.
- Day 36: Explain QKV attention and ViT patches.
- Day 45: Walk through SAM and LoRA.
- Day 54: Explain PyTorch-to-Android deployment.
- Day 60: Deliver a clear 10-minute project walkthrough.

## Daily completion rule
Explain the central idea, run and modify the code, complete exercises before reading solutions, answer interview questions aloud, and record confusing concepts. Repeat a day if needed; do not rush just to finish the calendar.
