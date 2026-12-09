# AI/ML 60-Day Mastery — From Zero to Interview Ready

A hands-on learning path through Machine Learning, Deep Learning, Computer Vision, Transformers, Segment Anything Model (SAM), and on-device inference.

**Goal:** Build foundations, implement practical models, understand the SAM image-segmentation pipeline, and prepare to discuss AI/ML systems in engineering interviews.

## How to use this repository
1. Follow [Learning Roadmap](Learning-Roadmap.md).
2. Study one day at a time: understand concepts, run code, complete exercises, and answer interview questions aloud.
3. Keep implementations in the relevant Day folder.
4. Revisit [Revision Notes](Revision-Notes.md) after each phase.

## Daily routine (2–3 hours)
| Activity | Time |
|---|---:|
| Concept learning | 45 min |
| Coding / implementation | 60 min |
| Interview practice | 30 min |
| Revision | 15–30 min |

## Course depth and study-progress tracking

The detailed chapter format is being built in-place (not just a topic outline). Each expanded chapter includes conceptual explanations, worked examples, tensor/shape reasoning where relevant, runnable code, SAM/mobile connections, exercises and interview questions. Previously studied topics are marked inside their relevant day so they can be revised and extended rather than restarted.

**Expanded in the current rebuild:** Days 01–06, 13, and 29–37. Prior study markers are included for embeddings, Q/K/V, attention, Transformer blocks, GPT decoder/LLM training, ViT patch embeddings/attention maps and SAM architecture. Other day folders still need the same depth; do not treat the repository as fully detailed yet.

## Curriculum
- Days 01–06: Mathematics and Python
- Days 07–12: Machine Learning fundamentals
- Days 13–21: Deep Learning and PyTorch
- Days 22–27: Computer Vision
- Days 28–36: Transformers and Vision Transformers
- Days 37–45: SAM, segmentation losses, and LoRA
- Days 46–54: Model export and mobile deployment
- Days 55–60: Interview preparation

## Practical capstone project

**Start here:** [Project 01 — Build an Image Segmentation System From Zero](projects/01-image-segmentation-lab/README.md)

This is a runnable, step-by-step project. It generates image/mask pairs, builds a small U-Net model, trains it with PyTorch, evaluates IoU/Dice, visualizes predictions, and optionally exports ONNX. It teaches the full image-to-mask learning loop before connecting the concepts to SAM and Android/C++ inference. The project also includes a [model contract](projects/01-image-segmentation-lab/model_contract.md), code, and tests.

Use the [Code-First Playbook](CODE-FIRST-PLAYBOOK.md) alongside the daily lessons. The rule is: type the code, predict the output, run it, change it, debug it, then rebuild it without looking.

The production-style path you will study later is `Image → preprocessing → image encoder → image embeddings → prompt encoder → mask decoder → post-processing → mobile app`. The deployment phase connects PyTorch models to ONNX and Android inference, including C++ integration concepts.

## Progress tracker
- [ ] Days 01–06: Foundations
- [ ] Days 07–12: ML
- [ ] Days 13–21: Deep learning
- [ ] Days 22–27: Computer vision
- [ ] Days 28–36: Transformers / ViT
- [ ] Days 37–45: SAM / LoRA
- [ ] Days 46–54: Deployment
- [ ] Days 55–60: Interviews

Each daily lesson will include beginner-friendly explanations, worked examples, equations, diagrams, runnable code, exercises, interview Q&A, and a self-check.


## All 60 daily lessons

- [Day 01](Day-01/Notes.md)
- [Day 02](Day-02/Notes.md)
- [Day 03](Day-03/Notes.md)
- [Day 04](Day-04/Notes.md)
- [Day 05](Day-05/Notes.md)
- [Day 06](Day-06/Notes.md)
- [Day 07](Day-07/Notes.md)
- [Day 08](Day-08/Notes.md)
- [Day 09](Day-09/Notes.md)
- [Day 10](Day-10/Notes.md)
- [Day 11](Day-11/Notes.md)
- [Day 12](Day-12/Notes.md)
- [Day 13](Day-13/Notes.md)
- [Day 14](Day-14/Notes.md)
- [Day 15](Day-15/Notes.md)
- [Day 16](Day-16/Notes.md)
- [Day 17](Day-17/Notes.md)
- [Day 18](Day-18/Notes.md)
- [Day 19](Day-19/Notes.md)
- [Day 20](Day-20/Notes.md)
- [Day 21](Day-21/Notes.md)
- [Day 22](Day-22/Notes.md)
- [Day 23](Day-23/Notes.md)
- [Day 24](Day-24/Notes.md)
- [Day 25](Day-25/Notes.md)
- [Day 26](Day-26/Notes.md)
- [Day 27](Day-27/Notes.md)
- [Day 28](Day-28/Notes.md)
- [Day 29](Day-29/Notes.md)
- [Day 30](Day-30/Notes.md)
- [Day 31](Day-31/Notes.md)
- [Day 32](Day-32/Notes.md)
- [Day 33](Day-33/Notes.md)
- [Day 34](Day-34/Notes.md)
- [Day 35](Day-35/Notes.md)
- [Day 36](Day-36/Notes.md)
- [Day 37](Day-37/Notes.md)
- [Day 38](Day-38/Notes.md)
- [Day 39](Day-39/Notes.md)
- [Day 40](Day-40/Notes.md)
- [Day 41](Day-41/Notes.md)
- [Day 42](Day-42/Notes.md)
- [Day 43](Day-43/Notes.md)
- [Day 44](Day-44/Notes.md)
- [Day 45](Day-45/Notes.md)
- [Day 46](Day-46/Notes.md)
- [Day 47](Day-47/Notes.md)
- [Day 48](Day-48/Notes.md)
- [Day 49](Day-49/Notes.md)
- [Day 50](Day-50/Notes.md)
- [Day 51](Day-51/Notes.md)
- [Day 52](Day-52/Notes.md)
- [Day 53](Day-53/Notes.md)
- [Day 54](Day-54/Notes.md)
- [Day 55](Day-55/Notes.md)
- [Day 56](Day-56/Notes.md)
- [Day 57](Day-57/Notes.md)
- [Day 58](Day-58/Notes.md)
- [Day 59](Day-59/Notes.md)
- [Day 60](Day-60/Notes.md)


## Additional interview track: System Design (60 days)

A separate, detailed programme covering system design foundations, distributed systems, databases, reliability, low-level design, 12+ canonical design problems, ML inference and RAG architecture.

**Start here:** [System Design — 60-Day Interview Mastery](SYSTEM-DESIGN-60-DAYS/README.md)

Includes a detailed [Day 01 lesson](SYSTEM-DESIGN-60-DAYS/Day-01/Notes.md), [interview framework](SYSTEM-DESIGN-60-DAYS/INTERVIEW-FRAMEWORK.md), [core concepts reference](SYSTEM-DESIGN-60-DAYS/CORE-CONCEPTS.md), [case study catalogue](SYSTEM-DESIGN-60-DAYS/CASE-STUDIES.md), and [curated references](SYSTEM-DESIGN-60-DAYS/REFERENCES.md).
