# Code-First Playbook — Learn to Build, Not Just Read

This guide is for a learner who wants to become capable of writing code independently, starting with simple Python and progressing to neural networks, segmentation and mobile inference. Read the daily lesson first, then use this page as your coding routine.

## 1. The most important rule: type, predict, run, explain

Do not only read code. For every example:
1. Type it yourself instead of copying it blindly.
2. Before running it, predict the output.
3. Run it and compare your prediction.
4. Change one thing and predict again.
5. Introduce one deliberate mistake and read the error.
6. Explain the code aloud in simple words.
7. Close the reference and rebuild the code from memory.

You learn programming when you can recreate and modify a solution, not when the code looks familiar on the screen.

## 2. The five-step problem-solving method

### Step 1 — Explain the task in one sentence
Example: “Given a list of pixel values, return the average brightness.” If you cannot explain the task simply, do not start coding yet.

### Step 2 — Identify input and output
Input: a list such as `[10, 20, 30]`. Output: one number, `20`. Write down types and shapes. For an image model, the input may be a float tensor with shape `(1,3,224,224)` and the output may be mask logits.

### Step 3 — Solve a tiny example by hand
For `[10,20,30]`, the average is `(10+20+30)/3=20`. This tells you what the code should do.

### Step 4 — Write the smallest working version
Use a simple loop or function first. Do not introduce classes, decorators, complex libraries or optimization before the basic logic works.

### Step 5 — Test normal, edge and invalid cases
Normal: `[10,20,30]`. Edge: one value `[10]`. Empty: `[]`. Invalid: values of the wrong type. A robust function should either handle a case intentionally or produce a clear error.

## 3. Python concepts to master, in this order

1. Values and types: integers, floats, strings and booleans.
2. Variables and expressions: store values and calculate with them.
3. Conditions: `if`, `elif`, `else`.
4. Loops: `for` and `while`.
5. Collections: lists, tuples, dictionaries and sets.
6. Functions: arguments, return values, default arguments and errors.
7. Modules and imports: use code written in another file or library.
8. Files: read CSV/JSON/text, work with paths and handle missing files.
9. Exceptions: use `try/except` for expected failures; do not hide every error.
10. Classes: group state and behavior when that structure is useful; do not use classes just to look advanced.

## 4. Set up a small practice project

Use Python 3 and a virtual environment. A typical setup is:

    python -m venv .venv

Activate it using the command for your operating system, then install the libraries needed for the current lesson:

    python -m pip install numpy pandas matplotlib scikit-learn torch torchvision

The PyTorch installation command may need to be selected for your operating system and accelerator from the official PyTorch installation selector. Do not assume a CUDA build will work on every computer.

Use a structure like this:

    ai_ml_practice/
        day_01_rules.py
        day_02_arrays.py
        day_03_linear_algebra.py
        day_04_statistics.py
        day_05_gradient_descent.py
        data/
        outputs/
        README.md

Keep one small script per lesson. It makes it easier to run, compare and debug.

## 5. How to read an error message

Read the last line first: it usually tells you the error type and message. Then read the traceback from bottom upward to find the line in your own code that caused the failure. Common examples:
- `NameError`: you used a name that was not defined or is misspelled.
- `TypeError`: an operation received an incompatible type.
- `ValueError`: the type may be correct, but the value is not acceptable.
- `IndexError`: you asked for an item outside a list/array's valid range.
- `KeyError`: a dictionary/DataFrame column key does not exist.
- Shape mismatch: array or tensor dimensions do not satisfy the operation's requirements.

Do not randomly change code until the error disappears. State what you expected, what actually happened and which line first violated that expectation.

## 6. The tensor-debugging checklist

Whenever you work with NumPy or PyTorch, inspect:

    print(x.shape)
    print(x.dtype)
    print(x.device)  # PyTorch tensors
    print(x.min(), x.max())

Then write down what each axis represents. For example, `(B,C,H,W)` means batch, channels, height and width. A tensor with the correct number of elements but the wrong axis order is still wrong.

## 7. How each daily coding lesson should progress

- Level 1 — Read and understand a 3–10 line program.
- Level 2 — Fill in missing lines in a partially completed function.
- Level 3 — Rebuild the same function without looking.
- Level 4 — Add input validation and edge-case handling.
- Level 5 — Extend the function to batches or larger inputs.
- Level 6 — Replace manual loops with NumPy/PyTorch operations and compare results.
- Level 7 — Connect the function to an ML component or mini-project.

You should not jump from Level 1 to Level 7 in one sitting. Move ahead when you can explain and modify the current level.

## 8. How to use AI assistance without becoming dependent

First attempt the problem yourself for at least 15–20 minutes. When stuck, ask for an explanation of the error or a hint rather than immediately requesting the full solution. After seeing a solution, close it and write your own version. Ask for a code review that checks correctness, readability, edge cases and complexity.

## 9. Weekly self-assessment

At the end of each week, choose one previous exercise at random. Rebuild it without notes. Add one new requirement that was not in the original task. Explain your implementation and test it with at least three inputs. If you cannot do this, revisit the foundations; do not measure progress by how many pages you have read.

## 10. What independent coding ability looks like by the end

You should be able to:
- write Python functions and tests without copying;
- inspect and transform tabular, image and tensor data;
- implement core ML math in NumPy;
- build and train a small neural network in PyTorch;
- inspect tensor shapes through attention and ViT blocks;
- understand and modify a segmentation inference pipeline;
- export and validate a model with a known input/output contract;
- debug data, model and runtime issues systematically.

The final goal is not memorizing APIs. It is understanding the data flow, the math and the code well enough to build a solution when the exact example is unfamiliar.
