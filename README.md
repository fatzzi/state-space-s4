# S4D Galaxy Classifier

A Structured State Space (S4D) model for galaxy morphology classification, implemented across four milestones: PyTorch prototype → bare-metal C11 → RISC-V RV32IFD assembly → RVV-vectorized assembly.

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Exporting Weights](#exporting-weights)
- [Milestone 1 — PyTorch Implementation](#milestone-1--pytorch-implementation)
- [Milestone 2 — C11 Implementation](#milestone-2--c11-implementation)
- [Milestone 3 — RISC-V Assembly](#milestone-3--risc-v-assembly)
- [Milestone 4 — RVV Vectorization](#milestone-4--rvv-vectorization)
- [References](#references)

---

## Repository Structure

```
space-state-model/
├── README.md
├── requirements.txt
├── main.py                        # Interactive visualization tool
├── train.ipynb                    # Training notebook
│
└── model/
    ├── __init__.py
    ├── gclassifier.py             # Galaxy classifier (TODO: forward pass)
    ├── s4d.py                     # S4D reference implementation
    ├── hilbert.py                 # Hilbert curve (TODO: _d2xy method)
    ├── tlts.py                    # TakeLastTimestep (TODO: forward)
    ├── interface.py               # Unified model interface (M3/M4)
    ├── functions.py               # Utility functions
    └── gui.py                     # GUI components
```

---

## Installation

**Requirements:** Python 3.11+, PyTorch 2.0+, CUDA (optional)

```bash
cd space-state-model
pip install -r requirements.txt
```

---

## Exporting Weights

Before running the C, assembly, or RVV implementations, you must export the trained PyTorch weights to binary format. Run the following after training:

```python
import torch
import numpy as np

model = torch.load("galaxy_s4_model.pth", map_location="cpu")
model.eval()

with open("weights.bin", "wb") as f:
    for name, param in model.state_dict().items():
        arr = param.detach().numpy().astype(np.float32)
        f.write(arr.tobytes())
```

Place the resulting `weights.bin` in the appropriate milestone directory (`m2/`, `m3/`, or `m4/`) before building.

---

## Interactive Visualization Tool

Launch the interactive galaxy explorer GUI:

```bash
python main.py --python --model-path galaxy_s4_model.pth
```

Full usage:

```
usage: main.py [-h] (--python | --riscv) [--model-path MODEL_PATH] [--colored] [--data-dir DATA_DIR]

Interactive Galaxy Classification Visualization Tool

options:
  -h, --help                        show this help message and exit
  --python, -p                      Use Python model implementation
  --riscv                           Use RISC-V model implementation
  --model-path MODEL_PATH, -m MODEL_PATH
                                    Path to trained model file (default: galaxy_s4_model.pth)
  --colored, -c                     Use colored (RGB) images instead of grayscale
  --data-dir DATA_DIR               Root directory for dataset (default: ./data)

Examples:
  main.py --python --model-path galaxy_model.pth
  main.py -p --model-path galaxy_model.pth --colored
  main.py --riscv
```

### Controls

| Key | Action |
|-----|--------|
| LEFT Arrow | Previous sample |
| RIGHT Arrow | Next sample |
| R | Random sample |
| Q | Quit |

---

---

# Milestone 1 — PyTorch Implementation

## Overview

Milestone 1 establishes the theoretical foundation and PyTorch implementation of the S4D galaxy morphology classifier.

**Result:** 67.30% test accuracy on GalaxyMNIST, exceeding the required baseline threshold.

---

## Theoretical Background

### Continuous-Time State-Space Dynamics

The S4 framework models memory as a linear dynamical system:

```
x'(t) = A·x(t) + B·u(t)
```

where `x(t)` is the hidden state, `u(t)` is the input, `A` defines system dynamics, and `B` controls input influence.

### HiPPO Initialization

The state matrix `A` is initialized using High-order Polynomial Projection Operators (HiPPO), which allow the hidden state to preserve information from distant timesteps without the memory degradation seen in standard RNNs.

### Zero-Order Hold (ZOH) Discretization

The continuous-time system is discretized using Zero-Order Hold (ZOH), which provides exact state evolution under piecewise-constant inputs and preserves the underlying continuous-time dynamics.

### Convolutional Reformulation

Although state-space models are naturally recurrent, they can be reformulated as a causal convolution:

```
y = u * K
```

where `K` is the learned convolution kernel. This enables parallel sequence processing, significantly improving efficiency over recurrent implementations.

### S4D: Diagonal Simplification

S4D constrains the transition matrix `A` to be strictly diagonal. This reduces parameter count by approximately 50% and lowers computational overhead while preserving most of the modeling capability of full S4.

---

## Model Architecture

```
Input Image (B, C, 64, 64)
        ↓
   Hilbert Scan          — 2D → 1D sequence preserving spatial locality
        ↓
 Input Projection        — scalar → d_model=64 feature space
        ↓
  S4D Layer 1            — long-range sequence modeling
        ↓
GELU Activation
        ↓
  S4D Layer 2
        ↓
GELU Activation
        ↓
TakeLastTimestep         — (B, L, D) → (B, D)
        ↓
 Linear Head             — (B, 64) → (B, 4)
        ↓
  Prediction
```

**Fixed constraints** — do not modify (required for multi-milestone compatibility):

| Parameter | Value |
|-----------|-------|
| `d_model` | 64 |
| `d_state` | 64 |
| `image_size` | 64 |
| `num_classes` | 4 |

---

## Training

```bash
jupyter notebook train.ipynb
```

### Hyperparameters

| Hyperparameter | Value |
|----------------|-------|
| State Dimension | 64 |
| Optimizer | Adam |
| Learning Rate | 1e-3 |
| Loss Function | Cross-Entropy |
| Training Epochs | 60 |

---

## Implementation TODOs

1. **`model/gclassifier.py`** — Complete `GalaxyClassifierS4D.forward()`
   - Connect: Hilbert scan → linear projection → S4D blocks → GELU → TakeLastTimestep → classification head
   - Tensor shape: `(B, C, 64, 64)` → `(B, 4)`

2. **`model/hilbert.py`** — Implement `_d2xy()`
   - Convert 1D Hilbert distance to 2D `(x, y)` coordinates
   - Recursive algorithm for arbitrary power-of-two grid sizes

3. **`model/tlts.py`** — Implement `TakeLastTimestep.forward()`
   - Extract final timestep: `(B, L, D)` → `(B, D)`

4. **`train.ipynb`** — Fill TODO sections
   - Training loop, validation/test evaluation, visualization

---

## Results

### Accuracy

**67.30%** on the GalaxyMNIST test set.

### Convergence

- Training loss decreased from ~1.7 to below 0.6 over 60 epochs.
- Validation accuracy stabilized around 70% by epoch 30.
- No instability or divergence observed.

### Error Analysis

Most misclassifications occurred between visually similar morphologies:
- Smooth Cigar ↔ Edge-on Disk
- Other closely related categories

The Hilbert curve effectively preserves local spatial structure but does not fully capture 2D orientation or global spatial relationships, which likely contributes to these confusions.

---

---

# Milestone 2 — C11 Implementation

## Overview

Milestone 2 re-implements the inference engine in bare-metal C11, bridging the PyTorch prototype and the RISC-V assembly deployment.

**Result:** 100% agreement with the PyTorch reference on the full 2,000-image GalaxyMNIST test split. Perfectly diagonal confusion matrix.

---

## Repository Structure

```
m2/
├── Makefile
├── main.c                  # CLI entry point (accepts image path as argv[1])
├── main2.c                 # Personal testing main
├── benchmark.c             # Per-layer timing harness
├── nn.h                    # Shared constants, externs, and prototypes
├── forward.c               # End-to-end forward inference pipeline
├── fc_softmax.c            # Fully connected + softmax layer
├── gelu.c                  # GELU activation
├── hilbert.c               # Hilbert scan
├── s4d.c                   # S4D layer
├── takelast.c              # Final timestep extraction
├── uproject.c              # Input projection layer
├── weights.bin             # Model weights (binary, see Exporting Weights)
├── test_input.bin
├── test_image.bin
├── test_logits_ref.bin
├── test_probs_ref.bin
├── test_gelu1_ref.bin
├── test_hilbert_ref.bin
├── test_s4d1_ref.bin
├── test_s4d2_ref.bin
├── test_takelast_ref.bin
└── test_uproject_ref.bin
```

---

## Design Decisions

### Static Memory Allocation

All intermediate buffers are declared `static`, placing them in the BSS segment at program start. Local variables of this size would exceed the typical 8 MB stack limit on embedded targets. Static allocation ensures predictable memory usage and direct compatibility with the Milestone 3 assembly layout.

### Row-Major Layout

2D tensors of shape `(L, D)` are stored as 1D arrays with indexing:

```c
index = t * D + h;
```

This matches PyTorch's default contiguous tensor layout.

### Compile-Time Constants

All model dimensions are defined as preprocessor macros in `nn.h`, eliminating magic numbers and ensuring consistency across all translation units.

---

## Numerical Validation

Each of the nine inference stages was validated against binary reference tensors exported from the trained PyTorch model:

1. Hilbert Scan
2. UProject
3. S4D Layer 1
4. GELU Layer 1
5. S4D Layer 2
6. GELU Layer 2
7. TakeLast
8. Fully Connected Layer
9. Softmax

All stages met their required MSE and MAE thresholds.

> **Note on GELU precision:** `gelu_inplace()` computes intermediate values in `double` before casting back to `float`, replicating PyTorch's activation precision and minimizing accumulated rounding error.

---

## Performance

### Execution Time (unoptimized, `-O0`)

```
7765 ms per forward pass
```

### Runtime Distribution

| Layer | Share |
|-------|-------|
| S4D Layer 1 | ~49.8% |
| S4D Layer 2 | ~49.8% |
| All other layers | ~0.4% |

The S4D layers dominate due to O(L²) causal convolution (~537 million multiply-add operations per pass).

### Memory Footprint

| Component | Size |
|-----------|------|
| Learned parameters (21,124) | 82.5 KB |
| Activation buffers (×4) | ~4 MB |
| **Total** | **~4.1 MB** |

This fits within the 8–64 MB DRAM of common mid-range RISC-V SoCs.

---

---

# Milestone 3 — RISC-V Assembly



## Overview

Milestone 3 translates the C11 inference engine into a fully bare-metal RV32IFD assembly implementation — no OS, no C runtime, no dynamic allocation, no standard library dependencies.

> **Validation note:** Individual layers were verified against C reference outputs and the forward pipeline executes successfully in simulation. However, automated end-to-end numerical collection could not be completed due to illegal instruction traps occurring after program termination in the Whisper simulator. Comprehensive numerical validation remains future work.

---

## Repository Structure

```
m3/
├── math.s              # Custom expf, tanhf, sinf, cosf
├── hilbert.s           # Hilbert scan
├── hilbert_idx.s       # Precomputed Hilbert index table
├── linearlayer.s       # Input projection
├── s4d.s               # S4D layer
├── gelu.s              # GELU activation
├── ttl.s               # TakeLastTimestep
├── softmax.s           # Numerically stable softmax
├── forward.s           # End-to-end forward pass
├── main.s              # Program entry point and memory allocation
├── weights.s           # Runtime weight loading
├── weights_8arrays.s   # Embedded model weights
└── build.sh            # Build and simulation script
```

---

## Custom Math Library

`libm` is unavailable in bare-metal environments. All transcendental functions are implemented from scratch in `math.s`.

**`my_expf`** — Range reduction + degree-6 minimax polynomial + IEEE-754 exponent bit manipulation using the identity `e^x = 2^n · e^r`.

**`my_tanhf`** — Computed as `(e^(2x) - 1) / (e^(2x) + 1)`, reusing `my_expf`.

**`sinf` / `cosf`** — Argument range reduction + minimax polynomial + Horner evaluation + `fmadd.s`. Required for S4D eigenvalue discretization.

These functions are designed for inference workloads and are not a general-purpose math library replacement.

---

## S4D Layer

The S4D layer performs four steps per feature dimension:

**1. Discretization**

```
A_bar_n = exp(lambda_n * delta_t)
```

**2. C-bar computation** — Complex arithmetic from the discretized system.

**3. Kernel generation**

```
K[t] = sum_n  2 * Re(C_bar_n * A_bar_n^t)
```

**4. Causal convolution**

```
y[t,h] = D[h]*u[t,h] + sum_{j=0}^{t} K[t-j]*u[j,h]
```

This O(L²) convolution dominates runtime.

---

## Register Allocation

The implementation strictly follows the RISC-V calling convention.

| Register class | Usage |
|----------------|-------|
| `a0–a7` | Arguments and return values |
| `t0–t6` | Temporaries |
| `s0–s11` | Persistent loop counters and pointers |
| `fa0–fa7` | FP arguments and return values |
| `ft0–ft11` | FP temporaries |
| `fs0–fs11` | Long-lived accumulators and state variables |

---

## Runtime Distribution

| Layer | Approximate Share |
|-------|-------------------|
| S4D Layer 1 | ~49% |
| S4D Layer 2 | ~49% |
| Input Projection | ~0.5% |
| GELU ×2 | ~0.6% |
| FC + Softmax | ~0.1% |
| Hilbert Scan | <0.1% |

For L=4096, H=16, each S4D layer performs ~134 million multiply-accumulate operations.

---

## Known Limitations

- **Scalar only** — RVV not used in this milestone.
- **No filesystem access** — Input provided via test harness binary files, not loaded from disk.
- **Incomplete end-to-end numerical validation** — See overview note above.

---

---

# Milestone 4 — RVV Vectorization

**Authors:** Fatima Kaleem, Zunaira Fahim, Nawail Khan, Adeen Khan
**Institution:** SMCS, IBA

## Overview

Milestone 4 vectorizes the dominant O(L²) bottlenecks using the RISC-V Vector (RVV) extension.

**Hardware requirement:** VLEN = 256

Static profiling from M3 confirmed the two S4D layers account for ~99% of execution time. This milestone parallelizes those layers — and several others — using dynamic vector length configuration (`vsetvli`), indexed gathers, strided loads, and vector reductions.

---

## Repository Structure

```
m4/
├── src/
│   ├── fc_softmax.s        # Vectorized FC layer + scalar softmax
│   ├── gelu.s              # GELU activation (scalar)
│   ├── geluV.s             # GELU constant data
│   ├── hilbert_vec.s       # Vectorized Hilbert scan
│   ├── linear_vec.s        # Vectorized input projection
│   ├── main_vec.s          # Top-level entry point
│   ├── mathV.s             # Scalar transcendental math (expf, cosf, sinf)
│   ├── nnV.s               # Weight-loading and buffer utilities
│   ├── s4d_vec.s           # S4D recurrence + vectorized causal convolution
│   ├── takelast.s          # Vectorized final timestep extraction
│   └── weights.s           # Weight data
├── data/
│   ├── hilbert_idx.s       # Precomputed Hilbert index table (embedded)
│   └── img_data.s          # Embedded image data
├── veer/
│   ├── link.ld             # Linker script
│   └── whisper_riscv.json  # Whisper ISS configuration
├── build.sh                # Build and simulation script
├── compute_mse_hilbert.py  # MSE validation for Hilbert output
├── extract_idx.py          # Hilbert index extraction utility
├── generate_hilbert_ref.py # Reference Hilbert sequence generator
├── hilbert_idx.bin         # Precomputed Hilbert index buffer
├── makefile                # Build system
├── test_hilbert_ref.bin    # Reference output for Hilbert validation
├── test_input.bin          # Test input image (binary)
└── weights_to_asm.py       # Weight serialization to .s data
```

---

## Build Setup

Before building, you must update the paths in `makefile` to match your local system. The following variables need to point to your local RISC-V toolchain and Whisper simulator installation:

```makefile
# Toolchain — update to your RISC-V toolchain prefix
CC = $(RISCV_PREFIX)gcc
OBJDUMP = $(RISCV_PREFIX)objdump

# Architecture: RV32IMFV (Integer, Multiply, Float, Vector)
ARCH_FLAGS = -march=rv32imfv -mabi=ilp32f

# Linker settings
LDSCRIPT = veer/link.ld
LDFLAGS = -T $(LDSCRIPT) -nostdlib -static

# Simulator configuration — update WHISPER to your local Whisper binary path
WHISPER = /home/zonex/VeeR-ISS/build-Linux/whisper
WHISPER_FLAGS = veer/whisper_riscv.json --isa rv32imfv --tohost 0xd0580000 --conf $(WHISPER_FLAGS)

# Source files
SRCS = src/main_vec.s \
       src/hilbert_vec.s \
       src/mathV.s \
       src/gelu.s \
       src/geluV.s \
       src/fc_softmax.s \
       src/takelast.s \
       src/s4d_vec.s \
       src/weights.s \
       src/nnV.s \
       data/hilbert_idx.s \
       data/img_data.s

# Output
BUILD_DIR = build
TARGET = $(BUILD_DIR)/s4_vec.elf
```

The key path to update is `WHISPER` — set it to wherever Whisper ISS is installed on your machine.

```bash
# Build
make

# Build and run in simulator
make run
```

---

## Vectorization Strategy

### Vectorized Layers

| Layer | Key Instructions | Strategy |
|-------|-----------------|----------|
| Hilbert Scan | `vloxei32.v`, `vse32.v`, `vsll.vi`, `vle32.v` | Indexed gather reorders pixels into sequence order; shift and load ops for index computation |
| Input Projection | `vfmacc.vf`, `vfredusum.vs` | Strip-mined matrix-vector products across channel dimension |
| FC Layer | `vle32.v`, `vfmacc.vv`, `vfredusum.vs` | Dot product over 64-element weight rows with tree reduction |
| S4D Causal Convolution | `vlse32.v` ×2, `vfmul.vv`, `vfredusum.vs` | Strip-mined j-loop; LMUL=8 strided loads with negative stride for reversed kernel |
| TakeLastTimestep | `vle32.v`, `vse32.v` | Direct block copy of final 64-element row |

### Retained as Scalar

- **Softmax** — operates on only 4 elements; `vsetvli` overhead outweighs any benefit.
- **S4D kernel discretization** — `expf`/`cosf`/`sinf` contain sequential data dependencies in the complex recursive power steps that preclude vectorization.

### Strip-Mining Idiom

All vectorized loops use dynamic vector length:

```asm
vsetvli a2, t5, e32, m1, ta, ma   # compute vl dynamically
# ... vector body ...
# tail handled implicitly as vl shrinks on final iteration
```

---

## RVV Instructions Reference

| Instruction | Usage |
|-------------|-------|
| `vsetvli` | Dynamic vector length configuration |
| `vloxei32.v` | Indexed gather — Hilbert pixel reordering |
| `vsll.vi` | Vector shift left by immediate — Hilbert index computation |
| `vlse32.v` | Strided load with negative stride — reversed kernel in S4D |
| `vfmacc.vf` / `vfmacc.vv` | Fused multiply-accumulate — projection and FC |
| `vfmul.vv` | Elementwise multiply — causal convolution |
| `vfredusum.vs` | Ordered FP sum reduction — all dot products |
| `vle32.v` / `vse32.v` | Unit-stride load/store |

---

## Static Instruction Profile

| Family | Count | % |
|--------|-------|---|
| F (float) | ~312 | ~40% |
| I (integer) | ~302 | ~39% |
| R | ~51 | ~6.5% |
| V (vector) | ~40 | ~5% |
| U | ~41 | ~5.3% |
| J (jump) | ~34 | ~4.5% |
| S (store) | ~39 | ~5% |
| B (branch) | ~22 | ~2.8% |

> The ~5% static V-type share understates the dynamic impact. V-type instructions in `s4d_vec.s` and `linear_vec.s` execute inside O(L × H) = O(4096 × 64) loops, each replacing a scalar body of hundreds of F/R-type instructions.

### Per-Module Breakdown

| Module | Instructions | V-type % | Notes |
|--------|-------------|----------|-------|
| `s4d_vec.s` | 223 | 4.0% | Largest module; 9 V-type in O(L²) hotspot |
| `mathV.s` | 215 | 0% | Transcendental math; 67.9% F-type |
| `linear_vec.s` | 93 | 17.2% | Highest V-type density |
| `fc_softmax.s` | 115 | ~7% | Vectorized dot product + scalar softmax |
| `nnV.s` | 81 | 0% | Address materialization; 25.9% U-type |
| `forward.s` | 32 | 0% | Pipeline orchestration only |
| `hilbert_vec.s` | 22 | 18.2% | 4 V-type replace full scalar inner loop |
| `takelast.s` | 24 | 12.5% | Block copy replacing 64-iteration scalar loop |
| `main_vec.s` | 17 | 0% | Entry point driver |

---
## Contributors
 
| Name | Student ID |
|------|-----------|
| Fatima Kaleem | 31620 |
| Zunaira Fahim | 31649 |
| Nawail Khan | 30603 |
| Adeen Khan | 31557 |
 
---

## References

1. Gu et al. (2022) — "Efficiently Modeling Long Sequences with Structured State Spaces" (ICLR)
2. Gu et al. (2022) — "On the Parameterization and Initialization of Diagonal State Space Models" (NeurIPS)
3. RISC-V International — *The RISC-V Instruction Set Manual, Volume I: Unprivileged ISA*, Version 20191213
4. RISC-V International — *RISC-V 'V' Vector Extension Specification*, 2021
5. ChipsAlliance — VeeR-ISS (Whisper) Instruction Set Simulator


---

**Technical questions:** s.taha.29208@khi.iba.edu.pk
