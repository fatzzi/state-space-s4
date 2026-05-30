# S4 Galaxy Classification - Base Code Repository

This repository provides starter code, utilities, and infrastructure for implementing S4-based galaxy morphology classification. It includes data loaders, model interfaces, visualization tools, and a reference S4D implementation.
  
**Requirements:** Python 3.11+, PyTorch 2.0+, CUDA (optional)

## Overview

This base repository contains:
- **Data loaders** for GalaxyMNIST dataset
- **Model scaffolding** with TODOs for implementation
- **Reference S4D layer** (fully implemented)
- **Utility functions** for Hilbert curves and sequence processing
- **Interactive GUI** for model exploration
- **Training infrastructure** with notebook and utilities

## Repository Structure

```
space-state-model/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── main.py                        # Interactive visualization tool
├── train.ipynb                    # Training notebook
│
└── model/                         # Model implementations
    ├── __init__.py
    ├── gclassifier.py             # Galaxy classifier (TODO: forward pass)
    ├── s4d.py                     # S4D reference implementation
    ├── hilbert.py                 # Hilbert curve (TODO: _d2xy method)
    ├── tlts.py                    # TakeLastTimestep (TODO: forward)
    ├── interface.py               # Unified model interface (M3/M4)
    ├── functions.py               # Utility functions
    └── gui.py                     # GUI components
```

## Installation

```bash
cd space-state-model
pip install -r requirements.txt
```

## Model Modules

### Core Components

**`model/gclassifier.py`** - Galaxy classifier architecture
- `GalaxyClassifierS4D` - Main model combining Hilbert scanning, S4 layers, classification head
- TODO: Complete `forward()` method

**`model/s4d.py`** - Diagonal S4 layer
- Fully implemented reference implementation
- Study for S4 architecture patterns, FFT convolution, diagonal parameterization

**`model/hilbert.py`** - Hilbert curve utilities
- `HilbertScan` - Converts 2D images to 1D sequences
- TODO: Complete `_d2xy()` method

**`model/tlts.py`** - Sequence pooling
- `TakeLastTimestep` - Extracts final timestep for classification
- TODO: Implement extraction logic

**`model/functions.py`** - Helper utilities
- Matrix operations, discretization methods

## Training

Interactive training notebook with step-by-step explanations:

```bash
jupyter notebook train.ipynb
```

The notebook includes:
- Data loading and preprocessing
- Model initialization
- Training loop with validation
- Logging and visualization
- TODO markers for required implementations

## Interactive Visualization Tool

Launch the interactive galaxy explorer GUI:

```bash
python main.py --python -m galaxy_s4_model.pth
```

Full usage:

```
usage: main.py [-h] (--python | --riscv) [--model-path MODEL_PATH] [--colored] [--data-dir DATA_DIR]

Interactive Galaxy Classification Visualization Tool

options:
  -h, --help            show this help message and exit
  --python, -p          Use Python model implementation
  --riscv               Use RISC-V model implementation
  --model-path MODEL_PATH, -m MODEL_PATH
                        Path to trained model file (default: galaxy_s4_model.pth)
  --colored, -c         Use colored (RGB) images instead of grayscale (default: grayscale)
  --data-dir DATA_DIR   Root directory for dataset (default: ./data)

Examples:
  main.py --python -m galaxy_model.pth
  main.py -p -m galaxy_model.pth --colored
  main.py --riscv
```

### Controls

- **LEFT Arrow** - Previous sample
- **RIGHT Arrow** - Next sample
- **R** - Random sample
- **Q** - Quit

## Implementation Tasks

Primary TODOs:

1. **`model/gclassifier.py`** - Complete `GalaxyClassifierS4D.forward()`
   - Connect Hilbert scanning, linear projection, S4 blocks, GELU activation, final timestep extraction, classification head
   - Handle tensor shapes: (B, C, 64, 64) → (B, 4)

2. **`model/hilbert.py`** - Implement `_d2xy()`
   - Convert 1D distance along Hilbert curve to 2D (x, y) coordinates
   - Recursive algorithm for arbitrary power-of-two grid sizes

3. **`model/tlts.py`** - Implement `TakeLastTimestep.forward()`
   - Extract final timestep from sequence tensor
   - Shape: (B, L, D) → (B, D)

4. **`train.ipynb`** - Fill TODO sections
   - Training loop implementation
   - Validation/test evaluation
   - Visualization functions

## Fixed Constraints

Do not modify these values (required for multi-milestone compatibility):

- `d_model = 64` - Hidden dimension
- `d_state = 64` - State space dimension
- `image_size = 64` - Image resolution
- `num_classes = 4` - Galaxy morphology classes

## Dependencies

Key packages:
- `torch` - Deep learning framework
- `numpy` - Numerical computing
- `matplotlib` - Visualization
- `pygame` - GUI framework
- `einops` - Tensor operations
- `galaxy_mnist` - Dataset loader
# S4D Galaxy Classifier — RVV Vectorization (Milestone 4)

> Bare-metal RISC-V Vector (RVV) inference engine for the S4D Galaxy Classifier, achieving SIMD parallelization of the dominant O(L²) computational bottlenecks.

---

## Overview

This repository contains the **Milestone 4** implementation of the S4D Galaxy Classifier, transitioning from a scalar RV32IFD baseline (Milestone 3) to a fully vectorized pipeline using the **RISC-V Vector (RVV) extension** (VLEN = 256).

Static instruction count profiling from M3 identified that the two S4D layers consumed approximately **99% of dynamic execution time**, primarily due to O(L²) scalar causal convolution loops. This milestone parallelizes those bottlenecks using dynamic vector length configuration (`vsetvli`), indexed gathers, strided loads, and vector reductions.

---

## Repository Structure

```
.
├── src/
│   ├── fc_softmax.s        # Vectorized FC layer + scalar softmax
│   ├── gelu.s              # GELU activation (scalar)
│   ├── geluV.s             # GELU constant data (no executable instructions)
│   ├── hilbert_vec.s       # Vectorized Hilbert scan (vloxei32.v gather)
│   ├── linear_vec.s        # Vectorized input projection (4096×C → 4096×64)
│   ├── main_vec.s          # Top-level entry point
│   ├── mathV.s             # Scalar transcendental math (expf, cosf, sinf)
│   ├── nnV.s               # Weight-loading and buffer-management utilities
│   ├── s4d_vec.s           # Full S4D recurrence + vectorized causal convolution
│   ├── softmaxV.s          # Softmax (scalar, 4 elements)
│   ├── takelast.s          # Vectorized final timestep extraction
│   └── weights.s           # .float weight data (no executable instructions)
├── compute_mse_hilbert.py  # MSE validation script for Hilbert output
├── extract_idx.py          # Hilbert index extraction utility
├── generate_hilbert_ref.py # Reference Hilbert sequence generator
├── hilbert.s               # Scalar Hilbert scan (reference)
├── hilbert_idx.bin         # Precomputed Hilbert index buffer
├── link.ld                 # Linker script
├── makefile                # Build system
├── test_hilbert_ref.bin    # Reference output for Hilbert validation
├── test_input.bin          # Test input image (binary)
├── weights_to_asm.py       # Weight serialization to .s data
└── whisper_riscv.json      # Whisper ISS configuration
```

---

## Vectorization Strategy

### Vectorized Layers

| Layer | Key Instructions | Strategy |
|---|---|---|
| **Hilbert Scan** | `vloxei32.v`, `vse32.v` | Indexed gather reorders 64×64 spatial pixels into sequence order in a single vector op |
| **Input Projection (UProject)** | `vfmacc.vf`, `vfredusum.vs` | Strip-mined matrix-vector products across channel dimension |
| **FC Layer** | `vle32.v`, `vfmacc.vv`, `vfredusum.vs` | Dot product over 64-element weight rows with tree reduction |
| **S4D Causal Convolution** | `vlse32.v` ×2, `vfmul.vv`, `vfredusum.vs` | Strip-mined j-loop; LMUL=8 strided loads with negative stride for reversed kernel |
| **TakeLastTimestep** | `vle32.v`, `vse32.v` | Direct block copy of final 64-element row |

### Retained as Scalar

- **Softmax** — operates on only 4 elements (one per class); `vsetvli` overhead outweighs benefits
- **S4D Kernel Discretization** — `expf`/`cosf`/`sinf` contain sequential data dependencies between complex recursive power steps that preclude vectorization

### Strip-Mining Idiom

All vectorized loops use dynamic vector length configuration:

```asm
vsetvli a2, t5, e32, m1, ta, ma   # compute vl dynamically
# ... vector body ...
# tail handled implicitly as vl shrinks on final iteration
```

---

## Static Instruction Count

Aggregated across all source modules (excluding data-only files):

| Family | Count | % |
|---|---|---|
| I | ~302 | ~39% |
| F | ~312 | ~40% |
| R | ~51 | ~6.5% |
| V | **40** | **~5%** |
| J | ~34 | ~4.5% |
| S | ~39 | ~5% |
| B | ~22 | ~2.8% |
| U | ~41 | ~5.3% |

> **Note:** The V-type static share (≈5%) understates the dynamic impact. V-type instructions in `s4d_vec.s` and `linear_vec.s` execute inside loops running O(L × H) = O(4096 × 64) times — each replaces a scalar loop body of hundreds of F/R-type instructions.

### Per-Module Summary

| Module | Instructions | V-type % | Notes |
|---|---|---|---|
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

## Building and Running

```bash
# Build
make

# Run with Whisper ISS
whisper --config whisper_riscv.json <binary>
```

> **Known Issue:** The simulator (Whisper) may trigger "illegal instruction" traps during final memory dumps due to `ecall` exit executing into uninitialized `.bss` memory. This is a simulator quirk and does not affect inference correctness.

---

## Key RVV Instructions Used

| Instruction | Usage |
|---|---|
| `vsetvli` | Dynamic vector length configuration (all vectorized loops) |
| `vloxei32.v` | Indexed gather — Hilbert scan pixel reordering |
| `vlse32.v` | Strided load with negative stride — reversed kernel/history in S4D |
| `vfmacc.vf` / `vfmacc.vv` | Fused multiply-accumulate — projection and FC layers |
| `vfmul.vv` | Elementwise multiply — causal convolution |
| `vfredusum.vs` | Ordered floating-point sum reduction — all dot products |
| `vle32.v` / `vse32.v` | Unit-stride load/store — FC weights, timestep extraction |

---

## Team

| Member | Student ID | Tasks |
|---|---|---|
| Nawail Khan | 30603 | S4D layer vectorization, weights, UProject, analysis |
| Fatima Kaleem | 31620 | TakeLastTimestep vectorization, Softmax, debugging |
| Zunaira Fahim | 31649 | Hilbert vectorization, Linear layer |
| Adeen Khan | — | Forward pass, GELU, main logic |

*SMCS, IBA*

---

## References

1. RISC-V International, *The RISC-V Instruction Set Manual, Volume I: Unprivileged ISA*, Version 20191213.
2. RISC-V International, *RISC-V 'V' Vector Extension Specification*, 2021.
3. Milestone 3: RISC-V Assembly Implementation of the S4D Galaxy Classifier (Scalar Baseline).
4. ChipsAlliance, VeeR-ISS (Whisper) Instruction Set Simulator.
5. [Project Google Drive Repository](https://drive.google.com/drive/folders/1znrY4rlyF1fpSjSszVwesioRa5S4q26E?usp=drive_link)

## Support

**Technical Questions:** s.taha.29208@khi.iba.edu.pk

**References:**
- Gu et al. (2022) - "Efficiently Modeling Long Sequences with Structured State Spaces" (ICLR)
- Gu et al. (2022) - "On the Parameterization and Initialization of Diagonal State Space Models" (NeurIPS)
