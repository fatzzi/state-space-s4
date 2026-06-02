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
# Milestone 1: Understanding and Implementing Structured State Space Models

---

##  Project Overview

This milestone establishes the theoretical foundation and PyTorch implementation of our **Structured State Space (S4D) Galaxy Morphology Classifier**.

Structured State Space Models (S4) provide an efficient alternative to traditional recurrent and attention-based architectures for modeling long-range dependencies in sequential data. The objective of this phase was to develop a strong understanding of:

* Continuous-time state-space dynamics
* Discretization of dynamical systems
* HiPPO spectral initialization
* Efficient sequence modeling through convolutional representations

The resulting implementation serves as the reference model for subsequent deployment and optimization milestones.

---

##  Theoretical Foundations

### Continuous-Time Dynamics

The S4 framework models memory as a latent dynamical system governed by the linear ordinary differential equation:

[
\dot{x}(t) = Ax(t) + Bu(t)
]

where:

* (x(t)) is the hidden state,
* (u(t)) is the input signal,
* (A) defines the system dynamics,
* (B) controls how inputs influence the hidden state.

This formulation enables principled modeling of long-range temporal dependencies.

---

### HiPPO Initialization

To maintain stable long-term memory, the state transition matrix (A) is initialized using **High-order Polynomial Projection Operators (HiPPO)**.

HiPPO initialization allows the hidden state to efficiently preserve information from distant timesteps while avoiding the memory degradation commonly observed in recurrent neural networks.

---

### Zero-Order Hold (ZOH) Discretization

Because neural networks operate on discrete sequences, the continuous-time system must be discretized.

We employ **Zero-Order Hold (ZOH)** discretization, which provides exact state evolution under piecewise-constant inputs and preserves the underlying continuous-time dynamics.

---

### Recurrent and Convolutional Perspectives

Although state-space models are naturally recurrent, they can be mathematically transformed into a causal convolution:

[
y = u * K
]

where (K) is the learned convolution kernel.

This reformulation enables parallel sequence processing, significantly improving computational efficiency compared to traditional recurrent implementations.

---

### S4D: Diagonal State Space Models

The S4D variant constrains the transition matrix (A) to be strictly diagonal.

This simplification:

* Reduces parameter count by approximately 50%
* Lowers computational overhead
* Preserves much of the modeling capability of full S4 architectures

As a result, S4D offers an attractive balance between efficiency and performance.

---

##  Model Architecture

The galaxy classifier processes images through the following pipeline:

### 1. Hilbert Scan

Input images are transformed from a two-dimensional representation into a one-dimensional sequence using a Hilbert space-filling curve.

Compared to standard row-major flattening, Hilbert ordering better preserves spatial locality between neighboring pixels.

---

### 2. Input Projection

A linear projection layer maps the scalar input sequence into a higher-dimensional feature space suitable for state-space processing.

---

### 3. Stacked S4D Layers

Two sequential S4D layers model long-range dependencies across the image sequence.

These layers form the core computational component of the network.

---

### 4. GELU Activations

Gaussian Error Linear Unit (GELU) activations are applied between S4D layers.

Compared to ReLU, GELU:

* Is smooth and differentiable
* Preserves small negative activations
* Improves gradient flow
* Better maintains temporal information

---

### 5. TakeLast Timestep

The final hidden state of the sequence is extracted as a compact learned representation of the entire image.

This operation acts as an information bottleneck summarizing the retained sequence context.

---

### 6. Linear Classification Head

A fully connected layer maps the final sequence representation to galaxy morphology class probabilities.

---

##  Dataset and Training Methodology

The model was trained on the **GalaxyMNIST** dataset for galaxy morphology classification.

### Preprocessing

Each image undergoes:

1. Resizing
2. Normalization to the range ([0,1])
3. Hilbert curve reordering
4. Conversion to a sequential representation

---

### Hyperparameters

| Hyperparameter        | Value              |
| --------------------- | ------------------ |
| State Dimension ((N)) | 64                 |
| Optimizer             | Adam               |
| Learning Rate         | (1 \times 10^{-3}) |
| Loss Function         | Cross-Entropy Loss |
| Training Epochs       | 60                 |

---

##  Results and Analysis

### Final Accuracy

The trained S4D model achieved a final test accuracy of:

**67.30%**

This successfully exceeded the milestone's required baseline performance threshold.

---

### Convergence Dynamics

Training remained stable throughout optimization.

Key observations include:

* Training loss decreased smoothly from approximately 1.7 to below 0.6.
* Validation accuracy increased rapidly during early training.
* Performance stabilized around 70% by Epoch 30.
* No significant signs of instability or divergence were observed.

---

### Error Analysis

The confusion matrix revealed that classification errors were structurally meaningful rather than random.

Most misclassifications occurred between visually similar galaxy morphologies, including:

* Smooth Cigar ↔ Edge-on Disk
* Other closely related morphological categories

These results indicate that the model successfully learned meaningful visual representations but struggled with subtle inter-class distinctions.

---

### Key Takeaway

The Hilbert curve proved effective at preserving local spatial structure when converting images into sequences.

However, it does not fully preserve two-dimensional orientation and global spatial relationships. This limitation likely contributes to confusion between visually similar galaxy classes.

Future work may benefit from:

* Multi-scale state-space modeling
* Hierarchical feature extraction
* Hybrid spatial-sequential architectures

to better capture complex galaxy morphology patterns.

---

##  Milestone 1 Outcome

Milestone 1 successfully established both the theoretical understanding and practical implementation of Structured State Space Models for galaxy morphology classification.

Key achievements include:

* Understanding continuous-time state-space dynamics
* Implementing HiPPO-initialized S4D layers in PyTorch
* Developing a Hilbert-based sequential image representation
* Achieving 67.30% classification accuracy on GalaxyMNIST
* Establishing a validated reference implementation for future deployment

This milestone provides the foundation for the subsequent C implementation and hardware-oriented optimization phases.

# Milestone 2: C/C++ Implementation & Numerical Validation of S4D Galaxy Classifier

This directory contains the **Milestone 2 (M2)** implementation of the **Structured State Space (S4D) Galaxy Morphology Classifier**.

This phase bridges the gap between the high-level PyTorch implementation (**Milestone 1**) and the forthcoming RISC-V assembly deployment (**Milestone 3**) by re-implementing the inference engine entirely in **bare-metal C11**.

The primary goals of this stage are:

- Correctness
- Transparency
- Portability

No external dependencies are required beyond the standard C math library.

---
##  Repository Structure (M2 - State Space S4)

```
state-space-s4/m2/
│
├── Makefile # Build configuration
│
├── main.c # Main entry point (project execution)
├── main2.c # Personal testing main file
├── benchmark.c # Performance benchmarking utilities
│
├── nn.h # Shared header file (neural network utilities)
│
├── forward.c # Forward pass implementation
├── fc_softmax.c # Fully connected + softmax layer
├── gelu.c # GELU activation function
├── hilbert.c # Hilbert transform / processing module
├── s4d.c # S4D model implementation
├── takelast.c # Utility: extract last elements / sequence handling
├── uproject.c # Project-specific implementation file
│
├── weights.bin # Model weights (binary)
│
├── all_preds.npy # Model predictions (for evaluation)
├── all_true.npy # Ground truth labels (for evaluation)
│
├── test_input.bin # Test input data
├── test_image.bin # Image-based test input
├── test_logits_ref.bin # Reference logits for validation
├── test_probs_ref.bin # Reference probabilities for validation
│
├── test_gelu1_ref.bin # GELU validation data
├── test_hilbert_ref.bin # Hilbert transform validation data
├── test_s4d1_ref.bin # S4D model validation set 1
├── test_s4d2_ref.bin # S4D model validation set 2
├── test_takelast_ref.bin # Take-last operation validation data
├── test_uproject_ref.bin # UProject validation data
│
└── (Generated Outputs)
└── confusion matrix / evaluation artifacts
```
---
##  Design Decisions & Methodology

To ensure the C implementation maps directly to bare-metal RISC-V edge processors, several architectural constraints were enforced.

### Static Memory Allocation

All intermediate calculation buffers are declared as `static`, allocating them once in the BSS segment at program start.

Using local variables of this size would exceed the typical 8 MB stack limit found on embedded targets. Static allocation ensures:

- Predictable memory usage
- Consistent memory layout
- Direct compatibility with the Milestone 3 assembly implementation

---

### Row-Major Data Layout

Two-dimensional tensors of shape `(L, D)` are flattened into one-dimensional arrays using row-major indexing.

For an element at position `(t, h)`:

```c
index = t * D + h;
```

This guarantees a contiguous memory layout identical to PyTorch's default tensor representation.

---

### Compile-Time Constants

All model dimensions are defined as preprocessor macros in `nn.h`, including:

- Sequence length
- Feature dimension
- State size
- Hidden dimensions

This eliminates magic numbers and ensures consistency throughout the codebase.

---

### Modular Architecture

Each neural network component is implemented in its own translation unit and includes an independent validation harness.

Benefits include:

- Isolated testing
- Independent compilation
- Easier debugging
- Direct mapping to future assembly implementations

---

## File Structure

| File | Purpose |
|--------|---------|
| `nn.h` | Constants, extern variables, and function prototypes |
| `weights.c` | Model weight arrays and `load_weights()` implementation |
| `hilbert.c` | 2D→1D Hilbert scan implementation and test harness |
| `uproject.c` | Linear projection layer (UProject) and validation harness |
| `s4d.c` | Core S4D sequence model layers and validation harness |
| `gelu.c` | In-place GELU activation and validation harness |
| `takelast.c` | Final timestep extraction logic and validation harness |
| `fc_softmax.c` | Fully connected classifier head and softmax implementation |
| `forward.c` | End-to-end forward inference pipeline |
| `benchmark.c` | Per-layer timing and performance measurement harness |
| `main.c` | CLI demo accepting an image path as `argv[1]` |
| `test.c` | Batch validation entry point |

---

## 🧪 Numerical Validation

The C implementation was validated layer-by-layer against binary reference tensors exported from the trained PyTorch model.

### Per-Layer Accuracy

All nine inference stages successfully met their required Mean Squared Error (MSE) and Mean Absolute Error (MAE) thresholds:

1. Hilbert Scan
2. UProject
3. S4D Layer 1
4. GELU Layer 1
5. S4D Layer 2
6. GELU Layer 2
7. TakeLast
8. Fully Connected Layer
9. Softmax

---

### End-to-End Accuracy

The complete C inference engine was evaluated on the **GalaxyMNIST** test split containing **2,000 images**.

Results:

- **100% agreement** with the PyTorch reference implementation
- **Zero misclassifications**
- **Perfectly diagonal confusion matrix**

---

### Precision Handling

To maintain numerical stability, the `gelu_inplace()` function computes the GELU approximation using `double` precision for intermediate values before casting the final result back to `float`.

This approach:

- Replicates PyTorch's activation precision
- Minimizes accumulated rounding error
- Preserves numerical consistency across layers

---

##  Performance & Memory Footprint

### Execution Time

An unoptimized build (`-O0`) requires:

```text
7765 ms
```

for a complete forward pass.

---

### Performance Bottleneck

The two S4D layers account for approximately:

```text
99.7% of total runtime
```

This is primarily due to the causal convolution's quadratic complexity:

\[
O(L^2)
\]

which performs roughly:

```text
537 million multiply-add operations
```

per inference pass.

This identifies the S4D layers as the primary target for **RISC-V Vector Extension (RVV)** acceleration in Milestone 3.

---

### Memory Footprint

The total static memory footprint is:

```text
4.1 MB
```

#### Parameter Storage

| Component | Size |
|------------|--------|
| Learned Parameters | 21,124 |
| Parameter Memory | 82.5 KB |

Parameters consume less than **2%** of total memory.

#### Activation Buffers

Four activation buffers occupy approximately:

```text
4 MB
```

representing roughly **98%** of the overall memory footprint.

---

### Embedded Deployment Feasibility

The final memory footprint of **4.1 MB** fits comfortably within the DRAM budget of common mid-range RISC-V SoCs, which typically provide:

```text
8–64 MB DRAM
```

making the implementation suitable for deployment on resource-constrained edge devices.

---

##  Milestone 2 Outcome

Milestone 2 successfully demonstrates that the trained S4D galaxy morphology classifier can be reproduced in pure C11 while maintaining numerical equivalence with the original PyTorch model.

The implementation achieves:

- Complete layer-by-layer validation
- 100% end-to-end classification agreement
- Predictable static memory usage
- A modular architecture suitable for assembly translation

These results establish a verified software baseline for the upcoming **Milestone 3 RISC-V assembly and RVV acceleration implementation**.

# Milestone 3: RISC-V Assembly Implementation of the S4D Galaxy Classifier

**Authors:** Fatima Kaleem, Zunaira Fahim, Nawail Khan, and Adeen Khan  
**Institution:** School of Mathematics and Computer Science (SMCS), Institute of Business Administration (IBA)

---

##  Project Overview

Milestone 3 translates the numerically validated C11 inference engine from Milestone 2 into a fully bare-metal **RISC-V RV32IFD assembly implementation**.

The objective of this milestone was to demonstrate that the complete Structured State Space (S4D) galaxy morphology classifier can execute without:

- An operating system
- A C runtime
- Dynamic memory allocation
- Standard library dependencies (`libc`, `libm`)

Every stage of the inference pipeline is implemented directly in hand-written assembly, including the mathematical functions required for GELU activation, state-space discretization, and softmax normalization.

This milestone serves as the final software implementation before future vectorized acceleration using the RISC-V Vector Extension (RVV).

---

##  Milestone Goals

- Port the complete inference engine from C11 to RV32IFD assembly.
- Eliminate all runtime and library dependencies.
- Implement transcendental functions entirely in assembly.
- Follow the RISC-V calling convention across a multi-file assembly codebase.
- Preserve the architecture and behavior established in previous milestones.
- Establish a baseline implementation for future RVV optimization.

---

##  Model Architecture

The assembly implementation preserves the same inference pipeline developed in Milestone 2.

```text
Image
  ↓
Hilbert Scan
  ↓
Input Projection
  ↓
S4D Layer 1
  ↓
GELU
  ↓
S4D Layer 2
  ↓
GELU
  ↓
TakeLastTimestep
  ↓
Fully Connected Layer
  ↓
Softmax
  ↓
Prediction
```

All intermediate activations are stored in statically allocated global buffers located in the `.bss` section.

---

##  Repository Structure

| File | Description |
|--------|-------------|
| `math.s` | Custom implementations of `expf`, `tanhf`, `sinf`, and `cosf` |
| `hilbert.s` | Hilbert scan implementation |
| `hilbert_idx.s` | Precomputed Hilbert index table |
| `linearlayer.s` | Input projection layer |
| `s4d.s` | Core S4D implementation |
| `gelu.s` | GELU activation layer |
| `ttl.s` | TakeLastTimestep implementation |
| `softmax.s` | Numerically stable softmax |
| `forward.s` | End-to-end forward pass |
| `main.s` | Program entry point and memory allocation |
| `weights.s` | Runtime weight loading |
| `weights_8arrays.s` | Embedded model weights |
| `build.sh` | Build and simulation script |

---

##  Bare-Metal Design Decisions

To ensure compatibility with embedded RISC-V systems, several constraints were enforced throughout the implementation.

### Static Memory Allocation

All intermediate buffers are statically allocated in the `.bss` section.

This provides:

- Predictable memory usage
- No heap allocation
- No runtime memory management
- Deterministic memory layout

---

### No Runtime Dependencies

The project does not depend on:

- `libc`
- `libm`
- Startup code
- Dynamic linking
- Operating-system services

All functionality is implemented directly in assembly.

---

### Modular Multi-File Architecture

Each layer is implemented in its own assembly source file.

Benefits include:

- Easier debugging
- Independent testing
- Better code organization
- Direct mapping to neural network components

---

##  Custom Mathematical Functions

A major challenge of bare-metal deployment is the absence of `libm`.

To address this limitation, a custom assembly math library was developed.

---

### Exponential Function (`my_expf`)

The exponential function uses:

- Range reduction
- Degree-6 minimax polynomial approximation
- IEEE-754 exponent bit manipulation

Using the identity:

\[
e^x = 2^n e^r
\]

the input is reduced to a small interval where a polynomial approximation can achieve float32-level accuracy.

---

### Hyperbolic Tangent (`my_tanhf`)

The hyperbolic tangent function is implemented using:

\[
\tanh(x) =
\frac{e^{2x}-1}
     {e^{2x}+1}
\]

This allows the implementation to reuse the exponential approximation rather than requiring a separate high-degree polynomial.

---

### Sine and Cosine

Sine and cosine are required during S4D eigenvalue discretization.

Both functions use:

- Argument range reduction
- Minimax polynomial approximations
- Horner evaluation
- Fused multiply-add (`fmadd.s`) instructions

These approximations provide sufficient precision for model inference while remaining efficient on RV32IFD hardware.

---

## ⚙️ S4D Layer Implementation

The S4D layer is the computational core of the classifier and accounts for the vast majority of execution time.

Each feature dimension performs four major steps.

### 1. State-Space Discretization

Continuous-time eigenvalues are discretized according to:

\[
\bar{A}_n = e^{\lambda_n \Delta t}
\]

where:

- \(\lambda_n\) represents the continuous-time eigenvalue
- \(\Delta t\) is the learned timestep

---

### 2. Computation of \(\bar{C}\)

The transformed output coefficients are computed using complex arithmetic derived from the discretized system.

---

### 3. Kernel Generation

The convolution kernel is constructed by accumulating powers of the discretized state matrix.

\[
K[t]
=
\sum_{n=0}^{N-1}
2 \cdot \mathrm{Re}
\left(
\bar{C}_n \bar{A}_n^t
\right)
\]

---

### 4. Causal Convolution

The final output sequence is computed as:

\[
y[t,h]
=
D[h]u[t,h]
+
\sum_{j=0}^{t}
K[t-j]u[j,h]
\]

This stage dominates runtime due to its quadratic complexity.

\[
O(L^2)
\]

---

##  Weight Storage and Memory Layout

Model weights are stored as IEEE-754 single-precision values.

The assembly implementation embeds weights directly into read-only memory using `.byte` arrays located in `.rodata`.

This approach:

- Eliminates runtime parsing overhead
- Simplifies address calculations
- Maintains deterministic execution

All access routines account for metadata headers stored alongside weight arrays.

---

##  Register Allocation Strategy

The implementation strictly follows the RISC-V calling convention.

### Integer Registers

- `a0–a7` → arguments and return values
- `t0–t6` → temporary registers
- `s0–s11` → persistent loop counters and pointers

### Floating-Point Registers

- `fa0–fa7` → floating-point arguments and return values
- `ft0–ft11` → temporary floating-point values
- `fs0–fs11` → long-lived accumulators and state variables

Persistent values such as:

- Running maxima
- Running sums
- Feature indices
- Weight pointers

are stored in callee-saved registers to survive nested function calls.

---

##  Verification and Testing

The assembly implementation was tested incrementally using layer-specific test harnesses and reference outputs generated from the Milestone 2 C implementation.

Due to simulator-related issues encountered during validation—specifically illegal instruction traps occurring after program termination in the Whisper simulator—the automated collection of complete output buffers and end-to-end numerical error metrics could not be finalized.

Despite these limitations:

- Individual components were debugged against reference outputs from the C implementation.
- The forward inference pipeline executes successfully in simulation.
- Predicted class outputs can be written to the `tohost` register for inspection.
- Major implementation bugs involving stack management, register preservation, weight loading, and complex parameter handling were identified and resolved.

The assembly implementation should therefore be viewed as a functional translation of the Milestone 2 inference engine, with comprehensive numerical validation remaining future work.

---

##  Performance Analysis

The instruction profile confirms the findings from Milestone 2.

### Runtime Distribution

| Layer | Approximate Runtime Share |
|---------|---------|
| Hilbert Scan | ~0% |
| Input Projection | ~0.5% |
| S4D Layer 1 | ~49% |
| GELU 1 | ~0.3% |
| S4D Layer 2 | ~49% |
| GELU 2 | ~0.3% |
| FC + Softmax | ~0.1% |

The two S4D layers account for approximately **98–99%** of total execution.

---

### Computational Bottleneck

The dominant operation is the causal convolution:

\[
O(L^2 \cdot H)
\]

For:

- \(L = 4096\)
- \(H = 16\)

each S4D layer performs roughly:

```text
134 million multiply-accumulate operations
```

making it the primary optimization target for future work.

---

##  Known Limitations

### Scalar Execution Only

All computations are performed using scalar RV32IFD instructions.

The RISC-V Vector Extension (RVV) is not used in this milestone.

---

### No Runtime Image Loading

The assembly implementation currently does not support loading images from a filesystem.

Input data is provided through test harnesses and reference binary files.

---

### Approximation-Oriented Math Library

The custom implementations of:

- `expf`
- `tanhf`
- `sinf`
- `cosf`

were designed specifically for inference workloads and are not intended to replace a full-featured mathematical library.

---


##  Milestone 3 Outcome

Milestone 3 successfully demonstrates that a Structured State Space Model can be deployed as a fully self-contained bare-metal RISC-V RV32IFD assembly application.

Key achievements include:

- Complete assembly implementation of the S4D inference pipeline
- Custom transcendental math library
- Bare-metal execution without a C runtime or standard library
- Correct implementation of state-space discretization and causal convolution
- Modular multi-file assembly architecture
- Identification of performance bottlenecks for future optimization

This milestone establishes a working assembly baseline for future RVV acceleration and embedded deployment of Structured State Space Models on RISC-V platforms.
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

# Run with make
make run
```
### Important Setup Note

Before building or running the project, you must update the file paths in the Makefile according to your local system setup.

Make sure that:

All include paths point to your personal repository directory
Any dataset, binary files, or model weight paths inside the Makefile match your local structure
The compiler is correctly referencing the m4/ (or current module) directory

If the paths are not updated correctly, the build or execution may fail due to missing files.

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
