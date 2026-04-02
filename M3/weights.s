# File: weights.s
# Description: Static memory allocation for S4D model parameters and buffers.
# No heap is used; all memory is pre-allocated in the .data and .bss sections.

.section .data
.align 4

# =====================================================================
# 1. MODEL PARAMETERS (Read-Only Weights and Biases)
# Replace these with your actual trained values from Milestone 2.
# =====================================================================

.globl fc_w
fc_w:
    # This should be a 4x64 matrix (256 floats total)
    # Row 0: Class 0 weights (64 floats)
    .float 0.1, 0.2, 0.3, 0.4, 0.5  # ... add all 64 here
    # Row 1: Class 1 weights (64 floats)
    .float -0.1, -0.2, -0.3, -0.4, -0.5 # ...
    # Row 2: Class 2 weights (64 floats)
    .float 0.05, 0.15, 0.25, 0.35, 0.45 # ...
    # Row 3: Class 3 weights (64 floats)
    .float -0.05, -0.15, -0.25, -0.35, -0.45 # ...
    # (Ensure exactly 256 .float entries are present here)

.globl fc_b
fc_b:
    # Bias vector for 4 classes
    .float 0.01, -0.02, 0.03, -0.01

# =====================================================================
# 2. INTERMEDIATE BUFFERS (Read-Write Workspace)
# .bss is used for zero-initialized data to keep the binary size small.
# =====================================================================

.section .bss
.align 4

# Buffer for S4D Layer output (Sequence Length 4096 * Model Dim 64)
# 4096 * 64 * 4 bytes = 1,048,576 bytes (1 MB)
.globl s4d_buffer
s4d_buffer:
    .space 1048576

# Buffer for the extracted last timestep (64 floats)
# 64 * 4 bytes = 256 bytes
.globl summary_vec
summary_vec:
    .space 256

# Buffer for the final 4 logits (4 floats)
# 4 * 4 bytes = 16 bytes
.globl logits_buf
logits_buf:
    .space 16

# Reference buffer for validation (64 floats)
# Used during test_takelast to compare against "test_takelast_ref.bin"
.globl ref_vec
ref_vec:
    .space 256

# =====================================================================
# 3. CONSTANTS (Mathematical Constants)
# =====================================================================

.section .rodata
.align 4

.globl const_sqrt_2pi
const_sqrt_2pi:     .float 0.7978845608

.globl const_gelu_coeff
const_gelu_coeff:   .float 0.044715

.globl fp_0_5
fp_0_5:             .float 0.5

.globl fp_1_0
fp_1_0:             .float 1.0