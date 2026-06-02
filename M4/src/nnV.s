# vec_nn.s
# model_forward: chains all vectorized layers in order for a 2-layer S4D model.

.equ HIDDEN_DIM,  64
.equ IMG_SIZE,    4096
.equ NUM_CLASSES, 4

.section .text
.global model_forward

model_forward:
    # --- prologue ---
    addi    sp, sp, -16
    sw      ra,  0(sp)
    sw      s0,  4(sp)
    sw      s1,  8(sp)
    sw      s2,  12(sp)

    mv      s0, a0              # input_image pointer
    mv      s1, a1              # C (Channels) -> Will be 1
    mv      s2, a2              # output_probs pointer

    # --- 1. hilbert_scan ---
    mv      a0, s0
    lui     a1, %hi(buf_hilbert)
    addi    a1, a1, %lo(buf_hilbert)
    lui     a2, %hi(hilbert_indices)
    addi    a2, a2, %lo(hilbert_indices)
    mv      a3, s1              # C channels (1)
    li      a4, 64              # Height
    li      a5, 64              # Width
    call    hilbert_scan

    # --- 2. uproject: (4096, 1) -> (4096, 64) ---
    lui     a0, %hi(buf_hilbert)
    addi    a0, a0, %lo(buf_hilbert)
    lui     a1, %hi(uproject_weight)
    addi    a1, a1, %lo(uproject_weight)
    lui     a2, %hi(uproject_bias)
    addi    a2, a2, %lo(uproject_bias)
    lui     a3, %hi(buf_proj)
    addi    a3, a3, %lo(buf_proj)
    li      a4, IMG_SIZE        # 4096
    mv      a5, s1              # C = 1
    li      a6, HIDDEN_DIM      # 64
    call    linear_forward

    # --- 3. s4d layer 1: buf_proj -> buf_s4d_a ---
    lui     a0, %hi(buf_proj)
    addi    a0, a0, %lo(buf_proj)
    lui     a1, %hi(buf_s4d_a)
    addi    a1, a1, %lo(buf_s4d_a)
    lui     a2, %hi(s4_1_params)
    addi    a2, a2, %lo(s4_1_params)
    li      a3, IMG_SIZE
    call    s4d_forward

    # --- 4. GELU on layer 1 ---
    lui     a0, %hi(buf_s4d_a)
    addi    a0, a0, %lo(buf_s4d_a)
    li      a1, 262144          # 4096 * 64
    call    gelu_forward

    # --- 5. s4d layer 2: buf_s4d_a -> buf_s4d_b ---
    lui     a0, %hi(buf_s4d_a)
    addi    a0, a0, %lo(buf_s4d_a)
    lui     a1, %hi(buf_s4d_b)
    addi    a1, a1, %lo(buf_s4d_b)
    lui     a2, %hi(s4_2_params)
    addi    a2, a2, %lo(s4_2_params)
    li      a3, IMG_SIZE
    call    s4d_forward

    # --- 6. GELU on layer 2 ---
    lui     a0, %hi(buf_s4d_b)
    addi    a0, a0, %lo(buf_s4d_b)
    li      a1, 262144          # 4096 * 64
    call    gelu_forward

    # --- 7. take last timestep: buf_s4d_b -> buf_last ---
    lui     a0, %hi(buf_s4d_b)
    addi    a0, a0, %lo(buf_s4d_b)      # <-- CRITICAL: Reads from layer 2 output
    lui     a1, %hi(buf_last)
    addi    a1, a1, %lo(buf_last)
    li      a2, IMG_SIZE
    call    take_last_timestep

    # --- 8. fc classifier: (1, 64) -> (1, 4) ---
    lui     a0, %hi(buf_last)
    addi    a0, a0, %lo(buf_last)
    lui     a1, %hi(fc_weight)
    addi    a1, a1, %lo(fc_weight)
    lui     a2, %hi(fc_bias)
    addi    a2, a2, %lo(fc_bias)
    lui     a3, %hi(buf_logits)
    addi    a3, a3, %lo(buf_logits)
    li      a4, 1               # Sequence length (1 timestep)
    li      a5, HIDDEN_DIM      # 64
    li      a6, NUM_CLASSES     # 4
    call    linear_forward

    # --- 9. softmax (scalar) ---
    lui     a0, %hi(buf_logits)
    addi    a0, a0, %lo(buf_logits)
    mv      a1, s2              # output_probs pointer
    call    softmax_forward

    # --- epilogue ---
    lw      ra,  0(sp)
    lw      s0,  4(sp)
    lw      s1,  8(sp)
    lw      s2,  12(sp)
    addi    sp, sp, 16
    ret

# =============================================================================
# BSS Buffers (Uninitialized Memory Allocations)
# =============================================================================
.bss
.align 4

buf_hilbert:    
.space  16384       # 4096 floats * 1 channel * 4 bytes

buf_proj:       
.space  1048576     # 4096 * 64 * 4 bytes

buf_s4d_a:      
.space  1048576     # 4096 * 64 * 4 bytes

buf_s4d_b:      
.space  1048576     # 4096 * 64 * 4 bytes

buf_last:       
.space  256         # 64 floats * 4 bytes

buf_logits:     
.space  16          # 4 floats * 4 bytes
