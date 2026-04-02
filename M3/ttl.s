.section .text
.globl takelast
.globl test_takelast

# ---------------------------------------------------------------------
# Routine: takelast
# Description: Extracts the 4095th timestep from a (4096, 64) sequence.
# Arguments:
#   a0: Base address of input buffer (float[4096][64])
#   a1: Base address of output buffer (float[64])
# ---------------------------------------------------------------------
takelast:
    # Calculation: (SEQ_LEN - 1) * D_MODEL * sizeof(float)
    # (4096 - 1) * 64 * 4 = 1,048,320 bytes
    li      t0, 1048320     
    add     t1, a0, t0      # t1 = pointer to the start of last timestep
    
    li      t2, 64          # Loop counter (D_MODEL)

tl_copy_loop:
    flw     fa0, 0(t1)      # Load float from input sequence
    fsw     fa0, 0(a1)      # Store float to output summary vector
    
    addi    t1, t1, 4       # Advance input pointer
    addi    a1, a1, 4       # Advance output pointer
    addi    t2, t2, -1      # Decrement counter
    bnez    t2, tl_copy_loop
    ret

# ---------------------------------------------------------------------
# Routine: test_takelast
# Description: Mimics the C test function logic
# ---------------------------------------------------------------------
test_takelast:
    addi    sp, sp, -16
    sw      ra, 12(sp)

    # 1. gelu_inplace(buf, SEQ_LEN * D_MODEL)
    # Assume 'buf' is at a label defined in weights.s or data section
    la      a0, s4d2_buf    # Address of s4d2 output
    li      a1, 262144      # 4096 * 64
    jal     ra, gelu_inplace

    # 2. takelast(buf, out)
    la      a0, s4d2_buf
    la      a1, out_vec     # Buffer for the extracted 64-dim vector
    jal     ra, takelast

    # 3. Validation (Simplified Absolute Error check)
    la      t0, out_vec
    la      t1, ref_vec     # Reference buffer (loaded from bin file)
    li      t2, 64          # D_MODEL
    fcvt.s.w fa0, x0        # fa0 = sum of errors (MAE accumulator)

val_loop:
    flw     fa1, 0(t0)      # Computed value
    flw     fa2, 0(t1)      # Reference value
    fsub.s  fa3, fa1, fa2   # diff
    fabs.s  fa3, fa3        # |diff|
    fadd.s  fa0, fa0, fa3   # sum += |diff|
    
    addi    t0, t0, 4
    addi    t1, t1, 4
    addi    t2, t2, -1
    bnez    t2, val_loop

    # Calculate final MAE: sum / 64
    li      t3, 64
    fcvt.s.w fa4, t3
    fdiv.s  fa0, fa0, fa4   # fa0 now contains the MAE

    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret