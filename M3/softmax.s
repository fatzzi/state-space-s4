.section .text
.globl fc_layer
.globl softmax_inplace

# ---------------------------------------------------------------------
# Routine: fc_layer
# Description: Maps 64-dim vector to 4 class logits (out = In * W + b)
# Arguments:
#   a0: Base address of input vector (float[64])
#   a1: Base address of output logits (float[4])
# ---------------------------------------------------------------------
fc_layer:
    la      t0, fc_w            # Load address of Weight matrix (4x64)
    la      t1, fc_b            # Load address of Bias vector (4)
    li      t2, 4               # NUM_CLASSES (outer loop)

fc_outer_loop:
    flw     fa0, 0(t1)          # acc = fc_b[o]
    mv      t3, a0              # Reset input pointer to start of 'in'
    li      t4, 64              # D_MODEL (inner loop)

fc_inner_loop:
    flw     fa1, 0(t3)          # Load in[i]
    flw     fa2, 0(t0)          # Load fc_w[o * 64 + i]
    fmadd.s fa0, fa1, fa2, fa0  # acc += in[i] * w[i]
    
    addi    t3, t3, 4           # next input element
    addi    t0, t0, 4           # next weight element
    addi    t4, t4, -1
    bnez    t4, fc_inner_loop

    fsw     fa0, 0(a1)          # out[o] = acc
    addi    t1, t1, 4           # next bias
    addi    a1, a1, 4           # next output slot
    addi    t2, t2, -1
    bnez    t2, fc_outer_loop
    ret

# ---------------------------------------------------------------------
# Routine: softmax_inplace
# Description: Converts logits to probabilities with numerical stability
# Arguments:
#   a0: Base address of logits array (float*)
#   a1: Number of elements (n = 4)
# ---------------------------------------------------------------------
softmax_inplace:
    addi    sp, sp, -32
    sw      ra, 28(sp)
    sw      s0, 24(sp)          # Save pointer to x
    sw      s1, 20(sp)          # Save n
    mv      s0, a0
    mv      s1, a1

    # 1. Find Max (for numerical stability)
    flw     fa0, 0(s0)          # mx = x[0]
    li      t0, 1               # i = 1
find_max_loop:
    bge     t0, s1, end_max
    slli    t1, t0, 2
    add     t1, s0, t1
    flw     fa1, 0(t1)
    fgt.s   t2, fa1, fa0        # if x[i] > mx
    beqz    t2, skip_max_upd
    fmv.s   fa0, fa1
skip_max_upd:
    addi    t0, t0, 1
    j       find_max_loop
end_max:
    # fa0 now contains max(x)

    # 2. Compute Exponentials and Sum
    fcvt.s.w fa1, x0            # sum = 0.0
    li      t0, 0               # i = 0
exp_sum_loop:
    bge     t0, s1, end_exp_sum
    slli    t1, t0, 2
    add     t1, s0, t1
    flw     fa2, 0(t1)
    fsub.s  fa0, fa2, fa0       # arg = x[i] - max
    
    # Save temp regs before calling expf
    fsw     fa1, 16(sp)         # Save current sum
    sw      t0, 12(sp)          # Save loop counter
    sw      t1, 8(sp)           # Save element address
    
    jal     ra, expf            # fa0 = expf(x[i] - max)
    
    lw      t1, 8(sp)
    lw      t0, 12(sp)
    flw     fa1, 16(sp)
    
    fsw     fa0, 0(t1)          # x[i] = expf(...)
    fadd.s  fa1, fa1, fa0       # sum += x[i]
    
    addi    t0, t0, 1
    j       exp_sum_loop
end_exp_sum:
    # fa1 now contains the sum of exps

    # 3. Normalize (Divide by Sum)
    li      t0, 0
norm_loop:
    bge     t0, s1, end_norm
    slli    t1, t0, 2
    add     t1, s0, t1
    flw     fa0, 0(t1)
    fdiv.s  fa0, fa0, fa1       # x[i] /= sum
    fsw     fa0, 0(t1)
    addi    t0, t0, 1
    j       norm_loop
end_norm:

    lw      ra, 28(sp)
    lw      s0, 24(sp)
    lw      s1, 20(sp)
    addi    sp, sp, 32
    ret