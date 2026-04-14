.globl fc_layer
.globl softmax_inplace

# ---------------------------------------------------------------------
# Routine: fc_layer
# Unchanged — was already correct.
# Arguments:
#   a0: Base address of input vector (float[64])
#   a1: Base address of output logits (float[4])
# ---------------------------------------------------------------------
.globl _start
_start:
    li      sp, 0x80010000    # THIS is what's missing
    la      a0, test_input
    la      a1, test_output
    jal     ra, fc_layer
    la      a0, test_output
    li      a1, 4
    jal     ra, softmax_inplace
    unimp                     # clean halt

fc_layer:
    la      t0, fc_w
    la      t1, fc_b
    li      t2, 4

fc_outer_loop:
    flw     fa0, 0(t1)
    mv      t3, a0
    li      t4, 64

fc_inner_loop:
    flw     fa1, 0(t3)
    flw     fa2, 0(t0)
    fmadd.s fa0, fa1, fa2, fa0
    addi    t3, t3, 4
    addi    t0, t0, 4
    addi    t4, t4, -1
    bnez    t4, fc_inner_loop

    fsw     fa0, 0(a1)
    addi    t1, t1, 4
    addi    a1, a1, 4
    addi    t2, t2, -1
    bnez    t2, fc_outer_loop
    ret

# ---------------------------------------------------------------------
# Routine: softmax_inplace
# Fixed: max value is now preserved in fs0 across the exp loop.
# Arguments:
#   a0: Base address of logits array (float*)
#   a1: Number of elements (n)
# ---------------------------------------------------------------------
softmax_inplace:
    addi    sp, sp, -48
    sw      ra,  44(sp)
    sw      s0,  40(sp)          # Save pointer to x
    sw      s1,  36(sp)          # Save n
    fsw     fs0, 32(sp)          # *** Save fs0 — we use it to hold mx ***

    mv      s0, a0
    mv      s1, a1

    # ------------------------------------------------------------------
    # 1. Find max (numerical stability)
    # ------------------------------------------------------------------
    flw     fs0, 0(s0)           # fs0 = mx = x[0]
    li      t0, 1

find_max_loop:
    bge     t0, s1, end_max
    slli    t1, t0, 2
    add     t1, s0, t1
    flw     fa1, 0(t1)
    flt.s   t2, fs0, fa1         # if mx < x[i] ...
    beqz    t2, skip_max_upd
    fmv.s   fs0, fa1             # ... mx = x[i]
skip_max_upd:
    addi    t0, t0, 1
    j       find_max_loop
end_max:
    # fs0 = max(x)  — stays untouched for the entire exp loop

    # ------------------------------------------------------------------
    # 2. Compute exp(x[i] - max) and accumulate sum
    # ------------------------------------------------------------------
    fmv.w.x fa1, x0              # fa1 = sum = 0.0f
    li      t0, 0

exp_sum_loop:
    bge     t0, s1, end_exp_sum
    slli    t1, t0, 2
    add     t1, s0, t1
    flw     fa2, 0(t1)
    fsub.s  fa0, fa2, fs0        # fa0 = x[i] - mx  (fs0 unchanged)

    # Spill caller-saved state before the expf call
    fsw     fa1, 28(sp)          # Save running sum
    sw      t0,  24(sp)          # Save loop counter
    sw      t1,  20(sp)          # Save element address

    jal     ra, expf             # fa0 = expf(x[i] - mx)

    lw      t1,  20(sp)
    lw      t0,  24(sp)
    flw     fa1, 28(sp)

    fsw     fa0, 0(t1)           # x[i] = expf(...)
    fadd.s  fa1, fa1, fa0        # sum  += x[i]

    addi    t0, t0, 1
    j       exp_sum_loop
end_exp_sum:
    # fa1 = sum of all exp values

    # ------------------------------------------------------------------
    # 3. Normalise: x[i] /= sum
    # ------------------------------------------------------------------
    li      t0, 0

norm_loop:
    bge     t0, s1, end_norm
    slli    t1, t0, 2
    add     t1, s0, t1
    flw     fa0, 0(t1)
    fdiv.s  fa0, fa0, fa1        # x[i] /= sum
    fsw     fa0, 0(t1)
    addi    t0, t0, 1
    j       norm_loop
end_norm:

    flw     fs0, 32(sp)          # Restore fs0
    lw      s0,  40(sp)
    lw      s1,  36(sp)
    lw      ra,  44(sp)
    addi    sp, sp, 48
    ret

.section .data
.align 2
test_input:
    .rept 64
    .float 1.0
    .endr
test_output:
    .space 16