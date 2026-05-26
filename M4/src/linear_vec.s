.section .text
    .globl uproject_vec
    .type uproject_vec, @function

uproject_vec:
    addi    sp, sp, -32
    sw      ra, 28(sp)
    sw      s0, 24(sp)
    sw      s1, 20(sp)
    sw      s2, 16(sp)
    sw      s3, 12(sp)
    sw      s4,  8(sp)

    mv      s0, a0              # input pointer
    mv      s1, a1              # output pointer
    la      s2, uproject_w      # weights
    la      s3, uproject_b      # bias

    li      t0, 0               # timestep counter
    li      t1, 4096            # sequence length

uproject_loop:
    bge     t0, t1, uproject_done

    slli    t2, t0, 2
    add     t2, s0, t2
    flw     ft0, 0(t2)          # load scalar input[t]

    li      t3, 64
    mul     t4, t0, t3
    slli    t4, t4, 2
    add     t4, s1, t4          # output row pointer

    li      t5, 64              # dims remaining
    mv      t6, s2              # weights pointer
    mv      s4, s3              # bias pointer

uproject_inner:
    beqz    t5, uproject_loop_inc

    vsetvli a2, t5, e32, m1, ta, ma   # a2 = actual vl

    vle32.v v0, (s4)            # load bias chunk
    vle32.v v1, (t6)            # load weight chunk

    vfmacc.vf v0, ft0, v1      # v0 += ft0 * v1

    vse32.v v0, (t4)            # store result chunk

    slli    a3, a2, 2           # bytes = vl * 4
    add     t6, t6, a3
    add     s4, s4, a3
    add     t4, t4, a3

    sub     t5, t5, a2
    j       uproject_inner

uproject_loop_inc:
    addi    t0, t0, 1
    j       uproject_loop

uproject_done:
    lw      s4,  8(sp)
    lw      s3, 12(sp)
    lw      s2, 16(sp)
    lw      s1, 20(sp)
    lw      s0, 24(sp)
    lw      ra, 28(sp)
    addi    sp, sp, 32
    ret

# =============================================================================
# FC Layer (vectorized)
# =============================================================================
    .globl fc_layer_vec
    .type fc_layer_vec, @function

fc_layer_vec:
    addi    sp, sp, -16
    sw      ra, 12(sp)
    sw      s0,  8(sp)
    sw      s1,  4(sp)

    mv      s0, a0              # input vector ptr (64 floats)
    mv      s1, a1              # output vector ptr (4 floats)
    la      t0, fc_weights      # weights matrix (4 x 64)
    la      t1, fc_bias         # bias (4 floats)

    li      t2, 0               # output neuron index

fc_outer_loop:
    li      t3, 4
    bge     t2, t3, fc_done

    li      t3, 64              # input dim
    mv      t4, s0              # input ptr
    mv      t5, t0              # weight ptr for this neuron

    # zero accumulator
    vsetvli a2, t3, e32, m1, ta, ma
    vxor.vv v2, v2, v2          # v2 = 0

fc_inner_loop:
    beqz    t3, fc_dot_done

    vsetvli a2, t3, e32, m1, ta, ma
    vle32.v v0, (t4)
    vle32.v v1, (t5)
    vfmacc.vv v2, v0, v1

    slli    a3, a2, 2
    add     t4, t4, a3
    add     t5, t5, a3
    sub     t3, t3, a2
    j       fc_inner_loop

fc_dot_done:
    # reduce vector sum
    vsetvli a2, t3, e32, m1, ta, ma
    vfmv.s.f v3, ft1            # init with 0
    fmv.w.x ft1, zero
    vfmv.s.f v3, ft1
    vfredusum.vs v3, v2, v3
    vfmv.f.s ft0, v3

    # add bias
    slli    a3, t2, 2
    add     a4, t1, a3
    flw     ft1, 0(a4)
    fadd.s  ft0, ft0, ft1

    # store result
    slli    a3, t2, 2
    add     a4, s1, a3
    fsw     ft0, 0(a4)

    # advance weight pointer to next row (64 floats = 256 bytes)
    addi    t0, t0, 256

    addi    t2, t2, 1
    j       fc_outer_loop

fc_done:
    lw      s1,  4(sp)
    lw      s0,  8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret

# =============================================================================
# Data — weights live in weights_data.s; these are fallback placeholders
# =============================================================================
    .section .rodata
    .align 4

uproject_w:
    .rept   64
    .float  0.0
    .endr

uproject_b:
    .rept   64
    .float  0.0
    .endr

fc_weights:
    .rept   256
    .float  0.0
    .endr

fc_bias:
    .rept   4
    .float  0.0
    .endr
    