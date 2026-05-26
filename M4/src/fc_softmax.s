# fc_softmax.s
# FC layer: (64) -> (4) via matrix-vector multiply + bias
# Softmax: (4) -> (4) probabilities
# Both scalar — FC is 4x64=256 mults (too small for RVV gain)
# Softmax is 4 elements (definitely scalar)

.section .bss
.align 4
logits_buf:     .space 4 * 4       # NUM_CLASSES floats
probs_buf:      .space 4 * 4       # NUM_CLASSES floats

.section .text

# ─────────────────────────────────────────────────────────────────────
# fc_layer_vec(const float *in, float *out)
# a0 = in (64 floats), a1 = out (4 floats)
# out[o] = bias[o] + sum(in[i] * w[o*64 + i])
# ─────────────────────────────────────────────────────────────────────
#.globl fc_layer_vec
#fc_layer_vec:
    addi    sp, sp, -16
    sw      ra, 12(sp)
    sw      s0, 8(sp)
    sw      s1, 4(sp)
    sw      s2, 0(sp)

    mv      s0, a0              # s0 = in
    mv      s1, a1              # s1 = out
    li      s2, 0               # s2 = output index o

.Lfc_outer:
    li      t0, 4               # NUM_CLASSES
    bge     s2, t0, .Lfc_done

    # load bias[o]
    la t1, fc_bias
    slli    t2, s2, 2           # o * 4 bytes
    add     t1, t1, t2
    flw     ft0, 0(t1)          # acc = fc_b[o]

    # pointer to w[o * 64]
    la t1, fc_weight
    li      t2, 64
    mul     t2, s2, t2          # o * 64 elements
    slli    t2, t2, 2           # bytes
    add     t1, t1, t2          # t1 = &fc_w[o*64]

    # inner dot product using RVV reduction
    li      t2, 64              # D_MODEL
    mv      t3, s0              # ptr into in
    mv      t4, t1              # ptr into w row

    # zero accumulator vector for reduction
    vsetvli t5, t2, e32, m1, ta, ma
    vmv.v.i v3, 0               # v3 = reduction accumulator (scalar 0)

.Lfc_inner:
    beqz    t2, .Lfc_inner_done
    vsetvli t5, t2, e32, m1, ta, ma
    vle32.v v0, (t3)            # load chunk of in
    vle32.v v1, (t4)            # load chunk of w row
    vfmul.vv v2, v0, v1         # elementwise multiply
    vfredusum.vs v3, v2, v3     # accumulate into v3[0]
    slli    t6, t5, 2
    add     t3, t3, t6
    add     t4, t4, t6
    sub     t2, t2, t5
    j       .Lfc_inner

.Lfc_inner_done:
    # extract scalar from v3[0] and add bias
    vfmv.f.s ft1, v3            # ft1 = sum of products
    fadd.s  ft0, ft0, ft1       # acc = bias + dot product

    # store to out[o]
    slli    t0, s2, 2
    add     t0, s1, t0
    fsw     ft0, 0(t0)

    addi    s2, s2, 1
    j       .Lfc_outer

.Lfc_done:
    lw      s2, 0(sp)
    lw      s1, 4(sp)
    lw      s0, 8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret


# ─────────────────────────────────────────────────────────────────────
# softmax_inplace_vec(float *x, int n)
# a0 = x (4 floats), a1 = n (4)
# standard max-subtract then exp+normalize
# ─────────────────────────────────────────────────────────────────────
.globl softmax_inplace_vec
softmax_inplace_vec:
    addi    sp, sp, -16
    sw      ra, 12(sp)

    mv      t0, a0
    li      t1, 4

    # find max
    flw     ft0, 0(t0)          # max = x[0]
    flw     ft1, 4(t0)
    flw     ft2, 8(t0)
    flw     ft3, 12(t0)
    fmax.s  ft0, ft0, ft1
    fmax.s  ft0, ft0, ft2
    fmax.s  ft0, ft0, ft3       # ft0 = max

    # exp(x[i] - max), accumulate sum
    fmv.s   ft4, ft0            # save max
    flw     ft1, 0(t0)
    fsub.s  ft1, ft1, ft4
    call    expf
    fsw     fa0, 0(t0)
    fmv.s   ft5, fa0            # sum = exp0

    flw     ft1, 4(t0)
    fsub.s  fa0, ft1, ft4
    call    expf
    fsw     fa0, 4(t0)
    fadd.s  ft5, ft5, fa0

    flw     ft1, 8(t0)
    fsub.s  fa0, ft1, ft4
    call    expf
    fsw     fa0, 8(t0)
    fadd.s  ft5, ft5, fa0

    flw     ft1, 12(t0)
    fsub.s  fa0, ft1, ft4
    call    expf
    fsw     fa0, 12(t0)
    fadd.s  ft5, ft5, fa0      # ft5 = total sum

    # divide each by sum
    flw     ft1, 0(t0)
    fdiv.s  ft1, ft1, ft5
    fsw     ft1, 0(t0)

    flw     ft1, 4(t0)
    fdiv.s  ft1, ft1, ft5
    fsw     ft1, 4(t0)

    flw     ft1, 8(t0)
    fdiv.s  ft1, ft1, ft5
    fsw     ft1, 8(t0)

    flw     ft1, 12(t0)
    fdiv.s  ft1, ft1, ft5
    fsw     ft1, 12(t0)

    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret


# ─────────────────────────────────────────────────────────────────────
# test_fc_softmax_vec(const float *takelast_out)
# a0 = 64-float input from takelast
# runs fc then softmax, stores in logits_buf and probs_buf
# ─────────────────────────────────────────────────────────────────────
.globl test_fc_softmax_vec
test_fc_softmax_vec:
    addi    sp, sp, -16
    sw      ra, 12(sp)

    # fc layer
    la      a1, logits_buf
    call    fc_layer_vec

    # copy logits to probs_buf then softmax
    la      t0, logits_buf
    la      t1, probs_buf
    lw      t2, 0(t0)
    sw      t2, 0(t1)
    lw      t2, 4(t0)
    sw      t2, 4(t1)
    lw      t2, 8(t0)
    sw      t2, 8(t1)
    lw      t2, 12(t0)
    sw      t2, 12(t1)

    la      a0, probs_buf
    li      a1, 4
    call    softmax_inplace_vec

    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret
