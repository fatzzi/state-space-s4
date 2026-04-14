# =============================================================================
# uproject.s — Input Projection (UProject) Layer
# =============================================================================
# void uproject_layer(const float *in, float *out)
#
# For every position t in [0, SEQ_LEN] and feature o in [0, D_MODEL]:
#   out[t * D_MODEL + o] = uproject_b[o] + in[t] * uproject_w[o]
#
# This is a broadcast linear layer: a single scalar in[t] is projected to a
# D_MODEL-dimensional vector using shared weight/bias vectors.
#
# Dimensions (compile-time constants embedded as immediates):
#   SEQ_LEN = 4096
#   D_MODEL  = 64
#
# Register ABI:
#   a0  = in        (float*, length SEQ_LEN)
#   a1  = out       (float*, length SEQ_LEN * D_MODEL)
#
# Outer loop (over t):
#   s0  = in   base
#   s1  = out  base
#   s2  = t (outer counter)
#   s3  = SEQ_LEN
#   ft0 = in[t]   — scalar, broadcast across inner loop
#
# Inner loop (over o):
#   s4  = o (inner counter)
#   s5  = D_MODEL
#   s6  = base of uproject_w
#   s7  = base of uproject_b
#   ft1 = uproject_w[o]
#   ft2 = uproject_b[o]
#   ft3 = ft0 * ft1   (in[t] * w[o])
#   ft4 = ft3 + ft2   (result)
#
# Addressing:
#   &in[t]              = s0 + t*4
#   &out[t*D_MODEL + o] = s1 + (t*64 + o)*4
#                       = s1 + t*256 + o*4     (64*4 = 256 bytes per row)
#   &uproject_w[o]      = s6 + o*4
#   &uproject_b[o]      = s7 + o*4
# =============================================================================

    .section .text
    .globl   uproject_layer
    .type    uproject_layer, @function

uproject_layer:
    # ── prologue (save s0-s7, ra) ─────────────────────────────────────────────
    addi    sp, sp, -40
    sw      ra, 36(sp)
    sw      s0, 32(sp)
    sw      s1, 28(sp)
    sw      s2, 24(sp)
    sw      s3, 20(sp)
    sw      s4, 16(sp)
    sw      s5, 12(sp)
    sw      s6,  8(sp)
    sw      s7,  4(sp)

    mv      s0, a0              # s0 = in
    mv      s1, a1              # s1 = out

    la      s6, uproject_w      # s6 = &uproject_w[0]
    la      s7, uproject_b      # s7 = &uproject_b[0]

    li      s3, 4096            # SEQ_LEN
    li      s5, 64              # D_MODEL

    li      s2, 0               # t = 0

uproject_outer:                 # for t in [0, SEQ_LEN)
    bge     s2, s3, uproject_done

    # ── load scalar in[t] into ft0 ───────────────────────────────────────────
    slli    t0, s2, 2           # t0 = t * 4
    add     t0, s0, t0          # t0 = &in[t]
    flw     ft0, 0(t0)          # ft0 = in[t]

    # ── compute row base in out: out_row = s1 + t * 256 ──────────────────────
    # 256 = D_MODEL * sizeof(float) = 64 * 4
    slli    t1, s2, 8           # t1 = t * 256  (t << 8)
    add     t1, s1, t1          # t1 = &out[t * D_MODEL]

    # ── inner loop: for o in [0, D_MODEL) ────────────────────────────────────
    li      s4, 0               # o = 0

uproject_inner:
    bge     s4, s5, uproject_next_t

    # load w[o] and b[o]
    slli    t2, s4, 2           # t2 = o * 4
    add     t3, s6, t2          # t3 = &uproject_w[o]
    add     t4, s7, t2          # t4 = &uproject_b[o]
    flw     ft1, 0(t3)          # ft1 = uproject_w[o]
    flw     ft2, 0(t4)          # ft2 = uproject_b[o]

    # result = b[o] + in[t] * w[o]
    fmul.s  ft3, ft0, ft1       # ft3 = in[t] * w[o]
    fadd.s  ft4, ft3, ft2       # ft4 = in[t]*w[o] + b[o]

    # store to out[t*D_MODEL + o]
    add     t5, t1, t2          # t5 = &out[t*D_MODEL + o]
    fsw     ft4, 0(t5)

    addi    s4, s4, 1           # o++
    j       uproject_inner

uproject_next_t:
    addi    s2, s2, 1           # t++
    j       uproject_outer

uproject_done:
    # ── epilogue ──────────────────────────────────────────────────────────────
    lw      s7,  4(sp)
    lw      s6,  8(sp)
    lw      s5, 12(sp)
    lw      s4, 16(sp)
    lw      s3, 20(sp)
    lw      s2, 24(sp)
    lw      s1, 28(sp)
    lw      s0, 32(sp)
    lw      ra, 36(sp)
    addi    sp, sp, 40
    ret

    .size   uproject_layer, .-uproject_layer