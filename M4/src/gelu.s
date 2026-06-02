# gelu.s
# GELU activation - applied in-place over SEQ_LEN * D_MODEL = 262144 elements
# Since RVV can't do tanh natively, we call a scalar tanh helper per element.
# Vectorization here covers the multiplications around tanh, not tanh itself.

# GELU(x) = 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))

.section .data
.align 4
gelu_half:      .float 0.5
gelu_one:       .float 1.0
gelu_coeff:     .float 0.7978845608    # sqrt(2/pi)
gelu_cubic:     .float 0.044715

.section .bss
.align 4
gelu_buf:   .space 4096 * 64 * 4      # SEQ_LEN * D_MODEL floats

.section .text

# ─────────────────────────────────────────────────────────────────────
# gelu_inplace_vec(float *x, int n)
# a0 = ptr to array, a1 = n
# Scalar loop — tanh has no RVV equivalent, so we compute element-wise
# but keep the structure ready for any vectorizable parts
# ─────────────────────────────────────────────────────────────────────
.globl gelu_inplace_vec
gelu_inplace_vec:
    addi    sp, sp, -16
    sw      ra, 12(sp)
    sw      s0, 8(sp)
    sw      s1, 4(sp)

    mv      s0, a0              # s0 = x ptr
    mv      s1, a1              # s1 = n

    flw     ft3, gelu_half, t0
    flw     ft4, gelu_one, t0
    flw     ft5, gelu_coeff, t0
    flw     ft6, gelu_cubic, t0

.Lgelu_loop:
    beqz    s1, .Lgelu_done

    flw     fa0, 0(s0)          # v = x[i]

    # compute v^3 = v * v * v
    fmul.s  ft0, fa0, fa0       # v^2
    fmul.s  ft0, ft0, fa0       # v^3

    # compute 0.044715 * v^3
    fmul.s  ft0, ft0, ft6

    # compute v + 0.044715 * v^3
    fadd.s  ft0, fa0, ft0

    # compute 0.7978845608 * (v + 0.044715 * v^3)
    fmul.s  fa0, ft0, ft5

    # tanh(arg) — call C scalar tanh
    call    tanhf               # fa0 = tanhf(fa0)

    # 1 + tanh(...)
    fadd.s  ft0, ft4, fa0

    # reload x[i] (fa0 was clobbered by tanhf)
    flw     fa0, 0(s0)

    # 0.5 * x[i] * (1 + tanh(...))
    fmul.s  ft0, fa0, ft0
    fmul.s  ft0, ft3, ft0

    # store back
    fsw     ft0, 0(s0)

    addi    s0, s0, 4
    addi    s1, s1, -1
    j       .Lgelu_loop

.Lgelu_done:
    lw      s1, 4(sp)
    lw      s0, 8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret


# ─────────────────────────────────────────────────────────────────────
# test_gelu_vec(float *s4d_ref_buf, int n)
# Caller loads s4d output into s4d_ref_buf, then calls this.
# We apply gelu in-place and store result in gelu_buf for inspection.
# a0 = input buffer (s4d output already loaded), a1 = n
# ─────────────────────────────────────────────────────────────────────
.globl test_gelu_vec
test_gelu_vec:
    addi    sp, sp, -16
    sw      ra, 12(sp)

    # copy input into gelu_buf first so we don't clobber caller's data
    la      a2, gelu_buf
    mv      t0, a1
    mv      t1, a0
    mv      t2, a2

.Lgelu_copy:
    beqz    t0, .Lgelu_copy_done
    vsetvli t3, t0, e32, m1, ta, ma
    vle32.v v0, (t1)
    vse32.v v0, (t2)
    slli    t4, t3, 2
    add     t1, t1, t4
    add     t2, t2, t4
    sub     t0, t0, t3
    j       .Lgelu_copy

.Lgelu_copy_done:
    # apply gelu in-place on gelu_buf
    la      a0, gelu_buf
    # a1 already has n
    call    gelu_inplace_vec

    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret
    