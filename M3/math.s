# math.s - float32 math routines using minimax polynomial approximations
# All functions: argument in fa0, result in fa0
# No external dependencies

.section .rodata
.align 2

# exp constants
exp_c1:      .float  0.693147182       # ln2
exp_c2:      .float  1.442695041       # 1/ln2
exp_p0:      .float  1.0
exp_p1:      .float  1.0
exp_p2:      .float  0.499999970
exp_p3:      .float  0.166666582
exp_p4:      .float  0.041666430
exp_p5:      .float  0.008333383
exp_p6:      .float  0.001388676
exp_maxarg:  .float  88.0
exp_minarg:  .float -88.0

# tanh/gelu constants
tanh_one:    .float  1.0
tanh_two:    .float  2.0

# sin/cos constants
pi:          .float  3.14159265358979
two_pi:      .float  6.28318530717959
half_pi:     .float  1.57079632679490
inv_two_pi:  .float  0.15915494309190

# sin minimax coeffs
sin_p3:      .float -0.16666666666667
sin_p5:      .float  0.00833333333333
sin_p7:      .float -0.00019841269841
sin_p9:      .float  0.00000275573192

# cos minimax coeffs
cos_p2:      .float -0.50000000000000
cos_p4:      .float  0.04166666666667
cos_p6:      .float -0.00138888888889
cos_p8:      .float  0.00002480158730

float_one:   .float  1.0

.section .text

# ── my_expf ──────────────────────────────────────────────────────────
.globl my_expf
my_expf:
    addi sp, sp, -16
    sw   ra,  0(sp)
    fsw  fs0, 4(sp)
    fsw  fs1, 8(sp)
    sw   s0,  12(sp)

    # clamp
    la   a0, exp_maxarg
    flw  fs0, 0(a0)
    flt.s a1, fs0, fa0
    beqz a1, 1f
    fmv.s fa0, fs0
1:  la   a0, exp_minarg
    flw  fs0, 0(a0)
    flt.s a1, fa0, fs0
    beqz a1, 2f
    fmv.s fa0, fs0
2:
    # n = round(x / ln2)
    la   a0, exp_c2
    flw  fs0, 0(a0)
    fmul.s fa1, fa0, fs0
    fcvt.w.s s0, fa1, rne

    # r = x - n*ln2
    fcvt.s.w fa1, s0
    la   a0, exp_c1
    flw  fs0, 0(a0)
    fmul.s fa2, fa1, fs0
    fsub.s fs1, fa0, fa2       # fs1 = r

    # Horner polynomial for e^r
    fmv.s fa0, fs1

    la   a0, exp_p6
    flw  fa2, 0(a0)
    fmul.s fa2, fa2, fa0

    la   a0, exp_p5
    flw  fa3, 0(a0)
    fadd.s fa2, fa2, fa3
    fmul.s fa2, fa2, fa0

    la   a0, exp_p4
    flw  fa3, 0(a0)
    fadd.s fa2, fa2, fa3
    fmul.s fa2, fa2, fa0

    la   a0, exp_p3
    flw  fa3, 0(a0)
    fadd.s fa2, fa2, fa3
    fmul.s fa2, fa2, fa0

    la   a0, exp_p2
    flw  fa3, 0(a0)
    fadd.s fa2, fa2, fa3
    fmul.s fa2, fa2, fa0

    la   a0, exp_p1
    flw  fa3, 0(a0)
    fadd.s fa2, fa2, fa3
    fmul.s fa2, fa2, fa0

    la   a0, exp_p0
    flw  fa3, 0(a0)
    fadd.s fa0, fa2, fa3

    # scale by 2^n via IEEE bit trick
    addi s0, s0, 127
    slli s0, s0, 23
    fmv.w.x fa1, s0
    fmul.s fa0, fa0, fa1

    lw   ra,  0(sp)
    flw  fs0, 4(sp)
    flw  fs1, 8(sp)
    lw   s0,  12(sp)
    addi sp, sp, 16
    ret

# ── my_tanhf ─────────────────────────────────────────────────────────
.globl my_tanhf
my_tanhf:
    addi sp, sp, -4
    sw   ra, 0(sp)

    la   a0, tanh_two
    flw  fa1, 0(a0)
    fmul.s fa0, fa0, fa1       # 2x
    call my_expf               # e^2x

    la   a0, tanh_one
    flw  fa1, 0(a0)
    fsub.s fa2, fa0, fa1       # e^2x - 1
    fadd.s fa0, fa0, fa1       # e^2x + 1
    fdiv.s fa0, fa2, fa0

    lw   ra, 0(sp)
    addi sp, sp, 4
    ret

# ── my_cosf ──────────────────────────────────────────────────────────
.globl my_cosf
my_cosf:
    addi sp, sp, -16
    sw   ra,  0(sp)
    fsw  fs0, 4(sp)
    fsw  fs1, 8(sp)
    sw   s0,  12(sp)

    # range reduce to [-pi, pi]
    la   a0, inv_two_pi
    flw  fa1, 0(a0)
    fmul.s fa1, fa0, fa1
    fcvt.w.s s0, fa1, rne
    fcvt.s.w fa1, s0
    la   a0, two_pi
    flw  fa2, 0(a0)
    fmul.s fa2, fa1, fa2
    fsub.s fa0, fa0, fa2

    li   s0, 0
    la   a0, half_pi
    flw  fs0, 0(a0)

    flt.s a1, fs0, fa0
    beqz a1, cos_check_neg
    la   a0, pi
    flw  fa1, 0(a0)
    fsub.s fa0, fa1, fa0
    li   s0, 1
    j cos_poly

cos_check_neg:
    fneg.s fa1, fs0
    flt.s a1, fa0, fa1
    beqz a1, cos_poly
    la   a0, pi
    flw  fa1, 0(a0)
    fneg.s fa1, fa1
    fsub.s fa0, fa1, fa0
    li   s0, 1

cos_poly:
    fmul.s fs1, fa0, fa0

    la   a0, cos_p8
    flw  fa1, 0(a0)
    la   a0, cos_p6
    flw  fa2, 0(a0)
    fmadd.s fa1, fa1, fs1, fa2
    la   a0, cos_p4
    flw  fa2, 0(a0)
    fmadd.s fa1, fa1, fs1, fa2
    la   a0, cos_p2
    flw  fa2, 0(a0)
    fmadd.s fa1, fa1, fs1, fa2
    la   a0, float_one
    flw  fa2, 0(a0)
    fmadd.s fa0, fa1, fs1, fa2

    beqz s0, cos_done
    fneg.s fa0, fa0
cos_done:
    lw   ra,  0(sp)
    flw  fs0, 4(sp)
    flw  fs1, 8(sp)
    lw   s0,  12(sp)
    addi sp, sp, 16
    ret

# ── my_sinf ──────────────────────────────────────────────────────────
.globl my_sinf
my_sinf:
    addi sp, sp, -16
    sw   ra,  0(sp)
    fsw  fs0, 4(sp)
    fsw  fs1, 8(sp)
    sw   s0,  12(sp)

    la   a0, inv_two_pi
    flw  fa1, 0(a0)
    fmul.s fa1, fa0, fa1
    fcvt.w.s s0, fa1, rne
    fcvt.s.w fa1, s0
    la   a0, two_pi
    flw  fa2, 0(a0)
    fmul.s fa2, fa1, fa2
    fsub.s fa0, fa0, fa2

    fmul.s fs1, fa0, fa0
    fmv.s  fs0, fa0

    la   a0, sin_p9
    flw  fa1, 0(a0)
    la   a0, sin_p7
    flw  fa2, 0(a0)
    fmadd.s fa1, fa1, fs1, fa2
    la   a0, sin_p5
    flw  fa2, 0(a0)
    fmadd.s fa1, fa1, fs1, fa2
    la   a0, sin_p3
    flw  fa2, 0(a0)
    fmadd.s fa1, fa1, fs1, fa2
    la   a0, float_one
    flw  fa2, 0(a0)
    fmadd.s fa1, fa1, fs1, fa2
    fmul.s fa0, fa1, fs0

    lw   ra,  0(sp)
    flw  fs0, 4(sp)
    flw  fs1, 8(sp)
    lw   s0,  12(sp)
    addi sp, sp, 16
    ret
