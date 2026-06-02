# math.s
# Transcendental math routines: expf, sinf, cosf, tanhf
#
# sinf and cosf have NO subroutine calls -- polynomials fully inlined.
# This eliminates all nested call/return issues.
#
# Polynomial sign analysis for cos_poly inline:
#   fnmsub.s ft0, ft4, ft0, ft1  means ft0 = ft1 - ft4*ft0
#   Starting from c3, chaining gives:
#     ft0 = c2 - r^2*c3
#     ft0 = c1 - r^2*(c2-r^2*c3)
#     ft0 = 0.5 - r^2*(c1-...)
#     ft0 = 1.0 - r^2*(0.5-...) = cos(r)   [positive for small r]
#   So after chain: ft0 = cos(r), fa0 = ft0 for cos, fneg for -cos
#
# Polynomial sign analysis for sin_poly inline:
#   Starting from c3, chaining gives:
#     ft0 = c2 - r^2*c3
#     ft0 = c1 - r^2*(c2-r^2*c3)
#     ft0 = 1.0 - r^2*(c1-...)
#   Then fa0 = r * ft0 = sin(r), fneg for -sin(r)

.section .text

# ============================================================
# expf: e^x  (no calls, straight line)
# argument: fa0=x, return: fa0=e^x
# ============================================================
.global expf
expf:
    lui     a0, %hi(expf_consts)
    addi    a0, a0, %lo(expf_consts)

    flw     ft1, 0(a0)          # 88.0
    flw     ft2, 4(a0)          # -87.0
    flt.s   t0, ft1, fa0
    bne     t0, x0, expf_overflow
    flt.s   t0, fa0, ft2
    bne     t0, x0, expf_underflow

    flw     ft3, 8(a0)          # 1/ln2
    flw     ft4, 12(a0)         # ln2_hi
    flw     ft5, 16(a0)         # ln2_lo
    flw     ft1, 20(a0)         # 0.5

    fmul.s  ft0, fa0, ft3       # x/ln2
    fadd.s  ft0, ft0, ft1       # x/ln2 + 0.5
    fcvt.w.s t1, ft0, rdn       # n (integer)
    fcvt.s.w ft0, t1            # (float)n

    fmul.s  ft1, ft0, ft4       # n*ln2_hi
    fmul.s  ft2, ft0, ft5       # n*ln2_lo
    fsub.s  ft1, fa0, ft1       # x - n*ln2_hi
    fsub.s  ft1, ft1, ft2       # r = x - n*ln2

    flw     ft2, 24(a0)         # c6
    flw     ft3, 28(a0)         # c5
    flw     ft4, 32(a0)         # c4
    flw     ft5, 36(a0)         # c3
    fmadd.s ft2, ft2, ft1, ft3  # c6*r+c5
    flw     ft3, 40(a0)         # c2
    fmadd.s ft2, ft2, ft1, ft4  # *r+c4
    flw     ft4, 44(a0)         # c1
    fmadd.s ft2, ft2, ft1, ft5  # *r+c3
    fmadd.s ft2, ft2, ft1, ft3  # *r+c2
    fmadd.s ft2, ft2, ft1, ft4  # *r+c1
    fmadd.s ft2, ft2, ft1, ft1  # r*(poly+1)
    flw     ft3, 48(a0)         # 1.0
    fadd.s  ft2, ft2, ft3       # e^r

    addi    t1, t1, 127
    slli    t1, t1, 23
    fmv.w.x ft3, t1             # 2^n
    fmul.s  fa0, ft2, ft3       # e^x
    ret

expf_overflow:
    flw     fa0, 52(a0)         # +inf
    ret
expf_underflow:
    fmv.w.x fa0, x0             # 0.0
    ret


# ============================================================
# sinf: sin(x)  (NO calls -- poly inlined for each quadrant)
#
# Quadrant dispatch:
#   q0: sin(r)    q1: cos(r)    q2: -sin(r)    q3: -cos(r)
#
# argument: fa0=x, return: fa0=sin(x)
# clobbers: ft0-ft9, t0, t1, t2 (all caller-saved)
# ============================================================
.global sinf
sinf:
    lui     t2, %hi(trig_consts)
    addi    t2, t2, %lo(trig_consts)
    flw     ft8, 0(t2)          # 2/pi
    flw     ft9, 4(t2)          # pi/2
    flw     ft7, 8(t2)          # 0.5

    fmul.s  ft0, fa0, ft8       # x*(2/pi)
    fadd.s  ft0, ft0, ft7       # + 0.5
    fcvt.w.s t0, ft0, rdn       # n
    fcvt.s.w ft0, t0

    fmul.s  ft1, ft0, ft9       # n*(pi/2)
    fsub.s  ft6, fa0, ft1       # r = x - n*(pi/2)

    andi    t1, t0, 3           # quadrant = n & 3

    li      t0, 1
    beq     t1, t0, sinf_q1
    li      t0, 2
    beq     t1, t0, sinf_q2
    li      t0, 3
    beq     t1, t0, sinf_q3
    # q0: sin(r)

sinf_sin:
    # sin_poly(ft6): r*(1 - r^2*(c1 - r^2*(c2 - r^2*c3)))
    lui     t0, %hi(sin_coeffs)
    addi    t0, t0, %lo(sin_coeffs)
    flw     ft0, 0(t0)          # c3
    flw     ft1, 4(t0)          # c2
    flw     ft2, 8(t0)          # c1
    flw     ft3, 12(t0)         # 1.0
    fmul.s  ft4, ft6, ft6       # r^2
    fnmsub.s ft0, ft4, ft0, ft1 # c2 - r^2*c3
    fnmsub.s ft0, ft4, ft0, ft2 # c1 - r^2*(...)
    fnmsub.s ft0, ft4, ft0, ft3 # 1  - r^2*(...)
    fmul.s  fa0, ft6, ft0       # r*(1-r^2*(...)) = sin(r)
    ret

sinf_q1:                        # cos(r)
    lui     t0, %hi(cos_coeffs)
    addi    t0, t0, %lo(cos_coeffs)
    flw     ft0, 0(t0)          # c3
    flw     ft1, 4(t0)          # c2
    flw     ft2, 8(t0)          # c1
    flw     ft3, 12(t0)         # 0.5
    flw     ft5, 16(t0)         # 1.0
    fmul.s  ft4, ft6, ft6       # r^2
    fnmsub.s ft0, ft4, ft0, ft1 # c2 - r^2*c3
    fnmsub.s ft0, ft4, ft0, ft2 # c1 - r^2*(...)
    fnmsub.s ft0, ft4, ft0, ft3 # 0.5 - r^2*(...)
    fnmsub.s ft0, ft4, ft0, ft5 # 1.0 - r^2*(...) = cos(r)
    fmv.s   fa0, ft0
    ret

sinf_q2:                        # -sin(r)
    lui     t0, %hi(sin_coeffs)
    addi    t0, t0, %lo(sin_coeffs)
    flw     ft0, 0(t0)
    flw     ft1, 4(t0)
    flw     ft2, 8(t0)
    flw     ft3, 12(t0)
    fmul.s  ft4, ft6, ft6
    fnmsub.s ft0, ft4, ft0, ft1
    fnmsub.s ft0, ft4, ft0, ft2
    fnmsub.s ft0, ft4, ft0, ft3
    fmul.s  fa0, ft6, ft0       # sin(r)
    fneg.s  fa0, fa0            # -sin(r)
    ret

sinf_q3:                        # -cos(r)
    lui     t0, %hi(cos_coeffs)
    addi    t0, t0, %lo(cos_coeffs)
    flw     ft0, 0(t0)
    flw     ft1, 4(t0)
    flw     ft2, 8(t0)
    flw     ft3, 12(t0)
    flw     ft5, 16(t0)
    fmul.s  ft4, ft6, ft6
    fnmsub.s ft0, ft4, ft0, ft1
    fnmsub.s ft0, ft4, ft0, ft2
    fnmsub.s ft0, ft4, ft0, ft3
    fnmsub.s ft0, ft4, ft0, ft5 # cos(r)
    fneg.s  fa0, ft0            # -cos(r)
    ret


# ============================================================
# cosf: cos(x)  (NO calls -- poly inlined for each quadrant)
#
# Quadrant dispatch:
#   q0: cos(r)    q1: -sin(r)    q2: -cos(r)    q3: sin(r)
#
# argument: fa0=x, return: fa0=cos(x)
# ============================================================
.global cosf
cosf:
    lui     t2, %hi(trig_consts)
    addi    t2, t2, %lo(trig_consts)
    flw     ft8, 0(t2)
    flw     ft9, 4(t2)
    flw     ft7, 8(t2)

    fmul.s  ft0, fa0, ft8
    fadd.s  ft0, ft0, ft7
    fcvt.w.s t0, ft0, rdn
    fcvt.s.w ft0, t0

    fmul.s  ft1, ft0, ft9
    fsub.s  ft6, fa0, ft1       # r

    andi    t1, t0, 3

    li      t0, 1
    beq     t1, t0, cosf_q1
    li      t0, 2
    beq     t1, t0, cosf_q2
    li      t0, 3
    beq     t1, t0, cosf_q3
    # q0: cos(r)

cosf_cos:
    lui     t0, %hi(cos_coeffs)
    addi    t0, t0, %lo(cos_coeffs)
    flw     ft0, 0(t0)
    flw     ft1, 4(t0)
    flw     ft2, 8(t0)
    flw     ft3, 12(t0)
    flw     ft5, 16(t0)
    fmul.s  ft4, ft6, ft6
    fnmsub.s ft0, ft4, ft0, ft1
    fnmsub.s ft0, ft4, ft0, ft2
    fnmsub.s ft0, ft4, ft0, ft3
    fnmsub.s ft0, ft4, ft0, ft5 # cos(r)
    fmv.s   fa0, ft0
    ret

cosf_q1:                        # -sin(r)
    lui     t0, %hi(sin_coeffs)
    addi    t0, t0, %lo(sin_coeffs)
    flw     ft0, 0(t0)
    flw     ft1, 4(t0)
    flw     ft2, 8(t0)
    flw     ft3, 12(t0)
    fmul.s  ft4, ft6, ft6
    fnmsub.s ft0, ft4, ft0, ft1
    fnmsub.s ft0, ft4, ft0, ft2
    fnmsub.s ft0, ft4, ft0, ft3
    fmul.s  fa0, ft6, ft0       # sin(r)
    fneg.s  fa0, fa0            # -sin(r)
    ret

cosf_q2:                        # -cos(r)
    lui     t0, %hi(cos_coeffs)
    addi    t0, t0, %lo(cos_coeffs)
    flw     ft0, 0(t0)
    flw     ft1, 4(t0)
    flw     ft2, 8(t0)
    flw     ft3, 12(t0)
    flw     ft5, 16(t0)
    fmul.s  ft4, ft6, ft6
    fnmsub.s ft0, ft4, ft0, ft1
    fnmsub.s ft0, ft4, ft0, ft2
    fnmsub.s ft0, ft4, ft0, ft3
    fnmsub.s ft0, ft4, ft0, ft5 # cos(r)
    fneg.s  fa0, ft0            # -cos(r)
    ret

cosf_q3:                        # sin(r)
    lui     t0, %hi(sin_coeffs)
    addi    t0, t0, %lo(sin_coeffs)
    flw     ft0, 0(t0)
    flw     ft1, 4(t0)
    flw     ft2, 8(t0)
    flw     ft3, 12(t0)
    fmul.s  ft4, ft6, ft6
    fnmsub.s ft0, ft4, ft0, ft1
    fnmsub.s ft0, ft4, ft0, ft2
    fnmsub.s ft0, ft4, ft0, ft3
    fmul.s  fa0, ft6, ft0       # sin(r)
    ret


# ============================================================
# tanhf: tanh(x) = (e^2x-1)/(e^2x+1), clamped for |x|>9
# calls expf -- saves ra
# ============================================================
.global tanhf
tanhf:
    addi    sp, sp, -4
    sw      ra, 0(sp)

    lui     a0, %hi(tanh_consts)
    addi    a0, a0, %lo(tanh_consts)
    flw     ft1, 0(a0)          # 9.0
    flw     ft2, 4(a0)          # -9.0
    flw     ft3, 8(a0)          # 2.0

    flt.s   t0, ft1, fa0
    bne     t0, x0, tanh_pos_one
    flt.s   t0, fa0, ft2
    bne     t0, x0, tanh_neg_one

    fmul.s  fa0, fa0, ft3       # 2*x
    call    expf                 # e^(2x)

    # reload 1.0 after expf (ft regs clobbered)
    lui     a0, %hi(tanh_consts)
    addi    a0, a0, %lo(tanh_consts)
    flw     ft4, 12(a0)         # 1.0

    fsub.s  ft0, fa0, ft4       # e^2x - 1
    fadd.s  ft1, fa0, ft4       # e^2x + 1
    fdiv.s  fa0, ft0, ft1

    lw      ra, 0(sp)
    addi    sp, sp, 4
    ret

tanh_pos_one:
    flw     fa0, 12(a0)
    lw      ra, 0(sp)
    addi    sp, sp, 4
    ret

tanh_neg_one:
    flw     fa0, 16(a0)
    lw      ra, 0(sp)
    addi    sp, sp, 4
    ret


# ============================================================
# .data
# ============================================================
.data

expf_consts:
    .float  88.0                    # +0  overflow threshold
    .float  -87.0                   # +4  underflow threshold
    .float  1.4426950408889634      # +8  1/ln2
    .float  0.6931471805599453      # +12 ln2_hi
    .float  2.319046e-10            # +16 ln2_lo
    .float  0.5                     # +20
    # Polynomial coefficients for e^r via: result = r*(poly+1) + 1
    # poly = (((((c6*r+c5)*r+c4)*r+c3)*r+c2)*r+c1)
    # For this to equal e^r: poly = r/2 + r^2/6 + r^3/24 + r^4/120 + r^5/720
    # So c1=0, c2=1/2, c3=1/6, c4=1/24, c5=1/120, c6=1/720
    .float  1.3888888888888889e-3   # +24 c6 = 1/720  = 1/6!
    .float  8.3333333333333333e-3   # +28 c5 = 1/120  = 1/5!
    .float  4.1666666666666667e-2   # +32 c4 = 1/24   = 1/4!
    .float  1.6666666666666666e-1   # +36 c3 = 1/6    = 1/3!
    .float  5.0000000000000000e-1   # +40 c2 = 1/2    = 1/2!
    .float  0.0000000000000000e+0   # +44 c1 = 0      (constant term of poly is 0)
    .float  1.0                     # +48 for fadd 1.0 at end
    .word   0x7F800000              # +52 +inf

trig_consts:
    .float  0.6366197723675814      # 2/pi
    .float  1.5707963267948966      # pi/2
    .float  0.5


sin_coeffs:
    .float  1.9841269841269841e-4   # c3 = 1/5040 = 1/7!
    .float  8.3333333333333333e-3   # c2 = 1/120  = 1/5!
    .float  1.6666666666666666e-1   # c1 = 1/6    = 1/3!
    .float  1.0                     # 1.0

# cos(r) ~ 1 - r^2*(0.5 - r^2*(c1 - r^2*(c2 - r^2*c3)))
cos_coeffs:
    .float  2.4801587301587302e-5   # c3
    .float  1.3888888888888889e-3   # c2
    .float  4.1666666666666667e-2   # c1
    .float  5.0000000000000000e-1   # 0.5
    .float  1.0                     # 1.0

tanh_consts:
    .float  9.0
    .float  -9.0
    .float  2.0
    .float  1.0
    .float  -1.0
    