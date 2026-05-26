

# math.s
# Scalar transcendental functions: expf, sinf, cosf, tanhf
#
# All arguments passed in fa0, return value in fa0 (standard RISC-V F ABI).
# sinf and cosf are call-free — every polynomial is inlined per quadrant,
# so they never touch ra and never need a stack frame.

.section .text

# ============================================================
# expf: compute e^x for single-precision float
#
# Strategy — range reduction then minimax polynomial:
#
#   Every real number x can be written as:
#       x = n*ln2 + r,   where n is an integer and |r| <= ln2/2
#
#   This lets us split the problem:
#       e^x = e^(n*ln2 + r) = 2^n * e^r
#
#   2^n is exact in IEEE-754: just add n to the exponent field.
#   e^r only needs a short polynomial because |r| is tiny (~0.35).
#
#   We find n by:
#       n = floor(x / ln2 + 0.5)   <- the +0.5 rounds to nearest integer
#   Then recover r:
#       r = x - n*ln2
#   (split into ln2_hi + ln2_lo to preserve precision in the subtraction)
#
#   Polynomial for e^r (Horner form):
#       e^r ≈ 1 + r + r^2/2! + r^3/3! + r^4/4! + r^5/5! + r^6/6!
#   Rearranged so one fmadd chain computes the inner part,
#   then we add 1.0 at the end.
#
#   Guard rails: clamp to +inf / 0.0 before touching the polynomial
#   so we never feed out-of-range r into it.
# ============================================================
.global expf
expf:
    lui     a0, %hi(expf_consts)
    addi    a0, a0, %lo(expf_consts)

    flw     ft1, 0(a0)              # overflow  threshold: +88.0  (e^88 ~ FLT_MAX)
    flw     ft2, 4(a0)              # underflow threshold: -87.0  (e^-87 ~ FLT_MIN)
    flt.s   t0, ft1, fa0            # t0 = (x > 88.0)
    bne     t0, x0, expf_overflow
    flt.s   t0, fa0, ft2            # t0 = (x < -87.0)
    bne     t0, x0, expf_underflow

    flw     ft3, 8(a0)              # 1/ln2  — used to map x into n
    flw     ft4, 12(a0)             # ln2_hi — high  bits of ln2 for accurate r
    flw     ft5, 16(a0)             # ln2_lo — low   bits of ln2 (error correction)
    flw     ft1, 20(a0)             # 0.5    — bias so floor() rounds to nearest

    fmul.s  ft0, fa0, ft3           # x * (1/ln2)        = x/ln2
    fadd.s  ft0, ft0, ft1           # x/ln2 + 0.5        (shifts floor → round)
    fcvt.w.s t1, ft0, rdn           # n = (int)floor(x/ln2 + 0.5)
    fcvt.s.w ft0, t1                # cast n back to float for the subtraction

    fmul.s  ft1, ft0, ft4           # n * ln2_hi
    fmul.s  ft2, ft0, ft5           # n * ln2_lo
    fsub.s  ft1, fa0, ft1           # x - n*ln2_hi       (first cancellation)
    fsub.s  ft1, ft1, ft2           # r = x - n*ln2      (corrected residual)

    # Horner evaluation of the degree-6 Taylor series for e^r - 1:
    #   poly = c6
    #   poly = poly*r + c5   →  c6*r + c5
    #   poly = poly*r + c4   →  c6*r^2 + c5*r + c4
    #   ... continuing gives coefficients 1/6! down to 1/1!
    # At the end: e^r ≈ poly*r + 1   (the *r folds in the r^1 term)
    flw     ft2, 24(a0)             # c6 = 1/720
    flw     ft3, 28(a0)             # c5 = 1/120
    flw     ft4, 32(a0)             # c4 = 1/24
    flw     ft5, 36(a0)             # c3 = 1/6
    fmadd.s ft2, ft2, ft1, ft3      # c6*r + c5
    flw     ft3, 40(a0)             # c2 = 1/2
    fmadd.s ft2, ft2, ft1, ft4      # (c6*r+c5)*r + c4
    flw     ft4, 44(a0)             # c1 = 0  (no r^1 coefficient separately)
    fmadd.s ft2, ft2, ft1, ft5      # (...)*r + c3
    fmadd.s ft2, ft2, ft1, ft3      # (...)*r + c2
    fmadd.s ft2, ft2, ft1, ft4      # (...)*r + c1   (adds 0, keeps form clean)
    fmadd.s ft2, ft2, ft1, ft1      # (...)*r + r    = r*(poly+1), absorbs the r factor
    flw     ft3, 48(a0)             # 1.0
    fadd.s  ft2, ft2, ft3           # r*(poly+1) + 1 = e^r

    # Scale by 2^n: IEEE-754 stores the exponent biased by 127.
    # Adding n to the biased exponent multiplies the value by 2^n exactly.
    addi    t1, t1, 127             # biased exponent = n + 127
    slli    t1, t1, 23              # shift into the exponent field (bits 30:23)
    fmv.w.x ft3, t1                 # reinterpret as float: this is the float 2^n
    fmul.s  fa0, ft2, ft3           # e^r * 2^n = e^x
    ret

expf_overflow:
    flw     fa0, 52(a0)             # return +inf (bit pattern 0x7F800000)
    ret
expf_underflow:
    fmv.w.x fa0, x0                 # return 0.0  (all-zero bit pattern)
    ret


# ============================================================
# sinf: compute sin(x) for single-precision float
#
# Strategy — range reduction then odd polynomial:
#
#   sin has period 2*pi, so we reduce x into one quarter-period first.
#   Dividing by pi/2 gives a quadrant index n and a small residual r:
#       n = round(x / (pi/2))
#       r = x - n*(pi/2)          so |r| <= pi/4
#
#   The four quadrants of sin map to sin or cos of r:
#       n mod 4 == 0:  sin(x) =  sin(r)
#       n mod 4 == 1:  sin(x) =  cos(r)
#       n mod 4 == 2:  sin(x) = -sin(r)
#       n mod 4 == 3:  sin(x) = -cos(r)
#
#   sin(r) for small |r| — odd Taylor series, Horner form:
#       sin(r) = r * (1 - r^2*(1/6 - r^2*(1/120 - r^2*(1/5040))))
#   Written outside-in: start from c3=1/5040, then each fnmsub peels
#   one layer: new = prev_coeff - r^2 * old_result
#
#   cos(r) for small |r| — even Taylor series, one extra layer:
#       cos(r) = 1 - r^2*(1/2 - r^2*(1/24 - r^2*(1/720 - r^2*(1/40320))))
#   Same fnmsub chain, seeded with the extra cos coefficient.
#
#   fnmsub.s fd, fa, fb, fc  computes  fc - fa*fb  (negate-multiply-subtract)
#   so the chain  fnmsub ft0, r2, ft0, coeff  does  coeff - r^2 * ft0
#   which is exactly one Horner unroll step going outward.
# ============================================================
.global sinf
sinf:
    lui     t2, %hi(trig_consts)
    addi    t2, t2, %lo(trig_consts)
    flw     ft8, 0(t2)              # 2/pi  — maps x into quarter-periods
    flw     ft9, 4(t2)              # pi/2  — used to recover the residual r
    flw     ft7, 8(t2)              # 0.5   — bias for round-to-nearest floor

    fmul.s  ft0, fa0, ft8           # x * (2/pi)            = x/(pi/2)
    fadd.s  ft0, ft0, ft7           # + 0.5                 (shift floor to round)
    fcvt.w.s t0, ft0, rdn           # n = floor(x/(pi/2) + 0.5)
    fcvt.s.w ft0, t0                # float(n)

    fmul.s  ft1, ft0, ft9           # n * (pi/2)
    fsub.s  ft6, fa0, ft1           # r = x - n*(pi/2),  |r| <= pi/4

    andi    t1, t0, 3               # quadrant = n mod 4  (low 2 bits of n)

    li      t0, 1
    beq     t1, t0, sinf_q1         # q1: sin(x) = cos(r)
    li      t0, 2
    beq     t1, t0, sinf_q2         # q2: sin(x) = -sin(r)
    li      t0, 3
    beq     t1, t0, sinf_q3         # q3: sin(x) = -cos(r)
    # q0: sin(x) = sin(r)  — fall through

sinf_sin:
    # Evaluate sin(r) = r*(1 - r^2*(c1 - r^2*(c2 - r^2*c3)))
    # Seed ft0 = c3, then peel outward with fnmsub until we reach the "1".
    # Multiply by r at the end to get the odd-function result.
    lui     t0, %hi(sin_coeffs)
    addi    t0, t0, %lo(sin_coeffs)
    flw     ft0, 0(t0)              # c3 = 1/5040  (innermost coefficient)
    flw     ft1, 4(t0)              # c2 = 1/120
    flw     ft2, 8(t0)              # c1 = 1/6
    flw     ft3, 12(t0)             # 1.0          (outermost constant)
    fmul.s  ft4, ft6, ft6           # r^2          (shared across all steps)
    fnmsub.s ft0, ft4, ft0, ft1     # c2 - r^2*c3
    fnmsub.s ft0, ft4, ft0, ft2     # c1 - r^2*(c2 - r^2*c3)
    fnmsub.s ft0, ft4, ft0, ft3     # 1  - r^2*(c1 - r^2*(c2 - r^2*c3))
    fmul.s  fa0, ft6, ft0           # r * (above)  = sin(r)
    ret

sinf_q1:
    # Evaluate cos(r) = 1 - r^2*(0.5 - r^2*(c1 - r^2*(c2 - r^2*c3)))
    # One more fnmsub layer than sin: seed from c3, peel to c2, c1, 0.5, then 1.0.
    # No multiply by r at the end — cos is an even function.
    lui     t0, %hi(cos_coeffs)
    addi    t0, t0, %lo(cos_coeffs)
    flw     ft0, 0(t0)              # c3 = 1/40320 (innermost)
    flw     ft1, 4(t0)              # c2 = 1/720
    flw     ft2, 8(t0)              # c1 = 1/24
    flw     ft3, 12(t0)             # 0.5          (next layer out)
    flw     ft5, 16(t0)             # 1.0          (outermost constant)
    fmul.s  ft4, ft6, ft6           # r^2
    fnmsub.s ft0, ft4, ft0, ft1     # c2 - r^2*c3
    fnmsub.s ft0, ft4, ft0, ft2     # c1 - r^2*(...)
    fnmsub.s ft0, ft4, ft0, ft3     # 0.5 - r^2*(...)
    fnmsub.s ft0, ft4, ft0, ft5     # 1.0 - r^2*(...)  = cos(r)
    fmv.s   fa0, ft0
    ret

sinf_q2:
    # Same polynomial as q0 but we negate at the end: sin(x) = -sin(r)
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
    fmul.s  fa0, ft6, ft0           # sin(r)
    fneg.s  fa0, fa0                # -sin(r)  (flip sign for quadrant 2)
    ret

sinf_q3:
    # Same polynomial as q1 but we negate at the end: sin(x) = -cos(r)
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
    fnmsub.s ft0, ft4, ft0, ft5     # cos(r)
    fneg.s  fa0, ft0                # -cos(r)  (flip sign for quadrant 3)
    ret


# ============================================================
# cosf: compute cos(x) for single-precision float
#
# Identical range-reduction as sinf — same n, same r.
# The quadrant-to-function mapping shifts by one relative to sinf:
#       n mod 4 == 0:  cos(x) =  cos(r)
#       n mod 4 == 1:  cos(x) = -sin(r)
#       n mod 4 == 2:  cos(x) = -cos(r)
#       n mod 4 == 3:  cos(x) =  sin(r)
#
# This follows from cos(x) = sin(x + pi/2): incrementing the quadrant
# by 1 rotates the sin dispatch table, giving the cos table above.
# Polynomials are identical to sinf — only the dispatch changes.
# ============================================================
.global cosf
cosf:
    lui     t2, %hi(trig_consts)
    addi    t2, t2, %lo(trig_consts)
    flw     ft8, 0(t2)              # 2/pi
    flw     ft9, 4(t2)              # pi/2
    flw     ft7, 8(t2)              # 0.5

    fmul.s  ft0, fa0, ft8           # x*(2/pi)
    fadd.s  ft0, ft0, ft7           # round-to-nearest bias
    fcvt.w.s t0, ft0, rdn           # n = floor(x/(pi/2) + 0.5)
    fcvt.s.w ft0, t0                # float(n)

    fmul.s  ft1, ft0, ft9           # n*(pi/2)
    fsub.s  ft6, fa0, ft1           # r = x - n*(pi/2)

    andi    t1, t0, 3               # quadrant = n mod 4

    li      t0, 1
    beq     t1, t0, cosf_q1         # q1: cos(x) = -sin(r)
    li      t0, 2
    beq     t1, t0, cosf_q2         # q2: cos(x) = -cos(r)
    li      t0, 3
    beq     t1, t0, cosf_q3         # q3: cos(x) =  sin(r)
    # q0: cos(x) = cos(r)  — fall through

cosf_cos:
    lui     t0, %hi(cos_coeffs)
    addi    t0, t0, %lo(cos_coeffs)
    flw     ft0, 0(t0)              # c3 = 1/40320
    flw     ft1, 4(t0)              # c2 = 1/720
    flw     ft2, 8(t0)              # c1 = 1/24
    flw     ft3, 12(t0)             # 0.5
    flw     ft5, 16(t0)             # 1.0
    fmul.s  ft4, ft6, ft6           # r^2
    fnmsub.s ft0, ft4, ft0, ft1     # c2 - r^2*c3
    fnmsub.s ft0, ft4, ft0, ft2     # c1 - r^2*(...)
    fnmsub.s ft0, ft4, ft0, ft3     # 0.5 - r^2*(...)
    fnmsub.s ft0, ft4, ft0, ft5     # 1.0 - r^2*(...)  = cos(r)
    fmv.s   fa0, ft0
    ret

cosf_q1:
    # cos(x) = -sin(r): compute sin polynomial then negate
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
    fmul.s  fa0, ft6, ft0           # sin(r)
    fneg.s  fa0, fa0                # -sin(r)
    ret

cosf_q2:
    # cos(x) = -cos(r): compute cos polynomial then negate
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
    fnmsub.s ft0, ft4, ft0, ft5     # cos(r)
    fneg.s  fa0, ft0                # -cos(r)
    ret

cosf_q3:
    # cos(x) = sin(r): compute sin polynomial, no negation needed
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
    fmul.s  fa0, ft6, ft0           # sin(r)
    ret


# ============================================================
# tanhf: compute tanh(x) for single-precision float
#
# Strategy — algebraic identity via expf:
#
#   tanh(x) = (e^x - e^-x) / (e^x + e^-x)
#
#   Multiplying numerator and denominator by e^x:
#       tanh(x) = (e^2x - 1) / (e^2x + 1)
#
#   So we only need one call to expf (with argument 2x) instead of two.
#   Let y = e^(2x).  Then:
#       tanh(x) = (y - 1) / (y + 1)
#
#   Clamping: for |x| > 9, tanh is within 2^-54 of ±1, which is below
#   single-precision epsilon, so we return the constant directly.
#   This also keeps us well inside expf's safe input range (±87).
# ============================================================
.global tanhf
tanhf:
    addi    sp, sp, -4
    sw      ra, 0(sp)               # save return address — we call expf

    lui     a0, %hi(tanh_consts)
    addi    a0, a0, %lo(tanh_consts)
    flw     ft1, 0(a0)              # +9.0   upper clamp threshold
    flw     ft2, 4(a0)              # -9.0   lower clamp threshold
    flw     ft3, 8(a0)              # 2.0    multiplier for the identity above

    flt.s   t0, ft1, fa0            # t0 = (x > 9.0)
    bne     t0, x0, tanh_pos_one    # saturate to +1 for large positive x
    flt.s   t0, fa0, ft2            # t0 = (x < -9.0)
    bne     t0, x0, tanh_neg_one    # saturate to -1 for large negative x

    fmul.s  fa0, fa0, ft3           # fa0 = 2*x   (argument for the identity)
    call    expf                    # fa0 = e^(2x) = y

    # expf clobbers ft* and a0, so reload the constant table address
    lui     a0, %hi(tanh_consts)
    addi    a0, a0, %lo(tanh_consts)
    flw     ft4, 12(a0)             # 1.0

    fsub.s  ft0, fa0, ft4           # y - 1   (numerator)
    fadd.s  ft1, fa0, ft4           # y + 1   (denominator)
    fdiv.s  fa0, ft0, ft1           # (y-1)/(y+1) = tanh(x)

    lw      ra, 0(sp)
    addi    sp, sp, 4
    ret

tanh_pos_one:
    flw     fa0, 12(a0)             # return +1.0 (tanh saturates here)
    lw      ra, 0(sp)
    addi    sp, sp, 4
    ret

tanh_neg_one:
    flw     fa0, 16(a0)             # return -1.0 (tanh saturates here)
    lw      ra, 0(sp)
    addi    sp, sp, 4
    ret


# ============================================================
# Constants
# ============================================================
.data

expf_consts:
    .float  88.0                    # +0   overflow  guard (e^88 overflows f32)
    .float  -87.0                   # +4   underflow guard (e^-87 underflows f32)
    .float  1.4426950408889634      # +8   1/ln2: converts x to units of ln2
    .float  0.6931471805599453      # +12  ln2_hi: high half of ln2 for Cody-Waite
    .float  2.319046e-10            # +16  ln2_lo: low  half of ln2 (error term)
    .float  0.5                     # +20  rounding bias for the floor-to-round trick
    # Taylor coefficients for e^r, stored innermost-first for Horner evaluation.
    # Each c_k = 1/k! because the Taylor series is sum_{k=0}^inf x^k / k!
    .float  1.3888888888888889e-3   # +24  c6 = 1/720  = 1/6!
    .float  8.3333333333333333e-3   # +28  c5 = 1/120  = 1/5!
    .float  4.1666666666666667e-2   # +32  c4 = 1/24   = 1/4!
    .float  1.6666666666666666e-1   # +36  c3 = 1/6    = 1/3!
    .float  5.0000000000000000e-1   # +40  c2 = 1/2    = 1/2!
    .float  0.0000000000000000e+0   # +44  c1 = 0      (r^1 absorbed into the *r step)
    .float  1.0                     # +48  constant 1.0 added after the Horner chain
    .word   0x7F800000              # +52  IEEE-754 bit pattern for +infinity

trig_consts:
    .float  0.6366197723675814      # 2/pi  — maps any angle to quarter-period count
    .float  1.5707963267948966      # pi/2  — one quarter period
    .float  0.5                     # rounding bias (same floor-to-round trick as expf)

# sin Taylor series:  sin(r) = r - r^3/3! + r^5/5! - r^7/7! + ...
# Factored as:        sin(r) = r * (1 - r^2*(1/6 - r^2*(1/120 - r^2/5040)))
# Coefficients below are the bracketed constants, innermost first.
sin_coeffs:
    .float  1.9841269841269841e-4   # c3 = 1/5040 = 1/7!   innermost bracket
    .float  8.3333333333333333e-3   # c2 = 1/120  = 1/5!
    .float  1.6666666666666666e-1   # c1 = 1/6    = 1/3!
    .float  1.0                     # outermost constant (the leading 1)

# cos Taylor series:  cos(r) = 1 - r^2/2! + r^4/4! - r^6/6! + r^8/8! - ...
# Factored as:        cos(r) = 1 - r^2*(1/2 - r^2*(1/24 - r^2*(1/720 - r^2/40320)))
# One more layer than sin because cos has no r^1 term and starts at the constant 1.
cos_coeffs:
    .float  2.4801587301587302e-5   # c3 = 1/40320 = 1/8!  innermost bracket
    .float  1.3888888888888889e-3   # c2 = 1/720   = 1/6!
    .float  4.1666666666666667e-2   # c1 = 1/24    = 1/4!
    .float  5.0000000000000000e-1   # 0.5          = 1/2!  (outermost inner bracket)
    .float  1.0                     # leading 1.0          (the even-function constant)

tanh_consts:
    .float  9.0                     # upper saturation point
    .float  -9.0                    # lower saturation point
    .float  2.0                     # doubles x before passing to expf
    .float  1.0                     # the ±1 in (y±1) and the return values
    .float  -1.0                    # return value for the negative saturation path
