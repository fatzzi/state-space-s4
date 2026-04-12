.section .text
.globl expf
.globl tanhf_approx

# ---------------------------------------------------------------------
# Routine: expf (Exponential Function Approximation)
# Uses Taylor Series: e^x = 1 + x + x^2/2! + x^3/3! + x^4/4! + x^5/5!
# Input:  fa0 (float x)
# Output: fa0 (float e^x)
# ---------------------------------------------------------------------
expf:
    la      t0, fp_1_0
    flw     ft0, 0(t0)      # ft0 = 1.0 (Result accumulator)
    fmv.s   ft1, fa0        # ft1 = x (Current term numerator)
    flw     ft2, 0(t0)      # ft2 = 1.0 (Current factorial denominator)
    
    # Term 1: x/1!
    fadd.s  ft0, ft0, ft1   
    
    # Term 2: x^2/2!
    fmul.s  ft1, ft1, fa0   # x^2
    li      t1, 2
    fcvt.s.w ft3, t1
    fmul.s  ft2, ft2, ft3   # 2!
    fdiv.s  ft4, ft1, ft2
    fadd.s  ft0, ft0, ft4

    # Term 3: x^3/3!
    fmul.s  ft1, ft1, fa0   # x^3
    li      t1, 3
    fcvt.s.w ft3, t1
    fmul.s  ft2, ft2, ft3   # 3!
    fdiv.s  ft4, ft1, ft2
    fadd.s  ft0, ft0, ft4

    # Term 4: x^4/4!
    fmul.s  ft1, ft1, fa0   # x^4
    li      t1, 4
    fcvt.s.w ft3, t1
    fmul.s  ft2, ft2, ft3   # 4!
    fdiv.s  ft4, ft1, ft2
    fadd.s  ft0, ft0, ft4

    fmv.s   fa0, ft0
    ret

# ---------------------------------------------------------------------
# Routine: tanhf_approx
# Formula: (exp(2x) - 1) / (exp(2x) + 1)
# Input:  fa0 (float x)
# Output: fa0 (float tanh(x))
# ---------------------------------------------------------------------
tanhf_approx:
    addi    sp, sp, -16
    sw      ra, 12(sp)
    
    # Compute 2x
    li      t0, 2
    fcvt.s.w ft0, t0
    fmul.s  fa0, fa0, ft0   # fa0 = 2x
    
    jal     ra, expf        # fa0 = exp(2x)
    
    la      t0, fp_1_0
    flw     ft0, 0(t0)      # ft0 = 1.0
    
    fsub.s  ft1, fa0, ft0   # ft1 = exp(2x) - 1
    fadd.s  ft2, fa0, ft0   # ft2 = exp(2x) + 1
    fdiv.s  fa0, ft1, ft2   # res = num / den
    
    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret

.section .rodata
.align 2
fp_1_0: .float 1.0