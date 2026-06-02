# =============================================================================
# Subroutine: gelu_forward
# Purpose: Applies GELU activation in-place using pointer arithmetic.
# =============================================================================

#define STDOUT 0xd0580000

.section .text
.global gelu_forward

gelu_forward:
    # --- prologue ---
    addi    sp, sp, -32         # Reduced stack size 
    sw      ra,  0(sp)
    sw      s0,  4(sp)
    sw      s1,  8(sp)
    fsw     fs0, 12(sp)
    fsw     fs1, 16(sp)
    fsw     fs2, 20(sp)
    fsw     fs3, 24(sp)
    fsw     fs4, 28(sp)

    # --- pointer setup ---
    mv      s0, a0              # s0 = current_ptr (&x[0])
    slli    t0, a1, 2           # t0 = n * 4 bytes
    add     s1, a0, t0          # s1 = end_ptr (&x[n])

    # --- load constants once ---
    lui     t0, %hi(gelu_const)
    addi    t0, t0, %lo(gelu_const)
    flw     fs1, 0(t0)          # fs1 = SQRT_2_OVER_PI
    flw     fs2, 4(t0)          # fs2 = 0.044715
    flw     fs3, 8(t0)          # fs3 = 0.5
    flw     fs4, 12(t0)         # fs4 = 1.0

gelu_loop:
    bge     s0, s1, gelu_done   # if current_ptr >= end_ptr, exit loop

    # --- load x[i] ---
    flw     fs0, 0(s0)          # fs0 = *current_ptr

    # --- math ---
    fmul.s  ft0, fs0, fs0       # ft0 = x^2
    fmul.s  ft1, ft0, fs0       # ft1 = x^3

    fmadd.s ft2, fs2, ft1, fs0  # ft2 = x + 0.044715*x^3
    fmul.s  fa0, fs1, ft2       # fa0 = SQRT_2_OVER_PI * (x + 0.044715*x^3)

    call    tanhf               # fa0 = tanh(inner)

    fadd.s  ft0, fa0, fs4       # ft0 = 1 + tanh(inner)
    fmul.s  ft0, fs0, ft0       # ft0 = x * (1 + tanh(inner))
    fmul.s  ft0, fs3, ft0       # ft0 = 0.5 * x * (1 + tanh(inner))

    # --- store and advance ---
    fsw     ft0, 0(s0)          # *current_ptr = GELU(x)
    addi    s0, s0, 4           # current_ptr += 4 bytes (advance to next float)
    
    j       gelu_loop

gelu_done:
    # --- epilogue ---
    lw      ra,  0(sp)
    lw      s0,  4(sp)
    lw      s1,  8(sp)
    flw     fs0, 12(sp)
    flw     fs1, 16(sp)
    flw     fs2, 20(sp)
    flw     fs3, 24(sp)
    flw     fs4, 28(sp)
    addi    sp, sp, 32
    ret

.data
gelu_const:
    .float  0.7978845608028654  # sqrt(2/pi)
    .float  0.044715
    .float  0.5
    .float  1.0
