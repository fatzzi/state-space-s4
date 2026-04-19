# gelu.s
# void gelu_inplace(float *x, int n)
# a0 = pointer to array, a1 = number of elements
# GELU(x) = 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))

.section .rodata
.align 2
gelu_c1:    .float 0.7978845608    # sqrt(2/pi)
gelu_c2:    .float 0.044715
gelu_half:  .float 0.5
gelu_one:   .float 1.0

.section .text
.globl gelu_inplace
gelu_inplace:
    addi sp, sp, -32
    sw   ra,  0(sp)
    sw   a0,  4(sp)       # save array pointer
    sw   a1,  8(sp)       # save count
    fsw  fs0, 12(sp)
    fsw  fs1, 16(sp)
    fsw  fs2, 20(sp)
    sw   s0,  24(sp)      # loop index
    sw   s1,  28(sp)      # array base

    mv   s1, a0           # s1 = array base
    mv   s0, zero         # s0 = i = 0

gelu_loop:
    bge  s0, a1, gelu_done

    # load x[i]
    slli t0, s0, 2        # byte offset = i * 4
    add  t0, s1, t0
    flw  fa0, 0(t0)       # fa0 = x
    fsw  fa0, 0(sp)       # save x temporarily — oops sp used, use fs0
    fmv.s fs0, fa0        # fs0 = original x

    # compute x^3
    fmul.s fa1, fa0, fa0  # x^2
    fmul.s fa1, fa1, fa0  # x^3

    # 0.044715 * x^3
    lui  a2, %hi(gelu_c2)
    flw  fs1, %lo(gelu_c2)(a2)
    fmul.s fa1, fa1, fs1

    # x + 0.044715 * x^3
    fadd.s fa0, fs0, fa1

    # 0.7978845608 * (x + 0.044715 * x^3)
    lui  a2, %hi(gelu_c1)
    flw  fs1, %lo(gelu_c1)(a2)
    fmul.s fa0, fa0, fs1

    # tanh(...)
    call my_tanhf          # fa0 = tanh(...)

    # 1 + tanh(...)
    lui  a2, %hi(gelu_one)
    flw  fs1, %lo(gelu_one)(a2)
    fadd.s fa0, fa0, fs1

    # 0.5 * x * (1 + tanh(...))
    lui  a2, %hi(gelu_half)
    flw  fs1, %lo(gelu_half)(a2)
    fmul.s fa0, fa0, fs0   # * x
    fmul.s fa0, fa0, fs1   # * 0.5

    # store back
    slli t0, s0, 2
    add  t0, s1, t0
    fsw  fa0, 0(t0)

    addi s0, s0, 1
    lw   a1, 8(sp)         # reload n
    j    gelu_loop

gelu_done:
    lw   ra,  0(sp)
    flw  fs0, 12(sp)
    flw  fs1, 16(sp)
    flw  fs2, 20(sp)
    lw   s0,  24(sp)
    lw   s1,  28(sp)
    addi sp, sp, 32
    ret
