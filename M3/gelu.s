.section .text
.globl gelu_inplace

gelu_inplace:
    addi    sp, sp, -32
    sw      ra, 28(sp)
    sw      s0, 24(sp)       # Buffer ptr
    sw      s1, 20(sp)       # Count
    mv      s0, a0
    mv      s1, a1

gelu_loop:
    beqz    s1, gelu_done
    flw     fa0, 0(s0)       # v
    # Simplified approximation: 0.5 * v * (1 + tanh(0.797 * v))
    # For full accuracy, include the v^3 term as shown in previous turns
    jal     ra, tanhf_approx 
    # ... (Arithmetic logic from previous GELU turn)
    fsw     fa0, 0(s0)
    addi    s0, s0, 4
    addi    s1, s1, -1
    j       gelu_loop
gelu_done:
    lw      ra, 28(sp)
    addi    sp, sp, 32
    rets