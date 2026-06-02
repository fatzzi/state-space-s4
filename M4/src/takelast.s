# takelast.s
# TakeLastTimestep: extracts final row from (4096, 64) -> float[64]
# out[d] = in[(SEQ_LEN-1) * D_MODEL + d]
# Pure indexed load — vectorize the 64-element copy

.section .bss
.align 4
takelast_buf:   .space 64 * 4      # D_MODEL floats

.section .text

# ─────────────────────────────────────────────────────────────────────
# takelast_vec(const float *in, float *out)
# a0 = in (4096*64 floats), a1 = out (64 floats)
# ─────────────────────────────────────────────────────────────────────
.globl takelast_vec
takelast_vec:
    # offset to last row = (SEQ_LEN-1) * D_MODEL * sizeof(float)
    # = 4095 * 64 * 4 = 1,048,320 bytes
    li      t0, 4095
    li      t1, 64
    mul     t0, t0, t1          # t0 = 4095 * 64 = 262080 elements
    slli    t0, t0, 2           # t0 = byte offset
    add     a0, a0, t0          # a0 now points to last row

    # copy 64 floats from last row to out using RVV
    li      a2, 64
    mv      a3, a1

.Ltakelast_loop:
    beqz    a2, .Ltakelast_done
    vsetvli t0, a2, e32, m1, ta, ma
    vle32.v v0, (a0)
    vse32.v v0, (a3)
    slli    t1, t0, 2
    add     a0, a0, t1
    add     a3, a3, t1
    sub     a2, a2, t0
    j       .Ltakelast_loop

.Ltakelast_done:
    ret


# ─────────────────────────────────────────────────────────────────────
# test_takelast_vec(const float *gelu2_out)
# a0 = gelu2 output buffer (4096*64 floats)
# result stored in takelast_buf
# ─────────────────────────────────────────────────────────────────────
.globl test_takelast_vec
test_takelast_vec:
    addi    sp, sp, -16
    sw      ra, 12(sp)

    la      a1, takelast_buf
    call    takelast_vec

    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret
    