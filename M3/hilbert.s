# =============================================================================
# hilbert.s — Hilbert Scan layer
# =============================================================================
# void hilbert_scan(const float *img, float *out)
#
# Reorders image pixels into a 1D sequence following the Hilbert curve.
# For each output index d (0 .. SEQ_LEN-1):
#   out[d] = img[hilbert_idx[d]]
#
# Register ABI (RISC-V calling convention):
#   a0  = img   (input  float*, read-only)
#   a1  = out   (output float*)
#   t0  = loop counter d
#   t1  = pointer into hilbert_idx table (word address)
#   t2  = loaded index value hilbert_idx[d]
#   t3  = byte offset into img  (t2 << 2)
#   ft0 = pixel value img[hilbert_idx[d]]
#
# Memory layout (defined in data.s / weights.s):
#   hilbert_idx : .word  x0, x1, ..., x4095   (4096 int32 entries)
#   SEQ_LEN     = 4096
# =============================================================================

    .section .text
    .globl   hilbert_scan
    .type    hilbert_scan, @function

hilbert_scan:
    # ── prologue ──────────────────────────────────────────────────────────────
    addi    sp, sp, -16
    sw      ra, 12(sp)
    sw      s0,  8(sp)
    sw      s1,  4(sp)

    # s0 = img, s1 = out  (preserve caller's a0/a1 across any future calls)
    mv      s0, a0
    mv      s1, a1

    # t1 = base address of hilbert_idx table
    la      t1, hilbert_idx

    # t0 = loop counter d = 0
    li      t0, 0
    li      t4, 4096           # SEQ_LEN

hilbert_scan_loop:
    bge     t0, t4, hilbert_scan_done

    # ── load index: t2 = hilbert_idx[d] ──────────────────────────────────────
    # t1 already points to hilbert_idx[d] (we advance it by 4 each iteration)
    lw      t2, 0(t1)          # t2 = hilbert_idx[d]

    # ── load pixel: ft0 = img[t2] ────────────────────────────────────────────
    slli    t3, t2, 2          # t3 = t2 * 4  (byte offset, float = 4 bytes)
    add     t3, s0, t3         # t3 = &img[t2]
    flw     ft0, 0(t3)         # ft0 = img[hilbert_idx[d]]

    # ── store: out[d] = ft0 ──────────────────────────────────────────────────
    slli    t5, t0, 2          # t5 = d * 4
    add     t5, s1, t5         # t5 = &out[d]
    fsw     ft0, 0(t5)         # out[d] = img[hilbert_idx[d]]

    # ── advance ───────────────────────────────────────────────────────────────
    addi    t0, t0, 1          # d++
    addi    t1, t1, 4          # move to next index entry

    j       hilbert_scan_loop

hilbert_scan_done:
    # ── epilogue ──────────────────────────────────────────────────────────────
    lw      s1,  4(sp)
    lw      s0,  8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret

    .size   hilbert_scan, .-hilbert_scan