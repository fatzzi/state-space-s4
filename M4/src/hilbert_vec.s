# =============================================================================
# hilbert_vec.s - Vectorized Hilbert Scan
# =============================================================================
    .section .text
    .globl hilbert_scan_vec
    .type hilbert_scan_vec, @function

hilbert_scan_vec:
    addi    sp, sp, -16
    sw      ra, 12(sp)
    sw      s0,  8(sp)
    sw      s1,  4(sp)
    sw      s2,  0(sp)

    mv      s0, a0              # s0 = image base
    mv      s1, a1              # s1 = output base
    la      s2, hilbert_idx     # s2 = index table base

    li      t1, 4096            # remaining elements

hilbert_loop:
    beqz    t1, hilbert_done

    # set vector length: SEW=32, LMUL=1, ta=tail agnostic, ma=mask agnostic
    vsetvli t2, t1, e32, m1, ta, ma

    # load t2 hilbert indices (int32) from table
    vle32.v v0, (s2)            # v0 = hilbert_idx[0..vl-1]

    # convert element indices to byte offsets: v1 = v0 * 4
    vsll.vi v1, v0, 2           # v1 = byte offsets

    # gather: v2[i] = img[byte_offset[i]]
    vloxei32.v v2, (s0), v1     # indexed gather using byte offsets

    # store results
    vse32.v v2, (s1)

    # advance pointers
    slli    t3, t2, 2           # bytes = vl * 4
    add     s2, s2, t3          # idx ptr advance
    add     s1, s1, t3          # out ptr advance

    sub     t1, t1, t2          # remaining -= vl
    j       hilbert_loop

hilbert_done:
    lw      s2,  0(sp)
    lw      s1,  4(sp)
    lw      s0,  8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret

    .size hilbert_scan_vec, .-hilbert_scan_vec