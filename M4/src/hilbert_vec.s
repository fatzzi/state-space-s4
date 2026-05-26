# =============================================================================
# hilbert_vec.s - Vectorized Hilbert Scan
# =============================================================================
# Function: void hilbert_scan_vec(const float *img, float *out)
#
# Arguments:
#   a0 = src_img (Input: 4096 floats)
#   a1 = dst_out (Output: 4096 floats)
#
# Vector Strategy:
#   - Uses vloxei32.v for indexed gather (Hilbert reordering).
#   - Processes 8 elements per iteration (VLEN=256, SEW=32).
# =============================================================================

    .section .text
    .globl hilbert_scan_vec
    .type hilbert_scan_vec, @function

hilbert_scan_vec:
    # Prologue: Save registers and allocate stack (16-byte aligned)
    addi    sp, sp, -16
    sw      ra, 12(sp)
    sw      s0, 8(sp)
    sw      s1, 4(sp)

    mv      s0, a0              # s0 = image base address
    mv      s1, a1              # s1 = output buffer address
    la      t0, hilbert_idx     # t0 = pointer to lookup table

    li      t1, 4096            # t1 = total elements (SEQ_LEN)

hilbert_loop:
    # 1. Set Vector Length
    # SEW=32 (float), LMUL=1. VL = min(remaining, VLMAX)
    vsetvli t2, t1, e32, m1

    # 2. Load Indices
    # Load 'vl' indices from idx into vector register v0
    vle32.v v0, (t0)

    # 3. Gather from Image
    # v2 = img[v0]. v0 contains indices.
    # vloxei32.v performs indexed load (gather).
    vloxei32.v v2, (s0), v0

    # 4. Store Results
    # Store gathered pixels to output buffer
    vse32.v v2, (s1)

    # 5. Advance Pointers
    # Advance idx pointer and Output pointer by 'vl' elements
    slli    t3, t2, 2           # t3 = vl * 4 (bytes)
    add     t0, t0, t3          # LUT ptr += bytes
    add     s1, s1, t3          # Out ptr += bytes

    # 6. Decrement Counter
    sub     t1, t1, t2          # remaining -= vl
    bgtz    t1, hilbert_loop

hilbert_done:
    lw      s1, 4(sp)
    lw      s0, 8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret

    .size hilbert_scan_vec, .-hilbert_scan_vec
