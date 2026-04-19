# forward.s
# void forward(void)
# Chains all layers using global buffers defined in main.s
# Function names match s4d.s exactly

    .equ SEQ_LEN, 4096
    .equ D_PROJ,  256
    .equ D_MODEL, 16

.section .text
.globl forward
forward:
    addi sp, sp, -4
    sw   ra, 0(sp)

    # 1. Hilbert scan: img -> hilbert_out
    la   a0, img
    la   a1, hilbert_out
    call hilbert_scan

    # 2. UProject: hilbert_out -> proj
    la   a0, hilbert_out
    la   a1, proj
    call uproject_layer

    # 3. S4D Layer 1: proj -> s4d1_out
    la   a0, proj
    la   a1, s4d1_out
    call s4d_forward

    # 4. GELU 1: s4d1_out in place (SEQ_LEN * D_MODEL elements)
    la   a0, s4d1_out
    li   a1, 65536             # 4096 * 16
    call gelu_inplace

    # 5. S4D Layer 2: s4d1_out -> s4d2_out (reuses same weights per s4d.s comment)
    la   a0, s4d1_out
    la   a1, s4d2_out
    call s4d_forward

    # 6. GELU 2
    la   a0, s4d2_out
    li   a1, 65536
    call gelu_inplace

    # 7. TakeLastTimestep: s4d2_out -> last
    la   a0, s4d2_out
    la   a1, last
    call take_last_ts

    # 8. FC Layer: last -> logits
    la   a0, last
    la   a1, logits
    call fc_layer

    # 9. Softmax: logits in place
    la   a0, logits
    li   a1, 4
    call softmax_inplace

    lw   ra, 0(sp)
    addi sp, sp, 4
    ret
