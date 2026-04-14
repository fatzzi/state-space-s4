# forward.s
# void forward(void)
# Calls all layers in sequence using global buffers
# Assumes weights already loaded into global arrays

.section .text
.globl forward
forward:
    addi sp, sp, -4
    sw   ra, 0(sp)

    # 1. Hilbert scan: img -> hilbert_out
    lui  a0, %hi(img)
    addi a0, a0, %lo(img)
    lui  a1, %hi(hilbert_out)
    addi a1, a1, %lo(hilbert_out)
    call hilbert_scan

    # 2. UProject: hilbert_out -> proj
    lui  a0, %hi(hilbert_out)
    addi a0, a0, %lo(hilbert_out)
    lui  a1, %hi(proj)
    addi a1, a1, %lo(proj)
    call uproject_layer

    # 3. S4D Layer 1: proj -> s4d1_out
    lui  a0, %hi(proj)
    addi a0, a0, %lo(proj)
    lui  a1, %hi(s4d1_out)
    addi a1, a1, %lo(s4d1_out)
    lui  a2, %hi(s4d1_params)
    addi a2, a2, %lo(s4d1_params)
    call s4d_layer

    # 4. GELU 1: s4d1_out in place
    lui  a0, %hi(s4d1_out)
    addi a0, a0, %lo(s4d1_out)
    li   a1, 262144            # 4096 * 64
    call gelu_inplace

    # 5. S4D Layer 2: s4d1_out -> s4d2_out
    lui  a0, %hi(s4d1_out)
    addi a0, a0, %lo(s4d1_out)
    lui  a1, %hi(s4d2_out)
    addi a1, a1, %lo(s4d2_out)
    lui  a2, %hi(s4d2_params)
    addi a2, a2, %lo(s4d2_params)
    call s4d_layer

    # 6. GELU 2: s4d2_out in place
    lui  a0, %hi(s4d2_out)
    addi a0, a0, %lo(s4d2_out)
    li   a1, 262144
    call gelu_inplace

    # 7. TakeLastTimestep: s4d2_out -> last
    lui  a0, %hi(s4d2_out)
    addi a0, a0, %lo(s4d2_out)
    lui  a1, %hi(last)
    addi a1, a1, %lo(last)
    call takelast

    # 8. FC Layer: last -> logits
    lui  a0, %hi(last)
    addi a0, a0, %lo(last)
    lui  a1, %hi(logits)
    addi a1, a1, %lo(logits)
    call fc_layer

    # 9. Softmax: logits in place
    lui  a0, %hi(logits)
    addi a0, a0, %lo(logits)
    li   a1, 4
    call softmax_inplace

    lw   ra, 0(sp)
    addi sp, sp, 4
    ret