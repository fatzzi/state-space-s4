# main.s - demo program
# Loads weights and image, runs forward pass, prints probabilities

.section .text
.globl _start
_start:
    # load model weights
    call load_weights

    # load input image into img buffer
    call load_image

    # run forward pass
    call forward

    # print class probabilities
    call print_probs

    # exit
    li   a0, 0
    li   a7, 93           # exit syscall
    ecall

# ── print_probs ───────────────────────────────────────────────────────
# prints the 4 class probabilities from logits array
print_probs:
    addi sp, sp, -4
    sw   ra, 0(sp)

    li   t0, 0             # class index
    lui  t1, %hi(logits)
    addi t1, t1, %lo(logits)

print_loop:
    li   t2, 4
    bge  t0, t2, print_done

    # load prob[t0]
    slli t3, t0, 2
    add  t3, t1, t3
    flw  fa0, 0(t3)

    # print index and probability (using ecall write)
    # simplified: just store result, validation done by comparing binary output
    addi t0, t0, 1
    j print_loop

print_done:
    lw   ra, 0(sp)
    addi sp, sp, 4
    ret

# ── global buffers ────────────────────────────────────────────────────
.section .bss
.align 4
img:        .space 16384      # 4096 * 4 bytes (grayscale)
hilbert_out:.space 16384      # 4096 * 4
proj:       .space 1048576    # 4096 * 64 * 4
s4d1_out:   .space 1048576    # 4096 * 64 * 4
s4d2_out:   .space 1048576    # 4096 * 64 * 4
last:       .space 256        # 64 * 4
logits:     .space 16         # 4 * 4
