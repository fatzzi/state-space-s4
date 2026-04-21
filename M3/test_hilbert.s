.section .text.init
.global _start
_start:
    li sp, 0x71000000
    la t0, halt
    csrw mtvec, t0

    # enable FPU — set mstatus.FS = 01 (Initial)
    li t0, 0x00002000
    csrs mstatus, t0

    la a0, test_input
    la a1, hilbert_out
    jal ra, hilbert_scan

halt:
    li t0, 1
    li t1, 0xd0580000
    sw t0, 0(t1)

.section .data
.align 2
hilbert_out:
    .space 16384