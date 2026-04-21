.global _start
_start:
    li sp, 0x71000000
    la t0, halt
    csrw mtvec, t0
    li a0, 123
    li a7, 93
    ecall
halt:
    li t0, 1
    li t1, 0xd0580000
    sw t0, 0(t1)          # write to tohost — whisper stops cleanly