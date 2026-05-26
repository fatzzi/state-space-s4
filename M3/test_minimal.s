.global _start
_start: lui sp,%hi(0xf0000); addi sp,sp,1024; li a0,123; li a7,93; ecall
.align 2
test_input: .float 1.0
hilbert_out: .space 16
hilbert_idx: .word 0
