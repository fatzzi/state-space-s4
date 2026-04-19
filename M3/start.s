.section .text
.globl _start
.globl img, last

_start:
    li sp, 0x80010000
    call forward

    # EXIT SEQUENCE
    # find argmax of logits and write to tohost
    la   t0, logits
    flw  fs0, 0(t0)    # class 0
    flw  fs1, 4(t0)    # class 1
    flw  fs2, 8(t0)    # class 2
    flw  fs3, 12(t0)   # class 3

    li   a0, 0         # predicted = 0
    flt.s t1, fs0, fs1
    beqz t1, check2
    fmv.s fs0, fs1
    li   a0, 1
check2:
    flt.s t1, fs0, fs2
    beqz t1, check3
    fmv.s fs0, fs2
    li   a0, 2
check3:
    flt.s t1, fs0, fs3
    beqz t1, write_result
    li   a0, 3
write_result:
    li   t0, 0xd0580000
    sw   a0, 0(t0)     # write predicted class to tohost

    li   a0, 0
    li   a7, 93
    ecall

.section .data
.align 4
.globl img, last
img:
    .space 16384    
last:
    .space 64

# DELETE the 'logits:' section from here entirely.
# The linker will find it in your other files automatically.
