.section .text
.globl _start
.globl img, last

.align 4
_start:
    # 1. Initialize Stack
    li sp, 0x80010000
    
    # 2. Run Network
    call forward

    # 3. Process Result (Argmax)
    la   t0, logits
    flw  fs0, 0(t0)    # class 0
    flw  fs1, 4(t0)    # class 1
    flw  fs2, 8(t0)    # class 2
    flw  fs3, 12(t0)   # class 3

    li   a0, 0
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
    # 4. Signal Success to Whisper
    li   t0, 0xd0580000
    sw   a0, 0(t0)     

    li   a7, 93        # Exit syscall
    li   a0, 0
    ecall

# --- SAFETY BUFFER ---
.align 4
final_hold:
    j final_hold       # Stay here forever
    nop                # Extra padding
    nop

.section .data
.align 4
.globl img, last, proj_out, hilbert_out, s4d1_out, s4d2_out, logits





