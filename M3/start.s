.section .text
.globl _start
.extern img
.extern logits
.extern s4d_forward

.align 4
_start:
    li   t0, 0x00006000   # Bits 13 and 14 set to 1 (Dirty state)
    csrs mstatus, t0
    # 1. Initialize Stack
    li sp, 0x80010000
    
    # 2. Run Network
    call s4d_forward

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
    li   t0, 0xd0580000
    sw   a0, 0(t0)     # write predicted class to tohost

    # proper whisper halt
    li   t0, 0xd0580000
    li   t1, 1
    sw   t1, 0(t0)     # writing 1 to tohost signals exit to whisper

# --- SAFETY BUFFER ---
.section .data
.align 4
.globl hilbert_out, proj_out, s4d1_out, s4d2_out, last, logits






