# =============================================================================
# hilbert.s - Clean-Stopping Bare-Metal Vector Pipeline
# =============================================================================
    .section .text
    .globl _start

_start:
    # 1. Setup a clean base stack pointer
    li      sp, 0x80040000      

    # 2. Map input variables directly to active registers
    la      a0, img             # Base address of input dataset
    la      a1, out_buf         # Base address of destination output area
    
    # 3. Call the math block
    call    hilbert_scan_vec

# ─────────────────────────────────────────────────────────────────────
# YOUR NEXT INSTRUCTIONS GO HERE!
# ─────────────────────────────────────────────────────────────────────
_post_processing_verification:
    # You mentioned you need to run more instructions after the loop.
    # Put any verification logic, register checks, or post-processing here.
    # For now, we'll just use a couple of dummy instructions to prove it gets here:
    nop
    nop

_hardware_clean_stop:
    # 4. The Magic Bullet for Whisper:
    # Instead of an ecall that causes an illegal instruction fault,
    # we use a software breakpoint/halt command that tells the simulator
    # to stop executing and flush the logs cleanly.
    ebreak

# ─────────────────────────────────────────────────────────────────────
# Core Vector Math Engine
# ─────────────────────────────────────────────────────────────────────
    .globl hilbert_scan_vec
    .type hilbert_scan_vec, @function
hilbert_scan_vec:
    mv      s0, a0              
    mv      s1, a1              
    la      t0, hilbert_idx     

    li      t1, 4096            

hilbert_loop:
    vsetvli t2, t1, e32, m1, ta, ma
    vle32.v v0, (t0)
    vsll.vi v1, v0, 2
    vluxei32.v v2, (s0), v1   
    vse32.v v2, (s1)

    slli    t3, t2, 2           
    add     t0, t0, t3          
    add     s1, s1, t3          

    sub     t1, t1, t2          
    bgtz    t1, hilbert_loop

hilbert_done:
    ret     # Return back to _post_processing_verification!

    .size hilbert_scan_vec, .-hilbert_scan_vec

# ─────────────────────────────────────────────────────────────────────
# Destination Output Space Buffer Reservation
# ─────────────────────────────────────────────────────────────────────
    .section .bss
    .align 4
    .globl out_buf
out_buf:
    .space 4096 * 4             # Allocate clean 16KB segment array