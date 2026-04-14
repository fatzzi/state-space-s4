.section .text
.globl takelast
.globl test_takelast

# ---------------------------------------------------------------------
# Routine: takelast
# Description: Extracts the 4095th timestep from a (4096, 64) sequence.
# Arguments:
#   a0: Base address of input buffer (float[4096][64])
#   a1: Base address of output buffer (float[64])
# ---------------------------------------------------------------------
takelast:
    # Calculation: (SEQ_LEN - 1) * D_MODEL * sizeof(float)
    # (4096 - 1) * 64 * 4 = 1,048,320 bytes
    li      t0, 1048320     
    add     t1, a0, t0      # t1 = pointer to the start of last timestep
    
    li      t2, 64          # Loop counter (D_MODEL)

tl_copy_loop:
    flw     fa0, 0(t1)      # Load float from input sequence
    fsw     fa0, 0(a1)      # Store float to output summary vector
    
    addi    t1, t1, 4       # Advance input pointer
    addi    a1, a1, 4       # Advance output pointer
    addi    t2, t2, -1      # Decrement counter
    bnez    t2, tl_copy_loop
    ret

