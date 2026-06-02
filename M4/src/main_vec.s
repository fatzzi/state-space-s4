.section .text.init
    .globl _start
    .type _start, @function

_start:
    # 1. Initialize stack pointer to top of SRAM
    li      sp, 0x71000000

    # ---------------------------------------------------------
    # LAYER 1: HILBERT SCAN
    # ---------------------------------------------------------
    la      a0, image_buffer      # Input: Raw 2D Image
    la      a1, hilbert_out_buf   # Output: 1D Sequence
    call    hilbert_scan_vec

    # ---------------------------------------------------------
    # LAYER 2: LINEAR PROJECTION
    # ---------------------------------------------------------
    la      a0, hilbert_out_buf   # Input: from Hilbert
    la      a1, linear_out_buf    # Output: to Linear buffer
    # [!] If your linear layer needs weights passed in a register, add it here:
    # la    a2, linear_weights    
     call    uproject_vec           # [!] Make sure this matches your label in linear_vec.s

    # ---------------------------------------------------------
    # LAYER 3: S4D (STATE SPACE MODEL)
    # ---------------------------------------------------------
    la      a0, linear_out_buf    # Input: from Linear
    la      a1, s4d_out_buf       # Output: to S4D buffer
    # [!] Add weight/state pointers here if your function requires them
    call    s4d_forward_vec               # [!] Make sure this matches your label in s4d_vec.s

    # ---------------------------------------------------------
    # LAYER 4: GELU ACTIVATION
    # ---------------------------------------------------------
    la      a0, s4d_out_buf       # Input: from S4D
    la      a1, gelu_out_buf      # Output: to GELU buffer
    call    gelu_inplace_vec       # [!] Make sure this matches your label in gelu.s

    # ---------------------------------------------------------
    # LAYER 5: TAKE LAST
    # ---------------------------------------------------------
    la      a0, gelu_out_buf      # Input: from GELU
    la      a1, takelast_out_buf  # Output: Single state vector
     call    takelast_vec      # [!] Make sure this matches your label in takelast.s

    # ---------------------------------------------------------
    # LAYER 6: FULLY CONNECTED / SOFTMAX (PROBABILITIES)
    # ---------------------------------------------------------
    la      a0, takelast_out_buf  # Input: from Take Last
    la      a1, probs_out_buf     # Output: Final 10-class probabilities
     call    fc_layer_vec          # [!] Make sure this matches your label in fc_softmax.s

    # ---------------------------------------------------------
    # OUTPUT DUMP: STREAM FINAL PREDICTIONS TO SIMULATOR
    # ---------------------------------------------------------
    # Instead of dumping 4096 values, we only dump the final 10 probabilities
    la      a1, probs_out_buf     # Pointer to final output
    li      t0, 10                # Number of classes (adjust if not 10)

dump_loop:
    beqz    t0, dump_done
    flw     ft0, 0(a1)           # Load final probability
    lui     t1, 0xd0580          # tohost port
    fsw     ft0, 0(t1)           # Write to console

    addi    a1, a1, 4            # Next float
    addi    t0, t0, -1
    j       dump_loop

dump_done:
    # Signal program exit to the simulator (1 = Success)
    li      t0, 1
    lui     t1, 0xd0580 
    sw      t0, 0(t1)

halt_loop:
    wfi
    j       halt_loop


    # =========================================================
    # DATA BUFFERS (.bss section)
    # =========================================================
    .section .bss
    .align 4

    # Input Image
    .globl image_buffer
image_buffer:
    .space 16384                 # 4096 floats

    # Intermediate Memory Buffers
    # [!] Adjust sizes below if your hidden dimension makes arrays larger/smaller!
    .globl hilbert_out_buf
hilbert_out_buf:
    .space 16384                 

    .globl linear_out_buf
linear_out_buf:
    .space 16384                 

    .globl s4d_out_buf
s4d_out_buf:
    .space 16384                 

    .globl gelu_out_buf
gelu_out_buf:
    .space 16384                 

    .globl takelast_out_buf
takelast_out_buf:
    .space 1024                  # Usually smaller (e.g., just the hidden dimension)

    .globl probs_out_buf
probs_out_buf:
    .space 128                   # Only need enough for final classes (e.g., 10 floats = 40 bytes)
