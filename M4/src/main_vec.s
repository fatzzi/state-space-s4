    .section .text.init
    .globl _start
    .type _start, @function

_start:
    # Initialize stack pointer to top of SRAM (adjust per linker)
     li      sp, 0x71000000
            

    # Load input and output buffer addresses
    la      a0, image_buffer      # input image buffer (4096 floats)
    la      a1, hilbert_out_buf   # output buffer for hilbert scan

    # Call hilbert scan vector function
    call    hilbert_scan_vec

    # Output dump loop: stream hilbert_out_buf floats to tohost for simulator capture
    la      a1, hilbert_out_buf   # output buffer pointer
    li      t0, 4096              # number of floats to write

dump_loop:
    beqz    t0, dump_done

    flw     ft0, 0(a1)           # load float from output buffer
    lui     t1, 0xd0580          # tohost port address
    fsw     ft0, 0(t1)           # write float to tohost (simulator console output)

    addi    a1, a1, 4            # advance to next float
    addi    t0, t0, -1
    j       dump_loop

dump_done:
    # Signal program exit to the simulator
    li      t0, 1
    lui     t1, 0xd0580 
    sw      t0, 0(t1)

halt_loop:
    wfi
    j       halt_loop

    .section .bss
    .align 4

    .globl image_buffer
image_buffer:
    .space 16384                 # Reserve space for 4096 floats (input)

    .globl hilbert_out_buf
hilbert_out_buf:
    .space 16384                 # Reserve space for 4096 floats (output)

