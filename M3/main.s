# main.s - demo program
# Loads weights and image, runs forward pass, prints probabilities

#.section .text
#.globl _start
_start:
    # load model weights
   call load_weights

    # load input image into img buffer
    call load_image

    # run forward pass
    call forward

    # print class probabilities
    call print_probs

    # exit
    li   a0, 0
    li   a7, 93           # exit syscall
    ecall


