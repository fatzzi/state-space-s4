OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY {
    flash (RX)  : ORIGIN = 0x80000000, LENGTH = 0x100000
    sram  (RWX) : ORIGIN = 0x70000000, LENGTH = 0x1000000
    tohost      : ORIGIN = 0xd0580000, LENGTH = 0x1000
}

SECTIONS {
    .text.init : { *(.text.init) } > flash
    .text      : { *(.text*)     } > flash

    .data : ALIGN(0x800) {
        *(.data*)
        *(.rodata*)
    } > sram

    .bss : {
        *(.bss*)
        *(COMMON)
    } > sram

    /* Stack at top of SRAM */
    STACK = 0x71000000;

    .data.io : { *(.data.io) } > tohost

    _end = .;
}