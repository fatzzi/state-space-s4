# =============================================================================
# test_s4d.s — Test harness for S4D layers 1 and 2
# =============================================================================
# Mirrors test_s4d1() and test_s4d2() from s4d.c exactly:
#
# test_s4d1:
#   input  ← test_uproject_ref.bin  (4096*64 floats)
#   run    → s4d_layer(..., s4d1_* weights ...)
#   ref    ← test_s4d1_ref.bin
#   report   MSE, MAE, MAX, PASS/FAIL
#
# test_s4d2:
#   input  ← test_gelu1_ref.bin     (4096*64 floats)
#   run    → s4d_layer(..., s4d2_* weights ...)
#   ref    ← test_s4d2_ref.bin
#   report   MSE, MAE, MAX, PASS/FAIL
#
# Syscalls used  (newlib/VeeR ecall ABI):
#   SYS_OPEN  = 1024   a0=path, a1=flags(0=rdonly), a2=mode → fd
#   SYS_READ  =   63   a0=fd,   a1=buf,  a2=nbytes  → bytes read
#   SYS_CLOSE =   57   a0=fd
#   SYS_WRITE =   64   a0=fd(1=stdout), a1=buf, a2=len
#   SYS_EXIT  =   93   a0=code
# =============================================================================

.equ SYS_OPEN,  1024
.equ SYS_READ,    63
.equ SYS_CLOSE,   57
.equ SYS_WRITE,   64
.equ SYS_EXIT,    93

.equ SEQ_LEN,   4096
.equ D_MODEL,     64
.equ BUF_FLOATS, 262144    # 4096 * 64
.equ BUF_BYTES, 1048576    # 4096 * 64 * 4

# =============================================================================
# .bss buffers
# =============================================================================
.section .bss
.align 4

test_in:    .space 1048576    # input  (4096*64 floats)
test_out:   .space 1048576    # s4d output
test_ref:   .space 1048576    # reference

# =============================================================================
# .data  — filenames and format strings
# =============================================================================
.section .data
.align 2

fname_uproject: .asciz "test_uproject_ref.bin"
fname_gelu1:    .asciz "test_gelu1_ref.bin"
fname_s4d1_ref: .asciz "test_s4d1_ref.bin"
fname_s4d2_ref: .asciz "test_s4d2_ref.bin"
fname_weights:  .asciz "weights.bin"

str_s4d1_hdr:   .asciz "\nS4D Layer 1 validation:\n"
str_s4d2_hdr:   .asciz "\nS4D Layer 2 validation:\n"
str_mse:        .asciz "  MSE="
str_mae:        .asciz "  MAE="
str_max:        .asciz "  MAX="
str_pass:       .asciz "  PASS\n"
str_fail:       .asciz "  FAIL\n"
str_nl:         .asciz "\n"

# threshold constants as raw bits for comparison
# MSE < 1e-7  → we compare as floats
mse_thresh:     .float 1e-7
mae_thresh:     .float 1e-4

# =============================================================================
# .text
# =============================================================================
.section .text
.align 2
.globl _start

_start:
    # ── load weights ─────────────────────────────────────────────────────────
    jal     ra, load_weights

    # ── run test 1 ───────────────────────────────────────────────────────────
    jal     ra, test_s4d1_asm

    # ── run test 2 ───────────────────────────────────────────────────────────
    jal     ra, test_s4d2_asm

    # ── exit ─────────────────────────────────────────────────────────────────
    li      a0, 0
    li      a7, SYS_EXIT
    ecall

# =============================================================================
# test_s4d1_asm
# =============================================================================
test_s4d1_asm:
    addi    sp, sp, -16
    sw      ra, 12(sp)

    # print header
    la      a1, str_s4d1_hdr
    jal     ra, print_str

    # read input from test_uproject_ref.bin → test_in
    la      a0, fname_uproject
    la      a1, test_in
    li      a2, BUF_BYTES
    jal     ra, read_bin

    # run s4d_layer (layer 1)
    la      a0, test_in
    la      a1, test_out
    la      a2, s4d1_log_delta
    la      a3, s4d1_log_A_real
    la      a4, s4d1_A_imag
    la      a5, s4d1_C_re
    la      a6, s4d1_C_re       # C_im ignored; interleaved in C_re
    la      a7, s4d1_D
    jal     ra, s4d_layer

    # read reference from test_s4d1_ref.bin → test_ref
    la      a0, fname_s4d1_ref
    la      a1, test_ref
    li      a2, BUF_BYTES
    jal     ra, read_bin

    # compute and print metrics
    la      a0, test_out
    la      a1, test_ref
    li      a2, BUF_FLOATS
    la      a3, mse_thresh
    la      a4, mae_thresh
    jal     ra, report_metrics

    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret

# =============================================================================
# test_s4d2_asm
# =============================================================================
test_s4d2_asm:
    addi    sp, sp, -16
    sw      ra, 12(sp)

    # print header
    la      a1, str_s4d2_hdr
    jal     ra, print_str

    # read input from test_gelu1_ref.bin → test_in
    la      a0, fname_gelu1
    la      a1, test_in
    li      a2, BUF_BYTES
    jal     ra, read_bin

    # run s4d_layer (layer 2)
    la      a0, test_in
    la      a1, test_out
    la      a2, s4d2_log_delta
    la      a3, s4d2_log_A_real
    la      a4, s4d2_A_imag
    la      a5, s4d2_C_re
    la      a6, s4d2_C_re
    la      a7, s4d2_D
    jal     ra, s4d_layer

    # read reference
    la      a0, fname_s4d2_ref
    la      a1, test_ref
    li      a2, BUF_BYTES
    jal     ra, read_bin

    # report
    la      a0, test_out
    la      a1, test_ref
    li      a2, BUF_FLOATS
    la      a3, mse_thresh
    la      a4, mae_thresh
    jal     ra, report_metrics

    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret

# =============================================================================
# report_metrics(float *out=a0, float *ref=a1, int n=a2,
#                float *mse_thr=a3, float *mae_thr=a4)
# Computes MSE, MAE, MAX error; prints them; prints PASS or FAIL.
# =============================================================================
report_metrics:
    addi    sp, sp, -48
    sw      ra,  44(sp)
    sw      s0,  40(sp)     # out ptr
    sw      s1,  36(sp)     # ref ptr
    sw      s2,  32(sp)     # n (counter)
    fsw     fs0, 28(sp)     # mse accumulator
    fsw     fs1, 24(sp)     # mae accumulator
    fsw     fs2, 20(sp)     # max error
    fsw     fs3, 16(sp)     # mse threshold
    fsw     fs4, 12(sp)     # mae threshold

    mv      s0, a0
    mv      s1, a1
    mv      s2, a2
    flw     fs3, 0(a3)
    flw     fs4, 0(a4)

    fmv.w.x fs0, zero       # mse = 0
    fmv.w.x fs1, zero       # mae = 0
    fmv.w.x fs2, zero       # max = 0

.Lrm_loop:
    beqz    s2, .Lrm_loop_done

    flw     ft0, 0(s0)
    flw     ft1, 0(s1)
    fsub.s  ft2, ft0, ft1
    # abs(diff)
    fabs.s  ft3, ft2
    # mse += diff^2
    fmadd.s fs0, ft2, ft2, fs0
    # mae += abs(diff)
    fadd.s  fs1, fs1, ft3
    # max = max(max, abs(diff))
    flt.s   t0, fs2, ft3
    beqz    t0, .Lrm_no_max
    fmv.s   fs2, ft3
.Lrm_no_max:
    addi    s0, s0, 4
    addi    s1, s1, 4
    addi    s2, s2, -1
    j       .Lrm_loop

.Lrm_loop_done:
    # restore n to divide
    mv      s2, a2          # original n
    fcvt.s.w ft0, s2        # (float)n
    fdiv.s  fs0, fs0, ft0   # mse /= n
    fdiv.s  fs1, fs1, ft0   # mae /= n

    # print "  MSE=" + value
    la      a1, str_mse
    jal     ra, print_str
    fmv.s   fa0, fs0
    jal     ra, print_float

    la      a1, str_mae
    jal     ra, print_str
    fmv.s   fa0, fs1
    jal     ra, print_float

    la      a1, str_max
    jal     ra, print_str
    fmv.s   fa0, fs2
    jal     ra, print_float

    # PASS if mse < mse_thresh AND mae < mae_thresh
    flt.s   t0, fs0, fs3    # t0 = (mse < thresh)
    flt.s   t1, fs1, fs4    # t1 = (mae < thresh)
    and     t0, t0, t1
    beqz    t0, .Lrm_fail
    la      a1, str_pass
    jal     ra, print_str
    j       .Lrm_end
.Lrm_fail:
    la      a1, str_fail
    jal     ra, print_str
.Lrm_end:

    flw     fs4, 12(sp)
    flw     fs3, 16(sp)
    flw     fs2, 20(sp)
    flw     fs1, 24(sp)
    flw     fs0, 28(sp)
    lw      s2,  32(sp)
    lw      s1,  36(sp)
    lw      s0,  40(sp)
    lw      ra,  44(sp)
    addi    sp, sp, 48
    ret

# =============================================================================
# print_float: print fa0 in scientific notation "X.XXXe±YY"
# Uses integer arithmetic on the IEEE754 bits — no printf needed.
# For the milestone we just need readable output; full formatting here.
# =============================================================================
print_float:
    addi    sp, sp, -32
    sw      ra,  28(sp)
    sw      s0,  24(sp)
    sw      s1,  20(sp)

    # We print 6 significant digits in the form: S D.DDDDDDeXXX
    # Strategy: convert to integer representation scaled by 1e6,
    # print sign, digits, exponent.

    # For simplicity in assembly: extract sign, scale by 1e7, print decimal.
    fmv.x.w t0, fa0         # raw bits

    # sign
    srli    t1, t0, 31
    li      t2, '-'
    li      t3, '+'
    # print sign only if negative
    beqz    t1, .Lpf_pos
    # negative: negate
    la      t4, fp_n1_0
    flw     ft1, 0(t4)
    fmul.s  fa0, fa0, ft1
.Lpf_pos:

    # We'll print as: print integer part and 4 decimal digits
    # integer part
    fcvt.w.s s0, fa0, rtz   # s0 = integer part
    # fractional part: frac = fa0 - integer
    fcvt.s.w ft1, s0
    fsub.s  ft2, fa0, ft1   # ft2 = frac in [0,1)
    # scale frac by 10000
    li      t0, 10000
    fcvt.s.w ft3, t0
    fmul.s  ft2, ft2, ft3
    fcvt.w.s s1, ft2, rtz   # s1 = 4 decimal digits

    # if negative, print '-'
    beqz    t1, .Lpf_print_int
    li      a0, 1
    la      a1, .Lpf_minus
    li      a2, 1
    li      a7, SYS_WRITE
    ecall

.Lpf_print_int:
    # print integer part s0 as decimal
    mv      a0, s0
    jal     ra, print_int

    # print '.'
    li      a0, 1
    la      a1, .Lpf_dot
    li      a2, 1
    li      a7, SYS_WRITE
    ecall

    # print fractional digits s1 (zero-padded to 4)
    mv      a0, s1
    li      a1, 4           # width
    jal     ra, print_int_padded

    # print space separator
    li      a0, 1
    la      a1, str_nl
    li      a2, 1           # just print nothing — keep output clean
    # skip newline here, caller adds context

    lw      s1,  20(sp)
    lw      s0,  24(sp)
    lw      ra,  28(sp)
    addi    sp, sp, 32
    ret

.Lpf_minus: .byte '-'
.Lpf_dot:   .byte '.'

# =============================================================================
# print_int: print integer in a0 as decimal ASCII to stdout
# =============================================================================
print_int:
    addi    sp, sp, -32
    sw      ra, 28(sp)

    # handle 0
    bnez    a0, .Lpi_nonzero
    li      t0, '0'
    sb      t0, 0(sp)
    li      a0, 1
    mv      a1, sp
    li      a7, SYS_WRITE
    ecall
    j       .Lpi_done

.Lpi_nonzero:
    # build digits in reverse on stack
    addi    t1, sp, 20      # digit buffer top
    mv      t2, a0
    li      t3, 10
.Lpi_loop:
    beqz    t2, .Lpi_print
    remu    t4, t2, t3      # digit
    addi    t4, t4, '0'
    sb      t4, 0(t1)
    addi    t1, t1, -1
    divu    t2, t2, t3
    j       .Lpi_loop
.Lpi_print:
    addi    t1, t1, 1       # point to first digit
    addi    t2, sp, 21      # one past last digit
    sub     a2, t2, t1      # length
    li      a0, 1
    mv      a1, t1
    li      a7, SYS_WRITE
    ecall
.Lpi_done:
    lw      ra, 28(sp)
    addi    sp, sp, 32
    ret

# print_int_padded: print a0 zero-padded to a1 digits
print_int_padded:
    addi    sp, sp, -32
    sw      ra, 28(sp)
    sw      s0, 24(sp)
    sw      s1, 20(sp)
    mv      s0, a0
    mv      s1, a1

    # build in buffer of s1 digits
    addi    t1, sp, 16
    add     t2, t1, s1      # end ptr
    mv      t3, t2
    li      t4, 10
.Lpip_loop:
    addi    t3, t3, -1
    remu    t5, s0, t4
    addi    t5, t5, '0'
    sb      t5, 0(t3)
    divu    s0, s0, t4
    blt     t1, t3, .Lpip_loop

    li      a0, 1
    mv      a1, t1
    mv      a2, s1
    li      a7, SYS_WRITE
    ecall

    lw      s1, 20(sp)
    lw      s0, 24(sp)
    lw      ra, 28(sp)
    addi    sp, sp, 32
    ret

# =============================================================================
# print_str: write null-terminated string in a1 to stdout
# =============================================================================
print_str:
    addi    sp, sp, -16
    sw      ra, 12(sp)
    sw      s0,  8(sp)
    mv      s0, a1
    # find length
    mv      t0, s0
.Lps_len:
    lb      t1, 0(t0)
    beqz    t1, .Lps_write
    addi    t0, t0, 1
    j       .Lps_len
.Lps_write:
    sub     a2, t0, s0
    beqz    a2, .Lps_done
    li      a0, 1
    mv      a1, s0
    li      a7, SYS_WRITE
    ecall
.Lps_done:
    lw      s0,  8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret

# =============================================================================
# read_bin(char *path=a0, float *buf=a1, int nbytes=a2)
# Opens file, reads nbytes into buf, closes.
# =============================================================================
read_bin:
    addi    sp, sp, -16
    sw      ra, 12(sp)
    sw      s0,  8(sp)
    sw      s1,  4(sp)
    sw      s2,  0(sp)

    mv      s1, a1          # buf
    mv      s2, a2          # nbytes

    # open
    li      a1, 0           # O_RDONLY
    li      a2, 0
    li      a7, SYS_OPEN
    ecall
    mv      s0, a0          # fd

    # read
    mv      a0, s0
    mv      a1, s1
    mv      a2, s2
    li      a7, SYS_READ
    ecall

    # close
    mv      a0, s0
    li      a7, SYS_CLOSE
    ecall

    lw      s2,  0(sp)
    lw      s1,  4(sp)
    lw      s0,  8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 16
    ret
