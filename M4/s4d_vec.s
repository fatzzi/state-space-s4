# s4d_vec.s
# RVV-vectorized S4D layer — identical to s4d.s except the inner
# causal-convolution j-loop is replaced with a strip-mined RVV dot product.
# Everything else (prologue, register map, struct offsets, kernel build)
# is unchanged from the scalar version.
#
# C signature:
#   void s4d_forward_vec(const float* input, float* output,
#                        const S4DParams* params, int L)
#
# Arguments (RISC-V calling convention):
#   a0 = const float* input    shape (L, HIDDEN_DIM) row-major
#   a1 = float*       output   shape (L, HIDDEN_DIM) row-major
#   a2 = const S4DParams* params
#   a3 = int          L        sequence length (= IMG_SIZE = 4096)
#
# S4DParams memory layout (byte offsets from params base):
#   [+0    ] log_dt     : HIDDEN_DIM floats       (64  * 4 =  256 bytes)
#   [+256  ] log_A_real : HIDDEN_DIM*S4D_N floats (2048* 4 = 8192 bytes)
#   [+8448 ] A_imag     : HIDDEN_DIM*S4D_N floats (2048* 4 = 8192 bytes)
#   [+16640] C          : HIDDEN_DIM*S4D_N*2 floats(4096* 4 =16384 bytes)
#   [+33024] D          : HIDDEN_DIM floats       (64  * 4 =  256 bytes)
#
# Algorithm summary (one channel h):
#
#   dt      = exp(log_dt[h])
#
#   for n = 0..S4D_N-1:
#     A_r   = -exp(log_A_real[h*S4D_N+n])   (negative real eigenvalue)
#     A_i   =  A_imag[h*S4D_N+n]
#     mag   = exp(dt * A_r)                  (magnitude of discrete step)
#     A_bar_r = mag * cos(dt * A_i)          (ZOH discretised A, real)
#     A_bar_i = mag * sin(dt * A_i)          (ZOH discretised A, imag)
#     Ct      = C[h,n] * (A_bar - 1) / A     (modified output projection)
#     for t = 0..L-1:
#       K[t] += 2 * Re(Ct * A_bar^t)         (kernel accumulation)
#
#   for t = 0..L-1:
#     y[t*H+h] = D[h]*u[t*H+h]
#                + sum_{j=0}^{t} K[L-1-j] * u[(t-j)*H+h]  (causal conv)
#
# Calls: expf, cosf, sinf  (from math.s -- all caller-saved regs clobbered)
#
# ============================================================
# Register allocation
#
# Integer saved (survive every function call):
#   s0  = input pointer
#   s1  = output pointer
#   s2  = params pointer
#   s3  = L  (sequence length)
#   s4  = h  (channel index,  0..HIDDEN_DIM-1)
#   s5  = K buffer base address
#   s6  = n  (state index,    0..S4D_N-1)
#   s7  = t  (time index in kernel build / conv outer)
#   s8  = j  (inner conv index, 0..t)
#   s9, s10, s11 = scratch
#
# Float saved (survive every function call):
#   fs0  = dt        -- exp(log_dt[h])
#   fs1  = A_bar_r   -- real part of discrete transition
#   fs2  = A_bar_i   -- imag part of discrete transition
#   fs3  = Ct_r      -- real part of modified output projection
#   fs4  = Ct_i      -- imag part of modified output projection
#   fs5  = pow_r     -- real part of A_bar^t (iterative power)
#   fs6  = pow_i     -- imag part of A_bar^t
#   fs7  = D_h       -- skip connection scalar D[h]
#   fs8  = mag       -- exp(dt*A_r), intermediate for complex_exp
#   fs9  = A_r       -- real eigenvalue component (needed after expf/cosf calls)
#   fs10 = A_i       -- imag eigenvalue component (needed after expf/cosf calls)
#   fs11 = 2.0       -- constant used every kernel accumulation step
# ============================================================

.equ HIDDEN_DIM,     64
.equ S4D_N,          32
.equ OFF_LOG_DT,     0
.equ OFF_LOG_A_REAL, 256
.equ OFF_A_IMAG,     8448
.equ OFF_C,          16640
.equ OFF_D,          33024

.section .text
.global s4d_forward_vec

s4d_forward_vec:
    # ---- prologue: save integer callee-saved registers ----
    # ra + s0..s11 = 13 registers * 4 bytes = 52 bytes
    addi    sp, sp, -52
    sw      ra,   0(sp)
    sw      s0,   4(sp)
    sw      s1,   8(sp)
    sw      s2,  12(sp)
    sw      s3,  16(sp)
    sw      s4,  20(sp)
    sw      s5,  24(sp)
    sw      s6,  28(sp)
    sw      s7,  32(sp)
    sw      s8,  36(sp)
    sw      s9,  40(sp)
    sw      s10, 44(sp)
    sw      s11, 48(sp)

    # ---- save float callee-saved registers ----
    # fs0..fs11 = 12 registers * 4 bytes = 48 bytes
    addi    sp, sp, -48
    fsw     fs0,   0(sp)
    fsw     fs1,   4(sp)
    fsw     fs2,   8(sp)
    fsw     fs3,  12(sp)
    fsw     fs4,  16(sp)
    fsw     fs5,  20(sp)
    fsw     fs6,  24(sp)
    fsw     fs7,  28(sp)
    fsw     fs8,  32(sp)
    fsw     fs9,  36(sp)
    fsw     fs10, 40(sp)
    fsw     fs11, 44(sp)

    # ---- copy arguments into saved registers ----
    mv      s0, a0              # s0 = input
    mv      s1, a1              # s1 = output
    mv      s2, a2              # s2 = params
    mv      s3, a3              # s3 = L

    # ---- load K buffer base address ----
    lui     s5, %hi(s4d_K_buf)
    addi    s5, s5, %lo(s4d_K_buf)

    # ---- load constant 2.0 into fs11 (used every kernel step) ----
    lui     t0, %hi(s4d_const_two)
    addi    t0, t0, %lo(s4d_const_two)
    flw     fs11, 0(t0)

    # ===========================================================
    # Outer loop: h = 0 .. HIDDEN_DIM-1
    #   Each channel is fully independent (diagonal S4D structure)
    # ===========================================================
    li      s4, 0                   # h = 0

s4d_chan_loop:
    li      t0, HIDDEN_DIM
    bge     s4, t0, s4d_done        # exit when h == HIDDEN_DIM

    # ----------------------------------------------------------
    # Step 1: dt = expf(log_dt[h])
    # log_dt is at OFF_LOG_DT = 0, so &log_dt[h] = params + h*4
    # ----------------------------------------------------------
    slli    t0, s4, 2               # h * 4 bytes
    add     t0, s2, t0              # &log_dt[h]
    flw     fa0, 0(t0)              # fa0 = log_dt[h]
    call    expf                    # fa0 = exp(log_dt[h])
    fmv.s   fs0, fa0                # fs0 = dt

    # ----------------------------------------------------------
    # Step 2: zero K[0..L-1]
    # K holds the SSM convolution kernel for the current channel.
    # It is rebuilt from scratch for every channel.
    # ----------------------------------------------------------
    li      t0, 0
s4d_zero_K:
    bge     t0, s3, s4d_zero_K_done
    slli    t1, t0, 2               # t * 4 bytes
    add     t1, s5, t1              # &K[t]
    sw      x0, 0(t1)               # K[t] = 0.0
    addi    t0, t0, 1
    j       s4d_zero_K
s4d_zero_K_done:

    # ===========================================================
    # Inner loop: n = 0 .. S4D_N-1
    #   Accumulates each state's contribution into K[0..L-1]
    # ===========================================================
    li      s6, 0                   # n = 0

s4d_state_loop:
    li      t0, S4D_N
    bge     s6, t0, s4d_state_done

    # ----------------------------------------------------------
    # A_r = -expf(log_A_real[h*S4D_N + n])
    # Negative sign ensures stable eigenvalues (Re(A) < 0).
    # &log_A_real[h*S4D_N+n] = params + OFF_LOG_A_REAL + (h*32+n)*4
    # ----------------------------------------------------------
    li      t0, S4D_N
    mul     t0, s4, t0              # h * S4D_N
    add     t0, t0, s6              # h*S4D_N + n
    slli    t0, t0, 2               # * 4 bytes
    li      t1, OFF_LOG_A_REAL
    add     t1, s2, t1              # params + OFF_LOG_A_REAL
    add     t0, t1, t0              # &log_A_real[h*S4D_N+n]
    flw     fa0, 0(t0)
    call    expf                    # fa0 = exp(log_A_real[...])
    fneg.s  fs9, fa0                # fs9 = A_r = -exp(...)

    # ----------------------------------------------------------
    # A_i = A_imag[h*S4D_N + n]  (used directly, not logged)
    # &A_imag[h*S4D_N+n] = params + OFF_A_IMAG + (h*32+n)*4
    # ----------------------------------------------------------
    li      t0, S4D_N
    mul     t0, s4, t0
    add     t0, t0, s6
    slli    t0, t0, 2
    li      t1, OFF_A_IMAG
    add     t1, s2, t1
    add     t0, t1, t0
    flw     fs10, 0(t0)             # fs10 = A_i

    # ----------------------------------------------------------
    # complex_exp(dt*A_r, dt*A_i)  ->  A_bar_r, A_bar_i
    #
    #   mag     = expf(dt * A_r)          (positive, < 1 since A_r < 0)
    #   A_bar_r = mag * cosf(dt * A_i)
    #   A_bar_i = mag * sinf(dt * A_i)
    #
    # fs0=dt and fs9=A_r and fs10=A_i are all callee-saved
    # so they survive each call. dt*A_i must be recomputed before
    # sinf because cosf clobbers all caller-saved float registers.
    # ----------------------------------------------------------

    # mag = expf(dt * A_r)
    fmul.s  fa0, fs0, fs9           # fa0 = dt * A_r
    call    expf
    fmv.s   fs8, fa0                # fs8 = mag

    # A_bar_r = mag * cosf(dt * A_i)
    fmul.s  fa0, fs0, fs10          # fa0 = dt * A_i
    call    cosf
    fmul.s  fs1, fs8, fa0           # fs1 = A_bar_r = mag * cos(dt*A_i)

    # A_bar_i = mag * sinf(dt * A_i)  -- recompute dt*A_i (cosf clobbered fa0)
    fmul.s  fa0, fs0, fs10          # fa0 = dt * A_i  (fs0, fs10 survived cosf)
    call    sinf
    fmul.s  fs2, fs8, fa0           # fs2 = A_bar_i = mag * sin(dt*A_i)

    # ----------------------------------------------------------
    # Load C[h, n] = C[h*S4D_N*2 + n*2 + {0,1}]
    # Flat index: h*64 + n*2  (S4D_N*2 = 64 floats per channel)
    # ft8/ft9 are caller-saved but no call follows before use.
    # ----------------------------------------------------------
    li      t0, S4D_N
    slli    t0, t0, 1               # S4D_N*2 = 64
    mul     t0, s4, t0              # h * 64
    slli    t1, s6, 1               # n * 2
    add     t0, t0, t1              # h*64 + n*2
    slli    t0, t0, 2               # * 4 bytes
    li      t1, OFF_C
    add     t1, s2, t1
    add     t0, t1, t0              # &C[h*64 + n*2]
    flw     ft8, 0(t0)              # ft8 = C_r
    flw     ft9, 4(t0)              # ft9 = C_i

    # ----------------------------------------------------------
    # complex_div(A_bar - 1, A)  ->  tmp_r (ft4), tmp_i (ft5)
    #
    #   num = (A_bar_r - 1) + j*(A_bar_i)
    #   den = A_r + j*A_i
    #   denom = A_r^2 + A_i^2
    #   tmp_r = (num_r*A_r + num_i*A_i) / denom
    #   tmp_i = (num_i*A_r - num_r*A_i) / denom
    # ----------------------------------------------------------
    lui     t0, %hi(s4d_const_one)
    addi    t0, t0, %lo(s4d_const_one)
    flw     ft0, 0(t0)              # 1.0

    fsub.s  ft1, fs1, ft0           # ft1 = num_r = A_bar_r - 1
    fmv.s   ft2, fs2                # ft2 = num_i = A_bar_i

    fmul.s  ft3, fs9,  fs9          # A_r^2
    fmul.s  ft0, fs10, fs10         # A_i^2
    fadd.s  ft3, ft3,  ft0          # ft3 = denom = A_r^2 + A_i^2

    # tmp_r = (num_r*A_r + num_i*A_i) / denom
    fmul.s  ft4, ft1, fs9           # num_r * A_r
    fmadd.s ft4, ft2, fs10, ft4     # += num_i * A_i
    fdiv.s  ft4, ft4, ft3           # ft4 = tmp_r

    # tmp_i = (num_i*A_r - num_r*A_i) / denom
    fmul.s  ft5, ft2, fs9           # num_i * A_r
    fmul.s  ft6, ft1, fs10          # num_r * A_i
    fsub.s  ft5, ft5, ft6           # num_i*A_r - num_r*A_i
    fdiv.s  ft5, ft5, ft3           # ft5 = tmp_i

    # ----------------------------------------------------------
    # complex_mul(C, tmp)  ->  Ct_r (fs3), Ct_i (fs4)
    #
    #   Ct_r = C_r*tmp_r - C_i*tmp_i
    #   Ct_i = C_r*tmp_i + C_i*tmp_r
    # ----------------------------------------------------------
    fmul.s  ft6, ft8, ft4           # C_r * tmp_r
    fmul.s  ft7, ft9, ft5           # C_i * tmp_i
    fsub.s  fs3, ft6, ft7           # fs3 = Ct_r

    fmul.s  ft6, ft8, ft5           # C_r * tmp_i
    fmul.s  ft7, ft9, ft4           # C_i * tmp_r
    fadd.s  fs4, ft6, ft7           # fs4 = Ct_i

    # ----------------------------------------------------------
    # Kernel accumulation: for t = 0..L-1
    #   K[t] += 2 * Re(Ct * A_bar^t)
    #         = 2 * (Ct_r*pow_r - Ct_i*pow_i)
    #
    # pow (= A_bar^t) starts at 1+0j and is multiplied by A_bar
    # each step (iterative complex power, O(L) per state).
    # ----------------------------------------------------------
    lui     t0, %hi(s4d_const_one)
    addi    t0, t0, %lo(s4d_const_one)
    flw     fs5, 0(t0)              # fs5 = pow_r = 1.0  (A_bar^0)
    fmv.w.x fs6, x0                 # fs6 = pow_i = 0.0

    li      s7, 0                   # t = 0

s4d_kern_t_loop:
    bge     s7, s3, s4d_kern_t_done

    # K[t] += 2 * (Ct_r*pow_r - Ct_i*pow_i)
    fmul.s  ft0, fs3, fs5           # Ct_r * pow_r
    fmul.s  ft1, fs4, fs6           # Ct_i * pow_i
    fsub.s  ft0, ft0, ft1           # Re(Ct * pow)
    fmul.s  ft0, fs11, ft0          # 2 * Re(Ct * pow)

    slli    t0, s7, 2               # t * 4 bytes
    add     t0, s5, t0              # &K[t]
    flw     ft1, 0(t0)              # current K[t]
    fadd.s  ft1, ft1, ft0           # K[t] + delta
    fsw     ft1, 0(t0)              # K[t] updated

    # pow = complex_mul(pow, A_bar)
    # new_pow_r = pow_r*A_bar_r - pow_i*A_bar_i
    # new_pow_i = pow_r*A_bar_i + pow_i*A_bar_r
    # (old fs5 used to compute ft3 before overwriting)
    fmul.s  ft2, fs5, fs1           # pow_r * A_bar_r
    fmul.s  ft3, fs6, fs2           # pow_i * A_bar_i
    fsub.s  ft2, ft2, ft3           # new_pow_r

    fmul.s  ft3, fs5, fs2           # pow_r * A_bar_i  (fs5 still old)
    fmul.s  ft4, fs6, fs1           # pow_i * A_bar_r
    fadd.s  ft3, ft3, ft4           # new_pow_i

    fmv.s   fs5, ft2                # pow_r = new_pow_r
    fmv.s   fs6, ft3                # pow_i = new_pow_i

    addi    s7, s7, 1               # t++
    j       s4d_kern_t_loop

s4d_kern_t_done:
    addi    s6, s6, 1               # n++
    j       s4d_state_loop

s4d_state_done:

    # ===========================================================
    # Causal convolution for channel h:
    #
    #   y[t*H+h] = D_h * u[t*H+h]
    #            + sum_{j=0}^{t} K[L-1-j] * u[(t-j)*H+h]
    #
    # Kernel is indexed in reverse (K[L-1-j]) to match PyTorch
    # conv1d with padding=L-1 which applies K reversed.
    # ===========================================================

    # load D_h = D[h]   &D[h] = params + OFF_D + h*4
    slli    t0, s4, 2
    li      t1, OFF_D
    add     t1, s2, t1
    add     t0, t1, t0
    flw     fs7, 0(t0)              # fs7 = D_h

    li      s7, 0                   # t = 0

s4d_conv_t_loop:
    bge     s7, s3, s4d_conv_done

    # acc = D_h * u[t*HIDDEN_DIM + h]
    li      t0, HIDDEN_DIM
    mul     t0, s7, t0              # t * HIDDEN_DIM
    add     t0, t0, s4              # t*HIDDEN_DIM + h
    slli    t0, t0, 2               # * 4 bytes
    add     t0, s0, t0              # &input[t*H+h]
    flw     ft0, 0(t0)              # u[t*H+h]
    fmul.s  ft10, fs7, ft0          # ft10 (acc) = D_h * u[t*H+h]

    li      s8, 0                   # j = 0

    # ----------------------------------------------------------
    # Vectorized j-loop:
    #   sum_{j=0}^{t} K[L-1-j] * u[(t-j)*H+h]
    #
    # K[L-1-j] for j=0..t lives at: K + (L-1)*4, K + (L-2)*4, ...
    #   i.e. starting at &K[L-1] and stepping backward by 4 bytes.
    #   -> vlse32.v with base = s5+(L-1)*4, stride = -4
    #
    # u[(t-j)*H+h] for j=0..t lives at: u[t*H+h], u[(t-1)*H+h], ...
    #   i.e. starting at &input[t*H+h] and stepping backward by H*4=256 bytes.
    #   -> vlse32.v with base = input + (t*H+h)*4, stride = -256
    #
    # We use a scalar vfredusum accumulator initialised to 0,
    # then strip-mine j in chunks of vl until all t+1 elements done.
    # ----------------------------------------------------------

    # initialise vector reduction accumulator v0[0] = 0.0
    vsetvli t0, zero, e32, m1, ta, ma
    fmv.w.x ft1, zero
    vfmv.s.f v0, ft1                # v0 = scalar 0.0 (reduction identity)

    # base pointers for the two strided sequences
    # K_ptr  = &K[L-1]   = s5 + (s3-1)*4
    addi    t0, s3, -1
    slli    t0, t0, 2
    add     t0, s5, t0              # t0 = &K[L-1]

    # u_ptr = &input[t*H+h]  (already computed for the D[h] term above)
    li      t1, HIDDEN_DIM
    mul     t2, s7, t1              # t * HIDDEN_DIM
    add     t2, t2, s4              # t*HIDDEN_DIM + h
    slli    t2, t2, 2
    add     t2, s0, t2              # t2 = &input[t*H+h]

    li      t3, -4                  # stride for K  (backward)
    li      t4, -256                # stride for u  (backward, H*4=256)

    addi    t5, s7, 1               # remaining = t+1 elements

s4d_conv_j_loop:
    beqz    t5, s4d_conv_j_done

    vsetvli t6, t5, e32, m8, ta, ma  # vl = min(t5, VLMAX)

    vlse32.v v8,  (t0), t3          # v8  = K[L-1-j .. L-1-j-vl+1]
    vlse32.v v16, (t2), t4          # v16 = u[t-j .. t-j-vl+1, h]

    vfmul.vv    v24, v8, v16        # v24 = K[...] * u[...]
    vfredusum.vs v0, v24, v0        # v0[0] += sum(v24)

    # advance both pointers by vl elements in their respective strides
    slli    t1, t6, 2
    sub     t0, t0, t1              # K_ptr  -= vl*4
    li      t1, 256
    mul     t1, t6, t1
    sub     t2, t2, t1              # u_ptr  -= vl*256

    sub     t5, t5, t6              # remaining -= vl
    j       s4d_conv_j_loop

s4d_conv_j_done:
    # extract scalar dot product and add to acc
    vsetvli zero, zero, e32, m1, ta, ma
    vfmv.f.s ft1, v0                # ft1 = dot product sum
    fadd.s  ft10, ft10, ft1         # acc += dot
    # output[t*HIDDEN_DIM + h] = acc
    li      t0, HIDDEN_DIM
    mul     t0, s7, t0
    add     t0, t0, s4
    slli    t0, t0, 2
    add     t0, s1, t0              # &output[t*H+h]
    fsw     ft10, 0(t0)

    addi    s7, s7, 1               # t++
    j       s4d_conv_t_loop

s4d_conv_done:
    addi    s4, s4, 1               # h++
    j       s4d_chan_loop

    # ===========================================================
s4d_done:
    # ---- epilogue: restore float callee-saved registers ----
    flw     fs0,   0(sp)
    flw     fs1,   4(sp)
    flw     fs2,   8(sp)
    flw     fs3,  12(sp)
    flw     fs4,  16(sp)
    flw     fs5,  20(sp)
    flw     fs6,  24(sp)
    flw     fs7,  28(sp)
    flw     fs8,  32(sp)
    flw     fs9,  36(sp)
    flw     fs10, 40(sp)
    flw     fs11, 44(sp)
    addi    sp, sp, 48

    # ---- restore integer callee-saved registers ----
    lw      ra,   0(sp)
    lw      s0,   4(sp)
    lw      s1,   8(sp)
    lw      s2,  12(sp)
    lw      s3,  16(sp)
    lw      s4,  20(sp)
    lw      s5,  24(sp)
    lw      s6,  28(sp)
    lw      s7,  32(sp)
    lw      s8,  36(sp)
    lw      s9,  40(sp)
    lw      s10, 44(sp)
    lw      s11, 48(sp)
    addi    sp, sp, 52
    ret

# ============================================================
# .data: constants
# ============================================================
.section .data
.align 4
s4d_const_two:
    .float  2.0
s4d_const_one:
    .float  1.0

# ============================================================
# .bss: per-channel kernel buffer
# Holds K[0..L-1] for one channel at a time.
# Size: IMG_SIZE floats = 4096 * 4 = 16384 bytes
# ============================================================
.bss
.align 4
.global s4d_K_buf
s4d_K_buf:
    .space  16384
    