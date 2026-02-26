/*`s4d_forward() — S4D processes the sequence so that each position's output depends on everything that came before it.
 By the end, position 4096's output has been influenced by all 4095 pixels before it. 
 We do this twice in a row to give the model more depth and understanding. 
*/

static float my_exp(float x) {
    float result = 1.0f, term = 1.0f;
    for (int i = 1; i < 20; i++) {
        term *= x / i;
        result += term;
    }
    return result;
}

static float my_cos(float x) {
    float result = 1.0f, term = 1.0f;
    for (int i = 1; i < 20; i++) {
        term *= -x * x / ((2*i - 1) * (2*i));
        result += term;
    }
    return result;
}

static float my_sin(float x) {
    float result = x, term = x;
    for (int i = 1; i < 20; i++) {
        term *= -x * x / ((2*i) * (2*i + 1));
        result += term;
    }
    return result;
}

/*  COMPLEX NUMBER HELPERS                                              */
/*  S4D uses complex numbers internally, we store them as float pairs  */

typedef struct { float re, im; } Complex;

/* add two complex numbers */
static Complex cadd(Complex a, Complex b) {
    return (Complex){ a.re + b.re, a.im + b.im };
}

/* multiply two complex numbers: (a+bi)(c+di) = ac-bd + (ad+bc)i */
static Complex cmul(Complex a, Complex b) {
    return (Complex){
        a.re * b.re - a.im * b.im,
        a.re * b.im + a.im * b.re
    };
}

/* complex exponential: e^(a+bi) = e^a * (cos(b) + i*sin(b)) */
static Complex cexp_c(Complex a) {
    float ea = my_exp(a.re);
    return (Complex){ ea * my_cos(a.im), ea * my_sin(a.im) };
}


/*  S4D KERNEL COMPUTATION                                             */
/*  For each channel h, compute a kernel of length L                  */
/*  kernel[t] = sum over N/2 state dims of 2 * real(C_n * A_n^t)     */


/*
 * Parameters per channel (all stored in global weight arrays):
 *   log_delta  : log of step size, shape (H,)
 *   log_A_real : log of real part of A eigenvalue, shape (H, N/2)
 *   A_imag     : imaginary part of A eigenvalue,   shape (H, N/2)
 *   C_re       : real part of C vector,             shape (H, N/2)
 *   C_im       : imaginary part of C vector,        shape (H, N/2)
 *   D          : skip connection scalar,            shape (H,)
 */

#define D_STATE 64       /* total state dimensions */
#define D_STATE_HALF 32  /* half because A is complex, stored as real+imag pairs */

void s4d_forward(
    const float* input,       /* [L x H] input sequence coming in */
    float* output,            /* [L x H] output sequence going out */
    const float* log_delta,   /* [H] learned step size per channel, in log space */
    const float* log_A_real,  /* [H x N/2] real part of A eigenvalues, in log space */
    const float* A_imag,      /* [H x N/2] imaginary part of A eigenvalues */
    const float* C_re,        /* [H x N/2] real part of C (output projection) */
    const float* C_im,        /* [H x N/2] imaginary part of C */
    const float* D,           /* [H] skip connection, passes input directly to output */
    int L,                    /* sequence length, 4096 */
    int H                     /* number of channels, 64 */
) {
    /* each of the 64 channels has its own independent state space system */
    for (int h = 0; h < H; h++) {

        /* delta is the step size — how big each time step is
         * stored in log space during training so we exponentiate to get real value */
        float delta = my_exp(log_delta[h]);

        /* arrays to hold the discretized A and C values for this channel */
        Complex A_disc[D_STATE_HALF];
        Complex C_disc[D_STATE_HALF];

        /* compute discretized A and load C for each of the 32 state dimensions */
        for (int n = 0; n < D_STATE_HALF; n++) {

            /* build the complex eigenvalue lambda = -exp(log_A_real) + i*A_imag
             * negative real part ensures the system is stable (doesn't blow up) */
            Complex lambda = {
                -my_exp(log_A_real[h * D_STATE_HALF + n]),  /* real part: always negative */
                 A_imag[h * D_STATE_HALF + n]             /* imaginary part: controls oscillation frequency */
            };

            /* discretize A: multiply lambda by delta then exponentiate
             * this converts continuous time A into discrete time A we can use in loops */
            Complex delta_lambda = { delta * lambda.re, delta * lambda.im };
            A_disc[n] = cexp_c(delta_lambda); /* A_disc = e^(delta * lambda) */

            /* C is the output projection — load real and imag parts directly from weights */
            C_disc[n] = (Complex){ C_re[h * D_STATE_HALF + n],
                                   C_im[h * D_STATE_HALF + n] };
        }

        /* kernel[t] tells us how much position t in the past should influence the current output
         * once computed, we slide this kernel over the input to get the output */
        static float kernel[4096];

        /* A_pow[n] tracks A^t for each state dim — starts at A^0 = 1, multiplied by A each step
         * this lets us compute A^0, A^1, A^2... without expensive repeated matrix multiplication */
        Complex A_pow[D_STATE_HALF];
        for (int n = 0; n < D_STATE_HALF; n++)
            A_pow[n] = (Complex){ 1.0f, 0.0f }; /* A^0 = 1+0i */

        /* compute kernel value at each timestep t */
        for (int t = 0; t < L; t++) {
            float kt = 0.0f; /* accumulate contributions from all 32 state dims */

            for (int n = 0; n < D_STATE_HALF; n++) {
                /* C_n * A_n^t gives the contribution of state dim n at time t */
                Complex val = cmul(C_disc[n], A_pow[n]);

                /* take real part and multiply by 2
                 * factor of 2 accounts for the complex conjugate pair we're not storing */
                kt += 2.0f * val.re;

                /* advance A^t to A^(t+1) for the next iteration of the outer loop */
                A_pow[n] = cmul(A_pow[n], A_disc[n]);
            }

            kernel[t] = kt; /* store the kernel value for this timestep */
        }

        /* now apply the kernel to the input via causal convolution
         * causal means position k can only see positions 0 to k, not the future */
        for (int k = 0; k < L; k++) {

            /* D is the skip connection — directly adds scaled input to output
             * this gives the model a shortcut path and helps gradients flow during training */
            float y = D[h] * input[k * H + h];

            /* sum up kernel[j] * input[k-j] for all past positions j
             * kernel[j] says how much influence j steps ago should have
             * input[k-j] is the actual value from j steps ago */
            for (int j = 0; j <= k; j++) {
                y += kernel[j] * input[(k - j) * H + h];
            }

            /* write the result for position k, channel h */
            output[k * H + h] = y;
        }
    }
}