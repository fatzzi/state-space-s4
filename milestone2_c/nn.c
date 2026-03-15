#include "nn.h"
#include <math.h>
#include <string.h>


   static float seq[SEQ_LEN][MAX_CHANNELS];
    static float proj[SEQ_LEN * D_MODEL];
    static float  s4_1[SEQ_LEN * D_MODEL];
   static  float s4_2[SEQ_LEN * D_MODEL];
   static float pooled[D_MODEL];
   static float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE];

float ref_seq[SEQ_LEN * MAX_CHANNELS];
float ref_proj[SEQ_LEN * D_MODEL];
float ref_s4d1[SEQ_LEN * D_MODEL];
float ref_gelu1[SEQ_LEN * D_MODEL];
float ref_s4d2[SEQ_LEN * D_MODEL];
float ref_pool[D_MODEL];
float ref_logits[NUM_CLASSES];
float ref_probs[NUM_CLASSES];

 

/* ---------- math helper prototypes ---------- */
static float my_exp(float x);
static float my_tanh(float x);
static float my_sin(float x);
static float my_cos(float x);

/* ---------- Hilbert indices ---------- */


static int32_t hilbert_indices[SEQ_LEN];

/* ---------- Linear projection ---------- */
static float uproject_w[D_MODEL * MAX_CHANNELS];
static float uproject_b[D_MODEL];

/* ---------- S4D layer 1 ---------- */
static float s4d1_log_dt[D_MODEL];
static float s4d1_log_A_real[D_MODEL * D_STATE_HALF];
static float s4d1_A_imag[D_MODEL * D_STATE_HALF];
static float s4d1_C_re[D_MODEL * D_STATE_HALF];
static float s4d1_C_im[D_MODEL * D_STATE_HALF];
static float s4d1_D[D_MODEL];

/* ---------- S4D layer 2 ---------- */
static float s4d2_log_dt[D_MODEL];
static float s4d2_log_A_real[D_MODEL * D_STATE_HALF];
static float s4d2_A_imag[D_MODEL * D_STATE_HALF];
static float s4d2_C_re[D_MODEL * D_STATE_HALF];
static float s4d2_C_im[D_MODEL * D_STATE_HALF];
static float s4d2_D[D_MODEL];

/* ---------- classifier ---------- */
static float fc_w[NUM_CLASSES * D_MODEL];
static float fc_b[NUM_CLASSES];
/* 
 * nn.c
 * ----
*/
//validation
void save_mses(const char* layer, float mse)
{
    FILE* f = fopen("validation_mse.txt", "a");

    if (!f) {
        printf("Error opening validation_mse.txt\n");
        return;
    }

    fprintf(f, "%s MSE: %f\n", layer, mse);
    fclose(f);
}
float compute_mse(float* a,  float* b, int n)
{
    float mse = 0.0f;
    for(int i = 0; i < n; i++) {
        float d = a[i] - b[i];
        mse += d * d;
    }
    return mse / n;
}
//................

void load_hilbert_indices(const char* filename)
{
    FILE* f = fopen(filename, "rb");

    if(!f){
        printf("Cannot open hilbert_indices.bin\n");
        return;
    }

    fread(hilbert_indices, sizeof(int32_t), SEQ_LEN, f);

    fclose(f);

    printf("Hilbert indices loaded.\n");

    // debug check
    for(int i=0;i<10;i++)
        printf("idx[%d] = %d\n", i, hilbert_indices[i]);
}
 
/*void load_sample(const char* filename) {
    FILE* f = fopen(filename, "rb");
    if(!f) { printf("Cannot open sample file\n"); return; }

    fread(image, sizeof(float), MAX_CHANNELS*IMG_SIZE*IMG_SIZE, f);
    fclose(f);
    
    for (int i = 0; i < 64; i++) {
    for (int j = 0; j < 64; j++)
        printf("%f ", image[0][i][j]);
    printf("\n");
}
    printf("Sample image loaded.\n");

    // optional: print first 5x5 patch for sanity check
    for(int c=0;c<MAX_CHANNELS;c++) {
        for(int i=0;i<5;i++){
            for(int j=0;j<5;j++)
                printf("image[%d][%d][%d] = %f\n", c,i,j,image[c][i][j]);
        }
    }
}*/

void load_validation_data(const char* filename)
{    
    FILE* f = fopen(filename, "rb");

    if (!f) {
        printf("Cannot open validation file\n");
        return;
    }
   
    fread(ref_seq, sizeof(float), SEQ_LEN*MAX_CHANNELS, f);
    fread(ref_proj, sizeof(float), SEQ_LEN*D_MODEL, f);
    fread(ref_s4d1, sizeof(float), SEQ_LEN*D_MODEL, f);
    fread(ref_gelu1, sizeof(float), SEQ_LEN*D_MODEL, f);
    fread(ref_s4d2, sizeof(float), SEQ_LEN*D_MODEL, f);
    fread(ref_pool, sizeof(float), D_MODEL, f);
    fread(ref_logits, sizeof(float), NUM_CLASSES, f);
    fread(ref_probs, sizeof(float), NUM_CLASSES, f);

    fclose(f);

    printf("Validation tensors loaded.\n");
}

void load_weights(const char* filename) {

    FILE* f = fopen(filename, "rb");
    if (!f) {
        printf("Failed to open weights file\n");
        return;
    }
       
           
    
   
   //fread(hilbert_indices, sizeof(int32_t), SEQ_LEN, f);

   
    
    fread(uproject_w, sizeof(float), D_MODEL * MAX_CHANNELS, f);
    fread(uproject_b, sizeof(float), D_MODEL, f);

    fread(s4d1_log_dt, sizeof(float), D_MODEL, f);
    fread(s4d1_log_A_real, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d1_A_imag, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d1_C_re, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d1_C_im, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d1_D, sizeof(float), D_MODEL, f);

    fread(s4d2_log_dt, sizeof(float), D_MODEL, f);
    fread(s4d2_log_A_real, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d2_A_imag, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d2_C_re, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d2_C_im, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d2_D, sizeof(float), D_MODEL, f);

    fread(fc_w, sizeof(float), NUM_CLASSES * D_MODEL, f);
    fread(fc_b, sizeof(float), NUM_CLASSES, f);

    fclose(f);

    printf("Weights loaded successfully.\n");
}
/* Convert an image into a Hilbert sequence (placeholder) */

void d2xy(int n, int d, int *x, int *y) {
    if (n == 1) {
        *x = 0;
        *y = 0;
        return;
    }
    int half = n / 2;
    int subquad_size = half * half;

    int q = d / subquad_size;
    int d_prime = d % subquad_size;

    int x_prime, y_prime;
    d2xy(half, d_prime, &x_prime, &y_prime);

    switch(q) {
        case 0: *x = y_prime; *y = x_prime; break;                // bottom-left
        case 1: *x = x_prime; *y = y_prime + half; break;        // top-left
        case 2: *x = x_prime + half; *y = y_prime + half; break; // top-right
        case 3: *x = half - 1 - y_prime + half; *y = half - 1 - x_prime; break; // bottom-right
    }
}

// Hilbert scan: reorder image into sequence
void hilbert_scan(float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
                  float seq[SEQ_LEN][MAX_CHANNELS]) {
    int hilbert_indices[SEQ_LEN];
    int d, row, col, c, x, y;


    // Generate Hilbert indices
    for (d = 0; d < SEQ_LEN; d++) {
        d2xy(IMG_SIZE, d, &x, &y);
        hilbert_indices[d] = y * IMG_SIZE + x;
    }
     for (int d = 0; d < SEQ_LEN; d++) {
    int idx = hilbert_indices[d];
    if (idx < 0 || idx >= IMG_SIZE*IMG_SIZE) {
        printf("Invalid hilbert index %d at d=%d\n", idx, d);
        exit(1);
    }
}
    // Reorder image into sequence
    for (d = 0; d < SEQ_LEN; d++) {
        int idx = hilbert_indices[d];
        row = idx / IMG_SIZE;
        col = idx % IMG_SIZE;

        for (c = 0; c < MAX_CHANNELS; c++) {
            seq[d][c] = image[c][row][col];
        }

    }
    
}

void linear_forward(
    const float* input,   // the sequence  [L x Din]
    const float* weight,  // learned weights [Dout x Din]
    const float* bias,    // learned bias [Dout]
    float* output,        // result [L x Dout]
    int L, int Din, int Dout
) {
    for (int i = 0; i < L; i++) {        // for each position in sequence
        for (int j = 0; j < Dout; j++) { // for each output feature we want
            
            float sum = bias[j];         // start with the bias for this output
            
            for (int k = 0; k < Din; k++) {  // mix all input features together
                sum += input[i * Din + k] * weight[j * Din + k];
            }
            
            output[i * Dout + j] = sum;  // store result for this position
        }
    }
}

/* same thing but for a single vector instead of a sequence
 * used at the end of the model: 64 features -> 4 class scores
 */
void linear_forward_vec(
    const float* input,   // single vector [Din]
    const float* weight,  // learned weights [Dout x Din]
    const float* bias,    // learned bias [Dout]
    float* output,        // result [Dout]
    int Din, int Dout
) {
    for (int j = 0; j < Dout; j++) {    // for each output feature we want
        
        float sum = bias[j];            // start with bias
        
        for (int k = 0; k < Din; k++) { // mix all input features together
            sum += input[k] * weight[j * Din + k];
        }
        
        output[j] = sum;
    }
}


/* basically for every pixel, compute 64 weighted sums of its 3 input values. 
   The weights determine what combinations are meaningful 
   — and those were learned during training.
 */

/* squish each value smoothly — negatives get suppressed, positives pass through
 * formula: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 * This is applied element-wise to the entire array
 * without it the whole model would be linear and couldn't learn complex patterns
 * done in-place to save memory, matches PyTorch's GELU exactly
 */
static float my_exp(float x) {
    float result = 1.0f, term = 1.0f;
    for (int i = 1; i < 20; i++) {
        term *= x / i;
        result += term;
    }
    return result;
}
static float my_tanh(float x) {
    float e2x = my_exp(2.0f * x);
    return (e2x - 1.0f) / (e2x + 1.0f);
}

void gelu(float* x, int n) {
    for (int i = 0; i < n; i++) {
        float v = x[i];
        /* inner term: sqrt(2/pi) * (x + 0.044715 * x^3) */
        float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + my_tanh(inner));
    }
}

/* convert 4 raw class scores into probabilities that sum to 1
 * find the biggest score and subtract it from everyone (prevents the numbers from getting astronomically large),
   then exponentiate everything so all values become positive, 
   then divide everyone by the total so they all sum to 1. 
 * done in-place on the output array
 */



void softmax(float* x, int n) {
    /* find the max value to subtract for numerical stability */
    float max = x[0];
    for (int i = 1; i < n; i++)
        if (x[i] > max) max = x[i];

    /* exponentiate each value after shifting by max */
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = my_exp(x[i] - max);
        sum += x[i];
    }

    /* divide by sum so all values add up to 1 */
    for (int i = 0; i < n; i++)
        x[i] /= sum;
}
/*`take_last_timestep()`** — After two rounds of S4D we still have `(4096, 64)` — 4096 positions. 
But we need just one vector to classify the whole image. 
We pick the very last position because by that point the S4D "memory" has processed every single pixel in the sequence.
We go from `(4096, 64)` down to just `(64)`.
*/

/* grab the last row of the sequence (the final timestep)
 * input is [L x D] stored flat, so last row starts at (L-1)*D
 * output is just [D] — a single vector summarizing the whole sequence
 */
void take_last_timestep(
    const float* input,  /* [L x D] full sequence */
    float* output,       /* [D] just the last position */
    int L, int D
) {
    for (int d = 0; d < D; d++) {
        /* last row in row-major: offset = (L-1) * D */
        output[d] = input[(L - 1) * D + d];
    }
}

/*`s4d_forward() — S4D processes the sequence so that each position's output depends on everything that came before it.
 By the end, position 4096's output has been influenced by all 4095 pixels before it. 
 We do this twice in a row to give the model more depth and understanding. 
*/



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
void model_forward(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float output[NUM_CLASSES],
    int num_channels
){


    /* 1. Hilbert */
    hilbert_scan(image, seq);
     float mse_h = compute_mse(
    (float*)seq,
    ref_seq,
    SEQ_LEN * MAX_CHANNELS
    );
    save_mses("Hilbert", mse_h);
    /* 2. Input projection */
    linear_forward(
        (float*)seq,
        uproject_w,
        uproject_b,
        proj,
        SEQ_LEN,
        num_channels,
        D_MODEL
    );
    float mse_proj = compute_mse(
    proj,
    ref_proj,
    SEQ_LEN * D_MODEL
   );
    save_mses("Projection", mse_proj);

    /* 3. S4D block 1 */
    s4d_forward(proj, s4_1,
        s4d1_log_dt, s4d1_log_A_real, s4d1_A_imag,
        s4d1_C_re, s4d1_C_im, s4d1_D,
        SEQ_LEN, D_MODEL);
      float mse_s4d1 = compute_mse(
    s4_1,
    ref_s4d1,
    SEQ_LEN * D_MODEL
    );
     save_mses("S4D1", mse_s4d1);
    gelu(s4_1, SEQ_LEN * D_MODEL);
      float mse_gelu1 = compute_mse(
    s4_1,
    ref_gelu1,
    SEQ_LEN * D_MODEL
);
save_mses("GELU1", mse_gelu1);
    /* 4. S4D block 2 */
    s4d_forward(s4_1, s4_2,
        s4d2_log_dt, s4d2_log_A_real, s4d2_A_imag,
        s4d2_C_re, s4d2_C_im, s4d2_D,
        SEQ_LEN, D_MODEL);
       float mse_s4d2 = compute_mse(
    s4_2,
    ref_s4d2,
    SEQ_LEN * D_MODEL
)     ;
     save_mses("S4D2", mse_s4d2);
    gelu(s4_2, SEQ_LEN * D_MODEL);
     
    /* 5. Pool */
    take_last_timestep(s4_2, pooled, SEQ_LEN, D_MODEL);
    float mse_pool = compute_mse(
    pooled,
    ref_pool,
    D_MODEL
    );
    save_mses("Pooling", mse_pool);
    /* 6. Classifier */
    linear_forward_vec(pooled, fc_w, fc_b,
                       output, D_MODEL, NUM_CLASSES);
     float mse_fc = compute_mse(
    output,
    ref_logits,
    NUM_CLASSES
   );
save_mses("FC", mse_fc);
    /* 7. Softmax */
    softmax(output, NUM_CLASSES);
    float mse_softmax = compute_mse(
    output,
    ref_probs,
    NUM_CLASSES
   );
  save_mses("Softmax", mse_softmax);
}
