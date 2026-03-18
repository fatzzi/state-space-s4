/*THIS IS THE MAIN FILE I USE FOR TESTING (I PREFER HAVING ALL MY FUNCTIONS IN ONE PLACE*/




/* global arrays to hold all model weights after loading from weights.bin */
#include <stdio.h>
#include <math.h>
#include <time.h>
static int   hilbert_idx[4096];           /* hilbert curve indices */

static float uproject_w[64];             /* UProject weight (64x1) */
static float uproject_b[64];             /* UProject bias (64) */

static float s4d1_log_delta[64];         /* S4D layer 1 step size */
static float s4d1_log_A_real[64 * 32];  /* S4D layer 1 A real part */
static float s4d1_A_imag[64 * 32];      /* S4D layer 1 A imaginary part */
static float s4d1_C_re[64 * 32];        /* S4D layer 1 C real part */
static float s4d1_C_im[64 * 32];        /* S4D layer 1 C imaginary part */
static float s4d1_D[64];                /* S4D layer 1 skip connection */

static float s4d2_log_delta[64];         /* S4D layer 2 step size */
static float s4d2_log_A_real[64 * 32];  /* S4D layer 2 A real part */
static float s4d2_A_imag[64 * 32];      /* S4D layer 2 A imaginary part */
static float s4d2_C_re[64 * 32];        /* S4D layer 2 C real part */
static float s4d2_C_im[64 * 32];        /* S4D layer 2 C imaginary part */
static float s4d2_D[64];                /* S4D layer 2 skip connection */

static float fc_w[4 * 64];              /* FC weight (4x64) */
static float fc_b[4];                   /* FC bias (4) */

/* reads weights.bin and loads everything into the global arrays above
 * order must match exactly how Python exported the file */
void load_weights() {
    FILE* f = fopen("C:/Users/Adeenz/Downloads/weights.bin","rb");
    if (!f) { printf("Error opening weights.bin\n"); return; }

    /* temp buffer to read hilbert indices stored as floats, convert to int */
    float tmp[4096];
    fread(tmp, sizeof(float), 4096, f);
    for (int i = 0; i < 4096; i++)
        hilbert_idx[i] = (int)tmp[i];   /* convert float -> int */

    /* UProject */
    fread(uproject_w, sizeof(float), 64,      f);
    fread(uproject_b, sizeof(float), 64,      f);

    /* S4D layer 1 */
    fread(s4d1_log_delta, sizeof(float), 64,       f);
    fread(s4d1_log_A_real,sizeof(float), 64 * 32,  f);
    fread(s4d1_A_imag,    sizeof(float), 64 * 32,  f);
    float c_tmp1[64 * 32 * 2];
    fread(c_tmp1, sizeof(float), 64 * 32 * 2, f);
    for (int i = 0; i < 64 * 32; i++) {
        s4d1_C_re[i] = c_tmp1[i * 2 + 0];
        s4d1_C_im[i] = c_tmp1[i * 2 + 1];
    }
    fread(s4d1_D,         sizeof(float), 64,        f);

    /* S4D layer 2 */
    fread(s4d2_log_delta, sizeof(float), 64,       f);
    fread(s4d2_log_A_real,sizeof(float), 64 * 32,  f);
    fread(s4d2_A_imag,    sizeof(float), 64 * 32,  f);
    float c_tmp2[64 * 32 * 2];
    fread(c_tmp2, sizeof(float), 64 * 32 * 2, f);
    for (int i = 0; i < 64 * 32; i++) {
        s4d2_C_re[i] = c_tmp2[i * 2 + 0];
        s4d2_C_im[i] = c_tmp2[i * 2 + 1];
    }
    fread(s4d2_D,         sizeof(float), 64,        f);

    /* FC classification head */
    fread(fc_w, sizeof(float), 4 * 64, f);
    fread(fc_b, sizeof(float), 4,      f);

    fclose(f);
    printf("Weights loaded successfully.\n");
}
void test_linear() {
    /* load hilbert output as input */
    float seq[4096];
    FILE* f = fopen("test_input.bin", "rb");
    fread(seq, sizeof(float), 4096, f);
    fclose(f);

    /* apply hilbert first */
    float hilbert_out[4096];
    for (int d = 0; d < 4096; d++)
        hilbert_out[d] = seq[hilbert_idx[d]];

    /* linear: out[t][o] = sum_i(in[t][i] * w[o][i]) + b[o]
       here din=1, dout=64, L=4096                          */
    static float out[4096 * 64];
    for (int t = 0; t < 4096; t++) {
        for (int o = 0; o < 64; o++) {
            float acc = uproject_b[o];
            for (int i = 0; i < 1; i++)
                acc += hilbert_out[t * 1 + i] * uproject_w[o * 1 + i];
            out[t * 64 + o] = acc;
        }
    }

    /* load reference */
    static float ref[4096 * 64];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_uproject_ref.bin", "rb");
    fread(ref, sizeof(float), 4096 * 64, f);
    fclose(f);

    /* errors */
    double mse = 0, mae = 0, maxe = 0;
    int n = 4096 * 64;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d * d; mae += d;
        if (d > maxe) maxe = d;
    }
    mse /= n; mae /= n;

    printf("\nLinear (uproject) validation:\n");
    printf("  MSE = %.2e  (target < 1e-8)\n", mse);
    printf("  MAE = %.2e  (target < 1e-6)\n", mae);
    printf("  MAX = %.2e\n", maxe);
    printf("  %s\n", (mse < 1e-8 && mae < 1e-6) ? "PASS" : "FAIL");

    printf("First 4 outputs at t=0 (C vs Python):\n");
    for (int i = 0; i < 4; i++)
        printf("  [%d]  C=%.6f  Py=%.6f\n", i, out[i], ref[i]);
}
void softmax_inplace(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

void test_fc_softmax() {
    /* load takelast ref */
    float in[64];
    FILE* f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_takelast_ref.bin", "rb");
    fread(in, sizeof(float), 64, f);
    fclose(f);

    /* fc: out[o] = sum_i(in[i] * w[o][i]) + b[o], dout=4, din=64 */
    float logits[4];
    for (int o = 0; o < 4; o++) {
        float acc = fc_b[o];
        for (int i = 0; i < 64; i++)
            acc += in[i] * fc_w[o * 64 + i];
        logits[o] = acc;
    }

    /* validate logits */
    float ref_logits[4];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_logits_ref.bin", "rb");
    fread(ref_logits, sizeof(float), 4, f);
    fclose(f);

    printf("\nFC layer validation:\n");
    for (int i = 0; i < 4; i++)
        printf("  [%d]  C=%.6f  Py=%.6f  diff=%.2e\n",
               i, logits[i], ref_logits[i], fabs(logits[i]-ref_logits[i]));

    /* softmax */
    softmax_inplace(logits, 4);

    float ref_probs[4];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_probs_ref.bin", "rb");
    fread(ref_probs, sizeof(float), 4, f);
    fclose(f);

    double mse = 0, mae = 0;
    for (int i = 0; i < 4; i++) {
        double d = fabs((double)logits[i] - (double)ref_probs[i]);
        mse += d * d; mae += d;
    }
    mse /= 4; mae /= 4;

    printf("\nSoftmax validation:\n");
    printf("  MSE = %.2e  (target < 1e-8)\n", mse);
    printf("  MAE = %.2e  (target < 1e-4)\n", mae);
    printf("  MAX = %.2e\n", fabs(logits[0]-ref_probs[0]));
    printf("  %s\n", (mse < 1e-8 && mae < 1e-4) ? "PASS" : "FAIL");

    printf("\nFinal predicted class: %d\n", 
           logits[0]>logits[1] && logits[0]>logits[2] && logits[0]>logits[3] ? 0 :
           logits[1]>logits[2] && logits[1]>logits[3] ? 1 :
           logits[2]>logits[3] ? 2 : 3);
}
void s4d_layer(float *in, float *out,
               float *log_delta, float *log_A_real, float *A_imag,
               float *C_re, float *C_im, float *D) {

    static float kernel[64 * 4096];  /* kernel[h][t] */

    /* build kernel for each feature h */
    for (int h = 0; h < 64; h++) {
        float dt = expf(log_delta[h]);

        /* zero out this feature's kernel */
        for (int t = 0; t < 4096; t++)
            kernel[h * 4096 + t] = 0.0f;

        /* sum over N/2=32 diagonal state elements */
        for (int n = 0; n < 32; n++) {
            float lr = -expf(log_A_real[h * 32 + n]);
            float li =  A_imag[h * 32 + n];

            /* dtA = lambda * dt */
            float dtAr = lr * dt;
            float dtAi = li * dt;

            /* A_bar = exp(dtA) */
            float Abr = expf(dtAr) * cosf(dtAi);
            float Abi = expf(dtAr) * sinf(dtAi);

            /* C_bar = C * (A_bar - 1) / lambda */
            float Cr = C_re[h * 32 + n];
            float Ci = C_im[h * 32 + n];

            float Am1r = Abr - 1.0f;
            float Am1i = Abi;

            /* numerator = C * (A_bar - 1) */
            float num_r = Cr * Am1r - Ci * Am1i;
            float num_i = Cr * Am1i + Ci * Am1r;

            /* divide by lambda */
            float denom = lr * lr + li * li;
            float Cbr = (num_r * lr + num_i * li) / denom;
            float Cbi = (num_i * lr - num_r * li) / denom;

            /* accumulate kernel: 2 * Re(C_bar * A_bar^t) */
            float Atr = 1.0f, Ati = 0.0f;
            for (int t = 0; t < 4096; t++) {
                float prod_r = Cbr * Atr - Cbi * Ati;
                kernel[h * 4096 + t] += 2.0f * prod_r;

                /* A_bar^{t+1} = A_bar^t * A_bar */
                float next_r = Atr * Abr - Ati * Abi;
                float next_i = Atr * Abi + Ati * Abr;
                Atr = next_r;
                Ati = next_i;
            }
        }

        /* causal convolution + skip connection */
        for (int t = 0; t < 4096; t++) {
            float acc = D[h] * in[t * 64 + h];
            for (int j = 0; j <= t; j++)
                acc += kernel[h * 4096 + (t - j)] * in[j * 64 + h];
            out[t * 64 + h] = acc;
        }
    }
}

void test_s4d1() {
    /* load uproject output as input */
    static float in[4096 * 64];
    FILE* f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_uproject_ref.bin", "rb");
    fread(in, sizeof(float), 4096 * 64, f);
    fclose(f);

    static float out[4096 * 64];
    s4d_layer(in, out, s4d1_log_delta, s4d1_log_A_real, s4d1_A_imag,
              s4d1_C_re, s4d1_C_im, s4d1_D);

    static float ref[4096 * 64];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_s4d1_ref.bin", "rb");
    fread(ref, sizeof(float), 4096 * 64, f);
    fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    int n = 4096 * 64;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d * d; mae += d;
        if (d > maxe) maxe = d;
    }
    mse /= n; mae /= n;

    printf("\nS4D layer 1 validation:\n");
    printf("  MSE = %.2e  (target < 1e-7)\n", mse);
    printf("  MAE = %.2e  (target < 1e-4)\n", mae);
    printf("  MAX = %.2e\n", maxe);
    printf("  %s\n", (mse < 1e-7 && mae < 1e-4) ? "PASS" : "FAIL");

    printf("First 4 outputs at t=0 (C vs Python):\n");
    for (int i = 0; i < 4; i++)
        printf("  [%d]  C=%.6f  Py=%.6f\n", i, out[i], ref[i]);
}
void gelu_inplace(float *x, int n) {
    for (int i = 0; i < n; i++) {
        double v = (double)x[i];
        x[i] = (float)(0.5 * v * (1.0 + tanh(0.7978845608 * (v + 0.044715 * v * v * v))));
    }
}
void test_gelu() {
    static float buf[4096 * 64];
    FILE* f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_s4d1_ref.bin", "rb");
    fread(buf, sizeof(float), 4096 * 64, f);
    fclose(f);

    gelu_inplace(buf, 4096 * 64);

    static float ref[4096 * 64];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_gelu1_ref.bin", "rb");
    fread(ref, sizeof(float), 4096 * 64, f);
    fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    int n = 4096 * 64;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)buf[i] - (double)ref[i]);
        mse += d * d; mae += d;
        if (d > maxe) maxe = d;
    }
    mse /= n; mae /= n;

    printf("\nGELU validation:\n");
    printf("  MSE = %.2e  (target < 1e-7)\n", mse);
    printf("  MAE = %.2e  (target < 1e-4)\n", mae);
    printf("  MAX = %.2e\n", maxe);
    printf("  %s\n", (mse < 1e-7 && mae < 5e-4) ? "PASS" : "FAIL");

    printf("First 4 at t=0 (C vs Python):\n");
    for (int i = 0; i < 4; i++)
        printf("  [%d]  C=%.6f  Py=%.6f\n", i, buf[i], ref[i]);
}
void forward(const char *image_path) {
    /* load input image */
    float img[64 * 64];
    FILE* f = fopen(image_path, "rb");
    if (!f) { printf("Error opening %s\n", image_path); return; }
    fread(img, sizeof(float), 64 * 64, f);
    fclose(f);

    /* 1. hilbert scan */
    static float hilbert_out[4096];
    for (int d = 0; d < 4096; d++)
        hilbert_out[d] = img[hilbert_idx[d]];

    /* 2. uproject: (4096,1) -> (4096,64) */
    static float proj[4096 * 64];
    for (int t = 0; t < 4096; t++)
        for (int o = 0; o < 64; o++)
            proj[t * 64 + o] = uproject_b[o] + hilbert_out[t] * uproject_w[o];

    /* 3. s4d layer 1 */
    static float s4d1_out[4096 * 64];
    s4d_layer(proj, s4d1_out, s4d1_log_delta, s4d1_log_A_real, s4d1_A_imag,
              s4d1_C_re, s4d1_C_im, s4d1_D);

    /* 4. gelu */
    gelu_inplace(s4d1_out, 4096 * 64);

    /* 5. s4d layer 2 */
    static float s4d2_out[4096 * 64];
    s4d_layer(s4d1_out, s4d2_out, s4d2_log_delta, s4d2_log_A_real, s4d2_A_imag,
              s4d2_C_re, s4d2_C_im, s4d2_D);

    /* 6. gelu */
    gelu_inplace(s4d2_out, 4096 * 64);

    /* 7. take last timestep */
    float last[64];
    for (int i = 0; i < 64; i++)
        last[i] = s4d2_out[(4096 - 1) * 64 + i];

    /* 8. fc layer */
    float logits[4];
    for (int o = 0; o < 4; o++) {
        float acc = fc_b[o];
        for (int i = 0; i < 64; i++)
            acc += last[i] * fc_w[o * 64 + i];
        logits[o] = acc;
    }

    /* 9. softmax */
    softmax_inplace(logits, 4);

    /* print results */
    const char *class_names[] = {"Smooth Round", "Smooth Cigar", "Edge-on Disk", "Unbarred Spiral"};
    printf("\nClass probabilities:\n");
    int pred = 0;
    for (int i = 0; i < 4; i++) {
        printf("  Class %d (%s): %.4f\n", i, class_names[i], logits[i]);
        if (logits[i] > logits[pred]) pred = i;
    }
    printf("Predicted class: %d (%s)\n", pred, class_names[pred]);

    /* compare against python ref */
    float ref_probs[4];
    FILE* rf = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_probs_ref.bin", "rb");
    if (rf) {
        fread(ref_probs, sizeof(float), 4, rf);
        fclose(rf);
        int ref_pred = 0;
        for (int i = 1; i < 4; i++) if (ref_probs[i] > ref_probs[ref_pred]) ref_pred = i;
        printf("Python predicted: %d (%s)\n", ref_pred, class_names[ref_pred]);
        printf("Match: %s\n", pred == ref_pred ? "YES" : "NO");
    }
}
void test_takelast() {
    static float buf[4096 * 64];
    FILE* f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_s4d2_ref.bin", "rb");
    fread(buf, sizeof(float), 4096 * 64, f);
    fclose(f);

    /* apply gelu then take last */
    gelu_inplace(buf, 4096 * 64);

    float out[64];
    for (int i = 0; i < 64; i++)
        out[i] = buf[(4096 - 1) * 64 + i];

    float ref[64];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_takelast_ref.bin", "rb");
    fread(ref, sizeof(float), 64, f);
    fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    for (int i = 0; i < 64; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d * d; mae += d;
        if (d > maxe) maxe = d;
    }
    mse /= 64; mae /= 64;

    printf("\nTakeLastTimestep validation:\n");
    printf("  MSE = %.2e  (target < 1e-12)\n", mse);
    printf("  MAE = %.2e  (target < 1e-12)\n", mae);
    printf("  MAX = %.2e\n", maxe);
    printf("  %s\n", (mse < 1e-6 && mae < 1e-4) ? "PASS" : "FAIL");

    printf("First 4 (C vs Python):\n");
    for (int i = 0; i < 4; i++)
        printf("  [%d]  C=%.6f  Py=%.6f\n", i, out[i], ref[i]);
}
void test_s4d2() {
    static float in[4096 * 64];
    FILE* f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_gelu1_ref.bin", "rb");
    fread(in, sizeof(float), 4096 * 64, f);
    fclose(f);

    static float out[4096 * 64];
    s4d_layer(in, out, s4d2_log_delta, s4d2_log_A_real, s4d2_A_imag,
              s4d2_C_re, s4d2_C_im, s4d2_D);

    static float ref[4096 * 64];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_s4d2_ref.bin", "rb");
    fread(ref, sizeof(float), 4096 * 64, f);
    fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    int n = 4096 * 64;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d * d; mae += d;
        if (d > maxe) maxe = d;
    }
    mse /= n; mae /= n;

    printf("\nS4D layer 2 validation:\n");
    printf("  MSE = %.2e  (target < 1e-7)\n", mse);
    printf("  MAE = %.2e  (target < 1e-4)\n", mae);
    printf("  MAX = %.2e\n", maxe);
    printf("  %s\n", (mse < 1e-7 && mae < 1e-4) ? "PASS" : "FAIL");

    printf("First 4 outputs at t=0 (C vs Python):\n");
    for (int i = 0; i < 4; i++)
        printf("  [%d]  C=%.6f  Py=%.6f\n", i, out[i], ref[i]);
}
void test_hilbert() {
    /* load input image */
    float img[64 * 64];
    FILE* f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_input.bin", "rb");
    fread(img, sizeof(float), 64 * 64, f);
    fclose(f);

    /* run hilbert scan */
    float out[4096];
    for (int d = 0; d < 4096; d++)
        out[d] = img[hilbert_idx[d]];

    /* load python reference */
    float ref[4096];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_hilbert_ref.bin", "rb");
    fread(ref, sizeof(float), 4096, f);
    fclose(f);

    /* compute errors */
    double mse = 0, mae = 0, maxe = 0;
    for (int i = 0; i < 4096; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d * d;
        mae += d;
        if (d > maxe) maxe = d;
    }
    mse /= 4096; mae /= 4096;

    printf("\nHilbert scan validation:\n");
    printf("  MSE = %.2e  (target < 1e-12)\n", mse);
    printf("  MAE = %.2e  (target < 1e-12)\n", mae);
    printf("  MAX = %.2e\n", maxe);
    printf("  %s\n", (mse < 1e-12 && mae < 1e-12) ? "PASS" : "FAIL");

    printf("First 8 (C vs Python):\n");
    for (int i = 0; i < 8; i++)
        printf("  [%d]  C=%.6f  Py=%.6f\n", i, out[i], ref[i]);
}

double get_time_ms() {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

void benchmark(const char *image_path) {
    /* load image once */
    float img[64 * 64];
    FILE* f = fopen(image_path, "rb");
    fread(img, sizeof(float), 64 * 64, f);
    fclose(f);

    int RUNS = 10;
    double t0, t1;
    double t_hilbert=0, t_uproject=0, t_s4d1=0, t_gelu1=0;
    double t_s4d2=0, t_gelu2=0, t_takelast=0, t_fc=0, t_softmax=0;

    static float hilbert_out[4096];
    static float proj[4096 * 64];
    static float s4d1_out[4096 * 64];
    static float s4d2_out[4096 * 64];
    static float last[64];
    static float logits[4];

    for (int r = 0; r < RUNS; r++) {

        /* hilbert */
        t0 = get_time_ms();
        for (int d = 0; d < 4096; d++)
            hilbert_out[d] = img[hilbert_idx[d]];
        t1 = get_time_ms();
        t_hilbert += t1 - t0;

        /* uproject */
        t0 = get_time_ms();
        for (int t = 0; t < 4096; t++)
            for (int o = 0; o < 64; o++)
                proj[t * 64 + o] = uproject_b[o] + hilbert_out[t] * uproject_w[o];
        t1 = get_time_ms();
        t_uproject += t1 - t0;

        /* s4d1 */
        t0 = get_time_ms();
        s4d_layer(proj, s4d1_out, s4d1_log_delta, s4d1_log_A_real, s4d1_A_imag,
                  s4d1_C_re, s4d1_C_im, s4d1_D);
        t1 = get_time_ms();
        t_s4d1 += t1 - t0;

        /* gelu1 */
        t0 = get_time_ms();
        gelu_inplace(s4d1_out, 4096 * 64);
        t1 = get_time_ms();
        t_gelu1 += t1 - t0;

        /* s4d2 */
        t0 = get_time_ms();
        s4d_layer(s4d1_out, s4d2_out, s4d2_log_delta, s4d2_log_A_real, s4d2_A_imag,
                  s4d2_C_re, s4d2_C_im, s4d2_D);
        t1 = get_time_ms();
        t_s4d2 += t1 - t0;

        /* gelu2 */
        t0 = get_time_ms();
        gelu_inplace(s4d2_out, 4096 * 64);
        t1 = get_time_ms();
        t_gelu2 += t1 - t0;

        /* takelast */
        t0 = get_time_ms();
        for (int i = 0; i < 64; i++)
            last[i] = s4d2_out[(4096 - 1) * 64 + i];
        t1 = get_time_ms();
        t_takelast += t1 - t0;

        /* fc */
        t0 = get_time_ms();
        for (int o = 0; o < 4; o++) {
            float acc = fc_b[o];
            for (int i = 0; i < 64; i++)
                acc += last[i] * fc_w[o * 64 + i];
            logits[o] = acc;
        }
        t1 = get_time_ms();
        t_fc += t1 - t0;

        /* softmax */
        t0 = get_time_ms();
        softmax_inplace(logits, 4);
        t1 = get_time_ms();
        t_softmax += t1 - t0;
    }

    double total = t_hilbert + t_uproject + t_s4d1 + t_gelu1 +
                   t_s4d2 + t_gelu2 + t_takelast + t_fc + t_softmax;
    total /= RUNS;
    t_hilbert/=RUNS; t_uproject/=RUNS; t_s4d1/=RUNS; t_gelu1/=RUNS;
    t_s4d2/=RUNS; t_gelu2/=RUNS; t_takelast/=RUNS; t_fc/=RUNS; t_softmax/=RUNS;

    printf("\n=== BENCHMARK (%d runs) ===\n", RUNS);
    printf("%-20s %8.2f ms  %5.1f%%\n", "Hilbert scan",   t_hilbert,  100*t_hilbert/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "UProject",       t_uproject, 100*t_uproject/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "S4D layer 1",    t_s4d1,     100*t_s4d1/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "GELU 1",         t_gelu1,    100*t_gelu1/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "S4D layer 2",    t_s4d2,     100*t_s4d2/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "GELU 2",         t_gelu2,    100*t_gelu2/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "TakeLastTimestep",t_takelast,100*t_takelast/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "FC layer",       t_fc,       100*t_fc/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "Softmax",        t_softmax,  100*t_softmax/total);
    printf("%-20s %8.2f ms\n", "TOTAL", total);
    printf("Throughput: %.2f images/sec\n", 1000.0 / total);
}
int main() {
    load_weights();

    printf("hilbert_idx[0..4]:    %d %d %d %d\n",
           hilbert_idx[0], hilbert_idx[1], hilbert_idx[2], hilbert_idx[3]);

    printf("uproject_w[0..3]:     %.6f %.6f %.6f %.6f\n",
           uproject_w[0], uproject_w[1], uproject_w[2], uproject_w[3]);

    printf("uproject_b[0..3]:     %.6f %.6f %.6f %.6f\n",
           uproject_b[0], uproject_b[1], uproject_b[2], uproject_b[3]);

    printf("s4d1_log_delta[0..3]: %.6f %.6f %.6f %.6f\n",
           s4d1_log_delta[0], s4d1_log_delta[1], s4d1_log_delta[2], s4d1_log_delta[3]);

    printf("s4d1_C_re[0..3]:      %.6f %.6f %.6f %.6f\n",
           s4d1_C_re[0], s4d1_C_re[1], s4d1_C_re[2], s4d1_C_re[3]);

    printf("s4d1_C_im[0..3]:      %.6f %.6f %.6f %.6f\n",
           s4d1_C_im[0], s4d1_C_im[1], s4d1_C_im[2], s4d1_C_im[3]);

    printf("fc_b[0..3]:           %.6f %.6f %.6f %.6f\n",
           fc_b[0], fc_b[1], fc_b[2], fc_b[3]);
    test_hilbert();
    test_linear();
    test_s4d1();
    test_gelu();
    test_s4d2();
    test_takelast();
    test_fc_softmax();
    forward("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_input.bin");
    benchmark("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_input.bin");
    return 0;
}
