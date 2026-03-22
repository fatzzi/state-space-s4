/*For each of the 64 feature dimensions, 
S4D first builds a convolution kernel by computing powers of the discretized state matrix A_bar and projecting through C_bar 
this encodes how much each past position contributes to the current output. 
It then applies this kernel as a causal convolution over the 4096-length sequence, meaning each output position is a weighted sum of all previous inputs. 
The diagonal parameterization of A means the complex exponentials and kernel powers reduce to scalar operations per state, making it tractable without full matrix multiplication.
*/

#include <stdio.h>
#include <math.h>
#include <string.h>
#include "nn.h"

/* S4D layer: builds a convolution kernel from diagonal SSM parameters
 * then applies causal convolution + skip connection for each feature */
void s4d_layer(float *in, float *out,
               float *log_delta, float *log_A_real, float *A_imag,
               float *C_re, float *C_im, float *D) {

    static float kernel[D_MODEL * SEQ_LEN];

    for (int h = 0; h < D_MODEL; h++) {
        float dt = expf(log_delta[h]);
        float *kh = kernel + h * SEQ_LEN;
        memset(kh, 0, SEQ_LEN * sizeof(float));

        /* compute kernel by summing contributions from all 32 diagonal states */
        for (int n = 0; n < D_STATE; n++) {
            /* reconstruct complex eigenvalue lambda = -exp(log_A_real) + i*A_imag */
            float lr = -expf(log_A_real[h * D_STATE + n]);
            float li =  A_imag[h * D_STATE + n];

            /* discretize: A_bar = exp(lambda * dt) */
            float dtAr = lr * dt, dtAi = li * dt;
            float Abr = expf(dtAr) * cosf(dtAi);
            float Abi = expf(dtAr) * sinf(dtAi);

            /* compute C_bar = C * (A_bar - 1) / lambda */
            float Cr = C_re[h * D_STATE + n];
            float Ci = C_im[h * D_STATE + n];
            float Am1r = Abr - 1.0f, Am1i = Abi;
            float num_r = Cr*Am1r - Ci*Am1i;
            float num_i = Cr*Am1i + Ci*Am1r;
            float denom = lr*lr + li*li;
            float Cbr = (num_r*lr + num_i*li) / denom;
            float Cbi = (num_i*lr - num_r*li) / denom;

            /* accumulate kernel[t] += 2 * Re(C_bar * A_bar^t) */
            float Atr = 1.0f, Ati = 0.0f;
            for (int t = 0; t < SEQ_LEN; t++) {
                kh[t] += 2.0f * (Cbr*Atr - Cbi*Ati);
                float nr = Atr*Abr - Ati*Abi;
                float ni = Atr*Abi + Ati*Abr;
                Atr = nr; Ati = ni;
            }
        }

        /* causal convolution + skip connection: y[t] = D*u[t] + sum_j K[t-j]*u[j] */
        for (int t = 0; t < SEQ_LEN; t++) {
            float acc = D[h] * in[t * D_MODEL + h];
            for (int j = 0; j <= t; j++)
                acc += kh[t - j] * in[j * D_MODEL + h];
            out[t * D_MODEL + h] = acc;
        }
    }
}

void test_s4d1(void) {
    /* load uproject output, run s4d layer 1, compare against python reference */
    static float in[SEQ_LEN * D_MODEL];
    FILE *f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_uproject_ref.bin", "rb");
    fread(in, sizeof(float), SEQ_LEN * D_MODEL, f); fclose(f);

    static float out[SEQ_LEN * D_MODEL];
    s4d_layer(in, out, s4d1_log_delta, s4d1_log_A_real, s4d1_A_imag, s4d1_C_re, s4d1_C_im, s4d1_D);

    static float ref[SEQ_LEN * D_MODEL];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_s4d1_ref.bin", "rb");
    fread(ref, sizeof(float), SEQ_LEN * D_MODEL, f); fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    int n = SEQ_LEN * D_MODEL;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d*d; mae += d; if (d > maxe) maxe = d;
    }
    mse /= n; mae /= n;
    printf("\nS4D Layer 1 validation:\n");
    printf("  MSE=%.2e  MAE=%.2e  MAX=%.2e  %s\n",
           mse, mae, maxe, (mse < 1e-7 && mae < 1e-4) ? "PASS" : "FAIL");
}

void test_s4d2(void) {
    /* load gelu1 output, run s4d layer 2, compare against python reference */
    static float in[SEQ_LEN * D_MODEL];
    FILE *f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_gelu1_ref.bin", "rb");
    fread(in, sizeof(float), SEQ_LEN * D_MODEL, f); fclose(f);

    static float out[SEQ_LEN * D_MODEL];
    s4d_layer(in, out, s4d2_log_delta, s4d2_log_A_real, s4d2_A_imag, s4d2_C_re, s4d2_C_im, s4d2_D);

    static float ref[SEQ_LEN * D_MODEL];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_s4d2_ref.bin", "rb");
    fread(ref, sizeof(float), SEQ_LEN * D_MODEL, f); fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    int n = SEQ_LEN * D_MODEL;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d*d; mae += d; if (d > maxe) maxe = d;
    }
    mse /= n; mae /= n;
    printf("\nS4D Layer 2 validation:\n");
    printf("  MSE=%.2e  MAE=%.2e  MAX=%.2e  %s\n",
           mse, mae, maxe, (mse < 1e-7 && mae < 1e-4) ? "PASS" : "FAIL");
}
