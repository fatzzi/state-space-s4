#include <stdio.h>
#include <math.h>
#include <string.h>
#include "nn.h"

void s4d_layer(float *in, float *out,
               float *log_delta, float *log_A_real, float *A_imag,
               float *C_re, float *C_im, float *D) {

    static float kernel[D_MODEL * SEQ_LEN];

    for (int h = 0; h < D_MODEL; h++) {
        float dt = expf(log_delta[h]);
        float *kh = kernel + h * SEQ_LEN;
        memset(kh, 0, SEQ_LEN * sizeof(float));

        for (int n = 0; n < D_STATE; n++) {
            float lr = -expf(log_A_real[h * D_STATE + n]);
            float li =  A_imag[h * D_STATE + n];
            float dtAr = lr * dt, dtAi = li * dt;
            float Abr = expf(dtAr) * cosf(dtAi);
            float Abi = expf(dtAr) * sinf(dtAi);
            float Cr = C_re[h * D_STATE + n];
            float Ci = C_im[h * D_STATE + n];
            float Am1r = Abr - 1.0f, Am1i = Abi;
            float num_r = Cr*Am1r - Ci*Am1i;
            float num_i = Cr*Am1i + Ci*Am1r;
            float denom = lr*lr + li*li;
            float Cbr = (num_r*lr + num_i*li) / denom;
            float Cbi = (num_i*lr - num_r*li) / denom;
            float Atr = 1.0f, Ati = 0.0f;
            for (int t = 0; t < SEQ_LEN; t++) {
                kh[t] += 2.0f * (Cbr*Atr - Cbi*Ati);
                float nr = Atr*Abr - Ati*Abi;
                float ni = Atr*Abi + Ati*Abr;
                Atr = nr; Ati = ni;
            }
        }

        for (int t = 0; t < SEQ_LEN; t++) {
            float acc = D[h] * in[t * D_MODEL + h];
            for (int j = 0; j <= t; j++)
                acc += kh[t - j] * in[j * D_MODEL + h];
            out[t * D_MODEL + h] = acc;
        }
    }
}

void test_s4d1(void) {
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
