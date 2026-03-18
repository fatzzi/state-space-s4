#include <stdio.h>
#include <math.h>
#include "nn.h"

void gelu_inplace(float *x, int n) {
    for (int i = 0; i < n; i++) {
        double v = (double)x[i];
        x[i] = (float)(0.5 * v * (1.0 + tanh(0.7978845608 * (v + 0.044715 * v * v * v))));
    }
}

void test_gelu1(void) {
    static float buf[SEQ_LEN * D_MODEL];
    FILE *f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_s4d1_ref.bin", "rb");
    fread(buf, sizeof(float), SEQ_LEN * D_MODEL, f); fclose(f);
    gelu_inplace(buf, SEQ_LEN * D_MODEL);

    static float ref[SEQ_LEN * D_MODEL];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_gelu1_ref.bin", "rb");
    fread(ref, sizeof(float), SEQ_LEN * D_MODEL, f); fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    int n = SEQ_LEN * D_MODEL;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)buf[i] - (double)ref[i]);
        mse += d*d; mae += d; if (d > maxe) maxe = d;
    }
    mse /= n; mae /= n;
    printf("\nGELU 1 validation:\n");
    printf("  MSE=%.2e  MAE=%.2e  MAX=%.2e  %s\n",
           mse, mae, maxe, (mse < 1e-7 && mae < 5e-4) ? "PASS" : "FAIL");
}

void test_gelu2(void) {
    static float buf[SEQ_LEN * D_MODEL];
    FILE *f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_s4d2_ref.bin", "rb");
    fread(buf, sizeof(float), SEQ_LEN * D_MODEL, f); fclose(f);
    gelu_inplace(buf, SEQ_LEN * D_MODEL);

    /* no separate gelu2 ref — validate by checking takelast output */
    float out[D_MODEL];
    for (int i = 0; i < D_MODEL; i++)
        out[i] = buf[(SEQ_LEN - 1) * D_MODEL + i];

    float ref[D_MODEL];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_takelast_ref.bin", "rb");
    fread(ref, sizeof(float), D_MODEL, f); fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    for (int i = 0; i < D_MODEL; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d*d; mae += d; if (d > maxe) maxe = d;
    }
    mse /= D_MODEL; mae /= D_MODEL;
    printf("\nGELU 2 + TakeLastTimestep validation:\n");
    printf("  MSE=%.2e  MAE=%.2e  MAX=%.2e  %s\n",
           mse, mae, maxe, (mse < 1e-6 && mae < 1e-4) ? "PASS" : "FAIL");
}
