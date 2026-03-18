#include <stdio.h>
#include <math.h>
#include "nn.h"

void uproject_layer(const float *in, float *out) {
    for (int t = 0; t < SEQ_LEN; t++)
        for (int o = 0; o < D_MODEL; o++)
            out[t * D_MODEL + o] = uproject_b[o] + in[t] * uproject_w[o];
}

void test_uproject(void) {
    float img[SEQ_LEN];
    FILE *f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_input.bin", "rb");
    fread(img, sizeof(float), SEQ_LEN, f); fclose(f);

    float hilbert_out[SEQ_LEN];
    hilbert_scan(img, hilbert_out);

    static float out[SEQ_LEN * D_MODEL];
    uproject_layer(hilbert_out, out);

    static float ref[SEQ_LEN * D_MODEL];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_uproject_ref.bin", "rb");
    fread(ref, sizeof(float), SEQ_LEN * D_MODEL, f); fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    int n = SEQ_LEN * D_MODEL;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d*d; mae += d; if (d > maxe) maxe = d;
    }
    mse /= n; mae /= n;

    printf("\nUProject validation:\n");
    printf("  MSE=%.2e  MAE=%.2e  MAX=%.2e  %s\n",
           mse, mae, maxe, (mse < 1e-8 && mae < 1e-6) ? "PASS" : "FAIL");
}
