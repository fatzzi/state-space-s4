#include <stdio.h>
#include <math.h>
#include "nn.h"

void takelast(const float *in, float *out) {
    const float *last = in + (SEQ_LEN - 1) * D_MODEL;
    for (int i = 0; i < D_MODEL; i++)
        out[i] = last[i];
}

void test_takelast(void) {
    static float buf[SEQ_LEN * D_MODEL];
    FILE *f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_s4d2_ref.bin", "rb");
    fread(buf, sizeof(float), SEQ_LEN * D_MODEL, f); fclose(f);
    gelu_inplace(buf, SEQ_LEN * D_MODEL);

    float out[D_MODEL], ref[D_MODEL];
    takelast(buf, out);

    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_takelast_ref.bin", "rb");
    fread(ref, sizeof(float), D_MODEL, f); fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    for (int i = 0; i < D_MODEL; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d*d; mae += d; if (d > maxe) maxe = d;
    }
    mse /= D_MODEL; mae /= D_MODEL;
    printf("\nTakeLastTimestep validation:\n");
    printf("  MSE=%.2e  MAE=%.2e  MAX=%.2e  %s\n",
           mse, mae, maxe, (mse < 1e-6 && mae < 1e-4) ? "PASS" : "FAIL");
}
