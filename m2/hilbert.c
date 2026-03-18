#include <stdio.h>
#include <math.h>
#include "nn.h"

void hilbert_scan(const float *img, float *out) {
    for (int d = 0; d < SEQ_LEN; d++)
        out[d] = img[hilbert_idx[d]];
}

void test_hilbert(void) {
    float img[SEQ_LEN];
    FILE *f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_input.bin", "rb");
    fread(img, sizeof(float), SEQ_LEN, f); fclose(f);

    float out[SEQ_LEN], ref[SEQ_LEN];
    hilbert_scan(img, out);

    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_hilbert_ref.bin", "rb");
    fread(ref, sizeof(float), SEQ_LEN, f); fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    for (int i = 0; i < SEQ_LEN; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        mse += d*d; mae += d; if (d > maxe) maxe = d;
    }
    mse /= SEQ_LEN; mae /= SEQ_LEN;

    printf("\nHilbert scan validation:\n");
    printf("  MSE=%.2e  MAE=%.2e  MAX=%.2e  %s\n",
           mse, mae, maxe, (mse < 1e-12 && mae < 1e-12) ? "PASS" : "FAIL");
}
