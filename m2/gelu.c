/*GELU (Gaussian Error Linear Unit) is a smooth non-linear activation applied element-wise after each S4D layer. 
It multiplies each value by how likely it is to be positive 
Values well above zero pass through mostly unchanged, while negative values are suppressed. 
This smooth gating helps gradient flow during training and is the standard activation in modern sequence models.
*/
#include <stdio.h>
#include <math.h>
#include "nn.h"

/* applies GELU activation in-place using tanh approximation
 * computed in double precision to match PyTorch's internal accuracy */
void gelu_inplace(float *x, int n) {
    for (int i = 0; i < n; i++) {
        double v = (double)x[i];
        x[i] = (float)(0.5 * v * (1.0 + tanh(0.7978845608 * (v + 0.044715 * v * v * v))));
    }
}

void test_gelu1(void) {
    /* load s4d1 output, apply gelu, compare against python reference */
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
    /* load s4d2 output, apply gelu, extract last timestep and compare
     * no separate gelu2 ref exists so we validate via takelast output */
    static float buf[SEQ_LEN * D_MODEL];
    FILE *f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_s4d2_ref.bin", "rb");
    fread(buf, sizeof(float), SEQ_LEN * D_MODEL, f); fclose(f);
    gelu_inplace(buf, SEQ_LEN * D_MODEL);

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
