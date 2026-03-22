/* The FC layer multiplies the 64-dimensional summary vector by a (4×64) weight matrix.
Then it adds a bias, producing 4 raw logits — one per galaxy class. 
Softmax then converts these logits to probabilities by exponentiating and normalizing so they sum to 1. 
The max subtraction before expf is a standard numerical stability trick to prevent overflow.
*/

#include <stdio.h>
#include <math.h>
#include "nn.h"

#include <stdio.h>
#include <math.h>
#include "nn.h"

/* maps the 64-dim summary vector to 4 class logits using learned weights */
void fc_layer(const float *in, float *out) {
    for (int o = 0; o < NUM_CLASSES; o++) {
        float acc = fc_b[o];
        for (int i = 0; i < D_MODEL; i++)
            acc += in[i] * fc_w[o * D_MODEL + i];
        out[o] = acc;
    }
}

/* converts raw logits to probabilities that sum to 1
 * subtracts max first for numerical stability */
void softmax_inplace(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

void test_fc_softmax(void) {
    /* load takelast output, run fc layer, compare logits against python */
    float in[D_MODEL];
    FILE *f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_takelast_ref.bin", "rb");
    fread(in, sizeof(float), D_MODEL, f); fclose(f);

    float logits[NUM_CLASSES];
    fc_layer(in, logits);

    float ref_logits[NUM_CLASSES];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_logits_ref.bin", "rb");
    fread(ref_logits, sizeof(float), NUM_CLASSES, f); fclose(f);

    printf("\nFC layer validation:\n");
    for (int i = 0; i < NUM_CLASSES; i++)
        printf("  [%d]  C=%.6f  Py=%.6f  diff=%.2e\n",
               i, logits[i], ref_logits[i], fabs(logits[i] - ref_logits[i]));

    /* apply softmax on a copy and compare against python probabilities */
    float probs[NUM_CLASSES];
    for (int i = 0; i < NUM_CLASSES; i++) probs[i] = logits[i];
    softmax_inplace(probs, NUM_CLASSES);

    float ref_probs[NUM_CLASSES];
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_probs_ref.bin", "rb");
    fread(ref_probs, sizeof(float), NUM_CLASSES, f); fclose(f);

    double mse = 0, mae = 0, maxe = 0;
    for (int i = 0; i < NUM_CLASSES; i++) {
        double d = fabs((double)probs[i] - (double)ref_probs[i]);
        mse += d*d; mae += d; if (d > maxe) maxe = d;
    }
    mse /= NUM_CLASSES; mae /= NUM_CLASSES;

    printf("\nSoftmax validation:\n");
    printf("  MSE=%.2e  MAE=%.2e  MAX=%.2e  %s\n",
           mse, mae, maxe, (mse < 1e-8 && mae < 1e-4) ? "PASS" : "FAIL");

    int pred = 0;
    for (int i = 1; i < NUM_CLASSES; i++) if (probs[i] > probs[pred]) pred = i;
    printf("  Predicted class: %d\n", pred);
}
