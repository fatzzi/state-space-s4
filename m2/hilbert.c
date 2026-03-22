/* The Hilbert scan converts a 2D galaxy image into a 1D sequence by reordering pixels according to a precomputed index table. 
Unlike row-major scanning which creates large spatial jumps at row boundaries, the Hilbert curve guarantees every consecutive pair of pixels in the sequence is also spatially adjacent in 2D. 
In C this is just a single lookup — out[d] = img[hilbert_idx[d]] — basically memory reordering. 
This locality preservation helps S4D's hidden state propagate spatial patterns more effectively.
*/

#include <stdio.h>
#include <math.h>
#include "nn.h"

/* reorders image pixels into a 1D sequence following the hilbert curve */
void hilbert_scan(const float *img, float *out) {
    for (int d = 0; d < SEQ_LEN; d++)
        out[d] = img[hilbert_idx[d]];  /* place pixel at hilbert position d */
}

void test_hilbert(void) {
    /* load test image */
    float img[SEQ_LEN];
    FILE *f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_input.bin", "rb");
    fread(img, sizeof(float), SEQ_LEN, f); fclose(f);

    /* run hilbert scan and load python reference */
    float out[SEQ_LEN], ref[SEQ_LEN];
    hilbert_scan(img, out);
    f = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_hilbert_ref.bin", "rb");
    fread(ref, sizeof(float), SEQ_LEN, f); fclose(f);

    /* compute error metrics */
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
