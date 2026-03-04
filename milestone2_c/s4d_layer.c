#include "nn.h"


void s4d_forward(
    const float* input,       // [L x H]
    float* output,            // [L x H]
    const float* log_delta,   // [H]
    const float* log_A_real,  // [H x N/2]
    const float* A_imag,      // [H x N/2]
    const float* C_re,        // [H x N/2]
    const float* C_im,        // [H x N/2]
    const float* D,           // [H]
    int L,
    int H
) {
    for (int h = 0; h < H; h++) {
        float delta = my_exp(log_delta[h]);

        Complex A_disc[D_STATE_HALF];
        Complex C_disc[D_STATE_HALF];

        for (int n = 0; n < D_STATE_HALF; n++) {
            Complex lambda = {-my_exp(log_A_real[h*D_STATE_HALF+n]),
                              A_imag[h*D_STATE_HALF+n]};
            Complex delta_lambda = {lambda.re * delta, lambda.im * delta};
            A_disc[n] = cexp_c(delta_lambda);
            C_disc[n] = (Complex){C_re[h*D_STATE_HALF+n], C_im[h*D_STATE_HALF+n]};
        }

        Complex A_pow[D_STATE_HALF];
        for (int n = 0; n < D_STATE_HALF; n++)
            A_pow[n] = (Complex){1.0f, 0.0f};

        float kernel[L];
        for (int t = 0; t < L; t++) {
            float kt = 0.0f;
            for (int n = 0; n < D_STATE_HALF; n++) {
                Complex val = cmul(C_disc[n], A_pow[n]);
                kt += 2.0f * val.re;
                A_pow[n] = cmul(A_pow[n], A_disc[n]);
            }
            kernel[t] = kt;
        }

        for (int k = 0; k < L; k++) {
            float y = D[h] * input[k*H + h];
            for (int j = 0; j <= k; j++)
                y += kernel[j] * input[(k-j)*H + h];
            output[k*H + h] = y;
        }
    }
}
