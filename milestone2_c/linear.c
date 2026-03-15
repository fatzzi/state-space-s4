#include "nn.h"

// Sequence linear layer: [L x Din] -> [L x Dout]
void linear_forward(const float* input,
                    const float* weight,
                    const float* bias,
                    float* output,
                    int L, int Din, int Dout) {
    for (int i = 0; i < L; i++) {
        for (int j = 0; j < Dout; j++) {
            float sum = bias[j];
            for (int k = 0; k < Din; k++)
                sum += input[i * Din + k] * weight[j * Din + k];
            output[i * Dout + j] = sum;
        }
    }
}

// Single vector linear layer: [Din] -> [Dout]
void linear_forward_vec(const float* input,
                        const float* weight,
                        const float* bias,
                        float* output,
                        int Din, int Dout) {
    for (int j = 0; j < Dout; j++) {
        float sum = bias[j];
        for (int k = 0; k < Din; k++)
            sum += input[k] * weight[j * Din + k];
        output[j] = sum;
    }
}