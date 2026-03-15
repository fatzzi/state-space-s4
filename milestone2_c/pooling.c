#include "nn.h"

void take_last_timestep(const float* input,
                        float* output,
                        int L, int D) {
    for (int d = 0; d < D; d++)
        output[d] = input[(L-1)*D + d];
} 