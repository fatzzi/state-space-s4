#include <stdio.h>
#include "nn.h"

/* Helper math functions */
float my_exp(float x);
float my_tanh(float x);

/* GELU activation */
void gelu(float* x, int n) {
    for (int i = 0; i < n; i++) {
        float v = x[i];
        float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + my_tanh(inner));
    }
}

/* Softmax */
void softmax(float* x, int n) {
    float max = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];

    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = my_exp(x[i] - max);
        sum += x[i];
    }
    for (int i = 0; i < n; i++)
        x[i] /= sum;
}