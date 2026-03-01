#ifndef NN_H
#define NN_H
#include <stdio.h>


/* -------------------- MODEL CONSTANTS -------------------- */

#define IMG_SIZE 64
#define SEQ_LEN 4096
#define MAX_CHANNELS 3

#define D_MODEL 64
#define D_STATE 64
#define D_STATE_HALF 32

#define NUM_CLASSES 4
/* -------------------- validation -------------------- */

#include "nn.h"


void save_mses(const char* layer, float mse);
float compute_mse(float* output, float* target, int size);
void load_validation_data(const char* filename);

/* -------------------- WEIGHT LOADING -------------------- */

void load_weights(const char* filename);


/* -------------------- LAYERS -------------------- */

void hilbert_scan(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float seq[SEQ_LEN][MAX_CHANNELS]
);

void linear_forward(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int L, int Din, int Dout
);

void linear_forward_vec(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int Din, int Dout
);

void s4d_forward(
    const float* input,
    float* output,
    const float* log_delta,
    const float* log_A_real,
    const float* A_imag,
    const float* C_re,
    const float* C_im,
    const float* D,
    int L,
    int H
);

void gelu(float* x, int n);
void softmax(float* x, int n);

void take_last_timestep(
    const float* input,
    float* output,
    int L,
    int D
);


/* -------------------- MODEL -------------------- */

void model_forward(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float output[NUM_CLASSES],
    int num_channels
);
/* -------------------- VALIDATION -------------------- */

void validate_model(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    const char* output_file,
    int num_channels
);


#endif