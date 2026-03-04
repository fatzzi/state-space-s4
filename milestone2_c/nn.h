#ifndef NN_H
#define NN_H
#include <stdio.h>
#include <stdint.h>





/* -------------------- MODEL CONSTANTS -------------------- */
#define IMG_SIZE 64
#define SEQ_LEN (IMG_SIZE * IMG_SIZE)
#define MAX_CHANNELS 1

#define D_MODEL 64
#define D_STATE 64
#define D_STATE_HALF 32

#define NUM_CLASSES 4
/* -------------------- GLOBAL ARRAYS -------------------- */

/* Hilbert indices */
extern int32_t hilbert_indices[SEQ_LEN];

/* Layer weights */
extern float uproject_w[D_MODEL * MAX_CHANNELS];
extern float uproject_b[D_MODEL];

extern float s4d1_log_dt[D_MODEL];
extern float s4d1_log_A_real[D_MODEL * D_STATE_HALF];
extern float s4d1_A_imag[D_MODEL * D_STATE_HALF];
extern float s4d1_C_re[D_MODEL * D_STATE_HALF];
extern float s4d1_C_im[D_MODEL * D_STATE_HALF];
extern float s4d1_D[D_MODEL];

extern float s4d2_log_dt[D_MODEL];
extern float s4d2_log_A_real[D_MODEL * D_STATE_HALF];
extern float s4d2_A_imag[D_MODEL * D_STATE_HALF];
extern float s4d2_C_re[D_MODEL * D_STATE_HALF];
extern float s4d2_C_im[D_MODEL * D_STATE_HALF];
extern float s4d2_D[D_MODEL];

extern float fc_w[NUM_CLASSES * D_MODEL];
extern float fc_b[NUM_CLASSES];

/* Validation reference tensors */
extern float ref_seq[SEQ_LEN * MAX_CHANNELS];
extern float ref_proj[SEQ_LEN * D_MODEL];
extern float ref_s4d1[SEQ_LEN * D_MODEL];
extern float ref_gelu1[SEQ_LEN * D_MODEL];
extern float ref_s4d2[SEQ_LEN * D_MODEL];
extern float ref_pool[D_MODEL];
extern float ref_logits[NUM_CLASSES];
extern float ref_probs[NUM_CLASSES];

/* -------------------- COMPLEX NUMBER TYPE -------------------- */
typedef struct { float re, im; } Complex;
Complex cadd(Complex a, Complex b);
Complex cmul(Complex a, Complex b);
Complex cexp_c(Complex a);

/* -------------------- MATH HELPERS -------------------- */
float my_exp(float x);
float my_tanh(float x);
float my_sin(float x);
float my_cos(float x);

/* -------------------- VALIDATION -------------------- */
void save_mses(const char* layer, float mse);
float compute_mse(float* output, float* target, int size);
void load_validation_data(const char* filename);

/* -------------------- WEIGHT LOADING -------------------- */
void load_weights(const char* filename);
void load_hilbert_indices(const char* filename);

/* -------------------- LAYERS -------------------- */
void hilbert_scan(float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
                  float seq[SEQ_LEN][MAX_CHANNELS]);

void linear_forward(const float* input,
                    const float* weight,
                    const float* bias,
                    float* output,
                    int L, int Din, int Dout);

void linear_forward_vec(const float* input,
                        const float* weight,
                        const float* bias,
                        float* output,
                        int Din, int Dout);

void s4d_forward(const float* input,
                 float* output,
                 const float* log_delta,
                 const float* log_A_real,
                 const float* A_imag,
                 const float* C_re,
                 const float* C_im,
                 const float* D,
                 int L,
                 int H);

void take_last_timestep(const float* input,
                        float* output,
                        int L,
                        int D);

/* -------------------- ACTIVATIONS -------------------- */
void gelu(float* x, int n);
void softmax(float* x, int n);

/* -------------------- MODEL -------------------- */
void model_forward(float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
                   float output[NUM_CLASSES],
                   int num_channels);

/* -------------------- VALIDATION -------------------- */
void validate_model(float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
                    const char* output_file,
                    int num_channels);
float compute_mse(float* a, float* b, int n);
float compute_mae(float* a, float* b, int n);
void save_metrics(const char* layer, float mse, float mae) ;


#endif