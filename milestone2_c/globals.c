#include "nn.h"
#include <stdint.h>

/* Hilbert indices */
int32_t hilbert_indices[SEQ_LEN];

/* Layer weights */
float uproject_w[D_MODEL * MAX_CHANNELS];
float uproject_b[D_MODEL];

float s4d1_log_dt[D_MODEL];
float s4d1_log_A_real[D_MODEL * D_STATE_HALF];
float s4d1_A_imag[D_MODEL * D_STATE_HALF];
float s4d1_C_re[D_MODEL * D_STATE_HALF];
float s4d1_C_im[D_MODEL * D_STATE_HALF];
float s4d1_D[D_MODEL];

float s4d2_log_dt[D_MODEL];
float s4d2_log_A_real[D_MODEL * D_STATE_HALF];
float s4d2_A_imag[D_MODEL * D_STATE_HALF];
float s4d2_C_re[D_MODEL * D_STATE_HALF];
float s4d2_C_im[D_MODEL * D_STATE_HALF];
float s4d2_D[D_MODEL];

float fc_w[NUM_CLASSES * D_MODEL];
float fc_b[NUM_CLASSES];

/* Validation reference tensors */
float ref_seq[SEQ_LEN * MAX_CHANNELS];
float ref_proj[SEQ_LEN * D_MODEL];
float ref_s4d1[SEQ_LEN * D_MODEL];
float ref_gelu1[SEQ_LEN * D_MODEL];
float ref_s4d2[SEQ_LEN * D_MODEL];
float ref_pool[D_MODEL];
float ref_logits[NUM_CLASSES];
float ref_probs[NUM_CLASSES];