#include <stdio.h>
#include <stdint.h>
#include "nn.h"

/* Load model weights */
void load_weights(const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) { printf("Cannot open weights file\n"); return; }

    fread(hilbert_indices, sizeof(int32_t), SEQ_LEN, f);  // if weights file includes hilbert

    fread(uproject_w, sizeof(float), D_MODEL * MAX_CHANNELS, f);
    fread(uproject_b, sizeof(float), D_MODEL, f);

    fread(s4d1_log_dt, sizeof(float), D_MODEL, f);
    fread(s4d1_log_A_real, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d1_A_imag, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d1_C_re, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d1_C_im, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d1_D, sizeof(float), D_MODEL, f);

    fread(s4d2_log_dt, sizeof(float), D_MODEL, f);
    fread(s4d2_log_A_real, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d2_A_imag, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d2_C_re, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d2_C_im, sizeof(float), D_MODEL * D_STATE_HALF, f);
    fread(s4d2_D, sizeof(float), D_MODEL, f);

    fread(fc_w, sizeof(float), NUM_CLASSES * D_MODEL, f);
    fread(fc_b, sizeof(float), NUM_CLASSES, f);

    fclose(f);
    printf("Weights loaded successfully.\n");
}

/* Load hilbert indices */
void load_hilbert_indices(const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) { printf("Cannot open hilbert_indices.bin\n"); return; }
    fread(hilbert_indices, sizeof(int32_t), SEQ_LEN, f);

    fclose(f);
    printf("Hilbert indices loaded.\n");

    // debug check
    for(int i=0;i<10;i++)
        printf("idx[%d] = %d\n", i, hilbert_indices[i]);
}

/* Load validation tensors */
void load_validation_data(const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) { printf("Cannot open validation.bin\n"); return; }

    fread(ref_seq, sizeof(float), SEQ_LEN * MAX_CHANNELS, f);
    fread(ref_proj, sizeof(float), SEQ_LEN * D_MODEL, f);
    fread(ref_s4d1, sizeof(float), SEQ_LEN * D_MODEL, f);
    fread(ref_gelu1, sizeof(float), SEQ_LEN * D_MODEL, f);
    fread(ref_s4d2, sizeof(float), SEQ_LEN * D_MODEL, f);
    fread(ref_pool, sizeof(float), D_MODEL, f);
    fread(ref_logits, sizeof(float), NUM_CLASSES, f);
    fread(ref_probs, sizeof(float), NUM_CLASSES, f);

    fclose(f);
    printf("Validation tensors loaded.\n");
}

/* Load sample image */
void load_sample(const char* filename, float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE]) {
    FILE* f = fopen(filename, "rb");
    if (!f) { printf("Cannot open sample file\n"); return; }

    fread(image, sizeof(float), MAX_CHANNELS * IMG_SIZE * IMG_SIZE, f);
    fclose(f);
    printf("Sample image loaded.\n");
}