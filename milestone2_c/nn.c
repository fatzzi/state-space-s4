#include <stdio.h>
#include "nn.h"
static int hilbert_indices[SEQ_LEN];
/* 
 * nn.c
 * ----
 * Implementation of a simple test neural network framework.
 * Functions currently print debug info instead of real computation.
 */

void load_weights() {

    FILE* f = fopen("hilbert_indices.bin", "rb");
    if (!f) {
        printf("Error opening hilbert_indices.bin\n");
        return;
    }

    size_t read = fread(hilbert_indices, sizeof(int), SEQ_LEN, f);
    fclose(f);

    if (read != SEQ_LEN) {
        printf("Error: did not read correct number of indices\n");
        return;
    }

    printf("Hilbert indices loaded correctly.\n");
}

/* Convert an image into a Hilbert sequence (placeholder) */
void hilbert_scan(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float sequence[SEQ_LEN][MAX_CHANNELS]
) {

    for (int d = 0; d < SEQ_LEN; d++) {

        int idx = hilbert_indices[d];

        int row = idx / IMG_SIZE;
        int col = idx % IMG_SIZE;

        for (int c = 0; c < MAX_CHANNELS; c++) {
            sequence[d][c] = image[c][row][col];
        }
    }
}

/* Forward pass of the model (currently dummy) */
void model_forward(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float output[NUM_CLASSES]
) {

    float seq[SEQ_LEN][MAX_CHANNELS];

    hilbert_scan(image, seq);

    // Save C result
    FILE *f = fopen("hilbert_c.bin", "wb");
    fwrite(seq, sizeof(float),
           SEQ_LEN * MAX_CHANNELS, f);
    fclose(f);

    printf("Hilbert output saved.\n");

    // Dummy output
    for (int i = 0; i < NUM_CLASSES; i++)
        output[i] = 0.0f;
}