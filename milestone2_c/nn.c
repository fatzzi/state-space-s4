#include <stdio.h>
#include "nn.h"

/* 
 * nn.c
 * ----
 * Implementation of a simple test neural network framework.
 * Functions currently print debug info instead of real computation.
 */

/* Load model weights from a file (currently just prints filename) */
void load_weights(const char* filename) {
    printf("Loading weights from %s\n", filename);
}

/* Convert an image into a Hilbert sequence (placeholder) */
void hilbert_scan(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float sequence[SEQ_LEN][MAX_CHANNELS]
) {
    printf("Hilbert scan called\n");
    // Actual Hilbert scan logic would go here
}

/* Forward pass of the model (currently dummy) */
void model_forward(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float output[NUM_CLASSES]
) {
    printf("Model forward called\n");

    // Convert image to sequence using Hilbert scan
    float seq[SEQ_LEN][MAX_CHANNELS];
    hilbert_scan(image, seq);

    // Initialize output to zeros (dummy output)
    for (int i = 0; i < NUM_CLASSES; i++)
        output[i] = 0.0f;
}