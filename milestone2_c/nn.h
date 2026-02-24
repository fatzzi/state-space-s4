#ifndef NN_H
#define NN_H
/* 
 * nn.h
 * ----
 * Header file for a simple neural network test framework.
 * Defines constants, function prototypes, and array sizes.
 */

/* Constants for image and model configuration */
#define IMG_SIZE 64        // Image width and height (square)
#define SEQ_LEN 4096       // Length of Hilbert scan sequence
#define MAX_CHANNELS 3     // Number of color channels (e.g., RGB)
#define D_MODEL 64         // Model embedding dimension (not used in test)
#define NUM_CLASSES 4      // Number of output classes
/* Load model weights from a file */
void load_weights(const char* filename);

/* Convert a 3D image into a sequence using Hilbert scanning */
void hilbert_scan(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float sequence[SEQ_LEN][MAX_CHANNELS]
);
/* Forward pass of the model: 
 * takes an image and outputs class scores.
 */
void model_forward(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float output[NUM_CLASSES]
);

#endif