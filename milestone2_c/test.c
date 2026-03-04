#include <stdio.h>
#include <math.h>
#include "nn.h"

/* 
 * test.c
 * ------
 * Test file for the simple neural network framework.
 * Runs a forward pass on a dummy image to check function calls.
 */

int main()
{
    remove("validation_mse.txt");

    // 1️⃣ Load model weights
    load_weights("/home/zonex/projects/state-space-s4/model_params/weights.bin");

    // 2️⃣ Load Hilbert indices
    load_hilbert_indices("/home/zonex/projects/state-space-s4/milestone2_c/hilbert_indices.bin");

    // 3️⃣ Load validation reference tensors
    load_validation_data("/home/zonex/projects/state-space-s4/milestone2_c/validation.bin");

    // 4️⃣ Load sample input image
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE];
    //load_sample("/home/zonex/projects/state-space-s4/milestone2_c/sample_0.bin", image);

    // 5️⃣ Allocate output
    float output[NUM_CLASSES];

    // 6️⃣ Forward pass
    model_forward(image, output, 1);

    return 0;
}