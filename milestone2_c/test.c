#include <stdio.h>
#include <math.h>
#include "nn.h"

/* 
 * test.c
 * ------
 * Test file for the simple neural network framework.
 * Runs a forward pass on a dummy image to check function calls.
 */

int main() {

    // Create a dummy image (all zeros)
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE] = {0};

    // Array to store output class scores
    float output[NUM_CLASSES];

    // Run forward pass of the model
    model_forward(image, output);

    printf("Test run completed.\n");

    return 0;
}