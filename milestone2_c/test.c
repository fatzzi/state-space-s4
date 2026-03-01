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
   // remove("validation_mse.txt");

    load_weights("/home/zonex/projects/state-space-s4/milestone2_c/weights.bin");
    load_validation_data("validation.bin");

    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE];
    float output[NUM_CLASSES];

    model_forward(image, output, 3);

    return 0;
}
