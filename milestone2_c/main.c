#include <stdio.h>
#include "nn.h"

int main() {

    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE] = {0}; //test run
    float output[NUM_CLASSES];

    load_weights("../model_params/weights.bin"); 

    model_forward(image, output);

    printf("Output:\n");
    for (int i = 0; i < NUM_CLASSES; i++)
        printf("%f ", output[i]);

    printf("\n");

    return 0;
}