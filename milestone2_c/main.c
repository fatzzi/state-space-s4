#include <stdio.h>
#include "nn.h"

int main() {

    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE];
    float output[NUM_CLASSES];

    // Load Hilbert indices
    load_weights();

    // Load test image
    FILE *f = fopen("test_image.bin", "rb");
    if (!f) {
        printf("Error opening test_image.bin\n");
        return 1;
    }

    fread(image, sizeof(float),
          MAX_CHANNELS * IMG_SIZE * IMG_SIZE, f);
    fclose(f);

    model_forward(image, output);

    return 0;
}