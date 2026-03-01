#include <stdio.h>
#include "nn.h"


/*int main() {

    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE];
    float output[NUM_CLASSES];

    
    load_weights("../model_params/weights.bin"); 
   load_validation_data("validation.bin");
    // Load test image
    FILE *f = fopen("test_image.bin", "rb");
    if (!f) {
        printf("Error opening test_image.bin\n");
        return 1;
    }

    fread(image, sizeof(float),
          MAX_CHANNELS * IMG_SIZE * IMG_SIZE, f);
    fclose(f);

    model_forward(image, output, MAX_CHANNELS); // RGB

    return 0;
}*/
int main(int argc, char** argv)
{
    load_weights("weights.bin");

    
    load_validation_data("validation.bin");

    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE];
    float output[NUM_CLASSES];

    /* load or create test image */

    model_forward(image, output, MAX_CHANNELS);

    return 0;
}
