#include <stdio.h>
#include <stdlib.h>
#include "nn.h"

/* Prototypes from io.c and metrics.c */
void load_weights(const char*);
void load_hilbert_indices(const char*);
void load_validation_data(const char*);
void load_sample(const char*, float[MAX_CHANNELS][IMG_SIZE][IMG_SIZE]);
float compute_mse(float*, float*, int);
float compute_mae(float*, float*, int);
void save_metrics(const char*, float, float);

int argmax(float* arr, int n) {
    int idx = 0;
    float max = arr[0];
    for(int i=1;i<n;i++){
        if(arr[i] > max){
            max = arr[i];
            idx = i;
        }
    }
    return idx;
}

int main(int argc, char* argv[]) {
    if(argc != 2) {
        printf("Usage: %s <input_image_file>\n", argv[0]);
        return 1;
    }

    const char* sample_file = argv[1];

    /* Clear metrics file */
    remove("validation_mse.txt");

    /* Load weights, indices, validation tensors */
    load_weights("model_params/weights.bin");
    load_hilbert_indices("milestone2_c/hilbert_indices.bin");
    load_validation_data("milestone2_c/validation.bin");

    /* Load sample image */
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE];
    load_sample(sample_file, image);

    /* Forward pass */
    float output[NUM_CLASSES];
    model_forward(image, output, MAX_CHANNELS);

   float mse = compute_mse(output, ref_logits, NUM_CLASSES);
   float mae = compute_mae(output, ref_logits, NUM_CLASSES);

     save_metrics("Output Layer", mse, mae);

    /* Print class probabilities */
    printf("Class Probabilities:\n");
    for(int i=0;i<NUM_CLASSES;i++)
        printf("Class %d: %f\n", i, output[i]);

    /* Print predicted class */
    int pred = argmax(output, NUM_CLASSES);
    printf("Predicted Class: %d\n", pred);

    return 0;
}
