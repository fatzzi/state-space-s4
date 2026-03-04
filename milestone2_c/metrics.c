#include <stdio.h>
#include <math.h>
#include "nn.h"

/* Compute Mean Squared Error */
float compute_mse(float* a, float* b, int n) {
    float mse = 0.0f;
    for(int i = 0; i < n; i++) {
        float diff = a[i] - b[i];
        mse += diff * diff;
    }
    return mse / n;
}

/* Compute Mean Absolute Error */
float compute_mae(float* a, float* b, int n) {
    float mae = 0.0f;
    for(int i = 0; i < n; i++) {
        mae += fabsf(a[i] - b[i]);
    }
    return mae / n;
}

/* Save MSE & MAE to file */
void save_metrics(const char* layer, float mse, float mae) {
    FILE* f = fopen("validation_mse.txt", "a");
    if (!f) {
        printf("Error opening validation_metrics.txt\n");
        return;
    }
    fprintf(f, "%s - MSE: %f, MAE: %f\n", layer, mse, mae);
    fclose(f);
}