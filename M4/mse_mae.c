#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>

void compute(const char *label, const char *path1, const char *path2)
{
    FILE *f1 = fopen(path1, "rb");
    FILE *f2 = fopen(path2, "rb");

    if (!f1) { fprintf(stderr, "[%s] Cannot open: %s\n", label, path1); return; }
    if (!f2) { fprintf(stderr, "[%s] Cannot open: %s\n", label, path2); fclose(f1); return; }

    fseek(f1, 0, SEEK_END); long size1 = ftell(f1); rewind(f1);
    fseek(f2, 0, SEEK_END); long size2 = ftell(f2); rewind(f2);

    if (size1 != size2) {
        fprintf(stderr, "[%s] File sizes differ (%ld vs %ld bytes)\n", label, size1, size2);
        fclose(f1); fclose(f2);
        return;
    }

    long n = size1 / sizeof(float);

    float *buf1 = (float *)malloc(size1);
    float *buf2 = (float *)malloc(size2);
    if (!buf1 || !buf2) { perror("malloc failed"); return; }

    if (fread(buf1, sizeof(float), n, f1) != (size_t)n) { perror("Read error file 1"); free(buf1); free(buf2); return; }
    if (fread(buf2, sizeof(float), n, f2) != (size_t)n) { perror("Read error file 2"); free(buf1); free(buf2); return; }

    fclose(f1);
    fclose(f2);

    double sum_sq  = 0.0;
    double sum_abs = 0.0;

    for (long i = 0; i < n; i++) {
        double diff = (double)buf1[i] - (double)buf2[i];
        sum_sq  += diff * diff;
        sum_abs += fabs(diff);
    }

    double mse = sum_sq  / (double)n;
    double mae = sum_abs / (double)n;

    printf("%s\n", label);
    printf("MSE: %.10f\n", mse);
    printf("MAE: %.10f\n", mae);
    printf("\n");

    free(buf1);
    free(buf2);
}

int main(void)
{
    compute("HILBERT",
        "C:\\Users\\Adeenz\\Downloads\\test_hilbert_ref.bin",
        "C:\\Users\\Adeenz\\Downloads\\test_hilbert_ref (1).bin");

    compute("UPROJECT",
        "C:\\Users\\Adeenz\\Downloads\\test_uproject_ref.bin",
        "C:\\Users\\Adeenz\\Downloads\\test_uproject_ref (1).bin");

    compute("S4D1",
        "C:\\Users\\Adeenz\\Downloads\\test_s4d1_ref.bin",
        "C:\\Users\\Adeenz\\Downloads\\test_s4d1_ref (1).bin");

    compute("S4D2",
        "C:\\Users\\Adeenz\\Downloads\\test_s4d2_ref.bin",
        "C:\\Users\\Adeenz\\Downloads\\test_s4d2_ref (1).bin");

    compute("TAKELAST",
        "C:\\Users\\Adeenz\\Downloads\\test_takelast_ref.bin",
        "C:\\Users\\Adeenz\\Downloads\\test_takelast_ref (1).bin");

    return 0;
}