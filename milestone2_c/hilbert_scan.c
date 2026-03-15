#include "nn.h"
#include <stdio.h>
#include <stdlib.h>

// Hilbert helper
static void d2xy(int n, int d, int *x, int *y) {
    if (n == 1) {
        *x = 0; *y = 0;
        return;
    }
    int half = n / 2;
    int subquad_size = half * half;
    int q = d / subquad_size;
    int d_prime = d % subquad_size;

    int x_prime, y_prime;
    d2xy(half, d_prime, &x_prime, &y_prime);

    switch(q) {
        case 0: *x = y_prime; *y = x_prime; break;
        case 1: *x = x_prime; *y = y_prime + half; break;
        case 2: *x = x_prime + half; *y = y_prime + half; break;
        case 3: *x = half - 1 - y_prime + half; *y = half - 1 - x_prime; break;
    }
}

// Convert image to Hilbert sequence
void hilbert_scan(float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
                  float seq[SEQ_LEN][MAX_CHANNELS]) {
    int idx;
    int x, y;

    for (int d = 0; d < SEQ_LEN; d++) {
        d2xy(IMG_SIZE, d, &x, &y);
        idx = y * IMG_SIZE + x;

        if (idx < 0 || idx >= IMG_SIZE*IMG_SIZE) {
            printf("Invalid Hilbert index %d at d=%d\n", idx, d);
            exit(1);
        }

        for (int c = 0; c < MAX_CHANNELS; c++)
            seq[d][c] = image[c][y][x]; // note: y=row, x=col
    }
}