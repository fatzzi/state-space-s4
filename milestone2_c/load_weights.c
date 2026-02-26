/* global arrays to hold all model weights after loading from weights.bin */
#include <cstdio>
static int   hilbert_idx[4096];           /* hilbert curve indices */

static float uproject_w[64];             /* UProject weight (64x1) */
static float uproject_b[64];             /* UProject bias (64) */

static float s4d1_log_delta[64];         /* S4D layer 1 step size */
static float s4d1_log_A_real[64 * 32];  /* S4D layer 1 A real part */
static float s4d1_A_imag[64 * 32];      /* S4D layer 1 A imaginary part */
static float s4d1_C_re[64 * 32];        /* S4D layer 1 C real part */
static float s4d1_C_im[64 * 32];        /* S4D layer 1 C imaginary part */
static float s4d1_D[64];                /* S4D layer 1 skip connection */

static float s4d2_log_delta[64];         /* S4D layer 2 step size */
static float s4d2_log_A_real[64 * 32];  /* S4D layer 2 A real part */
static float s4d2_A_imag[64 * 32];      /* S4D layer 2 A imaginary part */
static float s4d2_C_re[64 * 32];        /* S4D layer 2 C real part */
static float s4d2_C_im[64 * 32];        /* S4D layer 2 C imaginary part */
static float s4d2_D[64];                /* S4D layer 2 skip connection */

static float fc_w[4 * 64];              /* FC weight (4x64) */
static float fc_b[4];                   /* FC bias (4) */

/* reads weights.bin and loads everything into the global arrays above
 * order must match exactly how Python exported the file */
void load_weights() {
    FILE* f = fopen("weights.bin", "rb");
    if (!f) { printf("Error opening weights.bin\n"); return; }

    /* temp buffer to read hilbert indices stored as floats, convert to int */
    float tmp[4096];
    fread(tmp, sizeof(float), 4096, f);
    for (int i = 0; i < 4096; i++)
        hilbert_idx[i] = (int)tmp[i];   /* convert float -> int */

    /* UProject */
    fread(uproject_w, sizeof(float), 64,      f);
    fread(uproject_b, sizeof(float), 64,      f);

    /* S4D layer 1 */
    fread(s4d1_log_delta, sizeof(float), 64,       f);
    fread(s4d1_log_A_real,sizeof(float), 64 * 32,  f);
    fread(s4d1_A_imag,    sizeof(float), 64 * 32,  f);
    fread(s4d1_C_re,      sizeof(float), 64 * 32,  f);
    fread(s4d1_C_im,      sizeof(float), 64 * 32,  f);
    fread(s4d1_D,         sizeof(float), 64,        f);

    /* S4D layer 2 */
    fread(s4d2_log_delta, sizeof(float), 64,       f);
    fread(s4d2_log_A_real,sizeof(float), 64 * 32,  f);
    fread(s4d2_A_imag,    sizeof(float), 64 * 32,  f);
    fread(s4d2_C_re,      sizeof(float), 64 * 32,  f);
    fread(s4d2_C_im,      sizeof(float), 64 * 32,  f);
    fread(s4d2_D,         sizeof(float), 64,        f);

    /* FC classification head */
    fread(fc_w, sizeof(float), 4 * 64, f);
    fread(fc_b, sizeof(float), 4,      f);

    fclose(f);
    printf("Weights loaded successfully.\n");
}