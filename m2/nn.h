#ifndef NN_H
#define NN_H

/* ── model dimensions ─────────────────────────────────────────────── */
#define SEQ_LEN     4096
#define D_MODEL     64
#define D_STATE     32
#define NUM_CLASSES 4
#define CHANNELS    1

/* ── weight arrays ────────────────────────────────────────────────── */
extern int   hilbert_idx[SEQ_LEN];

extern float uproject_w[D_MODEL];
extern float uproject_b[D_MODEL];

extern float s4d1_log_delta[D_MODEL];
extern float s4d1_log_A_real[D_MODEL * D_STATE];
extern float s4d1_A_imag    [D_MODEL * D_STATE];
extern float s4d1_C_re      [D_MODEL * D_STATE];
extern float s4d1_C_im      [D_MODEL * D_STATE];
extern float s4d1_D         [D_MODEL];

extern float s4d2_log_delta[D_MODEL];
extern float s4d2_log_A_real[D_MODEL * D_STATE];
extern float s4d2_A_imag    [D_MODEL * D_STATE];
extern float s4d2_C_re      [D_MODEL * D_STATE];
extern float s4d2_C_im      [D_MODEL * D_STATE];
extern float s4d2_D         [D_MODEL];

extern float fc_w[NUM_CLASSES * D_MODEL];
extern float fc_b[NUM_CLASSES];

/* ── function declarations ────────────────────────────────────────── */
void load_weights(void);

void hilbert_scan(const float *img, float *out);
void test_hilbert(void);

void uproject_layer(const float *in, float *out);
void test_uproject(void);

void s4d_layer(float *in, float *out,
               float *log_delta, float *log_A_real, float *A_imag,
               float *C_re, float *C_im, float *D);
void test_s4d1(void);
void test_s4d2(void);

void gelu_inplace(float *x, int n);
void test_gelu1(void);
void test_gelu2(void);

void takelast(const float *in, float *out);
void test_takelast(void);

void softmax_inplace(float *x, int n);
void fc_layer(const float *in, float *out);
void test_fc_softmax(void);

void forward(const char *image_path);
void benchmark(const char *image_path);

#endif
