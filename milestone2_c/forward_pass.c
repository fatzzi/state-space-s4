/*`linear_forward_vec()`** — Convert the 64 numbers into 4 numbers  
one score for each galaxy class (smooth, disk, edge-on, irregular). 
This is another learned weighted sum, same idea as before but simpler 
*/


/* global weight arrays - filled by load_weights() */
static float uproject_w[D_MODEL * MAX_CHANNELS]; /* input projection weights (64 x C) */
static float uproject_b[D_MODEL];                /* input projection bias (64) */

static float s4d1_log_dt[D_MODEL];               /* S4D layer 1 parameters */
static float s4d1_log_A_real[D_MODEL * D_STATE_HALF];
static float s4d1_A_imag[D_MODEL * D_STATE_HALF];
static float s4d1_C_re[D_MODEL * D_STATE_HALF];
static float s4d1_C_im[D_MODEL * D_STATE_HALF];
static float s4d1_D[D_MODEL];

static float s4d2_log_dt[D_MODEL];               /* S4D layer 2 parameters */
static float s4d2_log_A_real[D_MODEL * D_STATE_HALF];
static float s4d2_A_imag[D_MODEL * D_STATE_HALF];
static float s4d2_C_re[D_MODEL * D_STATE_HALF];
static float s4d2_C_im[D_MODEL * D_STATE_HALF];
static float s4d2_D[D_MODEL];

static float fc_w[NUM_CLASSES * D_MODEL];        /* final classifier weights (4 x 64) */
static float fc_b[NUM_CLASSES];                  /* final classifier bias (4) */

/* the full forward pass — image goes in, 4 class probabilities come out */
void model_forward(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float output[NUM_CLASSES],
    int num_channels   /* 1 for grayscale, 3 for RGB */
) {
    /* ---------------------------------------------------------------- */
    /* STEP 1: Hilbert Scan (C,64,64) -> (4096,C)                       */
    /* reorder pixels from 2D image into 1D sequence                    */
    /* ---------------------------------------------------------------- */
    static float post_hilbert[SEQ_LEN * MAX_CHANNELS];
    hilbert_scan(image, (float(*)[MAX_CHANNELS])post_hilbert);

    /* ---------------------------------------------------------------- */
    /* STEP 2: Input Projection (4096,C) -> (4096,64)                   */
    /* expand each pixel's C values into 64 features                    */
    /* ---------------------------------------------------------------- */
    static float post_proj[SEQ_LEN * D_MODEL];
    linear_forward(post_hilbert, uproject_w, uproject_b,
                   post_proj, SEQ_LEN, num_channels, D_MODEL);

    /* ---------------------------------------------------------------- */
    /* STEP 3: S4D Layer 1 (4096,64) -> (4096,64)                      */
    /* first pass of sequence modeling through state space              */
    /* ---------------------------------------------------------------- */
    static float post_s4d1[SEQ_LEN * D_MODEL];
    s4d_forward(post_proj, post_s4d1,
                s4d1_log_dt, s4d1_log_A_real, s4d1_A_imag,
                s4d1_C_re, s4d1_C_im, s4d1_D,
                SEQ_LEN, D_MODEL);

    /* ---------------------------------------------------------------- */
    /* STEP 4: GELU                                                      */
    /* smooth out the values after first S4D                            */
    /* ---------------------------------------------------------------- */
    gelu(post_s4d1, SEQ_LEN * D_MODEL);

    /* ---------------------------------------------------------------- */
    /* STEP 5: S4D Layer 2 (4096,64) -> (4096,64)                      */
    /* second pass of sequence modeling                                 */
    /* ---------------------------------------------------------------- */
    static float post_s4d2[SEQ_LEN * D_MODEL];
    s4d_forward(post_s4d1, post_s4d2,
                s4d2_log_dt, s4d2_log_A_real, s4d2_A_imag,
                s4d2_C_re, s4d2_C_im, s4d2_D,
                SEQ_LEN, D_MODEL);

    /* ---------------------------------------------------------------- */
    /* STEP 6: GELU                                                      */
    /* smooth out the values after second S4D                           */
    /* ---------------------------------------------------------------- */
    gelu(post_s4d2, SEQ_LEN * D_MODEL);

    /* ---------------------------------------------------------------- */
    /* STEP 7: TakeLastTimestep (4096,64) -> (64)                       */
    /* grab the final position which summarizes the whole sequence      */
    /* ---------------------------------------------------------------- */
    static float post_pool[D_MODEL];
    take_last_timestep(post_s4d2, post_pool, SEQ_LEN, D_MODEL);

    /* ---------------------------------------------------------------- */
    /* STEP 8: FC Layer (64) -> (4)                                     */
    /* classify the 64 features into 4 galaxy class scores              */
    /* ---------------------------------------------------------------- */
    linear_forward_vec(post_pool, fc_w, fc_b, output, D_MODEL, NUM_CLASSES);

    /* ---------------------------------------------------------------- */
    /* STEP 9: Softmax (4) -> (4)                                       */
    /* convert raw scores into probabilities that sum to 1              */
    /* ---------------------------------------------------------------- */
    softmax(output, NUM_CLASSES);
}