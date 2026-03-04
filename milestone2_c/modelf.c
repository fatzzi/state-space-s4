#include "nn.h"

/* Internal buffers (only used inside this file) */
static float seq[SEQ_LEN * MAX_CHANNELS];
static float proj[SEQ_LEN * D_MODEL];
static float s4_1[SEQ_LEN * D_MODEL];
static float s4_2[SEQ_LEN * D_MODEL];
static float pooled[D_MODEL];

void model_forward(
    float image[MAX_CHANNELS][IMG_SIZE][IMG_SIZE],
    float output[NUM_CLASSES],
    int num_channels
)
{
    /* 1. Hilbert */
    hilbert_scan(image, (float (*)[MAX_CHANNELS])seq);

    float mse_h = compute_mse(
        seq,
        ref_seq,
        SEQ_LEN * MAX_CHANNELS
    );
    save_metrics("Hilbert", mse_h,
                 compute_mae(seq, ref_seq, SEQ_LEN * MAX_CHANNELS));

    /* 2. Input projection */
    linear_forward(
        seq,
        uproject_w,
        uproject_b,
        proj,
        SEQ_LEN,
        num_channels,
        D_MODEL
    );

    save_metrics("Projection",
        compute_mse(proj, ref_proj, SEQ_LEN * D_MODEL),
        compute_mae(proj, ref_proj, SEQ_LEN * D_MODEL)
    );

    /* 3. S4D block 1 */
    s4d_forward(proj, s4_1,
        s4d1_log_dt, s4d1_log_A_real, s4d1_A_imag,
        s4d1_C_re, s4d1_C_im, s4d1_D,
        SEQ_LEN, D_MODEL);

    save_metrics("S4D1",
        compute_mse(s4_1, ref_s4d1, SEQ_LEN * D_MODEL),
        compute_mae(s4_1, ref_s4d1, SEQ_LEN * D_MODEL)
    );

    gelu(s4_1, SEQ_LEN * D_MODEL);

    save_metrics("GELU1",
        compute_mse(s4_1, ref_gelu1, SEQ_LEN * D_MODEL),
        compute_mae(s4_1, ref_gelu1, SEQ_LEN * D_MODEL)
    );

    /* 4. S4D block 2 */
    s4d_forward(s4_1, s4_2,
        s4d2_log_dt, s4d2_log_A_real, s4d2_A_imag,
        s4d2_C_re, s4d2_C_im, s4d2_D,
        SEQ_LEN, D_MODEL);

    save_metrics("S4D2",
        compute_mse(s4_2, ref_s4d2, SEQ_LEN * D_MODEL),
        compute_mae(s4_2, ref_s4d2, SEQ_LEN * D_MODEL)
    );

    gelu(s4_2, SEQ_LEN * D_MODEL);

    /* 5. Pool */
    take_last_timestep(s4_2, pooled, SEQ_LEN, D_MODEL);

    save_metrics("Pooling",
        compute_mse(pooled, ref_pool, D_MODEL),
        compute_mae(pooled, ref_pool, D_MODEL)
    );

    /* 6. Classifier */
    linear_forward_vec(
        pooled,
        fc_w,
        fc_b,
        output,
        D_MODEL,
        NUM_CLASSES
    );

    save_metrics("FC",
        compute_mse(output, ref_logits, NUM_CLASSES),
        compute_mae(output, ref_logits, NUM_CLASSES)
    );

    /* 7. Softmax */
    softmax(output, NUM_CLASSES);

    save_metrics("Softmax",
        compute_mse(output, ref_probs, NUM_CLASSES),
        compute_mae(output, ref_probs, NUM_CLASSES)
    );
}