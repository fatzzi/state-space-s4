#include <stdio.h>
#include "nn.h"

void forward(const char *image_path) {
    float img[SEQ_LEN];
    FILE *f = fopen(image_path, "rb");
    if (!f) { printf("Error opening %s\n", image_path); return; }
    fread(img, sizeof(float), SEQ_LEN, f); fclose(f);

    static float hilbert_out[SEQ_LEN];
    hilbert_scan(img, hilbert_out);

    static float proj[SEQ_LEN * D_MODEL];
    uproject_layer(hilbert_out, proj);

    static float s4d1_out[SEQ_LEN * D_MODEL];
    s4d_layer(proj, s4d1_out, s4d1_log_delta, s4d1_log_A_real, s4d1_A_imag, s4d1_C_re, s4d1_C_im, s4d1_D);
    gelu_inplace(s4d1_out, SEQ_LEN * D_MODEL);

    static float s4d2_out[SEQ_LEN * D_MODEL];
    s4d_layer(s4d1_out, s4d2_out, s4d2_log_delta, s4d2_log_A_real, s4d2_A_imag, s4d2_C_re, s4d2_C_im, s4d2_D);
    gelu_inplace(s4d2_out, SEQ_LEN * D_MODEL);

    float last[D_MODEL];
    takelast(s4d2_out, last);

    float logits[NUM_CLASSES];
    fc_layer(last, logits);
    softmax_inplace(logits, NUM_CLASSES);

    const char *names[] = {"Smooth Round", "Smooth Cigar", "Edge-on Disk", "Unbarred Spiral"};
    printf("\nClass probabilities:\n");
    int pred = 0;
    for (int i = 0; i < NUM_CLASSES; i++) {
        printf("  Class %d (%s): %.4f\n", i, names[i], logits[i]);
        if (logits[i] > logits[pred]) pred = i;
    }
    printf("Predicted class: %d (%s)\n", pred, names[pred]);

    float ref_probs[NUM_CLASSES];
    FILE *rf = fopen("C:/Users/Adeenz/Documents/GitHub/state-space-s4/milestone2_c/test_probs_ref.bin", "rb");
    if (rf) {
        fread(ref_probs, sizeof(float), NUM_CLASSES, rf); fclose(rf);
        int ref_pred = 0;
        for (int i = 1; i < NUM_CLASSES; i++) if (ref_probs[i] > ref_probs[ref_pred]) ref_pred = i;
        printf("Python predicted: %d (%s)\n", ref_pred, names[ref_pred]);
        printf("Match: %s\n", pred == ref_pred ? "YES" : "NO");
    }
}
