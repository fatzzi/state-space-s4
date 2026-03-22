/*Benchmark runs the complete inference pipeline 10 times on the same image, wrapping each layer individually with get_time_ms() calls to measure per-layer wall-clock time. 
Results are averaged across runs to reduce noise
Then it's printed as both absolute milliseconds and percentage of total time. 
This directly shows that S4D dominates at ~99% of inference time due to its O(L²) causal convolution.
*/

#include <stdio.h>
#include <time.h>
#include "nn.h"

/* returns current time in milliseconds using system clock */
static double get_time_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* runs the full pipeline RUNS times and reports per-layer timing */
void benchmark(const char *image_path) {
    float img[SEQ_LEN];
    FILE *f = fopen(image_path, "rb");
    fread(img, sizeof(float), SEQ_LEN, f); fclose(f);

    int RUNS = 10;
    double t0, t1;
    double t_hilbert=0, t_uproject=0, t_s4d1=0, t_gelu1=0;
    double t_s4d2=0, t_gelu2=0, t_takelast=0, t_fc=0, t_softmax=0;

    /* static buffers to avoid stack overflow */
    static float hilbert_out[SEQ_LEN];
    static float proj[SEQ_LEN * D_MODEL];
    static float s4d1_out[SEQ_LEN * D_MODEL];
    static float s4d2_out[SEQ_LEN * D_MODEL];
    static float last[D_MODEL];
    static float logits[NUM_CLASSES];

    /* time each layer individually across all runs */
    for (int r = 0; r < RUNS; r++) {
        t0 = get_time_ms(); hilbert_scan(img, hilbert_out);                                                                          t1 = get_time_ms(); t_hilbert  += t1-t0;
        t0 = get_time_ms(); uproject_layer(hilbert_out, proj);                                                                       t1 = get_time_ms(); t_uproject += t1-t0;
        t0 = get_time_ms(); s4d_layer(proj, s4d1_out, s4d1_log_delta, s4d1_log_A_real, s4d1_A_imag, s4d1_C_re, s4d1_C_im, s4d1_D); t1 = get_time_ms(); t_s4d1     += t1-t0;
        t0 = get_time_ms(); gelu_inplace(s4d1_out, SEQ_LEN * D_MODEL);                                                              t1 = get_time_ms(); t_gelu1    += t1-t0;
        t0 = get_time_ms(); s4d_layer(s4d1_out, s4d2_out, s4d2_log_delta, s4d2_log_A_real, s4d2_A_imag, s4d2_C_re, s4d2_C_im, s4d2_D); t1 = get_time_ms(); t_s4d2 += t1-t0;
        t0 = get_time_ms(); gelu_inplace(s4d2_out, SEQ_LEN * D_MODEL);                                                              t1 = get_time_ms(); t_gelu2    += t1-t0;
        t0 = get_time_ms(); takelast(s4d2_out, last);                                                                                t1 = get_time_ms(); t_takelast += t1-t0;
        t0 = get_time_ms(); fc_layer(last, logits);                                                                                  t1 = get_time_ms(); t_fc       += t1-t0;
        t0 = get_time_ms(); softmax_inplace(logits, NUM_CLASSES);                                                                    t1 = get_time_ms(); t_softmax  += t1-t0;
    }

    /* average over all runs */
    double total = (t_hilbert+t_uproject+t_s4d1+t_gelu1+t_s4d2+t_gelu2+t_takelast+t_fc+t_softmax) / RUNS;
    t_hilbert/=RUNS; t_uproject/=RUNS; t_s4d1/=RUNS; t_gelu1/=RUNS;
    t_s4d2/=RUNS; t_gelu2/=RUNS; t_takelast/=RUNS; t_fc/=RUNS; t_softmax/=RUNS;

    printf("\n=== BENCHMARK (%d runs) ===\n", RUNS);
    printf("%-20s %8.2f ms  %5.1f%%\n", "Hilbert scan",     t_hilbert,  100*t_hilbert/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "UProject",         t_uproject, 100*t_uproject/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "S4D layer 1",      t_s4d1,     100*t_s4d1/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "GELU 1",           t_gelu1,    100*t_gelu1/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "S4D layer 2",      t_s4d2,     100*t_s4d2/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "GELU 2",           t_gelu2,    100*t_gelu2/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "TakeLastTimestep", t_takelast, 100*t_takelast/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "FC layer",         t_fc,       100*t_fc/total);
    printf("%-20s %8.2f ms  %5.1f%%\n", "Softmax",          t_softmax,  100*t_softmax/total);
    printf("%-20s %8.2f ms\n", "TOTAL", total);
    printf("Throughput: %.2f images/sec\n", 1000.0/total);
}
