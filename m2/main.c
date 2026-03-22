#include <stdio.h>
#include "nn.h"

#define IMAGE_PATH "test_input.bin"

int main(void) {
    load_weights();

    test_hilbert();
    test_uproject();
    test_s4d1();
    test_gelu1();
    test_s4d2();
    test_gelu2();
    test_takelast();
    test_fc_softmax();

    forward(IMAGE_PATH);
    benchmark(IMAGE_PATH);

    return 0;
}
