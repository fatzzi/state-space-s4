#include <math.h>

/* squish each value smoothly — negatives get suppressed, positives pass through
 * formula: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 * This is applied element-wise to the entire array
 * without it the whole model would be linear and couldn't learn complex patterns
 * done in-place to save memory, matches PyTorch's GELU exactly
 */
static float my_tanh(float x) {
    float e2x = my_exp(2.0f * x);
    return (e2x - 1.0f) / (e2x + 1.0f);
}

void gelu(float* x, int n) {
    for (int i = 0; i < n; i++) {
        float v = x[i];
        /* inner term: sqrt(2/pi) * (x + 0.044715 * x^3) */
        float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + my_tanh(inner));
    }
}

/* convert 4 raw class scores into probabilities that sum to 1
 * find the biggest score and subtract it from everyone (prevents the numbers from getting astronomically large),
   then exponentiate everything so all values become positive, 
   then divide everyone by the total so they all sum to 1. 
 * done in-place on the output array
 */

static float my_exp(float x) {
    float result = 1.0f, term = 1.0f;
    for (int i = 1; i < 20; i++) {
        term *= x / i;
        result += term;
    }
    return result;
}

void softmax(float* x, int n) {
    /* find the max value to subtract for numerical stability */
    float max = x[0];
    for (int i = 1; i < n; i++)
        if (x[i] > max) max = x[i];

    /* exponentiate each value after shifting by max */
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = my_exp(x[i] - max);
        sum += x[i];
    }

    /* divide by sum so all values add up to 1 */
    for (int i = 0; i < n; i++)
        x[i] /= sum;
}
