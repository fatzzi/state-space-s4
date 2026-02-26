/*`take_last_timestep()`** — After two rounds of S4D we still have `(4096, 64)` — 4096 positions. 
But we need just one vector to classify the whole image. 
We pick the very last position because by that point the S4D "memory" has processed every single pixel in the sequence.
We go from `(4096, 64)` down to just `(64)`.
*/

/* grab the last row of the sequence (the final timestep)
 * input is [L x D] stored flat, so last row starts at (L-1)*D
 * output is just [D] — a single vector summarizing the whole sequence
 */
void take_last_timestep(
    const float* input,  /* [L x D] full sequence */
    float* output,       /* [D] just the last position */
    int L, int D
) {
    for (int d = 0; d < D; d++) {
        /* last row in row-major: offset = (L-1) * D */
        output[d] = input[(L - 1) * D + d];
    }
}