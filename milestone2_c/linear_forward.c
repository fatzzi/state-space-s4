/*`linear_forward()`** - Right now each pixel is just described by 3 numbers (R,G,B). 
This layer learns to re-express each pixel as 64 numbers
We go from `(4096, 3)` to `(4096, 64)`
The weights here were learned during training 
*/



/* takes every position in the sequence and transforms its features
 * from Din values to Dout values using weights and bias
 * e.g. (4096 positions, 3 channels) -> (4096 positions, 64 features)
 */
void linear_forward(
    const float* input,   // the sequence  [L x Din]
    const float* weight,  // learned weights [Dout x Din]
    const float* bias,    // learned bias [Dout]
    float* output,        // result [L x Dout]
    int L, int Din, int Dout
) {
    for (int i = 0; i < L; i++) {        // for each position in sequence
        for (int j = 0; j < Dout; j++) { // for each output feature we want
            
            float sum = bias[j];         // start with the bias for this output
            
            for (int k = 0; k < Din; k++) {  // mix all input features together
                sum += input[i * Din + k] * weight[j * Din + k];
            }
            
            output[i * Dout + j] = sum;  // store result for this position
        }
    }
}

/* same thing but for a single vector instead of a sequence
 * used at the end of the model: 64 features -> 4 class scores
 */
void linear_forward_vec(
    const float* input,   // single vector [Din]
    const float* weight,  // learned weights [Dout x Din]
    const float* bias,    // learned bias [Dout]
    float* output,        // result [Dout]
    int Din, int Dout
) {
    for (int j = 0; j < Dout; j++) {    // for each output feature we want
        
        float sum = bias[j];            // start with bias
        
        for (int k = 0; k < Din; k++) { // mix all input features together
            sum += input[k] * weight[j * Din + k];
        }
        
        output[j] = sum;
    }
}


/* basically for every pixel, compute 64 weighted sums of its 3 input values. 
   The weights determine what combinations are meaningful 
   — and those were learned during training.
 */
