#include"nn.h"
/* -------------------- BASIC MATH HELPERS -------------------- */

// Exponential function: e^x using series expansion
 float my_exp(float x) {
    float result = 1.0f;
    float term = 1.0f;
    for (int i = 1; i < 20; i++) {
        term *= x / i;
        result += term;
    }
    return result;
}

// Cosine using Taylor series
float my_cos(float x) {
    float result = 1.0f;
    float term = 1.0f;
    for (int i = 1; i < 20; i++) {
        term *= -x * x / ((2*i - 1) * (2*i));
        result += term;
    }
    return result;
}

// Sine using Taylor series
 float my_sin(float x) {
    float result = x;
    float term = x;
    for (int i = 1; i < 20; i++) {
        term *= -x * x / ((2*i) * (2*i + 1));
        result += term;
    }
    return result;
}

// Hyperbolic tangent using my_exp
 float my_tanh(float x) {
    float e2x = my_exp(2.0f * x);
    return (e2x - 1.0f) / (e2x + 1.0f);
}

/* -------------------- COMPLEX NUMBER HELPERS -------------------- */


// Add two complex numbers
 Complex cadd(Complex a, Complex b) {
    Complex result;
    result.re = a.re + b.re;
    result.im = a.im + b.im;
    return result;
}

// Multiply two complex numbers
 Complex cmul(Complex a, Complex b) {
    Complex result;
    result.re = a.re * b.re - a.im * b.im;
    result.im = a.re * b.im + a.im * b.re;
    return result;
}

// Complex exponential: e^(a+bi) = e^a * (cos(b) + i*sin(b))
 Complex cexp_c(Complex a) {
    float ea = my_exp(a.re);
    Complex result;
    result.re = ea * my_cos(a.im);
    result.im = ea * my_sin(a.im);
    return result;
}

// Optional: scale a complex number by a real scalar
 Complex cscale(Complex a, float s) {
    Complex result;
    result.re = a.re * s;
    result.im = a.im * s;
    return result;
}

// Optional: conjugate of a complex number
 Complex cconj(Complex a) {
    Complex result;
    result.re = a.re;
    result.im = -a.im;
    return result;
}

