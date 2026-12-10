#include "propagator.hpp"
#include "cudaConfig.hpp"
#include "fmt/core.h"
#include "misc.hpp"
#include "fmt/core.h"
#include <math.h>

void multiplyPatternPhase_Device(complexFormat* amp, Real r_d_lambda, Real d_r_lambda); //cuda functions
void multiplyFresnelPhase_Device(complexFormat* amp, Real phaseFactor); //cuda functions
void obliqueRotatePhase(complexFormat* input, complexFormat* output, Real a, Real b, Real sinT, Real cosT, int sign); //cuda functions
void obliqueRotatePhaseAniso(complexFormat* input, complexFormat* output, Real a, Real b, Real sinT, Real cosT, int sign, int zeropad); //cuda functions — anisotropic pixel (circular probe)


void propagator::multiplyPatternPhase(complexFormat* amp){
    multiplyPatternPhase_Device(amp, pixelsize*pixelsize*M_PI/(distance*lambda),  2*distance*M_PI/lambda-M_PI/2);
}
void propagator::multiplyFresnelPhase(complexFormat* amp){
  multiplyFresnelPhase_Device(amp, M_PI*lambda*distance/(sq(pixelsize*row)));
}
void propagator::removeFresnelPhase(complexFormat* amp){
  multiplyFresnelPhase_Device(amp, -M_PI*lambda*distance/(sq(pixelsize*row)));
}

void propagator::fresnelPropagate(complexFormat* field){
  multiplyFresnelPhase(field);
  cudaConvertFO(field);
  myFFT(field, field);
  applyNorm(field, 1./sqrt(row*column));
  cudaConvertFO(field);
  multiplyPatternPhase(field);
}

void propagator::angularSpectrumPropagate(complexFormat* input, complexFormat* output){
  myFFT(input, output);
  applyNorm(output, 1./(row*column));
  cudaConvertFO(output);
  Real lambda_over_imagesize = lambda/(pixelsize*row);
  multiplyPropagatePhase(output, 2*M_PI*distance/lambda, lambda_over_imagesize*lambda_over_imagesize);
  cudaConvertFO(output);
  myIFFT(output, output);
}

void propagator::angularSpectrumPropagateReverse(complexFormat* input, complexFormat* output){
  myFFT(input, output);
  applyNorm(output, 1./(row*column));
  cudaConvertFO(output);
  Real imagesize_over_lambda = pixelsize*row/lambda;
  multiplyPropagatePhase(output, -2*M_PI*distance/lambda, 1./(imagesize_over_lambda*imagesize_over_lambda));
  cudaConvertFO(output);
  myIFFT(output, output);
}

void propagator::obliquePropagateFwd(complexFormat* input, complexFormat* output, Real thetaRad){
  cudaConvertFO(input);   // center Gaussian at origin before FFT to avoid checkerboard phase
  myFFT(input, output);
  applyNorm(output, 1./(row*column));
  cudaConvertFO(output);
  Real lambda_over_imagesize = lambda/(pixelsize*row);
  Real a = 2*M_PI*distance/lambda;   // match standard angular spectrum: a=2pi*D/lambda
  Real b = lambda_over_imagesize*lambda_over_imagesize;
  obliqueRotatePhase(output, input, a, b, sinf(thetaRad), cosf(thetaRad), +1);
  cudaConvertFO(input);
  myIFFT(input, output);
  cudaConvertFO(output);   // fftshift output so DC is centered for display
}
void propagator::obliquePropagateBwd(complexFormat* input, complexFormat* output, Real thetaRad){
  cudaConvertFO(input);   // center Gaussian at origin before FFT to avoid checkerboard phase
  myFFT(input, output);
  applyNorm(output, 1./(row*column));
  cudaConvertFO(output);
  Real lambda_over_imagesize = lambda/(pixelsize*row);
  Real a = 2*M_PI*distance/lambda;   // match standard angular spectrum: a=2pi*D/lambda
  Real b = lambda_over_imagesize*lambda_over_imagesize;
  obliqueRotatePhase(output, input, a, b, sinf(thetaRad), cosf(thetaRad), -1);
  cudaConvertFO(input);
  myIFFT(input, output);
  cudaConvertFO(output);   // fftshift output so DC is centered for display
}

void propagator::obliquePropagateFwdAniso(complexFormat* input, complexFormat* output, Real thetaRad, int zeropad){
  cudaConvertFO(input);
  myFFT(input, output);
  applyNorm(output, 1./(row*column));
  cudaConvertFO(output);
  Real lambda_over_imagesize = lambda/(pixelsize*row);
  Real a = 2*M_PI*distance/lambda;
  Real b = lambda_over_imagesize*lambda_over_imagesize;
  obliqueRotatePhaseAniso(output, input, a, b, sinf(thetaRad), cosf(thetaRad), +1, zeropad);
  cudaConvertFO(input);
  myIFFT(input, output);
  cudaConvertFO(output);
}

void propagator::obliquePropagateBwdAniso(complexFormat* input, complexFormat* output, Real thetaRad, int zeropad){
  cudaConvertFO(input);
  myFFT(input, output);
  applyNorm(output, 1./(row*column));
  cudaConvertFO(output);
  Real lambda_over_imagesize = lambda/(pixelsize*row);
  Real a = 2*M_PI*distance/lambda;
  Real b = lambda_over_imagesize*lambda_over_imagesize;
  obliqueRotatePhaseAniso(output, input, a, b, sinf(thetaRad), cosf(thetaRad), -1, zeropad);
  cudaConvertFO(input);
  myIFFT(input, output);
  cudaConvertFO(output);
}

