#include "patternCorrection.hpp"
#include "cudaConfig.hpp"
#include <math.h>

extern void reflCorrectKernel(Real* input, Real* output, Real* beamstop, float sin_t, float cos_t, float a);
extern void reflSimulateKernel(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void reflCorrectSineKernel(Real* input, Real* output, Real* beamstop, float sin_t, float cos_t, float a);
extern void reflSimulateSineKernel(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void reflSimulateAnisoKernel(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void reflCorrectAnisoKernel(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void reflCorrectSineAnisoKernel(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void reflSimulateSineAnisoKernel(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void ewaldCorrectKernel(Real* input, Real* output, Real* beamstop, float a, float centerPx, float centerPy);
extern void ewaldSimulateKernel(Real* input, Real* output, float a, float centerPx, float centerPy);
extern void reflSimulateKernelLanczos(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void reflCorrectKernelLanczos(Real* input, Real* output, Real* beamstop, float sin_t, float cos_t, float a);
extern void reflCorrectSineKernelLanczos(Real* input, Real* output, Real* beamstop, float sin_t, float cos_t, float a);
extern void reflSimulateSineKernelLanczos(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void reflSimulateAnisoKernelLanczos(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void reflCorrectAnisoKernelLanczos(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void reflCorrectSineAnisoKernelLanczos(Real* input, Real* output, float sin_t, float cos_t, float a);
extern void reflSimulateSineAnisoKernelLanczos(Real* input, Real* output, float sin_t, float cos_t, float a);

void reflCorrectToRegular(Real* tilted, Real* regular, Real** beamstop, Real tiltDeg, Real distance, Real pixelSize, int row, int column, int useSineLens, int aniso, int lanczos){
  Real tiltRad = tiltDeg * M_PI / 180.0;
  resize_cuda_image(row, column);
  if(!aniso && !(*beamstop)){
    myCuMalloc(Real, *beamstop, row*column);
    myDMalloc(Real, h_ones, row*column);
    for(int i = 0; i < row*column; i++) h_ones[i] = 0.0f;
    myMemcpyH2D(*beamstop, h_ones, row*column*sizeof(Real));
    myFree(h_ones);
  }
  if(useSineLens){
    if(aniso){
      if(lanczos) reflCorrectSineAnisoKernelLanczos(tilted, regular, sinf(tiltRad), cosf(tiltRad), (float)(pixelSize/distance));
      else reflCorrectSineAnisoKernel(tilted, regular, sinf(tiltRad), cosf(tiltRad), (float)(pixelSize/distance));
    } else {
      if(lanczos) reflCorrectSineKernelLanczos(tilted, regular, *beamstop, sinf(tiltRad), cosf(tiltRad), (float)(pixelSize/distance));
      else reflCorrectSineKernel(tilted, regular, *beamstop, sinf(tiltRad), cosf(tiltRad), (float)(pixelSize/distance));
    }
  } else {
    if(aniso){
      if(lanczos) reflCorrectAnisoKernelLanczos(tilted, regular, sinf(tiltRad), cosf(tiltRad), pixelSize/distance);
      else reflCorrectAnisoKernel(tilted, regular, sinf(tiltRad), cosf(tiltRad), pixelSize/distance);
    } else {
      if(lanczos) reflCorrectKernelLanczos(tilted, regular, *beamstop, sinf(tiltRad), cosf(tiltRad), pixelSize/distance);
      else reflCorrectKernel(tilted, regular, *beamstop, sinf(tiltRad), cosf(tiltRad), pixelSize/distance);
    }
  }
}

void reflSimulateTilted(Real* regular, Real* tilted, Real tiltDeg, Real distance, Real pixelSize, int row, int column, int useSineLens, int aniso, int lanczos){
  Real tiltRad = tiltDeg * M_PI / 180.0;
  resize_cuda_image(row, column);
  if(useSineLens){
    if(aniso){
      if(lanczos) reflSimulateSineAnisoKernelLanczos(regular, tilted, sinf(tiltRad), cosf(tiltRad), (float)(pixelSize/distance));
      else reflSimulateSineAnisoKernel(regular, tilted, sinf(tiltRad), cosf(tiltRad), (float)(pixelSize/distance));
    } else {
      if(lanczos) reflSimulateSineKernelLanczos(regular, tilted, sinf(tiltRad), cosf(tiltRad), (float)(pixelSize/distance));
      else reflSimulateSineKernel(regular, tilted, sinf(tiltRad), cosf(tiltRad), (float)(pixelSize/distance));
    }
  } else {
    if(aniso){
      if(lanczos) reflSimulateAnisoKernelLanczos(regular, tilted, sinf(tiltRad), cosf(tiltRad), pixelSize/distance);
      else reflSimulateAnisoKernel(regular, tilted, sinf(tiltRad), cosf(tiltRad), pixelSize/distance);
    } else {
      if(lanczos) reflSimulateKernelLanczos(regular, tilted, sinf(tiltRad), cosf(tiltRad), pixelSize/distance);
      else reflSimulateKernel(regular, tilted, sinf(tiltRad), cosf(tiltRad), pixelSize/distance);
    }
  }
}

void ewaldCorrectToRegular(Real* detector, Real* regular, Real** beamstop, Real a, int row, int column, Real centerPx, Real centerPy){
  resize_cuda_image(row, column);
  if(!(*beamstop)){
    myCuMalloc(Real, *beamstop, row*column);
    myDMalloc(Real, h_ones, row*column);
    for(int i = 0; i < row*column; i++) h_ones[i] = 0.0f;
    myMemcpyH2D(*beamstop, h_ones, row*column*sizeof(Real));
    myFree(h_ones);
  }
  ewaldCorrectKernel(detector, regular, *beamstop, (float)a, (float)centerPx, (float)centerPy);
}

void ewaldSimulateTilted(Real* regular, Real* detector, Real a, int row, int column, Real centerPx, Real centerPy){
  resize_cuda_image(row, column);
  ewaldSimulateKernel(regular, detector, (float)a, (float)centerPx, (float)centerPy);
}
