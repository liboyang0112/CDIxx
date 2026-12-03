#include "cudaConfig.hpp"
#include "format.hpp"
#include "imageFile.hpp"
#include <stdint.h>

// Raw int readers (uint8/uint16, 1 or 3 channels) -> Real in [0,1].
// The raw buffer is a row-major [row][col] image, each pixel holds nchann
// interleaved elements. For 3 channels the pixel is converted to gray using
// the Rec.601 luminance weights, matching the previous CPU implementation.
namespace{
const Real kR = 0.299f;
const Real kG = 0.587f;
const Real kB = 0.114f;
template<typename T>
__global__ void convInt1(int n, const T* __restrict__ in, Real* __restrict__ out, Real inv){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i >= n) return;
  out[i] = (Real)in[i] * inv;
}
template<typename T>
__global__ void convInt3(int n, const T* __restrict__ in, Real* __restrict__ out, Real inv){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i >= n) return;
  out[i] = (Real)in[3*i]   * inv * kR
         + (Real)in[3*i+1] * inv * kG
         + (Real)in[3*i+2] * inv * kB;
}
}

void gpuConvertRawInt(const void* d_raw, Real* d_out, int n, int nchann, int type){
  dim3 block(256);
  dim3 grid((n + 255) / 256);
  if(type == INT_16){
    if(nchann == 1) convInt1<uint16_t><<<grid,block>>>(n, (const uint16_t*)d_raw, d_out, 1.0f/65535.0f);
    else            convInt3<uint16_t><<<grid,block>>>(n, (const uint16_t*)d_raw, d_out, 1.0f/65535.0f);
  }else{  // INT_8
    if(nchann == 1) convInt1<unsigned char><<<grid,block>>>(n, (const unsigned char*)d_raw, d_out, 1.0f/255.0f);
    else            convInt3<unsigned char><<<grid,block>>>(n, (const unsigned char*)d_raw, d_out, 1.0f/255.0f);
  }
  gpuerr();
}
