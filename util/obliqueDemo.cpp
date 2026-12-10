#include "fmt/core.h"
#include "cudaConfig.hpp"
#include "cuPlotter.hpp"
#include "propagator.hpp"
#include "misc.hpp"
#include <math.h>
using namespace std;

int main(){
  int N = 1024;
  Real pixelsize = 2.0;
  Real lambda = 0.6328;
  Real D = 1.5e4;
  Real theta = M_PI/4;
  float R = 80.0f;

  init_cuda_image();
  resize_cuda_image(N, N);
  plt.init(N, N);
  init_fft(N, N);

  // Hard circular pupil (display-centered: disk at [N/2, N/2])
  myCuDMallocClean(complexFormat, d_pupil, N*N);
  myDMalloc(complexFormat, h_pupil, N*N);
  for(int i = 0; i < N; i++){
    for(int j = 0; j < N; j++){
      float x = (j - N/2), y = (i - N/2);
      h_pupil[i*N+j] = complexFormat(sqrtf(x*x+y*y) <= R ? 1.0f : 0.0f, 0);
    }
  }
  myMemcpyH2D(d_pupil, h_pupil, N*N*sizeof(complexFormat));
  myFree(h_pupil);

  // Save input copy (propagators clobber their input buffer)
  myCuDMalloc(complexFormat, d_input, N*N);
  myMemcpyD2D(d_input, d_pupil, N*N*sizeof(complexFormat));

  propagator prop;
  prop.lambda = lambda;
  prop.pixelsize = pixelsize;
  prop.row = N;
  prop.column = N;
  prop.distance = D;

  myCuDMalloc(complexFormat, d_plot, N*N);
  myCuDMalloc(complexFormat, d_tmp, N*N);

  auto findMaxDev = [&](complexFormat* d) -> Real {
    myDMalloc(complexFormat, h_buf, N*N);
    myMemcpyD2H(h_buf, d, N*N*sizeof(complexFormat));
    Real mx = 0;
    for(int i = 0; i < N*N; i++){
      Real a = sqrt(h_buf[i].x*h_buf[i].x + h_buf[i].y*h_buf[i].y);
      if(a > mx) mx = a;
    }
    myFree(h_buf);
    return mx;
  };

  // --- Object space plots (plot immediately after each propagation) ---

  // Input pupil
  myMemcpyD2D(d_plot, d_input, N*N*sizeof(complexFormat));
  plt.plotData(d_plot, MOD, 0, 1, "obj_1_input", 0, 0, 1, "");

  // Straight ASP propagation
  myCuDMalloc(complexFormat, d_straight, N*N);
  prop.angularSpectrumPropagate(d_input, d_straight);
  myMemcpyD2D(d_plot, d_straight, N*N*sizeof(complexFormat));
  plt.plotData(d_plot, MOD, 0, 1, "obj_2_straight", 0, 0, 1, "");

  // Oblique FWD propagation (clobbers input buffer — use fresh copy)
  myCuDMalloc(complexFormat, d_fwd, N*N);
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  prop.obliquePropagateFwd(d_tmp, d_fwd, theta);
  myMemcpyD2D(d_plot, d_fwd, N*N*sizeof(complexFormat));
  plt.plotData(d_plot, MOD, 0, 1, "obj_3_oblique", 0, 0, 1, "");

  // Oblique BWD (round-trip)
  myCuDMalloc(complexFormat, d_rt, N*N);
  prop.obliquePropagateBwd(d_fwd, d_rt, theta);
  myMemcpyD2D(d_plot, d_rt, N*N*sizeof(complexFormat));
  plt.plotData(d_plot, MOD, 0, 1, "obj_4_roundtrip", 0, 0, 1, "");

  // --- K-space plots ---

  // Input k-space: FFT of pupil
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  Real pk = findMaxDev(d_plot);
  if(pk > 0) applyNorm(d_plot, 1.0/pk);
  plt.plotData(d_plot, MOD, 0, 1, "kspace_1_input", 0, 0, 1, "");
  // HSV: raw (unnormalized) for phase visibility
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  plt.plotData(d_plot, HSV, 0, 1, "kspace_1_input_HSV", 0, 0, 1, "");

  // Oblique k-space: replicate obliquePropagateFwd internals
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  Real lambda_over_imagesize = lambda / (pixelsize * N);
  Real a_val = 2*M_PI*D/lambda;
  Real b_val = lambda_over_imagesize * lambda_over_imagesize;
  extern void obliqueRotatePhase(complexFormat*, complexFormat*, Real, Real, Real, Real, int);
  obliqueRotatePhase(d_plot, d_tmp, a_val, b_val, sin(theta), cos(theta), +1);
  pk = findMaxDev(d_tmp);
  if(pk > 0) applyNorm(d_tmp, 1.0/pk);
  plt.plotData(d_tmp, MOD, 0, 1, "kspace_2_oblique", 0, 0, 1, "");
  // HSV: raw (unnormalized)
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  obliqueRotatePhase(d_plot, d_tmp, a_val, b_val, sin(theta), cos(theta), +1);
  plt.plotData(d_tmp, HSV, 0, 1, "kspace_2_oblique_HSV", 0, 0, 1, "");

  // Round-trip k-space
  myMemcpyD2D(d_tmp, d_rt, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  pk = findMaxDev(d_plot);
  if(pk > 0) applyNorm(d_plot, 1.0/pk);
  plt.plotData(d_plot, MOD, 0, 1, "kspace_3_roundtrip", 0, 0, 1, "");
  // HSV: raw (unnormalized)
  myMemcpyD2D(d_tmp, d_rt, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  plt.plotData(d_plot, HSV, 0, 1, "kspace_3_roundtrip_HSV", 0, 0, 1, "");

  // --- Numerical round-trip verification ---
  myDMalloc(complexFormat, h_in, N*N);
  myDMalloc(complexFormat, h_rt, N*N);
  myMemcpyD2H(h_in, d_input, N*N*sizeof(complexFormat));
  myMemcpyD2H(h_rt, d_rt, N*N*sizeof(complexFormat));

  Real max_diff = 0, sum_sq = 0, ref_sq = 0;
  for(int i = 0; i < N*N; i++){
    Real dr = h_rt[i].x - h_in[i].x, di = h_rt[i].y - h_in[i].y;
    max_diff = fmax(max_diff, sqrt(dr*dr + di*di));
    sum_sq += dr*dr + di*di;
    ref_sq += h_in[i].x*h_in[i].x + h_in[i].y*h_in[i].y;
  }
  Real rms = sqrt(sum_sq/(N*N)), ref_rms = sqrt(ref_sq/(N*N));
  Real rel = (ref_rms > 1e-12) ? rms/ref_rms : 0;

  fmt::println("=== FWD(D,θ) + BWD(D,θ) vs input ===");
  fmt::println("D={:.4g} μm, θ={:.1f}°, R={:.0f}px", D, theta*180/M_PI, R);
  fmt::println("Max abs diff:  {:.6e}", max_diff);
  fmt::println("RMS diff:      {:.6e}", rms);
  fmt::println("RMS reference: {:.6e}", ref_rms);
  fmt::println("Relative RMS:  {:.4f}%", rel*100);
  if(rel < 0.01) fmt::println("PASS");
  else if(rel < 0.05) fmt::println("WARN");
  else fmt::println("FAIL");

  myFree(h_in); myFree(h_rt);
  fmt::println("Done.");
  return 0;
}