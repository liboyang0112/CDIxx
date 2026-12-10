#include "fmt/core.h"
#include "cudaConfig.hpp"
#include "cuPlotter.hpp"
#include "propagator.hpp"
#include "misc.hpp"
#include <math.h>
using namespace std;

int main(int argc, char** argv){
  int N = 1024;
  Real pixelsize = 2.0;
  Real lambda = 0.6328;
  Real D = 1.5e4;
  Real theta = M_PI/4;
  float R = 80.0f;
  int zeropad = (argc > 1) ? atoi(argv[1]) : 0;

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

  // --- Object space plots ---

  // Input pupil
  myMemcpyD2D(d_plot, d_input, N*N*sizeof(complexFormat));
  plt.plotData(d_plot, MOD, 0, 1, "aniso_1_input", 0, 0, 1, "");

  // Anisotropic FWD propagation (circular probe)
  myCuDMalloc(complexFormat, d_fwd_aniso, N*N);
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  prop.obliquePropagateFwdAniso(d_tmp, d_fwd_aniso, theta, zeropad);
  myMemcpyD2D(d_plot, d_fwd_aniso, N*N*sizeof(complexFormat));
  plt.plotData(d_plot, MOD, 0, 1, "aniso_2_fwd_circular", 0, 0, 1, "");

  // Anisotropic BWD (round-trip)
  myCuDMalloc(complexFormat, d_rt_aniso, N*N);
  prop.obliquePropagateBwdAniso(d_fwd_aniso, d_rt_aniso, theta, zeropad);
  myMemcpyD2D(d_plot, d_rt_aniso, N*N*sizeof(complexFormat));
  plt.plotData(d_plot, MOD, 0, 1, "aniso_3_roundtrip", 0, 0, 1, "");

  // Original oblique FWD for comparison (elliptical probe)
  myCuDMalloc(complexFormat, d_fwd_orig, N*N);
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  prop.obliquePropagateFwd(d_tmp, d_fwd_orig, theta);
  myMemcpyD2D(d_plot, d_fwd_orig, N*N*sizeof(complexFormat));
  plt.plotData(d_plot, MOD, 0, 1, "aniso_4_orig_elliptical", 0, 0, 1, "");

  // --- K-space plots ---

  extern void obliqueRotatePhase(complexFormat*, complexFormat*, Real, Real, Real, Real, int);
  extern void obliqueRotatePhaseAniso(complexFormat*, complexFormat*, Real, Real, Real, Real, int, int);

  Real lambda_over_imagesize = lambda / (pixelsize * N);
  Real a_val = 2*M_PI*D/lambda;
  Real b_val = lambda_over_imagesize * lambda_over_imagesize;
  Real pk;

  // 1. Input k-space: FFT of pupil
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  pk = findMaxDev(d_plot);
  if(pk > 0) applyNorm(d_plot, 1.0/pk);
  plt.plotData(d_plot, MOD, 0, 1, "aniso_kspace_1_input", 0, 0, 1, "");
  // HSV: plot raw (unnormalized) for phase visibility
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  plt.plotData(d_plot, HSV, 0, 1, "aniso_kspace_1_input_HSV", 0, 0, 1, "");

  // 2. Aniso FWD k-space: replicate obliquePropagateFwdAniso internals
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  obliqueRotatePhaseAniso(d_plot, d_tmp, a_val, b_val, sin(theta), cos(theta), +1, zeropad);
  pk = findMaxDev(d_tmp);
  if(pk > 0) applyNorm(d_tmp, 1.0/pk);
  plt.plotData(d_tmp, MOD, 0, 1, "aniso_kspace_2_fwd_aniso", 0, 0, 1, "");
  // HSV: recompute without normalization
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  obliqueRotatePhaseAniso(d_plot, d_tmp, a_val, b_val, sin(theta), cos(theta), +1, zeropad);
  plt.plotData(d_tmp, HSV, 0, 1, "aniso_kspace_2_fwd_aniso_HSV", 0, 0, 1, "");

  // 3. Original oblique FWD k-space for comparison
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  obliqueRotatePhase(d_plot, d_tmp, a_val, b_val, sin(theta), cos(theta), +1);
  pk = findMaxDev(d_tmp);
  if(pk > 0) applyNorm(d_tmp, 1.0/pk);
  plt.plotData(d_tmp, MOD, 0, 1, "aniso_kspace_3_fwd_orig", 0, 0, 1, "");
  // HSV: recompute without normalization
  myMemcpyD2D(d_tmp, d_input, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  obliqueRotatePhase(d_plot, d_tmp, a_val, b_val, sin(theta), cos(theta), +1);
  plt.plotData(d_tmp, HSV, 0, 1, "aniso_kspace_3_fwd_orig_HSV", 0, 0, 1, "");

  // 4. Aniso round-trip k-space
  myMemcpyD2D(d_tmp, d_rt_aniso, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  pk = findMaxDev(d_plot);
  if(pk > 0) applyNorm(d_plot, 1.0/pk);
  plt.plotData(d_plot, MOD, 0, 1, "aniso_kspace_4_roundtrip", 0, 0, 1, "");
  // HSV: raw (no normalization)
  myMemcpyD2D(d_tmp, d_rt_aniso, N*N*sizeof(complexFormat));
  cudaConvertFO(d_tmp);
  myFFT(d_tmp, d_plot);
  cudaConvertFO(d_plot);
  plt.plotData(d_plot, HSV, 0, 1, "aniso_kspace_4_roundtrip_HSV", 0, 0, 1, "");

  // --- Numerical round-trip verification ---
  myDMalloc(complexFormat, h_in, N*N);
  myDMalloc(complexFormat, h_rt, N*N);
  myMemcpyD2H(h_in, d_input, N*N*sizeof(complexFormat));
  myMemcpyD2H(h_rt, d_rt_aniso, N*N*sizeof(complexFormat));

  Real max_diff = 0, sum_sq = 0, ref_sq = 0;
  for(int i = 0; i < N*N; i++){
    Real dr = h_rt[i].x - h_in[i].x, di = h_rt[i].y - h_in[i].y;
    max_diff = fmax(max_diff, sqrt(dr*dr + di*di));
    sum_sq += dr*dr + di*di;
    ref_sq += h_in[i].x*h_in[i].x + h_in[i].y*h_in[i].y;
  }
  Real rms = sqrt(sum_sq/(N*N)), ref_rms = sqrt(ref_sq/(N*N));
  Real rel = (ref_rms > 1e-12) ? rms/ref_rms : 0;

  fmt::println("=== Aniso FWD(D,θ) + BWD(D,θ) vs input ===");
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
