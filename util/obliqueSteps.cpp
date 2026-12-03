#include "fmt/core.h"
#include "cudaConfig.hpp"
#include "cuPlotter.hpp"
#include "propagator.hpp"
#include "misc.hpp"
#include <math.h>
#include <string>
using namespace std;


// FWHM along x (columns) through row, or along y (rows) through column
static Real fwhmX(Real* h, int N, int row){
  Real peak = 0;
  for(int j = 0; j < N; j++) peak = fmaxf(peak, h[row*N+j]);
  Real half = peak/2;
  int j0 = N/2; while(j0 > 0 && h[row*N+j0] > half) j0--;
  int j1 = N/2; while(j1 < N-1 && h[row*N+j1] > half) j1++;
  return j1 - j0;
}
static Real fwhmY(Real* h, int N, int col){
  Real peak = 0;
  for(int i = 0; i < N; i++) peak = fmaxf(peak, h[i*N+col]);
  Real half = peak/2;
  int i0 = N/2; while(i0 > 0 && h[i0*N+col] > half) i0--;
  int i1 = N/2; while(i1 < N-1 && h[i1*N+col] > half) i1++;
  return i1 - i0;
}
static void reportWidth(complexFormat* d_field, int N, const char* name){
  myDMalloc(complexFormat, h_field, N*N);
  myMemcpyD2H(h_field, d_field, N*N*sizeof(complexFormat));
  myDMalloc(Real, h_int, N*N);
  for(int i = 0; i < N*N; i++)
    h_int[i] = h_field[i].x*h_field[i].x + h_field[i].y*h_field[i].y;
  fmt::println("{}: FWHM_x={:.1f}px  FWHM_y={:.1f}px  ratio={:.4f}",
               name, fwhmX(h_int, N, N/2), fwhmY(h_int, N, N/2), fwhmX(h_int, N, N/2)/fwhmY(h_int, N, N/2));
  myFree(h_int);
  myFree(h_field);
}

int main(int argc, char* argv[]){
  int N = 1024;
  Real pixelsize = 2.0;
  Real lambda = 0.6328;
  Real D = 3e3;
  Real theta = 0.1;
  float w0 = 128.0;
  if(argc > 1) theta = stof(argv[1]);
  if(argc > 2) pixelsize = stof(argv[2]);
  if(argc > 3) w0 = stof(argv[3]);
  if(argc > 4) D = stof(argv[4]);

  init_cuda_image();
  resize_cuda_image(N, N);
  plt.init(N, N);
  init_fft(N, N);

  fmt::println("params: theta={:.4f} rad, pixelsize={:.3f} um, w0={:.0f}px, D={:.0f}um",
               theta, pixelsize, w0, D);
  fmt::println("k-space FOV: +/- lambda/(2px) = {:.3f} (k0 units) = {:.1f} deg; expected stretch 1/cos(theta) = {:.4f}",
               lambda/(2*pixelsize), atanf(lambda/(2*pixelsize))*180.0f/M_PI, 1.0f/cosf(theta));

  // ---------- Step 1: initial beam (Gaussian) at the pupil plane ----------
  myCuDMallocClean(complexFormat, d_pupil, N*N);
  myDMalloc(complexFormat, h_pupil, N*N);
  for(int i = 0; i < N; i++){
    for(int j = 0; j < N; j++){
      float x = (j - N/2);
      float y = (i - N/2);
      float r2 = x*x + y*y;
      float amp = expf(-r2/(w0*w0));
      h_pupil[i*N+j] = complexFormat(amp, 0);
    }
  }
  myMemcpyH2D(d_pupil, h_pupil, N*N*sizeof(complexFormat));
  myFree(h_pupil);

  plt.plotData(d_pupil, MOD, 0, 1, "step1_initial_beam.png", 1, 0, 1, 0);
  plt.plotData(d_pupil, HSV, 0, 1, "step1_initial_beam", 0, 0, 1, "step1_initial_beam");

  // ---------- Step 2: k-vectors (angular spectrum of the pupil) ----------
  myCuDMalloc(complexFormat, d_kv, N*N);
  myFFT(d_pupil, d_kv);
  applyNorm(d_kv, 1./(N*N));
  cudaConvertFO(d_kv);  // center the spectrum

  plt.plotData(d_kv, MOD, 0, 1, "step2_kvectors.png", 1, 0, 1, 0);
  plt.plotData(d_kv, PHASE, 0, 1, "step2_kvectors_phase.png", 0, 0, 1, 0);

  // dump centered angular spectrum
  {
    myDMalloc(complexFormat, h_dump, N*N);
    myMemcpyD2H(h_dump, d_kv, N*N*sizeof(complexFormat));
    FILE* f = fopen("step2_kv_centered.cplx", "wb");
    fwrite(h_dump, sizeof(complexFormat), N*N, f);
    fclose(f);
    myFree(h_dump);
  }
  // ---------- Step 3: de-tilted k-vector rotation into the oblique surface frame ----------
  // Output grid = de-tilted surface frame: u = k_parallel - sin(theta), so the beam
  // (kx = 0 in the pupil) maps exactly to the grid center with interpolation weight
  // 1.0 — same center-aligned design as reflCorrectToRegular (Catmull-Rom in kx).
  myCuDMalloc(complexFormat, d_kvt, N*N);
  Real lambda_over_imagesize = lambda/(pixelsize*N);
  Real a = 2*M_PI*D/lambda;
  Real b = lambda_over_imagesize*lambda_over_imagesize;
  {
    const float st = sinf(theta), ct = cosf(theta);
    const float sb = sqrtf(b);
    myDMalloc(complexFormat, h_in, N*N);
    myDMalloc(complexFormat, h_out, N*N);
    myMemcpyD2H(h_in, d_kv, N*N*sizeof(complexFormat));
    for(int r = 0; r < N; r++){
      const float ky = (r - N/2) * sb;
      for(int c = 0; c < N; c++){
        const float kxt = (c - N/2) * sb + st;  // de-tilted surface coord: u + sinT
        const float disc = 1.0f - kxt*kxt - ky*ky;
        if(disc < 0){ h_out[r*N+c] = complexFormat(0,0); continue; }
        const float kzt = sqrtf(disc);
        const float kxs = kxt*ct - kzt*st;      // lab-frame source kx (= 0 at grid center)
        const float ysrc = kxs/sb + (float)(N/2);
        const int c0 = (int)floorf(ysrc) - 1;
        const float fc = ysrc - (float)(int)floorf(ysrc);
        if(c0 < 0 || c0+3 >= N){ h_out[r*N+c] = complexFormat(0,0); continue; }
        const float w0 = 0.5f*(-fc + 2*fc*fc - fc*fc*fc);
        const float w1 = 0.5f*(2 - 5*fc*fc + 3*fc*fc*fc);
        const float w2 = 0.5f*(fc + 4*fc*fc - 3*fc*fc*fc);
        const float w3 = 0.5f*(-fc*fc + fc*fc*fc);
        const float re = w0*h_in[r*N+c0].x   + w1*h_in[r*N+c0+1].x
                       + w2*h_in[r*N+c0+2].x + w3*h_in[r*N+c0+3].x;
        const float im = w0*h_in[r*N+c0].y   + w1*h_in[r*N+c0+1].y
                       + w2*h_in[r*N+c0+2].y + w3*h_in[r*N+c0+3].y;
        const float kzs = sqrtf(fmaxf(1.0f - kxs*kxs - ky*ky, 0.0f));
        const float knorm = kzs*ct - kxs*st;
        float sr, cr;
        sincosf(a * kzs, &sr, &cr);
        const float wj = kzs / (knorm + 1e-12f);
        h_out[r*N+c] = complexFormat(wj*(re*cr - im*sr), wj*(re*sr + im*cr));
      }
    }
    myMemcpyH2D(d_kvt, h_out, N*N*sizeof(complexFormat));
    myFree(h_out);
    myFree(h_in);
  }

  plt.plotData(d_kvt, MOD, 0, 1, "step3_transformed_kvectors.png", 1, 0, 1, 0);
  plt.plotData(d_kvt, PHASE, 0, 1, "step3_transformed_kvectors_phase.png", 0, 0, 1, 0);
  // dump rotated (centered) spectrum
  {
    myDMalloc(complexFormat, h_dump, N*N);
    myMemcpyD2H(h_dump, d_kvt, N*N*sizeof(complexFormat));
    FILE* f = fopen("step3_kvt_centered.cplx", "wb");
    fwrite(h_dump, sizeof(complexFormat), N*N, f);
    fclose(f);
    myFree(h_dump);
  }

  // ---------- Step 4: wavefront in oblique surface (IFFT of transformed k-vectors) ----------
  cudaConvertFO(d_kvt);  // uncenter before IFFT
  myCuDMalloc(complexFormat, d_surf, N*N);
  myIFFT(d_kvt, d_surf);

  plt.plotData(d_surf, MOD, 0, 1, "step4_oblique_surface.png", 1, 0, 1, 0);
  plt.plotData(d_surf, HSV, 0, 1, "step4_oblique_surface", 0, 0, 1, "step4_oblique_surface");

  // ---------- Step 5 (reference): straight propagation to a flat surface ----------
  myCuDMalloc(complexFormat, d_straight, N*N);
  propagator prop;
  prop.lambda = lambda;
  prop.distance = D;
  prop.pixelsize = pixelsize;
  prop.row = N;
  prop.column = N;
  prop.angularSpectrumPropagate(d_pupil, d_straight);

  plt.plotData(d_straight, MOD, 0, 1, "step5_straight_surface.png", 1, 0, 1, 0);
  plt.plotData(d_straight, HSV, 0, 1, "step5_straight_surface", 0, 0, 1, "step5_straight_surface");

  // dump oblique surface field (float32 complex) for offline analysis
  {
    myDMalloc(complexFormat, h_dump, N*N);
    myMemcpyD2H(h_dump, d_surf, N*N*sizeof(complexFormat));
    FILE* f = fopen("step4_surf_field.cplx", "wb");
    fwrite(h_dump, sizeof(complexFormat), N*N, f);
    fclose(f);
    myFree(h_dump);
  }
  fmt::println("Done. Beam widths on the surfaces:");
  reportWidth(d_straight, N, "straight");
  reportWidth(d_surf,     N, "oblique");
  fmt::println("Done. Step images written to CWD.");
  return 0;
}
