#include "cudaConfig.hpp"
#include "fmt/core.h"
#include "imgio.hpp"
#include "cub_wrap.hpp"
#include <fmt/base.h>
#include <math.h>
#include <complex.h>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <gsl/gsl_spline.h>
#include "misc.hpp"

// Read an image into a GPU Real buffer.
// readRawImage decodes the file (png/tiff/bin) into a raw CPU buffer and owns a
// single imageFile. We copy the raw bytes to the GPU and convert to Real there
// (scaling ints to [0,1], gray-ing RGB). If `buffer` is non-null the result is
// written directly into it (no extra copy); otherwise a new GPU buffer is
// allocated. Either way the destination buffer is returned.
Real* readImage(const char* name, int &row, int &col, void* buffer, int* type){
  printf("Reading image: %s\n", name);
  { FILE* chk = fopen(name, "rb"); // fail fast on missing/unreadable input so a bad job can't abort the server
    if(!chk) throw std::runtime_error(std::string("cannot open input image: ") + name);
    fclose(chk); }
  struct imageFile* f = 0;
  void* raw = readRawImage(name, &f);
  if(!raw){
    free(f);
    throw std::runtime_error(std::string("failed to read input image: ") + name);
  }
  row = f->rows;
  col = f->cols;
  int nchann = f->nchann;
  int itype = f->type;
  // report the type of the returned buffer (always Real, or complexFormat for .bin complex)
  if(type) *type = (itype == FLOAT2) ? COMPLEXIDX : REALIDX;
  int n = row * col;
  size_t rawBytes = (size_t)n * nchann * typeSizes[itype];

  void* d_out = buffer;
  if(!d_out){
    if(itype == FLOAT || itype == FLOAT2) d_out = memMngr.borrowCache(rawBytes);
    else d_out = memMngr.borrowCache((size_t)n * sizeof(Real));
  }
  if(itype == FLOAT || itype == FLOAT2){  // .bin is already Real/complexFormat
    myMemcpyH2D(d_out, raw, rawBytes);
  }else{
    char* d_raw = 0;
    myCuMalloc(char, d_raw, rawBytes);
    myMemcpyH2D(d_raw, raw, rawBytes);
    gpuConvertRawInt(d_raw, (Real*)d_out, n, nchann, itype);
    myCuFree(d_raw);
  }
  free(raw);     // free the raw CPU buffer
  free(f);       // free the imageFile (allocated in readRawImage)
  return (Real*)d_out;
}
complexFormat findMiddle(complexFormat* d_in, int num){
  if(num==0) num = memMngr.getSize(d_in)/sizeof(complexFormat);
  myCuDMalloc(Real, out, 3);
  myDMalloc(Real, h_out, 3);
  findMiddleSumsC(d_in, num, getCudaRows(), getCudaCols(), out);
  myMemcpyD2H(h_out, out, 3*sizeof(Real));
  myCuFree(out);
  myFree(h_out);
  return {h_out[0]/h_out[2], h_out[1]/h_out[2]};
};
complexFormat findMiddle(Real* d_in, int num){
  if(num==0) num = memMngr.getSize(d_in)/sizeof(Real);
  myCuDMalloc(Real, out, 3);
  myDMalloc(Real, h_out, 3);
  findMiddleSums(d_in, num, getCudaRows(), getCudaCols(), out);
  myMemcpyD2H(h_out, out, 3*sizeof(Real));
  myCuFree(out);
  myFree(h_out);
  return {h_out[0]/h_out[2], h_out[1]/h_out[2]};
};
void readComplexWaveFront(const char* intensityFile, const char* phaseFile, Real* &d_intensity, Real* &d_phase, int &objrow, int &objcol){
  size_t sz = 0;
  if(intensityFile) {
    d_intensity = readImage(intensityFile, objrow, objcol, d_intensity);  // fill or allocate
    sz = objrow*objcol*sizeof(Real);
  }
  if(phaseFile) {
    int tmprow,tmpcol;
    Real* phase = readImage(phaseFile, tmprow,tmpcol);
    if(!intensityFile) {
      objrow = tmprow;
      objcol = tmpcol;
      sz = tmprow*tmpcol*sizeof(Real);
    }
    size_t tmpsz = tmprow*tmpcol*sizeof(Real);
    if(tmprow==objrow && tmpcol==objcol){
      if(d_phase) myCuFree(d_phase);
      d_phase = phase;  // use the fresh buffer directly (no D2D)
    }else{
      if(!d_phase) myCuMalloc(Real, d_phase, objrow*objcol);
      resize_cuda_image(objrow, objcol);
      if(tmpsz > sz) crop(phase, d_phase, tmprow, tmpcol);
      else pad(phase, d_phase, tmprow, tmpcol);
      myCuFree(phase);
    }
  }
}
void applyGaussConv(Real* input, Real* output, Real* gaussMem, Real sigma, int size){
  if(size == 0) size = int(floor(sigma*6))>>1; // r=3 sigma to ensure the contribution outside kernel is negligible (0.01 of the maximum)
  int width = (size<<1)+1;
  createGauss(gaussMem, width, sigma);
  int tilesize = (sq(width+15)+sq(width));
  applyConvolution(tilesize*sizeof(Real), input, output, gaussMem, size, size);
}

void shiftMiddle(complexFormat* wave){
  cudaConvertFO(wave);
  myFFT(wave, wave);
  rotateToReal(wave);
  applyNorm(wave, 1./(getCudaRows()*getCudaCols()));
  myIFFT(wave, wave);
  cudaConvertFO(wave);
}

void shiftWave(complexFormat* wave, Real shiftx, Real shifty){
  myFFT(wave, wave);
  cudaConvertFO(wave);
  multiplyShift(wave, shiftx, shifty);
  cudaConvertFO(wave);
  applyNorm(wave, 1./(getCudaRows()*getCudaCols()));
  myIFFT(wave, wave);
}

void shiftWave(void* plan, complexFormat* wave, Real shiftx, Real shifty){
  myFFTM(plan, wave, wave);
  cudaConvertFO(wave);
  multiplyShift(wave, shiftx, shifty);
  cudaConvertFO(wave);
  applyNorm(wave, 1./(getCudaRows()*getCudaCols()));
  myIFFTM(plan, wave, wave);
}

uint32_t* createMaskMap(Real* refMask, int &pixCount, int row, int col, int mrow, int mcol, int shiftx, int shifty){
  //==create reference mask and it's map: d_maskMap, allocate refs==
  pixCount = 0;
  for(int idx = 0; idx < mrow*mcol ; idx++){
    if(refMask[idx] > 0.5) pixCount++;
  }
  myDMalloc(uint32_t, maskMap, pixCount);
  int idx = 0, ic = 0;
  for(int x = 0; x < mrow ; x++){
    for(int y = 0; y < mcol ; y++){
      if(refMask[idx] > 0.5 && x+shiftx < row && y+shifty < col) {
        maskMap[ic] = (x+shiftx)*col + y+ shifty; //put mask in the middle
        ic++;
      }
      idx++;
    }
  }
  return maskMap;
}

void unwrapPhaseFFT(Real* d_wrapped_phase, Real* d_unwrapped_phase, int width, int height) {
    const int N = width * height;

    // --- Step 1: Allocate workspace ---
    myCuDMalloc(Real, d_b, N);           // divergence (∇·v)
    myCuDMalloc(complexFormat, d_fft, (width/2 + 1) * height);

    // --- Step 2: Compute divergence b = ∂gx/∂x + ∂gy/∂y ---
    phaseUnwrapping(d_wrapped_phase);

    // --- Step 3: Forward FFT: b(x,y) → B(kx,ky) ---
    init_fft(width, height);
    myFFTR2C(d_b, d_fft);
    // --- Step 4: Solve in frequency domain: Ψ(k) = B(k) / |k|² ---
    resize_cuda_image(width/2+1, height);
    solve_poisson_frequency_domain(d_fft);
    resize_cuda_image(width, height);
    // --- Step 5: Inverse FFT: Ψ(k) → ψ(x,y) ---
    myFFTC2R(d_fft, d_unwrapped_phase);
    applyNorm(d_unwrapped_phase, 1./(width * height));  // normalize IFFT
    myCuFree(d_b);
    myCuFree(d_fft);
}

void createCircleMask(Real* data, Real x0, Real y0, Real r, bool isFreq){
  C_circle cir;
  cir.x0=x0;
  cir.y0=y0;
  cir.r=r;
  myCuDMalloc(C_circle, cuda_spt, 1);
  myMemcpyH2D(cuda_spt, &cir, sizeof(cir));
  createMask(data, cuda_spt,isFreq);
  myCuFree(cuda_spt);
}

void convolute(complexFormat* store, complexFormat* input1, complexFormat* input2, complexFormat* cache, int upsample, void* handle){
  myFFT(input1, store);
  myFFT(input2, cache);
  multiplyConj(store, store, cache);
  if(upsample > 1){
    int row0 = getCudaRows();
    int col0 = getCudaCols();
    int row1 = row0*upsample;
    int col1 = col0*upsample;
    cudaConvertFO(store);
    resize_cuda_image(row1, col1);
    pad(store, cache, row0, col0);
    cudaConvertFO(cache);
    myIFFTM(handle, cache, cache);
    resize_cuda_image(row0, col0);
    crop(cache, store, row1, col1);
  }else
    myIFFT(store, store);
}
Real* createBeamStop(int row, int column, int beamStopSize){
  myCuDMalloc(Real, beamstop, row*column);
  createCircleMask(beamstop, row>>1, column>>1, beamStopSize, 1);
  return beamstop;
}

void getNormSpectrum(const char* fspectrum, const char* ccd_response, Real &startLambda, Real &endLambda, int &nlambda, double *& outlambda, double *& outspectrum){
  std::vector<double> spectrum_lambda;
  std::vector<double> spectrum;
  std::vector<double> ccd_lambda;
  std::vector<double> ccd_rate;
  std::ifstream file_spectrum, file_ccd_response;
  std::ofstream file_out("spectTccd.txt");
  double threshold = 1e-3;
  file_spectrum.open(fspectrum);
  if(!file_spectrum) {
    fmt::println("file {} not found", fspectrum);
    abort();
  }
  file_ccd_response.open(ccd_response);
  double lambda, val, maxval;
  maxval = 0;
  while(file_spectrum){
    file_spectrum >> lambda >> val;
    spectrum_lambda.push_back(lambda);
    spectrum.push_back(val);
    if(val > maxval) maxval = val;
  }
  while(file_ccd_response>>lambda>>val){
    ccd_lambda.push_back(lambda);
    ccd_rate.push_back(val);
  }
  endLambda = std::min(Real(spectrum_lambda.back()),endLambda);
  bool isShortest = 1;
  nlambda = 0;
  gsl_interp_accel *acc = gsl_interp_accel_alloc ();
  gsl_spline *spline = gsl_spline_alloc (gsl_interp_cspline, ccd_lambda.size());
  gsl_spline_init (spline, &ccd_lambda[0], &ccd_rate[0], ccd_lambda.size());
  double ccdmax = ccd_lambda.back();
  double ccd_rate_max = ccd_rate.back();
  for(unsigned int i = 0; i < spectrum.size(); i++){
    lambda = spectrum_lambda[i];
    if(lambda<startLambda) continue;
    if(lambda>=endLambda) break;
    if(isShortest && spectrum[i] < threshold*maxval) continue;
    if(isShortest) startLambda = lambda;
    isShortest = 0;
    double ccd_rate_i = ccd_rate[0];
    if(lambda >= ccdmax) ccd_rate_i = ccd_rate_max;
    else if(lambda > ccd_lambda[0]) ccd_rate_i = gsl_spline_eval (spline, lambda, acc);
    spectrum_lambda[nlambda] = lambda/startLambda;
    //if(lambda >= 940) ccd_rate_i*=2;
    //if(lambda < 800) ccd_rate_i *= 0.9;
    spectrum[nlambda] = spectrum[i]/maxval*ccd_rate_i;
    nlambda++;
  }
  endLambda /= startLambda;
  myMalloc(double, outlambda, nlambda);
  myMalloc(double, outspectrum, nlambda);
  for(int i = 0; i < nlambda; i++){
    outlambda[i] = spectrum_lambda[i];
    outspectrum[i] = spectrum[i];
    file_out << spectrum_lambda[i]*startLambda<<" "<<spectrum[i]<<std::endl;
  }
  file_out.close();
  gsl_spline_free (spline);
  gsl_interp_accel_free (acc);
}
void getRealSpectrum(const char* ccd_response, int nlambda, double* lambdas, double* spectrum){ // remove CCD response
  std::vector<double> ccd_lambda;
  std::vector<double> ccd_rate;
  std::ifstream file_ccd_response;
  file_ccd_response.open(ccd_response);
  double lambda, val;
  while(file_ccd_response>>lambda>>val){
    ccd_lambda.push_back(lambda);
    ccd_rate.push_back(val);
  }
  gsl_interp_accel *acc = gsl_interp_accel_alloc ();
  gsl_spline *spline = gsl_spline_alloc (gsl_interp_cspline, ccd_lambda.size());
  gsl_spline_init (spline, &ccd_lambda[0], &ccd_rate[0], ccd_lambda.size());
  if(0)
    for(int i = 0; i < nlambda; i++){
      if(lambdas[i] < ccd_lambda[0]){
        fmt::println("lambda smaller than ccd curve min {:f} < {:f}", lambdas[i], ccd_lambda[0]);
        spectrum[i] /= ccd_rate[0];
      }else if(lambdas[i] > ccd_lambda.back()){
        fmt::println("lambda larger than ccd curve max {:f} > {:f}", lambdas[i], ccd_lambda.back());
        spectrum[i] /= ccd_rate.back();
      }else
      spectrum[i] /= gsl_spline_eval (spline, lambdas[i], acc);
    }
  gsl_spline_free (spline);
  gsl_interp_accel_free (acc);
}

Real* readPNG(const char* name, int &row, int &col) {
    uint16_t* raw = readRawPNG(name, &row, &col);
    if (!raw) return nullptr;

    size_t sz_raw = row * col * sizeof(uint16_t);

    myCuDMalloc(uint16_t, d_raw, row*col);
    myMemcpyH2D(d_raw, raw, sz_raw);

    myCuDMalloc(Real, d_real, row*col);
    resize_cuda_image(row, col);
    assignVal(d_real, d_raw);
    applyNorm(d_real, 1.0f / 65535.0f);

    myCuFree(d_raw);
    free(raw);

    return d_real;
}
std::vector<int> findPeaks(Real* image, int epsilon) {
  std::vector<int> peaks;
  if (epsilon <= 0) return peaks;
  int cols = getCudaCols();
  int rows = getCudaRows();
  size_t sz = rows * cols * sizeof(Real);
  myCuDMalloc(Real, tmp, rows * cols);
  myMemcpyD2D(tmp, image, sz);
  Real max = findMax(tmp);
  if (max <= 0) { myCuFree(tmp); return peaks; }
  Real threshold = max / 8;
  myCuDMalloc(Real, mask, rows * cols);
  myCuDMalloc(C_circle, cuda_spt, 1);
  C_circle cir;
  resize_cuda_image(rows, cols);
  while (max > threshold) {
    int idx = findMaxIdx(tmp);
    peaks.push_back(idx);
    int y = idx % cols;
    int x = idx / cols;
    cir.x0 = x;
    cir.y0 = y;
    cir.r  = epsilon;
    myMemcpyH2D(cuda_spt, &cir, sizeof(cir));
    createMask<C_circle>(mask, cuda_spt, false);
    applyMaskBar(tmp, mask, 0.5);
    max = findMax(tmp);
  }
  myCuFree(tmp);
  myCuFree(mask);
  myCuFree(cuda_spt);
  return peaks;
}
std::vector<Real> getPeakEnergies(Real* image, const std::vector<int>& peaks, int epsilon) {
  std::vector<Real> energies;
  if (epsilon <= 0 || peaks.empty()) return energies;
  int cols = getCudaCols();
  int rows = getCudaRows();
  size_t sz = rows * cols * sizeof(Real);
  myCuDMalloc(Real, tmp, rows * cols);
  myMemcpyD2D(tmp, image, sz);
  myCuDMalloc(Real, orig, rows * cols);
  myMemcpyD2D(orig, image, sz);
  myCuDMalloc(Real, mask, rows * cols);
  myCuDMalloc(C_circle, cuda_spt, 1);
  resize_cuda_image(rows, cols);
  energies.reserve(peaks.size());
  for (int peak_idx : peaks) {
    myMemcpyD2D(tmp, orig, sz);
    int y = peak_idx % cols;
    int x = peak_idx / cols;
    C_circle cir;
    cir.x0 = x;
    cir.y0 = y;
    cir.r  = epsilon;
    myMemcpyH2D(cuda_spt, &cir, sizeof(cir));
    createMask<C_circle>(mask, cuda_spt, false);
    applyMask(tmp, mask, 0.5);
    Real energy = findSum(tmp, rows * cols, nullptr);
    energies.push_back(energy);
  }
  myCuFree(tmp);
  myCuFree(orig);
  myCuFree(mask);
  myCuFree(cuda_spt);
  return energies;
}
std::vector<PeakPos> refinePeaks(Real* image, const std::vector<int>& peaks, Real sigma){
  std::vector<PeakPos> positions;
  if(peaks.empty() || sigma <= 0) return positions;
  int cols = getCudaCols();
  int rows = getCudaRows();
  int n = peaks.size();
  positions.reserve(n);
  // One GPU mask buffer reused for each peak
  myCuDMalloc(Real, mask, rows*cols);
  for(int i = 0; i < n; i++){
    int idx = peaks[i];
    int y0 = idx % cols;
    int x0 = idx / cols;
    // Circular mask on GPU
    createCircleMask(mask, (Real)x0, (Real)y0, sigma * 2, 0);
    // Multiply image by mask, then findMiddle gives weighted centroid
    myCuDMalloc(Real, masked, rows*cols);
    multiply(masked, image, mask);
    complexFormat center = findMiddle(masked, rows*cols);
    myCuFree(masked);
    positions.push_back({(Real)creal(center), (Real)cimag(center)});
  }
  myCuFree(mask);
  return positions;
}

std::vector<Real*> createPeakGauss(const std::vector<int>& peaks, const std::vector<Real>& energies, Real epsilon) {
  std::vector<Real*> ratios;
  if (epsilon <= 0 || peaks.empty() || peaks.size() != energies.size()) return ratios;
  int cols = getCudaCols();
  int rows = getCudaRows();
  int numPeaks = peaks.size();
  myCuDMalloc(int, d_peaks, numPeaks);
  myCuDMalloc(Real, d_energies, numPeaks);
  myCuDMalloc(Real, d_total, rows * cols);
  myMemcpyH2D(d_peaks, (void*)peaks.data(), numPeaks*sizeof(int));
  myMemcpyH2D(d_energies, (void*)energies.data(), numPeaks*sizeof(Real));
  resize_cuda_image(rows, cols);
  peakGaussSum(d_peaks, d_energies, d_total, (Real)epsilon, numPeaks);
  for (int i = 0; i < numPeaks; i++) {
    myCuDMalloc(Real, d_ratio, rows*cols);
    peakGaussRatio(d_peaks, d_energies, d_total, d_ratio, (Real)epsilon, i);
    ratios.push_back(d_ratio);
  }
  myCuFree(d_peaks);
  myCuFree(d_energies);
  myCuFree(d_total);
  return ratios;
}
