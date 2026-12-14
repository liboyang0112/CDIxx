#include "svdContext.hpp"
#include "cudaConfig.hpp"
#include "ptycho.hpp"
#include <fmt/base.h>
#include <cmath>
#include <string>

using namespace std;

// Complex SVD API (cuComplex = float2 = complexFormat)
#define SVD_SUCCESS 0
extern int svdc_init(int M, int N);
extern int svdc_execute(int handle, const float2 *d_A_input);
extern int svdc_destroy(int handle);
extern float* svdc_get_singular_values(int handle);
extern float2* svdc_get_VT_matrix(int handle);
extern float2* svdc_get_U_matrix(int handle);
extern const char* svd_get_last_error();
extern int svdc_reconstruct(int handle, float2 *d_U_scaled, float2 *d_VT, float2 *d_recon, int M, int N, int ncomp);

void svdCtx_init(SVDContext& ctx, int nlambda_, int row_O_, int column_O_,
                 const double* lambdas_) {
  ctx.nlambda = nlambda_;
  ctx.row_O = row_O_;
  ctx.column_O = column_O_;
  ctx.lambdas = lambdas_;
  
  ctx.alignC_row = (int)(row_O_ / lambdas_[nlambda_-1] + 0.5);
  ctx.alignC_col = (int)(column_O_ / lambdas_[nlambda_-1] + 0.5);
  ctx.npix = ctx.alignC_row * ctx.alignC_col;
  
  // Allocate SVD input matrix
  ctx.svdA = (complexFormat*)memMngr.borrowCache((size_t)nlambda_ * ctx.npix * sizeof(complexFormat));
  
  // Per-wavelength freq buffers
  ctx.alignImgArr = new complexFormat*[nlambda_]();
  for(int il = 0; il < nlambda_ - 1; il++){
    Real lr = lambdas_[0] / lambdas_[il];
    int Sr = (int)(row_O_ * lr + 0.5);
    int Sc = (int)(column_O_ * lr + 0.5);
    ctx.alignImgArr[il] = (complexFormat*)memMngr.borrowCache((size_t)Sr * Sc * sizeof(complexFormat));
  }
  
  // FFT plans
  ctx.plansF = new void*[nlambda_]();
  for(int il = 0; il < nlambda_; il++){
    Real lambda_ratio = lambdas_[0] / lambdas_[il];
    int S_row = (int)(row_O_ * lambda_ratio + 0.5);
    int S_col = (int)(column_O_ * lambda_ratio + 0.5);
    if(S_row != ctx.alignC_row || S_col != ctx.alignC_col){
      createPlan(&ctx.plansF[il], S_row, S_col);
    }
  }
  createPlan(&ctx.planI_common, ctx.alignC_row, ctx.alignC_col);
  
  // Initialize SVD
  ctx.svd_handle = svdc_init(ctx.npix, nlambda_);
  if(ctx.svd_handle < 0){
    fmt::println("Complex SVD init failed: {}", svd_get_last_error());
    ctx.initialized = false;
    return;
  }
  
  ctx.initialized = true;
}

void svdCtx_downsample(SVDContext& ctx, complexFormat** objectWaves) {
  resize_cuda_image(ctx.alignC_row, ctx.alignC_col);
  for(int il = 0; il < ctx.nlambda; il++){
    Real lambda_ratio = ctx.lambdas[0] / ctx.lambdas[il];
    int S_row = (int)(ctx.row_O * lambda_ratio + 0.5);
    int S_col = (int)(ctx.column_O * lambda_ratio + 0.5);
    resize_cuda_image(S_row, S_col);
    Real norm1 = 1.0 / sqrt(S_row * S_col);
    Real norm2 = 1.0 / sqrt(ctx.alignC_row*ctx.alignC_col);
    if(il == ctx.nlambda-1){
      crop(objectWaves[il], ctx.svdA + il*ctx.npix, ctx.row_O, ctx.column_O);
    } else {
      complexFormat* img_j = ctx.alignImgArr[il];
      crop(objectWaves[il], img_j, ctx.row_O, ctx.column_O);
      myFFTM(ctx.plansF[il], img_j, img_j);
      applyNorm(img_j, norm1);
      resize_cuda_image(ctx.alignC_row, ctx.alignC_col);
      cropinner(img_j, ctx.svdA + il*ctx.npix, S_row, S_col, norm2);
      myIFFTM(ctx.planI_common, ctx.svdA + il*ctx.npix, ctx.svdA + il*ctx.npix);
    }
  }
}

void svdCtx_regularize(SVDContext& ctx, Real thresh_factor) {
  if(!ctx.initialized) return;
  
  int nlambda = ctx.nlambda;
  int npix = ctx.npix;
  
  // Execute SVD on downsampled data
  int status = svdc_execute(ctx.svd_handle, ctx.svdA);
  if(status != SVD_SUCCESS){
    fmt::println("Complex SVD execute failed: {}", svd_get_last_error());
    return;
  }
  ctx.d_S = svdc_get_singular_values(ctx.svd_handle);
  ctx.d_U = svdc_get_U_matrix(ctx.svd_handle);
  ctx.d_VT = svdc_get_VT_matrix(ctx.svd_handle);
  
  // Print singular values as energy percentage
  Real* h_S = new Real[nlambda];
  myMemcpyD2H(h_S, ctx.d_S, nlambda*sizeof(Real));
  Real sum_sigma2 = 0;
  for(int i = 0; i < nlambda; i++) sum_sigma2 += h_S[i] * h_S[i];
  fmt::println("Singular values (energy percentage):");
  for(int i = 0; i < nlambda; i++){
    Real pct = 100.0 * h_S[i] * h_S[i] / sum_sigma2;
    fmt::println("  sigma[{}] = {:.4f}%", i, pct);
  }
  
  // Shrinkage: soft-threshold sigma vector
  Real thresh = h_S[0] * thresh_factor;
  resize_cuda_image(nlambda, 1);
  regularize(ctx.d_S, thresh);
  
  // Scale U columns by thresholded sigmas
  resize_cuda_image(nlambda, npix);
  scaleColumns(ctx.d_U, ctx.d_S);
  
  // Reconstruct in-place into svdA
  int gemm_status = svdc_reconstruct(ctx.svd_handle, ctx.d_U, ctx.d_VT, ctx.svdA, npix, nlambda, nlambda);
  if(gemm_status != 0) fmt::println("GEMM reconstruction failed");
  
  delete[] h_S;
}

void svdCtx_upsample(SVDContext& ctx, complexFormat** objectWaves) {
  int nlambda = ctx.nlambda;
  int npix = ctx.npix;
  
  WindowParams wp;
  
  for(int j = 0; j < nlambda; j++){
    Real lr = ctx.lambdas[0] / ctx.lambdas[j];
    int Sr = (int)(ctx.row_O * lr + 0.5);
    int Sc = (int)(ctx.column_O * lr + 0.5);
    Real norm1 = 1.0 / sqrt(Sr * Sc);
    Real norm2 = 1.0 / sqrt(ctx.alignC_row * ctx.alignC_col);
    
    if(j == nlambda - 1){
      resize_cuda_image(ctx.alignC_row, ctx.alignC_col);
      wp.shiftx = (ctx.row_O - ctx.alignC_row) / 2;
      wp.shifty = (ctx.column_O - ctx.alignC_col) / 2;
      wp.objrow = ctx.row_O;
      wp.objcol = ctx.column_O;
      updateWindow(objectWaves[j], wp, ctx.svdA + (size_t)j * npix);
    } else {
      complexFormat* img_j = ctx.alignImgArr[j];
      
      // Undo step 4: FFT(svdA[j]) at alignC
      resize_cuda_image(ctx.alignC_row, ctx.alignC_col);
      myFFTM(ctx.planI_common, ctx.svdA + (size_t)j * npix, ctx.svdA + (size_t)j * npix);
      applyNorm(ctx.svdA + (size_t)j * npix, norm2);
      
      // Undo step 3: expand alignC→Sr via updateWindow(isFrequency)
      resize_cuda_image(ctx.alignC_row, ctx.alignC_col);
      wp.shiftx = 0;
      wp.shifty = 0;
      wp.objrow = Sr;
      wp.objcol = Sc;
      updateWindow(img_j, wp, ctx.svdA + (size_t)j * npix, true);
      
      // Undo step 2: IFFT(img_j) at Sr×Sc (compensate backward FFT+IFFT Sr*Sc)
      resize_cuda_image(Sr, Sc);
      myIFFTM(ctx.plansF[j], img_j, img_j);
      applyNorm(img_j, norm1);
      
      // Undo step 1: updateWindow(objectWaves ← img_j) Sr→row_O
      wp.shiftx = (ctx.row_O - Sr) / 2;
      wp.shifty = (ctx.column_O - Sc) / 2;
      wp.objrow = ctx.row_O;
      wp.objcol = ctx.column_O;
      updateWindow(objectWaves[j], wp, img_j);
    }
    
    resize_cuda_image(ctx.row_O, ctx.column_O);
  }
}

void svdCtx_destroy(SVDContext& ctx) {
  if(ctx.svd_handle >= 0) svdc_destroy(ctx.svd_handle);
  myCuFree(ctx.svdA);
  if(ctx.plansF){
    for(int il = 0; il < ctx.nlambda; il++) if(ctx.plansF[il]) destroyPlan(ctx.plansF[il]);
    delete[] ctx.plansF;
  }
  if(ctx.planI_common) destroyPlan(ctx.planI_common);
  if(ctx.alignImgArr){
    for(int il = 0; il < ctx.nlambda; il++) if(ctx.alignImgArr[il]) myCuFree(ctx.alignImgArr[il]);
    delete[] ctx.alignImgArr;
  }
  ctx.initialized = false;
}
