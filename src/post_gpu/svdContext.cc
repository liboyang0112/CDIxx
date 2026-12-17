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
  ctx.d_thresh = (Real*)memMngr.borrowCache(sizeof(Real));
  
  // Side info (per-tile deviations) is kept in-place in objectWaves; no separate buffer.
  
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
    if(il == ctx.nlambda-1){
      myMemcpyD2D(ctx.svdA + il*ctx.npix, objectWaves[il], (size_t)ctx.npix*sizeof(complexFormat));
    } else {
      downsample_split(objectWaves[il], ctx.svdA + il*ctx.npix, objectWaves[il], ctx.alignC_row, ctx.alignC_col);
    }
  }
}

void svdCtx_regularize(SVDContext& ctx, complexFormat** objectWaves, Real thresh_factor) {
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
  
  // Shrinkage: soft-threshold sigma vector; threshold computed on device (no D2H sync)
  setThreshFromSigma(ctx.d_S, thresh_factor, ctx.d_thresh);
  resize_cuda_image(nlambda, 1);
  regularizePtr(ctx.d_S, ctx.d_thresh);
  
  // Scale U columns by thresholded sigmas
  resize_cuda_image(nlambda, npix);
  scaleColumns(ctx.d_U, ctx.d_S);
  
  // Reconstruct in-place into svdA
  int gemm_status = svdc_reconstruct(ctx.svd_handle, ctx.d_U, ctx.d_VT, ctx.svdA, npix, nlambda, nlambda);
  if(gemm_status != 0) fmt::println("GEMM reconstruction failed");
  
  // Shrink side info (sub-tile deviations, in-place in objectWaves) with the same threshold
  for(int il = 0; il < nlambda; il++){
    if(il == nlambda-1) continue;  // longest lambda has no side info
    int S_row = (int)(ctx.row_O * ctx.lambdas[0] / ctx.lambdas[il] + 0.5);
    int S_col = (int)(ctx.column_O * ctx.lambdas[0] / ctx.lambdas[il] + 0.5);
    resize_cuda_image(S_row, S_col);
    regularizePtr(objectWaves[il], ctx.d_thresh);
  }
}

void svdCtx_upsample(SVDContext& ctx, complexFormat** objectWaves) {
  int nlambda = ctx.nlambda;
  int npix = ctx.npix;
  
  for(int j = 0; j < nlambda; j++){
    Real lr = ctx.lambdas[0] / ctx.lambdas[j];
    int Sr = (int)(ctx.row_O * lr + 0.5);
    int Sc = (int)(ctx.column_O * lr + 0.5);
    
    if(j == nlambda - 1){
      // lambda-max: svdA row already alignC x alignC = objectWaves[j]; plain copy back
      myMemcpyD2D(objectWaves[j], ctx.svdA + (size_t)j * npix, (size_t)npix * sizeof(complexFormat));
    } else {
      // Undo downsample: merge regularized tile means (svdA) with in-place side info (objectWaves[j]) back to Sr×Sc
      resize_cuda_image(ctx.alignC_row, ctx.alignC_col);
      upsample(ctx.svdA + (size_t)j * npix, objectWaves[j], Sr, Sc);
    }
    
    resize_cuda_image(Sr, Sc);
  }
}

void svdCtx_destroy(SVDContext& ctx) {
  if(ctx.svd_handle >= 0) svdc_destroy(ctx.svd_handle);
  myCuFree(ctx.svdA);
  myCuFree(ctx.d_thresh);
  ctx.initialized = false;
}
