#ifndef __SVD_CONTEXT_H__
#define __SVD_CONTEXT_H__
#include "format.hpp"

struct SVDContext {
  int nlambda, row_O, column_O;
  int alignC_row, alignC_col, npix;
  const double* lambdas;
  
  // Aligned-grid buffers and plans
  complexFormat *svdA;
  complexFormat **alignImgArr;
  void **plansF;
  void *planI_common;
  
  // SVD handle and derived device pointers
  int svd_handle;
  float* d_S;
  float2* d_U;
  float2* d_VT;
  
  bool initialized;
};

void svdCtx_init(SVDContext& ctx, int nlambda, int row_O, int column_O,
                 const double* lambdas);
void svdCtx_downsample(SVDContext& ctx, complexFormat** objectWaves);
void svdCtx_regularize(SVDContext& ctx, Real thresh_factor);
void svdCtx_upsample(SVDContext& ctx, complexFormat** objectWaves);
void svdCtx_destroy(SVDContext& ctx);

#endif