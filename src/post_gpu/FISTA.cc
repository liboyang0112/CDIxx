#include "tvFilter.hpp"
#include "cudaConfig.hpp"
#include <math.h>

void FISTA(Real* b, Real* output, Real lambda, int niter, void (applyC)(Real*, Real*)){
  size_t sz = memMngr.getSize(b);
  size_t nsz = sz/sizeof(Real);
  myCuDMallocClean(Real, pij, nsz);
  myCuDMallocClean(Real, qij, nsz);
  myCuDMalloc(Real, lpq, nsz);
  myCuDMalloc(Real, pijprev, nsz);
  myCuDMalloc(Real, qijprev, nsz);
  bool replaceout = 0;
  if(output == b) {
    replaceout = 1;
    myCuMalloc(Real, output, nsz);
  }
  if(applyC) applyC(b, output);
  else myMemcpyD2D(output, b, sz);
  Real tk = 0.5+sqrt(1.25);
  Real tkp1, fact1;
  Real* tmp;
  for(int iter = 0; iter < niter ; iter++){
    tkp1 = 0.5+sqrt(0.25+tk*tk);
    fact1 = (tk-1)/tkp1;
    tk = tkp1;
    tmp = pij;
    pij = pijprev;
    pijprev = tmp;
    tmp = qij;
    qij = qijprev;
    qijprev = tmp;
    applyNorm( output, 0.125/lambda);
    partialx( output, pij);
    partialy( output, qij);
    add( pij, pijprev, 1);
    add( qij, qijprev, 1);
    diffMax( pij, qij);
    add( pij, pijprev, 1+fact1, -fact1);
    add( qij, qijprev, 1+fact1, -fact1);
    calcLpq( lpq, pij, qij);
    add( output, b, lpq, -lambda);
    if(applyC) applyC(output, output);
  }
  myCuFree(pij);
  myCuFree(qij);
  myCuFree(lpq);
  myCuFree(pijprev);
  myCuFree(qijprev);
  if(replaceout){
    myMemcpyD2D(b, output, sz);
    myCuFree(output);
  }
};

void FISTA(complexFormat* b, complexFormat* output, Real lambda, int niter, void (applyC)(complexFormat*, complexFormat*)){
  size_t sz = memMngr.getSize(b);
  size_t nsz = sz/sizeof(complexFormat);
  myCuDMallocClean(complexFormat, pij, nsz);
  myCuDMallocClean(complexFormat, qij, nsz);
  myCuDMalloc(complexFormat, lpq, nsz);
  myCuDMalloc(complexFormat, pijprev, nsz);
  myCuDMalloc(complexFormat, qijprev, nsz);
  bool replaceout = 0;
  if(output == b) {
    replaceout = 1;
    myCuMalloc(complexFormat, output, nsz);
  }
  if(applyC) applyC(b, output);
  else myMemcpyD2D(output, b, sz);
  Real tk = 0.5+sqrt(1.25);
  Real tkp1, fact1;
  complexFormat* tmp;
  for(int iter = 0; iter < niter ; iter++){
    tmp = pij;
    pij = pijprev;
    pijprev = tmp;
    tmp = qij;
    qij = qijprev;
    qijprev = tmp;
    applyNorm( output, 0.125/lambda);
    partialx( output, pij);
    partialy( output, qij);
    add( pij, pijprev, 1);
    add( qij, qijprev, 1);
    diffMax( pij, qij);
    tkp1 = 0.5+sqrt(0.25+tk*tk);
    fact1 = (tk-1)/tkp1;
    tk = tkp1;
    applyNorm( pij, 1+fact1);
    applyNorm( qij, 1+fact1);
    add( pij, pijprev, -fact1);
    add( qij, qijprev, -fact1);
    calcLpq( lpq, pij, qij);
    add( output, b, lpq, -lambda);
    if(applyC) applyC(output, output);
  }
  myCuFree(pij);
  myCuFree(qij);
  myCuFree(lpq);
  myCuFree(pijprev);
  myCuFree(qijprev);
  if(replaceout){
    myMemcpyD2D(b, output, sz);
    myCuFree(output);
  }
};

void FISTA_step(complexFormat* b, complexFormat* output, Real lambda, void (applyC)(complexFormat*, complexFormat*), size_t sz){
  if(sz == 0) sz = memMngr.getSize(b);
  size_t nsz = sz/sizeof(complexFormat);
  myCuDMalloc(complexFormat, lpq, nsz);
  myCuDMalloc(complexFormat, pij, nsz);
  myCuDMalloc(complexFormat, qij, nsz);
  bool replaceout = 0;
  if(output == b) {
    replaceout = 1;
    myCuMalloc(complexFormat, output, nsz);
  }
  if(applyC) {
    applyC(b, output);
    applyNorm( output, 0.125/lambda);
  }
  else linearConst(output, b, 0.125/lambda, 0);
  partialx( output, pij);
  partialy( output, qij);
  diffMax( pij, qij);
  calcLpq( lpq, pij, qij);
  if(replaceout){
    add( b, lpq, -lambda);
    if(applyC) applyC(b, b);
    myCuFree(output);
  }else{
    add( output, b, lpq, -lambda);
    if(applyC) applyC(output, output);
  }
  myCuFree(pij);
  myCuFree(qij);
  myCuFree(lpq);
};
void FISTA_1D_step(complexFormat* b, complexFormat* output, Real lambda, size_t sz){
  if(sz == 0) sz = memMngr.getSize(b);
  size_t nsz = sz/sizeof(complexFormat);
  myCuDMalloc(complexFormat, lpq, nsz);
  myCuDMalloc(complexFormat, pij, nsz);
  bool replaceout = 0;
  if(output == b) {
    replaceout = 1;
    myCuMalloc(complexFormat, output, nsz);
  }
  linearConst(output, b, 0.125/lambda, 0);
  partialx(output, pij);
  diffMax1D(pij);
  calcLpq1D(lpq, pij);
  add(output, b, lpq, -lambda);
  myCuFree(pij);
  myCuFree(lpq);
  if(replaceout){
    myMemcpyD2D(b, output, sz);
    myCuFree(output);
  }
};
void L2_step(complexFormat* b, complexFormat* output, Real lambda, void (applyC)(complexFormat*, complexFormat*), size_t sz){
  if(sz==0) sz = memMngr.getSize(b);
  size_t nsz = sz/sizeof(complexFormat);
  myCuDMalloc(complexFormat, lpq, nsz);
  myCuDMalloc(complexFormat, pij, nsz);
  myCuDMalloc(complexFormat, qij, nsz);
  bool replaceout = 0;
  if(output == b) {
    replaceout = 1;
    myCuMalloc(complexFormat, output, nsz);
  }
  if(applyC) applyC(b, output);
  else myMemcpyD2D(output, b, sz);
  partialx( output, pij);
  partialy( output, qij);
  calcLpq( lpq, pij, qij);
  add( output, b, lpq, -lambda);
  if(applyC) applyC(output, output);
  myCuFree(pij);
  myCuFree(qij);
  myCuFree(lpq);
  if(replaceout){
    myMemcpyD2D(b, output, sz);
    myCuFree(output);
  }
};
