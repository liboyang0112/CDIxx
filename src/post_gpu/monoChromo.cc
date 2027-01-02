#include "fmt/core.h"
#include "fmt/os.h"
#include "orthFitter.hpp"
#include "cudaConfig.hpp"
#include "cub_wrap.hpp"
#include "cuPlotter.hpp"
#include "tvFilter.hpp"
#include <math.h>
#include <string.h>
#include "monoChromo.hpp"

using namespace std;

Real innerProd(complexFormat* a, complexFormat* b, Real* param){
  size_t nsz = memMngr.getSize(a)/sizeof(complexFormat);
  myCuDMalloc(Real, tmp, nsz);
  multiplyReal(tmp,a, b);
  applyMask(tmp, (Real*)param);
  Real sum = findSum(tmp);
  myCuFree(tmp);
  return sum;
}

void applyC(Real* input, Real* output){
  myMemcpyD2D(output, input, memMngr.getSize(input));
  //forcePositive( output);
}

void monoChromo::solveMWL(complexFormat* d_input, complexFormat* d_output, int noiseLevel, bool restart, int nIter, bool updateX, bool updateA)
{
  bool writeResidual = 1;
  int monoidx = 0;
  for(int i = 0; i < nlambda; i++){
    if(row == rows[i]) {
      monoidx = i;
      break;
    }
  }
  int d = row/2-20;
  rect spt;
  spt.starty = spt.startx = d;
  spt.endx = spt.endy = row-d-1;
  rect *cuda_spt;
  myCuMalloc(rect, cuda_spt, 1);
  myMemcpyH2D(cuda_spt, &spt, sizeof(spt));
  Real *sptimg = 0;
  if(updateA){
    myCuMalloc(Real, sptimg, row*column);
    createMaskBar(sptimg, cuda_spt, 0);
    applyMaskBar(sptimg, d_input, 0.99);
    plt.plotData(sptimg, MOD, 0, 1, "innerprodspt", 0, 0, 0, 0);
  }
  if(nlambda<0) fmt::println("nlambda not initialized: {}",nlambda);
  size_t sz = row*column;
  myCuDMalloc(complexFormat, fftb, sz);
  init_fft(row,column);
  resize_cuda_image(row, column);
  bool doFISTA = false;//0.1;
  if(restart) {
    //myMemcpyD2D(d_output, d_input, sz);
    //zeroEdge( d_output, 150);
    clearCuMem(d_output,  sz*sizeof(complexFormat));
  }
  myCuDMalloc(complexFormat, deltab, sz);
  complexFormat *momentum = 0;
  if(doFISTA) {
  myCuMallocClean(complexFormat, momentum, sz);
  }
  complexFormat *padded = padding_cache;
  myCuDMalloc(complexFormat, patternstep, sz);
  myCuDMalloc(Real, multiplied, sz);
  Real *momentum_a = 0;
  float step_a = 0;
  fmt::ostream* fresidual;
  if(writeResidual) fresidual = new fmt::ostream(fmt::output_file("residual.txt"));
  if(updateA){
    getMod2(multiplied, d_input);
    Real mod2ref = findSum(multiplied);
    fmt::println("normalization: {:f}",mod2ref);
    step_a = 1./(mod2ref*nlambda);
    if(step_a<=0 || step_a!=step_a) abort();
    myMallocClean(Real, momentum_a, nlambda);
  }
  complexFormat *fbi = 0;
  bool fbi_owned = false;
  if(!updateX) {
    myIFFT(d_output, fftb);
    cudaConvertFO(fftb);
  }
  int nmem = nlambda/8;
  if(updateA) {
    myMalloc(complexFormat*, gs, nmem+1);
    for(int j = 0; j < nmem+1; j++){
      myCuMalloc(complexFormat, gs[j], sz);
    }
  }else { myCuMalloc(complexFormat, fbi, sz); fbi_owned = true; }
  // Real tk = 1;
  Real tk = 0.5+sqrt(1.25);
  Real tkp1;
  bool calcDeltab = 0;
  myDMalloc(double, matrix, nlambda*nlambda);
  myDMalloc(double, right, nlambda);
  for(int i = 0; i < nIter; i++){
    if(updateX||i==0||!gs) {
      myIFFT(d_output, fftb);
    }
    if(gs && monoidx < nmem)
      myMemcpyD2D(gs[monoidx], d_output, sz*sizeof(complexFormat));
    if(updateX){
      myMemcpyD2D(deltab, d_input, sz*sizeof(complexFormat));
      add(deltab, d_output, -spectra[monoidx]);
    }
    for(int j = 0; j < nlambda; j++){
      if(j != monoidx){
        if(!updateA && spectra[j]<=0) continue;
        size_t N = rows[j]*cols[j];
        if(gs){
          if(j <= nmem) fbi = gs[j];
        }
        if(!gs || updateX || i==0){
          resize_cuda_image(rows[j], cols[j]);
          if(rows[j] > row) padinner(fftb, padded, row, column, 1./N);
          else cropinner(fftb, padded, row, column, 1./N);
          myFFTM( locplan[j], padded, padded);
          resize_cuda_image(row, column);
          if(rows[j] > row) crop(padded, fbi, rows[j], cols[j]);
          else pad(padded, fbi, rows[j], cols[j]);
        }
      }
      if(gs){
        if(j==monoidx) fbi = d_output;
        for(int i = 0; i < min(j+1,nmem); i++){
          matrix[i+j*nlambda] = innerProd(fbi, gs[i], sptimg);
        }
        right[j] = innerProd(fbi, d_input, sptimg);
      }
      if(updateX) add(deltab, fbi, -spectra[j]);
    }
    if(gs){
      int nblk = (nlambda-1)/nmem+1;
      for(int iblk = 1; iblk < nblk; iblk++){
        if(monoidx >= iblk*nmem && monoidx < iblk*nmem+nmem)
          myMemcpyD2D(gs[monoidx-iblk*nmem], d_output, sz*sizeof(complexFormat));
        for(int j = iblk*nmem; j < nlambda; j++){
          if(j <= iblk*nmem+nmem) fbi = gs[j-iblk*nmem];
          if(j != monoidx){
            size_t N = rows[j]*cols[j];
            resize_cuda_image(rows[j], cols[j]);
            if(rows[j] > row) padinner(fftb, padded, row, column, 1./N);
            else cropinner(fftb, padded, row, column, 1./N);
            myFFTM( locplan[j], padded, padded);
            resize_cuda_image(row, column);
            if(rows[j] > row) crop(padded, fbi, rows[j], cols[j]);
            else pad(padded, fbi, rows[j], cols[j]);
          }
          int nprod = iblk == nblk-1? j-iblk*nmem:nmem-1;
          for(int i = 0; i <= nprod; i++){
            matrix[i+iblk*nmem+j*nlambda] = innerProd(j == monoidx? d_output:fbi, gs[i],sptimg);
          }
        }
      }
      for(int i = 0; i < nlambda; i++){
        for(int j = i+1; j < nlambda; j++){
          matrix[j+i*nlambda] = matrix[i+j*nlambda];
        }
      }
    }
    if(writeResidual) {
      resize_cuda_image(row, column);
      getMod2(multiplied, deltab);
      fresidual->print("{} {}\n", i, findSum(multiplied));
    }
    if(calcDeltab) break;
    if(updateA){
      Fit_fast_matrix(spectra, nlambda, matrix, right);
      //spectra[nlambda-2] = spectra[nlambda-1] = 0;
      //for(int il = 0; il < nlambda-2; il++){
      //  spectra[il] *= 1.1;
      //}
      fmt::println("Fit spectrum done. {:f}", spectra[0]);
      if(!updateX) {
        i = nIter-2;
        updateA = 0;
        updateX = 1;
        calcDeltab = 1;
        continue;
      }
    }
    if(updateX){
      //overExposureZeroGrad( deltab, d_input, noiseLevel);
      if(noiseLevel){
        getReal( (Real*)fbi,deltab);
        FISTA((Real*)fbi, (Real*)fbi, 1e-5*sqrt(noiseLevel), 20, &applyC);
        extendToComplex( (Real*)fbi, deltab);
      }
      clearCuMem(patternstep,  sz*sizeof(complexFormat));
      add( patternstep, deltab, spectra[monoidx]);
      for(int j = 1; j < nlambda; j++){
        if(j == monoidx) continue;
        if(spectra[j]<=0) continue;
        resize_cuda_image(rows[j], cols[j]);
        if(rows[j] > row) pad(deltab, padded, row, column);
        else crop(deltab, padded, row, column);
        myIFFTM(locplan[j], padded, padded);
        resize_cuda_image(row, column);
        if(rows[j] > row) cropinner(padded, fbi, rows[j], cols[j], 1./(row*column));
        else padinner(padded, fbi, rows[j], cols[j], 1./(row*column));
        myFFT(fbi, fbi);
        add(patternstep, fbi, spectra[j]);
      }
      if(doFISTA){
        add(d_output, patternstep, 2);
        if(noiseLevel){
          getReal( (Real*)fbi,d_output);
          FISTA((Real*)fbi, (Real*)fbi, 1e-7*sqrt(noiseLevel), 1, &applyC);
          extendToComplex( (Real*)fbi, d_output);
        }
        forcePositive(d_output);
        tkp1 = 0.5+sqrt(0.25+tk*tk);
        add(momentum, d_output, momentum, -1);
        add(momentum, d_output, momentum, (tk-1)/tkp1);
        complexFormat* tmp = d_output; d_output = momentum; momentum = tmp;
        tk = tkp1;
      }else{
        add( d_output, patternstep, 1.4);
      }
      forcePositive(d_output);
      /* //FISTA update, not quite effective
         add( patternstep, d_output, 1);
         getReal( (Real*)fbi,patternstep);
         FISTA((Real*)fbi, (Real*)patternstep, 1e-6, 70, &applyC);
         extendToComplex( (Real*)patternstep, fbi);
         Real tmp = 0.5+sqrt(0.25+tk*tk);
         Real fact1 = (tk-1)/tmp;
         tk = tmp;
         applyNorm( d_output, -fact1);
         add( d_output, fbi, 1+fact1);
         */
    }
    //myFFT(d_output, d_output);
    //cudaConvertFO(d_output);
    //zeroEdge( d_output, 30);
    //cudaConvertFO(d_output);
    //applyNorm(d_output, 1./(row*column));
    //myIFFT(d_output, d_output);
  }
  if(writeResidual) {
    plt.plotData(deltab, REAL, 0, 1, "residual_pulseGen", 1, 0, 1, 0);
    add(deltab,d_input, -1);
    fresidual->close();
    delete fresidual;
  }
  myFree(momentum_a);
  myFree(matrix);
  myFree(right);
  myCuFree(patternstep);
  myCuFree(multiplied);
  myCuFree(momentum);
  if(fbi_owned) myCuFree(fbi);
  myCuFree(fftb);
  myCuFree(deltab);
  myCuFree(cuda_spt);
  myCuFree(sptimg);
  if(gs){
    for(int j = 0; j < nmem+1; j++) myCuFree(gs[j]);
    myFree(gs);
    gs = 0;
  }
}
void monoChromo_constRatio::solveMWL(complexFormat* d_input, complexFormat* d_output, int noiseLevel, bool restart, int nIter, bool updateX, bool updateA, bool online)
{
  bool writeResidual = 1;
  int d = row/2-20;
  rect spt;
  spt.starty = spt.startx = d;
  spt.endx = spt.endy = row-d-1;
  rect *cuda_spt;
  myCuMalloc(rect, cuda_spt, 1);
  myMemcpyH2D(cuda_spt, &spt, sizeof(spt));
  Real *sptimg = 0;
  if(updateA){
    myCuMalloc(Real, sptimg, row*column);
    createMaskBar(sptimg, cuda_spt, 0);
    applyMaskBar(sptimg, d_input, 0.99);
    plt.plotData(sptimg, MOD, 0, 1, "innerprodspt", 0, 0, 0, 0);
  }
  size_t sz = row*column*sizeof(complexFormat);
  size_t nsz = sz/sizeof(complexFormat);
  init_fft(row,column);
  resize_cuda_image(row, column);
  bool doFISTA = true;//0.1;
  if(!restart)
    clearCuMem(d_output,  sz);
  myCuDMalloc(complexFormat, deltab, nsz);
  complexFormat *momentum = 0;
  if(doFISTA) {
    myCuMallocClean(complexFormat, momentum, nsz);
  }
  myCuDMalloc(complexFormat, patternstep, nsz);
  myCuDMalloc(Real, multiplied, nsz);
  Real *momentum_a = 0;
  float step_a = 0;
  fmt::ostream* fresidual;
  if(writeResidual) fresidual = new fmt::ostream(fmt::output_file("residual.txt"));
  if(updateA){
    getMod2(multiplied, d_input);
    Real mod2ref = findSum(multiplied);
    fmt::println("normalization: {:f}",mod2ref);
    step_a = 1./(mod2ref*nlambda);
    if(step_a<=0 || step_a!=step_a) abort();
    myMallocClean(Real, momentum_a, nlambda);
  }
  complexFormat *fbi;
  complexFormat *fbj;
  bool fbi_owned = false;

  int nmem = 0;
  if(updateA) {
    myMalloc(complexFormat*, gs, nlambda);
    for(int j = 0; j < nlambda; j++){
      myCuMalloc(complexFormat, gs[j], row*column);
      nmem++;
      if(getGPUFreeMem()<1000) break;
    }
  }else {
    myCuMalloc(complexFormat, fbi, nsz);
    fbj = fbi;
    fbi_owned = true;
  }
  // Real tk = 1;
  bool calcDeltab = 0;
  myDMallocClean(double, matrix, nlambda*nlambda);
  myDMalloc(double, right, nlambda);

  int vidhandle_probe = plt.initVideo("recon_mono.mp4",24,1,online);
  plt.toVideo = -1;
  Real tk = 0.5+sqrt(1.25);
  Real tkp1;
  for(int iter = 0; iter < nIter; iter++){
    if(updateX){
      add(deltab, d_input, d_output, -spectra[0]);
    }
    if(updateA){
      matrix[0] = innerProd(d_output, d_output, sptimg);
      right[0] = innerProd(d_input, d_output, sptimg);
    }
    initptr();
    for(int j = 1; j < nlambda; j++){
      if(gs && j <= nmem) {
        fbi = j>1?gs[j-2]:d_output;
        fbj = gs[j-1];
      }else fbi = fbj;
      nextPattern(fbi, fbj, d_output);
      if(updateA){
        for(int i = 1; i < min(j+1,nmem); i++){
          matrix[i+j*nlambda] = innerProd(fbj, gs[i-1], sptimg);
        }
        matrix[j*nlambda] = innerProd(fbj, d_output, sptimg);
        right[j] = innerProd(fbj, d_input, sptimg);
      }
      if(updateX) add(deltab, fbj, -spectra[j]);
    }
    if(writeResidual) {
      getMod2(multiplied, deltab);
      fresidual->print("{} {}\n", iter, findSum(multiplied));
    }
    if(calcDeltab) break;
    if(gs){
      int nblk = (nlambda-2)/(nmem-1)+1;
      for(int iblk = 1; iblk < nblk; iblk++){
        int offset = 1+iblk*(nmem-1);
        patternptr = (offset-1<=nmiddle)?nmiddle+1-offset:(offset-1);
        nextPattern(gs[nmem-2], gs[0], d_output);
        matrix[offset*(1+nlambda)] = innerProd(gs[0], gs[0],sptimg);
        for(int j = 1+offset; j < nlambda; j++){
          int subidx = j - offset;
          if(subidx < nmem) {
            fbi = gs[subidx-1];
            fbj = gs[subidx];
          }else fbi = fbj;
          nextPattern(fbi, fbj, d_output);
          int nprod = min(subidx+1,nmem);
          for(int i = 0; i < nprod; i++){
            matrix[i+offset+j*nlambda] = innerProd(fbj, gs[i],sptimg);
          }
        }
      }
      for(int i = 0; i < nlambda; i++){
        for(int j = i+1; j < nlambda; j++){
          matrix[j+i*nlambda] = matrix[i+j*nlambda];
        }
      }
      fmt::ostream matfile = fmt::output_file("matrix.txt");
      for(int j = 0; j < nlambda; j++){
        for(int i = 0; i < nlambda; i++)
          matfile.print("{} ", matrix[i+j*nlambda]);
        matfile.print("\n");
      }
      matfile.close();
      Fit_fast_matrix(spectra, nlambda, matrix, right);
      resize_cuda_image(row, column);
      //spectra[nlambda-2] = spectra[nlambda-1] = 0;
      //for(int il = 0; il < nlambda-2; il++){
      //  spectra[il] *= 1.1;
      //}
      fmt::println("Fit spectrum done. {:f}", spectra[0]);
      if(!updateX) {
        iter = nIter-2;
        updateA = 0;
        updateX = 1;
        calcDeltab = 1;
        continue;
      }
    }
    if(updateX){
      //overExposureZeroGrad( deltab, d_input, noiseLevel);
      if(noiseLevel){
        getReal( (Real*)fbi,deltab);
        FISTA((Real*)fbi, (Real*)fbi, 1e-5*sqrt(noiseLevel), 20, &applyC);
        extendToComplex( (Real*)fbi, deltab);
      }
      clearCuMem(patternstep,  sz);
      add( patternstep, deltab, spectra[0]);
      initptr();
      for(int j = 1; j < nlambda; j++){
        nextPattern(fbi, fbi, deltab, 1);
        add(patternstep, fbi, spectra[j]);
      }
      if(doFISTA){
        add(d_output, patternstep,2);
        if(noiseLevel){
          getReal( (Real*)fbi,d_output);
          FISTA((Real*)fbi, (Real*)fbi, 1e-7*sqrt(noiseLevel), 1, &applyC);
          extendToComplex( (Real*)fbi, d_output);
        }
        forcePositive(d_output);
        tkp1 = 0.5+sqrt(0.25+tk*tk);
        add(momentum, d_output, momentum, -1);
        add(momentum, d_output, momentum, (tk-1)/tkp1);
        complexFormat* tmp = d_output; d_output = momentum; momentum = tmp;
        tk = tkp1;
      }else{
        add( d_output, patternstep, 1.4);
        forcePositive(d_output);
      }
      //plt.toVideo = vidhandle_probe;
      //plt.plotComplexColor(d_output, 0, 1, ("recon_mono"+to_string(iter)).c_str(), 1);
      plt.toVideo = vidhandle_probe;
      plt.plotData(d_output, MOD, 0, 1, ("recon_mono"+to_string(iter)).c_str(), 1, 0, 1, 0);
      plt.toVideo = -1;
    }
  }
  plt.saveVideo(vidhandle_probe);
  //myFFT(d_output, d_output);
  //cudaConvertFO(d_output);
  //zeroEdge( d_output, 30);
  //cudaConvertFO(d_output);
  //applyNorm(d_output, 1./(row*column));
  //myIFFT(d_output, d_output);
  if(writeResidual) {
    plt.plotData(deltab, REAL, 0, 1, "residual_pulseGen", 1, 0, 1, 0);
    add(deltab,d_input, -1);
    fresidual->close();
    delete fresidual;
  }
  myFree(momentum_a);
  myFree(matrix);
  myFree(right);
  myCuFree(patternstep);
  myCuFree(multiplied);
  myCuFree(momentum);
  if(fbi_owned) myCuFree(fbi);
  myCuFree(deltab);
  myCuFree(cuda_spt);
  myCuFree(sptimg);
  if(gs){
    for(int j = 0; j < nmem; j++) myCuFree(gs[j]);
    myFree(gs);
    gs = 0;
  }
}
