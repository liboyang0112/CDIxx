// process_cdi preprocessing — moved out of util/processimg.cpp; runs in-process from server.cpp.
// Replicates the former html/runStacker.sh: cd into the dataset dir, run the stacker, then move the
// plot images into the output subdir. args = [DS_DIR, BKG, PATTERN, NMERGE, OUTPUT_DIR, SYMMETRIC, SHIFTX, SHIFTY].
#include <complex>
#include <filesystem>
#include <stdio.h>
#include <string>
#include <vector>
#include "fmt/core.h"
#include "imgio.hpp"
#include "cudaConfig.hpp"
#include "cuPlotter.hpp"
#include "cub_wrap.hpp"
#include "misc.hpp"
#include "processJob.hpp"

namespace fs = std::filesystem;

int runProcessCdi(const std::vector<std::string>& args){
  if(args.size() < 8){
    fmt::println(stderr, "process_cdi needs 8 args: DS_DIR BKG PATTERN NMERGE OUTPUT_DIR SYMMETRIC SHIFTX SHIFTY");
    return 1;
  }
  // runStacker.sh: cd "$DS_DIR" so BKG/PATTERN/OUTPUT_DIR resolve inside the dataset directory
  std::error_code cdEc;
  fs::current_path(args[0], cdEc);
  if(cdEc){ fmt::println(stderr, "process_cdi: cannot enter {}: {}", args[0], cdEc.message()); return 1; }

  int nmerge = atoi(args[3].c_str());
  int row, col, row1, col1;
  Real* d_bkg = readImage(args[1].c_str(), row, col);
  size_t sz = row*col*sizeof(Real);
  Real* d_sig = readImage(args[2].c_str(), row1, col1);
  sz = row1*col1*sizeof(Real);
  init_cuda_image(rcolor, 1);
  if(row!=row1){
    if(row > row1){
      myCuDMalloc(Real, tmp, row1*col1);
      resize_cuda_image(row1, col1);
      crop(d_bkg, tmp, row, col);
      myCuFree(d_bkg);
      d_bkg = tmp;
      row = row1;
      col = col1;
    }else{
      myCuDMalloc(Real, tmp, row*col);
      resize_cuda_image(row, col);
      crop(d_sig, tmp, row1, col1);
      myCuFree(d_sig);
      d_sig = tmp;
    }
  }else{
      resize_cuda_image(row, col);
  }

  add(d_sig, d_bkg, -1);
  plt.init(row, col);
  myCuDMalloc(Real, d_bit, sz);
  myMemcpyD2D(d_bit, d_sig, sz);
  applyThreshold(d_bit, d_sig, findMax(d_bit)/2);
  plt.plotData(d_bit, MOD, 0, 1, "bit", 1, 0, 0, 0);
  complexFormat mid = findMiddle(d_bit, row*col);
  Real midx = mid.x*row;
  Real midy = mid.y*col;
  myCuFree(d_bit);
  if(args.size() >= 8){
    midx += std::stof(args[7]);
    midy -= std::stof(args[6]);
  }else{
    midx = midy = 0;
  }

  int step = nmerge*4;
  int outrow = (row-int(std::abs(midx))*2)/step*step;
  int outcol = (col-int(std::abs(midy))*2)/step*step;
  outrow = outcol = std::min(outrow,outcol);
  resize_cuda_image(outrow, outcol);
  myCuDMalloc(Real, tmp, outrow*outcol);
  fmt::println("mid= {:f},{:f}",midx,midy);
  Real shiftx = int(midx)-midx;
  Real shifty = int(midy)-midy;
  fmt::println("shift = {:f},{:f}",shiftx, shifty);
  crop(d_sig, tmp, row, col,midx/row,midy/col);
  myCuDMalloc(complexFormat, tmp1, outrow*outcol);
  extendToComplex(tmp, tmp1);
  init_fft(outrow,outcol);
  if(args[5][0]=='1') shiftMiddle(tmp1);
  else shiftWave(tmp1, shiftx, shifty);
  getReal(tmp, tmp1);
  int finsize = outrow/nmerge;
  resize_cuda_image(finsize,finsize);
  mergePixel(d_sig, tmp, outcol, nmerge);
  plt.init(finsize, finsize);
  myCuDMalloc(complexFormat, xc, finsize*finsize);
  extendToComplex(d_sig,xc);
  init_fft(finsize,finsize);
  myFFT(xc, xc);
  plt.plotData(d_sig, MOD, 0, 1, "logimagemerged", 1, 0, 1, 0);
  plt.plotData(xc, MOD2, 1, 1./finsize, "autocorrelation", 1, 0, 1, 0);
  plt.saveFloat(d_sig, args[4].c_str());

  // runStacker.sh post-step: mkdir OUTPUT_DIR and move the plot images written into the cwd there
  std::error_code mkEc;
  fs::create_directories(args[4], mkEc);
  for(const char* f : {"bit.png", "logimagemerged.jpg", "autocorrelation.jpg"}){
    std::error_code mvEc;
    fs::rename(f, fs::path(args[4]) / f, mvEc); // ignore: a plot may be absent
  }
  return 0;
}