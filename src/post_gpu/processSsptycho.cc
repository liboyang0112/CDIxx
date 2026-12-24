// process_ssptycho preprocessing — moved out of util/process_ssptycho.cpp; runs in-process from server.cpp.
// Replicates the former html/runProcessSSPtycho.sh: derive parent/dataset names, cd to the parent,
// process pattern (computes alignment) then gratings (reuses it), then move bit.png/bit.jpg to output.
// args = [DS_DIR, BKG, PATTERN, GRATINGS, NMERGE, OUTPUT_DIR, SHIFTX, SHIFTY].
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

// Alignment parameters computed from the pattern image and reused for the gratings image.
struct AlignParams { Real midx, midy; Real shiftx, shifty; int outrow, finsize; };

static void process_pair(Real* d_bkg, Real* d_sig, int row, int col, const char* output_path, int nmerge,
    float user_shift_y, float user_shift_x, bool use_fixed_params, AlignParams& params) {
  resize_cuda_image(row, col);
  add(d_sig, d_bkg, -1);  // sig = sig - bkg

  Real midx, midy, shiftx, shifty;
  int outrow, finsize;

  if (!use_fixed_params) {
    // === Center detection on center 1/3 x 1/3 region only ===
    int srow = row / 3;
    int scol = col / 3;

    myCuDMalloc(Real, d_center, (size_t)srow * scol);
    myCuDMalloc(Real, d_bit, (size_t)srow * scol);
    resize_cuda_image(srow, scol);
    crop(d_sig, d_center, row, col);  // extract center 1/3 x 1/3

    Real max = findMax(d_center);
    applyThreshold(d_bit, d_center, max / 2);
    fmt::println("max = {:f} (center {}x{})", max, srow, scol);
    plt.init(srow, scol);
    plt.plotData(d_bit, MOD, 0, 1, "bit", 1, 0, 1, 0);

    complexFormat mid = findMiddle(d_bit, srow * scol);
    midx = mid.x * srow;
    midy = mid.y * scol;
    myCuFree(d_bit);
    myCuFree(d_center);
    resize_cuda_image(row, col);

    if (user_shift_x != 0 || user_shift_y != 0) { midx += user_shift_x; midy -= user_shift_y; }

    shiftx = int(midx) - midx;
    shifty = int(midy) - midy;
    fmt::println("mid= {:f},{:f}", midx, midy);
    fmt::println("shift = {:f},{:f}", shiftx, shifty);

    int step = nmerge * 4;
    outrow = (row - int(std::abs(midx)) * 2) / step * step;
    int outcol = (col - int(std::abs(midy)) * 2) / step * step;
    outrow = std::min(outrow, outcol);
    finsize = outrow / nmerge;

    params.midx = midx; params.midy = midy; params.shiftx = shiftx; params.shifty = shifty;
    params.outrow = outrow; params.finsize = finsize;
  } else {
    midx = params.midx; midy = params.midy; shiftx = params.shiftx; shifty = params.shifty;
    outrow = params.outrow; finsize = params.finsize;
  }

  // === Shared processing path ===
  myCuDMalloc(Real, tmp, outrow * outrow);
  myCuDMalloc(complexFormat, tmp1, outrow * outrow);

  resize_cuda_image(outrow, outrow);
  crop(d_sig, tmp, row, col, midx/row, midy/col);
  extendToComplex(tmp, tmp1);
  getReal(tmp, tmp1);
  myCuFree(tmp1);

  resize_cuda_image(finsize, finsize);
  mergePixel(d_sig, tmp, outrow, nmerge);
  myCuFree(tmp);
  transpose(d_sig, d_sig);

  plt.init(finsize, finsize);
  myCuDMalloc(complexFormat, xc, finsize * finsize);
  extendToComplex(d_sig, xc);
  init_fft(finsize, finsize);
  myFFT(xc, xc);

  plt.plotData(d_sig, MOD, 0, 1, (std::string(output_path) + "_logimage").c_str(), 1, 0, 1, 0);
  plt.plotData(xc, MOD2, 1, 1./finsize, (std::string(output_path) + "_autocorrelation").c_str(), 1, 0, 1, 0);
  plt.saveFloat(d_sig, output_path);
  fmt::println("Saved: {}", output_path);
  myCuFree(xc);
}

int runProcessSsptycho(const std::vector<std::string>& args){
  if(args.size() < 8){
    fmt::println(stderr, "process_ssptycho needs 8 args: DS_DIR BKG PATTERN GRATINGS NMERGE OUTPUT_DIR SHIFTX SHIFTY");
    return 1;
  }
  // runProcessSSPtycho.sh: derive the parent dir + dataset name from the dataset path
  fs::path dsPath(args[0]);
  fs::path parentDir = dsPath.parent_path();
  std::string dsName = dsPath.filename().string();
  std::string outputDir = args[5];

  std::error_code mkEc;
  fs::create_directories(parentDir / outputDir, mkEc);
  std::error_code cdEc;
  fs::current_path(parentDir, cdEc);   // cd "$PARENT_DIR" so DS_NAME/... and OUTPUT_DIR/... resolve
  if(cdEc){ fmt::println(stderr, "process_ssptycho: cannot enter {}: {}", parentDir.string(), cdEc.message()); return 1; }

  int row, col;
  std::string bkgFile      = dsName + "/" + args[1];
  std::string patternFile  = dsName + "/" + args[2];
  std::string gratingsFile = dsName + "/" + args[3];
  std::string outPattern   = outputDir + "/pattern";
  std::string outGratings  = outputDir + "/gratings";
  int nmerge               = atoi(args[4].c_str());
  float shift_x            = std::stof(args[6]);
  float shift_y            = std::stof(args[7]);

  init_cuda_image();
  Real* d_bkg = readImage(bkgFile.c_str(), row, col);

  AlignParams params{};   // job-local: never leaks between in-process runs
  // Process pattern first — computes the alignment
  Real* d_pattern = readImage(patternFile.c_str(), row, col);
  process_pair(d_bkg, d_pattern, row, col, outPattern.c_str(), nmerge, shift_y, shift_x, false, params);
  myCuFree(d_pattern);
  // Process gratings — reuses alignment from pattern
  Real* d_gratings = readImage(gratingsFile.c_str(), row, col);
  process_pair(d_bkg, d_gratings, row, col, outGratings.c_str(), nmerge, shift_y, shift_x, true, params);
  myCuFree(d_gratings);
  myCuFree(d_bkg);
  fmt::println("Done. Alignment computed from pattern and applied to both outputs.");

  // runProcessSSPtycho.sh post-step: mv bit.png bit.jpg into the output dir
  for(const char* f : {"bit.png", "bit.jpg"}){
    std::error_code mvEc;
    fs::rename(f, fs::path(outputDir) / f, mvEc); // ignore: a plot may be absent
  }
  return 0;
}