// process_ptycho preprocessing — moved out of util/processimg_ptycho.cpp; runs in-process from server.cpp.
// Replicates the former html/runProcessPtycho.sh: cd into the dataset dir, process every signal image
// against bkg.png with shared alignment, then copy scan.txt into the output dir.
// args = [DS_DIR, DATASET, OUTPUT, NMERGE, MODE, SHIFTX, SHIFTY].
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

// Alignment parameters computed from the first image and reused for the rest of the run.
struct AlignParams { Real midx, midy; Real shiftx, shifty; int outrow, finsize; };

static void process_pair(Real* d_bkg, Real* d_sig, int row, int col, const char* output_path, int nmerge,
    const char* /*mode_str*/, float user_shift_y, float user_shift_x, bool use_fixed_params, AlignParams& params) {
  size_t sz = row * col * sizeof(Real);
  resize_cuda_image(row, col);
  add(d_sig, d_bkg, -1);  // sig = sig - bkg

  Real midx, midy, shiftx, shifty;
  int outrow, finsize;

  if (!use_fixed_params) {
    // === Run center detection only for first image ===
    myCuDMalloc(Real, d_bit, sz);
    Real max = findMax(d_sig);
    applyThreshold(d_bit, d_sig, max / 2);
    fmt::println("max = {:f}", max);
    plt.init(row, col);
    plt.plotData(d_bit, MOD, 0, 1, "bit", 1, 0, 1, 0);

    complexFormat mid = findMiddle(d_bit, row * col);
    midx = mid.x * row;
    midy = mid.y * col;
    myCuFree(d_bit);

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
  myCuFree(xc);
}

int runProcessPtycho(const std::vector<std::string>& args){
  if(args.size() < 4){
    fmt::println(stderr, "process_ptycho needs at least 4 args: DS_DIR DATASET OUTPUT NMERGE [MODE] [SHIFTX] [SHIFTY]");
    return 1;
  }
  std::error_code cdEc;
  fs::current_path(args[0], cdEc);   // runProcessPtycho.sh: cd "$DS_DIR"
  if(cdEc){ fmt::println(stderr, "process_ptycho: cannot enter {}: {}", args[0], cdEc.message()); return 1; }

  std::string input_dir = args[1];
  std::string out_dir   = args[2];
  int nmerge            = atoi(args[3].c_str());
  const char* mode_str  = args.size() >= 5 ? args[4].c_str() : "0";
  float shift_y         = args.size() >= 6 ? std::stof(args[5]) : 0.0f;  // matches former argv[5]
  float shift_x         = args.size() >= 7 ? std::stof(args[6]) : 0.0f;  // matches former argv[6]

  int row, col;
  fs::create_directories(fs::path(out_dir));
  init_cuda_image();
  Real* d_bkg = readPNG((input_dir + "/bkg.png").c_str(), row, col);

  AlignParams params{};   // job-local: never leaks between in-process runs
  bool firstSig = false;
  for (const auto& ent : fs::directory_iterator(input_dir)) {
    if (ent.path().extension() != ".png") continue;
    std::string base_name = ent.path().stem().string();
    if (base_name == "bkg") continue;
    std::string out_path = (fs::path(out_dir) / base_name).string();
    Real* d_sig = readPNG(ent.path().string().c_str(), row, col);
    process_pair(d_bkg, d_sig, row, col, out_path.c_str(), nmerge, mode_str, shift_y, shift_x, firstSig, params);
    myCuFree(d_sig);
    if (!firstSig) firstSig = true;
  }
  myCuFree(d_bkg);

  // runProcessPtycho.sh post-step: copy "$DS_DIR"/scan.txt into the output dir
  std::error_code cpEc;
  fs::copy_file(fs::path(input_dir) / "scan.txt", fs::path(out_dir) / "scan.txt",
                fs::copy_options::overwrite_existing, cpEc); // ignore: scan.txt may be absent
  return 0;
}