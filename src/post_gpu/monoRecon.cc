#include <chrono>
#include <math.h>
#include <string.h>
#include <string>
#include "reconJob.hpp"
#include "cudaConfig.hpp"
#include "cuPlotter.hpp"
#include "fmt/core.h"
#include "mnistData.hpp"
#include "imgio.hpp"
#include "monoChromo.hpp"
#include "cdilmdb.hpp"
#include "cub_wrap.hpp"
#include "misc.hpp"
using namespace std;

// Monochromatization (multi-wavelength least-squares) as a recon job, so the server can run it
// in-process with logs + live video. Mirrors the former util/mono.cpp main, split into the
// ReconJob workflow steps. The online flag (set by the server, false on CLI) is threaded into
// solveMWL so recon_mono.mp4 streams when server-launched and previews/writes when run from CLI.
class MonoRecon : public ReconJob {
public:
  MonoRecon(const char* configfile) : ReconJob(configfile) {}

  int datamerge[8]  = {1,2,2,2,2,3,3,3};
  int datarefine[8] = {3,2,3,4,1,2,3,1};
  static constexpr int nconfig = 8;
  cuMnist* mnist_dat[nconfig] = {0};

  int objrow = 0, objcol = 0;
  Real *d_obj = 0, *d_input = 0, *intensity = 0;
  monoChromo_constRatio mwl;
  double *lambdas = 0, *spectra = 0;
  Real monoLambda = 1;
  Real *d_patternSum = 0, *realcache = 0, *single = 0, *merged = 0;
  complexFormat *d_CpatternSum = 0, *d_solved = 0;
  int sz = 0;
  char training = 0;
  int ntraining = 1000, ntesting = 100;
  int testingstart = ntraining + 100;
  int handle = 0;
  Real maxmerged = 0;
  void* devstates = 0;

  void readData() override {
    init_cuda_image(65535, 1);
    if(runSim){
      if(domnist){
        training = 1;
        initLMDB(&handle, "traindb");
        objrow = 128; objcol = 128;
        for(int iconfig = 0; iconfig < nconfig; iconfig++)
          mnist_dat[iconfig] = new cuMnist(mnistData, datamerge[iconfig], datarefine[iconfig], objrow, objcol);
        myCuMalloc(Real, d_input, objrow*objcol);
        objrow *= oversampling; objcol *= oversampling;
        myCuMalloc(Real, d_obj, objrow*objcol);
      } else {
        training = 0;
        intensity = readImage(common.Intensity, objrow, objcol);
        d_input = intensity;
        objrow *= oversampling; objcol *= oversampling;
        myCuMalloc(Real, d_obj, objrow*objcol);
        resize_cuda_image(objrow, objcol);
        pad(d_input, d_obj, objrow/oversampling, objcol/oversampling);
        plt.init(objrow, objcol);
        plt.plotData(d_obj, MOD, 0, 1, "object", 0, 0, 0, 0);
        myCuFree(d_input);
      }
    } else {
      training = 0;
      intensity = readImage(common.Pattern, objrow, objcol);
    }
    resize_cuda_image(objrow, objcol);
  }

  void initData() override {
    mwl.jump = spectrumSamplingStep;
    mwl.skip = 0;
    monoLambda = lambda;
    if(string(spectrum) == "gaussian"){
      int lambdarange = 4;
      int nlambda = objrow*(lambdarange-1)/2;
      myMalloc(double, lambdas, nlambda);
      myMalloc(double, spectra, nlambda);
      for(int i = 0; i < nlambda; i++){
        lambdas[i] = 1 + 2.*i/objrow;
        spectra[i] = exp(-pow(2*(i*2./nlambda-1),2))/nlambda; // gaussian, -1..1 with sigma=1
      }
      mwl.init(objrow, objcol, lambdas, spectra, nlambda);
    } else {
      Real startlambda = 500, endlambda = 1000;
      int nlambda;
      if(solveSpectrum){
        Real minlambda = startlambda/monoLambda, maxlambda = endlambda/monoLambda;
        mwl.init(objrow, objcol, minlambda, maxlambda);
        getNormSpectrum(spectrum, ccd_response, startlambda, endlambda, nlambda, lambdas, spectra);
      } else {
        getNormSpectrum(spectrum, ccd_response, startlambda, endlambda, nlambda, lambdas, spectra);
        fmt::println("lambda range = ({:f}, {:f}), ratio={:f}, first bin: {:f}", startlambda, endlambda*startlambda, endlambda, startlambda*(1 + mwl.skip*2./objrow));
        mwl.init(objrow, objcol, lambdas, spectra, nlambda);
        mwl.lambda_ref = startlambda;
        mwl.writeSpectra("spectra.txt");
      }
    }
    init_fft(objrow, objcol);
    sz = mwl.row*mwl.column*sizeof(Real);
    // assign-style macros: the DMalloc variants declare a local, which would not persist past initData()
    myCuMalloc(Real, d_patternSum, mwl.row*mwl.column);
    myCuMalloc(Real, realcache, mwl.row*mwl.column);
    myMalloc(Real, single, mwl.row*mwl.column);
    myMalloc(Real, merged, mwl.row*mwl.column);
    myCuMalloc(complexFormat, d_CpatternSum, mwl.row*mwl.column);
    myCuMalloc(complexFormat, d_solved, mwl.row*mwl.column);
    resize_cuda_image(mwl.row, mwl.column);
    plt.init(mwl.row, mwl.column);
    devstates = newRand(mwl.column * mwl.row);
    unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
    initRand(devstates, seed);
    mwl.devstates = 0;
  }

  void iterate() override {
    for(int j = 0; j < (training ? (training==1? ntraining : ntesting) : 1); j++){
      if(checkCancel()) break;
      if(runSim){
        if(domnist){
          mnist_dat[j%nconfig]->setIndex((training==2? testingstart:0)+j);
          mnist_dat[j%nconfig]->cuRead(d_input);
          resize_cuda_image(mwl.row, mwl.column);
          plt.init(mwl.row, mwl.column);
          pad(d_input, d_obj, objrow/oversampling, objcol/oversampling);
          if(j<nconfig) plt.plotData(d_obj, MOD, 0, 1, ("input"+to_string(j)).c_str(), 0, 0, 0, 0);
        }
        mwl.generateMWL(d_obj, d_patternSum, d_solved);
        if(maxmerged==0){
          maxmerged = findMax(d_patternSum);
          Real rat = findSum(d_patternSum)/maxmerged;
          fmt::println("ratio = {:f}", rat);
        }
        if(simCCDbit) ccdRecord(d_patternSum, d_patternSum, noiseLevel_pupil, devstates, exposure/maxmerged, 65535);
        else applyNorm(d_patternSum, exposure/maxmerged);
        plt.saveFloat(d_patternSum, "broad_pattern");
        myMemcpyD2H(merged, d_patternSum, sz);
        getReal(realcache, d_solved);
        plt.saveFloat(realcache, "hene_pattern");
        applyNorm(realcache, 1./findMax(realcache));
        myMemcpyD2H(single, realcache, sz);
        if(training){
          int key = j;
          void* ptrs[] = {merged, single};
          size_t sizes[] = {(size_t)objrow*objcol*sizeof(float), (size_t)objrow*objcol*sizeof(float)};
          fillLMDB(handle, &key, 2, ptrs, sizes);
        }
        if(j<nconfig){
          plt.plotData(d_patternSum, MOD, 0, 1, ("merged"+to_string(j)).c_str(), 0, 0, 0, 0);
          plt.plotData(d_patternSum, MOD, 0, 1, ("mergedlog"+to_string(j)).c_str(), 1, 0, 1, 0);
          plt.plotData(d_solved, REAL, 0, 1, ("singlelog"+to_string(j)).c_str(), 1, 0, 1, 0);
        }
      } else {
        myCuFree(d_patternSum);
        d_patternSum = intensity;  // use the readImage buffer directly (no D2D)
        if(solveSpectrum){
          mwl.resetSpectra();
          int tmprow, tmpcol;
          intensity = readImage(pupil.Pattern, tmprow, tmpcol);
          if(tmprow > objrow) crop(intensity, realcache, tmprow, tmpcol);
          else pad(intensity, realcache, tmprow, tmpcol);
          extendToComplex(realcache, d_solved);
        }
        plt.plotData(d_patternSum, MOD, 0, 1, ("mergedlog"+to_string(j)).c_str(), 1, 0, 1, 0);
        plt.plotData(d_patternSum, MOD, 0, 1, ("merged"+to_string(j)).c_str(), 0, 0, 0, 0);
      }
      if(doIteration){
        extendToComplex(d_patternSum, d_CpatternSum);
        if(!solveSpectrum){
          clearCuMem(d_solved, sz*2);
          mwl.solveMWL(d_CpatternSum, d_solved, noiseLevel, 0, nIter, 1, 0, online);
          getMod(d_patternSum, d_solved);
          plt.saveFloat(d_patternSum, "pattern");
          plt.plotData(d_solved, MOD, 0, 1, ("solved"+to_string(j)).c_str(), 0, 0, 0, 0);
          plt.plotData(d_solved, MOD, 0, 1, ("solvedlog"+to_string(j)).c_str(), 1, 0, 1, 0);
          myFFT(d_solved, d_CpatternSum);
          plt.plotData(d_CpatternSum, MOD, 1, 2./mwl.row, ("autocsolved"+to_string(j)).c_str(), 1, 0, 0, 0);
        }
        if(solveSpectrum){
          mwl.resetSpectra();
          mwl.solveMWL(d_CpatternSum, d_solved, 0, 1, 1, 0, 1, online);
          mwl.lambda_ref = monoLambda;
          mwl.writeSpectra("spectrum_solved.txt");
          myMalloc(double, spectra, mwl.nlambda);
          memcpy(spectra, mwl.spectra, mwl.nlambda*sizeof(double));
        }
      }
    }
  }

  void saveResults() override {
    if(training) ::saveLMDB(handle);  // :: needed: readConfig has a saveLMDB member that shadows the cdilmdb free function
  }
};

std::unique_ptr<ReconJob> buildMono(const char* configfile){
  return std::make_unique<MonoRecon>(configfile);
}