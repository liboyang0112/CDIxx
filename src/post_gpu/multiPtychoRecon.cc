#include <cmath>
#include <complex.h>
#include <fmt/base.h>
#include <fmt/os.h>
#include <fstream>
#include <stdio.h>
#include <random>
#include <chrono>
#include <string>
#include <cstdlib>
#include "imgio.hpp"
#include "reconJob.hpp"
#include "cudaConfig.hpp"
#include "readConfig.hpp"
#include "propagator.hpp"
#include "cuPlotter.hpp"
#include "cub_wrap.hpp"
#include "memManager.hpp"
#include "misc.hpp"
#include "ptycho.hpp"
#include "beamDecomposition.hpp"
#include "patternCorrection.hpp"
#include "broadBand.hpp"
#include "material.hpp"
#include "tvFilter.hpp"
#include "svdContext.hpp"

#define verbose(i,a) if(verbose>=i){a;}
#define m_verbose(m,i,a) if(m.verbose>=i){a;}

using namespace std;

void shuffle_array(int *array, int n) {
  if (array == NULL || n <= 1) return;

  for (int i = n - 1; i > 0; --i) {
    int j = rand() % (i + 1);  // random index in [0, i]
                               // Swap array[i] and array[j]
    int temp = array[i];
    array[i] = array[j];
    array[j] = temp;
  }
}

#define N 5                // number of vertices
#define EDGE_LENGTH 1.0

class multi_ptycho : public ReconJob, public broadBand_constRatio{
  public:
    int row_O = 1280;  //in ptychography this is different from row (the size of probe).
    int column_O = 1280;
    int* objRow = 0;  //shrunk per-λ object rows = row_O/λ̃ (svdCtx native region)
    int* objCol = 0;
    int* objOff = 0;  //per-λ slot offset in objectWave/objectWave_prev
    int objTotal = 0; //Σ objRow*objCol
    int sz = 0;
    int doPhaseModulationPupil = 0;
    complexFormat* registerCache = 0;
    void* registerFFTHandle = 0;
    int nscan = 0;
    propagator propagate_pupil;
    propagator propagate_esw;
    material mat;
    Real resolution = 0;
    Real *scanpos = 0;
    Real *scanposx = 0;
    Real *scanposy = 0;
    Real *shiftx = 0;
    Real *shifty = 0;
    Real *shifts = 0;
    Real *step_shift = 0;
    Real *d_shift = 0;
    Real *d_shifts = 0;
    Real **patterns; //patterns[i*scany+j] points to the address on device to store pattern;
    Real *beamstop = 0;
    complexFormat *padded = 0; //used for zooming
    int* widths = 0;
    void* objFFT = 0;
    complexFormat *esw;
    complexFormat** esws;
    complexFormat* objectWave = 0; // stores reconstructed, higher resolution for short wave, C, H, W
    complexFormat** objectWaves = 0; // stores reconstructed, higher resolution for short wave, C, H, W
    complexFormat* objectWave_t = 0; //stores truth, same resolution for all wavelength, C, H, W
    complexFormat* pupilpatternWave_t = 0;
    complexFormat* pupilpatternWave = 0;
    complexFormat** pupilpatternWaves = 0;

    multi_ptycho(const char* configfile):ReconJob(configfile), broadBand_constRatio(){
      propagate_esw.lambda = propagate_pupil.lambda = lambda;
      propagate_esw.distance = d;
      propagate_esw.pixelsize = pixelsize;
      propagate_pupil.distance = dpupil;
      init_cuda_image(rcolor, 1./exposure);
    }
    Real computeErrorSim();
    void readScan(){
      std::ifstream file(std::string(outputDir) + distFile);
      if (!file.is_open()) {
        throw std::runtime_error(fmt::format("Could not open file '{}' for reading.", std::string(outputDir) + distFile));
      }
      std::vector<std::vector<float>> distances;
      std::string line;
      std::getline(file, line);
      std::istringstream iss(line);
      iss >> stepSize;
      stepSize /= resolution;
      float smaxx, smaxy;
      while (std::getline(file, line)) {
        int i; 
        float x, y;
        std::istringstream iss(line);
        if (iss >> i >> x >> y) {
          if(x > smaxx) smaxx = x;
          if(y > smaxy) smaxy = y;
          distances.push_back({x, y});
        } else {
          throw std::runtime_error(fmt::format("Failed to parse line: {}", line));
        }
      }
      nscan = distances.size();
      allocScan();
      int offsetx = row/8;
      int offsety = column/8;
      loop(i, nscan){
        scanposx[i] = distances[i][0]*stepSize-offsetx;
        scanposy[i] = distances[i][1]*stepSize-offsety;
        fmt::println("scan position: ({}, {}) ", scanposx[i], scanposy[i]);
      }
      row_O = column_O = int(stepSize * max(smaxx, smaxy) + 3.*row/4)/32*32;
    }
    void allocScan(){
      myMallocClean(Real*, patterns, nscan);
      myMallocClean(Real, scanpos, nscan*2);
      scanposx = scanpos;
      scanposy = scanpos + nscan;
      myMallocClean(Real, shifts, nscan*2);
      myCuMallocClean(Real, d_shifts, nscan*2);
      shiftx = shifts;
      shifty = shifts+nscan;
      myCuMalloc(Real, d_shift, nscan*2);
    }
    void initScan_triangle(){
      nscan = scanx*scany;
      fmt::println("scanning {} x {} steps", scanx, scany);
      allocScan();
      fmt::ostream scanFile(fmt::output_file(std::string(outputDir) + "scan.txt"));
      scanFile.print("{}\n", stepSize*resolution);
      int iscan = 0;
      Real yspacing = sqrtf(3)/2;
      Real offsety = (row_O - row - stepSize*(scany-1)*yspacing)/2;
      Real offsetx = (column_O - column - stepSize*(scanx-1))/2;
      loop(i, scanx){
        loop(j, scany){
          //if(i == 2 && j == 1) continue;
          Real xstep = (i+(j%2 == 0? 0:0.5));
          Real ystep = j*yspacing;
          scanFile.print("{} {} {}\n", iscan ,ystep,xstep);
          scanposx[iscan] = ystep*stepSize + offsety;
          scanposy[iscan] = xstep*stepSize + offsetx;
          fmt::println("scan position: ({}, {}) ", scanposx[iscan], scanposy[iscan]);
          iscan++;
        }
      }
    }
    void initScan_rect(){
      nscan = scanx*scany;
      int maxposx = 0;
      int maxposy = 0;
      int minposx = row_O;
      int minposy = row_O;
      fmt::println("scanning {} x {} steps", scanx, scany);
      allocScan();
      fmt::ostream scanFile(fmt::output_file(std::string(outputDir) + "scan.txt"));
      scanFile.print("{}\n", stepSize*resolution);
      int iscan = 0;
      for(int i = 0; i < scanx; i++){
        for(int j = 0; j < scany; j++){
          scanFile.print("{} {} {}\n", iscan ,i,j);
          scanposx[iscan] = i*stepSize;
          scanposy[iscan] = j*stepSize;
          if(scanposx[iscan] > maxposx) maxposx = scanposx[iscan];
          if(scanposy[iscan] > maxposy) maxposy = scanposy[iscan];
          if(scanposx[iscan] < minposx) minposx = scanposx[iscan];
          if(scanposy[iscan] < minposy) minposy = scanposy[iscan];
          iscan++;
        }
      }
      loop(i, nscan){
        scanposx[i] -= (minposx+maxposx - row_O + row)>>1;
        scanposy[i] -= (minposy+maxposy - column_O + column)>>1;
        fmt::println("scan position: ({}, {}) ", scanposx[i], scanposy[i]);
      }
    }
    void initScan(){
      Real R = EDGE_LENGTH / (2.0 * sin(M_PI / N));
      nscan = N;
      int offsetx = row_O/2 - row/2;
      int offsety = column_O/2 - column/2;
      allocScan();
      fmt::println("Vertices of a regular pentagon with edge length {:.1f}:", EDGE_LENGTH);
      fmt::ostream scanFile(fmt::output_file(std::string(outputDir) + "scan.txt"));
      scanFile.print("{}\n", stepSize*resolution);
      loop(i, N){
        Real angle = 2.0 * M_PI * i / N; // start from top (rotate -90°)
        Real xstep = R * cos(angle);
        Real ystep = R * sin(angle);
        scanFile.print("{} {} {}\n", i ,xstep,ystep);
        scanposx[i] = xstep * stepSize + offsetx;
        scanposy[i] = ystep * stepSize + offsety;
        fmt::println("scan position: ({}, {}) ", scanposx[i], scanposy[i]);
      }
    }
    void allocateMem(){
      if(devstates) return;
      devstates = newRand(column_O * row_O);
      fmt::println("allocating memory");
      myMalloc(int, objRow, nlambda);
      myMalloc(int, objCol, nlambda);
      myMalloc(int, objOff, nlambda);
      objTotal = 0;
      int off = 0;
      loop(i, nlambda){
        objRow[i] = (int)(row_O * (lambdas[0]/lambdas[i]) + 0.5);
        objCol[i] = (int)(column_O * (lambdas[0]/lambdas[i]) + 0.5);
        objOff[i] = off;
        off += objRow[i]*objCol[i];
        objTotal += objRow[i]*objCol[i];
      }
      myCuMalloc(complexFormat, objectWave, objTotal);
      myCuMalloc(complexFormat, objectWave_t, row_O*column_O*nlambda);
      myCuMalloc(complexFormat, esw, row*column*nlambda);
      myMalloc(complexFormat*, objectWaves, nlambda);
      myMalloc(complexFormat*, pupilpatternWaves, nlambda);
      myMalloc(complexFormat*, esws, nlambda);
      myMalloc(int, widths, nlambda);
      myCuMalloc(complexFormat, pupilpatternWave, row*column*nlambda);
      loop(i, nlambda){
        widths[i] = pupilSize / lambdas[i]; 
        objectWaves[i] = objectWave + objOff[i];
        pupilpatternWaves[i] = pupilpatternWave + row*column*i;
        esws[i] = esw + i*row*column;
      }
      myCuMalloc(complexFormat, pupilpatternWave_t, row*column*nlambda);
      propagate_esw.row = propagate_pupil.row = row;
      propagate_esw.column = propagate_pupil.column = column;
      propagate_pupil.pixelsize = resolution;
      fmt::println("initializing cuda image");
      resize_cuda_image(row_O,column_O);
      unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
      initRand(devstates,seed);
      if(runSim && positionUncertainty > 1e-4){
        initPosition();
      }
    }
    void readPupilAndObject(){
      Image3 rgbimg = readImage3(common.Intensity, nullptr);
      row_O = rgbimg.rows;
      column_O = rgbimg.cols;
      myCuDMalloc(Real, rgbimg_d, row_O*column_O*3);
      myMemcpyH2D(rgbimg_d, rgbimg.r, row_O*column_O*sizeof(Real)*3);
      Real* pupil_intensity = readImage(pupil.Intensity, row, column);
      skip = 0;
      jump = 22;
      fmt::println("imgsize = {}x{}", row, column);

      //int lambdarange = 2;
      //int nlambdai = row*(lambdarange-1)/2;
      //double* lambdasi = (double*)ccmemMngr.borrowCache(sizeof(double)*nlambdai);
      //double* spectrai = (double*)ccmemMngr.borrowCache(sizeof(double)*nlambdai);
      //for(int i = 0; i < nlambdai; i++){
      //  lambdasi[i] = 1 + 2.*i/row;
      //  spectrai[i] = exp(-pow(2*(i*2./nlambdai-1),2))/nlambdai; //gaussian, -1,1 with sigma=1
      //}
      //broadBand_constRatio::init(row, column, lambdasi, spectrai, nlambdai, true);
      broadBand_constRatio::init_flatspectrum(row, column, 2, true);
      //spectra[0] = spectra[1] = spectra[2] = spectra[3] = 0.24;
      loop(i, nlambda){
        spectra[i] = 1./(nlambda*lambdas[i]);
        //spectra[i] = 1./(nlambda);
      }
      Real sum = 0;
      loop(i, nlambda){
        sum += spectra[i];
      }
      loop(i, nlambda){
        spectra[i] = spectra[i]/sum;
      }

      writeSpectra("spectrum.txt");
      //broadBand_constRatio::init(row, column, 1, 2);
      fmt::println("nlambda = {}", nlambda);
      std::vector<std::string> fnames;
      fnames.push_back(std::getenv("CDI_DIR") + std::string("/data/H2O.dat"));
      fnames.push_back(std::getenv("CDI_DIR") + std::string("/data/C.dat"));
      fnames.push_back(std::getenv("CDI_DIR") + std::string("/data/N.dat"));
      mat.init(fnames , lambdas, nlambda, lambda);
      sz = row*column*sizeof(Real);
      resolution = lambda*d/pixelsize/row;
      initScan_rect();
      allocateMem();
      resize_cuda_image(row_O, column_O);
      mat.Transmission(objectWave_t, rgbimg_d, row_O*column_O, 2);
      verbose(2,
          resize_cuda_image(row_O,column_O);
          plt.init(row_O,column_O, outputDir);
          loop(i, nlambda)
          plt.plotData(objectWave_t + i*row_O*column_O, HSV, 0, 1, ("inputObject" + to_string(i)).c_str(), 0, 0, 1, ("inputObject" + to_string(i)).c_str());
          //plt.plotPhase(objectWave_t, PHASERAD, 0, 1, "inputPhase");
          );
      Real* d_phase = 0;
      if(doPhaseModulationPupil){
        int tmp;
        d_phase = readImage(pupil.Phase, tmp,tmp);
      }
      if(!pupilpatternWave_t) myCuMalloc(complexFormat, pupilpatternWave_t, row*column*nlambda);
      resize_cuda_image(row,column);
      createWaveFront(pupil_intensity, d_phase, pupilpatternWave_t, 1);
      myCuFree(pupil_intensity);
      if(d_phase) myCuFree(d_phase);
      plt.init(row,column, outputDir);
      plt.plotData(pupilpatternWave_t, HSV, 0, 1, "pupilWave", 0, 0, 1, "pupilWave");
      //randommul(pupilpatternWave_t, devstates, M_PI/7);
      init_fft(row,column);
      fmt::println("Wavelengths:");
      fmt::println("{} {} = {}", 0, lambda, spectra[0]);
      for(int i = 1; i < nlambda; i++){ // assume all pupil functions are the same
        complexFormat* cur_pat = pupilpatternWave_t+i*row*column;
        myMemcpyD2D(cur_pat, pupilpatternWave_t, row*column*sizeof(complexFormat));
        applyNorm(cur_pat, spectra[i]);
        propagate_pupil.lambda = lambdas[i]*lambda;
        if(tiltAngle != 0){
          if(aniso) propagate_pupil.obliquePropagateFwdAniso(cur_pat, cur_pat, tiltAngle);
          else      propagate_pupil.obliquePropagateFwd(cur_pat, cur_pat, tiltAngle);
        } else {
          propagate_pupil.angularSpectrumPropagate(cur_pat, cur_pat);
        }
        fmt::println("{} {} = {}", i, lambdas[i]*lambda, spectra[i]);
      }
      applyNorm(pupilpatternWave_t, spectra[0]);
      propagate_pupil.lambda = lambdas[0]*lambda;
      if(tiltAngle != 0){
        if(aniso) propagate_pupil.obliquePropagateFwdAniso(pupilpatternWave_t, pupilpatternWave_t, tiltAngle);
        else      propagate_pupil.obliquePropagateFwd(pupilpatternWave_t, pupilpatternWave_t, tiltAngle);
      } else {
        propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t);
      }
      plt.plotData(pupilpatternWave_t, HSV, 0, 1./spectra[0], "probeWave", 0, 0, 1, "probeWave");
    }
    void initPosition(){
      unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
      std::default_random_engine generator(seed);
      std::normal_distribution<double> distribution(0.0, 1.);
      loop(i, nscan){
        shiftx[i]+= distribution(generator)*positionUncertainty;
        shifty[i]+= distribution(generator)*positionUncertainty;
        if(verbose >=3 ) fmt::println("shifts {}: ({:f}, {:f})", i, shiftx[i],shifty[i]);
      }
    }
    void resetPosition(){
      loop(i, nscan){
        shiftx[i] = shifty[i] = 0;
      }
    }
    void createPattern(){
      if(useBS) {
        beamstop = createBeamStop(row,column,beamStopSize);
        plt.plotData(beamstop, MOD, 1, 1, "beamstop", 0, 0, 0, 0);
      }
      myCuDMalloc(complexFormat, window, row*column);
      myCuMalloc(complexFormat, padded, row*column*lambdas[nlambda-1]*lambdas[nlambda-1]);
      loop(i, nscan){
        Real posx = scanposx[i] + shiftx[i];
        Real posy = scanposy[i] + shifty[i];
        int shiftxpix = posx-round(posx);
        int shiftypix = posy-round(posy);
        if(!patterns[i]) myCuMalloc(Real, patterns[i], row*column);
        loop(il, nlambda){
          getWindow(objectWave_t + row_O*column_O*il, WindowParams(round(posx), round(posy), row_O, column_O), window);
          if(fabs(shiftxpix)>1e-3||fabs(shiftypix)>1e-3){
            shiftWave(window, shiftxpix, shiftypix);
          }
          multiply(esw, pupilpatternWave_t + row*column*il, window);

          if(i % 10 == 0)
            verbose(5, plt.plotData(esw, HSV, 0, 1./spectra[i], ("ptycho_esw"+to_string(i) + "_" + to_string(il)).c_str(), 0, 0, 1, ("ptycho_esw"+to_string(i) + "_" + to_string(il)).c_str()));
          int thisrow = row*lambdas[il];
          int thiscol = column*lambdas[il];
          resize_cuda_image(thisrow, thiscol);
          pad(esw, padded, row, column);
          if(isFresnel) {
            propagate_esw.lambda = lambdas[il]*lambda;
            propagate_esw.multiplyFresnelPhase(padded);
          }
          myFFTM(locplan[il], padded, padded);
          resize_cuda_image(row, column);
          cropinner(padded, esw, thisrow, thiscol);
          if(il == 0) getMod2(patterns[i], esw, 1./(row*column));
          else addMod2(patterns[i], esw, 1./(row*column));
        }

        if(tiltAngle != 0){
          resize_cuda_image(row, column);
          plt.plotData(patterns[i], MOD, 1, exposure, ("sim_b4distortion"+to_string(i)).c_str(), 1, 0, 1, 0);
          myCuDMalloc(Real, d_center, row*column);
          myCuDMalloc(Real, d_tilted, row*column);
          myCuDMalloc(Real, d_corrected, row*column);
          myMemcpyD2D(d_center, patterns[i], row*column*sizeof(Real));
          cudaConvertFO(d_center);
          reflSimulateTilted(d_center, d_tilted, tiltAngle, d, pixelsize, row, column, useSineLens, aniso, lanczos);
          plt.plotData(d_tilted, MOD, 0, exposure, ("sim_afterDistortion"+to_string(i)).c_str(), 1, 0, 1, 0);
          reflCorrectToRegular(d_tilted, d_corrected, &beamstop, tiltAngle, d, pixelsize, row, column, useSineLens, aniso, lanczos);
          plt.plotData(d_corrected, MOD, 0, exposure, ("sim_afterCorrection"+to_string(i)).c_str(), 1, 0, 1, 0);
          cudaConvertFO(d_tilted);
          myMemcpyD2D(patterns[i], d_tilted, row*column*sizeof(Real));
          myCuFree(d_center);
          myCuFree(d_tilted);
          myCuFree(d_corrected);
        }

        if(useBS) applySupport(patterns[i], beamstop);
        if(simCCDbit) {
          //applyPoissonNoise_WO(patterns[i], noiseLevel, devstates, 1./exposure);
          ccdRecord(patterns[i], patterns[i], noiseLevel, devstates, exposure);
        }else{
          applyNorm(patterns[i], exposure);
        }
        cudaConvertFO(patterns[i]);
        if(i % 10 == 0){
          verbose(5, plt.plotData(patterns[i], MOD, 0, 1, (common.Pattern+to_string(i)).c_str(), 0, 0, 0, 0));
          verbose(4, plt.plotData(patterns[i], MOD, 0, 1, (common.Pattern+to_string(i)+"log").c_str(), 1, 0, 1, 0));
        }
        plt.saveFloat(patterns[i], (common.Pattern+to_string(i)).c_str());
        if(i == 0) {
          extendToComplex(patterns[0],esw);
          myFFT(esw, esw);
          plt.plotData(esw, MOD2, 1, 1./exposure/row/column, "autocorrelation", 1, 0, 1, 0);
        }
        cudaConvertFO(patterns[i]);
        applyNorm(patterns[i], 1./exposure);
      }
      myCuFree(window);
    }
    void initObject(){
      loop(i, nlambda){
        fmt::println("lambdas = {}", lambdas[i]);
        resize_cuda_image(objRow[i], objCol[i]);
        complexFormat tmp = 1;
        linearConst(objectWaves[i], objectWaves[i], 0, tmp);
        //random(objectWaves[i], devstates);
      }
      resize_cuda_image(row,column);
      loop(i, nlambda){
        pupilFunc(pupilpatternWaves[i], pupilSize/lambdas[i]);
        propagate_pupil.pixelsize = resolution*lambdas[i];
        propagate_pupil.lambda = lambdas[i]*lambda;
        if(tiltAngle != 0){
          if(aniso) propagate_pupil.obliquePropagateFwdAniso(pupilpatternWaves[i], pupilpatternWaves[i], tiltAngle);
          else      propagate_pupil.obliquePropagateFwd(pupilpatternWaves[i], pupilpatternWaves[i], tiltAngle);
        } else {
          propagate_pupil.angularSpectrumPropagate(pupilpatternWaves[i], pupilpatternWaves[i]);
        }
      }
    }
    void updatePosition(int scanidx, complexFormat* obj, complexFormat* probe, Real* pattern, complexFormat* Fn){
      size_t n = row*column;
      Real norm = 1./(n);
      myCuDMalloc(complexFormat, cachex, n);
      myCuDMalloc(complexFormat, cachey, n);
      myCuDMalloc(Real, cache, n);
      myFFT(obj, cachex);
      cudaConvertFO(cachex, cachex, sqrt(norm));
      multiplyy(cachex, cachey);
      multiplyx(cachex, cachex);
      cudaConvertFO(cachex, cachex, norm);
      cudaConvertFO(cachey, cachey, norm);
      myIFFT(cachex, cachex);
      myIFFT(cachey, cachey);
      multiply(cachex, cachex, probe);
      multiply(cachey, cachey, probe);
      myFFT(cachex, cachex);
      myFFT(cachey, cachey);
      calcPartial(cache, cachex, Fn, pattern, beamstop, UpdateParams{.delta = (Real)delta});
      findSum(cache, n, d_shift+scanidx);
      calcPartial(cache, cachey, Fn, pattern, beamstop, UpdateParams{.delta = (Real)delta});
      findSum(cache, n, d_shift+scanidx+nscan);
      myCuFree(cachex);
      myCuFree(cachey);
      myCuFree(cache);
    }
    void updatePosition_conv(complexFormat* obj, complexFormat* probe, complexFormat* Fn){
      size_t n = row*column;
      Real norm = 1./sqrt(n);
      myCuDMalloc(complexFormat, O2, n);
      myCuDMalloc(complexFormat, P2, n);
      getMod2(O2, obj, norm);
      getMod2(P2, probe, norm);
      myFFT(O2, O2);
      myFFT(P2, P2);
      complexFormat* A = P2;
      multiplyConj(A, P2, O2);
      myIFFT(A, A);
      myCuDMalloc(complexFormat, G, n);
      multiplyConj(G, Fn, obj);
      myFFT(G, G); 
      complexFormat* Phat = O2;
      myFFT(probe, Phat); 
      complexFormat* B = O2;
      multiplyConj(B, Phat, G);
      applyNorm(B, 2*norm*norm);
      myIFFT(B, B);
      add(B, A, -1);
      Real* S = (Real*)A;
      getReal(S,B,norm);
      int pos = findMaxIdx(S, n);
      if(pos != 0) {
        fmt::println("best position: {}", pos);
        plt.plotData(S, REAL, 1, 1./62, "S", 0, 0, 1, 0);
      }
      myCuFree(O2);
      myCuFree(P2);
      myCuFree(G);
    }
    void readData() override {
      if(runSim){ readPupilAndObject(); createPattern(); } else { readPattern(); }
      fmt::println("Imaging distance = {:4.2f}cm", d*1e-4);
      fmt::println("Resolution = {:4.2f}um", resolution);
      fmt::println("pupil Imaging distance = {:4.2f}cm", dpupil*1e-4);
    }
    void initData() override { initObject(); }
    void saveResults() override {}

    void iterate() override {
      resetPosition();
      resize_cuda_image(row,column);

      if(tiltAngle != 0){
        resize_cuda_image(row, column);
        myCuDMalloc(Real, corrected, row*column);
        for(int i = 0; i < nscan; i++){
          cudaConvertFO(patterns[i]);
          reflCorrectToRegular(patterns[i], corrected, &beamstop, tiltAngle, d, pixelsize, row, column, useSineLens, aniso, lanczos);
          myMemcpyD2D(patterns[i], corrected, row*column*sizeof(Real));
          cudaConvertFO(patterns[i]);
        }
        myCuFree(corrected);
      }

      myDMalloc(Real, objMax, nlambda);
      myDMalloc(Real, probeMax, nlambda);
      myCuDMallocClean(complexFormat, probeStep, row*column*nlambda);
      myCuDMallocClean(complexFormat, probe_prev, row*column*nlambda);
      myCuDMallocClean(complexFormat, objectWave_prev, objTotal);
      myDMalloc(complexFormat*, objectWave_prevs, nlambda);
      myDMalloc(complexFormat*, probe_prevs, nlambda);
      myDMalloc(complexFormat*, probeSteps, nlambda);
      myCuDMalloc(complexFormat, objCache, row*column*nlambda);
      myDMalloc(complexFormat*, objCaches, nlambda);
      myCuDMalloc(Real, maxCache, max(row_O*column_O, row*column));
      myCuDMalloc(complexFormat, cropObj, row_O*column_O/4);
      myCuDMalloc(complexFormat, objeff, row_O*column_O);
      myCuDMalloc(Real, tmp, row*column);
      Real norm = 1./sqrt(row*column);
      int update_probe_iter = 40;
      int positionUpdateIter = 50000;
      myCuDMalloc(complexFormat, zernikeCrop, pupilSize*pupilSize);
      int maxN = 15;
      void** zernike = zernike_init_group(widths, maxN, nlambda);
      int nmodes = (maxN + 1) * (maxN + 2) / 2;
      myCuDMalloc(complexFormat, zernike_coeff, nmodes*nlambda);
      myCuDMalloc(Real, pupilSupport, row*column*nlambda);
      myCuDMalloc(Real, patternSum, row*column);
      loop(i, nlambda){
        objCaches[i] = objCache + i*row*column;
        objectWave_prevs[i] = objectWave_prev + objOff[i];
        probe_prevs[i] = probe_prev + i*row*column;
        probeSteps[i] = probeStep + i*row*column;
        createCircleMask(pupilSupport + row*column*i, Real(row+1)/2, Real(column+1)/2, Real(pupilSize)/(2*lambdas[i]));
      }
      resize_cuda_image(row,column);
      Real probeStepSize = 1./sqrt(nscan);
      bool doprl = 0;
      void **prlplan;
      if(doprl){
        myMallocClean(void*, prlplan, nlambda);
      }
      myCuDMalloc(Real, d_norm, 2);
      findSum(tmp, row*column, d_norm);
      myDMalloc(Real, h_norm, 2);
      int vidhandle_pupil = 0;
      int vidhandle_probe = 0;
      int vidhandle_O = 0;

      cuPlotter plt_O;
      plt_O.init(objRow[10], objCol[10], outputDir); // video writer dims must match recon_object frames (objectWaves[10])
      if(saveVideoEveryIter){
        vidhandle_O = plt_O.initVideo("recon_object.mp4",24, 1, online);
        plt_O.toVideo = -1;
        vidhandle_pupil = plt.initVideo("recon_pupil.mp4",24);
        vidhandle_probe = plt.initVideo("recon_probe.mp4",24);
        plt.toVideo = -1;
      }
      myDMalloc(int, iterOrder, nscan);
      loop(i, nscan){
        iterOrder[i] = i;
      }
      createCircleMask(tmp, row>>1, column>>1 , pupilSize/2);
      myCuDMalloc(Real, masksum, row_O*column_O);
      myCuDMalloc(Real, probesum, row_O*column_O);
      loop(i, nscan) {
        addWindow(probesum, WindowParams(scanposx[i], scanposy[i], row_O, column_O), tmp);
      }
      Real maxOverlap = findMax(probesum, row_O*column_O);
      resize_cuda_image(row_O,column_O);
      plt_O.plotData(probesum, MOD, 0, 1./maxOverlap, "masksum", 0, 0, 1, 0);
      bitMap(masksum, probesum, 0.5);
      Real redundancy = findSum(masksum, row_O*column_O);
      redundancy = (nscan*M_PI*pupilSize*pupilSize)/(4*redundancy);
      fmt::println("Max overlap = {}, Redundancy = {}", maxOverlap, redundancy - 1);
      // STEP 1: per-wavelength masksum (just compute, not used yet)
      myDMalloc(Real*, masksums, nlambda);
      loop(il, nlambda) {
        myCuMallocClean(Real, masksums[il], objRow[il]*objCol[il]);
        resize_cuda_image(row, column);
        Real rebaseX = (row_O - objRow[il])*0.5;
        Real rebaseY = (column_O - objCol[il])*0.5;
        loop(i, nscan) {
          int posx = (int)round(scanposx[i] / lambdas[il] + (lambdas[il]-1)/(2*lambdas[il])*(row_O-row) - rebaseX);
          int posy = (int)round(scanposy[i] / lambdas[il] + (lambdas[il]-1)/(2*lambdas[il])*(column_O-column) - rebaseY);
          addWindow(masksums[il], WindowParams(posx, posy, objRow[il], objCol[il]), pupilSupport + row*column*il);
        }
        resize_cuda_image(objRow[il], objCol[il]);
        bitMap(masksums[il], masksums[il], 0.5);
      }
      // END STEP 1
      SVDContext svdCtx;
      svdCtx_init(svdCtx, nlambda, row_O, column_O, lambdas);
      Real tk = 0.5+sqrt(1.25);
      Real tkp1;
      Real tkprobe = 0.5+sqrt(1.25);
      Real tkp1probe;
      Real residual = 0;
      bool momentum_probe = 1;
      loop(iter, nIter){
        if(checkCancel()) break;
        Real dozernike = iter < zernikeIter && iter%1==0;
        loop(il, nlambda){
          resize_cuda_image(row, column);
          getMod2(maxCache, pupilpatternWaves[il]);
          findMax(maxCache, row*column ,d_norm);
          if(iter >= update_probe_iter) {
            if(1){ // masksum-based objMax
              resize_cuda_image(objRow[il],objCol[il]);
              getMod2(maxCache, objectWaves[il]);
              multiply(maxCache, maxCache, masksums[il]);
              findMax(maxCache, objRow[il]*objCol[il], d_norm+1);
            }else{ // crop-based objMax
              resize_cuda_image(objRow[il]>>3,objCol[il]>>3);
              crop(objectWaves[il], cropObj, objRow[il], objCol[il]);
              getMod2(maxCache, cropObj);
              findMax(maxCache, objRow[il]*objCol[il]/64, d_norm+1);
            }
            myMemcpyD2H(h_norm, d_norm, 2*sizeof(Real));
            objMax[il] = h_norm[1];
            resize_cuda_image(objRow[il],objCol[il]);
            applyThreshold(objectWaves[il], objectWaves[il], sqrt(objMax[il]));
            resize_cuda_image(row,column);
          }else{
            myMemcpyD2H(h_norm, d_norm, sizeof(Real));
          }
          probeMax[il] = h_norm[0];
          if(iter >= update_probe_iter){
            resize_cuda_image(objRow[il],objCol[il]);
            Real sf = pow(probeMax[il]/objMax[il], 0.25);
            applyNorm(objectWaves[il], sf);
            applyNorm(objectWave_prevs[il], sf);
            resize_cuda_image(row,column);
            applyNorm(pupilpatternWaves[il], 1./sf);
            applyNorm(probe_prevs[il], 1./sf);
            objMax[il] = probeMax[il] = sqrt(objMax[il]*probeMax[il]);
          }
        }
        //complexFormat* coeff = NULL, *projection = NULL;
        bool doUpdatePosition = iter % 20 == 0 && iter >= positionUpdateIter;

        shuffle_array(iterOrder, nscan);
        residual = 0;
        loop(ic, nscan){
          int i = iterOrder[ic];
          Real posx0 = scanposx[i] + shiftx[i];
          Real posy0 = scanposy[i] + shifty[i];
          loop(il , nlambda){ // compute all diffraction patterns
            Real posx = posx0 / lambdas[il] + (lambdas[il]-1)/(2*lambdas[il])*(row_O-row) - (row_O-objRow[il])*0.5;
            Real posy = posy0 / lambdas[il] + (lambdas[il]-1)/(2*lambdas[il])*(column_O-column) - (column_O-objCol[il])*0.5;
            int shiftxpix = posx-round(posx);
            int shiftypix = posy-round(posy);
            bool shiftpix = fabs(shiftxpix)>1e-3||fabs(shiftypix)>1e-3;
            WindowParams wp(round(posx), round(posy), objRow[il], objCol[il]);
            if(shiftpix){
              getWindow(objectWaves[il], wp, objCaches[il]);
              shiftWave(objCaches[il], shiftxpix, shiftypix);
              multiply(esws[il], pupilpatternWaves[il], objCaches[il]);
              if(isFresnel) {
                propagate_esw.lambda = lambdas[il]*lambda;
                propagate_esw.multiplyFresnelPhase(esws[il]);
              }
            } else if(isFresnel) {
              // Fused non-shift path: 1 launch instead of 3; phaseFactor mirrors propagator.
              propagate_esw.lambda = lambdas[il]*lambda;
              Real phaseFactor = M_PI*propagate_esw.lambda*propagate_esw.distance/(sq(propagate_esw.pixelsize*propagate_esw.row));
              windowMultiplyFresnel(objectWaves[il], wp, pupilpatternWaves[il], esws[il], objCaches[il], phaseFactor);
            } else {
              windowMultiply(objectWaves[il], wp, pupilpatternWaves[il], esws[il], objCaches[il]);
            }
            myFFT(esws[il],esws[il]);
            if(il == 0) getMod2(patternSum, esws[0]);
            else
              addMod2(patternSum, esws[il]);
          }
          // ------------- sum patterns and compare to detector data ----------------
          if((iter == nIter - 1) && i % 10 == 0){
            verbose(1,plt.plotData(patternSum, MOD, 1, exposure/(row*column), ("ptycho_recon_pattern" + to_string(i)).c_str(), 1, 0, 1, 0));
          }
          applyNorm(patternSum, norm*norm);
          addRemoveOE( tmp, patternSum, patterns[i], -1);
          getMod2(tmp, tmp);
          residual += findSum(tmp) / (row*column);

          loop(il , nlambda){
            Real posx = posx0 / lambdas[il] + (lambdas[il]-1)/(2*lambdas[il])*(row_O-row) - (row_O-objRow[il])*0.5;
            Real posy = posy0 / lambdas[il] + (lambdas[il]-1)/(2*lambdas[il])*(column_O-column) - (column_O-objCol[il])*0.5;
            int shiftxpix = posx-round(posx);
            int shiftypix = posy-round(posy);
            bool shiftpix = fabs(shiftxpix)>1e-3||fabs(shiftypix)>1e-3;
            applyModSub(esws[il], patternSum, patterns[i], beamstop, noiseLevel, norm);
            myIFFT(esws[il],esws[il]);
            if(isFresnel) {
              propagate_esw.lambda = lambdas[il]*lambda;
              propagate_esw.removeFresnelPhase(esws[il]);
            }
            if(iter < update_probe_iter){
              updateObject(objCaches[il], pupilpatternWaves[il], esws[il], UpdateParams{.alpha = (Real)alpha, .beta = (Real)beta, .sigma = (Real)sigma, .mod2maxProbe = probeMax[il], .objectStepsize = (Real)(1./nlambda)});
            } 
            else {
              updateObjectAndProbeStep(objCaches[il], pupilpatternWaves[il], probeSteps[il], esws[il], UpdateParams{.alpha = (Real)alpha, .beta = (Real)beta, .sigma = (Real)sigma, .mod2maxProbe = probeMax[il], .mod2maxObj = objMax[il], .objectStepsize = 0.5, .probeStepsize = probeStepSize});
            }
            if(shiftpix){
              shiftWave(objCaches[il], -shiftxpix, -shiftypix);
            }
            updateWindow(objectWaves[il], WindowParams(round(posx), round(posy), objRow[il], objCol[il]), objCaches[il]);
          }
        }
        if(iter%20 == 0)
          fmt::println("iter = {}, residual = {}", iter, residual/nscan);
        //if(zernikeIter > iter){
        //if(zernikeIter > iter){
          loop(il,nlambda){
            resize_cuda_image(objRow[il], objCol[il]);
            FISTA_step(objectWaves[il], objectWaves[il], 1e-3, NULL, objRow[il]*objCol[il]*sizeof(complexFormat));
            //L2_step(objectWaves[il], objectWaves[il], 1e-3, NULL, row_O*column_O*sizeof(complexFormat));
            //complexFormat sum = findSum(objectWaves[il], row_O*column_O);
            //sum /= cabsf(sum);
            //multiplyConj(objectWaves[il], objectWaves[il], sum);
          }
        //}
        
        //}
        if(iter >= update_probe_iter) {
          resize_cuda_image(row*column*nlambda, 1);
          add(pupilpatternWave, probeStep);
          applyNorm(probeStep, 0);
        }
        if(doUpdatePosition){
          resize_cuda_image(nscan*2, 1);
          addProbability(d_shifts, d_shift, 0.3, positionUncertainty);
          findSum(d_shifts, nscan, d_norm);
          findSum(d_shifts+nscan, nscan, d_norm+1);
          myMemcpyD2H(h_norm, d_norm, 2*sizeof(Real));
          resize_cuda_image(nscan, 1);
          h_norm[0] /= nscan;
          h_norm[1] /= nscan;
          linearConst(d_shifts, d_shifts, 1, -h_norm[0]);
          linearConst(d_shifts+nscan, d_shifts+nscan, 1, -h_norm[1]);
          resize_cuda_image(row_O, column_O);
          myMemcpyD2H(shifts, d_shifts, nscan*sizeof(Real)*2);
          //for (int iscan = 0; iscan < nscan; iscan++) {
          //  fmt::println("{},{}", shiftx[iscan], shifty[iscan]);
          //}
          //exit(0);
          resize_cuda_image(row, column);
        }
        if(iter >= update_probe_iter){
          complexFormat middle = 0;
          resize_cuda_image(row, column);
          if(doprl){
            int midlambda = nlambda>>1;
            propagate_pupil.pixelsize = resolution*lambdas[midlambda];
            propagate_pupil.lambda = lambdas[midlambda]*lambda_ref;
            if(tiltAngle != 0){
              if(aniso) propagate_pupil.obliquePropagateBwdAniso(pupilpatternWaves[midlambda], pupilpatternWaves[midlambda], tiltAngle);
              else      propagate_pupil.obliquePropagateBwd(pupilpatternWaves[midlambda], pupilpatternWaves[midlambda], tiltAngle);
            } else {
              propagate_pupil.angularSpectrumPropagateReverse(pupilpatternWaves[midlambda], pupilpatternWaves[midlambda]);
            }
            loop(il, nlambda){
              if(il == midlambda) continue;
              thisrow = row*lambdas[il] / midlambda;
              thiscol = column*lambdas[il] / midlambda;
              if(!prlplan[il]) createPlan(prlplan + il, thisrow, thiscol);
              resize_cuda_image(thisrow, thiscol);
              if(il > midlambda){
                pad(pupilpatternWaves[midlambda], padded, row, column);
                myFFTM(prlplan[il], padded, padded);
                resize_cuda_image(row, column);
                cropinner(padded, pupilpatternWaves[il], thisrow, thiscol, 1./(row * column));
              }else{
                crop(pupilpatternWaves[midlambda], padded, row, column);
                myFFTM(prlplan[il], padded, padded);
                resize_cuda_image(row, column);
                padinner(padded, pupilpatternWaves[il], thisrow, thiscol, 1./(row * column));
              }
              myIFFT(pupilpatternWaves[il], pupilpatternWaves[il]);
              propagate_pupil.pixelsize = resolution*lambdas[il];
              propagate_pupil.lambda = lambdas[il]*lambda_ref;
              if(tiltAngle != 0){
                if(aniso) propagate_pupil.obliquePropagateFwdAniso(pupilpatternWaves[il], pupilpatternWaves[il], tiltAngle);
                else      propagate_pupil.obliquePropagateFwd(pupilpatternWaves[il], pupilpatternWaves[il], tiltAngle);
              } else {
                propagate_pupil.angularSpectrumPropagate(pupilpatternWaves[il], pupilpatternWaves[il]);
              }
            }
          }else{
            loop(il, nlambda){
              propagate_pupil.pixelsize = resolution*lambdas[il];
              propagate_pupil.lambda = lambdas[il]*lambda;
              if(tiltAngle != 0){
                if(aniso) propagate_pupil.obliquePropagateBwdAniso(pupilpatternWaves[il], pupilpatternWaves[il], tiltAngle);
                else      propagate_pupil.obliquePropagateBwd(pupilpatternWaves[il], pupilpatternWaves[il], tiltAngle);
              } else {
                propagate_pupil.angularSpectrumPropagateReverse(pupilpatternWaves[il], pupilpatternWaves[il]);
              }
              if(saveVideoEveryIter && iter%saveVideoEveryIter == 0 && il == 0){
                plt.toVideo = vidhandle_pupil;
                plt.plotData(pupilpatternWaves[il], HSV, 0, 0.9/sqrt(probeMax[il]), ("recon_pupil"+to_string(iter)+"_"+to_string(il)).c_str(), 0, isFlip, 1, ("recon_pupil"+to_string(iter)+"_"+to_string(il)).c_str());
                plt.toVideo = -1;
              }
            }
            if(dozernike){
              loop(il, nlambda){
                resize_cuda_image(widths[il], widths[il]);
                crop((complexFormat*)pupilpatternWaves[il], zernikeCrop, row, column);
                zernike_compute(zernike[il], zernikeCrop, Real(widths[il]-1)/2, Real(widths[il]-1)/2, Real(widths[il])/2, 5e-6, zernike_coeff + il*nmodes);
              }
              resize_cuda_image(nlambda, nmodes);
              FISTA_1D_step_norm(zernike_coeff, 5e-4, nmodes, nlambda);
            }
            loop(il, nlambda){
              if(dozernike){
                zernike_reconstruct(zernike[il], zernikeCrop, Real(widths[il])/2, zernike_coeff + il*nmodes);
                resize_cuda_image(row, column);
                if(iter == zernikeIter - 1 || (iter <zernikeIter && iter == nIter-1)) {
                  plt.plotData(pupilpatternWaves[il], HSV, 0, 0.9/sqrt(probeMax[il]), ("recon_pupil_b4_proj"+to_string(il)).c_str(), 0, 0, 1, ("recon_pupil_b4_proj"+to_string(il)).c_str());
                }
                pad(zernikeCrop, pupilpatternWaves[il], widths[il], widths[il]);
                if(iter == zernikeIter - 1 || (iter <zernikeIter && iter == nIter-1)) {
                  plt.plotData(pupilpatternWaves[il], HSV, 0, 0.9/sqrt(probeMax[il]), ("recon_pupil_proj"+to_string(il)).c_str(), 0, 0, 1, ("recon_pupil_proj"+to_string(il)).c_str());
                }
              }else{
                applyMask(pupilpatternWaves[il], pupilSupport + il*row*column);
              }
              propagate_pupil.pixelsize = resolution*lambdas[il];
              propagate_pupil.lambda = lambdas[il]*lambda;
              propagate_pupil.angularSpectrumPropagate(pupilpatternWaves[il], pupilpatternWaves[il]);
            }
          }
        }
        if(svdCtx.initialized){
          svdCtx_downsample(svdCtx, objectWaves);
          svdCtx_regularize(svdCtx, objectWaves, 5e-4);
          svdCtx_upsample(svdCtx, objectWaves);
        }
        if(mPIE > iter){ //momentum update
                         // STEP 3: remove constant phase per wavelength
          loop(il, nlambda){
            resize_cuda_image(objRow[il], objCol[il]);
            multiply(objeff, objectWaves[il], masksums[il]);
            complexFormat sum = findSum(objeff);
            sum /= cabsf(sum);
            multiplyConj(objectWaves[il], objectWaves[il], sum);
            multiplyConj(objectWave_prevs[il], objectWave_prevs[il], sum);
          }
          resize_cuda_image(row, column);
          loop(il, nlambda){
            complexFormat sum = findSum(pupilpatternWaves[il], row*column);
            sum /= cabsf(sum);
            multiplyConj(pupilpatternWaves[il], pupilpatternWaves[il], sum);
          }
          // END STEP 3
          resize_cuda_image(objTotal, 1);
          add(objectWave_prev, objectWave, objectWave_prev, -1);
          tkp1 = 0.5+sqrt(0.25+tk*tk);
          add(objectWave_prev, objectWave, objectWave_prev, (tk-1)/tkp1);
          tk = tkp1;
          complexFormat* tmp = objectWave; objectWave = objectWave_prev; objectWave_prev = tmp;
          complexFormat** tmp1 = objectWaves; objectWaves = objectWave_prevs; objectWave_prevs = tmp1;
          resize_cuda_image(row*column*nlambda, 1);
          if(momentum_probe){
            tkp1probe = 0.5+sqrt(0.25+tkprobe*tkprobe);
            add(probe_prev, pupilpatternWave, probe_prev, -1);
            add(probe_prev, pupilpatternWave, probe_prev, 0.5*(tkprobe-1)/tkp1probe);
            tmp = pupilpatternWave; pupilpatternWave = probe_prev; probe_prev = tmp;
            tmp1 = pupilpatternWaves; pupilpatternWaves = probe_prevs; probe_prevs = tmp1;
            tkprobe = tkp1probe;
          }
        }
        if(saveVideoEveryIter && iter%saveVideoEveryIter == 0){
          resize_cuda_image(objRow[10], objCol[10]);
          plt_O.toVideo = vidhandle_O;
          plt_O.plotData(objectWaves[10], HSV, 0, sqrt(nlambda), ("recon_object"+to_string(iter)).c_str(), 0, isFlip, 1, ("recon_object"+to_string(iter)).c_str());
          plt_O.toVideo = -1;
          resize_cuda_image(row, column);
          plt.toVideo = vidhandle_probe;
          plt.plotData(pupilpatternWaves[0], HSV, 0, sqrt(nlambda), ("recon_probe"+to_string(iter)).c_str(), 0, isFlip, 1, ("recon_probe"+to_string(iter)).c_str());
          plt.toVideo = -1;
        }
        if(iter == positionUpdateIter && verbose > 5){
          resize_cuda_image(objRow[0], objCol[0]);
          plt_O.plotData(objectWaves[0], MOD2, 0, 1, "ptycho_b4position", 0, 0, 0, 0);
          plt_O.plotData(objectWaves[0], PHASE, 0, 1, "ptycho_b4positionphase", 0, 0, 0, 0);
          resize_cuda_image(row,column);
        }
        }
        resize_cuda_image(row,column);
        loop(il, nlambda){
          plt.plotData(pupilpatternWaves[il], HSV, 0, sqrt(nlambda), ("ptycho_probe_afterIter_" + to_string(il)).c_str(), 1, 0, 1, ("ptycho_probe_afterIter_" + to_string(il)).c_str());
          propagate_pupil.pixelsize = resolution*lambdas[il];
          propagate_pupil.lambda = lambdas[il]*lambda;
          propagate_pupil.angularSpectrumPropagateReverse(pupilpatternWaves[il], pupilpatternWaves[il]);
          plt.plotData(pupilpatternWaves[il], HSV, 0, sqrt(nlambda), ("recon_pupil_" + to_string(il)).c_str(), 0, 0, 1, ("recon_pupil_" + to_string(il)).c_str());
        }
        if(verbose>=3){
          for(int i = 0 ; i < nscan; i++){
            fmt::println("recon shifts {}: ({:f}, {:f})", i, shiftx[i],shifty[i]);
          }
        }
        if(saveVideoEveryIter){
          plt_O.saveVideo(vidhandle_O);
          plt.saveVideo(vidhandle_probe);
          plt.saveVideo(vidhandle_pupil);
        }
        myCuFree(d_norm);
        myFree(h_norm);
        myCuFree(objCache);

        // Final SVD reconstruction with plots
        if(svdCtx.initialized){
          for(int il = 0; il < nlambda; il++){
            resize_cuda_image(objRow[il], objCol[il]);
            complexFormat sum = findSum(objectWaves[il], objRow[il] * objCol[il]);
            sum /= hypot(crealf(sum), cimagf(sum));
            multiplyConj(objectWaves[il], objectWaves[il], sum);
            string label = "ptycho_afterIterwave" + to_string(il);
            plt.plotData(objectWaves[il], HSV, 0, sqrt(nlambda), label.c_str(), 0, 0, 1, label.c_str());
          }
          
          svdCtx_downsample(svdCtx, objectWaves);
          
          fmt::println("Complex SVD: M={}, N={} (images as columns)", svdCtx.npix, nlambda);
          
          resize_cuda_image(svdCtx.alignC_row, svdCtx.alignC_col);
          for(int il = 0; il < nlambda; il++){
            string label = "aligned_obj_lam" + to_string(il);
            plt.plotData(svdCtx.svdA + il*svdCtx.npix, HSV, 0, sqrt(nlambda), label.c_str(), 0, isFlip, 0, label.c_str());
          }
          
          svdCtx_regularize(svdCtx, objectWaves, 0.01f);
          
          resize_cuda_image(svdCtx.alignC_row, svdCtx.alignC_col);
          Real* h_S_tmp = new Real[nlambda];
          myMemcpyD2H(h_S_tmp, svdCtx.d_S, nlambda*sizeof(Real));
          Real decay_eigvec = sqrt((double)svdCtx.npix) / h_S_tmp[0];
          delete[] h_S_tmp;
          for(int ic = 0; ic < nlambda; ic++){
            string label = "svd_eigvec" + to_string(ic);
            plt.plotData(svdCtx.d_U + (size_t)ic * svdCtx.npix, HSV, 0, decay_eigvec, label.c_str(), 0, isFlip, 0, label.c_str());
          }
          
          resize_cuda_image(svdCtx.alignC_row, svdCtx.alignC_col);
          for(int j = 0; j < nlambda; j++){
            string label = "svd_shrink_lam" + to_string(j);
            plt.plotData(svdCtx.svdA + (size_t)j * svdCtx.npix, HSV, 0, sqrt(nlambda), label.c_str(), 0, isFlip, 0, label.c_str());
          }
          
          svdCtx_upsample(svdCtx, objectWaves);
          
          for(int j = 0; j < nlambda; j++){
            string label = "svd_reg_lam" + to_string(j);
            resize_cuda_image(objRow[j], objCol[j]);
            plt.plotData(objectWaves[j], HSV, 0, sqrt(nlambda), label.c_str(), 0, isFlip, 0, label.c_str());
          }
        }
        
        svdCtx_destroy(svdCtx);
      }
    void readPattern(){
      Real* first_pat = readImage((outputDir + string(common.Pattern) + "0.bin").c_str(), row, column);
      jump = 22;
      broadBand_constRatio::init_flatspectrum(row, column, 2, true);
      plt.init(row,column, outputDir);
      init_fft(row,column);
      sz = row*column*sizeof(Real);
      resolution = lambda*d/pixelsize/row;
      readScan();
      fmt::println("object size: {} x {}.", row_O, column_O);
      allocateMem();
      resize_cuda_image(row,column);
      if(useBS) {
        beamstop = createBeamStop(row,column,beamStopSize);
      }
      for(int i = 0; i < nscan; i++){
        string fn = (outputDir + string(common.Pattern) + to_string(i) + ".bin");
        if(i == 0) patterns[0] = first_pat; 
        else patterns[i] = readImage(fn.c_str(), row, column, patterns[i]);
        cudaConvertFO(patterns[i]);
        applyNorm(patterns[i], 1./exposure);
        if(i % 10 == 0)
          verbose(3, plt.plotData(patterns[i], MOD, 1, exposure, ("input"+string(common.Pattern)+to_string(i)).c_str(), 1, 0, 1, 0));
      }
      fmt::println("Created pattern data");
    }
};
Real multi_ptycho::computeErrorSim(){
  int upsampling = 3;
  if(!registerFFTHandle){
    createPlan(&registerFFTHandle, row*upsampling, column*upsampling);
    myCuMalloc(complexFormat, registerCache, upsampling*upsampling*row*column);
  } 
  myCuDMalloc(complexFormat, convoluted, row*column);
  convolute(convoluted, pupilpatternWave_t, pupilpatternWave, registerCache, upsampling, registerFFTHandle);
  getMod2((Real*)registerCache, convoluted);
  int index = findMaxIdx((Real*)registerCache, row*column);
  Real x = index/column;
  Real y = index%column;
  x = (x-row/2)/upsampling+row/2;
  y = (y-column/2)/upsampling+column/2;
  shiftWave(pupilpatternWave, -x, -y);
  shiftWave(objectWave, -x, -y);
  //getPhaseDiff(registerCache, pupilpatternWave_t, pupilpatternWave);
  //myFFT
  return 0;
}

std::unique_ptr<ReconJob> buildMultiPtycho(const char* configfile){
  auto job = std::make_unique<multi_ptycho>(configfile);
  job->warnOutOfScope(JobScope::ScopePtycho);
  return job;
}
