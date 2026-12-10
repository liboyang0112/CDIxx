#include <cmath>
#include <complex.h>
#include <fmt/base.h>
#include <fmt/os.h>
#include <fstream>
#include <stdio.h>
#include <random>
#include <chrono>
#include "fmt/core.h"
#include "imgio.hpp"
#include "cudaConfig.hpp"
#include "readConfig.hpp"
#include "propagator.hpp"
#include "cuPlotter.hpp"
#include "cub_wrap.hpp"
#include "memManager.hpp"
#include "misc.hpp"
#include "ptycho.hpp"
#include "tvFilter.hpp"
#include "beamDecomposition.hpp"
#include "patternCorrection.hpp"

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

class ptycho : public readConfig{
  public:
    int row_O = 1280;  //in ptychography this is different from row (the size of probe).
    int column_O = 1280;
    int row, column;
    int sz = 0;
    int doPhaseModulationPupil = 0;
    complexFormat* registerCache = 0;
    int nscan = 0;
    propagator propagate_pupil;
    propagator propagate_esw;
    propagator propagate_complete;
    Real resolution = 0;
    Real resolution_pupil = 0;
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
    Real I2 = 0;
    complexFormat *esw;
    complexFormat **esws_t;
    complexFormat* objectWave = 0;
    complexFormat* objectWave_t = 0;
    complexFormat* pupilpatternWave_t = 0;
    complexFormat* pupilpatternWave = 0;
    void *devstates = 0;

    ptycho(const char* configfile):readConfig(configfile){
      propagate_complete.lambda = propagate_esw.lambda = propagate_pupil.lambda = lambda;
      propagate_complete.distance = d+dpupil;
      propagate_esw.distance = d;
      propagate_esw.pixelsize = pixelsize;
      propagate_pupil.distance = dpupil;
    }
    int readScan(){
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
      int maxx = -99999;
      int maxy = -99999;
      int minx = 99999;
      int miny = 99999;
      while (std::getline(file, line)) {
        int i; 
        float x, y;
        std::istringstream iss(line);
        if (iss >> i >> x >> y) {
          if(maxx < x) maxx = x;
          if(maxy < y) maxy = y;
          if(minx > x) minx = x;
          if(miny > y) miny = y;
          distances.push_back({x, y});
        } else {
          throw std::runtime_error(fmt::format("Failed to parse line: {}", line));
        }
      }
      nscan = distances.size();
      myMallocClean(Real*, patterns, nscan);
      myMallocClean(Real, shifts, nscan*2);
      myMallocClean(Real, scanpos, nscan*2);
      scanposx = scanpos;
      scanposy = scanpos + nscan;
      myCuMallocClean(Real, d_shifts, nscan*2);
      shiftx = shifts;
      shifty = shifts+nscan;
      myCuMalloc(Real, d_shift, nscan*2);
      for(int i = 0; i < nscan; i++){
        scanposx[i] = (distances[i][0]-minx)*stepSize;
        scanposy[i] = (distances[i][1]-miny)*stepSize;
        fmt::println("scan position: ({}, {}) ", scanposx[i], scanposy[i]);
      }
      return max(maxx-minx, maxy-miny)*stepSize;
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
          scanposy[iscan] = i*stepSize;
          scanposx[iscan] = j*stepSize;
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
    void initScan_triangle(){
      int scanx = 3;//(row_O-row)/stepSize+1;
      int scany = 3;//(column_O-column)/(stepSize*sqrtf(3)/2)+1;
      nscan = scanx*scany-1;
      Real yspacing = 1;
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
          if(i == 2 && j == 1) continue;
          Real xstep = (i+(j%2 == 0? 0:0.5));
          Real ystep = j*yspacing;
          if(j == 1) xstep = xstep*2-1;
          scanFile.print("{} {} {}\n", iscan ,ystep,xstep);
          scanposy[iscan] = xstep*stepSize;
          scanposx[iscan] = ystep*stepSize;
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
      for (int i = 0; i < N; ++i) {
        Real angle = 2.0 * M_PI * i / N; // start from top (rotate -90°)
        Real xstep = R * cos(angle);
        Real ystep = R * sin(angle);
        scanFile.print("{} {} {}\n", i ,xstep,ystep);
        scanposx[i] = xstep * stepSize + offsetx;
        scanposy[i] = ystep * stepSize + offsety;
        fmt::println("scan position: ({}, {}) ", scanposx[i], scanposy[i]);
      }
    }
    void initScan_fermat(int nPoints){
      Real phi = (1.0 + sqrtf(5.0)) / 2.0; // golden ratio ~1.618
      Real goldenAngle = 2.0 * M_PI / (phi * phi); // ~137.508°
      // c is tuned so that the spiral covers the FOV
      // max radius ~ c*sqrt(nPoints) should span half the object size
      Real maxR = sqrtf((Real(row_O - row) / 2) * (Real(column_O - column) / 2));
      Real c = maxR / sqrtf(nPoints);
      nscan = nPoints;
      allocScan();
      int maxposx = 0;
      int maxposy = 0;
      int minposx = row_O;
      int minposy = row_O;
      fmt::println("Fermat spiral: {} points, c={:.2f}", nPoints, c);
      fmt::ostream scanFile(fmt::output_file(std::string(outputDir) + "scan.txt"));
      scanFile.print("{}\n", stepSize * resolution);
      for (int n = 0; n < nPoints; n++) {
        Real r = c * sqrtf(n); // n+1 so point 0 is at origin
        Real theta = n * goldenAngle;
        Real xstep = r * cos(theta);
        Real ystep = r * sin(theta);
        scanFile.print("{} {} {}\n", n, xstep, ystep);
        scanposx[n] = xstep * stepSize;
        scanposy[n] = ystep * stepSize;
        if(scanposx[n] > maxposx) maxposx = scanposx[n];
        if(scanposy[n] > maxposy) maxposy = scanposy[n];
        if(scanposx[n] < minposx) minposx = scanposx[n];
        if(scanposy[n] < minposy) minposy = scanposy[n];
      }
      loop(i, nscan){
        scanposx[i] -= (minposx + maxposx - row_O + row) >> 1;
        scanposy[i] -= (minposy + maxposy - column_O + column) >> 1;
        verbose(3, fmt::println("scan position {}: ({}, {})", i, scanposx[i], scanposy[i]));
      }
    }
    void allocateMem(){
      if(devstates) return;
      devstates = newRand(column_O * row_O);
      fmt::println("allocating memory");
      myCuMalloc(complexFormat, objectWave, row_O*column_O);
      myCuMalloc(complexFormat, objectWave_t, row_O*column_O);
      myCuMalloc(complexFormat, pupilpatternWave, row*column);
      myCuMalloc(complexFormat, pupilpatternWave_t, row*column);
      myCuMalloc(complexFormat, esw, row*column);
      propagate_complete.row = propagate_esw.row = propagate_pupil.row = row;
      propagate_complete.column = propagate_esw.column = propagate_pupil.column = column;
      propagate_pupil.pixelsize = resolution;
      propagate_complete.pixelsize = lambda*(d+dpupil)/(row*resolution);
      fmt::println("initializing cuda image");
      resize_cuda_image(row_O,column_O);
      init_cuda_image(rcolor, 1./exposure);
      unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
      initRand(devstates,seed);
      if(runSim && positionUncertainty > 1e-4){
        initPosition();
      }
    }
    void readPupilAndObject(){
      Real* d_object_intensity = 0;
      Real* d_object_phase = 0;
      // Read object at original dimensions first
      readComplexWaveFront(common.Intensity, common.Phase, d_object_intensity, d_object_phase, row_O, column_O);
      Real* pupil_intensity = readImage(pupil.Intensity, row, column);
      sz = row*column*sizeof(Real);
      resolution = lambda*d/pixelsize/row;

      initScan_triangle();
      //initScan_rect();
      //initScan_fermat(8);
      allocateMem();

      createWaveFront(d_object_intensity, d_object_phase, objectWave_t, 1);
      //createWaveFront(d_object_intensity, 0, objectWave_t, 1);
      myCuFree(d_object_intensity);
      myCuFree(d_object_phase);
      verbose(2,
          plt.init(row_O,column_O, outputDir);
          plt.plotData(objectWave_t, HSV, 0, 1, "inputObject", 0, 0, 1, "inputObject");
          plt.plotData(objectWave_t, MOD2, 0, 1, "inputIntensity", 0, 0, 0, 0);
      //plt.plotPhase(objectWave, PHASERAD, 0, 1, "ptycho_afterIterphase");
      //phaseUnwrapping(angle, angle, rowc, colc);
          plt.plotData(objectWave_t, PHASE, 0, 1, "inputPhase", 0, 0, 0, 0);
          //plt.plotPhase(objectWave_t, PHASERAD, 0, 1, "inputPhase");
          )
      Real* d_phase = 0;
      if(doPhaseModulationPupil){
        int tmp;
        d_phase = readImage(pupil.Phase, tmp,tmp);
      }
      myCuMalloc(complexFormat, pupilpatternWave_t, row*column);
      resize_cuda_image(row,column);
      createWaveFront(pupil_intensity, d_phase, pupilpatternWave_t, 1);
      myCuFree(pupil_intensity);
      if(d_phase) myCuFree(d_phase);
      plt.init(row,column, outputDir);
      if(cancelFresnel){
        propagate_complete.removeFresnelPhase(pupilpatternWave_t);
      }
      plt.plotData(pupilpatternWave_t, HSV, 0, 1, "pupilWave", 0, 0, 1, "pupilWave");
      init_fft(row,column);
      if(tiltAngle != 0){
        myCuDMalloc(complexFormat, d_pupil_copy, row*column);
        myMemcpyD2D(d_pupil_copy, pupilpatternWave_t, row*column*sizeof(complexFormat));
        if(aniso)
          propagate_pupil.obliquePropagateFwdAniso(d_pupil_copy, pupilpatternWave_t, tiltAngle);
        else
          propagate_pupil.obliquePropagateFwd(d_pupil_copy, pupilpatternWave_t, tiltAngle);
        myCuFree(d_pupil_copy);
      } else {
        propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t);
      }
      plt.plotData(pupilpatternWave_t, HSV, 0, 1, "probeWave", 0, 0, 1, "probeWave");
    }
    void initPosition(){
      unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
      std::default_random_engine generator(seed);
      std::normal_distribution<double> distribution(0.0, 1.);
      for(int i = 0 ; i < nscan; i++){
        shiftx[i]+= distribution(generator)*positionUncertainty;
        shifty[i]+= distribution(generator)*positionUncertainty;
        if(verbose >=3 ) fmt::println("shifts {}: ({:f}, {:f})", i, shiftx[i],shifty[i]);
      }
    }
    void resetPosition(){
      for(int i = 0 ; i < nscan; i++){
        shiftx[i] = shifty[i] = 0;
      }
    }
    void createPattern(){
      if(useBS) {
        beamstop = createBeamStop(row,column,beamStopSize);
        plt.plotData(beamstop, MOD, 1, 1, "beamstop", 0, 0, 0, 0);
      }
      myCuDMalloc(complexFormat, window, row*column);
      myMalloc(complexFormat*, esws_t, nscan);
      I2 = 0;
      if(isFresnel || cancelFresnel) {
        propagate_esw.multiplyFresnelPhase(pupilpatternWave_t);
      }
      for(int i = 0; i < nscan; i++){
        myCuMalloc(complexFormat, esws_t[i], row*column);
        Real posx = scanposx[i] + shiftx[i];
        Real posy = scanposy[i] + shifty[i];
        int shiftxpix = posx-round(posx);
        int shiftypix = posy-round(posy);
        getWindow(objectWave_t, WindowParams(+round(posx), round(posy), row_O, column_O), window);
        if(fabs(shiftxpix)>1e-3||fabs(shiftypix)>1e-3){
          shiftWave(window, shiftxpix, shiftypix);
        }
        multiply(esws_t[i], pupilpatternWave_t, window);
        verbose(5, plt.plotData(esws_t[i], MOD2, 0, 1, ("ptycho_esw"+to_string(i)).c_str(), 0, 0, 0, 0));
        myFFT(esws_t[i],esw);
        if(!patterns[i]) myCuMalloc(Real, patterns[i], row*column);
        getMod2(patterns[i], esw, 1./(row*column));
        if(tiltAngle != 0 || (useEwald && !useSineLens)){
          resize_cuda_image(row, column);
          plt.plotData(patterns[i], MOD, 1, exposure, ("sim_b4distortion"+to_string(i)).c_str(), 1, 0, 1, 0);
        }
        if(tiltAngle != 0){
          resize_cuda_image(row, column);
          myCuDMalloc(Real, d_center, row*column);
          myCuDMalloc(Real, d_tilted, row*column);
          myCuDMalloc(Real, d_corrected, row*column);
          myMemcpyD2D(d_center, patterns[i], row*column*sizeof(Real));
          cudaConvertFO(d_center);
          reflSimulateTilted(d_center, d_tilted, tiltAngle, d, pixelsize, row, column, useSineLens, aniso);
          plt.plotData(d_tilted, MOD, 0, exposure, ("sim_afterDistortion"+to_string(i)).c_str(), 1, 0, 1, 0);
          reflCorrectToRegular(d_tilted, d_corrected, &beamstop, tiltAngle, d, pixelsize, row, column, useSineLens, aniso);
          plt.plotData(d_corrected, MOD, 0, exposure, ("sim_afterCorrection"+to_string(i)).c_str(), 1, 0, 1, 0);
          cudaConvertFO(d_tilted);
          myMemcpyD2D(patterns[i], d_tilted, row*column*sizeof(Real));
          myCuFree(d_center);
          myCuFree(d_tilted);
          myCuFree(d_corrected);
        }
        if(useEwald && tiltAngle == 0 && !useSineLens){
          resize_cuda_image(row, column);
          myCuDMalloc(Real, d_center, row*column);
          myCuDMalloc(Real, d_det, row*column);
          myCuDMalloc(Real, d_corrected, row*column);
          myMemcpyD2D(d_center, patterns[i], row*column*sizeof(Real));
          cudaConvertFO(d_center);
          ewaldSimulateTilted(d_center, d_det, pixelsize/d, row, column, column/2.0, row/2.0);
          plt.plotData(d_det, MOD, 0, exposure, ("sim_afterDistortion"+to_string(i)).c_str(), 1, 0, 1, 0);
          ewaldCorrectToRegular(d_det, d_corrected, &beamstop, pixelsize/d, row, column, column/2.0, row/2.0);
          plt.plotData(d_corrected, MOD, 0, exposure, ("sim_afterCorrection"+to_string(i)).c_str(), 1, 0, 1, 0);
          cudaConvertFO(d_det);
          myMemcpyD2D(patterns[i], d_det, row*column*sizeof(Real));
          myCuFree(d_center);
          myCuFree(d_det);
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
        verbose(2, plt.plotData(patterns[i], MOD, 0, 1, (common.Pattern+to_string(i)).c_str(), 0, 0, 0, 0));
        verbose(4, plt.plotData(patterns[i], MOD, 0, 1, (common.Pattern+to_string(i)+"log").c_str(), 1, 0, 1, 0));
        plt.saveFloat(patterns[i], (common.Pattern+to_string(i)).c_str());
        if(i == 0) {
          extendToComplex(patterns[0],esw);
          myFFT(esw, esw);
          plt.plotData(esw, MOD2, 1, 1./exposure/row/column, "autocorrelation", 1, 0, 1, 0);
        }
        cudaConvertFO(patterns[i]);
        applyNorm(patterns[i], 1./exposure);
        I2 += findSum(patterns[i]);
      }
      if(isFresnel || cancelFresnel) {
        propagate_esw.removeFresnelPhase(pupilpatternWave_t);
      }
      I2 /= nscan;
      I2 /=row*column;
      printf("I avg:%f\n",I2);
      myCuFree(window);
    }
    void initObject(){
      resize_cuda_image(row_O,column_O);
      random(objectWave, devstates);
      resize_cuda_image(row,column);
      pupilFunc(pupilpatternWave, pupilSize);
      if(tiltAngle != 0){
        myCuDMalloc(complexFormat, d_pupil_copy, row*column);
        myMemcpyD2D(d_pupil_copy, pupilpatternWave, row*column*sizeof(complexFormat));
        if(aniso)
          propagate_pupil.obliquePropagateFwdAniso(d_pupil_copy, pupilpatternWave, tiltAngle);
        else
          propagate_pupil.obliquePropagateFwd(d_pupil_copy, pupilpatternWave, tiltAngle);
        myCuFree(d_pupil_copy);
      } else {
        propagate_pupil.angularSpectrumPropagate(pupilpatternWave, pupilpatternWave);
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
    void iterate(){
      resetPosition();
      resize_cuda_image(row,column);
      Real objMax = 1;
      Real probeMax = 1;
      myCuDMalloc(complexFormat, Fn, row*column);
      myCuDMallocClean(complexFormat, probeStep, row*column);
      myCuDMallocClean(complexFormat, probe_prev, row*column);
      myCuDMalloc(complexFormat, objCache, row*column);
      myCuDMallocClean(complexFormat, objectWave_prev, row_O*column_O);
      myCuDMalloc(Real, maxCache, row_O*column_O);
      myCuDMalloc(complexFormat, objeff, row_O*column_O);
      myCuDMallocClean(Real, tmp, row*column);
      Real norm = 1./sqrt(row*column);
      int update_probe_iter = 4;
      int positionUpdateIter = 500;
      void* objFFT;
      createPlan(&objFFT, row_O, column_O); 
      int pupildiameter = pupilSize;
      myCuDMalloc(complexFormat, zernikeCrop, pupildiameter*pupildiameter);
      void* zernike = zernike_init(pupildiameter, 40, 0); //40 is already high enough for modelling complex beams
      myCuDMalloc(Real, pupilSupport, pupildiameter*pupildiameter);
      resize_cuda_image(pupildiameter, pupildiameter);
      createCircleMask(pupilSupport, Real(pupildiameter+1)/2, Real(pupildiameter+1)/2, Real(pupildiameter)/2);
      resize_cuda_image(row,column);
      Real probeStepSize = 1./nscan;
      myCuDMalloc(Real, d_norm, 2);
      myDMalloc(Real, h_norm, 2);
      int vidhandle_pupil = 0;
      int vidhandle_probe = 0;
      int vidhandle_O = 0;

      cuPlotter plt_O;
      plt_O.init(row_O,column_O, outputDir);
      if(saveVideoEveryIter){
        vidhandle_O = plt_O.initVideo("recon_object.mp4",24, 1, online);
        plt_O.toVideo = -1;
        vidhandle_pupil = plt.initVideo("recon_pupil.mp4",24);
        vidhandle_probe = plt.initVideo("recon_probe.mp4",24);
        plt.toVideo = -1;
      }
      myDMalloc(int, iterOrder, nscan);
      for (int i = 0 ; i < nscan ; i++) {
        iterOrder[i] = i;
      }
      // Create probe footprint mask from actual probe intensity (MOD2)
      // Smooth with Gaussian low-pass to remove fine structure, then bitmap to 0/1
      resize_cuda_image(row, column);
      getMod2(tmp, pupilpatternWave);
      // Gaussian smoothing in frequency domain (removes Airy rings / fine fringes)
      myCuDMalloc(complexFormat, d_smooth, row*column);
      extendToComplex(tmp, d_smooth);  // Real -> complexFormat (imag=0) on GPU
      cudaConvertFO(d_smooth);         // display-centered -> FFT order
      myFFT(d_smooth, d_smooth);       // real space -> frequency domain
      applyGaussMult(d_smooth, d_smooth, 0.2f * row, true);  // moderate Gaussian LPF
      cudaConvertFO(d_smooth);         // FFT order -> display-centered
      myIFFT(d_smooth, d_smooth);      // frequency -> real space
      cudaConvertFO(d_smooth);         // ensure display-centered output
      getMod2(tmp, d_smooth);          // extract smoothed intensity as Real
      myCuFree(d_smooth);
      // Normalize to peak=1, then bitmap at 20% for hard 0/1 support
      Real pMax = findMax(tmp, row*column);
      if(pMax > 0) applyNorm(tmp, 1.0/pMax);
      bitMap(tmp, tmp, 0.2f);
      myCuDMallocClean(Real, masksum, row_O*column_O);
      for (int i = 0 ; i < nscan; i++) {
        addWindow(masksum, WindowParams(scanposx[i], scanposy[i], row_O, column_O), tmp);
      }
      Real maxOverlap = findMax(masksum, row_O*column_O);
      resize_cuda_image(row_O,column_O);
      plt_O.plotData(masksum, MOD, 0, 1./(maxOverlap>10?maxOverlap:6), "masksum", 0, 0, 1, 0);
      bitMap(masksum, masksum, 0.5);
      resize_cuda_image(row,column);
      Real redundancy = findSum(masksum, row_O*column_O);
      // Use the actual thresholded probe intensity sum as reference area
      Real probeArea = findSum(tmp, row*column);
      redundancy = (nscan * probeArea) / redundancy;
      fmt::println("Max overlap = {}, Redundancy = {}", maxOverlap, redundancy - 1);
      Real tk = 0.5+sqrt(1.25);
      Real tkp1;
      Real tkprobe = 0.5+sqrt(1.25);
      Real tkp1probe;
      bool dozernike = 0;
      fmt::ostream *residual_file = 0;
      if(computeErrorEveryIter)
        residual_file = new fmt::ostream(fmt::output_file(std::string(outputDir) + "residual.txt"));
      if(tiltAngle != 0){
        resize_cuda_image(row, column);
        myCuDMalloc(Real, corrected, row*column);
        for(int i = 0; i < nscan; i++){
          cudaConvertFO(patterns[i]);
          reflCorrectToRegular(patterns[i], corrected, &beamstop, tiltAngle, d, pixelsize, row, column, useSineLens, aniso);
          myMemcpyD2D(patterns[i], corrected, row*column*sizeof(Real));
          cudaConvertFO(patterns[i]);
        }
        myCuFree(corrected);
      }
      if(useEwald && tiltAngle == 0 && !useSineLens){
        resize_cuda_image(row, column);
        myCuDMalloc(Real, corrected, row*column);
        for(int i = 0; i < nscan; i++){
          cudaConvertFO(patterns[i]);
          ewaldCorrectToRegular(patterns[i], corrected, &beamstop, pixelsize/d, row, column, column/2.0, row/2.0);
          myMemcpyD2D(patterns[i], corrected, row*column*sizeof(Real));
          cudaConvertFO(patterns[i]);
        }
        myCuFree(corrected);
      }
      if(beamstop){
        resize_cuda_image(row, column);
        cudaConvertFO(beamstop);
        plt.plotData(beamstop, MOD, 1, 1, "beamstop_after_correction", 0, 0, 0, 0);
      }
      for(int iter = 0; iter < nIter; iter++){
        dozernike = iter < zernikeIter && iter%1==0;
        getMod2(maxCache, pupilpatternWave);
        findMax(maxCache, row*column ,d_norm);
        resize_cuda_image(row_O,column_O);
        getMod2(maxCache, objectWave);
        multiply(maxCache, maxCache, masksum);
        findMax(maxCache, row_O*column_O, d_norm+1);
        myMemcpyD2H(h_norm, d_norm, 2*sizeof(Real));
        objMax = h_norm[1];
        applyThreshold(objectWave, objectWave, sqrt(objMax));
        resize_cuda_image(row,column);
        myMemcpyD2H(h_norm, d_norm, sizeof(Real));
        probeMax = h_norm[0];
        resize_cuda_image(row_O,column_O);
        Real sf = pow(probeMax/objMax, 0.25);
        applyNorm(objectWave, sf);
        applyNorm(objectWave_prev, sf);
        resize_cuda_image(row,column);
        applyNorm(pupilpatternWave, 1./sf);
        applyNorm(probe_prev, 1./sf);
        objMax = probeMax = sqrt(objMax*probeMax);
        //complexFormat* coeff = NULL, *projection = NULL;
        bool doUpdatePosition = iter % 20 == 0 && iter >= positionUpdateIter;

        shuffle_array(iterOrder, nscan);
        if(isFresnel || cancelFresnel) {
          propagate_esw.multiplyFresnelPhase(pupilpatternWave);
        }
        for(int ic = 0; ic < nscan; ic++){
          int i = iterOrder[ic];
          Real posx = scanposx[i] + shiftx[i];
          Real posy = scanposy[i] + shifty[i];
          int shiftxpix = posx-round(posx);
          int shiftypix = posy-round(posy);
          bool shiftpix = fabs(shiftxpix)>1e-3||fabs(shiftypix)>1e-3;
          WindowParams wp(round(posx), round(posy), row_O, column_O);
          if(shiftpix){
            getWindow(objectWave, wp, objCache);
            shiftWave(objCache, shiftxpix, shiftypix);
            multiply(esw, pupilpatternWave, objCache);
          } else {
            windowMultiply(objectWave, wp, pupilpatternWave, esw, objCache);
          }
          myFFT(esw,Fn);
          if(iter == nIter - 1){
            verbose(4,plt.plotData(Fn, MOD2, 1, exposure/(row*column), ("ptycho_recon_pattern" + to_string(i)).c_str(), 1, 0, 1, 0));
          }
          if(doUpdatePosition) {
            applyNorm(Fn, norm);
            updatePosition(i, objCache, pupilpatternWave, patterns[i], Fn);
            if(iter < 2000 || 1)
              applyModAccurate(Fn, patterns[i],beamstop, 1);
            else
              applyMod(Fn, patterns[i],beamstop, noiseLevel, 1);
          }else {
            if(iter < 2000 || 1)
              applyModAccurate(Fn, patterns[i],beamstop, norm);
            else
              applyMod(Fn, patterns[i],beamstop, noiseLevel, norm);
          }
          myIFFT(Fn,Fn);
          subNorm(esw, Fn, norm);   // fused: esw -= Fn*norm (was applyNorm(Fn,norm)+add(esw,Fn,-1))
          //if(doUpdatePosition) updatePosition(i, objCache, pupilpatternWave, Fn);
          if(iter < update_probe_iter) {
            updateObject(objCache, pupilpatternWave, esw, UpdateParams{.alpha = (Real)alpha, .beta = (Real)beta, .sigma = (Real)sigma, .mod2maxProbe = probeMax});
          }else {
            updateObjectAndProbeStep(objCache, pupilpatternWave, probeStep, esw, UpdateParams{.alpha = (Real)alpha, .beta = (Real)beta, .sigma = (Real)sigma, .mod2maxProbe = probeMax, .mod2maxObj = objMax, .objectStepsize = 0.5, .probeStepsize = probeStepSize});
          }
          if(shiftpix){
            shiftWave(objCache, -shiftxpix, -shiftypix);
          }
          updateWindow(objectWave, WindowParams(round(posx), round(posy), row_O, column_O), objCache);
        }
        resize_cuda_image(row, column);
        if(iter >= update_probe_iter) {
          add(pupilpatternWave, probeStep);
          applyNorm(probeStep, 0);//(iter-update_probe_iter)/(iter-update_probe_iter+3));
        }
        if(isFresnel||cancelFresnel) {
          propagate_esw.removeFresnelPhase(pupilpatternWave);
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
          shiftWave(objFFT,objectWave, -h_norm[0], -h_norm[1]);
          shiftWave(objFFT,objectWave_prev, -h_norm[0], -h_norm[1]);
          myMemcpyD2H(shifts, d_shifts, nscan*sizeof(Real)*2);
          //for (int iscan = 0; iscan < nscan; iscan++) {
          //  fmt::println("{},{}", shiftx[iscan], shifty[iscan]);
          //}
          //exit(0);
          resize_cuda_image(row, column);
        }
        if(saveVideoEveryIter && iter%saveVideoEveryIter == 0){
          resize_cuda_image(row_O, column_O);
          plt_O.toVideo = vidhandle_O;
          plt_O.plotData(objectWave, HSV, 0, 1, ("recon_object"+to_string(iter)).c_str(), 0, isFlip, 1, ("recon_object"+to_string(iter)).c_str());
          plt_O.toVideo = -1;
          resize_cuda_image(row, column);
          plt.toVideo = vidhandle_probe;
          plt.plotData(pupilpatternWave, HSV, 0, 1, ("recon_probe"+to_string(iter)).c_str(), 0, isFlip, 1, ("recon_probe"+to_string(iter)).c_str());
          plt.toVideo = -1;
        }
        if(iter >= update_probe_iter){
          complexFormat middle = 0;
          if(iter > 10000){
            getMod2(tmp, (complexFormat*)pupilpatternWave);
            middle = findMiddle(tmp);
          }
          //Real biasx = crealf(middle);
          //Real biasy = cimagf(middle);
          //shiftWave(pupilpatternWave, -biasx*row, -biasy*column);
          //shiftWave(probeStep, -biasx*row, -biasy*column);
          if(tiltAngle != 0){
            if(aniso) propagate_pupil.obliquePropagateBwdAniso(pupilpatternWave, pupilpatternWave, tiltAngle);
            else      propagate_pupil.obliquePropagateBwd(pupilpatternWave, pupilpatternWave, tiltAngle);
          } else {
            propagate_pupil.angularSpectrumPropagateReverse(pupilpatternWave, pupilpatternWave);
          }
          if(cancelFresnel) {
            propagate_complete.multiplyFresnelPhase(pupilpatternWave);
          }
          if(saveVideoEveryIter && iter%saveVideoEveryIter == 0){
            plt.toVideo = vidhandle_pupil;
            plt.plotData(pupilpatternWave, HSV, 0, 0.5, ("recon_pupil"+to_string(iter)).c_str(), 0, isFlip, 1, ("recon_pupil"+to_string(iter)).c_str());
            plt.toVideo = -1;
          }
          if(iter == zernikeIter - 1) {
            plt.plotData(pupilpatternWave, HSV, 0, 0.5, "recon_pupil_b4_proj", 0, 0, 1, "recon_pupil_b4_proj");
          }
          resize_cuda_image(pupildiameter, pupildiameter);
          crop((complexFormat*)pupilpatternWave, zernikeCrop, row, column);
          if(dozernike){
            zernike_compute(zernike, zernikeCrop, Real(pupildiameter-1)/2, Real(pupildiameter-1)/2, Real(pupildiameter)/2, 5e-4*sqrt(I2));
            zernike_reconstruct(zernike, zernikeCrop, Real(pupildiameter)/2);
          }else{
            applyMask(zernikeCrop, pupilSupport);
          }
          resize_cuda_image(row, column);
          pad(zernikeCrop, pupilpatternWave, pupildiameter, pupildiameter);
          if(iter == zernikeIter - 1) {
            plt.plotData(pupilpatternWave, HSV, 0, 0.5, "recon_pupil_proj", 0, 0, 1, "recon_pupil_proj");
          }
          if(cancelFresnel) {
            propagate_complete.removeFresnelPhase(pupilpatternWave);
          }
          if(tiltAngle != 0){
            myCuDMalloc(complexFormat, d_pupil_copy2, row*column);
            myMemcpyD2D(d_pupil_copy2, pupilpatternWave, row*column*sizeof(complexFormat));
            if(aniso) propagate_pupil.obliquePropagateFwdAniso(d_pupil_copy2, pupilpatternWave, tiltAngle);
            else      propagate_pupil.obliquePropagateFwd(d_pupil_copy2, pupilpatternWave, tiltAngle);
            myCuFree(d_pupil_copy2);
          } else {
            propagate_pupil.angularSpectrumPropagate(pupilpatternWave, pupilpatternWave);
          }
          myFFT(pupilpatternWave, esw); //just reuse esw, instead of allocating new memory
          cudaConvertFO(esw);
          getMod2(tmp, esw);
          middle = findMiddle(tmp);
          multiplyShift(pupilpatternWave, crealf(middle)*row-0.5, cimagf(middle)*column-0.5); //freq middle is n/2+1, not n/2+0.5
          resize_cuda_image(row_O, column_O);
          //plt.init(row_O, column_O, outputDir);
          //multiplyShift(objectWave, -crealf(middle)*row_O, -cimagf(middle)*column_O);
          resize_cuda_image(row, column);
          //plt.init(row, column, outputDir);
        }
        if(iter == positionUpdateIter && verbose > 5){
          resize_cuda_image(row_O,column_O);
          plt_O.plotData(objectWave, MOD2, 0, 1, "ptycho_b4position", 0, 0, 0, 0);
          plt_O.plotData(objectWave, PHASE, 0, 1, "ptycho_b4positionphase", 0, 0, 0, 0);
          resize_cuda_image(row,column);
        }
        if(computeErrorEveryIter && iter % computeErrorEveryIter == 0 && runSim){
          Real error = computeErrorSim();
          residual_file->print("{} {}\n", iter, computeErrorSim());
          if(0 && error > 0.02 && iter > 500) {
            printf("high error abnormal!\n");
            resize_cuda_image(row_O,column_O);
            plt_O.plotData(objectWave, HSV, 0, 1, ("higherrorobj"+to_string(iter)).c_str(), 0, 0, 1, ("higherrorobj"+to_string(iter)).c_str());
            resize_cuda_image(row,column);
            plt.plotData(pupilpatternWave, HSV, 0, 1, ("higherrorpupil"+to_string(iter)).c_str(), 0, 0, 1, ("higherrorpupil"+to_string(iter)).c_str());
          }
        }
        resize_cuda_image(row_O, column_O);
        if(iter < zernikeIter){
          if(L1Norm){
            //if(iter < nIter-1000)
            FISTA_step(objectWave, objectWave, 0.1*sqrt(I2), NULL);
            //L2_step(objectWave, objectWave, 0.3*I2, NULL);
            //else
            //FISTA_step(objectWave, objectWave, 0.025*sqrt(I2), NULL);
          }
          else
            L2_step(objectWave, objectWave, 0.01*I2, NULL);
        }
        if(mPIE > iter){ //momentum update
          resize_cuda_image(row_O, column_O);
          multiply(objeff, objectWave, masksum);
          complexFormat sum = findSum(objeff);
          sum /= cabs(sum);
          multiplyConj(objectWave, objectWave, sum);
          multiplyConj(objectWave_prev, objectWave_prev, sum);
          add(objectWave_prev, objectWave, objectWave_prev, -1);
          tkp1 = 0.5+sqrt(0.25+tk*tk);
          add(objectWave_prev, objectWave, objectWave_prev, (tk-1)/tkp1);
          tk = tkp1;
          complexFormat* tmp = objectWave; objectWave = objectWave_prev; objectWave_prev = tmp;
          resize_cuda_image(row, column);
          if(dozernike){
            tkp1probe = 0.5+sqrt(0.25+tkprobe*tkprobe);
            add(probe_prev, pupilpatternWave, probe_prev, -1);
            add(probe_prev, pupilpatternWave, probe_prev, (tkprobe-1)/tkp1probe);
            tmp = pupilpatternWave; pupilpatternWave = probe_prev; probe_prev = tmp;
            tkprobe = tkp1probe;
          }
        }
      } // end of iteration
      if(runSim){
        if(computeErrorEveryIter) residual_file->close();
        else fmt::println("Residual = {}", computeErrorSim());
      }
      delete residual_file;
      plt.plotData(pupilpatternWave, HSV, 0, 1, "ptycho_probe_afterIter", 1, 0, 1, "ptycho_probe_afterIter");
      plt.saveComplex(pupilpatternWave, "ptycho_probe_afterIter");
      plt.plotData(pupilpatternWave, MOD2, 0, 0.5, "recon_probe", 0, 0, 0, 0);

      // === Probe propagation visualization ===
      {
        Real stepsize = -20;  // microns, backward propagation
        Real start = 0;
        Real end = -20000;  // -20mm
        int steps = (int)((end - start) / stepsize);
        Real s_over_lambda2 = pow(lambda / (resolution * (row / 1.0)), 2);
        Real dz_over_lambda = 2 * M_PI * stepsize / lambda;

        myCuDMalloc(complexFormat, d_wave, row * column);
        myCuDMalloc(complexFormat, d_propagated, row * column);
        myMemcpyD2D(d_wave, pupilpatternWave, row * column * sizeof(complexFormat));

        myFFT(d_wave, d_wave);
        cudaConvertFO(d_wave);
        applyNorm(d_wave, 1. / (row * column));

        resize_cuda_image(row, column);
        int handle = plt.initVideo("probe_propagate.mp4", 4, 0, 0);
        plt.toVideo = handle;
        multiplyPropagatePhase(d_wave, (start / stepsize) * dz_over_lambda, s_over_lambda2);
        for (int i = 0; i < steps; i++) {
          multiplyPropagatePhase(d_wave, dz_over_lambda, s_over_lambda2);
          cudaConvertFO(d_wave, d_propagated);
          myIFFT(d_propagated, d_propagated);
          plt.plotData(d_propagated, HSV, 0, 0.3, ("probe_z_" + to_string(start + (i + 1) * stepsize)).c_str(), 0, 0, 1, ("probe_z_" + to_string(start + (i + 1) * stepsize)).c_str());
        }
        plt.toVideo = -1;
        plt.saveVideo(handle);
        myCuFree(d_wave);
        myCuFree(d_propagated);
      }

      if(tiltAngle != 0){
        if(aniso) propagate_pupil.obliquePropagateBwdAniso(pupilpatternWave, pupilpatternWave, tiltAngle);
        else      propagate_pupil.obliquePropagateBwd(pupilpatternWave, pupilpatternWave, tiltAngle);
      } else {
        propagate_pupil.angularSpectrumPropagateReverse(pupilpatternWave, pupilpatternWave);
      }
      plt.plotData(pupilpatternWave, HSV, 0, 0.5, "recon_pupil", 0, 0, 1, "recon_pupil");
      if(positionUncertainty>1e-3){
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
      myCuFree(Fn);
      myCuFree(objCache);
      Real crop_ratio = 1;
      int rowc = row_O*crop_ratio;
      int colc = column_O*crop_ratio;
      resize_cuda_image(rowc, colc);
      plt.init(rowc, colc, outputDir);
      myCuDMalloc(Real, angle, rowc*colc);
      //for (int i = 0; i < nscan ; i++) {
      //  drawCircle(objectWave, scanposx[i]+row/2, scanposy[i]+column/2, pupilSize/2-1, 3, 0);
      //}
      getArg(angle, objectWave);
      applyNorm(angle, 1./(2*M_PI));
      plt.plotData(objectWave, MOD2, 0, 0.7, "ptycho_afterIter", 0, 0, 1, 0);
      //plt.plotPhase(objectWave, PHASERAD, 0, 1, "ptycho_afterIterphase");
      //phaseUnwrapping(angle, angle, rowc, colc);
      plt.plotData(angle, REAL, 0, 1, "ptycho_afterIterphase", 0, 0, 0, 0);
      complexFormat sum = findSum(objectWave);
      sum /= cabs(sum);
      multiplyConj(objectWave, objectWave, sum);
      plt.plotData(objectWave, HSV, 0, 1, "ptycho_afterIterwave", 0, 0, 1, "ptycho_afterIterwave");
      plt.saveComplex(objectWave, "ptycho_afterIterwave");
    }
    void readPattern(){
      Real* d_first = readImage((outputDir + string(common.Pattern) + "0" + ".bin").c_str(), row, column);
      plt.init(row,column, outputDir);
      init_fft(row,column);
      sz = row*column*sizeof(Real);
      resolution = lambda*d/pixelsize/row;
      int maxxy = readScan();
      // With isotropic oblique propagation, probe footprint is elliptical (stretched by 1/cos(theta) along columns/x).
      // With aniso propagation, probe is circular on stretched-pixel grid — no extra expansion needed.
      Real stretchFactor = (!aniso && tiltAngle != 0) ? 1.0 / cos(tiltAngle) : 1.0;
      row_O = int(maxxy + row + 3) / 4 * 4;
      column_O = int((maxxy * stretchFactor + row + 3)) / 4 * 4;
      allocateMem();
      resize_cuda_image(row,column);
      if(useBS) {
        beamstop = createBeamStop(row,column,beamStopSize);
      }
      I2 = 0;
      for(int i = 0; i < nscan; i++){
        if(i==0) patterns[0] = d_first;
        else patterns[i] = readImage((outputDir + string(common.Pattern) + to_string(i) + ".bin").c_str(), row, column);
        cudaConvertFO(patterns[i]);
        applyNorm(patterns[i], 1./exposure);
        I2 += findSum(patterns[i]);
        verbose(3, plt.plotData(patterns[i], MOD, 1, exposure, ("input"+string(common.Pattern)+to_string(i)+".jpg").c_str(), 0, 0, 0, 0));
      }
      I2 /= nscan;
      I2 /=row*column;
      printf("I avg:%f\n",I2);
      fmt::println("Created pattern data");
    }
    Real computeErrorSim(){  //compute error of esw instead of probe and object, this is easier since brightness scaling, phase shift cancels out.
      if(!runSim) return 0;
      size_t n = row*column;
      myCuDMalloc(complexFormat, tmp, row*column);
      myCuDMalloc(complexFormat, cc, row*column);
      myCuDMalloc(Real, diff2, row*column);
      Real err = 0;
      for(int i = 0; i < nscan; i++){
        Real posx = scanposx[i] + shiftx[i];
        Real posy = scanposy[i] + shifty[i];
        int shiftxpix = posx - round(posx);
        int shiftypix = posy - round(posy);
        getWindow(objectWave, WindowParams(round(posx), round(posy), row_O, column_O), tmp);
        if(fabs(shiftxpix)>1e-3 || fabs(shiftypix)>1e-3){
          shiftWave(tmp, shiftxpix, shiftypix);
        }
        multiply(esw, pupilpatternWave, tmp);
        // cancel constant phase shift: inner product esw * conj(esws_t[i]), normalize by magnitude
        multiplyConj(tmp, esw, esws_t[i]);
        complexFormat phase = findSum(tmp, n);
        phase /= cabs(phase);
        multiplyConj(esw, esw, phase);
        // compensate spatial shift via cross-correlation
        // cross_corr = IFFT(FFT(esw) * conj(FFT(esws_t[i])))
        myFFT(esw, tmp);
        myFFT(esws_t[i], cc);
        multiplyConj(tmp, tmp, cc);
        myIFFT(tmp, tmp);
        // find peak position on GPU
        getMod2((Real*)tmp,tmp);
        int ccidx = findMaxIdx((Real*)tmp, n);
        // wrap-around index
        int ccx = ccidx / column;
        int ccy = ccidx % column;
        if(ccx > row/2) ccx -= row;
        if(ccy > column/2) ccy -= column;
        if(fabs(ccx) > 0.5 || fabs(ccy) > 0.5) {
          shiftWave(esw, -ccx, -ccy);
        }
        add(esw, esw, esws_t[i], -1);
        getMod2(diff2, esw);
        err += findSum(diff2, n)/n;
      }
      myCuFree(tmp);
      myCuFree(cc);
      myCuFree(diff2);
      return err / nscan;
    }
};
int main(int argc, char** argv )
{
  ptycho setups(argv[1]);
  if(argc < 2){
    fmt::println("please feed the object intensity and phase image");
  }
  if(setups.runSim){
    setups.readPupilAndObject();
    setups.createPattern();
  }else{
    setups.readPattern();
  }
  fmt::println("Imaging distance = {:4.2f}cm", setups.d*1e-4);
  fmt::println("Resolution = {:4.2f}um", setups.resolution);
  fmt::println("pupil - sample distance = {:4.2f}cm", setups.dpupil*1e-4);
  fmt::println("FOV = {:4.2f}mm (include ambiant area)", setups.resolution*setups.row_O*1e-3);
  fmt::println("Object image dimension ({},{})", setups.row_O, setups.column_O);
  fmt::println("Pupil image dimension ({},{})", setups.row, setups.column);
  setups.initObject();
  if(setups.doIteration)
    setups.iterate();
  return 0;
}

