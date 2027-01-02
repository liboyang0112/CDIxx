#include <cassert>
#include <cmath>
#include <fmt/os.h>
#include <stdio.h>
#include <chrono>
#include <stdio.h>
#include "fmt/core.h"
#include "imgio.hpp"
#include "reconJob.hpp"
#include "imageFile.hpp"
#include <ctime>
#include "cudaConfig.hpp"
#include "readConfig.hpp"
#include "memManager.hpp"
#include "mnistData.hpp"
#include "tvFilter.hpp"
#include "cuPlotter.hpp"
#include "cub_wrap.hpp"
#include "misc.hpp"
#include "cdi.hpp"
#include "patternCorrection.hpp"
#include <complex.h>
#include <string>

#define verbose(i,a) if(verbose>=i){a;}
#define m_verbose(m,i,a) if(m.verbose>=i){a;}
using namespace std;

void applySupport
    (complexFormat *gkp1, complexFormat *gkprime, int algo, Real *spt)
{
    switch (algo) {
      case RAAR:    ApplyRAARSupport  (gkp1, gkprime, spt);break;
      case ER:      ApplyERSupport    (gkp1, gkprime, spt);break;
      case POSER:   ApplyPOSERSupport (gkp1, gkprime, spt);break;
      case POSHIO:  ApplyPOSHIOSupport(gkp1, gkprime, spt);break;
      case HIO:     ApplyHIOSupport   (gkp1, gkprime, spt);break;
      default:      ApplyFHIOSupport  (gkp1, gkprime, spt);break;
    }
}
CDI::CDI(const char* configfile):ReconJob(configfile){
  verbose(4, print(JobScope::ScopeCDI));
  if(runSim) d = oversampling_spt*pixelsize*beamspotsize/lambda; //distance to guarentee setups.oversampling
}

void CDI::initData(){
  init();
  fmt::println("Imaging distance = {:4.2f}cm", d*1e-4);
  fmt::println("pupil Imaging distance = {:4.2f}cm", dpupil*1e-4);
  Real fresnelNumber = M_PI*sq(beamspotsize)/(d*lambda);
  fmt::println("Fresnel Number = {:f}", fresnelNumber);
}

void CDI::iterate(){
  if(runSim && domnist){
    for(int i = 0; i < mnistN; i++){
      save_suffix = to_string(i);
      prepareIter();
      if(doIteration) phaseRetrieve();
    }
  }else{
    prepareIter();
    if(doIteration) phaseRetrieve();
  }
}

void CDI::saveResults(){
  if(!(runSim && domnist) && doIteration) saveState();
  checkAutoCorrelation();
}

void CDI::allocateMem(){
  if(objectWave) return;
  fmt::println("allocating memory");
  int sz = row*column;
  myCuMalloc(complexFormat, objectWave, sz);
  myCuMalloc(complexFormat, patternWave, sz);
  myCuMalloc(complexFormat, autoCorrelation, sz);
  if(!patternData) myCuMalloc(Real, patternData, sz);
  if(!devstates){
    devstates = newRand(row*column);
    unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
    initRand(devstates, seed);
  }
  fmt::println("initializing cuda image");
  resize_cuda_image(row,column);
  init_cuda_image(rcolor,1./exposure);
  init_fft(row,column);
  fmt::println("initializing cuda plotter");
  plt.init(row,column);
  propagate.row = row;
  propagate.column = column;
  propagate.pixelsize = pixelsize;
  propagate.lambda = lambda;
  propagate.distance = d;
}
void CDI::readObjectWave(){
  if(domnist){
    row = column = 256;
    mnist_dat = new cuMnist(mnistData,1, 3, row, column);
    allocateMem();
    return;
  }
  int objrow,objcol;
  Real* d_intensity = 0;
  Real* d_phase = 0;
  readComplexWaveFront(intensityModulation?common.Intensity:0, phaseModulation?common.Phase:0, d_intensity, d_phase, objrow,objcol);
  row = objrow*oversampling;
  column = objcol*oversampling;
  allocateMem();
  if(phaseModulation){
    applyNorm(d_phase, phaseModulation);
  }
  createWaveFront( d_intensity, d_phase, objectWave, objrow, objcol);
  if(d_phase) myCuFree(d_phase);
  if(d_intensity) myCuFree(d_intensity);
}
void CDI::readPattern(){
  if(cropPattern) {
    Real* pattern = readImage(common.Pattern, row, column);
    int rowtmp = row;
    int coltmp = column;
    row = column = cropPattern;
    allocateMem();
    crop(pattern, patternData, rowtmp, coltmp);
    myCuFree(pattern);
  }else{
    patternData = readImage(common.Pattern, row, column);
    allocateMem();
    Real maxs = findMax(patternData,row*column);
    if(maxs < 1e-7 || maxs!=maxs){
      fmt::println("max = {:f}", maxs);
      exit(0);
    }
  }
  //multiplySqy(patternData,patternData);
  cudaConvertFO(patternData);
  // Apply reflection correction if tilt angle is non-zero
  if(tiltAngle != 0){
    myCuDMalloc(Real, corrected, row*column);
    reflCorrectToRegular(patternData, corrected, &beamstop, tiltAngle, d, pixelsize, row, column, useSineLens, 0, lanczos);
    myMemcpyD2D(patternData, corrected, row*column*sizeof(Real));
    myCuFree(corrected);
  }
  // Apply Ewald sphere curvature correction (DC at center after cudaConvertFO)
  // Sine lens model: no Ewald correction needed (lens already does Fourier transform)
  // Free-space tilt: Ewald already included in the tilt formula, skip to avoid double application
  if(useEwald && tiltAngle == 0 && !useSineLens){
    myCuDMalloc(Real, corrected, row*column);
    ewaldCorrectToRegular(patternData, corrected, &beamstop, pixelsize/d, row, column, column/2.0, row/2.0);
    myMemcpyD2D(patternData, corrected, row*column*sizeof(Real));
    myCuFree(corrected);
  }
  if(beamstop) cudaConvertFO(beamstop);
  applyNorm(patternData, 1./exposure);
  fmt::println("Created pattern data");
}
void CDI::readFiles(){
  if(runSim) {
    fmt::println("running simulation, reading input images");
    readObjectWave();
  }else{
    fmt::println("running reconstruction, reading input pattern");
    readPattern();
  }
}
void CDI::setPattern_c(complexFormat* pattern){
  cudaConvertFO(pattern,patternWave);
  getMod2(patternData, patternWave);
  applyRandomPhase(patternWave, useBS?beamstop:NULL, devstates);
}

void CDI::setPattern(Real* pattern){
  cudaConvertFO((Real*)pattern,patternData);
  createWaveFront(patternData, 0, patternWave, 1);
  applyRandomPhase(patternWave, useBS?beamstop:NULL, devstates);
}
void CDI::init(){
  if(useBS){
    if(BSimage[0] != '\0'){
      int r,c;
      Real* bs = readImage(BSimage,r,c);
      if(r!=row || c!=column) {
        fmt::println(stderr, "Beam stop mask ({}, {}) is not of the same size as diffraction pattern ({}, {})!", r,c,row,column);
        abort();
      }
      beamstop = bs;
      cudaConvertFO(beamstop);
      invert(beamstop);
      plt.plotData(beamstop, MOD, 1, 1, "beamstop", 0, 0, 0, 0);
    }
    else
      beamstop = createBeamStop(row, column, beamStopSize);
  }
  if(dopupil) {
    Real k = row*sq(pixelsize)/(lambda*d);
    dpupil = d*k/(k+1);
    resolution = lambda*dpupil/(row*pixelsize);
    fmt::println("Resolution={:4.2f}um", resolution);
  }
}
void CDI::prepareIter(){
  if(!support) createSupport();
  if(runSim) {
    if(domnist){
      myCuDMalloc(Real, intensity, row*column);
      Real* phase = 0;
      ((cuMnist*)mnist_dat)->cuRead(intensity);
      if(phaseModulation) {
        myCuMalloc(Real, phase, row*column);
        ((cuMnist*)mnist_dat)->cuRead(phase);
      }
      createWaveFront((Real*)intensity, (Real*)phase, objectWave, 1);
      myCuFree(intensity);
      if(phaseModulation) myCuFree(phase);
    }
    if(isFresnel) propagate.multiplyFresnelPhase(objectWave);
    //applyRandomPhase(objectWave, 0, devstates);
    verbose(2,plt.plotData(objectWave, MOD2, 0, 1, "inputIntensity", 0, 0, 0, 0));
    verbose(2,plt.plotData(objectWave, PHASE, 0, 1, "inputPhase", 0, 0, 0, 0));
    verbose(4,fmt::println("Generating diffraction pattern"));
    myFFT(objectWave,patternWave);
    convertFOPhase( patternWave, 1./sqrt(row*column));
    plt.plotData(patternWave, PHASE, 1, 1, "init_pattern_phase", 0, 0, 0, 0);
    getMod2(patternData, patternWave);
    // Reflection correction: simulate tilt then correct (round-trip test)
    if(tiltAngle != 0){
      resize_cuda_image(row, column);
      myCuDMalloc(Real, d_center, row*column);
      myCuDMalloc(Real, d_tilted, row*column);
      myMemcpyD2D(d_center, patternData, row*column*sizeof(Real));
      cudaConvertFO(d_center);
      plt.plotData(d_center, MOD, 0, exposure, "tilt_b4distortion", 1, 0, 1, 0);
      reflSimulateTilted(d_center, d_tilted, tiltAngle, d, pixelsize, row, column, useSineLens, 0, lanczos);
      plt.plotData(d_tilted, MOD, 0, exposure, "tilt_afterDistortion", 1, 0, 1, 0);
      reflCorrectToRegular(d_tilted, d_center, &beamstop, tiltAngle, d, pixelsize, row, column, useSineLens, 0, lanczos);
      plt.plotData(d_center, MOD, 0, exposure, "tilt_afterCorrection", 1, 0, 1, 0);
      cudaConvertFO(d_center);
      myMemcpyD2D(patternData, d_center, row*column*sizeof(Real));
      myCuFree(d_center);
      myCuFree(d_tilted);
    }
    // Ewald sphere curvature: round-trip test (free-space model only)
    // Skip when tilt correction is active — the free-space tilt formula already includes the 1/s Ewald geometry
    if(useEwald && tiltAngle == 0 && !useSineLens){
      resize_cuda_image(row, column);
      myCuDMalloc(Real, d_center, row*column);
      myCuDMalloc(Real, d_det, row*column);
      Real a = pixelsize / d;
      // Convert to DC-at-center for correction functions
      myMemcpyD2D(d_center, patternData, row*column*sizeof(Real));
      cudaConvertFO(d_center);
      plt.plotData(d_center, MOD, 0, exposure, "ewald_b4distortion", 1, 0, 1, 0);
      // Simulate curvature (grid -> detector)
      ewaldSimulateTilted(d_center, d_det, a, row, column, column/2.0, row/2.0);
      plt.plotData(d_det, MOD, 0, exposure, "ewald_afterDistortion", 1, 0, 1, 0);
      // Correct (detector -> grid, round-trip)
      ewaldCorrectToRegular(d_det, d_center, &beamstop, a, row, column, column/2.0, row/2.0);
      plt.plotData(d_center, MOD, 0, exposure, "ewald_afterCorrection", 1, 0, 1, 0);
      // Convert back to DC-at-corner and restore patternData
      cudaConvertFO(d_center);
      myMemcpyD2D(patternData, d_center, row*column*sizeof(Real));
      myCuFree(d_center);
      myCuFree(d_det);
    }
    if(useBS) {
      myCuDMalloc(Real, patterncache, row*column);
      linearConst(patterncache, beamstop, -1, 1);
      plt.plotData(patterncache, MOD, 1, 1, "beamstop", 0, 0, 0, 0);
      multiply(patternData, patternData, patterncache);
      myCuFree(patterncache);
    }
    plt.plotData(patternData, MOD, 1, exposure, "theory_pattern", 0, 0, 0, 0);
    plt.plotData(patternData, MOD, 1, exposure, "theory_pattern_log", 1, 0, 0, 0);
    cudaConvertFO(patternData);
    if(simCCDbit){
      applyPoissonNoise_WO(patternData, noiseLevel, devstates);
    }
    applyNorm(patternData, exposure);
    plt.saveFloat(patternData, "sim_pattern");
    applyNorm(patternData, 1./exposure);
    cudaConvertFO(patternData);
  }
  if(!restart){ // resume keeps loadState's wave; only a fresh run re-inits it
    createWaveFront(patternData, 0, patternWave, 1);
    applyRandomPhase(patternWave, useBS?beamstop:NULL, devstates);
    myIFFT(patternWave, objectWave);
    applyNorm(objectWave, 1./sqrt(row*column));
  }
  initSupport();
  verbose(1,plt.plotData(patternData, MOD, 1, exposure, "init_logpattern", 1, 0, 1, 0));
  verbose(1,plt.plotData(patternData, MOD, 1, exposure, ("init_pattern"+save_suffix).c_str(), 0, 0, 0, 0));
}
bool CDI::loadState(){
  imageFile fdata;
  FILE* frestart = fopen(common.restart, "r");
  if(!frestart){ restart = 0; return false; }
  if(!fread(&fdata, sizeof(fdata), 1, frestart)){
    fmt::println("WARNING: file {} is empty!", common.restart);
    restart = 0;
    fclose(frestart);
    return false;
  }
  if(fdata.rows != row || fdata.cols != column){
    fmt::println("Restart file size mismatch: {}!={} || {}!={}", fdata.rows, row, fdata.cols, column);
    restart = 0;
    fclose(frestart);
    return false;
  }
  myDMalloc(complexFormat, wf, row*column);
  if(!fread(wf, row*column*sizeof(complexFormat), 1, frestart))
    fmt::println("WARNING: file {} is empty!", common.restart);
  fclose(frestart);
  myMemcpyH2D(patternWave, wf, row*column*sizeof(complexFormat));
  myFree(wf);
  verbose(2,plt.plotData(patternWave, MOD2, 1, exposure, "restart_pattern", 1, 0, 0, 0));
  myIFFT(patternWave, objectWave);
  applyNorm(objectWave, 1./sqrt(row*column));
  verbose(1,plt.plotData(patternData, MOD, 1, exposure, "init_logpattern", 1, 0, 1, 0));
  verbose(1,plt.plotData(patternData, MOD, 1, exposure, ("init_pattern"+save_suffix).c_str(), 0, 0, 0, 0));
  return true;
}
void CDI::checkAutoCorrelation(){
  size_t sz = row*column*sizeof(Real);
  auto tmp = (complexFormat*)memMngr.useOnsite(sz);
  myFFTR2C(patternData, tmp);
  fillRedundantR2C(tmp,  autoCorrelation, 1./sqrt(row*column));
  plt.plotData(autoCorrelation, IMAG, 1, 1, "autocorrelation_imag", 1, 0, 0, 0);
  plt.plotData(autoCorrelation, REAL, 1, exposure, "autocorrelation_real", 1, 0, 0, 0);
  plt.plotData(autoCorrelation, MOD, 1, exposure, "autocorrelation", 1, 0, 0, 0);
}
void CDI::createSupport(){
  rect re;
  re.startx = (oversampling_spt-1)/2*row/oversampling_spt-1;
  re.starty = (oversampling_spt-1)/2*column/oversampling_spt-1;
  re.endx = row-re.startx;
  re.endy = column-re.starty;
  myCuMalloc(rect, cuda_spt, 1);
  myMemcpyH2D(cuda_spt, &re, sizeof(rect));
  myCuMalloc(Real, support, row*column);
  createMask(support, (rect*)cuda_spt,0);
}
void CDI::initSupport(){
  createMask(support, (rect*)cuda_spt,0);
}
void CDI::saveState(){
  myDMalloc(complexFormat, outputData, row*column);
  myMemcpyD2H(outputData, patternWave, row*column*sizeof(complexFormat));
  writeComplexImage(common.restart, outputData, row, column);//save the step
  myFree(outputData);

  complexFormat *cuda_gkp1 = objectWave;
  verbose(2,plt.plotData(patternWave, MOD2, 1, exposure, "recon_pattern", 1, 0, 1, 0))
    plt.plotData(cuda_gkp1, MOD2, 0, 1, ("recon_intensity"+save_suffix).c_str(), 0, isFlip, 0, 0);
  plt.plotData(cuda_gkp1, PHASE, 0, 1, ("recon_phase"+save_suffix).c_str(), 0, isFlip, 0, 0);
  bitMap( support, support);
  plt.plotData(support, MOD, 0, 1, "support", 0, 0, 0, 0);
  complexFormat mid = findMiddle(support, row*column);
  int row_spt = row/oversampling_spt;
  int col_spt = column/oversampling_spt;

  resize_cuda_image(row_spt,col_spt);
  myCuDMalloc(complexFormat, tmp, row_spt*col_spt);
  myCuDMalloc(Real, tmp1, row_spt*col_spt);
  fmt::println("mid= {:f},{:f}",crealf(mid), cimagf(mid));
  crop(cuda_gkp1, tmp, row, column,crealf(mid), cimagf(mid));
  getMod2(tmp1, tmp);
  Real maxnorm = 1./min(1.f,findMax(tmp1,row_spt*col_spt));
  plt.init(row_spt,col_spt);
  plt.plotData(tmp1, MOD, 0, maxnorm, ("recon_intensity_cropped"+save_suffix).c_str(), 0, isFlip, 0, 0);
  plt.plotData(tmp, PHASE, 0, 1, ("recon_phase_cropped"+save_suffix).c_str(), 0, isFlip, 0, 0);
  plt.plotData(tmp, HSV, 0, maxnorm, ("recon_wave"+save_suffix).c_str(), 0, isFlip, 1, ("recon_wave"+save_suffix).c_str());
  resize_cuda_image(row,column);
  plt.init(row,column);
  myCuFree(tmp);
  myCuFree(tmp1);
  if(isFresnel) {
    propagate.removeFresnelPhase(cuda_gkp1);
    plt.plotData(cuda_gkp1, PHASE, 0, 1, ("recon_phase_fresnelRemoved"+save_suffix).c_str(), 0, isFlip, 0, 0);
  }
  Real* tmp2 = (Real*)memMngr.useOnsite(row*column*sizeof(Real));
  getMod2( tmp2, patternWave);
  extendToComplex(tmp2, autoCorrelation);
  myFFT(autoCorrelation,autoCorrelation);
  plt.plotData(autoCorrelation, MOD2, 1, exposure/(row*column), "autocorrelation_recon", 1, 0, 0, 0);
}


complexFormat* CDI::phaseRetrieve(){
  int vidhandle = 0;
  if(saveVideoEveryIter){
    vidhandle = plt.initVideo("recon_object.mp4",24, 1, online);
  }

  complexFormat *cuda_gkp1 = objectWave;

  size_t sz = row*column;
  myCuDMalloc(complexFormat, cuda_gkprime, sz);
  myCuDMallocClean(complexFormat, prtf_map, sz);
  myCuDMalloc(complexFormat, gamma0, sz);
  myCuDMalloc(complexFormat, cache, sz);
  myCuDMalloc(Real, cuda_diff, sz);

  AlgoParser algo(algorithm);
  applyNorm(cuda_gkp1, 1./sqrt(row*column));
  Real gaussianSigma = 3;
  Real avg = 0, phi0 = 0;
  myCuDMalloc(Real, cuda_objMod, sz);
  myCuDMalloc(Real, d_polar, row*column);
  myCuDMalloc(Real, d_prtf, row>>1);
  myDMalloc(Real, prtf, row>>1);
  myDMalloc(Real, weights, row>>1);
  int iter = 0;
  for(; ; iter++){
    int ialgo = algo.next();
    if(ialgo<0) break;
    if(checkCancel()) break;
    //start iteration
    if(ialgo == shrinkWrap){
      applyGaussMult(patternWave, cuda_gkprime, Real(row>>2)/gaussianSigma, 1); //multiply a gaussian in frequency domain, equivalent to convolution in spatial domain.
      myIFFT(cuda_gkprime, cuda_gkprime);
      getMod2(support,cuda_gkprime);
      Real maxs = findMax(support,row*column);
      if(avg == 0) avg = findSum(support,row*column)*4/row/column;
      //if(avg*5 < maxs) maxs = avg*5;
      setThreshold(maxs*shrinkThreshold);
      if(fabs(maxs) < 1e-7 || maxs!=maxs) {
        fmt::println("max is {:f}", maxs);
        plt.plotData(support, MOD, 1, 1./row/column, "debug", 1, 0, 1, 0);
      }
      if(gaussianSigma>2) {
        gaussianSigma*=0.99;
      }
      continue;
    }else if(ialgo == TV){
      getMod2(cuda_diff, cuda_gkp1);
      FISTA(cuda_diff, cuda_diff, 2e-7, 20, NULL);
      applyModAbs(cuda_gkp1,cuda_diff);
      myFFT( cuda_gkp1, patternWave);
      continue;
    }
    if(simCCDbit) applyMod(patternWave,patternData, useBS? beamstop:NULL, noiseLevel);
    else applyModAbs(patternWave,patternData);

    myIFFT( patternWave, cuda_gkprime);
    applyNorm(cuda_gkprime, 1./(row*column));
    applySupport(cuda_gkp1, cuda_gkprime, (Algorithm)ialgo, support);
    if(iter == prtfIter){
      applySupport(gamma0, cuda_gkprime, ER, support);
      multiply(cache, gamma0, gamma0);
      complexFormat sum = findSum(cache);
      phi0 = -atan2(cimagf(sum), crealf(sum))/2;
      addPhase(prtf_map, patternWave, phi0);

      getMod(cuda_objMod, patternWave);
      bitMap(cuda_objMod, cuda_objMod, 1e-6);
      cudaConvertFO(cuda_objMod);
      plt.plotData(cuda_objMod, MOD, 0, 1, "prtf_bitmap", 0, 0, 0, 0);
      resize_cuda_image(column<<1, row>>1);
      plt.init(column<<1,row>>1);
      cart2polar_kernel(cuda_objMod, d_polar, row, column);
      plt.plotData(d_polar, MOD, 0, 1, "prtf_bitmap_polar", 0, 0, 0, 0);
      resize_cuda_image(row>>1,1);
      edgeReduce(d_prtf, d_polar, column<<1);
      myMemcpyD2H(weights, d_prtf, (row>>1)*sizeof(Real));
      resize_cuda_image(row, column);
      plt.init(row, column);
    }else if(iter > prtfIter) {
      applySupport(cache, cuda_gkprime, ER, support);
      multiplyConj(cache, cache, gamma0);
      complexFormat sum = findSum(cache);
      Real phi = atan2(cimagf(sum), crealf(sum));
      addPhase(prtf_map, patternWave, phi0+phi);
    }
    myFFT( cuda_gkp1, patternWave);
    if(saveVideoEveryIter && iter%saveVideoEveryIter == 0){
      plt.toVideo = vidhandle;
      plt.plotData(cuda_gkp1, HSV, 0, sqrt(row*column), ("recon_intensity"+to_string(iter)).c_str(), 0, isFlip, 1, ("recon_intensity"+to_string(iter)).c_str());
      plt.toVideo = -1;
    }
    if(saveIter){
      if(iter%100==0) {
        std::string iterstr = to_string(iter);
        plt.plotData(cuda_gkp1, MOD2, 0, row*column, ("recon_intensity"+iterstr).c_str(), 0, isFlip, 0, 0);
        plt.plotData(cuda_gkp1, PHASE, 0, row*column, ("recon_phase"+iterstr).c_str(), 0, isFlip, 0, 0);
        plt.plotData(patternWave, MOD2, 1, exposure, ("recon_pattern"+iterstr).c_str(), 0, 0, 0, 0);
      }
    }
      if(0 && iter >= 0){  //Do Total variation denoising during the reconstruction, disabled because not quite effective.
        takeMod2Diff(patternWave,patternData, cuda_diff, useBS? beamstop:NULL);
        auto iterstr = to_string(iter);
        cudaConvertFO(cuda_diff);
        plt.plotData(cuda_diff, REAL, 0, exposure, ("diff"+iterstr).c_str(), 0, 0, 1, 0);
        FISTA(cuda_diff, cuda_diff, 0.01, 10, 0);
        plt.plotData(cuda_diff, MOD, 0, exposure, ("smootheddiff"+iterstr).c_str(), 1, 0, 0, 0);
        cudaConvertFO(cuda_diff);
        takeMod2Sum(patternWave, cuda_diff);
        plt.plotData(cuda_diff, MOD, 1, exposure, ("smoothed"+iterstr).c_str(), 1, 0, 0, 0);
      }
  }
  applyNorm(cuda_gkp1, sqrt(row*column));
  if(saveVideoEveryIter) plt.saveVideo(vidhandle);
  if(verbose >= 4){
    cudaConvertFO(cuda_gkp1, cuda_gkprime, 1./sqrt(row*column));
    myFFT(cuda_gkprime, cuda_gkprime);
    plt.plotData(cuda_gkprime, PHASE, 1, 1, "recon_pattern_phase", 0, 0, 0, 0);
  }
  getMod2(cuda_objMod, patternWave);
  addRemoveOE( cuda_objMod, patternData, -1);  //ignore overexposed pixels when getting difference
  if(useBS){
    invert(beamstop);
    multiply(cuda_objMod, cuda_objMod, beamstop);
  }
  plt.plotData(cuda_objMod, MOD, 1, 1, "residual", 0, 0, 1, 0);
  getMod2(cuda_objMod, cuda_objMod);
  residual = findSum(cuda_objMod);
  fmt::println("residual= {:f}",residual);

  getMod(cuda_objMod,prtf_map);
  cudaConvertFO(cuda_objMod);
  applyNorm(cuda_objMod, 1./(iter - prtfIter));
  plt.plotData(cuda_objMod, MOD, 0, 1, "prtf", 0, 0, 0, 0);
  resize_cuda_image(column<<1, row>>1);
  cart2polar_kernel(cuda_objMod, d_polar, row, column);
  resize_cuda_image(row>>1,1);
  clearCuMem(d_prtf, (row>>1)*sizeof(Real));
  edgeReduce(d_prtf, d_polar, column<<1);
  myMemcpyD2H(prtf, d_prtf, (row>>1)*sizeof(Real));


  fmt::ostream prtffile = fmt::output_file("prtf.txt");
  for(int i = 0; i < row>>1; i++){
    prtffile.print("{}, {:f}\n", i, prtf[i]/weights[i]);
  }
  prtffile.close();

  plt.init(row, column);
  resize_cuda_image(row, column);

  myCuFree(cuda_gkprime);
  myCuFree(cuda_objMod);
  myCuFree(prtf_map);
  myCuFree(gamma0);
  myCuFree(cache);
  myCuFree(cuda_diff);
  myCuFree(d_polar);
  myCuFree(d_prtf);
  myFree(prtf);
  myFree(weights);

  return patternWave;
}


std::unique_ptr<ReconJob> buildCdi(const char* configfile){
  auto job = std::make_unique<CDI>(configfile);
  job->warnOutOfScope(JobScope::ScopeCDI);
  return job;
}
