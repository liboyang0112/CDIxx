#include <cmath>
#include <complex.h>
#include <chrono>
#include <cstring>
#include <fmt/base.h>
#include <fmt/os.h>
#include <string>
#include "fmt/core.h"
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
#include "tvFilter.hpp"
#include "beamDecomposition.hpp"

#define verbose(i,a) if(verbose>=i){a;}
#define m_verbose(m,i,a) if(m.verbose>=i){a;}

using namespace std;

class ssptycho : public ReconJob{
  public:
    int row = 2048;
    int column = 2048;
    int sz = 0;
    int split = 3;
    Real *masksum = 0;
    Real *beamstop = 0;
    Real I2 = 0;

    propagator propagate_pupil;
    propagator propagate_esw;
    propagator propagate_complete;

    Real resolution = 0;
    complexFormat* objectWave = 0;
    complexFormat* objectWave_t = 0;
    complexFormat* pupilpatternWave_t = 0;
    complexFormat* pupilpatternWave = 0; // Structured probe at sample plane

    // Grating-based probe members
    complexFormat* grating = 0;          // Grating pattern in pupil plane
    complexFormat* probeWave = 0;        // Probe wave at sample plane (plane wave * grating)
    int nPeaks = 0;                      // Number of detected peaks
    Real* peakEnergies = 0;              // Peak energies (converted to amplitude)
    std::vector<PeakPos> peaks;          // Refined peak positions (normalized)
    std::vector<Real> energies;          // Peak energies
    std::vector<Real*> ratios;

    Real* pattern = 0; // Measured single-shot pattern
    void* devstates = 0;


    ssptycho(const char* configfile):ReconJob(configfile){
      propagate_pupil.distance = dpupil;
      propagate_complete.lambda = propagate_esw.lambda = propagate_pupil.lambda = lambda;
      propagate_complete.distance = d+dpupil;
      propagate_esw.distance = d;
      propagate_esw.pixelsize = pixelsize;
      // pixelsize set in allocateMem() after resolution is computed
    }

    void allocateMem(){
      fmt::println("resolution={}", resolution);
      if(devstates) return;
      sz = row*column*sizeof(Real);
      myCuMalloc(complexFormat, objectWave, row*column);
      myCuMalloc(complexFormat, objectWave_t, row*column);
      myCuMalloc(complexFormat, pupilpatternWave_t, row*column);
      myCuMalloc(complexFormat, pupilpatternWave, row*column);
      myCuMalloc(Real, pattern, row*column);
      propagate_complete.row = propagate_esw.row = propagate_pupil.row = row;
      propagate_complete.column = propagate_esw.column = propagate_pupil.column = column;
      propagate_pupil.pixelsize = resolution;
      propagate_complete.pixelsize = (d+dpupil)/d *pixelsize;
      resize_cuda_image(row, column);
      init_cuda_image(rcolor, 1./exposure);
      unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
      devstates = newRand(column * row);
      initRand(devstates, seed);
    }

    // Recover the grating from peak positions and energies via direct plane wave summation
    void recoverGrating(){
      nPeaks = peaks.size();
      if(nPeaks == 0) return;

      // Allocate grating and peak parameter arrays
      resize_cuda_image(row, column);
      myCuMallocClean(complexFormat, grating, row*column);
      myMalloc(Real, peakEnergies, nPeaks);

      // Copy energies and compute amplitudes (sqrt of normalized energy)
      Real totalE = 0;
      for(int i = 0; i < nPeaks; i++) totalE += energies[i];
      for(int i = 0; i < nPeaks; i++){
        peakEnergies[i] = sqrt(energies[i]/totalE);
        fmt::println("peak {} = {:f}", i, energies[i]);
      }

      // Zero-init, then sum plane waves for each peak
      myCuDMalloc(complexFormat, pw, row*column);
      for(int i = 0; i < nPeaks; i++){
        if(cancelFresnel) {
          peaks[i].x *= d/(d+dpupil);
          peaks[i].y *= d/(d+dpupil);
        }
        createPlaneWave(pw, peaks[i].x*row, peaks[i].y*column, peakEnergies[i]);
        add(grating, pw);
      }
      myCuFree(pw);

      // Plot the recovered grating
      plt.init(row, column, outputDir);
      plt.plotData(grating, HSV, 0, 1, "recon_grating.jpg", 0, 0, 1, "recon_grating.jpg");
    }

    void initIteration(){
      I2 = findSum(pattern)/(row*column);
      if(cancelFresnel){
        pupilSize*=1+dpupil/d;
      }
      if(nPeaks > 0 && grating){
        resize_cuda_image(row, column);
        myCuMallocClean(complexFormat, probeWave, row*column);
        myCuDMalloc(Real, tmp, row*column);
        createCircleMask(tmp, row>>1, column>>1, pupilSize/2);
        extendToComplex(tmp, probeWave);
        myCuFree(tmp);
        multiply(pupilpatternWave, probeWave, grating);
      }else{
        pupilFuncSS(pupilpatternWave, pupilSize, 3);
      }
      if(cancelFresnel) {
        propagate_complete.removeFresnelPhase(pupilpatternWave);
      }
      propagate_pupil.angularSpectrumPropagate(pupilpatternWave, pupilpatternWave);

      myCuMalloc(Real, masksum, row*column);
      getMod2(masksum, pupilpatternWave);
      bitMap(masksum, masksum, findMax(masksum)/1000);
      plt.plotData(masksum, MOD, 0, 1, "masksum", 0, 0, 0, 0);

      plt.init(row, column, outputDir);
      plt.plotData(probeWave, HSV, 0, 1, "init_probe_wave.jpg", 0, 0, 1, "init_probe_wave.jpg");
      plt.plotData(pupilpatternWave, HSV, 0, 1, "init_probe_pattern.jpg", 0, 0, 1, "init_probe_pattern.jpg");
      random(objectWave, devstates);
    }

    void initPupilAndObject(){
      Real* d_object_intensity = 0;
      Real* d_object_phase = 0;
      int objrow, objcol;
      readComplexWaveFront(common.Intensity, common.Phase, d_object_intensity, d_object_phase, objrow, objcol);

      row = objrow*oversampling;
      column = objcol*oversampling;

      resize_cuda_image(row, column);
      resolution = lambda*d/pixelsize/row;
      allocateMem();
      createWaveFront(d_object_intensity, d_object_phase, objectWave_t, oversampling);
      // Plot object
      resize_cuda_image(row, column);
      plt.init(row, column, outputDir);
      plt.plotData(objectWave_t, HSV, 0, 1, "input_object_wave", 0, 0, 1, "input_object_wave");
      int r_img, c_img;
      complexFormat* h_pupil = (complexFormat*)readImage(pupil.Intensity, r_img, c_img);
      if(r_img != row || c_img != column){
        fmt::println("Warning: image.bin size ({}x{}) does not match expected size ({}x{})", r_img, c_img, row, column);
        if(r_img > row){
          crop(h_pupil, pupilpatternWave_t, r_img, c_img);
        }else{
          pad(h_pupil, pupilpatternWave_t, r_img, c_img);
        }
        myCuFree(h_pupil);
      }else{
        if(pupilpatternWave_t) myCuFree(pupilpatternWave_t);
        pupilpatternWave_t = h_pupil;  // use the fresh buffer directly (no D2D)
      }
      plt.plotData(pupilpatternWave_t, HSV, 0, 1, "input_pupil_wave", 0, 0, 1, "input_pupil_wave");
      init_fft(row, column);
      if(cancelFresnel){
        int tmprow = row*(d+dpupil)/d;
        int tmpcolumn = column*(d+dpupil)/d;
        myCuDMalloc(complexFormat, tmp, tmprow*tmpcolumn);
        void *handle;
        createPlan(&handle, tmprow, tmpcolumn);
        myFFT(pupilpatternWave_t,pupilpatternWave_t);
        resize_cuda_image(tmprow, tmpcolumn);
        padinner(pupilpatternWave_t, tmp, row, column, 1./(row*column));
        myIFFTM(handle, tmp, tmp);
        resize_cuda_image(row, column);
        crop(tmp, pupilpatternWave_t, tmprow, tmpcolumn);
        propagate_complete.removeFresnelPhase(pupilpatternWave_t);
      }
      propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t);
      plt.plotData(pupilpatternWave_t, HSV, 0, 1, "input_probe_wave", 0, 0, 1, "input_probe_wave");
    }

    void readPattern(){
      // Read measured diffraction pattern from experiment
      resolution = lambda*d/pixelsize/row;
      allocateMem();
      sz = row * column * sizeof(Real);
      readImage((outputDir + string(common.Pattern) + ".bin").c_str(), row, column, pattern);
      resize_cuda_image(row, column);
      init_fft(row, column);
      plt.init(row, column, outputDir);
      plt.plotData(pattern, MOD, 0, 1, "input_pattern.jpg", 1, 0, 1, 0);
      cudaConvertFO(pattern, pattern, 1./exposure);
    }

    void createPattern(){
      if(useBS) {
        beamstop = createBeamStop(row,column,beamStopSize);
        plt.plotData(beamstop, MOD, 1, 1, "beamstop", 0, 0, 0, 0);
      }
      myCuDMalloc(complexFormat, Fn, row*column);
      multiply(Fn, pupilpatternWave_t, objectWave_t);
      if(isFresnel || cancelFresnel) {
        propagate_esw.multiplyFresnelPhase(Fn);
      }
      plt.plotData(Fn, HSV, 0, 1, "simulated_esw", 0, 0, 1, "simulated_esw");
      myFFT(Fn, Fn);
      getMod2(pattern, Fn, exposure/(row*column));
      cudaConvertFO(pattern);
      if(simCCDbit) ccdRecord(pattern, pattern, noiseLevel, devstates);
      plt.saveFloat(pattern, common.Pattern);
      plt.plotData(pattern, MOD, 0, 1, "simulated_pattern.jpg", 1, 0, 1, 0);
      cudaConvertFO(pattern,pattern,1./exposure);
    }

    void gratingCalib(){
      // Grating calibration image goes into a local buffer so the measured
      // pattern (this->pattern, needed later by initIteration) is preserved.
      Real* spots = readImage((string(outputDir) + pupil.Pattern).c_str(), row, column);
      resize_cuda_image(row, column);
      auto rawpeaks = findPeaks(spots, 100);
      energies = getPeakEnergies(spots, rawpeaks, 100); //energies should be class member;
      peaks = refinePeaks(spots, rawpeaks, 100.0); //peaks should be class member;
      Real epsilon = 1.0/row;
      ratios = createPeakGauss(rawpeaks, energies, epsilon);
      if(verbose > 5)
      for(uint i = 0; i < ratios.size(); i++){
        plt.plotData(ratios[i], MOD, 0, 1, ("peak_lorentzian_"+to_string(i)).c_str(), 0, 0, 1, 0);
        myCuFree(ratios[i]);
      }
      // Recover grating from refined peaks
      myCuFree(spots);
      recoverGrating();
    }

    // After reconstruction: multiply probe by each peak's plane wave, propagate, plot each beam
    void plotEachBeam(){
      if(nPeaks == 0) return;
      myCuDMalloc(complexFormat, Fn, row*column);
      // Allocate per-peak plane wave buffer
      myCuDMalloc(complexFormat, planeWave, row*column);
      for(int i = 0; i < nPeaks; i++){
        Real px = peaks[i].x * row;
        Real py = peaks[i].y * column;
        createPlaneWave(planeWave, px, py, peakEnergies[i]);
        multiply(Fn, probeWave, planeWave);
        propagate_pupil.angularSpectrumPropagate(Fn, Fn);
        multiply(Fn, Fn, objectWave);
        myFFT(Fn, Fn);
        plt.plotData(Fn, MOD2, 1, exposure/(3*row*column), ("beam_diffraction_"+to_string(i)+".jpg").c_str(), 1, 0, 1, 0);
      }
      myCuFree(Fn);
      myCuFree(planeWave);
    }

    void plotResults(){
      plt.plotData(objectWave, HSV, 0, 1, "recon_object_wave", 0, 0, 1, "recon_object_wave");
      plt.plotData(objectWave, HSV, 0, 1, "recon_phase", 0, 0, 1, "recon_phase");
      plt.plotData(objectWave, MOD2, 0, 1, "recon_intensity", 0, 0, 1, 0);
      myFFT(objectWave, objectWave);
      //plt.plotComplex(objectWave, MOD, 1, sqrt(exposure/(30*row*column)), "obj_freq",1,0,1);
      plt.plotData(objectWave, MOD2, 1, exposure/(9*row*column), "obj_freq.jpg", 1, 0, 1, 0);
      plt.plotData(probeWave, HSV, 0, 1, "recon_pupil_wave", 0, 0, 1, "recon_pupil_wave");
      plt.plotData(pupilpatternWave, HSV, 0, 1, "recon_probe_wave", 0, 0, 1, "recon_probe_wave");
      cudaConvertFO(objectWave);
      myCuDMalloc(complexFormat, lowres, (row/3)*(column/3));
      resize_cuda_image(row/3, column/3);
      crop(objectWave, lowres, row, column);
      cudaConvertFO(lowres, lowres, 1./(row*column));
      plt.init(row/3, column/3);
      init_fft(row/3, column/3);
      myIFFT(lowres, lowres);
      plt.plotData(lowres, HSV, 0, 1, "recon_lowres", 0, 0, 1, "recon_lowres");
    }

    void readData() override {
      if(runSim){ initPupilAndObject(); createPattern(); } else { readPattern(); }
      gratingCalib();
    }
    void initData() override { if(doIteration) initIteration(); }
    void saveResults() override { if(doIteration){ plotEachBeam(); plotResults(); } }

    void iterate() override {
      if(!doIteration) return;
      Real norm = 1./sqrt(row*column);
      // Allocate block buffers
      myCuDMalloc(complexFormat, esw, row*column);
      myCuDMallocClean(complexFormat, objectWave_prev, row*column);
      myCuDMallocClean(complexFormat, probe_prev, row*column);
      myCuDMalloc(complexFormat, probestep, row*column);
      myCuDMalloc(Real, split_mask_tmp, (row/split)*(column/split));
      myCuDMalloc(complexFormat, objeff, row*column);
      resize_cuda_image(row/split, column/split);
      linearConst(split_mask_tmp, split_mask_tmp, 0, 1);
      myCuDMalloc(Real, split_mask, row*column);
      resize_cuda_image(row, column);
      pad(split_mask_tmp, split_mask, row/split, column/split);
      myCuFree(split_mask_tmp);
      // Pre-normalize pattern blocks by exposure (same as ptycho.cpp createPattern)
      int update_probe_iter = 4000;
      Real objMax, probeMax;
      myCuDMalloc(Real, maxCache, row*column);
      myCuDMalloc(Real, d_norm, 2);
      myDMalloc(Real, h_norm, 2);

      Real probeStepSize = 1.;
      Real tk = 0.5+sqrt(1.25);
      Real tkp1;
      Real tkp1probe;
      Real tkprobe = 0.5+sqrt(1.25);
      int vidhandle_object;
      if(saveVideoEveryIter){
        vidhandle_object = plt.initVideo("recon_object.mp4",24, 1, online);
        plt.toVideo = -1;
      }
      Real stepsize = 0.05;
      cudaConvertFO(ratios[4]);
      //linearConst(ratios[4], ratios[4], stepsize, 1-stepsize);
      power(ratios[4], ratios[4], stepsize);
      //logorithm(ratios[4], ratios[4], stepsize, 0);
      rect spt;
      spt.startx = spt.starty = row/3;
      spt.endx = spt.endy = row*2/3;
      myCuDMalloc(rect, d_spt, 1);
      myMemcpyH2D(d_spt, &spt, sizeof(rect));
      createMask(ratios[4], d_spt, 1);
      myCuFree(d_spt);

      plt.plotData(ratios[4], REAL, 1, 1, "reg_term", 0, 0, 1, 0);

      getMod2(maxCache, grating);
      Real gratingMax = findMax(maxCache);
      fmt::println("grating Max: {}", gratingMax);
      myCuDMalloc(complexFormat, zernikeCrop, pupilSize*pupilSize);
      void* zernike = zernike_init(pupilSize, 40, 0); //40 is already high enough for modelling complex beams
      myCuDMalloc(Real, pupilSupport, pupilSize*pupilSize);
      resize_cuda_image(pupilSize, pupilSize);
      createCircleMask(pupilSupport, Real(pupilSize+1)/2, Real(pupilSize+1)/2, Real(pupilSize)/2);
      resize_cuda_image(row, column);
      bool dozernike;
      if(isFresnel || cancelFresnel) {
        propagate_esw.multiplyFresnelPhase(pupilpatternWave);
      }
      for(int iter = 0; iter < nIter; iter++){
        if(checkCancel()) break;
        // Forward: compute exit wave and FFT
        dozernike = iter < zernikeIter && iter%1==0;
        getMod2(maxCache, pupilpatternWave);
        findMax(maxCache, row*column ,d_norm);
        getMod2(maxCache, objectWave);
        multiply(maxCache, maxCache, masksum);
        findMax(maxCache, row*column, d_norm+1);
        myMemcpyD2H(h_norm, d_norm, 2*sizeof(Real));
        probeMax = h_norm[0];
        objMax = h_norm[1];
        applyThreshold(objectWave, objectWave, sqrt(objMax));
        resize_cuda_image(row,column);
        myMemcpyD2H(h_norm, d_norm, sizeof(Real));
        Real sf = pow(probeMax/objMax, 0.25);
        applyNorm(objectWave, sf);
        applyNorm(objectWave_prev, sf);
        resize_cuda_image(row,column);
        applyNorm(pupilpatternWave, 1./sf);
        applyNorm(probe_prev, 1./sf);
        applyNorm(probeWave, 1./sf);
        objMax = probeMax = sqrt(objMax*probeMax);
        multiply(esw, pupilpatternWave, objectWave);
        if(iter == nIter-1) plt.plotData(esw, HSV, 0, 1, "recon_esw", 0, 0, 1, "recon_esw");
        myFFT(esw,esw);
        if(iter == nIter-1) plt.plotData(esw, MOD2, 1, exposure/(row*column), "recon_pattern.jpg", 1, 0, 1, 0);
        applyModAccurateSub(esw, pattern, beamstop, norm, norm);
        myIFFT(esw,esw);
        if(iter < update_probe_iter) {
          updateObject(objectWave, pupilpatternWave, esw, UpdateParams{.alpha = (Real)alpha, .beta = (Real)beta, .sigma = (Real)sigma, .mod2maxProbe = probeMax});
        }else {
          //update probe
          clearCuMem(probestep, row*column*sizeof(complexFormat));
          updateObjectAndProbeStep(objectWave, pupilpatternWave, probestep, esw, UpdateParams{.alpha = (Real)alpha, .beta = (Real)beta, .sigma = (Real)sigma, .mod2maxProbe = probeMax, .mod2maxObj = objMax, .objectStepsize = 0.5, .probeStepsize = probeStepSize});
          if(isFresnel || cancelFresnel) propagate_esw.removeFresnelPhase(probestep);
          propagate_pupil.angularSpectrumPropagateReverse(probestep, probestep);
          if(cancelFresnel) {
            propagate_complete.multiplyFresnelPhase(probestep);
          }
          applyNorm(probestep, -1);
          updateObject(probeWave, grating, probestep, UpdateParams{.alpha = (Real)alpha, .beta = (Real)beta, .sigma = (Real)sigma, .mod2maxProbe = gratingMax});
          //regularize probe
          resize_cuda_image(pupilSize, pupilSize);
          crop(probeWave, zernikeCrop, row, column);
          if(dozernike){
            zernike_compute(zernike, zernikeCrop, Real(pupilSize-1)/2, Real(pupilSize-1)/2, Real(pupilSize)/2, 5e-4*sqrt(I2));
            zernike_reconstruct(zernike, zernikeCrop, Real(pupilSize)/2);
          }else{
            applyMask(zernikeCrop, pupilSupport);
          }
          resize_cuda_image(row, column);
          pad(zernikeCrop, probeWave, pupilSize, pupilSize);
          if(iter == zernikeIter - 1) {
            plt.plotData(probeWave, HSV, 0, 0.5, "probe_after_zernike", 0, 0, 1, "probe_after_zernike");
          }
          multiply(pupilpatternWave, probeWave, grating);
          if(cancelFresnel) {
            propagate_complete.removeFresnelPhase(pupilpatternWave);
          }
          propagate_pupil.angularSpectrumPropagate(pupilpatternWave, pupilpatternWave);
          if(isFresnel||cancelFresnel) propagate_esw.multiplyFresnelPhase(pupilpatternWave);
        }

        //Regularize object
        if(0){
          myFFT(objectWave,objectWave);
          applyNorm(objectWave, 1./(row*column));
          multiply(objectWave , objectWave, ratios[4]);
          //regularize(objectWave, sqrt(objMax/(row*column))*1e-4);
          myIFFT(objectWave,objectWave);
        }
        if(1){
          if(iter < 1000){
            FISTA_step(objectWave, objectWave, 0.2*sqrt(I2), NULL);
            //FISTA(objectWave, objectWave, 0.2*sqrt(I2), 1, NULL);
          }else
            FISTA_step(objectWave, objectWave, 0.05*sqrt(I2), NULL);
        //FISTA_step(objectWave, objectWave, 0.02, NULL);
        //L2_step(objectWave, objectWave, 0.1, NULL);
        }

        if(mPIE > iter){ //momentum update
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
        if(saveVideoEveryIter && iter % saveVideoEveryIter == 0) {
          plt.toVideo = vidhandle_object;
          plt.plotData(objectWave, HSV, 0, 1, ("recon_object_"+to_string(iter)).c_str(), 0, 0, 1, ("recon_object_"+to_string(iter)).c_str());
          //plt.plotComplexColor(pupilpatternWave, 0, 1, ("recon_probe_"+to_string(iter)).c_str());
          plt.toVideo = -1;
        }

      }
      if(runSim){
        resize_cuda_image(row, column);
        multiplyConj(objeff, objeff, objectWave_t);
        plt.plotData(objeff, HSV, 0, 1, "phase_shift", 0, 0, 1, "phase_shift");
        complexFormat sum = findSum(objeff);
        sum /= cabs(sum);
        applyNorm(objectWave_t, sum);
        plt.plotData(objectWave_t, HSV, 0, 1, "input_object_wave", 0, 0, 1, "input_object_wave");
      }
      fmt::println("Iterations complete.");
      if(saveVideoEveryIter){
        plt.saveVideo(vidhandle_object);
      }
      myCuFree(esw);
    }
};

std::unique_ptr<ReconJob> buildSsptycho(const char* configfile){
  auto job = std::make_unique<ssptycho>(configfile);
  job->warnOutOfScope(JobScope::ScopePtycho);
  return job;
}
