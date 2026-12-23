#include <cmath>
#include <complex.h>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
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

class stripedptycho : public ReconJob{
  public:
    ~stripedptycho(){
      if(objectWave) myCuFree(objectWave);
      if(objectWave_t) myCuFree(objectWave_t);
      if(pupilpatternWave_t) myCuFree(pupilpatternWave_t);
      if(pupilpatternWave) myCuFree(pupilpatternWave);
      if(pattern) myCuFree(pattern);
      if(masksum) myCuFree(masksum);
      for(Real* p : patterns) if(p) myCuFree(p);
      patterns.clear();
      if(pw_temp) myCuFree(pw_temp);
      if(maskR_temp) myFree(maskR_temp);
      if(mask_temp) myCuFree(mask_temp);
    }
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
    complexFormat* pupilpatternWave = 0;
    
    complexFormat* pw_temp = 0;
    Real* maskR_temp = 0;
    complexFormat* mask_temp = 0;

    complexFormat* grating = 0;
    complexFormat* probeWave = 0;
    int nPeaks = 0;
    Real* peakEnergies = 0;
    std::vector<PeakPos> peaks;
    std::vector<Real> energies;
    std::vector<Real*> ratios;

    Real* pattern = 0;
    std::vector<Real*> patterns;
    void* devstates = 0;

    Real bin1 = 20.0;            // beam 1 signed frequency-bin position (k-space)
    Real bin2 = -20.0;           // beam 2 signed frequency-bin position (k-space)
    Real ampRatio = 1.;          // beam 2 / beam 1 amplitude ratio
    Real delayPhase0 = 0.0;       // initial delay phase (rad)
    int nDelay = 8;               // number of delay steps


    stripedptycho(const char* configfile):ReconJob(configfile){
      propagate_pupil.distance = dpupil;
      propagate_complete.lambda = propagate_esw.lambda = propagate_pupil.lambda = lambda;
      propagate_complete.distance = d+dpupil;
      propagate_esw.distance = d;
      propagate_esw.pixelsize = pixelsize;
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
      
      pw_temp = (complexFormat*)memMngr.borrowCache(row*column*sizeof(complexFormat));
      maskR_temp = (Real*)ccmemMngr.borrowCache(row*column*sizeof(Real));
      mask_temp = (complexFormat*)memMngr.borrowCache(row*column*sizeof(complexFormat));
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

    void recoverGrating(){
      nPeaks = peaks.size();
      if(nPeaks == 0) return;

      resize_cuda_image(row, column);
      myCuMallocClean(complexFormat, grating, row*column);
      myMalloc(Real, peakEnergies, nPeaks);

      Real totalE = 0;
      for(int i = 0; i < nPeaks; i++) totalE += energies[i];
      for(int i = 0; i < nPeaks; i++){
        peakEnergies[i] = sqrt(energies[i]/totalE);
        fmt::println("peak {} = {:f}", i, energies[i]);
      }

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

    void allocateMasksum(){
      buildStripedPupil(0.0);
      propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t);
      
      myCuMalloc(Real, masksum, row*column);
      getMod2(masksum, pupilpatternWave_t);
      bitMap(masksum, masksum, findMax(masksum)/1000);
      
      plt.init(row, column, outputDir);
      plt.plotData(pupilpatternWave_t, HSV, 0, 1, "init_probe_wave.jpg", 0, 0, 1, "init_probe_wave.jpg");
      plt.plotData(masksum, MOD, 0, 1, "masksum.jpg", 0, 0, 0, 0);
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
      resize_cuda_image(row, column);
      plt.init(row, column, outputDir);
      plt.plotData(objectWave_t, HSV, 0, 1, "input_object_wave", 0, 0, 1, "input_object_wave");
      init_fft(row, column);
    }

    void buildStripedPupil(Real phi){
      createPlaneWave(pw_temp, 0.0, bin2, ampRatio);
      applyNorm(pw_temp, complexFormat(cos(phi), sin(phi)));
      createPlaneWave(pupilpatternWave_t, 0.0, bin1, 1.0);
      add(pupilpatternWave_t, pw_temp);
      
      createCircleMask(maskR_temp, row>>1, column>>1, pupilSize/2);
      extendToComplex(maskR_temp, mask_temp);
      multiply(pupilpatternWave_t, pupilpatternWave_t, mask_temp);
    }

    void simulate(){
      fmt::println("striped params: bin1={:.0f}, bin2={:.0f}, ampRatio={:.3f}, nDelay={}",
                   bin1, bin2, ampRatio, nDelay);
      resize_cuda_image(row, column);
      
      buildStripedPupil(delayPhase0);
      myFFT(pupilpatternWave_t, pupilpatternWave_t);
      getMod2(pattern, pupilpatternWave_t, exposure/(row*column));
      cudaConvertFO(pattern);
      
      std::string gratingsBase = fmt::format("{}", std::string(pupil.Pattern));
      if(gratingsBase.size() > 4 && gratingsBase.substr(gratingsBase.size()-4) == ".bin") {
        gratingsBase = gratingsBase.substr(0, gratingsBase.size()-4);
      }
      plt.saveFloat(pattern, gratingsBase.c_str());
      
      Real maxVal = findMax(pattern);
      if(maxVal > 0) applyNorm(pattern, 1.0/maxVal);
      plt.plotData(pattern, MOD, 0, 1, "gratings.png", 0, 0, 0, 0);

      patterns.resize(nDelay);
      for(int s = 0; s < nDelay; s++){
        if(!patterns[s]) myCuMalloc(Real, patterns[s], row*column);
      }
      myCuDMalloc(complexFormat, Fn_sim, row*column);
      
      fmt::println("--- delay series: {} patterns, phi = delayPhase0 + 2*pi*s/nDelay ---", nDelay);
      for(int s = 0; s < nDelay; s++){
        Real phi = delayPhase0 + 2.0*M_PI*s/nDelay;
        buildStripedPupil(phi);
        propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t);
        std::string nameBuf = fmt::format("{}_{:03d}", std::string(common.Pattern), s);
        
        multiply(Fn_sim, pupilpatternWave_t, objectWave_t);
        if(isFresnel || cancelFresnel) propagate_esw.multiplyFresnelPhase(Fn_sim);
        myFFT(Fn_sim, Fn_sim);
        
        getMod2(patterns[s], Fn_sim, exposure/(row*column));
        cudaConvertFO(patterns[s]);
        
        if(simCCDbit) ccdRecord(patterns[s], patterns[s], noiseLevel, devstates);
        plt.saveFloat(patterns[s], nameBuf.c_str());
        plt.plotData(patterns[s], MOD, 0, 1, nameBuf.c_str(), 1, 0, 1, 0);
        cudaConvertFO(patterns[s], patterns[s], 1./exposure);  // un-shift + rescale for constraint (same as ssptycho:236)
      }
      myCuFree(Fn_sim);
      fmt::println("striped patterns written to {}", outputDir);
    }

    void readPattern(){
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

    void readPatterns(){
      // Read first pattern to get actual dimensions (use temporary large buffer)
      std::string nameBuf0 = fmt::format("{}_{:03d}", std::string(common.Pattern), 0);
      int r, c;
      Real* tmpBuf = (Real*)memMngr.borrowCache(4096*4096*sizeof(Real));  // generous temp buffer
      readImage((outputDir + nameBuf0 + ".bin").c_str(), r, c, tmpBuf);
      row = r; column = c;
      
      resolution = lambda*d/pixelsize/row;
      allocateMem();
      resize_cuda_image(row, column);
      init_fft(row, column);
      plt.init(row, column, outputDir);
      
      patterns.resize(nDelay);
      for(int s = 0; s < nDelay; s++){
        if(!patterns[s]) myCuMalloc(Real, patterns[s], row*column);
        std::string nameBuf = fmt::format("{}_{:03d}", std::string(common.Pattern), s);
        readImage((outputDir + nameBuf + ".bin").c_str(), row, column, patterns[s]);
        cudaConvertFO(patterns[s], patterns[s], 1./exposure);  // saved .bin is shifted at display scale; convert to unshifted constraint scale
      }
      fmt::println("read {} delay patterns ({}x{}) from {}", nDelay, row, column, outputDir);
    }

    void createPattern(const char* name){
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
      plt.saveFloat(pattern, name);
      plt.plotData(pattern, MOD, 0, 1, name, 1, 0, 1, 0);
      cudaConvertFO(pattern,pattern,1./exposure);
      myCuFree(Fn);
    }

    void gratingCalib(){
      Real* spots = readImage((string(outputDir) + pupil.Pattern).c_str(), row, column);
      resize_cuda_image(row, column);
      auto rawpeaks = findPeaks(spots, 100);
      energies = getPeakEnergies(spots, rawpeaks, 100);
      peaks = refinePeaks(spots, rawpeaks, 100.0);
      Real epsilon = 1.0/row;
      ratios = createPeakGauss(rawpeaks, energies, epsilon);
      if(verbose > 5)
      for(uint i = 0; i < ratios.size(); i++){
        plt.plotData(ratios[i], MOD, 0, 1, ("peak_lorentzian_"+to_string(i)).c_str(), 0, 0, 1, 0);
        myCuFree(ratios[i]);
      }
      myCuFree(spots);
      recoverGrating();
    }

    void plotEachBeam(){
      if(nPeaks == 0) return;
      myCuDMalloc(complexFormat, Fn, row*column);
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
      if(runSim){ initPupilAndObject(); simulate(); } else { readPatterns(); }
    }
    void initData() override { if(doIteration){ gratingCalib(); allocateMasksum(); } }
    void saveResults() override {}

    void iterate(){
      if(!doIteration) return;
      Real norm = 1./sqrt(row*column);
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
      int update_probe_iter = 4000;
      Real objMax, probeMax;
      myCuDMalloc(Real, maxCache, row*column);
      myCuDMalloc(Real, d_norm, 2);
      myDMalloc(Real, h_norm, 2);

      Real tk = 0.5+sqrt(1.25);
      Real tkp1;
      int vidhandle_object;
      if(saveVideoEveryIter){
        vidhandle_object = plt.initVideo("recon_object.mp4",24, 1, online);
        plt.toVideo = -1;
      }
      
      myCuDMalloc(Real, diff2_resid, row*column);

      if((int)patterns.size() < nDelay){
        fmt::println("iterate: patterns[] not populated (run simulate() first); {} of {} delays", (int)patterns.size(), nDelay);
        return;
      }
      resize_cuda_image(row, column);
      random(objectWave, devstates);
      I2 = findSum(patterns[0])/(row*column);

      for(int iter = 0; iter < nIter; iter++){
        checkCancel();
        bool computeResidual = (iter % 100 == 0 || iter == nIter - 1);
        Real err_sum = 0;
        for(int s = 0; s < nDelay; s++){
          Real phi = delayPhase0 + 2.0*M_PI*s/nDelay;
          buildStripedPupil(phi);
          propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t);

          getMod2(maxCache, pupilpatternWave_t);
          Real probeMax = findMax(maxCache);

          multiply(esw, pupilpatternWave_t, objectWave);
          myFFT(esw, esw);
          
          if(computeResidual){
            getMod2(diff2_resid, esw);
            applyNorm(diff2_resid, 1.0/(row*column));
            addRemoveOE(diff2_resid, diff2_resid, patterns[s], -1);
            power(diff2_resid, diff2_resid, 2);
            err_sum += findSum(diff2_resid)/(row*column);
          }
          
          applyModAccurateSub(esw, patterns[s], beamstop, norm, norm);
          myIFFT(esw, esw);
          
          updateObject(objectWave, pupilpatternWave_t, esw, UpdateParams{.alpha = (Real)alpha, .beta = (Real)beta, .sigma = (Real)sigma, .mod2maxProbe = probeMax});
        }
        if(computeResidual){
          fmt::println("iter {}: residual = {:.6e}", iter, err_sum / nDelay);
        }
        
        if(iter < 1000){
          FISTA_step(objectWave, objectWave, 0.1*sqrt(I2), NULL);
        }else{
          FISTA_step(objectWave, objectWave, 0.02*sqrt(I2), NULL);
        }
        if(mPIE > iter){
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
        }
        if(saveVideoEveryIter && iter % saveVideoEveryIter == 0){
          plt.toVideo = vidhandle_object;
          plt.plotData(objectWave, HSV, 0, 1, ("recon_object_"+to_string(iter)).c_str(), 0, 0, 1, ("recon_object_"+to_string(iter)).c_str());
          plt.toVideo = -1;
        }
      }
      
      fmt::println("Plotting reconstructed patterns...");
      resize_cuda_image(row, column);  // ensure correct dimensions after iteration
      for(int s = 0; s < nDelay; s++){
        Real phi = delayPhase0 + 2.0*M_PI*s/nDelay;
        buildStripedPupil(phi);
        propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t);
        multiply(esw, pupilpatternWave_t, objectWave);
        myFFT(esw, esw);
        
        // Plot complex esw with MOD2 + isFrequency=1 (same as ssptycho:384)
        std::string patName = fmt::format("recon_pattern_final_{:03d}", s);
        plt.plotData(esw, MOD2, 1, exposure/(row*column), patName.c_str(), 1, 0, 1, 0);
      }
      
      resize_cuda_image(row, column);
      plt.plotData(objectWave, HSV, 0, 1, "striped_recon_object", 0, 0, 1, "striped_recon_object");
      fmt::println("Iterations complete.");
      if(saveVideoEveryIter){
        plt.saveVideo(vidhandle_object);
      }
      myCuFree(esw);
    }
};

std::unique_ptr<ReconJob> buildStripedPtycho(const char* configfile){
  auto job = std::make_unique<stripedptycho>(configfile);
  job->warnOutOfScope(JobScope::ScopePtycho);
  return job;
}
