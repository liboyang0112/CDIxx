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

class stripedptycho : public readConfig{
  public:
    ~stripedptycho(){
      // Free all device buffers allocated in allocateMem() and simulate().
      if(objectWave) myCuFree(objectWave);
      if(objectWave_t) myCuFree(objectWave_t);
      if(pupilpatternWave_t) myCuFree(pupilpatternWave_t);
      if(pupilpatternWave) myCuFree(pupilpatternWave);
      if(pattern) myCuFree(pattern);
      if(masksum) myCuFree(masksum);
      // Free delay-pattern device buffers allocated in simulate().
      for(Real* p : patterns) if(p) myCuFree(p);
      patterns.clear();
      // Free pre-allocated buffers for buildStripedPupil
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
    complexFormat* pupilpatternWave = 0; // Structured probe at sample plane
    
    // Pre-allocated buffers for buildStripedPupil (used inside iterate() loop)
    complexFormat* pw_temp = 0;
    Real* maskR_temp = 0;
    complexFormat* mask_temp = 0;

    // Grating-based probe members
    complexFormat* grating = 0;          // Grating pattern in pupil plane
    complexFormat* probeWave = 0;        // Probe wave at sample plane (plane wave * grating)
    int nPeaks = 0;                      // Number of detected peaks
    Real* peakEnergies = 0;              // Peak energies (converted to amplitude)
    std::vector<PeakPos> peaks;          // Refined peak positions (normalized)
    std::vector<Real> energies;          // Peak energies
    std::vector<Real*> ratios;

    Real* pattern = 0; // Measured single-shot pattern
    // Striped (delay-scan): one measured/simulated diffraction pattern per delay step.
    // patterns[s] corresponds to delay phase phi_s = delayPhase0 + 2*pi*s/nDelay.
    std::vector<Real*> patterns;
    void* devstates = 0;

    // Striped (delay-scan) illumination parameters — assumed as class members (no config section).
    // The two beams are set DIRECTLY by their frequency-domain positions (the signed k-space /
    // FFT bin offsets you read off the diffraction pattern), not by tilt angles:
    //   fx_i = bin_i / (resolution*column)  [cycles/um],   kx_i = 2*pi*fx_i.
    Real bin1 = 100.0;            // beam 1 signed frequency-bin position (k-space)
    Real bin2 = -100.0;           // beam 2 signed frequency-bin position (k-space)
    Real ampRatio = 0.7;          // beam 2 / beam 1 amplitude ratio
    Real delayPhase0 = 0.0;       // initial delay phase (rad)
    int nDelay = 8;               // number of delay steps


    stripedptycho(const char* configfile):readConfig(configfile){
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
      
      // Pre-allocate buffers for buildStripedPupil (used in allocateMasksum, simulate, iterate)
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

    // Allocate masksum for mPIE without overwriting the striped pupil.
    void allocateMasksum(){
      // Build a representative striped pupil (phi=0) and propagate to object plane.
      buildStripedPupil(0.0);
      propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t);
      
      myCuMalloc(Real, masksum, row*column);
      getMod2(masksum, pupilpatternWave_t);  // intensity in object plane
      bitMap(masksum, masksum, findMax(masksum)/1000);
      
      // Plot initial probe and pupil (normally done in initIteration)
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
      // Plot object
      resize_cuda_image(row, column);
      plt.init(row, column, outputDir);
      plt.plotData(objectWave_t, HSV, 0, 1, "input_object_wave", 0, 0, 1, "input_object_wave");
      init_fft(row, column);
      // Striped ptychography: the pupil-image load + cancelFresnel resampling + propagation
      // are replaced by the two-beam striped probe built per delay step in simulate().
    }

    // Striped (delay-scan) illumination parameters — assumed as class members (no config section).
    // Build the two-beam striped pupil (pupil plane) into pupilpatternWave_t:
    //   E(x,y) = W(x,y) * [ a1*exp(i k1 x) + a2*exp(i k2 x + i phi) ],   k_i = 2*pi*bin_i/(resolution*column)
    // The beams are set by their frequency-domain bin positions bin1/bin2 (read off the
    // frequency domain), so no tilt angle is needed. The delay phase phi rides on beam 2.
    // NOTE: Uses pre-allocated buffers pw_temp, maskR_temp, mask_temp from iterate().
    void buildStripedPupil(Real phi){
      createPlaneWave(pw_temp, 0.0, bin2, ampRatio);              // beam 2 at column bin2
      applyNorm(pw_temp, complexFormat(cos(phi), sin(phi)));      // delay phase e^{i phi}
      createPlaneWave(pupilpatternWave_t, 0.0, bin1, 1.0);        // beam 1 at column bin1 (overwrite)
      add(pupilpatternWave_t, pw_temp);                           // pupil = beam1 + beam2 * e^{i phi}
      
      // Apply the circular pupil aperture: zero outside radius pupilSize/2.
      createCircleMask(maskR_temp, row>>1, column>>1, pupilSize/2);
      extendToComplex(maskR_temp, mask_temp);
      multiply(pupilpatternWave_t, pupilpatternWave_t, mask_temp);
    }

    // Delay-scan simulation: beam-angle diagnostic (centered k-space) + one diffraction
    // pattern per delay phase, via ssptycho's createPattern (fft shift = cudaConvertFO).
    void simulate(){
      fmt::println("striped params: bin1={:.0f}, bin2={:.0f}, ampRatio={:.3f}, nDelay={}",
                   bin1, bin2, ampRatio, nDelay);
      resize_cuda_image(row, column);
      // --- Beam-angle diagnostic: FFT the pupil, center the spectrum, locate the two beams ---
      buildStripedPupil(delayPhase0);
      myFFT(pupilpatternWave_t, pupilpatternWave_t);
      getMod2(pattern, pupilpatternWave_t, exposure/(row*column));   // scale like createPattern so the fiducial plot is not saturated
      cudaConvertFO(pattern);   // center the spectrum (fft shift)
      int cr = row/2, cc = column/2;
      // The beam diagnostic only needs the center row of the centered spectrum, so D2H just
      // that one row (column Reals) — not the full image. No image-scale host transfer.
      myDMalloc(Real, h_row, column);
      myMemcpyD2H(h_row, pattern + (size_t)cr*column, column*sizeof(Real));
      int c1 = -1, c2 = -1; Real v1 = -1, v2 = -1;
      for(int c = 0; c < column; c++){
        if(abs(c - cc) < 30) continue;             // skip DC neighborhood
        Real v = h_row[c];
        if(v > v1){ v1 = v; c1 = c; }
      }
      if(c1 >= 0){
        for(int c = 0; c < column; c++){
          if(abs(c - cc) < 30) continue;
          if(abs(c - c1) < 40) continue;           // require beam separation
          Real v = h_row[c];
          if(v > v2){ v2 = v; c2 = c; }
        }
      }
      auto reportBeam = [&](int c, Real v, const char* label){
        if(c < 0){ fmt::println("{}: not found", label); return; }
        Real sb = c - cc;
        Real fx = sb/(resolution*column);   // transverse spatial frequency (cycles/um)
        fmt::println("{}: col {} (signed bin {}) -> fx {:+.4f} cycles/um, intensity {:.4f}", label, c, (int)sb, fx, v);
      };
      reportBeam(c1, v1, "beam peak 0");
      reportBeam(c2, v2, "beam peak 1");
      fmt::println("expected beam cols: {} and {}",
                   (int)lround(bin1 + cc),
                   (int)lround(bin2 + cc));
      myFree(h_row);

      // Fiducial (object-free) detector pattern: what the detector collects in the
      // fiducial run — the far field of the striped illumination with NO object in the
      // beam. This is the centered MOD2 field just FFT'd above; save it as gratings.png
      // (mirrors ssBeam's "gratings"). Plot args match createPattern's pattern save.
      plt.plotData(pattern, MOD, 0, 1, "gratings.png", 1, 0, 1, 0);

      // --- Delay scan: diffraction pattern per delay phase ---
      fmt::println("--- delay series: {} patterns, phi = delayPhase0 + 2*pi*s/nDelay ---", nDelay);
      for(int s = 0; s < nDelay; s++){
        Real phi = delayPhase0 + 2.0*M_PI*s/nDelay;
        buildStripedPupil(phi);                                                       // pupil plane
        propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t); // -> object plane
        char nameBuf[160];
        snprintf(nameBuf, sizeof(nameBuf), "%s_%03d", string(common.Pattern).c_str(), s);
        createPattern(nameBuf);
        // Snapshot this delay's pattern for the delay-scan reconstruction (iterate()).
        // Single device-to-device copy — no host round trip.
        if((int)patterns.size() < nDelay) patterns.resize(nDelay);
        if(!patterns[s]) myCuMalloc(Real, patterns[s], row*column);
        myMemcpyD2D(patterns[s], pattern, row*column*sizeof(Real));
      }
      fmt::println("striped patterns written to {}", outputDir);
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
      cudaConvertFO(pattern);   // center the spectrum (fft shift)
      if(simCCDbit) ccdRecord(pattern, pattern, noiseLevel, devstates);
      plt.saveFloat(pattern, name);
      plt.plotData(pattern, MOD, 0, 1, name, 1, 0, 1, 0);
      cudaConvertFO(pattern,pattern,1./exposure);
      myCuFree(Fn);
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

    // Striped (delay-scan) reconstruction. The iteration framework is the same as ssptycho's
    // rPIE loop (outer iteration, updateObject, FISTA), with ONE addition: a second (inner)
    // loop over the multiple diffraction patterns. Each inner step rebuilds the striped probe
    // at that delay's phase phi_s, propagates it to the object plane, forms ESW = probe x object,
    // constrains its spectrum to patterns[s], and updates the object. The beam (bin1/bin2/
    // ampRatio) is held FIXED — no probe refinement, no grating/zernike term.
    void iterate(){
      Real norm = 1./sqrt(row*column);
      // Allocate block buffers (same as ssptycho)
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

      Real tk = 0.5+sqrt(1.25);
      Real tkp1;
      int vidhandle_object;
      if(saveVideoEveryIter){
        vidhandle_object = plt.initVideo("recon_object.mp4",24, 1, online);
        plt.toVideo = -1;
      }
      
      // Pre-allocate residual computation buffer (avoid repeated alloc/free in loop)
      myCuDMalloc(Real, diff2_resid, row*column);

      if((int)patterns.size() < nDelay){
        fmt::println("iterate: patterns[] not populated (run simulate() first); {} of {} delays", (int)patterns.size(), nDelay);
        return;
      }
      // Initialize the reconstruction object (random) — ssptycho does this in initIteration().
      resize_cuda_image(row, column);
      random(objectWave, devstates);
      I2 = findSum(patterns[0])/(row*column);

      for(int iter = 0; iter < nIter; iter++){
        // ---- inner loop: cycle over the multiple (delay) diffraction patterns ----
        bool computeResidual = (iter % 100 == 0 || iter == nIter - 1);
        Real err_sum = 0;
        for(int s = 0; s < nDelay; s++){
          Real phi = delayPhase0 + 2.0*M_PI*s/nDelay;
          buildStripedPupil(phi);                                                            // pupil plane, fixed beam
          propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t);  // -> object plane

          getMod2(maxCache, pupilpatternWave_t);
          Real probeMax = findMax(maxCache);

          multiply(esw, pupilpatternWave_t, objectWave);        // ESW = probe(delay s) x object
          myFFT(esw, esw);
          
          if(computeResidual){
            getMod2(diff2_resid, esw);  // |FFT(esw)|^2 (Real*)
            applyNorm(diff2_resid, 1.0/(row*column));  // match patterns[s] scaling
            
            // Compute difference and zero out overexposed pixels (same as multi_ptycho:665-668)
            addRemoveOE(diff2_resid, diff2_resid, patterns[s], -1);
            power(diff2_resid, diff2_resid, 2);  // square the difference (always positive)
            err_sum += findSum(diff2_resid)/(row*column);
          }
          
          applyModAccurateSub(esw, patterns[s], beamstop, norm, norm);   // constrain to pattern s
          myIFFT(esw, esw);  // back to object plane for updateObject
          
          updateObject(objectWave, pupilpatternWave_t, esw, UpdateParams{.alpha = (Real)alpha, .beta = (Real)beta, .sigma = (Real)sigma, .mod2maxProbe = probeMax, .objectStepsize = 0.1});
        }
        if(computeResidual){
          fmt::println("iter {}: residual = {:.6e}", iter, err_sum / nDelay);
        }
        
        // ---- object regularization (once per outer iteration, same as ssptycho) ----
        if(iter < 1000){
          FISTA_step(objectWave, objectWave, 0.2*sqrt(I2), NULL);
        }else{
          FISTA_step(objectWave, objectWave, 0.05*sqrt(I2), NULL);
        }
        // ---- mPIE momentum update (ssptycho :440-450) ----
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
      // Plot reconstructed patterns for all delays (after iteration completes)
      fmt::println("Plotting reconstructed patterns...");
      for(int s = 0; s < nDelay; s++){
        Real phi = delayPhase0 + 2.0*M_PI*s/nDelay;
        buildStripedPupil(phi);
        propagate_pupil.angularSpectrumPropagate(pupilpatternWave_t, pupilpatternWave_t);
        multiply(esw, pupilpatternWave_t, objectWave);
        myFFT(esw, esw);
        // Plot complex esw in detector plane with MOD2 mode (matches ssptycho:384)
        char patName[160];
        snprintf(patName, sizeof(patName), "recon_pattern_final_%03d", s);
        plt.plotData(esw, MOD2, 1, exposure/(row*column), patName, 1, 0, 1, 0);
      }
      
      // Final reconstructed object (amplitude + phase), for quick visual verification.
      resize_cuda_image(row, column);
      plt.plotData(objectWave, HSV, 0, 1, "striped_recon_object", 0, 0, 1, "striped_recon_object");
      fmt::println("Iterations complete.");
      if(saveVideoEveryIter){
        plt.saveVideo(vidhandle_object);
      }
      myCuFree(esw);
    }
};

int main(int argc, char** argv) {
  if(argc < 2){
    fmt::println("please feed the config file");
    return 1;
  }

  stripedptycho setups(argv[1]);

  if(setups.runSim){
    setups.initPupilAndObject();
    setups.simulate();
    // Delay-scan reconstruction: same rPIE framework as ssptycho, with an inner loop over
    // the multiple (delay) diffraction patterns. Beam held fixed; only the object updates.
    if(setups.doIteration){
      // Allocate masksum for mPIE (normally done in initIteration, but we skip that to preserve striped pupil)
      setups.allocateMasksum();
      setups.iterate();
    }
  } else {
    fmt::println("runSim=false: striped ptychography currently supports simulation only");
  }

  return 0;
}
