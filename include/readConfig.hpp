/**
 * @file 	readConfig.h
 * @brief A config file header.
 * @author Boyang Li
 */

#ifndef __CDIxxCONFIG
#define __CDIxxCONFIG

// This example reads the configuration file 'example.cfg' and displays
// some of its contents.

#include <deque>
#include <memory>
#include <utility>
#include <string>
#include <vector>

#include "format.hpp"

struct CDIfiles{
  const char* Pattern = nullptr;
  const char* Intensity = nullptr;
  const char* Phase = nullptr;
  const char* restart = nullptr;
};

#define DECINT(x,y) int x = y;
#define DECBOOL(x,y) bool x = y;
#define DECREAL(x,y) double x = y;
#define DECSTR(x,y) const char* x = y;

#define INTVAR(F) \
F(beamStopSize,5)F(noiseLevel,0)F(verbose,2)F(mnistN,3)F(saveVideoEveryIter,0)

#define BOOLVAR(F) \
F(isFlip,0)F(runSim,0)F(simCCDbit,0)F(isFresnel,0)F(doIteration,0)F(useBS,0)F(restart,0)F(domnist,0)F(useEwald,0)F(useSineLens,0)

#define REALVAR(F) \
F(exposure,0)F(oversampling,0)F(lambda,0)F(d,0)F(dpupil,0)F(pixelsize,0)

#define STRVAR(F) \
F(mnistData,"data")

// Parameters looked up in the optional "cdi" config section, with a
// backward-compatible fallback to the same keys under "Job". CDI-only knobs;
// holo/frog/spectro tools that read them keep their copies under Job.
#define CDIBOOLVAR(F) \
F(dopupil,0)F(intensityModulation,1)F(saveIter,0)

#define CDIINTVAR(F) \
F(cropPattern,0)F(prtfIter, 100000)

#define CDIREALVAR(F) \
F(beamspotsize,0)F(oversampling_spt,0)F(shrinkThreshold,0)F(phaseModulation,0)

#define CDISTRVAR(F) \
F(algorithm,"1000*HIO")F(BSimage, "")

// Shared geometry knobs read by both cdi.cc and ptychoRecon.cc (oblique-beam
// correction): looked up under "Job" first, then the "ptycho" section.
#define SHAREDBOOLVAR(F) \
F(lanczos,1)

#define SHAREDREALVAR(F) \
F(tiltAngle,0)

// Parameters looked up in the optional "ptycho" config section, with a
// backward-compatible fallback to the same keys under "Job".
#define PTYCHOBOOLVAR(F) \
F(L1Norm,1)F(cancelFresnel,0)F(aniso,0)

#define PTYCHOINTVAR(F) \
F(nIter,1)F(zernikeIter, 0)F(scanx,3)F(scany,3)F(computeErrorEveryIter,0)F(mPIE,9999)

#define PTYCHOREALVAR(F) \
F(alpha,0.3)F(beta,0.5)F(sigma,1e-5)F(delta,1e-3)F(positionUncertainty,0)F(stepSize, 64)F(pupilSize, 500)

#define PTYCHOSTRVAR(F) \
F(outputDir, "./")F(distFile, "./scan.txt")

// Spectroscopy-only knobs — mono/pulseGen/testLMDB read them from "Job" (no
// dedicated block yet). Not printed for CDI/ptycho runs.
#define SPECTROBOOLVAR(F) \
F(saveLMDB,0)F(solveSpectrum,0)

#define SPECTROINTVAR(F) \
F(noiseLevel_pupil,0)F(spectrumSamplingStep,10)

#define SPECTROREALVAR(F) \
F(photoncount,1e9)

#define SPECTROSTRVAR(F) \
F(ccd_response,"/home/boyang/SharedNTFS/images/ccd_response.txt")F(spectrum,"/home/boyang/SharedNTFS/images/spectrum/spectrum_after_sample.txt")

// Holo-only knobs — holo.cc reads them from "Job". Not printed for CDI/ptycho runs.
#define HOLOBOOLVAR(F) \
F(phaseModulation_pupil,0)

#define HOLOREALVAR(F) \
F(exposurepupil,0)

// Job family scope for print()/warnOutOfScope(). The X-macro lists above ARE the
// config blocks: printing expands only the lists belonging to the running scope,
// so no separate ownership table exists.
enum JobScope : unsigned char { ScopeNone = 0, ScopeCDI = 1, ScopePtycho = 2, ScopeSpectro = 4, ScopeHolo = 8 };

class readConfig
{
public:
  BOOLVAR(DECBOOL)
  INTVAR(DECINT)
  REALVAR(DECREAL)
  STRVAR(DECSTR)
  CDIBOOLVAR(DECBOOL)
  CDIINTVAR(DECINT)
  CDIREALVAR(DECREAL)
  CDISTRVAR(DECSTR)
  SHAREDBOOLVAR(DECBOOL)
  SHAREDREALVAR(DECREAL)
  PTYCHOBOOLVAR(DECBOOL)
  PTYCHOINTVAR(DECINT)
  PTYCHOREALVAR(DECREAL)
  PTYCHOSTRVAR(DECSTR)
  SPECTROBOOLVAR(DECBOOL)
  SPECTROINTVAR(DECINT)
  SPECTROREALVAR(DECREAL)
  SPECTROSTRVAR(DECSTR)
  HOLOBOOLVAR(DECBOOL)
  HOLOREALVAR(DECREAL)
  // Streaming flag, not a config key: server sets true (runOne), CLI leaves false.
  bool online = false;
//bool configs
  CDIfiles pupil;
  CDIfiles common;
  readConfig(const char* configfile);  // throws std::runtime_error on an unreadable/malformed file
  void print(JobScope s = ScopeNone);  // ScopeNone prints every key; a scope hides keys belonging to other families
  // Warn (summary line on stderr) about keys present in the file that belong to
  // other job families — they are loaded but never read by this job type.
  void warnOutOfScope(JobScope s);
  ~readConfig(){}
private:
  // Copied config strings live here for the object's lifetime (deque elements have
  // stable addresses, so the const char* members above stay valid after the parse).
  std::deque<std::string> ownedStrings;
  std::vector<std::pair<std::string, std::string>> rawKeys;  // (section, key) as written in the file
};

class AlgoParser
{
public:
  explicit AlgoParser(const char* formula);  // throws std::invalid_argument on a malformed formula
  void restart();
  int next();  // -1 when the schedule is exhausted (unchanged)
private:
  struct Entry { int count = 0; Algorithm algo = RAAR; AlgoParser* child = nullptr; };
  explicit AlgoParser(std::vector<Entry> entries);  // internal only — nested groups
  std::vector<Entry> sched;
  std::vector<std::unique_ptr<AlgoParser>> owned;  // owns nested sub-parsers (no leaks)
  size_t cur = 0;
  int remain = 0;
};
#endif
