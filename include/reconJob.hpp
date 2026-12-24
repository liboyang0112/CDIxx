#pragma once
#include <memory>
#include <string>
#include "jobControl.hpp"
#include "readConfig.hpp"

// Abstract base for every reconstruction algorithm: inherits the shared config base and
// implements the common workflow (read -> init -> iterate -> save) once in run(). Subclasses
// provide the concrete steps; termination is checked between steps and at every iteration
// boundary via checkCancel().
class ReconJob : public readConfig {
public:
  ReconJob(const char* configfile) : readConfig(configfile) {}
  virtual ~ReconJob() = default;
  // Full workflow — orchestration lives here, never in subclasses.
  // Resume: with restart=1 the subclass restores its iteration state from the
  // checkpoint (loadState); raw data is always re-read, and a failed or
  // unimplemented load falls back to a fresh initData().
  int run(){
    readData();  checkCancel();
    bool resumed = restart && loadState();
    if(!resumed) initData();
    checkCancel();
    iterate();   checkCancel();
    saveResults();
    return 0;
  }
protected:
  virtual void readData() = 0;    // read/init pupil+object or measured patterns (+ calibration)
  virtual void initData() = 0;    // object/iteration initialization (+ geometry report)
  virtual void iterate() = 0;     // iteration loop — call checkCancel() at each boundary
  virtual void saveResults() = 0; // plots, saved state, video
  // Resume hook: restore iteration state from the saved checkpoint and return
  // true; default false means the class cannot resume and always inits fresh.
  virtual bool loadState(){ return false; }
  static void checkCancel(){ if(jobctl::cancelled()) throw JobCancelled{}; }
};

// Build the reconstruction job for algo from its config file; nullptr if algo is unknown.
std::unique_ptr<ReconJob> makeReconJob(const std::string& algo, const char* configfile);

// Per-algorithm factories — each defined at the bottom of its algorithm's implementation file.
std::unique_ptr<ReconJob> buildCdi(const char* configfile);
std::unique_ptr<ReconJob> buildPtycho(const char* configfile);
std::unique_ptr<ReconJob> buildSsptycho(const char* configfile);
std::unique_ptr<ReconJob> buildMultiPtycho(const char* configfile);
std::unique_ptr<ReconJob> buildStripedPtycho(const char* configfile);
std::unique_ptr<ReconJob> buildMono(const char* configfile);
