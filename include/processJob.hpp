#pragma once
#include <string>
#include <vector>

// Preprocessing entry points (implemented in src/post_gpu/process*.cc). Each runs one preprocessing
// job from its positional args exactly as the web submits them, replacing the former html/ bash
// scripts: set the working directory, process, then move/copy the output files. Returns an exit code.
//
//   runProcessCdi      [DS_DIR, BKG, PATTERN, NMERGE, OUTPUT_DIR, SYMMETRIC, SHIFTX, SHIFTY]
//   runProcessPtycho   [DS_DIR, DATASET, OUTPUT, NMERGE, MODE, SHIFTX, SHIFTY]
//   runProcessSsptycho [DS_DIR, BKG, PATTERN, GRATINGS, NMERGE, OUTPUT_DIR, SHIFTX, SHIFTY]
int runProcessCdi(const std::vector<std::string>& args);
int runProcessPtycho(const std::vector<std::string>& args);
int runProcessSsptycho(const std::vector<std::string>& args);