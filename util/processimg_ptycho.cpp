// CLI entry for process_ptycho preprocessing. The logic lives in src/post_gpu/processPtycho.cc and is also
// run in-process by server.cpp; this main just forwards argv (DS_DIR DATASET OUTPUT NMERGE MODE SHIFTX SHIFTY).
#include <vector>
#include "processJob.hpp"

int main(int argc, char** argv){
  return runProcessPtycho(std::vector<std::string>(argv + 1, argv + argc));
}