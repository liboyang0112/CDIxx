// CLI entry for process_cdi preprocessing. The logic lives in src/post_gpu/processCdi.cc and is also
// run in-process by server.cpp; this main just forwards argv (DS_DIR BKG PATTERN NMERGE OUTPUT_DIR SYMMETRIC SHIFTX SHIFTY).
#include <vector>
#include "processJob.hpp"

int main(int argc, char** argv){
  return runProcessCdi(std::vector<std::string>(argv + 1, argv + argc));
}