// CLI entry for process_ssptycho preprocessing. The logic lives in src/post_gpu/processSsptycho.cc and is also
// run in-process by server.cpp; this main just forwards argv (DS_DIR BKG PATTERN GRATINGS NMERGE OUTPUT_DIR SHIFTX SHIFTY).
#include <vector>
#include "processJob.hpp"

int main(int argc, char** argv){
  return runProcessSsptycho(std::vector<std::string>(argv + 1, argv + argc));
}