#include <fmt/core.h>
#include <cstdlib>
#include <stdexcept>
#include "reconJob.hpp"

int main(int argc, char** argv){
  if(argc < 2){
    fmt::println("Usage: mono_run xxx.cfg");
    return 1;
  }
  try { return buildMono(argv[1])->run(); }
  catch(const std::exception& e){
    fmt::println(stderr, "config error: {}", e.what());
    // abnormal exit: skip static teardown (cuPlotter destructor joins the NVENC
    // encoder thread, which deadlocks when a job died mid-frame)
    fflush(nullptr); std::_Exit(1);
  }
}