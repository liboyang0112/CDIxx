#include "reconJob.hpp"

std::unique_ptr<ReconJob> makeReconJob(const std::string& algo, const char* configfile){
  if(algo == "cdi") return buildCdi(configfile);
  if(algo == "ptycho") return buildPtycho(configfile);
  if(algo == "ssptycho") return buildSsptycho(configfile);
  if(algo == "multi_ptycho") return buildMultiPtycho(configfile);
  if(algo == "stripedptycho") return buildStripedPtycho(configfile);
  if(algo == "mono") return buildMono(configfile);
  return nullptr;
}
