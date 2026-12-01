#include <fmt/base.h>
#include <pthread.h>
#include <filesystem>
#include <fmt/core.h>
#include <string>
#include "cuPlotter.hpp"
#include "fmt/core.h"
#include "memManager.hpp"
#include "cudaConfig.hpp"
#include "videoWriter.hpp"
#include "imgio.hpp"
extern "C" {
#include "freetype.hpp"
#include "preview.h"
}
// CUDA interop (C++ linkage, from vkImport.cu)
int importVulkanFd(int fd, size_t size, void** dPtr);
void rgbToRGBA(const uint8_t* rgb, uint8_t* rgba);
const float TurboData[3][8][3] = {  //color, sector, fit parameterx : a+b*x+c*x*x
  {
    {48.628736, 1.26493952, 0.0179480064},
    {12.9012, 3.17599, -0.0432176},
    {550.736, -13.3905, 0.0850816},
    {-377.035, 4.95565, -0.00546875},
    {-461.663, 6.91765, -0.0158418},
    {-904.194, 12.7805, -0.0352175},
    {-397.815, 7.43316, -0.0210902},
    {-513.745, 8.50106, -0.0235486}
  },{
     {18.3699, 2.98435, -0.00590619},
     {25.5339, 2.60115, -0.000838337},
     {-65.9885, 5.48243, -0.023616},
     {-90.9164, 5.82642, -0.024485},
     {-47.1592, 5.39126, -0.0237502},
     {-65.915, 5.26759, -0.0222375},
     {1648.81, -12.6094, 0.0243797},
     {1160.21, -8.10854, 0.014018}
  },{
     {59.4351, 7.57781, -0.0720408},
     {29.4288, 9.18296, -0.0932682},
     {391.685, -2.3166, -0.0016649},
     {770.071, -8.98098, 0.0266769},
     {606.475, -7.75046, 0.0270971},
     {-638.138, 8.68843, -0.0270811},
     {1017.44, -8.76258, 0.0189386},
     {625.18, -5.14916, 0.0106199}
  }
};
cuPlotter plt;
void getTurboColor(Real x, int bit_depth, char* store){
  //convert to 8 bit;
  x = x / (1<<(bit_depth-8));
  if(x > 255) x = 255;
  int sec = x/32; // deside sector;
  for(int i = 0 ; i < 3; i++){
    int val = TurboData[i][sec][0] + TurboData[i][sec][1]*x + TurboData[i][sec][2]*x*x;
    if(val < 0) val = 0;
    if(val > 255) val = 255;
    store[i] = val;
  }
}

int cuPlotter::initVideo(const char* filename, int fps, bool preview, bool online){
  int handle = nvid;
  if(handle == 100){
    for(int i = 0; i < 100; i++){
      if(videoWriterVec[i] == 0){
        handle = i;
      }
    }
  }else
    nvid++;
  if(handle==100) {
    fmt::print("You created too many videos (100), please release some before create new ones");
    exit(0);
  }
  auto strfname = prefix + std::string(filename);
  isOnline[handle] = online;
  videoWriterVec[handle] = createVideo(strfname.c_str(), rows, cols, fps, NULL);
  if(online){
    const char* sockEnv = getenv("LIVE_STREAM_SOCK");
    std::string sockPath = sockEnv ? sockEnv : "cdixx_stream.sock";
    videoPreview[handle] = createStream(sockPath.c_str(), rows, cols);
  }else if(preview) {
    videoPreview[handle] = createPreview(filename, rows, cols);
  }
  toVideo = handle;
  return handle;
}
void cuPlotter::saveVideo(int handle){
  if(vid_thread) {
    pthread_join(vid_thread, nullptr);
    vid_thread = 0;
  }
  ::saveVideo(videoWriterVec[handle]);
  if(isOnline[handle] && videoPreview[handle]) {
    destroyStream(videoPreview[handle]);
    videoPreview[handle] = 0;
    isOnline[handle] = false;
  }
}
bool ensureDirExists(const std::string& path) {
    if (!path.empty()) {
        try {
            if (!std::filesystem::exists(path)) {
                if (std::filesystem::create_directories(path)) {
                    return true; // Successfully created
                } else {
                    return false; // Failed to create (permissions, etc.)
                }
            } else if (std::filesystem::is_directory(path)) {
                return true; // Already exists and is a directory
            } else {
                return false; // Path exists but is not a directory
            }
        } catch (const std::filesystem::filesystem_error&) {
            return false; // Handle error (e.g. permission denied)
        }
    }
    return false; // Empty path or other invalid input
}
void cuPlotter::init(int rows_, int cols_, const char* prefix_){
  if(rows==rows_ && cols==cols_) return;
  freeMem();
  fmt::println("init plot {}, {}",rows_,cols_);
  rows=rows_;
  cols=cols_;
  myMalloc(uint8_t, cv_cache, rows*cols*3);
  myMalloc(pixeltype, cv_data, rows*cols);
  myCuMalloc(uint8_t, cuCache_data, rows*cols*3);
  myCuMalloc(uint8_t, cuRGB_data, rows*cols*3);
  if (prefix) {        // Free previous string if reinitializing
    free(const_cast<char*>(prefix));
  }
  prefix = prefix_ ? strdup(prefix_) : nullptr;
  if(!ensureDirExists(prefix)){
    fmt::print(stderr, "Director failed to create: {}, please check permission or if it's already exists as a file\n", prefix);
  }
}

void cuPlotter::freeMem(){
  if(cv_cache) {
    ccmemMngr.returnCache(cv_cache);
    ccmemMngr.returnCache(cv_data);
    cv_cache = 0;
    cv_data = 0;
  }
  if(cv_float_data) {
    ccmemMngr.returnCache(cv_float_data);
    cv_float_data = 0;
  }
  if(cv_complex_data){
    ccmemMngr.returnCache(cv_complex_data);
    cv_complex_data = 0;
  }
  if(cuCache_data) { memMngr.returnCache(cuCache_data); cuCache_data = 0; }
  if(cuRGB_data) { memMngr.returnCache(cuRGB_data); cuRGB_data = 0; }
}

void* cuPlotter::processFloatData(Real* cudaData, const mode m, bool isFrequency, Real decay, bool islog, bool isFlip){
  if(!cuCache_data) myCuMalloc(pixeltype, cuCache_data, rows*cols);
  processFloat(cudaData, (pixeltype*)cuCache_data, m, isFrequency, decay, islog, isFlip);
  myMemcpyD2H(cv_data, cuCache_data,rows*cols*sizeof(pixeltype));
  return cv_data;
};
void* cuPlotter::processComplexData(complexFormat* cudaData, const mode m, bool isFrequency, Real decay, bool islog, bool isFlip){
  if(!cuCache_data) {
    myCuMalloc(pixeltype, cuCache_data, rows*cols);
  }
  processComplex(cudaData, (pixeltype*)cuCache_data, m,isFrequency, decay, islog, isFlip);
  myMemcpyD2H(cv_data, cuCache_data,rows*cols*sizeof(pixeltype));
  return cv_data;
};
void* cuPlotter::processComplexColor(complexFormat* cudaData, bool isFrequency, Real decay, bool islog, bool isFlip, bool phaseOnly){
  if(vid_thread) {
    pthread_join(vid_thread, nullptr);
    vid_thread = 0;
  }
  if(!cuCache_data) {
    myCuMalloc(col_rgb, cuCache_data, rows*cols);
  }
  process_rgb(cudaData, (col_rgb*)cuCache_data, isFrequency, decay, islog, isFlip, phaseOnly);
  myMemcpyD2H(cv_cache, cuCache_data,rows*cols*sizeof(col_rgb));
  return cv_cache;
};
void* flushVideo_thread(void* args){
  cuPlotter* _plt = (cuPlotter*)args;
  flushVideo(_plt->videoWriterVec[_plt->writeVideo], _plt->cv_cache);
  return nullptr;
}
void cuPlotter::plotComplexColor(complexFormat* cudaData, bool isFrequency, Real decay, const char* label,bool islog, bool isFlip, bool phaseOnly){
  if(vid_thread) {
    pthread_join(vid_thread, nullptr);
    vid_thread = 0;
  }
  std::string fname = (prefix + std::string(label));
  if(std::string(label).find(".")==std::string::npos) fname += ".jpg";
  bool isJPG = fname.find(".jpg")!=std::string::npos;
  if(!cuCache_data) myCuMalloc(col_rgb, cuCache_data, rows*cols);
  process_rgb(cudaData, (col_rgb*)cuCache_data, isFrequency, decay, islog, isFlip, phaseOnly);

  // Pure preview: GPU-only path, no D2H copy, no video thread
  if(toVideo >= 0 && videoPreview[toVideo] && !isOnline[toVideo]) {
    if (!preview_dPtr) {
      int fd = previewGetFd(videoPreview[toVideo]);
      size_t sz = previewGetFrameBytes(videoPreview[toVideo]);
      importVulkanFd(fd, sz, &preview_dPtr);
    }
    if (preview_dPtr) {
      rgbToRGBA((const uint8_t*)cuCache_data, (uint8_t*)preview_dPtr);
      updatePreview(videoPreview[toVideo], preview_dPtr);
    }
    return;
  }

  if(isJPG && toVideo<0) {
    writeJPEG_GPU(cuCache_data, rows, cols, fname.c_str(), 100);
    fmt::println("written to file {}", fname);
    return;
  }
  myMemcpyD2H(cv_cache, cuCache_data, rows*cols*sizeof(col_rgb));
  char color[3] = {-1,0,0};
  if(label) putText(label, 0, rows-1, rows, cols, cv_cache, 1, color);
  if(toVideo>=0) {
    writeVideo = toVideo;
    pthread_create(&vid_thread, nullptr, flushVideo_thread, this);
    if(isOnline[toVideo] && videoPreview[toVideo]) {
      if (!streamThrottled(videoPreview[toVideo])) {
        unsigned char* jdata = nullptr;
        size_t jsize = 0;
        if (encodeJPEG_GPU_toMem(cuCache_data, rows, cols, 75, &jdata, &jsize) == 0) {
          updateStream(videoPreview[toVideo], jdata, (int)jsize);
          free(jdata);
        }
      }
    }
  }else{
    writePng(fname.c_str(), cv_cache, rows, cols, 8, 1);
    fmt::println("written to file {}", fname);
  }
}
void cuPlotter::plotComplex(complexFormat* cudaData, mode m, bool isFrequency, Real decay, const char* label,bool islog, bool isFlip, bool isColor, const char* caption){
  if(vid_thread) {
    pthread_join(vid_thread, nullptr);
    vid_thread = 0;
  }
  bool isJPG = std::string(label).find(".jpg")!=std::string::npos;
  if(isJPG) {
    if(!cuCache_data) myCuMalloc(pixeltype, cuCache_data, rows*cols);
    processComplex(cudaData, (pixeltype*)cuCache_data, m, isFrequency, decay, islog, isFlip);
  } else {
    processComplexData(cudaData,m,isFrequency,decay,islog,isFlip);
  }
  plot(label, isColor, caption);
}
void cuPlotter::plotFloat(Real* cudaData, mode m, bool isFrequency, Real decay, const char* label,bool islog, bool isFlip, bool isColor, const char* caption){
  if(vid_thread) {
    pthread_join(vid_thread, nullptr);
    vid_thread = 0;
  }
  bool isJPG = std::string(label).find(".jpg")!=std::string::npos;
  if(isJPG) {
    if(!cuCache_data) myCuMalloc(pixeltype, cuCache_data, rows*cols);
    processFloat(cudaData, (pixeltype*)cuCache_data, m, isFrequency, decay, islog, isFlip);
  } else {
    processFloatData(cudaData,m,isFrequency,decay,islog,isFlip);
  }
  plot(label, isColor, caption);
}
void cuPlotter::saveComplex(complexFormat* cudaData, const char* label){
  if(!cv_complex_data){
    myMalloc(Real, cv_complex_data, rows*cols*2);
  }
  myMemcpyD2H(cv_complex_data, cudaData, rows*cols*sizeof(complexFormat));
  auto fname = (prefix + std::string(label)+".bin");
  fmt::println("written to file {}", fname.c_str());
  writeComplexImage(fname.c_str(), cv_complex_data, rows, cols);
}
void cuPlotter::saveFloat(Real* cudaData, const char* label){
  if(!cv_float_data){
    myMalloc(Real, cv_float_data, rows*cols);
  }
  myMemcpyD2H(cv_float_data, cudaData, rows*cols*sizeof(Real));
  auto fname = (prefix + std::string(label)+".bin");
  fmt::println("written to file {}", fname.c_str());
  writeFloatImage(fname.c_str(), cv_float_data, rows, cols);
}
void cuPlotter::videoFrame(Real* cudaData){
  if(!cv_float_data){
    myMalloc(Real, cv_float_data, rows*cols);
  }
  myMemcpyD2H(cv_float_data, cudaData, rows*cols*sizeof(Real));
  flushVideo_float(videoWriterVec[toVideo], cv_float_data);
}
void* cuPlotter::cvtTurbo(void* icache){
  char* cache = (char*)(icache?icache:cv_cache);
  for(int i = 0 ; i < rows*cols; i++){
    getTurboColor(((pixeltype*)cv_data)[i], CCDBits, cache);
    cache+=3;
  }
  return cv_cache;
}
void* cuPlotter::cvt8bit(void* icache){
  char* cache = (char*)(icache?icache:cv_cache);
  for(int i = 0 ; i < rows*cols; i++){
    *cache = *(cache+1) = *(cache+2) = ((pixeltype*)cv_data)[i] >> (CCDBits-8);
    cache+=3;
  }
  return cv_cache;
}
void cuPlotter::plot(const char* label, bool iscolor, const char* caption){
  std::string fname = label;
  if(fname.find(".")==std::string::npos) fname += iscolor ? ".jpg" : ".png";
  if(iscolor){
    if(vid_thread) {
      pthread_join(vid_thread, nullptr);
      vid_thread = 0;
    }
    bool isJPG = std::string(fname).find(".jpg")!=std::string::npos;
    if(isJPG && cuCache_data) {
      int n = rows*cols;
      if(!cuRGB_data) myCuMalloc(uint8_t, cuRGB_data, 3*n);
      initTurboLUT();
      applyColorMapGPU((pixeltype*)cuCache_data, (uint8_t*)cuRGB_data);
      if(caption || toVideo>=0) myMemcpyD2H(cv_cache, cuRGB_data, 3*n);
    } else {
      cvtTurbo();
    }
    char color[3] = {-1,0,0};
    if(caption) putText(caption, 0, rows-1, rows, cols, cv_cache, 1, color);
    if(toVideo>=0) {
      pthread_create(&vid_thread, nullptr, flushVideo_thread, this);
      if(isOnline[toVideo] && videoPreview[toVideo]) {
        unsigned char* jdata = nullptr;
        size_t jsize = 0;
        void* src = cuRGB_data ? cuRGB_data : cuCache_data;
        if (src && !streamThrottled(videoPreview[toVideo]) &&
            encodeJPEG_GPU_toMem(src, rows, cols, 75, &jdata, &jsize) == 0) {
          updateStream(videoPreview[toVideo], jdata, (int)jsize);
          free(jdata);
        }
      } else if(videoPreview[toVideo]) {
        // TEST: disabled
      }
      return;
    }
    else if(std::string(fname).find(".png")!=std::string::npos)
      writePng((prefix + fname).c_str(), cv_cache, rows, cols, 8, 1);
    else if(std::string(fname).find(".jpg")!=std::string::npos)
      writeJPEG_GPU(cuRGB_data, rows, cols, (prefix + fname).c_str(), 100);
  }else{
    pixeltype color = -1;
    if(caption) putText(caption, 0, rows-1, rows, cols, cv_data, 0, &color);
    writePng((prefix + fname).c_str(), cv_data, rows, cols, CCDBits, 0);
  }
  fmt::println("written to file {}", prefix + fname);
}
cuPlotter::~cuPlotter(){
  if (prefix) {
    free(const_cast<char*>(prefix));
  }
  freeMem();
}

