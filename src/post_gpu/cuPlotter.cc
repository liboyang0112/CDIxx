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
cuPlotter plt;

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
    videoPreview[handle] = createStream(sockPath.c_str(), rows, cols, fps);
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
  // Wait for in-flight encode to complete, then stop thread
  if (enc_thread) {
    pthread_mutex_lock(&enc_mutex);
    while (enc_state == 1) pthread_cond_wait(&done_cond, &enc_mutex);
    pthread_mutex_unlock(&enc_mutex);
    stopEncThread();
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
void* flushVideo_thread(void* args){
  cuPlotter* _plt = (cuPlotter*)args;
  flushVideo(_plt->videoWriterVec[_plt->writeVideo], _plt->cv_cache);
  return nullptr;
}
void* encThreadFunc(void* args) {
  cuPlotter* self = (cuPlotter*)args;
  while (1) {
    pthread_mutex_lock(&self->enc_mutex);
    while (self->enc_state == 0)
      pthread_cond_wait(&self->enc_cond, &self->enc_mutex);
    if (self->enc_state == -1) {  // shutdown
      pthread_mutex_unlock(&self->enc_mutex);
      return nullptr;
    }
    int h = self->enc_handle;
    int online = self->enc_online;
    pthread_mutex_unlock(&self->enc_mutex);

    flushVideo(self->videoWriterVec[h], self->enc_buf);
    if (online && self->videoPreview[h]) {
      int nalSize;
      const uint8_t* nal = videoGetNal(self->videoWriterVec[h], &nalSize);
      if (nal) updateStream(self->videoPreview[h], nal, nalSize);
    }
    videoWriteNal(self->videoWriterVec[h]);

    pthread_mutex_lock(&self->enc_mutex);
    self->enc_state = 0;
    pthread_cond_signal(&self->done_cond);
    pthread_mutex_unlock(&self->enc_mutex);
  }
}
void cuPlotter::startEncThread() {
  if (enc_thread) return;
  pthread_create(&enc_thread, nullptr, encThreadFunc, this);
}
void cuPlotter::stopEncThread() {
  if (!enc_thread) return;
  pthread_mutex_lock(&enc_mutex);
  enc_state = -1;
  pthread_cond_signal(&enc_cond);
  pthread_mutex_unlock(&enc_mutex);
  pthread_join(enc_thread, nullptr);
  enc_thread = 0;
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

  // Video output: async encode + write
  if(toVideo >= 0) {
    if(videoPreview[toVideo] && !isOnline[toVideo]) {
      if (!preview_dPtr) {
        int fd = previewGetFd(videoPreview[toVideo]);
        size_t sz = previewGetFrameBytes(videoPreview[toVideo]);
        importVulkanFd(fd, sz, &preview_dPtr);
      }
        rgbToRGBA((const uint8_t*)cuCache_data, (uint8_t*)preview_dPtr);
        updatePreview(videoPreview[toVideo], preview_dPtr);
    }
    startEncThread();
    pthread_mutex_lock(&enc_mutex);
    while (enc_state == 1) pthread_cond_wait(&done_cond, &enc_mutex);
    enc_buf = cuCache_data;
    enc_handle = toVideo;
    enc_online = (isOnline[toVideo] && videoPreview[toVideo]) ? 1 : 0;
    enc_state = 1;
    pthread_cond_signal(&enc_cond);
    pthread_mutex_unlock(&enc_mutex);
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
void cuPlotter::plot(const char* label, bool iscolor, const char* caption){
  std::string fname = label;
  if(fname.find(".")==std::string::npos) fname += iscolor ? ".jpg" : ".png";
  if(iscolor){
    if(vid_thread) {
      pthread_join(vid_thread, nullptr);
      vid_thread = 0;
    }
    bool isJPG = std::string(fname).find(".jpg")!=std::string::npos;
    int n = rows*cols;
    if(!cuRGB_data) myCuMalloc(uint8_t, cuRGB_data, 3*n);
    initTurboLUT();
    applyColorMapGPU((pixeltype*)cuCache_data, (uint8_t*)cuRGB_data);
    if(!isJPG || caption || toVideo>=0) myMemcpyD2H(cv_cache, cuRGB_data, 3*n);
    char color[3] = {-1,0,0};
    if(caption) putText(caption, 0, rows-1, rows, cols, cv_cache, 1, color);
    if(toVideo>=0) {
      void* rgb = cuRGB_data ? cuRGB_data : cuCache_data;
      startEncThread();
      pthread_mutex_lock(&enc_mutex);
      while (enc_state == 1) pthread_cond_wait(&done_cond, &enc_mutex);
      enc_buf = rgb;
      enc_handle = toVideo;
      enc_online = (isOnline[toVideo] && videoPreview[toVideo]) ? 1 : 0;
      enc_state = 1;
      pthread_cond_signal(&enc_cond);
      pthread_mutex_unlock(&enc_mutex);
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
  stopEncThread();
  if (prefix) {
    free(const_cast<char*>(prefix));
  }
  freeMem();
  pthread_mutex_destroy(&enc_mutex);
  pthread_cond_destroy(&enc_cond);
  pthread_cond_destroy(&done_cond);
}

