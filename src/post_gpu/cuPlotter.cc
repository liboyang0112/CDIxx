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
  const char* sockPath = NULL;
  std::string sockStr;
  bool on = online || getenv("CDIXX_ONLINE") != NULL; // env-forced for server jobs: stream, no preview window
  if(on){
    const char* sockEnv = getenv("LIVE_STREAM_SOCK");
    sockStr = sockEnv ? sockEnv : "cdixx_stream.sock";
    sockPath = sockStr.c_str();
  }
  videoWriterVec[handle] = createVideo(strfname.c_str(), rows, cols, fps, sockPath);
  if(preview && !on) {
    videoPreview[handle] = createPreview(filename, rows, cols);
  }
  toVideo = handle;
  return handle;
}
void cuPlotter::saveVideo(int handle){
  // Wait for in-flight encode to complete, then stop thread
  if (enc_thread) {
    pthread_mutex_lock(&enc_mutex);
    while (enc_state == 1) pthread_cond_wait(&done_cond, &enc_mutex);
    pthread_mutex_unlock(&enc_mutex);
    stopEncThread();
  }
  ::saveVideo(videoWriterVec[handle]);
  videoWriterVec[handle] = 0; // free the slot for reuse
  if(toVideo == handle) toVideo = -1;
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
void cuPlotter::growTo(size_t pixels){ // grow-only: realloc only when pixels exceeds the allocated cap
  if(pixels <= max_pixels) return;
  freeMem();
  max_pixels = pixels;
  cv_cache = (uint8_t*)myPinnedMalloc(max_pixels*3);
  cv_data = myPinnedMalloc(max_pixels*sizeof(pixeltype));
  myCuMalloc(col_rgb, cuCache_data, max_pixels);
}
void cuPlotter::init(int rows_, int cols_, const char* prefix_){
  if(rows==rows_ && cols==cols_) return;
  rows=rows_;
  cols=cols_;
  growTo((size_t)rows_*cols_);
  fmt::println("init plot {} {} (alloc max {})",rows_,cols_,max_pixels);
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
    myPinnedFree(cv_cache);
    myPinnedFree(cv_data);
    cv_cache = 0;
    cv_data = 0;
  }
  if(cv_float_data) {
    myPinnedFree(cv_float_data);
    cv_float_data = 0;
  }
  if(cv_complex_data){
    myPinnedFree(cv_complex_data);
    cv_complex_data = 0;
  }
  if(cuCache_data) { memMngr.returnCache(cuCache_data); cuCache_data = 0; }
}
void cuPlotter::resetAlloc(){
  for(int i = 0; i < 100; i++) if(videoWriterVec[i]) saveVideo(i); // finalize unsaved writers
  freeMem();
  max_pixels = 0; // next plot reallocates
}

void cuPlotter::plotData(Real* cudaData, mode m, bool isFrequency, Real decay, const char* label, bool islog, bool isFlip, bool isColor, const char* caption){
  plotImpl(cudaData, false, m, isFrequency, decay, label, islog, isFlip, isColor, caption);
}
void cuPlotter::plotData(complexFormat* cudaData, mode m, bool isFrequency, Real decay, const char* label, bool islog, bool isFlip, bool isColor, const char* caption){
  plotImpl(cudaData, true, m, isFrequency, decay, label, islog, isFlip, isColor, caption);
}

// compute into cuCache_data: pixeltype (gray) or col_rgb (color)
void cuPlotter::plotImpl(const void* cudaData, bool isComplex, mode m, bool isFrequency, Real decay, const char* label, bool islog, bool isFlip, bool isColor, const char* caption){
  growTo((size_t)getCudaRows()*getCudaCols());   // self-size buffer from the live image dims
  // lock: encoder thread may still be reading cuCache_data from the previous frame
  pthread_mutex_lock(&enc_mutex);
  while (enc_state == 1) pthread_cond_wait(&done_cond, &enc_mutex);
  pthread_mutex_unlock(&enc_mutex);
  if(m == HSV || m == PUREHSV){
    // color wavefront: hue = phase, saturation = |amp| (PUREHSV forces |amp| := 1)
    process_rgb((complexFormat*)cudaData, (col_rgb*)cuCache_data, isFrequency, decay, islog, isFlip, (m == PUREHSV));
    isColor = true;
  } else if(isColor){
    if(isComplex)
      processComplexColor((complexFormat*)cudaData, (col_rgb*)cuCache_data, m, isFrequency, decay, islog, isFlip);
    else
      processFloatColor((Real*)cudaData, (col_rgb*)cuCache_data, m, isFrequency, decay, islog, isFlip);
  } else {
    if(isComplex)
      processComplex((complexFormat*)cudaData, (pixeltype*)cuCache_data, m, isFrequency, decay, islog, isFlip);
    else
      processFloat((Real*)cudaData, (pixeltype*)cuCache_data, m, isFrequency, decay, islog, isFlip);
  }
  output(label, caption, isColor);
}

// write cuCache_data to file or video
void cuPlotter::output(const char* label, const char* caption, bool isColor){
  std::string fname = label;
  if(fname.find(".")==std::string::npos) fname += isColor ? ".jpg" : ".png";
  bool isJPG = fname.find(".jpg")!=std::string::npos;
  if(isColor && toVideo>=0) {
    if(videoPreview[toVideo]) {
      if(!preview_dPtr) {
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
    enc_state = 1;
    pthread_cond_signal(&enc_cond);
    pthread_mutex_unlock(&enc_mutex);
    return;
  }
  if(isColor) {
    if(isJPG) {
      writeJPEG_GPU(cuCache_data, getCudaRows(), getCudaCols(), (prefix + fname).c_str(), 100);
    } else {
      myMemcpyD2H(cv_cache, cuCache_data, (size_t)getCudaRows()*getCudaCols()*sizeof(col_rgb));
      char color[3] = {-1,0,0};
      if(caption) putText(caption, 0, getCudaRows()-1, getCudaRows(), getCudaCols(), cv_cache, 1, color);
      writePng((prefix + fname).c_str(), cv_cache, getCudaRows(), getCudaCols(), 8, 1);
    }
  } else {
    myMemcpyD2H(cv_data, cuCache_data, (size_t)getCudaRows()*getCudaCols()*sizeof(pixeltype));
    pixeltype color = -1;
    if(caption) putText(caption, 0, getCudaRows()-1, getCudaRows(), getCudaCols(), cv_data, 0, &color);
    writePng((prefix + fname).c_str(), cv_data, getCudaRows(), getCudaCols(), CCDBits, 0);
  }
  fmt::println("written to file {}", prefix + fname);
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
    pthread_mutex_unlock(&self->enc_mutex);

    useGpu(self->cudaDev); // encode on the job device, not the pthread default 0
    flushVideo(self->videoWriterVec[h], self->enc_buf);
    videoWriteNal(self->videoWriterVec[h]);

    pthread_mutex_lock(&self->enc_mutex);
    self->enc_state = 0;
    pthread_cond_signal(&self->done_cond);
    pthread_mutex_unlock(&self->enc_mutex);
  }
}
void cuPlotter::startEncThread() {
  cudaDev = currentGpu(); // capture job device on this (job) thread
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
void cuPlotter::saveComplex(complexFormat* cudaData, const char* label){
  if(!cv_complex_data){
    cv_complex_data = myPinnedMalloc(max_pixels*2*sizeof(Real));
  }
  myMemcpyD2H(cv_complex_data, cudaData, (size_t)getCudaRows()*getCudaCols()*sizeof(complexFormat));
  auto fname = (prefix + std::string(label)+".bin");
  fmt::println("written to file {}", fname.c_str());
  writeComplexImage(fname.c_str(), cv_complex_data, getCudaRows(), getCudaCols());
}
void cuPlotter::saveFloat(Real* cudaData, const char* label){
  if(!cv_float_data){
    cv_float_data = myPinnedMalloc(max_pixels*sizeof(Real));
  }
  myMemcpyD2H(cv_float_data, cudaData, (size_t)getCudaRows()*getCudaCols()*sizeof(Real));
  auto fname = (prefix + std::string(label)+".bin");
  fmt::println("written to file {}", fname.c_str());
  writeFloatImage(fname.c_str(), cv_float_data, getCudaRows(), getCudaCols());
}
cuPlotter::~cuPlotter(){
  stopEncThread();
  if (prefix) {
    free(const_cast<char*>(prefix));
  }
  // No CUDA frees here: runs at process exit, when the driver may be shutting down.
  pthread_mutex_destroy(&enc_mutex);
  pthread_cond_destroy(&enc_cond);
  pthread_cond_destroy(&done_cond);
}
