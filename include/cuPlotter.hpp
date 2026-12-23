#ifndef __CUPLOTTER_H__
#define __CUPLOTTER_H__

#include "format.hpp"
#include <cstdint>
#include <pthread.h>
// MOD/MOD2/REAL/IMAG/PHASE: a scalar component, shown gray or turbo (isColor).
// HSV: complex field rendered as a color wavefront — hue = phase, saturation =
//      |amp|, value amplitude-blended (so colored pixels stay rich, not washed out).
// PUREHSV: like HSV but with saturation forced to 1 (|amp| := 1) — a phase-only
//      full-saturation color wheel.
enum mode {MOD2,MOD, REAL, IMAG, PHASE, HSV, PUREHSV};

class cuPlotter
{
  int rows = 0;
  int cols = 0;
  size_t max_pixels = 0; // grow-only alloc cap: init reallocates only when rows*cols exceeds this
  void *cuCache_data = 0; //cv format
  void *cv_data = 0; //cv_data = cv_cache->data
  void *cv_complex_data = 0; //cv_data = cv_cache->data
                               //
  void *cv_float_data = 0; //cv_data = cv_cache->data


  friend void* encThreadFunc(void* args);
  const char* prefix = 0;
  int nvid = 0;
  // Async encode thread state
  void* enc_buf = 0;  // source GPU buffer (locked while encoding)
  pthread_mutex_t enc_mutex;
  pthread_cond_t enc_cond;
  pthread_cond_t done_cond;
  int enc_state = 0;
  int enc_handle = -1;
  unsigned long int enc_thread = 0;
  int cudaDev = 0; // encoder pthread defaults to device 0; pin it to the job device
  public:
  uint8_t *cv_cache = 0;
  void *videoWriterVec[100];
  void* videoPreview[100];
  int toVideo = -1;
  void* preview_dPtr = 0; // GPU pointer to preview shared buffer (OPAQUE_FD)
  void startEncThread();
  void stopEncThread();
  // write cuCache_data (computed by plotData) to file or video
  void output(const char* label, const char* caption, bool isColor);
  // shared plot pipeline; isComplex is derived from the overload's pointer type
  void plotImpl(const void* cudaData, bool isComplex, mode m, bool isFrequency, Real decay, const char* label, bool islog, bool isFlip, bool isColor, const char* caption);
  cuPlotter():cuCache_data(0),cv_data(0),cv_complex_data(0),cv_cache(0){
    pthread_mutex_init(&enc_mutex, nullptr);
    pthread_cond_init(&enc_cond, nullptr);
    pthread_cond_init(&done_cond, nullptr);
    for(int i = 0; i < 100; i++){
      videoWriterVec[i] = 0;
      videoPreview[i] = 0;
    }
  }
  void init(int rows_, int cols_, const char* prefix_ = "./");
  void growTo(size_t pixels); // grow-only buffer cap; plotData self-sizes from resize_cuda_image dims
  int initVideo(const char* filename, int fps = 24, bool preview = 0, bool online = 0);
  void saveVideo(int handle = 0);
  void freeMem();
  void resetAlloc(); // release plot buffers + finalize writers for cross-job reuse
  void saveFloat(Real* cudaData, const char* label= "default");  //call saveData
  void saveComplex(complexFormat* cudaData, const char* label= "default");  //call saveData
  // unified plot: compute into cuCache_data (pixeltype gray, or col_rgb when isColor), then write file/video.
  // The input type selects the data kind (Real* -> real buffer, complexFormat* -> complex field).
  // m=HSV renders a complex color wavefront (hue=phase, saturation=|amp|); other modes are shown
  // gray (isColor=0) or with the turbo colormap (isColor=1, log scaling applied before the map).
  void plotData(Real* cudaData, const mode m=MOD, bool isFrequency=0, Real decay=1, const char* label= "default", bool islog=0, bool isFlip=0, bool isColor=0, const char* caption=0);
  void plotData(complexFormat* cudaData, const mode m=MOD, bool isFrequency=0, Real decay=1, const char* label= "default", bool islog=0, bool isFlip=0, bool isColor=0, const char* caption=0);
  ~cuPlotter();
};
extern cuPlotter plt;
void processFloat(Real* cudaData, pixeltype* cache, mode m, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0);
void processComplex(complexFormat* cudaData, pixeltype* cache, mode m, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0);
void processFloatColor(Real* cudaData, col_rgb* cache, mode m, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0);
void processComplexColor(complexFormat* cudaData, col_rgb* cache, mode m, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0);
void process_rgb(complexFormat* cudaData, col_rgb* cache, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0, bool fullSat = 0);
#endif