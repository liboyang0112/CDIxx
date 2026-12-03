#ifndef __CUPLOTTER_H__
#define __CUPLOTTER_H__

#include "format.hpp"
#include <cstdint>
#include <pthread.h>
enum mode {MOD2,MOD, REAL, IMAG, PHASE, PHASERAD};

class cuPlotter
{
  int rows;
  int cols;
  void *cuCache_data = 0; //cv format
  void *cuRGB_data = 0; //GPU RGB buffer for JPEG
  void *cv_data = 0; //cv_data = cv_cache->data
  void *cv_complex_data = 0; //cv_data = cv_cache->data
                               //
  void *cv_float_data = 0; //cv_data = cv_cache->data


  friend void* encThreadFunc(void* args);
  const char* prefix = 0;
  int nvid = 0;
  unsigned long int vid_thread = 0;
  // Async encode thread state
  void* enc_buf = 0;  // source GPU buffer (locked while encoding)
  pthread_mutex_t enc_mutex;
  pthread_cond_t enc_cond;
  pthread_cond_t done_cond;
  int enc_state = 0;
  int enc_handle = -1;
  int enc_online = 0;
  unsigned long int enc_thread = 0;
  public:
  uint8_t *cv_cache = 0;
  void *videoWriterVec[100];
  void* videoPreview[100];
  bool isOnline[100];
  int toVideo = -1;
  int writeVideo = -1;
  void* preview_dPtr = 0; // GPU pointer to preview shared buffer (OPAQUE_FD)
  void startEncThread();
  void stopEncThread();
  cuPlotter():cuCache_data(0),cv_data(0),cv_complex_data(0),cv_cache(0){
    pthread_mutex_init(&enc_mutex, nullptr);
    pthread_cond_init(&enc_cond, nullptr);
    pthread_cond_init(&done_cond, nullptr);
    for(int i = 0; i < 100; i++){
      videoWriterVec[i] = 0;
      videoPreview[i] = 0;
      isOnline[i] = false;
    }
  }
  void init(int rows_, int cols_, const char* prefix_ = "./");
  int initVideo(const char* filename, int fps = 24, bool preview = 0, bool online = 0);
  void saveVideo(int handle = 0);
  void freeMem();
  void saveFloat(Real* cudaData, const char* label= "default");  //call saveData
  void saveComplex(complexFormat* cudaData, const char* label= "default");  //call saveData
  void plotComplex(complexFormat* cudaData, const mode m=MOD, bool isFrequency=0, Real decay=1, const char* label= "default",bool islog = 0, bool isFlip = 0, bool isColor = 0, const char* caption = 0);  //call processData
  void plotComplexColor(complexFormat* cudaData, bool isFrequency=0, Real decay=1, const char* label= "default",bool islog = 0, bool isFlip = 0, bool phaseOnly = 0);  //call processData
  void plotFloat(Real* cudaData, const mode m=MOD, bool isFrequency=0, Real decay=1, const char* label= "default",bool islog = 0, bool isFlip = 0, bool isColor = 0, const char* caption = 0);
  void* processFloatData(Real* cudaData, const mode m=MOD, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0); //calculate using cuCache_data and copy data to cv_data
  void* processComplexData(complexFormat* cudaData, const mode m=MOD, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0); //calculate using cuCache_data and copy data to cv_data
  void plot(const char* label, bool islog = 0, const char* caption = 0);
  ~cuPlotter();
};
extern cuPlotter plt;
void processFloat(Real* cudaData, pixeltype* cache, mode m, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0);
void processComplex(complexFormat* cudaData, pixeltype* cache, mode m, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0);
void process_rgb(complexFormat* cudaData, col_rgb* cache, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0, bool phaseOnly = 0);
#endif
