// gui_cdi.cpp — interactive image viewer on the Vulkan+SDL preview (no CPU copy).
//
// Per-frame GPU path:
//   image(GPU) --process*Color--> col_rgb(GPU)   (color mode, turbo fused in the kernel)
//   image(GPU) --process*--> pixeltype(GPU) --grayToRGB--> col_rgb(GPU)  (gray mode)
//             --rgbToRGBA--> shared RGBA buffer(Vulkan) --updatePreview--> screen
//
// The window, pan/zoom, and the control bar (Log / Color / FFT + decay slider +
// live pixel cursor) are owned by the preview's render thread (see preview.c).
// This file only loads the image, and recomputes the display when the UI changes
// a processing state.
//
// Controls: q close | drag pan | scroll zoom | Log / Color / FFT buttons | slider
#include <SDL3/SDL.h>
#ifdef SDL3_TTF
#include <SDL3_ttf/SDL_ttf.h>
#endif
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <vector>
#include "cuPlotter.hpp"
#include "cudaConfig.hpp"
#include "fmt/core.h"
#include "imgio.hpp"
#include "preview.h"

struct View {
  void* pv = 0;            // preview handle
  void* d_preview = 0;     // CUDA pointer into the preview shared RGBA buffer
  void* d_image = 0;       // GPU image (Real* or complexFormat*)
  complexFormat* d_fft = 0;
  void* d_cache = 0;       // pixeltype GPU buffer (process* output)
  void* d_rgb = 0;         // uint8_t GPU buffer (colormap output, 3 B/pixel)
  int rows = 0, cols = 0, type = 0;
  int last_fft = 0;
  bool fft_computed = false;
  bool open = false;
};

static void recompute(View* v) {
  float slider_pos, decay;
  int islog, iscolor, fft;
  previewGetState(v->pv, &slider_pos, &islog, &iscolor, &fft, &decay);

  resize_cuda_image(v->rows, v->cols);

  if (fft && !v->fft_computed) {
    init_fft(v->rows, v->cols);
    if (v->type == COMPLEXIDX)
      myFFT((complexFormat*)v->d_image, v->d_fft);
    else {
      extendToComplex((Real*)v->d_image, v->d_fft);
      myFFT(v->d_fft, v->d_fft);
    }
    cudaConvertFO(v->d_fft);
    applyNorm(v->d_fft, 1.0f / (v->rows * v->cols));
    v->fft_computed = true;
  }
  // keep the FFT cached across FFT-button toggles: the image (and its size) never
  // change for a view, so recomputing / re-running init_fft each toggle is wasteful.

  if (fft)
  {
    bool isComplex;
    const void* src;
    if (fft) { src = v->d_fft; isComplex = true; }
    else if (v->type == COMPLEXIDX) { src = v->d_image; isComplex = true; }
    else { src = v->d_image; isComplex = false; }
    if (iscolor) {
      if (isComplex) processComplexColor((complexFormat*)src, (col_rgb*)v->d_rgb, MOD, 0, decay, islog, 0);
      else processFloatColor((Real*)src, (col_rgb*)v->d_rgb, MOD, 0, decay, islog, 0);
    } else {
      if (isComplex) processComplex((complexFormat*)src, (pixeltype*)v->d_cache, MOD, 0, decay, islog, 0);
      else processFloat((Real*)src, (pixeltype*)v->d_cache, MOD, 0, decay, islog, 0);
      grayToRGB((pixeltype*)v->d_cache, (uint8_t*)v->d_rgb);
    }
  }

  rgbToRGBA((const uint8_t*)v->d_rgb, (uint8_t*)v->d_preview);
  gpuerr();   // ensure the CUDA writes to the shared buffer complete before the Vulkan blit reads it
  updatePreview(v->pv, v->d_preview);
}

static void close_view(View* v) {
  if (!v->open) return;
  if (v->d_fft) myCuFree(v->d_fft);
  if (v->d_cache) myCuFree(v->d_cache);
  if (v->d_rgb) myCuFree(v->d_rgb);
  if (v->d_image) myCuFree(v->d_image);
  if (v->pv) destroyPreview(v->pv);   // frees the preview shared buffer (d_preview)
  v->open = false;
}

static bool open_file(const char* fname, View* v) {
  int row = 0, col = 0, type = 0;
  Real* d_image = readImage(fname, row, col, 0, &type);
  if (!d_image) { fmt::println(stderr, "Failed to load: {}", fname); return false; }
  if (type != REALIDX && type != COMPLEXIDX) {
    fmt::println(stderr, "Unsupported type {} in '{}'", (signed char)type, fname);
    myCuFree(d_image);
    return false;
  }
  v->d_image = d_image;
  v->rows = row; v->cols = col; v->type = type;
  myCuMalloc(complexFormat, v->d_fft, row * col);
  myCuMalloc(pixeltype, v->d_cache, row * col);
  myCuMalloc(uint8_t, v->d_rgb, 3 * row * col);

  v->pv = createPreviewUI(fname, row, col);
  if (!v->pv) { fmt::println(stderr, "createPreviewUI failed for '{}'", fname); return false; }
  int fd = previewGetFd(v->pv);
  size_t sz = previewGetFrameBytes(v->pv);
  if (importVulkanFd(fd, sz, &v->d_preview) != 0) {
    fmt::println(stderr, "importVulkanFd failed for '{}'", fname);
    destroyPreview(v->pv);
    return false;
  }

  recompute(v);   // initial display
  v->open = true;
  fmt::println("Loaded {}x{} '{}' (preview)", col, row, fname);
  return true;
}

int main(int argc, char** argv) {
  if (argc < 2) { fmt::println(stderr, "usage: {} <image> [...]\ncontrols: q close | drag pan | scroll zoom | Log/Color/FFT + slider", argv[0]); return 1; }
  if (!SDL_Init(SDL_INIT_VIDEO)) { fmt::println(stderr, "SDL_Init: {}", SDL_GetError()); return 1; }
#ifdef SDL3_TTF
  TTF_Init();
#endif
  init_cuda_image();

  std::vector<View> views;
  for (int i = 1; i < argc; i++) { View v; if (open_file(argv[i], &v)) views.push_back(std::move(v)); }
  if (views.empty()) { SDL_Quit(); return 1; }

  for (;;) {
    bool any_open = false;
    for (auto& v : views) {
      if (!v.open) continue;
      any_open = true;
      if (!previewIsOpen(v.pv)) { close_view(&v); continue; }
      if (previewConsumeRecompute(v.pv)) recompute(&v);
    }
    if (!any_open) break;
    SDL_Delay(5);
  }
  for (auto& v : views) close_view(&v);
#ifdef SDL3_TTF
  TTF_Quit();
#endif
  SDL_Quit();
  return 0;
}
