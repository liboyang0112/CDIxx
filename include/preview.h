#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Vulkan + SDL preview with CUDA interop (OPAQUE_FD)
// createPreview  : whole image fitted to the window (video preview)
// createPreviewUI: interactive viewer (pan/zoom + control bar)
void* createPreview(const char* windowname, int row, int col);
void* createPreviewUI(const char* windowname, int row, int col);
int previewGetFd(void* ptr);
size_t previewGetFrameBytes(void* ptr);
void updatePreview(void* ptr, void* buffer);

// UI-mode state: recompute when the UI changed a processing state, and read the
// current processing state to drive the display.
int  previewConsumeRecompute(void* ptr);
void previewGetState(void* ptr, float* slider_pos, int* islog, int* iscolor, int* fft, float* decay);
int  previewIsOpen(void* ptr);
void destroyPreview(void* ptr);

// fMP4 HEVC streaming over Unix socket
void* createStream(const char* sockPath, int row, int col, int fps);
void updateStream(void* ptr, const uint8_t* nal, int nalSize);
void destroyStream(void* ptr);

#ifdef __cplusplus
}
#endif
