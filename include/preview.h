#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Vulkan + SDL preview with CUDA interop (OPAQUE_FD)
void* createPreview(const char* windowname, int row, int col);
int previewGetFd(void* ptr);
size_t previewGetFrameBytes(void* ptr);
void updatePreview(void* ptr, void* buffer);

// fMP4 HEVC streaming over Unix socket
void* createStream(const char* sockPath, int row, int col, int fps);
void updateStream(void* ptr, const uint8_t* nal, int nalSize);
void destroyStream(void* ptr);

#ifdef __cplusplus
}
#endif
