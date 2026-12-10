#include <stdint.h>
// Video output component (NVENC HEVC): MP4 file and/or fMP4 broadcast over a
// Unix socket. createVideo's last arg is the socket path (NULL = file only).
void* createVideo(const char* filename, int row, int col, int fps, const char* sockPath);
void flushVideo(void* ptr, const void* d_rgb);
const uint8_t* videoGetNal(void* ptr, int* size);
void videoWriteNal(void* ptr);
void saveVideo(void* ptr);