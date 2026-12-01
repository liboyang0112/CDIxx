#include <stdint.h>
void* createVideo(const char* filename, int row, int col, int fps, const char* unused);
void flushVideo(void* ptr, const void* d_rgb);
const uint8_t* videoGetNal(void* ptr, int* size);
void videoWriteNal(void* ptr);
void saveVideo(void* ptr);
