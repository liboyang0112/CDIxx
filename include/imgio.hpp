#ifndef __COMMON_H__
#define __COMMON_H__
#include <stdint.h>
#include "format.hpp"
#include <stddef.h>
#include "imageFile.hpp"

// Declare the variables

#ifdef __cplusplus
extern "C" {
#endif
void* allocpngrow(void* pngfile);
void readpngrow(void* pngfile, void* buffer);
void* readpng(const char* fname, struct imageFile* fdata);
uint16_t* readRawPNG(const char* name, int *row, int *col);
// raw readers: decode the image into an unconverted buffer and fill fdata
void* readrawpng(const char* fname, struct imageFile* fdata);
void* readrawtiff(const char* fname, struct imageFile* fdata);
void* readrawbin(const char* fname, struct imageFile* fdata);
// dispatcher: picks the reader by extension, owns the single imageFile
void* readRawImage(const char* name, struct imageFile** fdata);
void writeComplexImage(const char* name, void* data, int row, int column);
void writeFloatImage(const char* name, void* data, int row, int col);
Real *readImage_c(const char* name, struct imageFile *fdata, void* funcptr);
Real *readImage3_c(const char* name, struct imageFile *fdata, void* funcptr);
int writePng(const char* png_file_name, void* pix , int width, int height, int bit_depth, char colored);
int writeJPEG(const char* png_file_name, void* pix , int width, int height, int quality);
int put_formula(const char* formula, int x, int y, int width, void* data, char iscolor, char rgb[3]);
void plotPng(const char* label, Real* data, char* cache, int rows, int cols, char iscolor);
void cvtLog(Real* data, int nele);
#ifdef __cplusplus
}
struct Image3 {
    Real* r;
    Real* g;
    Real* b;
    int rows;
    int cols;
};
Image3 readImage3(const char* name, void* (cmalloc)(size_t));
// if `buffer` is non-null the image is converted into it; otherwise a new GPU
// buffer is allocated. Returns the destination GPU buffer.
Real *readImage(const char* name, int &row, int &col, void* buffer = 0, int* type = 0);
#endif

#endif
