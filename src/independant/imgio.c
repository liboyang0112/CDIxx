#include "imgio.hpp"
#include <tiffio.h>
#include <png.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <jpeglib.h>
png_colorp palette = 0;
const Real rgb2gray[3] = {0.299,0.587,0.114};
struct pngdata{
  png_structp png_ptr;
  png_infop info_ptr;
};

struct ChannelData{
  Real* r;
  Real* g;
  Real* b;
};

Real* readImage_c(const char* name, struct imageFile *fdata, void* funcptr){
  void* (*cmalloc)(size_t) = malloc;
  if(funcptr) cmalloc = funcptr;
  printf("Reading image: %s\n", name);
  const char* fext = strrchr(name, '.');
  Real* ret = 0;
  if(!strcmp(fext, ".bin")){
    FILE* fin = fopen(name, "r");
    if(!fread(fdata, sizeof(struct imageFile), 1, fin)){
      printf("Warning: file is empty!\n");
    }
    size_t datasz = fdata->rows*fdata->cols*typeSizes[(int)fdata->type];
    ret = (Real*) cmalloc(datasz);
    if(!fread(ret, datasz, 1, fin)){
      //printf("Warning: image is empty!\n");
    }
    if(fdata->type != REALIDX && fdata->type != COMPLEXIDX){  //only save floats with bin;
      fprintf(stderr, "ERROR: FILETYPE unrecognized: %d\n", fdata->type);
      abort();
    }
    fclose(fin);
  }else if(!strcmp(fext,".tiff") || !strcmp(fext,".tif")){
    TIFFSetWarningHandler(NULL);
    TIFF* tif = TIFFOpen(name, "r");
    if(!tif) {
      fprintf(stderr, "ERROR: %s not fould!\n", name);
      abort();
    }
    uint16_t nchann, typesize;
    if(!TIFFGetField(tif, TIFFTAG_SAMPLEFORMAT, &nchann)) {
      nchann = 0;
    }
    if(nchann > 1){  //uint
      printf("File format: %d\n", nchann);
      fprintf(stderr, "ERROR: Please use .bin file to save float or complex image\n");
      abort();
    }
    if(!TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &typesize)) {
      fprintf(stderr, "ERROR: get typesize failed with tiff file %s!\n", name);
      abort();
    }
    if(!TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &nchann)) {
      fprintf(stderr, "ERROR: get nchann failed with tiff file %s!\n", name);
      abort();
    }
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &fdata->rows);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &fdata->cols);
    fdata->type = REALIDX;
    tdata_t buf = _TIFFmalloc(TIFFScanlineSize(tif));
    ret = (Real*) cmalloc(fdata->rows*fdata->cols*sizeof(Real));
    Real inv_scale = (typesize == 8) ? (1.0f / 255.0f) : (1.0f / 65535.0f);
    for(int i = 0; i < fdata->rows; i++){
      TIFFReadScanline(tif, buf, i, 0);
      int idx = i * fdata->cols;
      if(nchann == 1) {
        if(typesize == 8) {
          unsigned char* src = (unsigned char*)buf;
          for(int j = 0; j < fdata->cols; j++) ret[idx+j] = (Real)src[j] * inv_scale;
        } else {
          uint16_t* src = (uint16_t*)buf;
          for(int j = 0; j < fdata->cols; j++) ret[idx+j] = (Real)src[j] * inv_scale;
        }
      } else if(nchann == 3) {
        for(int j = 0; j < fdata->cols; j++) {
          Real sum = 0;
          if(typesize == 8) {
            unsigned char* src = (unsigned char*)buf;
            for(int ic = 0; ic < 3; ic++) sum += (Real)src[3*j+ic] * inv_scale * rgb2gray[ic];
          } else {
            uint16_t* src = (uint16_t*)buf;
            for(int ic = 0; ic < 3; ic++) sum += (Real)src[3*j+ic] * inv_scale * rgb2gray[ic];
          }
          ret[idx+j] = sum;
        }
      }
    }
    TIFFClose(tif);
  }else if(!strcmp(fext,".png")){
    struct pngdata* pngfile = readpng(name, fdata);
    png_structp png_ptr = pngfile->png_ptr;
    png_infop info_ptr = pngfile->info_ptr;
    void* rowbuf = png_malloc(pngfile->png_ptr, png_get_rowbytes(pngfile->png_ptr, pngfile->info_ptr));
    ret = (Real*) cmalloc(fdata->rows*fdata->cols*sizeof(Real));
    Real inv_scale = (fdata->typesize == 8) ? (1.0f / 255.0f) : (1.0f / 65535.0f);
    for(int i = 0; i < fdata->rows; i++){
      png_read_row(png_ptr, rowbuf, NULL);
      int idx = i * fdata->cols;
      if(fdata->nchann == 1) {
        if(fdata->typesize == 8) {
          unsigned char* src = (unsigned char*)rowbuf;
          for(int j = 0; j < fdata->cols; j++) ret[idx+j] = (Real)src[j] * inv_scale;
        } else {
          uint16_t* src = (uint16_t*)rowbuf;
          for(int j = 0; j < fdata->cols; j++) ret[idx+j] = (Real)src[j] * inv_scale;
        }
      } else if(fdata->nchann == 3) {
        for(int j = 0; j < fdata->cols; j++) {
          Real sum = 0;
          if(fdata->typesize == 8) {
            unsigned char* src = (unsigned char*)rowbuf;
            for(int ic = 0; ic < 3; ic++) sum += (Real)src[3*j+ic] * inv_scale * rgb2gray[ic];
          } else {
            uint16_t* src = (uint16_t*)rowbuf;
            for(int ic = 0; ic < 3; ic++) sum += (Real)src[3*j+ic] * inv_scale * rgb2gray[ic];
          }
          ret[idx+j] = sum;
        }
      }
    }
    png_free(png_ptr, rowbuf);
    png_destroy_info_struct(png_ptr, &info_ptr);
    png_destroy_read_struct(&png_ptr, NULL, NULL);
  }else{
    fprintf(stderr, "ERROR: file extension %s not known\n", fext);
    abort();
  }
  return ret;
}

Real* readImage3_c(const char* name, struct imageFile *fdata, void* funcptr){
  void* (*cmalloc)(size_t) = malloc;
  if(funcptr) cmalloc = funcptr;
  printf("Reading image: %s (3-channel)\n", name);
  const char* fext = strrchr(name, '.');
  Real* ret = 0;
  if(!strcmp(fext, ".png")){
    struct pngdata* pngfile = readpng(name, fdata);
    png_structp png_ptr = pngfile->png_ptr;
    png_infop info_ptr = pngfile->info_ptr;
    void* rowbuf = png_malloc(png_ptr, png_get_rowbytes(png_ptr, info_ptr));
    int row = fdata->rows;
    int col = fdata->cols;
    // allocate three planes: R, G, B
    ret = (Real*) cmalloc(row * col * 3 * sizeof(Real));
    Real* r = ret;
    Real* g = ret + row * col;
    Real* b = ret + 2 * row * col;
    Real inv_scale = (fdata->typesize == 8) ? (1.0f / 255.0f) : (1.0f / 65535.0f);
    for(int i = 0; i < row; i++){
      png_read_row(png_ptr, rowbuf, NULL);
      int idx = i * col;
      if(fdata->nchann == 1){
        if(fdata->typesize == 8) {
          unsigned char* src = (unsigned char*)rowbuf;
          for(int j = 0; j < col; j++) {
            Real gray = (Real)src[j] * inv_scale;
            r[idx+j] = g[idx+j] = b[idx+j] = gray;
          }
        } else {
          uint16_t* src = (uint16_t*)rowbuf;
          for(int j = 0; j < col; j++) {
            Real gray = (Real)src[j] * inv_scale;
            r[idx+j] = g[idx+j] = b[idx+j] = gray;
          }
        }
      } else if(fdata->nchann == 3){
        if(fdata->typesize == 8) {
          unsigned char* src = (unsigned char*)rowbuf;
          for(int j = 0; j < col; j++) {
            r[idx+j] = (Real)src[3*j] * inv_scale;
            g[idx+j] = (Real)src[3*j+1] * inv_scale;
            b[idx+j] = (Real)src[3*j+2] * inv_scale;
          }
        } else {
          uint16_t* src = (uint16_t*)rowbuf;
          for(int j = 0; j < col; j++) {
            r[idx+j] = (Real)src[3*j] * inv_scale;
            g[idx+j] = (Real)src[3*j+1] * inv_scale;
            b[idx+j] = (Real)src[3*j+2] * inv_scale;
          }
        }
      }
    }
    png_free(png_ptr, rowbuf);
    png_destroy_info_struct(png_ptr, &info_ptr);
    png_destroy_read_struct(&png_ptr, NULL, NULL);
  } else {
    fprintf(stderr, "ERROR: file extension %s not known for 3-channel reading\n", fext);
    abort();
  }
  return ret;
}
void* readpng(const char* fname, struct imageFile* fdata){
  struct pngdata* data = (struct pngdata*) malloc(sizeof(struct pngdata));
  FILE *f = fopen(fname, "rb");
  if (f == NULL){
    fprintf(stderr, "pngpixel: %s: could not open file\n", fname);
    abort();
  }
  png_structp png_ptr = data->png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING,
      NULL, NULL, NULL);
  if (png_ptr == NULL){
    fprintf(stderr, "pngpixel: out of memory allocating png_struct\n");
    abort();
  }
  png_infop info_ptr = data->info_ptr = png_create_info_struct(png_ptr);
  if (info_ptr == NULL){
    fprintf(stderr, "pngpixel: out of memory allocating png_info\n");
    abort();
  }
  int bit_depth, color_type, interlace_method,
      compression_method, filter_method;
  png_init_io(png_ptr, f);
  png_read_info(png_ptr, info_ptr);
  if (!png_get_IHDR(png_ptr, info_ptr, (unsigned int*)&(fdata->rows), (unsigned int*)&(fdata->cols),
        &bit_depth, &color_type, &interlace_method,
        &compression_method, &filter_method)){
    png_error(png_ptr, "pngpixel: png_get_IHDR failed");
    abort();
  }
  fdata->type = REALIDX;
  png_start_read_image(png_ptr);
  fdata->typesize = png_get_bit_depth(png_ptr, info_ptr);
  if(fdata->typesize == 16) png_set_swap(png_ptr);
  int colortype = png_get_color_type(png_ptr, info_ptr);
  if(colortype == PNG_COLOR_TYPE_GRAY) fdata->nchann = 1;
  else if(colortype == PNG_COLOR_TYPE_RGB) fdata->nchann = 3;
  else{
    fprintf(stderr, "ERROR: color type %d not know\n", colortype);
    abort();
  }
  return data;
}

uint16_t* readRawPNG(const char* name, int *row, int *col){
  struct imageFile fdata;
  void* pngfile = readpng(name, &fdata);
  png_structp png_ptr = ((struct pngdata*)pngfile)->png_ptr;
  png_infop info_ptr = ((struct pngdata*)pngfile)->info_ptr;
  *row = fdata.rows;
  *col = fdata.cols;

  uint16_t* ret = (uint16_t*)malloc(fdata.rows * fdata.cols * sizeof(uint16_t));
  png_bytep* row_pointers = (png_bytep*)malloc(sizeof(png_bytep) * fdata.rows);
  for(int i = 0; i < fdata.rows; i++) {
    row_pointers[i] = (png_bytep)&ret[i * fdata.cols];
  }
  png_read_image(png_ptr, row_pointers);
  free(row_pointers);

  png_destroy_info_struct(png_ptr, &info_ptr);
  png_destroy_read_struct(&png_ptr, NULL, NULL);
  free(pngfile);
  return ret;
}

void* readrawpng(const char* fname, struct imageFile* fdata){
  struct pngdata* pngfile = (struct pngdata*)readpng(fname, fdata);
  png_structp png_ptr = pngfile->png_ptr;
  png_infop info_ptr = pngfile->info_ptr;
  fdata->type = (fdata->typesize == 16) ? INT_16 : INT_8;
  size_t rowbytes = png_get_rowbytes(png_ptr, info_ptr);
  unsigned int nrows = png_get_image_height(png_ptr, info_ptr);
  void* buf = malloc(rowbytes * nrows);
  png_bytep* rp = (png_bytep*)malloc(sizeof(png_bytep) * nrows);
  for(unsigned int i = 0; i < nrows; i++) rp[i] = (png_bytep)((char*)buf + i * rowbytes);
  png_read_image(png_ptr, rp);
  free(rp);
  png_destroy_info_struct(png_ptr, &info_ptr);
  png_destroy_read_struct(&png_ptr, NULL, NULL);
  free(pngfile);
  return buf;
}

void* readrawtiff(const char* fname, struct imageFile* fdata){
  TIFFSetWarningHandler(NULL);
  TIFF* tif = TIFFOpen(fname, "r");
  if(!tif){
    fprintf(stderr, "ERROR: %s not found!\n", fname);
    abort();
  }
  uint16_t sampleformat = 0, typesize = 0, nchann = 0;
  if(!TIFFGetField(tif, TIFFTAG_SAMPLEFORMAT, &sampleformat)) sampleformat = 0;
  if(sampleformat > 1){  // only integer samples supported
    fprintf(stderr, "ERROR: %s is not an integer TIFF (sampleformat=%d); use .bin for float/complex\n", fname, sampleformat);
    abort();
  }
  if(!TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &typesize)){
    fprintf(stderr, "ERROR: get typesize failed with tiff file %s!\n", fname);
    abort();
  }
  if(!TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &nchann)){
    fprintf(stderr, "ERROR: get nchann failed with tiff file %s!\n", fname);
    abort();
  }
  uint32_t w = 0, h = 0;
  TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
  TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
  fdata->rows = (int)w;
  fdata->cols = (int)h;
  fdata->nchann = (int)nchann;
  fdata->typesize = (int)typesize;
  fdata->type = (typesize == 16) ? INT_16 : INT_8;
  tsize_t scanline = TIFFScanlineSize(tif);
  void* buf = malloc((size_t)scanline * h);
  tdata_t row = _TIFFmalloc(scanline);
  for(uint32_t i = 0; i < h; i++){
    TIFFReadScanline(tif, row, i, 0);
    memcpy((char*)buf + (size_t)i * scanline, row, scanline);
  }
  _TIFFfree(row);
  TIFFClose(tif);
  return buf;
}

void* readrawbin(const char* fname, struct imageFile* fdata){
  FILE* fin = fopen(fname, "rb");
  if(!fin){
    fprintf(stderr, "ERROR: %s not found!\n", fname);
    abort();
  }
  fseek(fin, 0, SEEK_END);
  long fsize = ftell(fin);
  fseek(fin, 0, SEEK_SET);
  unsigned char hdr[20] = {0};
  if(fread(hdr, 1, 20, fin) != 20){
    fprintf(stderr, "Warning: %s is empty!\n", fname);
    fclose(fin);
    return 0;
  }
  // type@0 rows@4 cols@8 in both layouts; old hdr = int type/rows/cols (12B), new hdr = char type + pad + rows/cols/nchann/typesize (20B)
  int type = hdr[0];
  int rows, cols;
  memcpy(&rows, hdr + 4, 4);
  memcpy(&cols, hdr + 8, 4);
  if(type != REALIDX && type != COMPLEXIDX){
    fprintf(stderr, "ERROR: %s bin type %d not recognized (only float/complex allowed)\n", fname, type);
    fclose(fin);
    abort();
  }
  size_t datasz = (size_t)rows * cols * typeSizes[type];
  // pick header size by exact file-size match: 12 (old) or 20 (current)
  int hdrsize;
  if(fsize == 12 + (long)datasz)      hdrsize = 12;
  else if(fsize == 20 + (long)datasz) hdrsize = 20;
  else{
    fprintf(stderr, "ERROR: %s size mismatch (file %ld bytes, expected 12 or 20 + %zu data)\n", fname, fsize, datasz);
    fclose(fin);
    abort();
  }
  fdata->type = type;
  fdata->rows = rows;
  fdata->cols = cols;
  fdata->nchann = 1;
  fdata->typesize = typeSizes[type];
  void* buf = malloc(datasz);
  if(fseek(fin, hdrsize, SEEK_SET) != 0 || fread(buf, datasz, 1, fin) != 1){
    fprintf(stderr, "Warning: %s image data is empty!\n", fname);
    free(buf);
    fclose(fin);
    return 0;
  }
  fclose(fin);
  return buf;
}

void* readRawImage(const char* name, struct imageFile** fdata){
  *fdata = (struct imageFile*)malloc(sizeof(struct imageFile));
  const char* fext = strrchr(name, '.');
  if(!fext) fext = "";
  void* buf = 0;
  if(!strcmp(fext, ".bin")){
    buf = readrawbin(name, *fdata);
  }else if(!strcmp(fext, ".tiff") || !strcmp(fext, ".tif")){
    buf = readrawtiff(name, *fdata);
  }else if(!strcmp(fext, ".png")){
    buf = readrawpng(name, *fdata);
  }else{
    fprintf(stderr, "ERROR: file extension %s not known\n", fext);
    free(*fdata);
    *fdata = 0;
    abort();
  }
  return buf;
}

void writeComplexImage(const char* name, void* data, int row, int column){
  FILE* fout = fopen(name, "w");
  struct imageFile fdata;
  fdata.type = COMPLEXIDX;
  fdata.rows = row;
  fdata.cols = column;
  fwrite(&fdata, sizeof(struct imageFile), 1, fout);
  fwrite(data, row*column*sizeof(Real)*2, 1, fout);
  fclose(fout);
}

void writeFloatImage(const char* name, void* data, int row, int column){
  FILE* fout = fopen(name, "w");
  struct imageFile fdata;
  fdata.type = REALIDX;
  fdata.rows = row;
  fdata.cols = column;
  fwrite(&fdata, sizeof(struct imageFile), 1, fout);
  fwrite(data, row*column*sizeof(Real), 1, fout);
  fclose(fout);
}
static png_bytepp cached_rows = NULL;
static int cached_height = 0;
int writePng(const char* png_file_name, void* data , int height, int width, int bit_depth, char colored)
{
  unsigned char* pixels = (unsigned char*) data;
  png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
  if(!png_ptr) {
    printf("ERROR:png_create_write_struct\n");
    return 0;
  }
  png_set_compression_level(png_ptr,1);

  png_infop info_ptr = png_create_info_struct(png_ptr);
  if(!info_ptr) {
    printf("ERROR:png_create_info_struct\n");
    png_destroy_write_struct(&png_ptr, NULL);
    return 0;
  }

  FILE *png_file = fopen(png_file_name, "wb");
  if (!png_file) {
    png_destroy_write_struct(&png_ptr, &info_ptr);
    return -1;
  }

  png_init_io(png_ptr, png_file);
  png_set_IHDR(png_ptr, info_ptr, width, height, bit_depth, colored?PNG_COLOR_TYPE_RGB:PNG_COLOR_TYPE_GRAY,
      PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_BASE, PNG_FILTER_TYPE_BASE);

  if(colored){
    palette = (png_colorp)png_malloc(png_ptr, PNG_MAX_PALETTE_LENGTH * sizeof(png_color));
    png_set_PLTE(png_ptr, info_ptr, palette, PNG_MAX_PALETTE_LENGTH);
  }

  png_write_info(png_ptr, info_ptr);
  if (bit_depth == 16)
    png_set_swap(png_ptr);
  png_set_packing(png_ptr);

  // Optimize: reuse row pointer array if height is the same
  if(cached_rows == NULL || cached_height != height) {
    if(cached_rows) free(cached_rows);
    cached_rows = (png_bytep*)malloc(height * sizeof(png_bytep));
    cached_height = height;
  }

  int rowbytes = png_get_rowbytes(png_ptr, info_ptr);
  for (int i = 0; i < height; ++i) {
    cached_rows[i] = (png_bytep)(pixels + i * rowbytes);
  }

  png_write_image(png_ptr, cached_rows);

  if(colored){
    png_free(png_ptr, palette);
  }

  png_write_end(png_ptr, info_ptr);
  png_destroy_write_struct(&png_ptr, &info_ptr);
  fclose(png_file);
  return 0;
}
int writeJPEG(const char* filename, void* data , int height, int width, int quality)
{
  struct jpeg_compress_struct cinfo;
  struct jpeg_error_mgr jerr;
  FILE * outfile;
  JSAMPROW row_pointer[1];
  int row_stride;
  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_compress(&cinfo);
  if ((outfile = fopen(filename, "wb")) == NULL) {
    fprintf(stderr, "can't open %s\n", filename);
    exit(1);
  }
  jpeg_stdio_dest(&cinfo, outfile);
  cinfo.image_width = width;
  cinfo.image_height = height;
  cinfo.input_components = 3;
  cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&cinfo);
  jpeg_set_quality(&cinfo, quality, TRUE);
  jpeg_start_compress(&cinfo, TRUE);
  row_stride = width * 3;

  while (cinfo.next_scanline < cinfo.image_height) {
    row_pointer[0] = & data[cinfo.next_scanline * row_stride];
    jpeg_write_scanlines(&cinfo, row_pointer, 1);
  }
  jpeg_finish_compress(&cinfo);
  fclose(outfile);
  jpeg_destroy_compress(&cinfo);
  return 0;
}
int put_formula(const char* formula, int x, int y, int width, void* data, char iscolor, char rgb[3]){
  char cmd[1000] = "texFormula.sh \"";
  strcat(cmd, formula);
  strcat(cmd, "\" tmp");
  if(system(cmd)!=0){printf("Warning: cmd filed\n");}
  FILE *f = fopen("out_tmp.png", "rb");
  if (f == NULL){
    fprintf(stderr, "pngpixel: out_tmp.png: could not open file\n");
    abort();
  }
  png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING,
      NULL, NULL, NULL);
  png_infop info_ptr = png_create_info_struct(png_ptr);
  int bit_depth, color_type, interlace_method,
      compression_method, filter_method, row, col;
  png_init_io(png_ptr, f);
  png_read_info(png_ptr, info_ptr);
  png_bytep rowbuf = (png_bytep)png_malloc(png_ptr, png_get_rowbytes(png_ptr, info_ptr));
  if (!png_get_IHDR(png_ptr, info_ptr, (unsigned int*)&row, (unsigned int*)&col,
        &bit_depth, &color_type, &interlace_method,
        &compression_method, &filter_method)){
    png_error(png_ptr, "pngpixel: png_get_IHDR failed");
    abort();
  }
  png_start_read_image(png_ptr);
  for(int i = 0; i < col; i++){
    png_read_row(png_ptr, rowbuf, NULL);
    for(int j = 0; j < row; j++){
      unsigned char val = ((unsigned char*)rowbuf)[3*j];
      if(val < 200){
        if(iscolor){
          for(int ic = 0; ic < 3; ic++) ((unsigned char*)data)[3*(i*(width+x)+j+y)+ic] = rgb[ic];
        }else{
          ((pixeltype*)data)[i*(width+x)+j+y] = rgb[0];
        }
      }
    }
  }
  png_free(png_ptr, rowbuf);
  png_destroy_info_struct(png_ptr, &info_ptr);
  png_destroy_read_struct(&png_ptr, NULL, NULL);
  if(system("rm out_tmp.png")!=0){printf("Warning: cmd filed!\n");};
  if(system("rm out_tmp.pdf")!=0){printf("Warning: cmd filed!\n");};
  return 0;
}
const float TurboData[3][8][3] = {  //color, sector, fit parameterx : a+b*x+c*x*x
  {
    {48.628736, 1.26493952, 0.0179480064},
    {12.9012, 3.17599, -0.0432176},
    {550.736, -13.3905, 0.0850816},
    {-377.035, 4.95565, -0.00546875},
    {-461.663, 6.91765, -0.0158418},
    {-904.194, 12.7805, -0.0352175},
    {-397.815, 7.43316, -0.0210902},
    {-513.745, 8.50106, -0.0235486}
  },{
    {18.3699, 2.98435, -0.00590619},
    {25.5339, 2.60115, -0.000838337},
    {-65.9885, 5.48243, -0.023616},
    {-90.9164, 5.82642, -0.024485},
    {-47.1592, 5.39126, -0.0237502},
    {-65.915, 5.26759, -0.0222375},
    {1648.81, -12.6094, 0.0243797},
    {1160.21, -8.10854, 0.014018}
  },{
    {59.4351, 7.57781, -0.0720408},
    {29.4288, 9.18296, -0.0932682},
    {391.685, -2.3166, -0.0016649},
    {770.071, -8.98098, 0.0266769},
    {606.475, -7.75046, 0.0270971},
    {-638.138, 8.68843, -0.0270811},
    {1017.44, -8.76258, 0.0189386},
    {625.18, -5.14916, 0.0106199}
  }
};

void getTurboColor(Real x, int bit_depth, char* store){
  //convert to 8 bit;
  x = x / (1<<(bit_depth-8));
  if(x > 255) x = 255;
  int sec = x/32; // deside sector;
  for(int i = 0 ; i < 3; i++){
    int val = TurboData[i][sec][0] + TurboData[i][sec][1]*x + TurboData[i][sec][2]*x*x;
    if(val < 0) val = 0;
    if(val > 255) val = 255;
    store[i] = val;
  }
}
void cvtLog(Real* data, int nele){
  for(int i = 0; i < nele; i++){
    if(data[i]>1) data[i] = 1;
    if(data[i]<2e-16) data[i] = 2e-16;
    data[i] = log2(data[i])/16+1;
  }
}
void plotPng(const char* label, Real* data, char* cache, int rows, int cols, char iscolor){
  char *fname;
  if(!strrchr(label,'.')) {
    fname = (char*) malloc(strlen(label) + 4);
    memset(fname, 0, strlen(label) + 4);
    memcpy(fname, label, strlen(label));
    strcat(fname,".png");
  }else
    fname = (char*)label;
  if(iscolor){
    for(int i = 0 ; i < rows*cols; i++){
      if(data[i] >= 1) data[i] = 1;
      else if(data[i]<0) data[i] = 0;
      getTurboColor(data[i]*65535, CCDBits, cache+i*3);
    }
    writePng(fname, cache, rows, cols, 8, 1);
  }else{
    for(int i = 0 ; i < rows*cols; i++){
      if(data[i] >= 1) data[i] = 1;
      else if(data[i]<0) data[i] = 0;
      ((uint16_t*)cache)[i] = data[i] * 65535;
    }
    writePng(fname, cache, rows, cols, 16, 0);
  }
  printf("written to file %s\n", fname);
}

