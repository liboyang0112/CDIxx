// nvenc_encode.cu — NVENC HEVC encoder
// Input: GPU col_rgb (3 bytes/pixel), Output: Annex B NAL in host buffer
// NVENC requires 4-byte ABGR; we convert on the fly.

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvEncodeAPI.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NUM_IN_BUF  4
#define NUM_OUT_BUF 4
#define MAX_NAL_SIZE (8 * 1024 * 1024)

// Convert packed RGB (3 B/px) → ABGR (4 B/px)
// ABGR on little-endian: 32-bit word = A<<24|B<<16|G<<8|R
// So memory bytes: [R, G, B, A]
__global__ void rgbToABGR(const uint8_t* __restrict__ rgb, uint8_t* __restrict__ abgr, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    uint8_t r = rgb[i*3], g = rgb[i*3+1], b = rgb[i*3+2];
    abgr[i*4+0] = r;
    abgr[i*4+1] = g;
    abgr[i*4+2] = b;
    abgr[i*4+3] = 255;
  }
}

struct NvencCtx {
  void* encoder;
  NV_ENCODE_API_FUNCTION_LIST nvenc;
  CUcontext cuCtx;
  int width, height, fps;
  int64_t frame_idx;
  int64_t ts_us;
  int frame_us;
  int inBuf;
  uint8_t* d_in[NUM_IN_BUF];
  NV_ENC_INPUT_PTR d_inp[NUM_IN_BUF];
  NV_ENC_OUTPUT_PTR d_out[NUM_OUT_BUF];
  uint8_t* out_buf;
  uint32_t out_size;
};

static void nvencCheck(NVENCSTATUS st, const char* msg, NvencCtx* ctx) {
  if (st != NV_ENC_SUCCESS) {
    const char* e = ctx->nvenc.nvEncGetLastErrorString ?
      ctx->nvenc.nvEncGetLastErrorString(ctx->encoder) : "unknown";
    fprintf(stderr, "[nvenc] %s: %s\n", msg, e);
    exit(1);
  }
}

void* nvencCreate(int width, int height, int fps) {
  NvencCtx* ctx = (NvencCtx*)calloc(1, sizeof(NvencCtx));
  if (!ctx) return NULL;
  ctx->width = width;
  ctx->height = height;
  ctx->fps = fps;
  ctx->frame_us = 1000000 / fps;
  ctx->frame_idx = 0;
  ctx->ts_us = 0;
  ctx->inBuf = 0;

  cuInit(0);
  cuCtxGetCurrent(&ctx->cuCtx);
  if (!ctx->cuCtx) {
    CUdevice dev; cuDeviceGet(&dev, 0);
    cuCtxCreate(&ctx->cuCtx, 0, 0, dev);
  }

  ctx->nvenc.version = NV_ENCODE_API_FUNCTION_LIST_VER;
  if (NvEncodeAPICreateInstance(&ctx->nvenc) != 0) {
    fprintf(stderr, "[nvenc] NvEncodeAPICreateInstance failed\n");
    free(ctx);
    return NULL;
  }

  NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp = {0};
  sp.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
  sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
  sp.device = (void*)ctx->cuCtx;
  sp.apiVersion = NVENCAPI_VERSION;
  ctx->nvenc.nvEncOpenEncodeSessionEx(&sp, &ctx->encoder);
  nvencCheck(NV_ENC_SUCCESS, "OpenSession", ctx);

  NV_ENC_INITIALIZE_PARAMS ip = {0};
  ip.version = NV_ENC_INITIALIZE_PARAMS_VER;
  ip.encodeGUID = NV_ENC_CODEC_HEVC_GUID;
  ip.presetGUID = NV_ENC_PRESET_P3_GUID;
  ip.encodeWidth = width;
  ip.encodeHeight = height;
  ip.darWidth = width;
  ip.darHeight = height;
  ip.frameRateNum = fps;
  ip.frameRateDen = 1;
  ip.enablePTD = 1;
  ip.tuningInfo = NV_ENC_TUNING_INFO_LOW_LATENCY;

  NV_ENC_CONFIG cfg = {0};
  cfg.version = NV_ENC_CONFIG_VER;
  cfg.profileGUID = NV_ENC_CODEC_PROFILE_AUTOSELECT_GUID;
  cfg.frameFieldMode = NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME;
  cfg.gopLength = fps;
  cfg.frameIntervalP = 1;
  cfg.encodeCodecConfig.hevcConfig.chromaFormatIDC = 1;
  cfg.encodeCodecConfig.hevcConfig.idrPeriod = fps;
  cfg.rcParams.version = NV_ENC_RC_PARAMS_VER;
  cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
  cfg.rcParams.averageBitRate = 8000000;
  cfg.rcParams.maxBitRate = 12000000;
  cfg.rcParams.vbvBufferSize = 12000000;
  ip.encodeConfig = &cfg;

  ctx->nvenc.nvEncInitializeEncoder(ctx->encoder, &ip);
  nvencCheck(NV_ENC_SUCCESS, "InitEncoder", ctx);

  // Register ABGR input buffers (4 bytes/pixel)
  size_t abgr_bytes = (size_t)width * height * 4;
  for (int i = 0; i < NUM_IN_BUF; i++) {
    cudaMalloc((void**)&ctx->d_in[i], abgr_bytes);
    NV_ENC_REGISTER_RESOURCE rr = {0};
    rr.version = NV_ENC_REGISTER_RESOURCE_VER;
    rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr.width = width; rr.height = height; rr.pitch = width * 4;
    rr.resourceToRegister = ctx->d_in[i];
    rr.bufferFormat = NV_ENC_BUFFER_FORMAT_ABGR;
    rr.bufferUsage = NV_ENC_INPUT_IMAGE;
    ctx->nvenc.nvEncRegisterResource(ctx->encoder, &rr);
    nvencCheck(NV_ENC_SUCCESS, "RegisterResource", ctx);
    NV_ENC_MAP_INPUT_RESOURCE mr = {0};
    mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    mr.registeredResource = rr.registeredResource;
    ctx->nvenc.nvEncMapInputResource(ctx->encoder, &mr);
    nvencCheck(NV_ENC_SUCCESS, "MapInput", ctx);
    ctx->d_inp[i] = mr.mappedResource;
  }

  for (int i = 0; i < NUM_OUT_BUF; i++) {
    NV_ENC_CREATE_BITSTREAM_BUFFER cb = {0};
    cb.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    ctx->nvenc.nvEncCreateBitstreamBuffer(ctx->encoder, &cb);
    nvencCheck(NV_ENC_SUCCESS, "CreateBitstream", ctx);
    ctx->d_out[i] = cb.bitstreamBuffer;
  }

  ctx->out_buf = (uint8_t*)malloc(MAX_NAL_SIZE);
  ctx->out_size = 0;

  fprintf(stderr, "[nvenc] HEVC %dx%d @ %d fps (RGB input)\n", width, height, fps);
  return ctx;
}

int nvencEncode(void* handle, const uint8_t* d_rgb, const uint8_t** out_nal, uint32_t* out_size) {
  NvencCtx* ctx = (NvencCtx*)handle;
  if (!ctx) return -1;

  int buf = ctx->inBuf;
  int n = ctx->width * ctx->height;

  // Convert RGB (3B) → ABGR (4B) into registered buffer
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  rgbToABGR<<<blocks, threads>>>(d_rgb, ctx->d_in[buf], n);

  NV_ENC_PIC_PARAMS pp = {0};
  pp.version = NV_ENC_PIC_PARAMS_VER;
  pp.inputWidth = ctx->width;
  pp.inputHeight = ctx->height;
  pp.inputPitch = ctx->width * 4;
  pp.inputBuffer = ctx->d_inp[buf];
  pp.outputBitstream = ctx->d_out[ctx->frame_idx % NUM_OUT_BUF];
  pp.bufferFmt = NV_ENC_BUFFER_FORMAT_ABGR;
  pp.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
  pp.inputTimeStamp = (uint64_t)ctx->ts_us;
  pp.inputDuration = (uint64_t)ctx->frame_us;

  NVENCSTATUS st = ctx->nvenc.nvEncEncodePicture(ctx->encoder, &pp);
  if (st != NV_ENC_SUCCESS) {
    fprintf(stderr, "[nvenc] EncodePicture: %s\n",
            ctx->nvenc.nvEncGetLastErrorString(ctx->encoder));
    return -1;
  }

  NV_ENC_LOCK_BITSTREAM lb = {0};
  lb.version = NV_ENC_LOCK_BITSTREAM_VER;
  lb.outputBitstream = ctx->d_out[ctx->frame_idx % NUM_OUT_BUF];
  st = ctx->nvenc.nvEncLockBitstream(ctx->encoder, &lb);
  if (st != NV_ENC_SUCCESS) {
    fprintf(stderr, "[nvenc] LockBitstream: %s\n",
            ctx->nvenc.nvEncGetLastErrorString(ctx->encoder));
    return -1;
  }

  if (lb.bitstreamSizeInBytes > 0 && lb.bitstreamSizeInBytes < MAX_NAL_SIZE) {
    memcpy(ctx->out_buf, lb.bitstreamBufferPtr, lb.bitstreamSizeInBytes);
    ctx->out_size = lb.bitstreamSizeInBytes;
  } else {
    ctx->out_size = 0;
  }

  ctx->nvenc.nvEncUnlockBitstream(ctx->encoder, ctx->d_out[ctx->frame_idx % NUM_OUT_BUF]);

  ctx->inBuf = (buf + 1) % NUM_IN_BUF;
  ctx->frame_idx++;
  ctx->ts_us += ctx->frame_us;

  *out_nal = ctx->out_buf;
  *out_size = ctx->out_size;
  return 0;
}

void nvencDestroy(void* handle) {
  NvencCtx* ctx = (NvencCtx*)handle;
  if (!ctx) return;
  for (int i = 0; i < NUM_IN_BUF; i++)
    ctx->nvenc.nvEncUnmapInputResource(ctx->encoder, ctx->d_inp[i]);
  for (int i = 0; i < NUM_OUT_BUF; i++)
    ctx->nvenc.nvEncDestroyBitstreamBuffer(ctx->encoder, ctx->d_out[i]);
  for (int i = 0; i < NUM_IN_BUF; i++)
    cudaFree(ctx->d_in[i]);
  ctx->nvenc.nvEncDestroyEncoder(ctx->encoder);
  free(ctx->out_buf);
  free(ctx);
  fprintf(stderr, "[nvenc] destroyed\n");
}
