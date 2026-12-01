// videoWriter.cc — NVENC HEVC encoder + MP4 file writer
// Input: GPU col_rgb (3 bytes/pixel), Output: MP4 file + NAL access

#include <assert.h>
#include <fmt/core.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/intreadwrite.h>
}
// NVENC encoder (from nvenc_encode.cu in libcudaLib.so)
extern void* nvencCreate(int width, int height, int fps);
extern int   nvencEncode(void* ctx, const uint8_t* d_rgb, const uint8_t** out_nal, uint32_t* out_size);
extern void  nvencDestroy(void* ctx);

#define TIMESCALE 90000

struct video {
  // NVENC
  void* encoder;
  const uint8_t* last_nal;
  int last_nal_size;

  // MP4 muxer
  AVFormatContext* format;
  AVStream* stream;
  AVPacket* pkt;
  AVCodecParameters* codecpar;
  int frame_duration;
  int64_t frame_count;

  int width, height, fps;
};

// Detect keyframe in HEVC NAL
static int is_keyframe(const uint8_t* data, int size) {
  int p = 0;
  while (p + 5 < size) {
    if (data[p] == 0 && data[p+1] == 0 && data[p+2] == 0 && data[p+3] == 1) {
      int nal_type = (data[p+4] >> 1) & 0x3F;
      if (nal_type <= 31)
        return (nal_type == 19 || nal_type == 20);
      p += 4;
    } else {
      p++;
    }
  }
  return 0;
}

// Extract VPS/SPS/PPS for hvcC
static AVCodecParameters* extract_codecpar(const uint8_t* nal, int size, int w, int h) {
  // Scan for param sets
  struct { uint8_t* data; int size; } vps = {0}, sps = {0}, pps = {0};
  int p = 0;
  while (p + 5 < size) {
    if (nal[p] == 0 && nal[p+1] == 0 && nal[p+2] == 0 && nal[p+3] == 1) {
      int nal_type = (nal[p+4] >> 1) & 0x3F;
      int start = p + 4, end = size, q = start + 1;
      while (q + 3 < size) {
        if (nal[q] == 0 && nal[q+1] == 0 && nal[q+2] == 0 && nal[q+3] == 1) { end = q; break; }
        q++;
      }
      int len = end - start;
      if (nal_type == 32 && !vps.data) { vps.data = (uint8_t*)malloc(len); memcpy(vps.data, nal+start, len); vps.size = len; }
      else if (nal_type == 33 && !sps.data) { sps.data = (uint8_t*)malloc(len); memcpy(sps.data, nal+start, len); sps.size = len; }
      else if (nal_type == 34 && !pps.data) { pps.data = (uint8_t*)malloc(len); memcpy(pps.data, nal+start, len); pps.size = len; }
      if (vps.data && sps.data && pps.data) break;
      p = (end > p+4) ? end : p+4;
    } else p++;
  }
  if (!vps.data || !sps.data || !pps.data) return NULL;

  int total = 4 + vps.size + 5 + sps.size + 5 + pps.size + 1;
  uint8_t* hvcC = (uint8_t*)malloc(total);
  int o = 0;
  hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=1;
  memcpy(hvcC+o, vps.data, vps.size); o += vps.size;
  hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=1;
  memcpy(hvcC+o, sps.data, sps.size); o += sps.size;
  hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=1;
  memcpy(hvcC+o, pps.data, pps.size); o += pps.size;
  hvcC[o++]=0;
  free(vps.data); free(sps.data); free(pps.data);

  AVCodecParameters* cp = avcodec_parameters_alloc();
  cp->codec_id = AV_CODEC_ID_HEVC;
  cp->codec_type = AVMEDIA_TYPE_VIDEO;
  cp->width = w;
  cp->height = h;
  cp->extradata = hvcC;
  cp->extradata_size = o;
  return cp;
}

void* createVideo(const char* filepath, int row, int col, int fps, const char* unused) {
  (void)unused;

  struct video* v = (struct video*)calloc(1, sizeof(struct video));
  v->width = col;
  v->height = row;
  v->fps = fps;
  v->frame_duration = TIMESCALE / fps;

  // Create NVENC encoder
  v->encoder = nvencCreate(col, row, fps);
  if (!v->encoder) {
    fmt::println(stderr, "NVENC encoder creation failed");
    exit(1);
  }

  // MP4 output
  if (avformat_alloc_output_context2(&v->format, nullptr, "mp4", filepath) < 0) {
    fmt::println(stderr, "Could not create MP4 context");
    exit(1);
  }
  v->stream = avformat_new_stream(v->format, nullptr);
  v->stream->time_base = (AVRational){1, TIMESCALE};
  v->stream->r_frame_rate = (AVRational){fps, 1};
  // codecpar set after first frame (need VPS/SPS/PPS)

  if (!(v->format->oformat->flags & AVFMT_NOFILE)) {
    if (avio_open(&v->format->pb, filepath, AVIO_FLAG_WRITE) < 0) {
      fmt::println(stderr, "Could not open '{}'", filepath);
      exit(1);
    }
  }

  v->pkt = av_packet_alloc();
  v->last_nal = NULL;
  v->last_nal_size = 0;

  fmt::println("Video writer: NVENC HEVC {}x{} @ {} fps → {}", col, row, fps, filepath);
  return v;
}

void flushVideo(void* ptr, const void* d_rgb) {
  struct video* v = (struct video*)ptr;

  const uint8_t* nal;
  uint32_t nal_size;
  if (nvencEncode(v->encoder, (const uint8_t*)d_rgb, &nal, &nal_size) < 0)
    return;
  if (nal_size == 0) return;

  v->last_nal = nal;
  v->last_nal_size = (int)nal_size;
}

void videoWriteNal(void* ptr) {
  struct video* v = (struct video*)ptr;
  if (!v->last_nal || v->last_nal_size <= 0) return;

  const uint8_t* nal = v->last_nal;
  int nal_size = v->last_nal_size;

  // First frame: init muxer
  if (v->frame_count == 0) {
    if (!v->stream->codecpar->extradata) {
      v->codecpar = extract_codecpar(nal, nal_size, v->width, v->height);
      if (!v->codecpar) return;
      avcodec_parameters_copy(v->stream->codecpar, v->codecpar);
      v->stream->codecpar->codec_tag = MKTAG('h','v','c','1');
    }
    if (avformat_write_header(v->format, nullptr) < 0) return;
  }

  // Write packet
  AVBufferRef* buf = av_buffer_alloc(nal_size);
  if (!buf) return;
  memcpy(buf->data, nal, nal_size);
  av_packet_unref(v->pkt);
  v->pkt->data = buf->data;
  v->pkt->size = nal_size;
  v->pkt->buf = buf;
  v->pkt->pts = v->pkt->dts = v->frame_count * v->frame_duration;
  v->pkt->duration = v->frame_duration;
  v->pkt->stream_index = 0;
  if (is_keyframe(nal, nal_size))
    v->pkt->flags |= AV_PKT_FLAG_KEY;

  av_interleaved_write_frame(v->format, v->pkt);
  av_packet_unref(v->pkt);
  v->frame_count++;
}

const uint8_t* videoGetNal(void* ptr, int* size) {
  struct video* v = (struct video*)ptr;
  *size = v->last_nal_size;
  return v->last_nal;
}

void saveVideo(void* ptr) {
  struct video* v = (struct video*)ptr;

  if (v->format && v->format->pb) {
    if (v->frame_count > 0)
      av_write_trailer(v->format);
    if (!(v->format->oformat->flags & AVFMT_NOFILE))
      avio_closep(&v->format->pb);
    avformat_free_context(v->format);
  }
  if (v->pkt) av_packet_free(&v->pkt);
  if (v->codecpar) avcodec_parameters_free(&v->codecpar);
  nvencDestroy(v->encoder);
  free(v);
  fmt::println("Video saved ({} frames)", (int)v->frame_count);
}
