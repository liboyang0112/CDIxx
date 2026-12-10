// videoWriter.cc — NVENC HEVC encoder + MP4 file writer + fMP4 socket streamer
// Input: GPU col_rgb (3 bytes/pixel), Output: MP4 file (+ optional fMP4 broadcast)
//
// Merged from streamer.c (2026-12-10): one ffmpeg-dependent video component.
// The Unix-socket fMP4 broadcast is now owned by createVideo's sockPath
// argument; videoWriteNal feeds both sinks. Protocol on the socket (unchanged):
//   [4-byte BE size][fMP4 data]  — repeated
//   First message: init segment (ftyp + moov); subsequent: media segments.

#include <fmt/core.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <poll.h>
#include <stdint.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <sys/un.h>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/intreadwrite.h>
}
// NVENC encoder (from nvenc_encode.cu in libcudaLib.so)
extern void* nvencCreate(int width, int height, int fps);
extern int   nvencEncode(void* ctx, const uint8_t* d_rgb, uint8_t* dest, uint32_t* out_size);
extern void  nvencDestroy(void* ctx);

#define MAX_NAL_SIZE (8 * 1024 * 1024)

#define TIMESCALE      90000
#define MAX_CLIENTS    4
#define MAX_STREAM_BUF (50 * 1024 * 1024)
#define IO_BUF_SIZE    (64 * 1024)

// ---------------------------------------------------------------------------
// In-memory buffer for the fMP4 muxer
// ---------------------------------------------------------------------------
typedef struct {
  uint8_t* data;
  size_t size, capacity, pos;
} MemBuf;

static void membuf_init(MemBuf* mb) {
  mb->capacity = 1024 * 1024;
  mb->data = (uint8_t*)malloc(mb->capacity);
  mb->size = mb->pos = 0;
}
static void membuf_free(MemBuf* mb) {
  free(mb->data);
  mb->data = NULL;
  mb->size = mb->capacity = mb->pos = 0;
}
static int membuf_write_cb(void* op, const uint8_t* buf, int size) {
  MemBuf* mb = (MemBuf*)op;
  size_t end = mb->pos + (size_t)size;
  if (end > mb->capacity) {
    size_t nc = mb->capacity * 2;
    if (nc < end) nc = end;
    uint8_t* nd = (uint8_t*)realloc(mb->data, nc);
    if (!nd) return -1;
    mb->data = nd; mb->capacity = nc;
  }
  memcpy(mb->data + mb->pos, buf, (size_t)size);
  mb->pos += (size_t)size;
  if (mb->pos > mb->size) mb->size = mb->pos;
  return size;
}
static int64_t membuf_seek_cb(void* op, int64_t off, int whence) {
  MemBuf* mb = (MemBuf*)op;
  int64_t np;
  switch (whence) {
    case SEEK_SET: np = off; break;
    case SEEK_CUR: np = (int64_t)mb->pos + off; break;
    case SEEK_END: np = (int64_t)mb->size + off; break;
    default: return -1;
  }
  if (np < 0) return -1;
  mb->pos = (size_t)np;
  return np;
}
static int membuf_read_cb(void* op, uint8_t* buf, int size) { (void)op;(void)buf;(void)size; return 0; }

// ---------------------------------------------------------------------------
// Handle
// ---------------------------------------------------------------------------
struct video {
  // NVENC
  void* encoder;
  uint8_t* nal_buf;
  int last_nal_size;

  // MP4 file muxer
  AVFormatContext* format;
  AVStream* stream;
  AVPacket* pkt;
  AVCodecParameters* codecpar;
  int frame_duration;
  int64_t frame_count;

  int width, height, fps;

  // ---- fMP4 Unix-socket broadcast (optional; sockPath given at create) ----
  char sock_path[108];
  int server_fd;
  pthread_t accept_thread;
  volatile int streaming;
  struct { int fd; int active; } clients[MAX_CLIENTS];
  pthread_mutex_t lock;
  AVFormatContext* smuxer;      // fragmented mp4 over the MemBuf
  AVPacket* spkt;
  MemBuf smb;
  uint8_t* init_seg;
  int init_seg_len;
  volatile int init_ready;
  int64_t moov_end, frag_start;
  int pending_frames;
};

// ---------------------------------------------------------------------------
// HEVC NAL helpers (shared by the file and the stream path)
// ---------------------------------------------------------------------------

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
  struct { uint8_t* data; int size; } vps = {}, sps = {}, pps = {};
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
  hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=1;
  memcpy(hvcC+o, sps.data, sps.size); o += sps.size;
  hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=0; hvcC[o++]=1;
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

// End of the fMP4 fragment(s) starting at `start` (moof+mdat pairs)
static int64_t find_fragment_end(const uint8_t* data, int64_t start, int64_t end) {
  int64_t pos = start, last = start;
  while (pos + 8 <= end) {
    uint32_t sz = AV_RB32(data + pos);
    if (sz < 8 || pos + (int64_t)sz > end) break;
    if (memcmp(data + pos + 4, "moof", 4) == 0) {
      int64_t mp = pos + sz;
      if (mp + 8 <= end && memcmp(data + mp + 4, "mdat", 4) == 0) {
        uint32_t ms = AV_RB32(data + mp);
        if (mp + ms <= end) { last = mp + ms; pos = last; continue; }
      }
      break;
    } else pos += sz;
  }
  return last;
}

// ---------------------------------------------------------------------------
// Socket + client management
// ---------------------------------------------------------------------------
static uint32_t be32(uint32_t v) {
  return ((v&0xFF000000u)>>24)|((v&0x00FF0000u)>>8)|((v&0x0000FF00u)<<8)|((v&0x000000FFu)<<24);
}

static int write_full(int fd, const void* buf, size_t n) {
  size_t t=0;
  while(t<n){
    ssize_t w=write(fd,(const char*)buf+t,n-t);
    if(w<0){
      if(errno==EINTR)continue;
      if(errno==EAGAIN||errno==EWOULDBLOCK){
        struct pollfd p={.fd=fd,.events=POLLOUT,.revents=0};
        if(poll(&p,1,2000)<=0)return -1;
        continue;
      }
      return -1;
    }
    t+=(size_t)w;
  }
  return 0;
}

static void* accept_fn(void* arg) {
  struct video* v = (struct video*)arg;
  while (v->streaming) {
    struct pollfd pfd = {.fd=v->server_fd,.events=POLLIN,.revents=0};
    if (poll(&pfd,1,200)<=0) continue;
    int fd = accept(v->server_fd,NULL,NULL);
    if (fd<0) continue;

    // If init not ready, close immediately so client gets EOF and retries
    if (!v->init_ready) {
      close(fd);
      continue;
    }

    int fl=fcntl(fd,F_GETFL,0);fcntl(fd,F_SETFL,fl|O_NONBLOCK);
    int bs=4*1024*1024;setsockopt(fd,SOL_SOCKET,SO_SNDBUF,&bs,sizeof(bs));

    // Send init segment to new client
    if (v->init_seg) {
      uint32_t sz=be32((uint32_t)v->init_seg_len);
      write_full(fd,&sz,4);
      write_full(fd,v->init_seg,(size_t)v->init_seg_len);
    }

    pthread_mutex_lock(&v->lock);
    for(int i=0;i<MAX_CLIENTS;i++){
      if(!v->clients[i].active){v->clients[i].fd=fd;v->clients[i].active=1;break;}
    }
    pthread_mutex_unlock(&v->lock);
  }
  return NULL;
}

static void broadcast(struct video* v, const uint8_t* data, int len) {
  pthread_mutex_lock(&v->lock);
  for(int i=0;i<MAX_CLIENTS;i++){
    if(!v->clients[i].active)continue;
    int fd=v->clients[i].fd;
    uint32_t sz=be32((uint32_t)len);
    if(write_full(fd,&sz,4)<0||write_full(fd,data,(size_t)len)<0){
      v->clients[i].active=0;close(fd);
    }
  }
  pthread_mutex_unlock(&v->lock);
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
void* createVideo(const char* filepath, int row, int col, int fps, const char* sockPath) {
  struct video* v = (struct video*)calloc(1, sizeof(struct video));
  v->width = col;
  v->height = row;
  v->fps = fps;
  v->frame_duration = TIMESCALE / fps;
  v->server_fd = -1;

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
  v->nal_buf = (uint8_t*)malloc(MAX_NAL_SIZE);
  v->last_nal_size = 0;

  // Optional fMP4 Unix-socket broadcast (graceful: file-only on failure)
  if (sockPath && *sockPath) {
    strncpy(v->sock_path, sockPath, sizeof(v->sock_path) - 1);
    unlink(v->sock_path);
    v->server_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (v->server_fd < 0) {
      fmt::println(stderr, "stream: socket() failed — file only");
    } else {
      struct sockaddr_un a;
      memset(&a, 0, sizeof(a));
      a.sun_family = AF_UNIX;
      strncpy(a.sun_path, v->sock_path, sizeof(a.sun_path) - 1);
      if (bind(v->server_fd, (struct sockaddr*)&a, sizeof(a)) < 0 ||
          listen(v->server_fd, MAX_CLIENTS) < 0) {
        close(v->server_fd);
        v->server_fd = -1;
        fmt::println(stderr, "stream: bind/listen failed on '{}' — file only", v->sock_path);
      } else {
        chmod(v->sock_path, 0666);
        pthread_mutex_init(&v->lock, NULL);
        v->streaming = 1;
        pthread_create(&v->accept_thread, NULL, accept_fn, v);
        fprintf(stderr, "[stream] fMP4 socket: %s\n", v->sock_path);
      }
    }
  }

  fmt::println("Video writer: NVENC HEVC {}x{} @ {} fps → {}", col, row, fps, filepath);
  return v;
}

void flushVideo(void* ptr, const void* d_rgb) {
  struct video* v = (struct video*)ptr;

  uint32_t nal_size;
  if (nvencEncode(v->encoder, (const uint8_t*)d_rgb, v->nal_buf, &nal_size) < 0)
    return;
  if (nal_size == 0) return;

  v->last_nal_size = (int)nal_size;
}

// Feed one encoded NAL to the fMP4 muxer and broadcast complete fragments
static void stream_nal(struct video* v, const uint8_t* nal, int nal_size,
                       int64_t fidx, int is_key) {
  // First stream frame or after rotation: init/re-init muxer
  if (!v->smuxer) {
    membuf_init(&v->smb);
    if (avformat_alloc_output_context2(&v->smuxer, NULL, "mp4", NULL) < 0) return;
    AVStream* vs = avformat_new_stream(v->smuxer, NULL);
    avcodec_parameters_copy(vs->codecpar, v->codecpar);
    vs->codecpar->level = 93;
    vs->time_base = (AVRational){1, TIMESCALE};
    vs->r_frame_rate = (AVRational){v->fps, 1};

    unsigned char* iobuf = (unsigned char*)malloc(IO_BUF_SIZE);
    v->smuxer->pb = avio_alloc_context(iobuf, IO_BUF_SIZE, 1, &v->smb,
      membuf_read_cb, membuf_write_cb, membuf_seek_cb);
    if (!v->smuxer->pb) return;

    AVDictionary* opts = NULL;
    av_dict_set(&opts, "movflags", "empty_moov+frag_keyframe+default_base_moof", 0);
    if (avformat_write_header(v->smuxer, &opts) < 0) { av_dict_free(&opts); return; }
    av_dict_free(&opts);
    avio_flush(v->smuxer->pb);
    v->moov_end = (int64_t)v->smb.size;
    v->frag_start = v->moov_end;
    if (!v->spkt) v->spkt = av_packet_alloc();
  }

  // Mux
  AVBufferRef* buf = av_buffer_alloc(nal_size);
  if (!buf) return;
  memcpy(buf->data, nal, nal_size);
  av_packet_unref(v->spkt);
  v->spkt->data = buf->data; v->spkt->size = nal_size; v->spkt->buf = buf;
  v->spkt->pts = v->spkt->dts = fidx * v->frame_duration;
  v->spkt->duration = v->frame_duration;
  v->spkt->stream_index = 0;
  if (is_key) v->spkt->flags |= AV_PKT_FLAG_KEY;

  av_interleaved_write_frame(v->smuxer, v->spkt);
  av_packet_unref(v->spkt);
  v->pending_frames++;

  // Fragment at keyframe
  if (is_key && v->pending_frames > 1) {
    avio_flush(v->smuxer->pb);

    if (!v->init_ready) {
      v->init_seg = (uint8_t*)malloc((size_t)v->moov_end);
      memcpy(v->init_seg, v->smb.data, (size_t)v->moov_end);
      v->init_seg_len = (int)v->moov_end;
      v->init_ready = 1;
      fprintf(stderr, "[stream] init segment ready (%d bytes)\n", v->init_seg_len);
    }

    int64_t fe = find_fragment_end(v->smb.data, v->frag_start, (int64_t)v->smb.size);
    int64_t fl = fe - v->frag_start;
    if (fl > 0) broadcast(v, v->smb.data + v->frag_start, (int)fl);
    v->frag_start = fe;
    v->pending_frames = 0;
  }

  // Buffer rotation: re-init muxer, keep init_seg (same codec params)
  if (v->smb.size > MAX_STREAM_BUF) {
    av_write_trailer(v->smuxer);
    avio_context_free(&v->smuxer->pb);
    avformat_free_context(v->smuxer);
    v->smuxer = NULL;
    membuf_free(&v->smb);
    v->pending_frames = 0;
  }
}

void videoWriteNal(void* ptr) {
  struct video* v = (struct video*)ptr;
  if (v->last_nal_size <= 0) return;

  const uint8_t* nal = v->nal_buf;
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

  int64_t fidx = v->frame_count;
  int is_key = is_keyframe(nal, nal_size);

  // MP4 file (data in v->nal_buf, owned by us)
  av_packet_unref(v->pkt);
  v->pkt->data = (uint8_t*)nal;
  v->pkt->size = nal_size;
  v->pkt->buf = NULL;
  v->pkt->pts = v->pkt->dts = fidx * v->frame_duration;
  v->pkt->duration = v->frame_duration;
  v->pkt->stream_index = 0;
  if (is_key)
    v->pkt->flags |= AV_PKT_FLAG_KEY;

  av_interleaved_write_frame(v->format, v->pkt);
  av_packet_unref(v->pkt);

  // fMP4 socket broadcast
  if (v->streaming)
    stream_nal(v, nal, nal_size, fidx, is_key);

  v->frame_count++;
}

const uint8_t* videoGetNal(void* ptr, int* size) {
  struct video* v = (struct video*)ptr;
  *size = v->last_nal_size;
  return v->nal_buf;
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

  // fMP4 socket teardown
  if (v->streaming) {
    v->streaming = 0;
    pthread_join(v->accept_thread, NULL);
    if (v->smuxer) {
      av_write_trailer(v->smuxer);
      avio_context_free(&v->smuxer->pb);
      avformat_free_context(v->smuxer);
    }
    membuf_free(&v->smb);
    if (v->spkt) av_packet_free(&v->spkt);
    close(v->server_fd);
    pthread_mutex_lock(&v->lock);
    for (int i = 0; i < MAX_CLIENTS; i++)
      if (v->clients[i].active) close(v->clients[i].fd);
    pthread_mutex_unlock(&v->lock);
    pthread_mutex_destroy(&v->lock);
    unlink(v->sock_path);
    free(v->init_seg);
    fprintf(stderr, "[stream] destroyed\n");
  }

  if (v->pkt) av_packet_free(&v->pkt);
  if (v->codecpar) avcodec_parameters_free(&v->codecpar);
  nvencDestroy(v->encoder);
  free(v->nal_buf);
  fmt::println("Video saved ({} frames)", (int)v->frame_count);
  free(v);
}