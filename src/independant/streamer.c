// streamer.c — fMP4 HEVC muxer + Unix socket broadcast
//
// Takes encoded NALs (from videoWriter) → fMP4 fragments → broadcast to clients
//
// Protocol on Unix socket:
//   [4-byte BE size][fMP4 data]  — repeated
//   First message: init segment (ftyp + moov)
//   Subsequent:    media segments (moof + mdat)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <poll.h>
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/intreadwrite.h>

#define MAX_CLIENTS  4
#define TIMESCALE    90000
#define MAX_BUF_SIZE (50 * 1024 * 1024)
#define IO_BUF_SIZE  (64 * 1024)

// ---------------------------------------------------------------------------
// In-memory buffer for muxer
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
// Fragment + keyframe helpers
// ---------------------------------------------------------------------------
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

static int is_keyframe(const uint8_t* data, int size) {
  int p = 0;
  while (p + 5 < size) {
    if (data[p]==0 && data[p+1]==0 && data[p+2]==0 && data[p+3]==1) {
      int nt = (data[p+4] >> 1) & 0x3F;
      if (nt <= 31) return (nt == 19 || nt == 20);
      p += 4;
    } else p++;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Extract VPS/SPS/PPS → codecpar
// ---------------------------------------------------------------------------
static AVCodecParameters* extract_codecpar(const uint8_t* nal, int size, int w, int h) {
  struct { uint8_t* d; int s; } vps={0}, sps={0}, pps={0};
  int p = 0;
  while (p + 5 < size) {
    if (nal[p]==0 && nal[p+1]==0 && nal[p+2]==0 && nal[p+3]==1) {
      int nt = (nal[p+4]>>1)&0x3F;
      int st=p+4, en=size, q=st+1;
      while(q+3<size){if(nal[q]==0&&nal[q+1]==0&&nal[q+2]==0&&nal[q+3]==1){en=q;break;}q++;}
      int len=en-st;
      if(nt==32&&!vps.d){vps.d=malloc(len);memcpy(vps.d,nal+st,len);vps.s=len;}
      else if(nt==33&&!sps.d){sps.d=malloc(len);memcpy(sps.d,nal+st,len);sps.s=len;}
      else if(nt==34&&!pps.d){pps.d=malloc(len);memcpy(pps.d,nal+st,len);pps.s=len;}
      if(vps.d&&sps.d&&pps.d)break;
      p=(en>p+4)?en:p+4;
    }else p++;
  }
  if(!vps.d||!sps.d||!pps.d)return NULL;

  int total=4+vps.s+5+sps.s+5+pps.s+1;
  uint8_t*hvcC=malloc(total);int o=0;
  hvcC[o++]=0;hvcC[o++]=0;hvcC[o++]=0;hvcC[o++]=1;memcpy(hvcC+o,vps.d,vps.s);o+=vps.s;
  hvcC[o++]=0;hvcC[o++]=0;hvcC[o++]=0;hvcC[o++]=0;hvcC[o++]=1;memcpy(hvcC+o,sps.d,sps.s);o+=sps.s;
  hvcC[o++]=0;hvcC[o++]=0;hvcC[o++]=0;hvcC[o++]=0;hvcC[o++]=1;memcpy(hvcC+o,pps.d,pps.s);o+=pps.s;
  hvcC[o++]=0;
  free(vps.d);free(sps.d);free(pps.d);

  AVCodecParameters*cp=avcodec_parameters_alloc();
  cp->codec_id=AV_CODEC_ID_HEVC;cp->codec_type=AVMEDIA_TYPE_VIDEO;
  cp->width=w;cp->height=h;cp->extradata=hvcC;cp->extradata_size=o;
  return cp;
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
        struct pollfd p={.fd=fd,.events=POLLOUT};
        if(poll(&p,1,2000)<=0)return -1;
        continue;
      }
      return -1;
    }
    t+=(size_t)w;
  }
  return 0;
}

typedef struct { int fd; int active; } Client;

typedef struct {
  char sock_path[108];
  int server_fd;
  pthread_t accept_thread;
  volatile int running;
  Client clients[MAX_CLIENTS];
  pthread_mutex_t lock;

  // fMP4
  AVFormatContext* muxer;
  AVPacket* pkt;
  AVCodecParameters* codecpar;
  MemBuf mb;
  uint8_t* init_seg;
  int init_seg_len;
  volatile int init_ready;
  int64_t moov_end, frag_start;
  int pending_frames;
  int frame_duration;
  int64_t frame_count;
  int width, height, fps;
} Streamer;

static void* accept_fn(void* arg) {
  Streamer* s = (Streamer*)arg;
  while (s->running) {
    struct pollfd pfd = {.fd=s->server_fd,.events=POLLIN};
    if (poll(&pfd,1,200)<=0) continue;
    int fd = accept(s->server_fd,NULL,NULL);
    if (fd<0) continue;

    // If init not ready, close immediately so client gets EOF and retries
    if (!s->init_ready) {
      close(fd);
      continue;
    }

    int fl=fcntl(fd,F_GETFL,0);fcntl(fd,F_SETFL,fl|O_NONBLOCK);
    int bs=4*1024*1024;setsockopt(fd,SOL_SOCKET,SO_SNDBUF,&bs,sizeof(bs));

    // Send init segment to new client
    if (s->init_seg) {
      uint32_t sz=be32((uint32_t)s->init_seg_len);
      write_full(fd,&sz,4);
      write_full(fd,s->init_seg,(size_t)s->init_seg_len);
    }

    pthread_mutex_lock(&s->lock);
    for(int i=0;i<MAX_CLIENTS;i++){
      if(!s->clients[i].active){s->clients[i].fd=fd;s->clients[i].active=1;break;}
    }
    pthread_mutex_unlock(&s->lock);
  }
  return NULL;
}

static void broadcast(Streamer* s, const uint8_t* data, int len) {
  pthread_mutex_lock(&s->lock);
  for(int i=0;i<MAX_CLIENTS;i++){
    if(!s->clients[i].active)continue;
    int fd=s->clients[i].fd;
    uint32_t sz=be32((uint32_t)len);
    if(write_full(fd,&sz,4)<0||write_full(fd,data,(size_t)len)<0){
      s->clients[i].active=0;close(fd);
    }
  }
  pthread_mutex_unlock(&s->lock);
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
void* createStream(const char* sockPath, int row, int col, int fps) {
  Streamer* s = (Streamer*)calloc(1,sizeof(Streamer));
  if(!s)return NULL;
  s->running=1;
  s->width=col;s->height=row;s->fps=fps;
  s->frame_duration=TIMESCALE/fps;

  // Socket
  strncpy(s->sock_path,sockPath,sizeof(s->sock_path)-1);
  unlink(s->sock_path);
  s->server_fd=socket(AF_UNIX,SOCK_STREAM,0);
  if(s->server_fd<0){free(s);return NULL;}
  struct sockaddr_un a={0};a.sun_family=AF_UNIX;
  strncpy(a.sun_path,s->sock_path,sizeof(a.sun_path)-1);
  if(bind(s->server_fd,(struct sockaddr*)&a,sizeof(a))<0||listen(s->server_fd,MAX_CLIENTS)<0){
    close(s->server_fd);free(s);return NULL;
  }
  chmod(s->sock_path,0666);
  pthread_mutex_init(&s->lock,NULL);
  pthread_create(&s->accept_thread,NULL,accept_fn,s);

  fprintf(stderr,"[stream] fMP4 socket: %s\n",s->sock_path);
  return s;
}

void updateStream(void* handle, const uint8_t* nal, int nalSize) {
  Streamer* s=(Streamer*)handle;
  if(!s||!s->running||!nal||nalSize<=0)return;

  // First frame or after rotation: init/re-init muxer
  if(!s->muxer){
    if(!s->codecpar){
      s->codecpar=extract_codecpar(nal,nalSize,s->width,s->height);
      if(!s->codecpar)return;
    }

    membuf_init(&s->mb);
    if(avformat_alloc_output_context2(&s->muxer,NULL,"mp4",NULL)<0)return;
    AVStream*vs=avformat_new_stream(s->muxer,NULL);
    avcodec_parameters_copy(vs->codecpar,s->codecpar);
    vs->codecpar->level=93;
    vs->time_base=(AVRational){1,TIMESCALE};
    vs->r_frame_rate=(AVRational){s->fps,1};

    unsigned char*iobuf=malloc(IO_BUF_SIZE);
    s->muxer->pb=avio_alloc_context(iobuf,IO_BUF_SIZE,1,&s->mb,
      membuf_read_cb,membuf_write_cb,membuf_seek_cb);
    if(!s->muxer->pb)return;

    AVDictionary*opts=NULL;
    av_dict_set(&opts,"movflags","empty_moov+frag_keyframe+default_base_moof",0);
    if(avformat_write_header(s->muxer,&opts)<0){av_dict_free(&opts);return;}
    av_dict_free(&opts);
    avio_flush(s->muxer->pb);
    s->moov_end=(int64_t)s->mb.size;
    s->frag_start=s->moov_end;
    if(!s->pkt)s->pkt=av_packet_alloc();
  }

  // Mux
  AVBufferRef*buf=av_buffer_alloc(nalSize);
  if(!buf)return;
  memcpy(buf->data,nal,nalSize);
  av_packet_unref(s->pkt);
  s->pkt->data=buf->data;s->pkt->size=nalSize;s->pkt->buf=buf;
  s->pkt->pts=s->pkt->dts=s->frame_count*s->frame_duration;
  s->pkt->duration=s->frame_duration;
  s->pkt->stream_index=0;
  int is_key=is_keyframe(nal,nalSize);
  if(is_key)s->pkt->flags|=AV_PKT_FLAG_KEY;

  av_interleaved_write_frame(s->muxer,s->pkt);
  av_packet_unref(s->pkt);
  s->frame_count++;
  s->pending_frames++;

  // Fragment at keyframe
  if(is_key&&s->pending_frames>1){
    avio_flush(s->muxer->pb);

    if(!s->init_ready){
      s->init_seg=malloc((size_t)s->moov_end);
      memcpy(s->init_seg,s->mb.data,(size_t)s->moov_end);
      s->init_seg_len=(int)s->moov_end;
      s->init_ready=1;
      fprintf(stderr,"[stream] init segment ready (%d bytes)\n",s->init_seg_len);
    }

    int64_t fe=find_fragment_end(s->mb.data,s->frag_start,(int64_t)s->mb.size);
    int64_t fl=fe-s->frag_start;
    if(fl>0)broadcast(s,s->mb.data+s->frag_start,(int)fl);
    s->frag_start=fe;
    s->pending_frames=0;
  }

  // Buffer rotation: re-init muxer, keep init_seg (same codec params)
  if(s->mb.size>MAX_BUF_SIZE){
    av_write_trailer(s->muxer);
    avio_context_free(&s->muxer->pb);
    avformat_free_context(s->muxer);
    s->muxer=NULL;
    membuf_free(&s->mb);
    s->pending_frames=0;
  }
}

void destroyStream(void* handle) {
  if(!handle)return;
  Streamer* s=(Streamer*)handle;
  s->running=0;

  if(s->muxer){
    av_write_trailer(s->muxer);
    avio_context_free(&s->muxer->pb);
    avformat_free_context(s->muxer);
  }
  membuf_free(&s->mb);
  if(s->pkt)av_packet_free(&s->pkt);
  if(s->codecpar)avcodec_parameters_free(&s->codecpar);

  close(s->server_fd);
  pthread_join(s->accept_thread,NULL);
  pthread_mutex_lock(&s->lock);
  for(int i=0;i<MAX_CLIENTS;i++)if(s->clients[i].active)close(s->clients[i].fd);
  pthread_mutex_unlock(&s->lock);
  pthread_mutex_destroy(&s->lock);
  unlink(s->sock_path);
  free(s->init_seg);
  free(s);
  fprintf(stderr,"[stream] destroyed\n");
}
