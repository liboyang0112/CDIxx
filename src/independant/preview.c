// preview.c — Vulkan + SDL local preview with CUDA interop (OPAQUE_FD)
// GPU data is written directly into a shared buffer that Vulkan blits to the
// window, so the image pixels never touch the CPU.
//
// Two display modes (chosen at creation):
//   MODE_FIT : whole image fitted to the window (cuPlotter video preview).
//   MODE_UI  : interactive viewer — pan/zoom, a control bar (Log/Color/FFT +
//              slider) and a live pixel-cursor readout (gui_cdi).
//
// The window / Vulkan device / swapchain / shared buffer / src image / render
// loop plumbing is shared by both modes (setupPreview + renderLoop). Only the
// per-frame blit (buildFrame) and the event handling (onEvent) differ, and those
// are selected by the mode stored on the context — so there is a single
// implementation of everything else.

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <math.h>
#ifdef SDL3_TTF
#include <SDL3_ttf/SDL_ttf.h>
#endif
#include <vulkan/vulkan.h>
#include <assert.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <signal.h>
#include <pthread.h>
#include <stdatomic.h>

enum PreviewMode { MODE_FIT = 0, MODE_UI = 1 };

#define BAR_H    40
#define BTN_W    80
#define BTN_H    28
#define BTN_GAP  12
#define SLIDER_X 8
#define SLIDER_WF 0.4f

struct PreviewContext {
  char windowName[256];
  int imgWidth, imgHeight;   // full image size (shared-buffer allocation)
  int mode;

  // window + vulkan (created in the render thread; SDL+Vulkan must be same thread on Wayland)
  SDL_Window* window;
  VkInstance instance;
  VkPhysicalDevice physDevice;
  VkDevice device;
  VkQueue queue;
  VkSurfaceKHR surface;
  VkSwapchainKHR swapchain;
  VkFormat format;
  VkImage* images;
  uint32_t imgCount;
  VkCommandPool pool;
  VkCommandBuffer* cmdBufs;
  VkFence* fences;
  VkSemaphore* acqSems;
  VkSemaphore* rendSems;
  uint32_t frame;
  uint32_t frameCount;

  // Shared buffer (OPAQUE_FD export — CUDA writes to it directly)
  VkBuffer sharedBuf;
  VkDeviceMemory sharedMem;
  int sharedFd;
  size_t frameBytes;

  // Intermediate full-size image for buffer->image copy, then blit scales to swapchain
  VkImage srcImage;
  VkDeviceMemory srcMem;
  VkImageView srcImageView;

  // Pre-allocated Vulkan command structures
  VkCommandBufferBeginInfo binfo;
  VkImageMemoryBarrier barSrcDst;   // srcImage -> TRANSFER_DST
  VkBufferImageCopy copyRegion;     // sharedBuf -> srcImage
  VkImageMemoryBarrier barSrcSrc;   // srcImage -> TRANSFER_SRC
  VkImageMemoryBarrier barSwapDst;  // swapchain -> TRANSFER_DST (image set per-frame)
  VkImageBlit blit;
  VkImageMemoryBarrier barSwapPres; // swapchain -> PRESENT_SRC (image set per-frame)
  VkPipelineStageFlags waitStage;
  VkSubmitInfo submitInfo;
  VkPresentInfoKHR presentInfo;

  int width, height;    // swapchain/window size
  VkColorSpaceKHR colorSpace;
  uint32_t queueFam;
  VkPresentModeKHR presentMode;
  char active;

  // ---- MODE_UI only ----
  // per-frame + event hooks (the mode difference)
  void (*buildFrame)(struct PreviewContext*, VkCommandBuffer, uint32_t imgIdx);
  void (*onEvent)(struct PreviewContext*, const SDL_Event*);
  // view / processing state (written by the render thread from events, read by both)
  float zoom, pan_x, pan_y, slider_pos;
  int islog, iscolor, fft, pixelated;
  float decay;
  int cursor_x, cursor_y;
  int dragging, slider_dragging, drag_last_x, drag_last_y;
  int barDirty;
  _Atomic int recomputeNeeded;   // render -> main: processing state changed
  // control bar (host-visible coherent; rendered on CPU into barPix, mapped into barMap)
  VkBuffer barBuf;
  VkDeviceMemory barMem;
  void* barMap;
  size_t barBytes;
  uint8_t* barPix;
  VkBufferImageCopy barCopy;
#ifdef SDL3_TTF
  TTF_Font* font;
#endif

  pthread_t renderThread;
  int readyPipe[2];
  _Atomic int frameReady;  // main thread sets, render thread consumes
};

#ifdef SDL3_TTF
static TTF_Font* openBarFont(void);
#endif

// Live SDL users (one per successful createPreview*); the component owns the
// SDL/TTF lifecycle and shuts both down when the last preview is destroyed.
static _Atomic int sdlUsers = 0;

#define CHECK_VK(call) do { \
  VkResult err_ = (call); \
  if (err_ != VK_SUCCESS && err_ != VK_SUBOPTIMAL_KHR) { \
    fprintf(stderr, "[Preview] VK error line %d: %d\n", __LINE__, (int)err_); \
    exit(1); \
  } \
} while(0)

// ---------------------------- common setup helpers ----------------------------

static int setupWindow(struct PreviewContext* p) {
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    fprintf(stderr, "[Preview] SDL_Init failed: %s\n", SDL_GetError());
    return -1;
  }
  int winW = p->imgWidth / 8, winH = p->imgHeight / 8;
  if (winW > 480) winW = 480;
  if (winH > 480) winH = 480;
  if (winW < 320) winW = 320;
  if (winH < 320) winH = 320;
  p->window = SDL_CreateWindow(p->windowName, winW, winH, SDL_WINDOW_RESIZABLE);
  if (!p->window) return -1;
  return 0;
}

static int setupVulkan(struct PreviewContext* p) {
  // --- Instance ---
  Uint32 extCount = 0;
  const char* const* extNames = SDL_Vulkan_GetInstanceExtensions(&extCount);
  VkApplicationInfo ai = {};
  ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  ai.pApplicationName = "preview";
  ai.apiVersion = VK_MAKE_VERSION(1, 1, 0);
  VkInstanceCreateInfo ici = {};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &ai;
  ici.enabledExtensionCount = extCount;
  ici.ppEnabledExtensionNames = extNames;
  CHECK_VK(vkCreateInstance(&ici, NULL, &p->instance));

  // --- Device ---
  uint32_t devN;
  vkEnumeratePhysicalDevices(p->instance, &devN, NULL);
  if (devN == 0) { fprintf(stderr, "[Preview] no Vulkan physical device\n"); return -1; }
  VkPhysicalDevice* devs = malloc(devN * sizeof(VkPhysicalDevice));
  vkEnumeratePhysicalDevices(p->instance, &devN, devs);
  // Vulkan ignores CUDA_VISIBLE_DEVICES and enumerates every physical GPU in PCI
  // order; CUDA honors it. This app never calls cudaSetDevice, so the active CUDA
  // device is the FIRST entry of CUDA_VISIBLE_DEVICES. On NVIDIA both stacks
  // enumerate in PCI order, so that entry's integer is the matching Vulkan index.
  // Without this the shared buffer lands on GPU 0 while CUDA computes on GPU N and
  // cudaExternalMemoryGetMappedBuffer fails with "invalid device ordinal".
  uint32_t pick = 0;
  const char* cvd = getenv("CUDA_VISIBLE_DEVICES");
  if (cvd && *cvd) {
    char tok[64];
    strncpy(tok, cvd, sizeof(tok) - 1);
    tok[sizeof(tok) - 1] = '\0';
    char* comma = strchr(tok, ',');
    if (comma) *comma = '\0';
    int isIdx = tok[0] != '\0';
    for (char* t = tok; *t; t++)
      if (*t < '0' || *t > '9') { isIdx = 0; break; }
    if (isIdx) {
      long idx = strtol(tok, NULL, 10);
      if (idx >= 0 && (uint32_t)idx < devN) pick = (uint32_t)idx;
      else fprintf(stderr, "[Preview] CUDA_VISIBLE_DEVICES=%s out of range (%u GPUs); using device 0\n", tok, devN);
    } else {
      fprintf(stderr, "[Preview] CUDA_VISIBLE_DEVICES=%s is not a plain index; cannot map to a Vulkan GPU, using device 0\n", tok);
    }
  }
  p->physDevice = devs[pick];
  {
    VkPhysicalDeviceProperties pp;
    vkGetPhysicalDeviceProperties(p->physDevice, &pp);
    fprintf(stderr, "[Preview] Vulkan device %u/%u: %s\n", pick, devN - 1, pp.deviceName);
  }
  free(devs);

  uint32_t qN;
  vkGetPhysicalDeviceQueueFamilyProperties(p->physDevice, &qN, NULL);
  VkQueueFamilyProperties* qProps = malloc(qN * sizeof(VkQueueFamilyProperties));
  vkGetPhysicalDeviceQueueFamilyProperties(p->physDevice, &qN, qProps);
  uint32_t gfxFam = 0;
  for (uint32_t i = 0; i < qN; i++)
    if (qProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { gfxFam = i; break; }
  free(qProps);

  float prio = 1.0f;
  VkDeviceQueueCreateInfo dqci = {};
  dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  dqci.queueFamilyIndex = gfxFam;
  dqci.queueCount = 1;
  dqci.pQueuePriorities = &prio;

  const char* dexts[] = {"VK_KHR_swapchain", "VK_KHR_external_memory", "VK_KHR_external_memory_fd"};
  VkDeviceCreateInfo dci = {};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &dqci;
  dci.enabledExtensionCount = 3;
  dci.ppEnabledExtensionNames = dexts;
  CHECK_VK(vkCreateDevice(p->physDevice, &dci, NULL, &p->device));
  vkGetDeviceQueue(p->device, gfxFam, 0, &p->queue);
  p->queueFam = gfxFam;

  // --- Surface ---
  if (!SDL_Vulkan_CreateSurface(p->window, p->instance, NULL, &p->surface)) {
    fprintf(stderr, "[Preview] CreateSurface: %s\n", SDL_GetError());
    return -1;
  }

  // --- Format ---
  uint32_t fmtN;
  vkGetPhysicalDeviceSurfaceFormatsKHR(p->physDevice, p->surface, &fmtN, NULL);
  VkSurfaceFormatKHR* fmts = malloc(fmtN * sizeof(VkSurfaceFormatKHR));
  vkGetPhysicalDeviceSurfaceFormatsKHR(p->physDevice, p->surface, &fmtN, fmts);
  p->format = fmts[0].format;
  VkColorSpaceKHR cs = fmts[0].colorSpace;
  for (uint32_t i = 0; i < fmtN; i++) {
    if (fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM) { p->format = fmts[i].format; cs = fmts[i].colorSpace; break; }
    if (fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM) { p->format = fmts[i].format; cs = fmts[i].colorSpace; break; }
  }
  p->colorSpace = cs;
  free(fmts);
  return 0;
}

// (re)create the swapchain for the current window size. Called on init and on resize.
static int makeSwapchain(struct PreviewContext* p) {
  VkSurfaceCapabilitiesKHR caps;
  vkGetPhysicalDeviceSurfaceCapabilitiesKHR(p->physDevice, p->surface, &caps);
  VkExtent2D ext = caps.currentExtent;
  if (ext.width == UINT32_MAX) { ext.width = p->imgWidth; ext.height = p->imgHeight; }
  p->width = ext.width;
  p->height = ext.height;

  p->presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;

  VkSwapchainCreateInfoKHR sci = {};
  sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
  sci.surface = p->surface;
  sci.minImageCount = 3;
  sci.imageFormat = p->format;
  sci.imageColorSpace = p->colorSpace;
  sci.imageExtent = ext;
  sci.imageArrayLayers = 1;
  sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  sci.queueFamilyIndexCount = 1;
  uint32_t qfi = p->queueFam;
  sci.pQueueFamilyIndices = &qfi;
  sci.presentMode = p->presentMode;
  sci.clipped = VK_TRUE;
  CHECK_VK(vkCreateSwapchainKHR(p->device, &sci, NULL, &p->swapchain));

  vkGetSwapchainImagesKHR(p->device, p->swapchain, &p->imgCount, NULL);
  free(p->images);
  p->images = malloc(p->imgCount * sizeof(VkImage));
  vkGetSwapchainImagesKHR(p->device, p->swapchain, &p->imgCount, p->images);
  p->frame = 0;

  p->blit.dstOffsets[1].x = p->width;
  p->blit.dstOffsets[1].y = p->height;
  return 0;
}

static int recreateSwapchain(struct PreviewContext* p) {
  vkDeviceWaitIdle(p->device);
  vkDestroySwapchainKHR(p->device, p->swapchain, NULL);
  return makeSwapchain(p);
}

static int setupCommandResources(struct PreviewContext* p) {
  VkCommandPoolCreateInfo cpci = {};
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.queueFamilyIndex = p->queueFam;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  CHECK_VK(vkCreateCommandPool(p->device, &cpci, NULL, &p->pool));

  p->cmdBufs = malloc(p->imgCount * sizeof(VkCommandBuffer));
  VkCommandBufferAllocateInfo cbei = {};
  cbei.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbei.commandPool = p->pool;
  cbei.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbei.commandBufferCount = p->imgCount;
  CHECK_VK(vkAllocateCommandBuffers(p->device, &cbei, p->cmdBufs));

  p->fences = malloc(p->imgCount * sizeof(VkFence));
  for (uint32_t i = 0; i < p->imgCount; i++) {
    VkFenceCreateInfo fci = {};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    CHECK_VK(vkCreateFence(p->device, &fci, NULL, &p->fences[i]));
  }

  VkSemaphoreCreateInfo smci = {};
  smci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  p->acqSems = malloc(p->imgCount * sizeof(VkSemaphore));
  p->rendSems = malloc(p->imgCount * sizeof(VkSemaphore));
  for (uint32_t i = 0; i < p->imgCount; i++) {
    CHECK_VK(vkCreateSemaphore(p->device, &smci, NULL, &p->acqSems[i]));
    CHECK_VK(vkCreateSemaphore(p->device, &smci, NULL, &p->rendSems[i]));
  }
  return 0;
}

static int setupSharedBuffer(struct PreviewContext* p) {
  p->frameBytes = (size_t)p->imgWidth * p->imgHeight * 4;

  VkBufferCreateInfo bci = {};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = p->frameBytes;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  CHECK_VK(vkCreateBuffer(p->device, &bci, NULL, &p->sharedBuf));

  VkMemoryRequirements memReq;
  vkGetBufferMemoryRequirements(p->device, p->sharedBuf, &memReq);
  VkPhysicalDeviceMemoryProperties memProps;
  vkGetPhysicalDeviceMemoryProperties(p->physDevice, &memProps);

  uint32_t typeIdx = UINT32_MAX;
  for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
    if (!(memReq.memoryTypeBits & (1u << i))) continue;
    if (!(memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
    VkPhysicalDeviceExternalBufferInfo info;
    memset(&info, 0, sizeof(info));
    info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
    info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkExternalBufferProperties bprops;
    memset(&bprops, 0, sizeof(bprops));
    bprops.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
    vkGetPhysicalDeviceExternalBufferProperties(p->physDevice, &info, &bprops);
    if ((bprops.externalMemoryProperties.compatibleHandleTypes &
         VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) != 0) {
      typeIdx = i;
      break;
    }
  }
  if (typeIdx == UINT32_MAX) {
    fprintf(stderr, "[Preview] No memory type supports OPAQUE_FD\n");
    return -1;
  }

  VkExportMemoryAllocateInfo expInfo = {};
  expInfo.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
  expInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  VkMemoryAllocateInfo mci = {};
  mci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mci.allocationSize = memReq.size;
  mci.memoryTypeIndex = typeIdx;
  mci.pNext = &expInfo;
  CHECK_VK(vkAllocateMemory(p->device, &mci, NULL, &p->sharedMem));
  CHECK_VK(vkBindBufferMemory(p->device, p->sharedBuf, p->sharedMem, 0));

  typedef VkResult (*PFN_vkGetMemoryFdKHR)(VkDevice, const VkMemoryGetFdInfoKHR*, int*);
  PFN_vkGetMemoryFdKHR getFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(p->device, "vkGetMemoryFdKHR");
  if (!getFd) { fprintf(stderr, "[Preview] vkGetMemoryFdKHR not available\n"); return -1; }

  VkMemoryGetFdInfoKHR fdInfo = {};
  fdInfo.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
  fdInfo.memory = p->sharedMem;
  fdInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  CHECK_VK(getFd(p->device, &fdInfo, &p->sharedFd));
  return 0;
}

static int setupSrcImage(struct PreviewContext* p) {
  VkImageCreateInfo ici2 = {};
  ici2.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  ici2.imageType = VK_IMAGE_TYPE_2D;
  ici2.format = p->format;
  ici2.extent.width = p->imgWidth;
  ici2.extent.height = p->imgHeight;
  ici2.extent.depth = 1;
  ici2.mipLevels = 1;
  ici2.arrayLayers = 1;
  ici2.samples = VK_SAMPLE_COUNT_1_BIT;
  ici2.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici2.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  ici2.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  CHECK_VK(vkCreateImage(p->device, &ici2, NULL, &p->srcImage));

  VkMemoryRequirements imgMemReq;
  vkGetImageMemoryRequirements(p->device, p->srcImage, &imgMemReq);
  VkPhysicalDeviceMemoryProperties memProps;
  vkGetPhysicalDeviceMemoryProperties(p->physDevice, &memProps);
  uint32_t typeIdx = UINT32_MAX;
  for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
    if (!(imgMemReq.memoryTypeBits & (1u << i))) continue;
    if (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { typeIdx = i; break; }
  }
  VkMemoryAllocateInfo imgMci = {};
  imgMci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  imgMci.allocationSize = imgMemReq.size;
  imgMci.memoryTypeIndex = typeIdx;
  CHECK_VK(vkAllocateMemory(p->device, &imgMci, NULL, &p->srcMem));
  CHECK_VK(vkBindImageMemory(p->device, p->srcImage, p->srcMem, 0));

  VkImageViewCreateInfo ivci = {};
  ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  ivci.image = p->srcImage;
  ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
  ivci.format = p->format;
  ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  ivci.subresourceRange.levelCount = 1;
  ivci.subresourceRange.layerCount = 1;
  CHECK_VK(vkCreateImageView(p->device, &ivci, NULL, &p->srcImageView));
  return 0;
}

// (re)create the host-visible control-bar buffer for the current window width.
static int setupBar(struct PreviewContext* p) {
  if (p->barBuf) {
    if (p->barMap) vkUnmapMemory(p->device, p->barMem);
    vkDestroyBuffer(p->device, p->barBuf, NULL);
    vkFreeMemory(p->device, p->barMem, NULL);
    free(p->barPix);
    p->barBuf = 0; p->barMap = NULL; p->barPix = NULL;
  }
  p->barBytes = (size_t)p->width * BAR_H * 4;
  VkBufferCreateInfo bci = {};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = p->barBytes;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  CHECK_VK(vkCreateBuffer(p->device, &bci, NULL, &p->barBuf));

  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(p->device, p->barBuf, &req);
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(p->physDevice, &mp);
  uint32_t idx = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
    if (!(req.memoryTypeBits & (1u << i))) continue;
    if (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { idx = i; break; }
  }
  if (idx == UINT32_MAX) { fprintf(stderr, "[Preview] No host-visible memory for bar\n"); return -1; }
  VkMemoryAllocateInfo mci = {};
  mci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mci.allocationSize = req.size;
  mci.memoryTypeIndex = idx;
  CHECK_VK(vkAllocateMemory(p->device, &mci, NULL, &p->barMem));
  CHECK_VK(vkBindBufferMemory(p->device, p->barBuf, p->barMem, 0));
  CHECK_VK(vkMapMemory(p->device, p->barMem, 0, req.size, 0, &p->barMap));

  p->barPix = (uint8_t*)malloc(p->barBytes);
  memset(p->barPix, 0, p->barBytes);

  memset(&p->barCopy, 0, sizeof(p->barCopy));
  p->barCopy.bufferOffset = 0;
  p->barCopy.bufferRowLength = 0;
  p->barCopy.bufferImageHeight = BAR_H;
  p->barCopy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  p->barCopy.imageSubresource.mipLevel = 0;
  p->barCopy.imageSubresource.layerCount = 1;
  p->barCopy.imageOffset.x = 0;
  p->barCopy.imageOffset.y = p->height - BAR_H;
  p->barCopy.imageOffset.z = 0;
  p->barCopy.imageExtent.width = p->width;
  p->barCopy.imageExtent.height = BAR_H;
  p->barCopy.imageExtent.depth = 1;
  return 0;
}

static int setupCommandState(struct PreviewContext* p) {
  memset(&p->binfo, 0, sizeof(p->binfo));
  p->binfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

  memset(&p->barSrcDst, 0, sizeof(p->barSrcDst));
  p->barSrcDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  p->barSrcDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  p->barSrcDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  p->barSrcDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  p->barSrcDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  p->barSrcDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  p->barSrcDst.image = p->srcImage;
  p->barSrcDst.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  p->barSrcDst.subresourceRange.levelCount = 1;
  p->barSrcDst.subresourceRange.layerCount = 1;

  memset(&p->copyRegion, 0, sizeof(p->copyRegion));
  p->copyRegion.bufferOffset = 0;
  p->copyRegion.bufferImageHeight = p->imgWidth;  // buffer stride = cols (texels per row)
  p->copyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  p->copyRegion.imageSubresource.layerCount = 1;
  p->copyRegion.imageExtent.width = p->imgWidth;
  p->copyRegion.imageExtent.height = p->imgHeight;
  p->copyRegion.imageExtent.depth = 1;

  memset(&p->barSrcSrc, 0, sizeof(p->barSrcSrc));
  p->barSrcSrc.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  p->barSrcSrc.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  p->barSrcSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  p->barSrcSrc.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  p->barSrcSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  p->barSrcSrc.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  p->barSrcSrc.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  p->barSrcSrc.image = p->srcImage;
  p->barSrcSrc.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  p->barSrcSrc.subresourceRange.levelCount = 1;
  p->barSrcSrc.subresourceRange.layerCount = 1;

  memset(&p->barSwapDst, 0, sizeof(p->barSwapDst));
  p->barSwapDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  p->barSwapDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  p->barSwapDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  p->barSwapDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  p->barSwapDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  p->barSwapDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  p->barSwapDst.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  p->barSwapDst.subresourceRange.levelCount = 1;
  p->barSwapDst.subresourceRange.layerCount = 1;

  memset(&p->blit, 0, sizeof(p->blit));
  p->blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  p->blit.srcSubresource.layerCount = 1;
  p->blit.srcOffsets[1].x = p->imgWidth;
  p->blit.srcOffsets[1].y = p->imgHeight;
  p->blit.srcOffsets[1].z = 1;
  p->blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  p->blit.dstSubresource.layerCount = 1;
  p->blit.dstOffsets[1].x = p->width;
  p->blit.dstOffsets[1].y = p->height;
  p->blit.dstOffsets[1].z = 1;

  memset(&p->barSwapPres, 0, sizeof(p->barSwapPres));
  p->barSwapPres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  p->barSwapPres.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  p->barSwapPres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
  p->barSwapPres.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  p->barSwapPres.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  p->barSwapPres.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  p->barSwapPres.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  p->barSwapPres.subresourceRange.levelCount = 1;
  p->barSwapPres.subresourceRange.layerCount = 1;

  p->waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;

  memset(&p->submitInfo, 0, sizeof(p->submitInfo));
  p->submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  p->submitInfo.commandBufferCount = 1;
  p->submitInfo.signalSemaphoreCount = 1;

  memset(&p->presentInfo, 0, sizeof(p->presentInfo));
  p->presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
  p->presentInfo.waitSemaphoreCount = 1;
  p->presentInfo.swapchainCount = 1;
  p->presentInfo.pSwapchains = &p->swapchain;
  return 0;
}

// The common part: set up everything shared by both modes.
static int setupPreview(struct PreviewContext* p) {
  if (setupWindow(p) != 0) return -1;
  if (setupVulkan(p) != 0) return -1;
  if (makeSwapchain(p) != 0) return -1;
  if (setupCommandResources(p) != 0) return -1;
  if (setupSharedBuffer(p) != 0) return -1;
  if (setupSrcImage(p) != 0) return -1;
  if (p->mode == MODE_UI) {
    if (setupBar(p) != 0) return -1;
#ifdef SDL3_TTF
    TTF_Init();
    p->font = openBarFont();
    if (!p->font) fprintf(stderr, "[Preview] Warning: no font\n");
#endif
  }
  if (setupCommandState(p) != 0) return -1;
  return 0;
}

// ---------------------------- per-mode difference ----------------------------

// Common to both modes: copy the CUDA-written shared buffer into the full-size
// srcImage so it can be blit (scaled) into the swapchain.
static void copyImageToSrc(struct PreviewContext* p, VkCommandBuffer cmd) {
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &p->barSrcDst);
  vkCmdCopyBufferToImage(cmd, p->sharedBuf, p->srcImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &p->copyRegion);
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &p->barSrcSrc);
}

// MODE_FIT: whole shared buffer fitted to the window.
static void buildFrameFit(struct PreviewContext* p, VkCommandBuffer cmd, uint32_t imgIdx) {
  copyImageToSrc(p, cmd);
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &p->barSwapDst);
  vkCmdBlitImage(cmd, p->srcImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, p->images[imgIdx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &p->blit, VK_FILTER_LINEAR);
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 1, &p->barSwapPres);
}

// bar layout in window pixels (shared by drawBar + onEventUI)
static void bar_layout(int w, int* slider_w, int* btn_x, int* btn_y) {
  *slider_w = (int)(w * SLIDER_WF);
  int x0 = SLIDER_X + *slider_w + BTN_GAP;
  btn_x[0] = x0;
  btn_x[1] = x0 + BTN_W + BTN_GAP;
  btn_x[2] = x0 + 2*(BTN_W + BTN_GAP);
  btn_x[3] = x0 + 3*(BTN_W + BTN_GAP);
  *btn_y = (BAR_H - BTN_H) / 2;
}

// MODE_UI: image sub-rect (pan/zoom) + control bar.
static void buildFrameUI(struct PreviewContext* p, VkCommandBuffer cmd, uint32_t imgIdx) {
  copyImageToSrc(p, cmd);

  int w = p->width, dispH = p->height - BAR_H;

  // transition the swapchain image to TRANSFER_DST (needed by the bar blit and, when
  // visible, the image blit)
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &p->barSwapDst);

  // void the out-of-bounds area: clear the display region (above the bar) to black so
  // panned / zoomed-out regions don't show the stale frame
  // (vkCmdClearColorImage has no rect arg -> clears the whole image; image + bar are blitted on top)
  {
    VkClearColorValue cv = {};
    cv.float32[0] = 0.0f; cv.float32[1] = 0.0f; cv.float32[2] = 0.0f; cv.float32[3] = 1.0f;
    VkImageSubresourceRange clr = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, p->images[imgIdx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &clr);
  }

  // scale the full image into a pan/zoomed display rect (above the bar)
  float base = SDL_min((float)w / p->imgWidth, (float)dispH / p->imgHeight) * p->zoom;
  if (base < 1e-4f) base = 1e-4f;
  float ox = ((float)w - (float)p->imgWidth * base) * 0.5f + p->pan_x;   // image top-left on screen
  float oy = ((float)dispH - (float)p->imgHeight * base) * 0.5f + p->pan_y;

  // visible destination rect, clipped to the display area [0,w]x[0,dispH] so the blit
  // never gets an out-of-bounds rect (which is UB and freezes the frame on this driver)
  float d0x = ox, d0y = oy, d1x = ox + (float)p->imgWidth * base, d1y = oy + (float)p->imgHeight * base;
  if (d0x < 0) d0x = 0;
  if (d0y < 0) d0y = 0;
  if (d1x > (float)w) d1x = (float)w;
  if (d1y > (float)dispH) d1y = (float)dispH;

  if (d1x - d0x > 1.0f && d1y - d0y > 1.0f) {
    // corresponding source rect in srcImage, clipped to [0,imgW]x[0,imgH]
    float s0x = (d0x - ox) / base, s0y = (d0y - oy) / base;
    float s1x = (d1x - ox) / base, s1y = (d1y - oy) / base;
    if (s0x < 0) s0x = 0;
    if (s0y < 0) s0y = 0;
    if (s1x > (float)p->imgWidth) s1x = (float)p->imgWidth;
    if (s1y > (float)p->imgHeight) s1y = (float)p->imgHeight;

    VkImageBlit b = p->blit;
    b.srcOffsets[0].x = (int)s0x; b.srcOffsets[0].y = (int)s0y; b.srcOffsets[0].z = 0;
    b.srcOffsets[1].x = (int)s1x; b.srcOffsets[1].y = (int)s1y; b.srcOffsets[1].z = 1;
    b.dstOffsets[0].x = (int)d0x; b.dstOffsets[0].y = (int)d0y; b.dstOffsets[0].z = 0;
    b.dstOffsets[1].x = (int)d1x; b.dstOffsets[1].y = (int)d1y; b.dstOffsets[1].z = 1;
    vkCmdBlitImage(cmd, p->srcImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, p->images[imgIdx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, p->pixelated ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
  }

  // control bar (always)
  vkCmdCopyBufferToImage(cmd, p->barBuf, p->images[imgIdx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &p->barCopy);
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 1, &p->barSwapPres);
}

static void onEventFit(struct PreviewContext* p, const SDL_Event* ev) { (void)p; (void)ev; }

static void onEventUI(struct PreviewContext* p, const SDL_Event* ev) {
  int w = p->width, h = p->height, dispH = h - BAR_H;
  int slider_w = (int)(w * SLIDER_WF);
  int track_y = (BAR_H - 16) / 2;
  int btn_x[4], btn_y;
  bar_layout(w, &slider_w, btn_x, &btn_y);

  if (ev->type == SDL_EVENT_MOUSE_MOTION) {
    int mx = ev->motion.x, my = ev->motion.y;
    if (p->slider_dragging) {
      float pos = (float)(mx - SLIDER_X) / slider_w;
      if (pos < 0) pos = 0; if (pos > 1) pos = 1;
      p->slider_pos = pos; p->decay = powf(10.0f, -2.0f + 4.0f * pos);
      p->barDirty = 1; atomic_store(&p->recomputeNeeded, 1);
    } else if (p->dragging) {
      p->pan_x += mx - p->drag_last_x;
      p->pan_y += my - p->drag_last_y;
      p->drag_last_x = mx; p->drag_last_y = my;
    }
    float base = SDL_min((float)w / p->imgWidth, (float)dispH / p->imgHeight) * p->zoom;
    float dxx = ((float)w - p->imgWidth * base) / 2.0f + p->pan_x;
    float dyy = ((float)dispH - p->imgHeight * base) / 2.0f + p->pan_y;
    int px = (int)((mx - dxx) / base), py = (int)((my - dyy) / base);
    if (px < 0 || px >= p->imgWidth || py < 0 || py >= p->imgHeight) px = py = -1;
    p->cursor_x = px; p->cursor_y = py;
    p->barDirty = 1;
    atomic_store(&p->frameReady, 1);
  } else if (ev->type == SDL_EVENT_MOUSE_WHEEL) {
    const float k = 1.1f;
    p->zoom *= (ev->wheel.y > 0) ? k : ((ev->wheel.y < 0) ? 1.0f / k : 1.0f);
    if (p->zoom < 0.1f) p->zoom = 0.1f;
    if (p->zoom > 50.0f) p->zoom = 50.0f;
    p->barDirty = 1;
    atomic_store(&p->frameReady, 1);
  } else if (ev->type == SDL_EVENT_MOUSE_BUTTON_DOWN && ev->button.button == SDL_BUTTON_LEFT) {
    int mx = ev->button.x, my = ev->button.y;
    if (my >= h - BAR_H) {
      int lby = my - (h - BAR_H);
      if (mx >= SLIDER_X && mx <= SLIDER_X + slider_w && lby >= track_y - 6 && lby <= track_y + 22) {
        p->slider_dragging = 1;
        float pos = (float)(mx - SLIDER_X) / slider_w;
        if (pos < 0) pos = 0; if (pos > 1) pos = 1;
        p->slider_pos = pos; p->decay = powf(10.0f, -2.0f + 4.0f * pos);
        p->barDirty = 1; atomic_store(&p->recomputeNeeded, 1); atomic_store(&p->frameReady, 1);
      } else {
        for (int i = 0; i < 4; i++)
          if (mx >= btn_x[i] && mx <= btn_x[i] + BTN_W && lby >= btn_y && lby <= btn_y + BTN_H) {
            if (i == 0) p->islog = !p->islog;
            else if (i == 1) p->iscolor = !p->iscolor;
            else if (i == 2) p->fft = !p->fft;
            else if (i == 3) p->pixelated = !p->pixelated;
            p->barDirty = 1;
            if (i < 3) atomic_store(&p->recomputeNeeded, 1);  // Log/Color/FFT change the image
            atomic_store(&p->frameReady, 1);                   // Pixel only changes the blit filter
            break;
          }
      }
    } else {
      p->dragging = 1; p->drag_last_x = mx; p->drag_last_y = my;
    }
  } else if (ev->type == SDL_EVENT_MOUSE_BUTTON_UP && ev->button.button == SDL_BUTTON_LEFT) {
    p->dragging = 0; p->slider_dragging = 0;
  } else if (ev->type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED) {
    p->barDirty = 1;
    atomic_store(&p->frameReady, 1);
  }
}

// ---------------------------- control bar (MODE_UI) ----------------------------

static void bar_fill(struct PreviewContext* p, int x, int y, int bw, int bh,
                     Uint8 r, Uint8 g, Uint8 b, Uint8 a) {
  for (int j = y; j < y + bh; j++) {
    if (j < 0 || j >= BAR_H) continue;
    for (int i = x; i < x + bw; i++) {
      if (i < 0 || i >= p->width) continue;
      uint8_t* dp = &p->barPix[(size_t)(j * p->width + i) * 4];
      dp[0] = (r * a + dp[0] * (255 - a)) >> 8;
      dp[1] = (g * a + dp[1] * (255 - a)) >> 8;
      dp[2] = (b * a + dp[2] * (255 - a)) >> 8;
      dp[3] = 255;
    }
  }
}

#ifdef SDL3_TTF
static void bar_text(struct PreviewContext* p, const char* text, int cx, int cy,
                     Uint8 r, Uint8 g, Uint8 b) {
  if (!p->font) return;
  // Solid = 8-bit, colorkey 0 (transparent bg), 1 (text color) -> no background box.
  SDL_Surface* s = TTF_RenderText_Solid(p->font, text, strlen(text), (SDL_Color){r, g, b, 255});
  if (!s) return;
  for (int j = 0; j < s->h; j++) {
    int by = cy - s->h / 2 + j;
    if (by < 0 || by >= BAR_H) continue;
    for (int i = 0; i < s->w; i++) {
      int bx = cx - s->w / 2 + i;
      if (bx < 0 || bx >= p->width) continue;
      const Uint8* sp = (const Uint8*)s->pixels + (size_t)j * s->pitch + i;  // 8-bit
      if (*sp == 0) continue;          // colorkey (transparent) -> keep button color
      uint8_t* dp = &p->barPix[(size_t)(by * p->width + bx) * 4];
      dp[0] = r; dp[1] = g; dp[2] = b; dp[3] = 255;
    }
  }
  SDL_DestroySurface(s);
}
#endif

static void drawBar(struct PreviewContext* p) {
  int w = p->width;
  uint8_t* px = p->barPix;
  for (int i = 0; i < w * BAR_H; i++) { px[i*4]=40; px[i*4+1]=40; px[i*4+2]=40; px[i*4+3]=255; }

  int slider_w = (int)(w * SLIDER_WF);
  int track_y = (BAR_H - 16) / 2;
  bar_fill(p, SLIDER_X, track_y, slider_w, 16, 80, 80, 80, 255);
  int thumb_x = SLIDER_X + (int)(p->slider_pos * (slider_w - 12));
  bar_fill(p, thumb_x, track_y, 12, 16, 200, 200, 200, 255);

  int btn_x[4], btn_y;
  bar_layout(w, &slider_w, btn_x, &btn_y);
  struct { int r, g, b; } col[4] = {
    { p->islog   ? 40 : 70,  p->islog   ? 120 : 70, p->islog   ? 40  : 70 },
    { p->iscolor ? 100 : 70, p->iscolor ? 60  : 70, p->iscolor ? 140 : 70 },
    { p->fft     ? 40 : 70,  p->fft     ? 40  : 70, p->fft     ? 140 : 70 },
    { p->pixelated ? 160 : 70, p->pixelated ? 100 : 70, p->pixelated ? 20 : 70 }
  };
  const char* lbl[4] = {"Log", "Color", "FFT", "Pixel"};
  for (int i = 0; i < 4; i++) {
    bar_fill(p, btn_x[i], btn_y, BTN_W, BTN_H, 20, 20, 20, 255);
    bar_fill(p, btn_x[i] + 2, btn_y + 2, BTN_W - 4, BTN_H - 4, (Uint8)col[i].r, (Uint8)col[i].g, (Uint8)col[i].b, 255);
#ifdef SDL3_TTF
    bar_text(p, lbl[i], btn_x[i] + BTN_W / 2, btn_y + BTN_H / 2, 255, 255, 255);
#endif
  }
#ifdef SDL3_TTF
  char cbuf[32];
  if (p->cursor_x < 0) snprintf(cbuf, sizeof(cbuf), "  ,  ");
  else snprintf(cbuf, sizeof(cbuf), "%d, %d", p->cursor_x, p->cursor_y);
  bar_text(p, cbuf, btn_x[3] + BTN_W + 60, btn_y + BTN_H / 2, 200, 200, 200);
#endif

  vkQueueWaitIdle(p->queue);    // ensure the previous bar read is done before overwriting
  // barPix holds intended display color in RGBA; the swapchain is B8G8R8A8 -> swap R/B.
  uint8_t* map = (uint8_t*)p->barMap;
  for (size_t i = 0; i < (size_t)p->width * BAR_H; i++) {
    map[i*4]   = p->barPix[i*4+2];
    map[i*4+1] = p->barPix[i*4+1];
    map[i*4+2] = p->barPix[i*4];
    map[i*4+3] = p->barPix[i*4+3];
  }
}

// ---------------------------- render loop (common) ----------------------------

#ifdef SDL3_TTF
static const char* const FONT_CANDIDATES[] = {
  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
  "/usr/share/fonts/gnu-free/FreeSans.ttf",
  "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
  "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
};
static TTF_Font* openBarFont(void) {
  for (size_t i = 0; i < sizeof(FONT_CANDIDATES) / sizeof(FONT_CANDIDATES[0]); i++) {
    TTF_Font* f = TTF_OpenFont(FONT_CANDIDATES[i], 16);
    if (f) return f;
  }
  return NULL;
}
#endif

static int sigint_seen = 0;
static void sigintHandler(int sig) { (void)sig; _exit(1); }

static void cleanupPreview(struct PreviewContext* p) {
  if (p->device) {
    vkDeviceWaitIdle(p->device);
    if (p->swapchain) vkDestroySwapchainKHR(p->device, p->swapchain, NULL);
    if (p->barBuf) { if (p->barMap) vkUnmapMemory(p->device, p->barMem); vkDestroyBuffer(p->device, p->barBuf, NULL); vkFreeMemory(p->device, p->barMem, NULL); }
    if (p->srcImageView) vkDestroyImageView(p->device, p->srcImageView, NULL);
    if (p->srcMem) vkFreeMemory(p->device, p->srcMem, NULL);
    if (p->srcImage) vkDestroyImage(p->device, p->srcImage, NULL);
    if (p->sharedMem) vkFreeMemory(p->device, p->sharedMem, NULL);
    if (p->sharedBuf) vkDestroyBuffer(p->device, p->sharedBuf, NULL);
    for (uint32_t i = 0; i < p->imgCount; i++) {
      vkDestroyFence(p->device, p->fences[i], NULL);
      vkDestroySemaphore(p->device, p->acqSems[i], NULL);
      vkDestroySemaphore(p->device, p->rendSems[i], NULL);
    }
    vkFreeCommandBuffers(p->device, p->pool, p->imgCount, p->cmdBufs);
    vkDestroyCommandPool(p->device, p->pool, NULL);
    vkDestroyDevice(p->device, NULL);
  }
  if (p->instance) vkDestroyInstance(p->instance, NULL);
}

static void* renderLoop(void* arg) {
  struct PreviewContext* p = (struct PreviewContext*)arg;

  if (setupPreview(p) != 0) {
    write(p->readyPipe[1], "f", 1);
    return NULL;
  }
  write(p->readyPipe[1], "r", 1);

  while (p->active) {
    // drain input non-blocking so the draw is never stalled behind the event queue
    // (a blocking wait would only redraw after a gap in mouse motion)
    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
      if (ev.type == SDL_EVENT_QUIT || (ev.type == SDL_EVENT_KEY_DOWN && ev.key.key == SDLK_Q)) {
        p->active = 0;
        break;
      }
      p->onEvent(p, &ev);
    }
    if (!p->active) break;

    if (!atomic_load(&p->frameReady)) { SDL_Delay(3); continue; }
    atomic_store(&p->frameReady, 0);

    uint32_t f = p->frame;
    vkResetFences(p->device, 1, &p->fences[f]);

    uint32_t imgIdx;
    VkResult ar = vkAcquireNextImageKHR(p->device, p->swapchain, 100000000, p->acqSems[f], NULL, &imgIdx);
    if (ar == VK_ERROR_OUT_OF_DATE_KHR || ar == VK_SUBOPTIMAL_KHR) {
      recreateSwapchain(p);
      if (p->mode == MODE_UI) setupBar(p);
      continue;
    }
    if (ar != VK_SUCCESS) continue;

    if (p->mode == MODE_UI && p->barDirty) { drawBar(p); p->barDirty = 0; }

    vkResetCommandBuffer(p->cmdBufs[f], 0);
    p->barSwapDst.image = p->images[imgIdx];
    p->barSwapPres.image = p->images[imgIdx];
    vkBeginCommandBuffer(p->cmdBufs[f], &p->binfo);
    p->buildFrame(p, p->cmdBufs[f], imgIdx);
    vkEndCommandBuffer(p->cmdBufs[f]);

    p->submitInfo.pCommandBuffers = &p->cmdBufs[f];
    p->submitInfo.pSignalSemaphores = &p->rendSems[f];
    if (vkQueueSubmit(p->queue, 1, &p->submitInfo, p->fences[f]) != VK_SUCCESS)
      continue;

    p->presentInfo.pImageIndices = &imgIdx;
    p->presentInfo.pWaitSemaphores = &p->rendSems[f];
    vkQueuePresentKHR(p->queue, &p->presentInfo);

    p->frame = (f + 1) % p->imgCount;
  }

  if (p->font) TTF_CloseFont(p->font);
  if (p->window) SDL_DestroyWindow(p->window);
  cleanupPreview(p);
  return NULL;
}

// ---------------------------- public API ----------------------------

static void* initPreview(const char* windowname, int row, int col, int mode) {
  struct PreviewContext* p = (struct PreviewContext*)calloc(1, sizeof(struct PreviewContext));
  strncpy(p->windowName, windowname, sizeof(p->windowName) - 1);
  p->imgWidth = col;   // horizontal extent = columns
  p->imgHeight = row;  // vertical extent = rows
  p->mode = mode;
  p->active = 1;
  p->sharedFd = -1;
  p->zoom = 1.0f;
  p->slider_pos = 0.5f;
  p->decay = powf(10.0f, -2.0f + 4.0f * 0.5f);   // = 1.0
  p->islog = 1; p->iscolor = 1; p->fft = 0;
  p->pixelated = 0;
  if (mode == MODE_UI) { p->buildFrame = buildFrameUI; p->onEvent = onEventUI; }
  else { p->buildFrame = buildFrameFit; p->onEvent = onEventFit; }

  if (!sigint_seen) { signal(SIGINT, sigintHandler); sigint_seen = 1; }
  pipe(p->readyPipe);
  pthread_create(&p->renderThread, NULL, renderLoop, p);

  char status;
  read(p->readyPipe[0], &status, 1);
  close(p->readyPipe[0]);
  close(p->readyPipe[1]);

  if (status != 'r' || p->sharedFd < 0) {
    fprintf(stderr, "[Preview] setup failed\n");
    free(p);
    return NULL;
  }
  atomic_fetch_add(&sdlUsers, 1);   // paired with destroyPreview

  fprintf(stderr, "[Preview] %dx%d %s, %u images, buffer=%zu bytes (img %dx%d), fd=%d, mode=%s\n",
          p->width, p->height,
          (p->format == VK_FORMAT_R8G8B8A8_UNORM ? "R8G8B8A8"
             : p->format == VK_FORMAT_B8G8R8A8_UNORM ? "B8G8R8A8"
             : p->format == VK_FORMAT_R8G8B8A8_SRGB ? "R8G8B8A8_sRGB"
             : p->format == VK_FORMAT_B8G8R8A8_SRGB ? "B8G8R8A8_sRGB"
             : "fmt"),
          p->imgCount, p->frameBytes, p->imgWidth, p->imgHeight, p->sharedFd,
          mode == MODE_UI ? "UI" : "FIT");
  return p;
}

void* createPreview(const char* windowname, int row, int col) {
  return initPreview(windowname, row, col, MODE_FIT);
}

void* createPreviewUI(const char* windowname, int row, int col) {
  return initPreview(windowname, row, col, MODE_UI);
}

// Returns the OPAQUE_FD handle for CUDA import
int previewGetFd(void* ptr){
  struct PreviewContext* p = (struct PreviewContext*)ptr;
  return p->sharedFd;
}

// Returns the frame buffer size in bytes
size_t previewGetFrameBytes(void* ptr){
  struct PreviewContext* p = (struct PreviewContext*)ptr;
  return p->frameBytes;
}

// Triggers a present; the data is already in the shared buffer (written by CUDA).
void updatePreview(void* ptr, void* buffer){
  (void)buffer;
  struct PreviewContext* p = (struct PreviewContext*)ptr;
  if (!p->active) return;
  atomic_store(&p->frameReady, 1);
}

// Non-zero (and cleared) when the UI changed a processing state and the image
// must be recomputed.
int previewConsumeRecompute(void* ptr){
  struct PreviewContext* p = (struct PreviewContext*)ptr;
  return atomic_exchange(&p->recomputeNeeded, 0);
}

// Read the current UI processing state (for recomputing the display).
void previewGetState(void* ptr, float* slider_pos, int* islog, int* iscolor, int* fft, float* decay){
  struct PreviewContext* p = (struct PreviewContext*)ptr;
  if (slider_pos) *slider_pos = p->slider_pos;
  if (islog) *islog = p->islog;
  if (iscolor) *iscolor = p->iscolor;
  if (fft) *fft = p->fft;
  if (decay) *decay = p->decay;
}

int previewIsOpen(void* ptr){
  struct PreviewContext* p = (struct PreviewContext*)ptr;
  return p->active;
}

// Display-loop throttle; SDL is initialized by createPreview* (the component
// owns the SDL lifecycle, so application code never touches SDL directly).
void previewDelay(int ms){
  SDL_Delay(ms);
}

void destroyPreview(void* ptr){
  struct PreviewContext* p = (struct PreviewContext*)ptr;
  if (!p) return;
  p->active = 0;
  pthread_join(p->renderThread, NULL);
  free(p->barPix);
  free(p);
  if (atomic_fetch_sub(&sdlUsers, 1) == 1) {   // last preview: own the shutdown
#ifdef SDL3_TTF
    TTF_Quit();
#endif
    SDL_Quit();
  }
}
