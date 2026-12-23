// CDIxx job server — runs reconstructions (cdi/ptycho/ssptycho/...) in worker threads.
// Server jobs set online=true: stream to cdixx_stream.sock, no Vulkan preview window.
// Usage: server_run [--sock path] [--idle-sec N]  (unix socket, default /tmp/cdixx_server.sock;
//                                            VRAM released after N idle seconds, default 300)
// GPU choice is automatic: most-free device at startup, re-checked per job with hysteresis.
//   POST /jobs      {"job":"ssptycho","workpath":"/abs/dir","configfile":"recon.cfg"} -> 202 + job id
//                  {"job":"process_ssptycho|process_ptycho|process_cdi","args":[...]} -> tracked child job running the html/ script
//   GET  /jobs      list all jobs
//   GET  /jobs/<id> job status (queued|running|done|failed, exitCode, log path)
//   GET  /          service info
//   POST /jobs/<id>/cancel  terminate a running job (stops at next iteration) or drop a queued one
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <signal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <atomic>
#include <condition_variable>
#include <ctime>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>
#include <fmt/format.h>
#include "reconJob.hpp"
#include "cuPlotter.hpp"
#include "cudaConfig.hpp"
#include "cub_wrap.hpp"

namespace fs = std::filesystem;

struct Job {
  int id = 0;
  std::string algorithm, config, workdir, logPath;
  std::vector<std::string> args; // preprocess: argv after the script name
  std::string status = "queued"; // queued | running | done | failed | cancelled
  int exitCode = -1;
  long long startedAt = 0, endedAt = 0; // epoch seconds
  double durationS = -1;                // wall-clock run time
};

static std::mutex g_mtx;
static std::condition_variable g_cv;
static std::queue<Job> g_queue;
static std::vector<Job> g_jobs;
static const std::vector<std::string> ALGORITHMS = {"cdi", "ptycho", "ssptycho", "multi_ptycho", "stripedptycho"};

// Preprocessing scripts run as tracked child jobs: bash <script> args... with cwd = script dir (html/).
static const std::vector<std::pair<std::string, std::string>> PREPROCESS = {
  {"process_ssptycho", "runProcessSSPtycho.sh"},
  {"process_ptycho",   "runProcessPtycho.sh"},
  {"process_cdi",      "runStacker.sh"},
};
static bool isPreprocess(const std::string& a){
  for(const auto& p : PREPROCESS) if(p.first == a) return true;
  return false;
}
static const char* preprocessScript(const std::string& a){
  for(const auto& p : PREPROCESS) if(p.first == a) return p.second.c_str();
  return nullptr;
}
// bin/server_run -> ../html: scripts live next to the php bridge
static std::string htmlDir(){
  std::error_code ec;
  fs::path exe = fs::read_symlink("/proc/self/exe");
  if(ec) return "";
  return (exe.parent_path().parent_path() / "html").lexically_normal().string();
}
static std::atomic<bool> g_busy{false};
static std::atomic<pid_t> g_childPid{0}; // running preprocess child (single job runner)
static std::atomic<bool> g_childKill{false};
static std::atomic<bool> g_released{true}; // nothing allocated until the first job runs
static std::atomic<long long> g_lastFinish{0};
static int g_idleSec = 300; // release VRAM after this much idle time
static int g_gpu = 0;      // device jobs run on (most idle at startup, re-checked per job)
static int g_numGpus = 1;
static const long long GPU_SWITCH_MARGIN_MIB = 1536; // switch only if another device is this much freer — avoids ping-pong with our own resident pool
static const long long SERVER_FOOTPRINT_MIB = 1024; // ~1G approximates CUB/FFT/plotter/contexts; the manager is counted exactly

// Unescape common JSON string escapes (\/, \\, \") — clients vary; paths must survive intact.
static std::string jsonUnescape(const std::string& s){
  std::string out; out.reserve(s.size());
  for(size_t i = 0; i < s.size(); i++){
    if(s[i] == '\\' && i + 1 < s.size()){
      char c = s[++i];
      if(c == '/' || c == '\\' || c == '"') out.push_back(c);
      else { out.push_back('\\'); out.push_back(c); }
    } else out.push_back(s[i]);
  }
  return out;
}

// Minimal flat-JSON string field extraction: find "key" then its quoted value.
static bool jsonField(const std::string& body, const std::string& key, std::string& out){
  std::string pat = "\"" + key + "\"";
  size_t p = body.find(pat);
  if(p == std::string::npos) return false;
  p = body.find(':', p + pat.size());
  if(p == std::string::npos) return false;
  size_t q1 = body.find('"', p + 1);
  if(q1 == std::string::npos) return false;
  size_t q2 = body.find('"', q1 + 1);
  if(q2 == std::string::npos) return false;
  out = jsonUnescape(body.substr(q1 + 1, q2 - q1 - 1));
  return true;
}

// Minimal flat-JSON string-array extraction: "args":["a","b",...] -> out.
static bool jsonArgs(const std::string& body, std::vector<std::string>& out){
  size_t p = body.find("\"args\"");
  if(p == std::string::npos) return false;
  p = body.find('[', p);
  if(p == std::string::npos) return false;
  size_t i = p + 1;
  while(i < body.size()){
    char c = body[i];
    if(c == ']') return true;
    if(c == '"'){
      size_t q2 = body.find('"', i + 1);
      if(q2 == std::string::npos) return false;
      out.push_back(jsonUnescape(body.substr(i + 1, q2 - i - 1)));
      i = q2 + 1;
    } else i++;
  }
  return false;
}

// Preprocess args become bash argv — keep them to a safe charset (scripts expand some unquoted).
static bool safeArg(const std::string& a){
  if(a.empty() || a.size() > 512) return false;
  for(char c : a)
    if(!isalnum((unsigned char)c) && c != '.' && c != '-' && c != '_' && c != '/') return false;
  return true;
}

static std::string jobJson(const Job& j){
  std::string code = (j.status == "done" || j.status == "failed") ? std::to_string(j.exitCode) : "null";
  std::string dur = j.durationS >= 0 ? fmt::format("{:.2f}", j.durationS) : "null";
  return fmt::format(R"({{"id":{},"algorithm":"{}","config":"{}","workdir":"{}","status":"{}","exitCode":{},"startedAt":{},"endedAt":{},"durationS":{},"log":"{}"}})",
                     j.id, j.algorithm, j.config, j.workdir, j.status, code, j.startedAt, j.endedAt, dur, j.logPath);
}

static void sendResponse(int fd, int code, const char* status, const std::string& body){
  std::string msg = fmt::format("HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                code, status, body.size(), body);
  size_t off = 0;
  while(off < msg.size()){
    ssize_t n = send(fd, msg.data() + off, msg.size() - off, 0);
    if(n <= 0) break;
    off += (size_t)n;
  }
}

// Run one reconstruction in-process via the abstract algorithm interface; returns the exit code.
static int runOne(const Job& j){
  auto job = makeReconJob(j.algorithm, j.config.c_str());
  if(!job) return 127;
  job->online = true; // server jobs always stream (no preview window); replaces the CDIXX_ONLINE env var
  return job->run();
}

// Release everything device-side: pool blocks, plotter buffers, FFT plans.
static void releaseVram(){
  try { plt.resetAlloc(); memMngr.freeAll(); resetCubStores(); releaseFftPlans(); } catch(...) {}
}

// Release VRAM after g_idleSec of no jobs; the next job reallocates from scratch.
static void idleWatchdog(){
  for(;;){
    std::this_thread::sleep_for(std::chrono::seconds(10));
    bool busy, released; long long last;
    {
      std::lock_guard<std::mutex> lk(g_mtx);
      busy = g_busy.load() || !g_queue.empty();
      released = g_released.load();
      last = g_lastFinish.load();
    }
    if(busy || released || last == 0) continue;
    long long idle = (long long)time(nullptr) - last;
    if(idle < g_idleSec) continue;
    fmt::println("idle {}s — releasing VRAM", idle);
    useGpu(g_gpu);
    releaseVram();
    g_released = true;
  }
}

// Run a preprocessing script as a tracked child process; returns the exit code.
// Cancel escalates SIGTERM -> SIGKILL on the child's process group.
static int runChildJob(const Job& j){
  fs::path script = fs::path(htmlDir()) / preprocessScript(j.algorithm);
  std::vector<char*> argv;
  argv.push_back(const_cast<char*>("bash"));
  argv.push_back(const_cast<char*>(script.c_str()));
  for(const auto& a : j.args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);

  pid_t pid = fork();
  if(pid < 0) return 127;
  if(pid == 0){
    setpgid(0, 0);            // own group so cancel kills bash + the tool it spawned
    execvp("bash", argv.data());
    _exit(127);
  }
  g_childPid = pid;
  g_childKill = false;

  int st = 0; bool termSent = false;
  auto graceStart = std::chrono::steady_clock::now();
  while(waitpid(pid, &st, WNOHANG) == 0){
    if(g_childKill.load()){
      if(!termSent){ kill(-pid, SIGTERM); termSent = true; graceStart = std::chrono::steady_clock::now(); }
      else if(std::chrono::duration<double>(std::chrono::steady_clock::now() - graceStart).count() > 3.0)
        kill(-pid, SIGKILL);
    }
    usleep(100 * 1000);
  }
  g_childPid = 0;
  return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

// One job at a time: the GPU is a serial resource. Job output goes to its log file.
static void jobRunner(){
  for(;;){
    Job j;
    {
      std::unique_lock<std::mutex> lk(g_mtx);
      g_cv.wait(lk, []{ return !g_queue.empty(); });
      j = g_queue.front();
      g_queue.pop();
      if(g_jobs[j.id - 1].status == "cancelled"){ // cancel requested while queued — skip execution
        g_jobs[j.id - 1].endedAt = (long long)time(nullptr);
        g_jobs[j.id - 1].durationS = 0;
        fmt::println("[job {}] cancelled (queued)", j.id);
        continue;
      }
      jobctl::clearCancel();
      g_jobs[j.id - 1].status = "running";
      g_jobs[j.id - 1].startedAt = (long long)time(nullptr);
      g_busy = true;
      g_released = false;
    }
    // most-idle device per job, with hysteresis so our own resident pool cannot cause ping-pong
    if(g_numGpus > 1){
      long long cur = gpuFreeMiB(g_gpu) + (long long)(memMngr.totalBytes() >> 20) + SERVER_FOOTPRINT_MIB; // level: manager exact + ~1G for CUB/FFT/plotter/contexts
      int best = g_gpu; long long bf = cur;
      for(int d = 0; d < g_numGpus; d++){
        long long f = gpuFreeMiB(d);
        if(f > bf + GPU_SWITCH_MARGIN_MIB){ bf = f; best = d; }
      }
      if(best != g_gpu){
        fmt::println("switching GPU {} -> {} ({} vs {} MiB free)", g_gpu, best, cur, bf);
        useGpu(g_gpu); releaseVram(); // free old device's buffers while it is still current
        g_gpu = best;
      }
    }
    if(!isPreprocess(j.algorithm)){
      useGpu(g_gpu); // worker threads start on device 0 — bind every job explicitly
      fmt::println("[job {}] running: {} {}", j.id, j.algorithm, j.config);
    } else {
      fmt::println("[job {}] running: {} {}", j.id, j.algorithm, preprocessScript(j.algorithm));
    }
    auto t0 = std::chrono::steady_clock::now();

    int logfd = open(j.logPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    int saved1 = dup(STDOUT_FILENO), saved2 = dup(STDERR_FILENO);
    if(logfd >= 0){ dup2(logfd, STDOUT_FILENO); dup2(logfd, STDERR_FILENO); }

    fs::path saved;
    bool changed = false;
    int code = 0;
    try {
      // preprocess cwd = html dir (job.workdir) so the script's relative `source myenv.sh` resolves
      if(!j.workdir.empty()){ saved = fs::current_path(); fs::current_path(j.workdir); changed = true; }
      code = isPreprocess(j.algorithm) ? runChildJob(j) : runOne(j);
    } catch(const JobCancelled&){
      fmt::println("[job {}] cancelled", j.id);
      code = 1;
    } catch(const std::exception& e){
      fmt::println("[job {}] exception: {}", j.id, e.what());
      code = 1;
    } catch(...){
      code = 1;
    }
    // return every still-leased device buffer to the pool so consecutive jobs reuse VRAM;
    // CUB static stores referenced pooled blocks, so drop them too (next job re-borrows)
    try { plt.resetAlloc(); memMngr.retrieveAll(); resetCubStores(); } catch(...) {}
    if(changed){ try { fs::current_path(saved); } catch(...) {} }

    dup2(saved1, STDOUT_FILENO); dup2(saved2, STDERR_FILENO);
    close(saved1); close(saved2);
    if(logfd >= 0) close(logfd);

    std::lock_guard<std::mutex> lk(g_mtx);
    Job& jj = g_jobs[j.id - 1];
    jj.exitCode = code;
    bool canc = isPreprocess(j.algorithm) ? g_childKill.load() : jobctl::cancelled();
    jj.status = canc ? "cancelled" : ((code == 0) ? "done" : "failed");
    jj.endedAt = (long long)time(nullptr);
    jj.durationS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    g_busy = false;
    g_lastFinish = (long long)time(nullptr);
    fmt::println("[job {}] {} (exit {}, {:.2f}s)", j.id, jj.status, jj.exitCode, jj.durationS);
  }
}

static void handleClient(int fd){
  std::string req;
  char buf[8192];
  while(req.find("\r\n\r\n") == std::string::npos){
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if(n <= 0){ close(fd); return; }
    req.append(buf, (size_t)n);
    if(req.size() > (1 << 20)){
      sendResponse(fd, 413, "Payload Too Large", R"({"error":"request too large"})");
      close(fd); return;
    }
  }
  size_t hEnd = req.find("\r\n\r\n");
  std::string head = req.substr(0, hEnd);
  std::string body = req.substr(hEnd + 4);

  std::string lower = head;
  for(char& c : lower) c = (char)std::tolower((unsigned char)c);
  size_t clPos = lower.find("content-length:");
  size_t want = (clPos != std::string::npos) ? (size_t)std::atol(head.c_str() + clPos + 15) : 0;
  while(body.size() < want){
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if(n <= 0) break;
    body.append(buf, (size_t)n);
  }

  size_t sp1 = head.find(' ');
  size_t sp2 = (sp1 == std::string::npos) ? sp1 : head.find(' ', sp1 + 1);
  if(sp1 == std::string::npos || sp2 == std::string::npos){
    sendResponse(fd, 400, "Bad Request", R"({"error":"malformed request line"})");
    close(fd); return;
  }
  std::string method = head.substr(0, sp1);
  std::string path = head.substr(sp1 + 1, sp2 - sp1 - 1);

  if(method == "GET" && (path == "/" || path == "")){
    std::string algos;
    for(size_t i = 0; i < ALGORITHMS.size(); i++)
      algos += fmt::format("{}\"{}\"", i ? "," : "", ALGORITHMS[i]);
    sendResponse(fd, 200, "OK",
      fmt::format(R"({{"service":"CDIxx job server","algorithms":[{}],"usage":{{"POST /jobs":"body {{\"job\":..., \"workpath\":..., \"configfile\":...}} -> 202 with job id","GET /jobs":"list jobs","GET /jobs/<id>":"job status"}}}})", algos));
    close(fd); return;
  }

  if(method == "POST" && (path == "/jobs" || path == "/reconstruct")){
    std::string algo, config, workdir;
    if(!jsonField(body, "job", algo)){
      sendResponse(fd, 400, "Bad Request", R"({"error":"need \"job\" string in JSON body"})");
      close(fd); return;
    }

    if(isPreprocess(algo)){ // preprocess: bash script + argv array, no config/workpath needed
      std::vector<std::string> args;
      if(!jsonArgs(body, args) || args.empty()){
        sendResponse(fd, 400, "Bad Request", R"({"error":"preprocess job needs a non-empty \"args\" string array"})");
        close(fd); return;
      }
      if(args.size() > 16){
        sendResponse(fd, 400, "Bad Request", R"({"error":"too many args"})");
        close(fd); return;
      }
      for(const auto& a : args) if(!safeArg(a)){
        sendResponse(fd, 400, "Bad Request", R"x({"error":"invalid preprocess arg (allowed: letters, digits, . - _ /)"})x");
        close(fd); return;
      }
      std::string hd = htmlDir();
      fs::path script = fs::path(hd) / preprocessScript(algo);
      if(!fs::is_regular_file(script)){
        sendResponse(fd, 500, "Internal Server Error", fmt::format(R"({{"error":"preprocess script missing: {}"}})", script.string()));
        close(fd); return;
      }
      std::string resp;
      {
        std::lock_guard<std::mutex> lk(g_mtx);
        Job j;
        j.id = (int)g_jobs.size() + 1;
        j.algorithm = algo;
        j.args = args;
        j.workdir = hd; // child cwd: html dir, so the script's relative `source myenv.sh` resolves
        j.logPath = hd + "/job_" + std::to_string(j.id) + "_" + algo + ".log";
        g_jobs.push_back(j);
        g_queue.push(j);
        resp = jobJson(j);
      }
      g_cv.notify_one();
      sendResponse(fd, 202, "Accepted", resp);
      close(fd); return;
    }

    if(!jsonField(body, "workpath", workdir) || !jsonField(body, "configfile", config)){
      sendResponse(fd, 400, "Bad Request", R"({"error":"need \"job\", \"workpath\" and \"configfile\" strings in JSON body"})");
      close(fd); return;
    }
    bool known = false;
    for(const auto& a : ALGORITHMS) if(a == algo) known = true;
    if(!known){
      sendResponse(fd, 400, "Bad Request", fmt::format(R"({{"error":"unknown job '{}'; expected one of cdi/ptycho/ssptycho/multi_ptycho/stripedptycho or process_ssptycho/process_ptycho/process_cdi"}})", algo));
      close(fd); return;
    }
    std::string cfgPath = config;
    try {
      fs::path wd(workdir);
      if(!fs::is_directory(wd)){
        sendResponse(fd, 400, "Bad Request", R"({"error":"workpath is not a directory"})");
        close(fd); return;
      }
      workdir = fs::canonical(wd).string();
      if(config[0] != '/') cfgPath = workdir + "/" + config;
      if(access(cfgPath.c_str(), R_OK) != 0){
        sendResponse(fd, 400, "Bad Request", fmt::format(R"({{"error":"configfile not readable: {}"}})", cfgPath));
        close(fd); return;
      }
    } catch(const fs::filesystem_error& e){
      sendResponse(fd, 400, "Bad Request", fmt::format(R"({{"error":"{}"}})", e.what()));
      close(fd); return;
    }
    std::string resp;
    {
      std::lock_guard<std::mutex> lk(g_mtx);
      Job j;
      j.id = (int)g_jobs.size() + 1;
      j.algorithm = algo;
      j.config = cfgPath;
      j.workdir = workdir;
      j.logPath = workdir + "/job_" + std::to_string(j.id) + "_" + algo + ".log";
      g_jobs.push_back(j);
      g_queue.push(j);
      resp = jobJson(j);
    }
    g_cv.notify_one();
    sendResponse(fd, 202, "Accepted", resp);
    close(fd); return;
  }

  if(method == "GET" && path == "/jobs"){
    std::lock_guard<std::mutex> lk(g_mtx);
    std::string arr;
    for(size_t i = 0; i < g_jobs.size(); i++)
      arr += fmt::format("{}{}", i ? "," : "", jobJson(g_jobs[i]));
    sendResponse(fd, 200, "OK", fmt::format(R"({{"jobs":[{}]}})", arr));
    close(fd); return;
  }

  if(method == "GET" && path.rfind("/jobs/", 0) == 0){
    int id = std::atoi(path.c_str() + 6);
    std::lock_guard<std::mutex> lk(g_mtx);
    if(id >= 1 && (size_t)id <= g_jobs.size()){
      sendResponse(fd, 200, "OK", jobJson(g_jobs[id - 1]));
    } else {
      sendResponse(fd, 404, "Not Found", R"({"error":"no such job"})");
    }
    close(fd); return;
  }

  if(method == "POST" && path.rfind("/jobs/", 0) == 0){ // POST /jobs/<id>/cancel
    std::string rest = path.substr(6);
    size_t slash = rest.find('/');
    if(slash != std::string::npos && rest.substr(slash) == "/cancel"){
      int id = std::atoi(rest.c_str());
      std::lock_guard<std::mutex> lk(g_mtx);
      if(id < 1 || (size_t)id > g_jobs.size()){
        sendResponse(fd, 404, "Not Found", R"({"error":"no such job"})");
      } else {
        Job& jc = g_jobs[id - 1];
        if(jc.status == "running"){
          if(isPreprocess(jc.algorithm)){
            g_childKill = true; // runChildJob escalates SIGTERM -> SIGKILL on the child group
            pid_t p = g_childPid.load();
            if(p > 0) kill(-p, SIGTERM);
          } else {
            jobctl::requestCancel();
          }
          sendResponse(fd, 200, "OK", fmt::format(R"({{"id":{},"status":"cancelling"}})", id));
        } else if(jc.status == "queued"){
          jc.status = "cancelled"; // jobRunner skips it at dequeue time
          sendResponse(fd, 200, "OK", fmt::format(R"({{"id":{},"status":"cancelled"}})", id));
        } else {
          sendResponse(fd, 409, "Conflict", fmt::format(R"({{"error":"job {} is {}"}})", id, jc.status.c_str()));
        }
      }
    } else {
      sendResponse(fd, 404, "Not Found", R"({"error":"unknown endpoint"})");
    }
    close(fd); return;
  }

  sendResponse(fd, 404, "Not Found", R"({"error":"unknown endpoint"})");
  close(fd);
}

static std::string g_sockPath;
static void cleanupAndExit(int){ unlink(g_sockPath.c_str()); _exit(0); }

int main(int argc, char** argv){
  std::string sockPath = "/tmp/cdixx_server.sock";
  for(int i = 1; i < argc; i++){
    if(std::strcmp(argv[i], "--sock") == 0 && i + 1 < argc) sockPath = argv[++i];
    else if(std::strcmp(argv[i], "--idle-sec") == 0 && i + 1 < argc) g_idleSec = std::atoi(argv[++i]);
  }

  g_numGpus = gpuCount(); // pick the most idle GPU at startup (policy lives in src/gpu)
  if(g_numGpus > 0){
    g_gpu = pickIdleGpu();
    fmt::println("selected GPU {} of {} (most free)", g_gpu, g_numGpus);
  }
  std::signal(SIGPIPE, SIG_IGN);
  std::setvbuf(stdout, nullptr, _IOLBF, 0);

  std::thread(jobRunner).detach();
  std::thread(idleWatchdog).detach();

  int s = socket(AF_UNIX, SOCK_STREAM, 0);
  if(s < 0){ fmt::println("socket: {}", strerror(errno)); return 1; }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sockPath.c_str(), sizeof(addr.sun_path) - 1);
  unlink(sockPath.c_str()); // stale socket from a dead run
  if(bind(s, (sockaddr*)&addr, sizeof(addr)) < 0){ fmt::println("bind {}: {}", sockPath, strerror(errno)); return 1; }
  chmod(sockPath.c_str(), 0666); // php-fpm (www-data) must be able to connect
  if(listen(s, 16) < 0){ fmt::println("listen: {}", strerror(errno)); return 1; }
  g_sockPath = sockPath;
  std::signal(SIGINT, cleanupAndExit);
  std::signal(SIGTERM, cleanupAndExit);
  fmt::println("CDIxx job server listening on unix socket {}", sockPath);

  for(;;){
    int fd = accept(s, nullptr, nullptr);
    if(fd < 0) continue;
    std::thread(handleClient, fd).detach();
  }
}