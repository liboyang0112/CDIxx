#pragma once
#include <atomic>
// Cooperative job termination: server_run sets the flag on cancel; recon loops check it at every iteration and break.
struct JobCancelled {}; // vestigial — no longer thrown (loops break on the flag); kept for server.cpp's catch
namespace jobctl {
inline std::atomic<bool> cancelFlag{false};
inline void requestCancel(){ cancelFlag = true; }
inline bool cancelled(){ return cancelFlag.load(); }
inline void clearCancel(){ cancelFlag = false; }
}