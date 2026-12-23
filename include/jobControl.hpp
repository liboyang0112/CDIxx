#pragma once
#include <atomic>
// Cooperative job termination: server_run sets the flag on cancel; recon loops check it at every iteration.
struct JobCancelled {}; // thrown from an iteration loop when a job is terminated
namespace jobctl {
inline std::atomic<bool> cancelFlag{false};
inline void requestCancel(){ cancelFlag = true; }
inline bool cancelled(){ return cancelFlag.load(); }
inline void clearCancel(){ cancelFlag = false; }
}