#ifndef CDIXX_ABORTTRACE_H
#define CDIXX_ABORTTRACE_H

#include <execinfo.h>
#include <stdio.h>
#include <stdlib.h>

// print the call stack so an abort shows where it came from
static inline void printAbortTrace(void){
  void* frames[64];
  int n = backtrace(frames, 64);
  char** syms = backtrace_symbols(frames, n);
  if(!syms) return;
  fprintf(stderr, "backtrace (abort call site):\n");
  for(int i = 1; i < n; i++) fprintf(stderr, "  %s\n", syms[i]);
  free(syms);
}

// route every abort() through the trace; inner abort() is blue-painted -> real libc abort
#define abort() (printAbortTrace(), abort())

#endif