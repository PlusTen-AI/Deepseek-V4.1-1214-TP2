// stall.h — the stall watch's native stacks (server/stall.py calls a model's binding, which calls this): every thread of
// this process writes its own backtrace (glibc backtrace_symbols_fd) to fd, one thread at a time, from a real-time
// signal's handler — no root, no ptrace, inside our own container. For a log only when a call made no progress for
// long (the server keeps waiting); nothing of it runs otherwise (the handler is installed at the first dump).
// A thread in an uninterruptible wait answers when it leaves it: each one gets 2 s, then the next one.
#pragma once
#include <dirent.h>
#include <execinfo.h>
#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace PLUS_NS {
namespace stall_detail {
inline std::atomic<int>& done() {
  static std::atomic<int> d{0};
  return d;
}
inline int& out_fd() {
  static int fd = 2;
  return fd;
}
inline void on_sig(int, siginfo_t*, void*) {
  void* f[48];
  const int n = backtrace(f, 48);  // (warmed up before the first signal: no lazy loading in here)
  backtrace_symbols_fd(f, n, out_fd());
  done().store(1, std::memory_order_release);
}
}  // namespace stall_detail

// Every thread's native backtrace to fd, headed by "[stall] rank R · thread <tid> <name>" (R: tag). Returns the threads
// that answered.
inline int stall_stacks(int fd, int rank) {
  using namespace stall_detail;
  static const int sig = SIGRTMIN + 7;
  static bool ready = [] {
    void* f[4];
    backtrace(f, 4);  // loads the unwinder now, outside any handler
    struct sigaction sa;
    std::memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_sig;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    return sigaction(sig, &sa, nullptr) == 0;
  }();
  if (!ready) return 0;
  out_fd() = fd;
  const pid_t pid = getpid(), self = pid_t(syscall(SYS_gettid));
  DIR* d = opendir("/proc/self/task");
  if (!d) return 0;
  int answered = 0;
  while (dirent* e = readdir(d)) {
    const int tid = std::atoi(e->d_name);
    if (tid <= 0) continue;
    char name[64] = "?", path[64];
    std::snprintf(path, sizeof path, "/proc/self/task/%d/comm", tid);
    if (FILE* f = std::fopen(path, "r")) {
      if (std::fgets(name, sizeof name, f)) name[std::strcspn(name, "\n")] = 0;
      std::fclose(f);
    }
    dprintf(fd, "[stall] rank%d · thread %d %s%s\n", rank, tid, name, tid == self ? " (the watch itself)" : "");
    if (tid == self) continue;
    done().store(0, std::memory_order_relaxed);
    if (syscall(SYS_tgkill, pid, tid, sig) != 0) continue;
    const auto t0 = std::chrono::steady_clock::now();
    while (!done().load(std::memory_order_acquire) && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2))
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (done().load(std::memory_order_acquire)) answered++;
    else dprintf(fd, "[stall] rank%d · thread %d: no answer in 2 s\n", rank, tid);
  }
  closedir(d);
  return answered;
}

}  // namespace PLUS_NS
