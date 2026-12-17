// io.h — the row store's asynchronous O_DIRECT reads (Linux, host only, raw syscalls: no liburing / libaio needed):
//   Uring — io_uring with registered files and one registered buffer (READ_FIXED), ported from
//           DeepSeekV4.1-Flash-Pico engine/engram/uring.h (MIT, Copyright (c) 2026 Andy Shu);
//   Aio   — Linux native AIO (io_setup / io_submit), completions reaped from the user-space ring (as fio's
//           userspace_reap) with io_getevents as the fallback; for a container whose seccomp profile refuses io_uring
//           (Docker's default since 25.0) — no host or container setting changes.
// One thread owns an engine. read() queues, submit() hands the queue to the kernel, reap() takes completions without
// blocking, wait_one() blocks until at least one completes.
#pragma once
#ifdef __linux__
#include <linux/aio_abi.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/engram/engram_host.h"

namespace PLUS_NS {
namespace engram {

struct IoDone {
  uint64_t tag;
  int res;  // bytes read, or −errno
};

class IoEngine {
 public:
  virtual ~IoEngine() = default;
  virtual bool read(int file, void* buf, unsigned len, uint64_t off, uint64_t tag) = 0;  // false: queue full
  virtual void submit() = 0;
  virtual void wait_one() = 0;
  virtual int reap(IoDone* out, int max) = 0;
  virtual const char* name() const = 0;
};

inline std::string sys_err(const char* what) { return std::string("engram: ") + what + ": " + strerror(errno); }

// ---- io_uring -------------------------------------------------------------------------------------------------------
class Uring : public IoEngine {
 public:
  // throws when the kernel or the seccomp profile refuses io_uring (the caller then takes Aio)
  Uring(unsigned entries, const std::vector<int>& fds, void* buf, size_t buf_bytes) {
    io_uring_params p;
    std::memset(&p, 0, sizeof(p));
    fd_ = int(syscall(__NR_io_uring_setup, entries, &p));
    if (fd_ < 0) throw std::runtime_error(sys_err("io_uring_setup"));
    sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    const bool single = p.features & IORING_FEAT_SINGLE_MMAP;
    if (single) sq_sz_ = cq_sz_ = sq_sz_ > cq_sz_ ? sq_sz_ : cq_sz_;
    sq_ptr_ = map(sq_sz_, IORING_OFF_SQ_RING);
    cq_ptr_ = single ? sq_ptr_ : map(cq_sz_, IORING_OFF_CQ_RING);
    sqes_sz_ = p.sq_entries * sizeof(io_uring_sqe);
    sqes_ = static_cast<io_uring_sqe*>(map(sqes_sz_, IORING_OFF_SQES));
    auto* sq = static_cast<uint8_t*>(sq_ptr_);
    auto* cq = static_cast<uint8_t*>(cq_ptr_);
    sq_head_ = reinterpret_cast<unsigned*>(sq + p.sq_off.head);
    sq_tail_ = reinterpret_cast<unsigned*>(sq + p.sq_off.tail);
    sq_mask_ = *reinterpret_cast<unsigned*>(sq + p.sq_off.ring_mask);
    sq_entries_ = p.sq_entries;
    auto* array = reinterpret_cast<unsigned*>(sq + p.sq_off.array);
    for (unsigned i = 0; i < sq_entries_; i++) array[i] = i;
    cq_head_ = reinterpret_cast<unsigned*>(cq + p.cq_off.head);
    cq_tail_ = reinterpret_cast<unsigned*>(cq + p.cq_off.tail);
    cq_mask_ = *reinterpret_cast<unsigned*>(cq + p.cq_off.ring_mask);
    cqes_ = reinterpret_cast<io_uring_cqe*>(cq + p.cq_off.cqes);
    local_tail_ = published_ = *sq_tail_;
    if (syscall(__NR_io_uring_register, fd_, IORING_REGISTER_FILES, fds.data(), unsigned(fds.size())) < 0)
      throw std::runtime_error(sys_err("io_uring register files"));
    iovec iov{buf, buf_bytes};
    if (syscall(__NR_io_uring_register, fd_, IORING_REGISTER_BUFFERS, &iov, 1) < 0)
      throw std::runtime_error(sys_err("io_uring register buffers"));
    base_ = static_cast<uint8_t*>(buf);
  }
  ~Uring() override {
    if (sqes_) munmap(sqes_, sqes_sz_);
    if (cq_ptr_ && cq_ptr_ != sq_ptr_) munmap(cq_ptr_, cq_sz_);
    if (sq_ptr_) munmap(sq_ptr_, sq_sz_);
    if (fd_ >= 0) close(fd_);
  }
  bool read(int file, void* buf, unsigned len, uint64_t off, uint64_t tag) override {
    if (local_tail_ - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE) >= sq_entries_) return false;
    io_uring_sqe* s = &sqes_[local_tail_ & sq_mask_];
    local_tail_++;
    std::memset(s, 0, sizeof(*s));
    s->opcode = IORING_OP_READ_FIXED;
    s->flags = IOSQE_FIXED_FILE;
    s->fd = file;
    s->addr = reinterpret_cast<uint64_t>(buf);
    s->len = len;
    s->off = off;
    s->buf_index = 0;
    s->user_data = tag;
    return true;
  }
  void submit() override { enter(0); }
  void wait_one() override { enter(1); }
  int reap(IoDone* out, int max) override {
    const unsigned head = *cq_head_, tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
    int n = 0;
    for (unsigned h = head; h != tail && n < max; h++, n++) {
      const io_uring_cqe& c = cqes_[h & cq_mask_];
      out[n] = {c.user_data, c.res};
    }
    __atomic_store_n(cq_head_, head + unsigned(n), __ATOMIC_RELEASE);
    return n;
  }
  const char* name() const override { return "io_uring"; }

 private:
  void enter(unsigned wait_nr) {
    const unsigned n = local_tail_ - published_;
    if (n) {
      __atomic_store_n(sq_tail_, local_tail_, __ATOMIC_RELEASE);
      published_ = local_tail_;
    }
    if (!n && !wait_nr) return;
    for (;;) {
      const long r = syscall(__NR_io_uring_enter, fd_, n, wait_nr, wait_nr ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
      if (r >= 0) return;
      if (errno == EINTR) continue;
      if (errno == EAGAIN || errno == EBUSY) return;  // completions pending: the caller reaps and comes back
      throw std::runtime_error(sys_err("io_uring_enter"));
    }
  }
  void* map(size_t sz, uint64_t off) {
    void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, off);
    if (p == MAP_FAILED) throw std::runtime_error(sys_err("io_uring mmap"));
    return p;
  }
  int fd_ = -1;
  void *sq_ptr_ = nullptr, *cq_ptr_ = nullptr;
  size_t sq_sz_ = 0, cq_sz_ = 0, sqes_sz_ = 0;
  unsigned *sq_head_ = nullptr, *sq_tail_ = nullptr, *cq_head_ = nullptr, *cq_tail_ = nullptr;
  unsigned sq_mask_ = 0, cq_mask_ = 0, sq_entries_ = 0;
  io_uring_sqe* sqes_ = nullptr;
  io_uring_cqe* cqes_ = nullptr;
  unsigned local_tail_ = 0, published_ = 0;
  uint8_t* base_ = nullptr;
};

// ---- Linux AIO ------------------------------------------------------------------------------------------------------
class Aio : public IoEngine {
 public:
  Aio(unsigned depth, const std::vector<int>& fds) : fds_(fds) {
    if (syscall(__NR_io_setup, depth, &ctx_) < 0) throw std::runtime_error(sys_err("io_setup"));
    cbs_.resize(depth);
    q_.reserve(depth);
    free_.reserve(depth);
    for (unsigned i = depth; i-- > 0;) free_.push_back(i);
    // the completion ring the kernel maps at ctx (fs/aio.c struct aio_ring): reaped in user space when it looks right
    ring_ = reinterpret_cast<Ring*>(ctx_);
    user_reap_ = ring_->magic == kRingMagic && ring_->incompat_features == 0 && ring_->header_length == sizeof(Ring);
  }
  ~Aio() override {
    if (ctx_) syscall(__NR_io_destroy, ctx_);
  }
  bool read(int file, void* buf, unsigned len, uint64_t off, uint64_t tag) override {
    if (free_.empty()) return false;
    const unsigned i = free_.back();
    free_.pop_back();
    iocb& c = cbs_[i];
    std::memset(&c, 0, sizeof(c));
    c.aio_data = tag;
    c.aio_lio_opcode = IOCB_CMD_PREAD;
    c.aio_fildes = uint32_t(fds_[size_t(file)]);
    c.aio_buf = reinterpret_cast<uint64_t>(buf);
    c.aio_nbytes = len;
    c.aio_offset = int64_t(off);
    q_.push_back(&c);
    return true;
  }
  void submit() override {
    size_t at = 0;
    while (at < q_.size()) {
      const long r = syscall(__NR_io_submit, ctx_, long(q_.size() - at), q_.data() + at);
      if (r > 0) {
        at += size_t(r);
        continue;
      }
      if (r < 0 && errno == EINTR) continue;
      if (r == 0 || errno == EAGAIN) break;  // the kernel's queue is full: the rest goes on the next call
      throw std::runtime_error(sys_err("io_submit"));
    }
    q_.erase(q_.begin(), q_.begin() + long(at));
  }
  void wait_one() override {
    submit();
    io_event e[1];
    for (;;) {
      const long r = syscall(__NR_io_getevents, ctx_, 1, 1, e, nullptr);
      if (r == 1) {
        stash_.push_back(e[0]);
        return;
      }
      if (r < 0 && errno == EINTR) continue;
      if (r < 0) throw std::runtime_error(sys_err("io_getevents"));
    }
  }
  int reap(IoDone* out, int max) override {
    int n = 0;
    while (!stash_.empty() && n < max) {
      done(stash_.back(), out[n++]);
      stash_.pop_back();
    }
    if (n == max) return n;
    if (user_reap_) {
      const unsigned head = ring_->head, tail = __atomic_load_n(&ring_->tail, __ATOMIC_ACQUIRE), nr = ring_->nr;
      unsigned h = head;
      for (; h != tail && n < max; h = (h + 1) % nr) done(ring_->events[h], out[n++]);
      __atomic_store_n(&ring_->head, h, __ATOMIC_RELEASE);
      return n;
    }
    io_event e[64];
    timespec zero{0, 0};
    const long r = syscall(__NR_io_getevents, ctx_, 0, long(std::min(64, max - n)), e, &zero);
    for (long i = 0; i < r; i++) done(e[i], out[n++]);
    return n;
  }
  const char* name() const override { return user_reap_ ? "aio" : "aio (getevents)"; }

 private:
  static constexpr unsigned kRingMagic = 0xa10a10a1;
  struct Ring {
    unsigned id, nr, head, tail, magic, compat_features, incompat_features, header_length;
    io_event events[0];
  };
  void done(const io_event& e, IoDone& o) {
    const iocb* c = reinterpret_cast<const iocb*>(uintptr_t(e.obj));
    o = {e.data, int(e.res)};
    free_.push_back(unsigned(c - cbs_.data()));
  }
  std::vector<int> fds_;
  aio_context_t ctx_ = 0;
  std::vector<iocb> cbs_;
  std::vector<iocb*> q_;
  std::vector<unsigned> free_;
  std::vector<io_event> stash_;
  Ring* ring_ = nullptr;
  bool user_reap_ = false;
};

}  // namespace engram
}  // namespace PLUS_NS
#endif  // __linux__
