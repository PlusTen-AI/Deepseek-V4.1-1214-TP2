// disk_io.h — one rank's [prefix] disk jobs (engine/tests/bind/disk_bind.h; the files: core/disk_fmt.h). A save writes
// a checkpoint's bytes (device ranges the binding names on the engine thread) into files; a load reads them back into a
// slot's ranges. The bytes move on worker threads, each with its own stream and pinned buffer of one piece (kWorkers ×
// kPiece = 16 MiB: the only memory the prefix cache takes outside the files — out of the KV pool's budget, server/main.py),
// beside the engine's steps: the engine thread only starts a job, polls it and stops it (one job at a time). A file's
// pieces are ranges of at most kPiece bytes, each with its xxh64 in the header (the piece size is in the version key:
// server/main.py, the layout text). A segment is named after its content (the xxh64 of its pieces' hashes): a file of
// that name is kept, not written again (an earlier file under the same prefix name: hashed first, written only when the
// bytes differ). A load checks every header field and every piece's hash; the checkpoint's own bytes (phase 1) go after
// every row (phase 0 — an open row is in both, the checkpoint's wins, as move() after the copies in ckpt_share). Each
// piece written goes to the disk at once (sync_file_range) and its pages stay in the page cache, clean — the OS keeps the
// last files there (GB10's driver takes such pages back when it needs them) and a restore soon after reads them from
// memory; after a restart, from the disk. Graph captures are thread-local (core/step.cc), so the workers' copies never
// meet one. Tests only: XX_PREFIX_TEST_BUF_MIB / XX_PREFIX_TEST_PIECE_MIB (engine/tests/disk_check.py --arms).
#pragma once
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/disk_fmt.h"
#include "core/log.h"
#include "core/names.h"

namespace PLUS_NS {
namespace dio {

constexpr size_t kPiece = size_t(2) << 20;
constexpr int kWorkers = 8;  // (12-28 arms, DSV4.1 / Flash at 128K: 8 × 2 MiB saves and restores as 16 × 8 MiB within 0.1 s)
inline size_t test_mib(const char* key, size_t dflt) {
  const char* v = std::getenv(key);
  return v && *v ? size_t(std::atol(v)) << 20 : dflt;
}
inline size_t piece_bytes() { return std::max<size_t>(size_t(1) << 20, test_mib(PLUS_ENV("PREFIX_TEST_PIECE_MIB"), kPiece)); }
inline size_t workers() {
  return std::max<size_t>(1, test_mib(PLUS_ENV("PREFIX_TEST_BUF_MIB"), size_t(kWorkers) * kPiece) / piece_bytes());
}

struct Dev {  // a device range
  uint32_t tag;
  uint8_t* p;
  size_t bytes;
};
// ranges → pieces of at most `piece` bytes (the same split on save and load: piece i ↔ piece i)
inline std::vector<Dev> split(const std::vector<Dev>& v, size_t piece) {
  std::vector<Dev> out;
  for (const Dev& d : v)
    for (size_t o = 0; o < d.bytes; o += piece) out.push_back(Dev{d.tag, d.p + o, std::min(piece, d.bytes - o)});
  return out;
}

struct OutFile {  // one file a save writes (the segments first, the point last)
  std::string dir;          // its folder
  std::string file;         // a point: its file name; a segment: "" (<prefix name>-<digest>.kv once hashed)
  dfmt::Header h;           // kind, name, a, b, aux (a point), vkey, world, rank, layout, t_saved — the job fills the rest
  std::vector<Dev> src;     // its bytes, in order
};
struct InFile {  // the point a load reads (its segments: from its header)
  std::string path;
  dfmt::Header want;        // kind, name, a, b, aux, vkey, world, rank, layout
  std::vector<Dev> dst;     // where its pieces go
};

class Jobs {
 public:
  enum State { kIdle = 0, kBusy = 1, kDone = 2, kFailed = 3 };
  Jobs() : piece_(piece_bytes()) {
    CUDA_CHECK(cudaGetDevice(&dev_));
    ws_.resize(workers());
    for (W& w : ws_) {
      CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&w.buf), piece_, cudaHostAllocDefault));
      CUDA_CHECK(cudaStreamCreateWithFlags(&w.s, cudaStreamNonBlocking));
    }
    for (size_t i = 0; i < ws_.size(); i++) th_.emplace_back([this, i] { work(int(i)); });
  }
  size_t pinned() const { return ws_.size() * piece_; }  // (the pinned host memory: the buffers)
  ~Jobs() {
    stop();
    {
      std::lock_guard<std::mutex> g(m_);
      quit_ = true;
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
    for (W& w : ws_) cudaFreeHost(w.buf), cudaStreamDestroy(w.s);
  }
  int state() const { return st_.load(); }
  std::string error() {
    std::lock_guard<std::mutex> g(m_);
    return err_;
  }
  double seconds() const { return secs_; }
  uint64_t bytes() const { return bytes_; }      // moved (a save: its files' bytes, kept ones too; a load: read)
  uint64_t written() const { return written_; }  // a save's new files' bytes
  const std::vector<std::string>& made() const { return made_; }  // a save's new files

  void save(std::vector<OutFile> files) {
    begin();
    out_ = std::move(files);
    coord_ = std::thread([this] { run_save(); });
  }
  // seg_dst(j): where segment j's rows go; seg_want: a segment's expected fields (b = the segment size)
  void load(InFile point, std::function<std::vector<Dev>(int)> seg_dst, std::string seg_dir, dfmt::Header seg_want) {
    begin();
    in_ = std::move(point), seg_dst_ = std::move(seg_dst), seg_dir_ = std::move(seg_dir), seg_want_ = std::move(seg_want);
    coord_ = std::thread([this] { run_load(); });
  }
  // stop the job: no new piece starts, the running ones end, a save's files go (temporary and new); → it was running
  bool stop() {
    if (!coord_.joinable()) return false;
    stop_ = true;
    coord_.join();
    remove_made();
    st_ = kFailed;
    return true;
  }
  // the verdict taken (every rank's poll): keep false — a save's new files go (another rank's part failed)
  void finish(bool keep) {
    if (coord_.joinable()) coord_.join();
    if (!keep) remove_made();
    st_ = kIdle;
    made_.clear();
  }

 private:
  struct W {
    uint8_t* buf = nullptr;
    cudaStream_t s = nullptr;
  };
  struct Task {
    int op;               // 0 save (D2H, hash, write), 1 hash only (D2H, hash), 2 load (read, check, H2D)
    int fd;
    uint8_t* dev;
    size_t bytes;
    uint64_t off, want;
    uint64_t* hash_out;
  };

  void begin() {
    if (coord_.joinable()) coord_.join();
    st_ = kBusy, stop_ = false, secs_ = 0, bytes_ = 0, written_ = 0;
    {
      std::lock_guard<std::mutex> g(m_);
      err_.clear();
    }
    made_.clear();
    t0_ = std::chrono::steady_clock::now();
  }
  void fail(const std::string& why) {
    std::lock_guard<std::mutex> g(m_);
    if (err_.empty()) err_ = why;
    stop_ = true;
  }
  bool ok() {
    std::lock_guard<std::mutex> g(m_);
    return err_.empty() && !stop_;
  }
  // the tasks on the workers; returns when every one ended → false: stopped or failed
  bool run(std::vector<Task>& ts) {
    if (!ok()) return false;
    std::unique_lock<std::mutex> l(m_);
    for (auto& t : ts) q_.push_back(&t);
    left_ += ts.size();
    cv_.notify_all();
    done_.wait(l, [this] { return left_ == 0; });
    return err_.empty() && !stop_;
  }
  void work(int i) {
    cudaSetDevice(dev_);
    W& w = ws_[i];
    for (;;) {
      Task* t;
      {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [this] { return quit_ || !q_.empty(); });
        if (q_.empty()) return;  // (quit)
        t = q_.front();
        q_.pop_front();
      }
      if (!stop_) one(*t, w);
      std::lock_guard<std::mutex> g(m_);
      if (--left_ == 0) done_.notify_all();
    }
  }
  void one(Task& t, W& w) {
    if (t.op <= 1) {
      if (cudaMemcpyAsync(w.buf, t.dev, t.bytes, cudaMemcpyDeviceToHost, w.s) != cudaSuccess ||
          cudaStreamSynchronize(w.s) != cudaSuccess)
        return fail(std::string("device read: ") + cudaGetErrorString(cudaGetLastError()));
      *t.hash_out = dfmt::xxh64(w.buf, t.bytes);
      if (t.op == 0 && !dfmt::write_all(t.fd, w.buf, t.bytes, t.off)) return fail(std::string("write: ") + strerror(errno));
      if (t.op == 0) dfmt::flush(t.fd, t.off, t.bytes);  // (on the disk now; its pages stay cached, clean)
      return;
    }
    if (!dfmt::read_all(t.fd, w.buf, t.bytes, t.off)) return fail(std::string("read: ") + strerror(errno));
    if (dfmt::xxh64(w.buf, t.bytes) != t.want) return fail("a piece's hash differs (damaged)");
    if (cudaMemcpyAsync(t.dev, w.buf, t.bytes, cudaMemcpyHostToDevice, w.s) != cudaSuccess ||
        cudaStreamSynchronize(w.s) != cudaSuccess)
      fail(std::string("device write: ") + cudaGetErrorString(cudaGetLastError()));
  }
  void end(bool good) {
    secs_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    st_ = good && ok() ? kDone : kFailed;
  }
  void remove_made() {
    for (const auto& f : made_) unlink(f.c_str());
    made_.clear();
  }

  // ---- save ----------------------------------------------------------------------------------------------------------
  void run_save() {
    const size_t F = out_.size();
    std::vector<int> fds(F, -1);
    std::vector<std::string> tmp(F);
    std::vector<std::vector<Dev>> pcs(F);
    std::vector<std::vector<uint64_t>> hs(F);
    std::vector<uint64_t> fsz(F, 0);
    size_t nsegs = 0, total = 0;
    for (const auto& o : out_) nsegs += o.h.kind == dfmt::kSeg;
    for (size_t f = 0; f < F; f++) {  // pieces, sizes, offsets (a point's header sized for its segment references)
      OutFile& o = out_[f];
      pcs[f] = split(o.src, piece_);
      hs[f].assign(pcs[f].size(), 0);
      o.h.pieces.clear();
      for (const Dev& d : pcs[f]) o.h.pieces.push_back(dfmt::PieceRec{d.tag, 0, d.bytes, 0});
      o.h.segs.assign(o.h.kind == dfmt::kPoint ? nsegs : 0, dfmt::SegRef{});
      fsz[f] = dfmt::layout_pieces(o.h);
      total += fsz[f];
    }
    bool good = true;
    std::vector<bool> hash_first(F, false);  // a segment whose prefix name is on disk already: hashed first
    for (size_t f = 0; f < F; f++) {
      if (out_[f].h.kind != dfmt::kSeg) continue;
      const std::string pre = out_[f].h.name.hex() + "-";
      for (const auto& n : dfmt::list(out_[f].dir))
        if (n.size() == pre.size() + 19 && n.compare(0, pre.size(), pre) == 0) hash_first[f] = true;
    }
    auto open_tmp = [&](size_t f) {
      OutFile& o = out_[f];
      tmp[f] = o.dir + "/" + (o.h.kind == dfmt::kSeg ? o.h.name.hex() : o.file) + ".tmp";
      fds[f] = open(tmp[f].c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
      if (fds[f] < 0) return fail("open " + tmp[f] + ": " + strerror(errno)), false;
      return true;
    };
    std::vector<Task> ts;
    for (size_t f = 0; good && f < F; f++) {
      if (!hash_first[f]) good = open_tmp(f);
      for (size_t i = 0; good && i < pcs[f].size(); i++)
        ts.push_back(Task{hash_first[f] ? 1 : 0, fds[f], pcs[f][i].p, pcs[f][i].bytes,
                          out_[f].h.pieces[i].off, 0, &hs[f][i]});
    }
    good = good && run(ts);
    std::vector<uint64_t> dig(F, 0);
    if (good) {  // the hashed-first segments whose content is not on disk yet: written now
      ts.clear();
      for (size_t f = 0; good && f < F; f++) {
        dig[f] = dfmt::xxh64(hs[f].data(), hs[f].size() * 8);
        if (!hash_first[f] || dfmt::file_bytes(out_[f].dir + "/" + dfmt::SegRef{out_[f].h.name, dig[f]}.file())) continue;
        hash_first[f] = false;
        good = open_tmp(f);
        for (size_t i = 0; good && i < pcs[f].size(); i++)
          ts.push_back(Task{0, fds[f], pcs[f][i].p, pcs[f][i].bytes, out_[f].h.pieces[i].off, 0,
                            &hs[f][i]});
      }
      good = good && run(ts);
      for (size_t f = 0; good && f < F; f++) dig[f] = dfmt::xxh64(hs[f].data(), hs[f].size() * 8);
    }
    // headers, fsync, names — the segments, then the point (a point on disk always has its segments)
    std::vector<dfmt::SegRef> refs;
    for (size_t f = 0; good && f < F; f++) {
      OutFile& o = out_[f];
      for (size_t i = 0; i < hs[f].size(); i++) o.h.pieces[i].hash = hs[f][i];
      std::string fin;
      if (o.h.kind == dfmt::kSeg) {
        o.h.aux = int64_t(dig[f]);
        refs.push_back(dfmt::SegRef{o.h.name, dig[f]});
        fin = o.dir + "/" + refs.back().file();
      } else {
        o.h.segs = refs;
        fin = o.dir + "/" + o.file;
      }
      bytes_ += fsz[f];
      if (fds[f] < 0) continue;  // (a segment already on disk with these bytes)
      const auto hb = dfmt::pack(o.h);
      if (!dfmt::write_all(fds[f], hb.data(), hb.size(), 0) || fsync(fds[f]) != 0) {
        fail("write " + tmp[f] + ": " + strerror(errno)), good = false;
        break;
      }
      close(fds[f]), fds[f] = -1;
      if (rename(tmp[f].c_str(), fin.c_str()) != 0) {
        fail("rename " + fin + ": " + strerror(errno)), good = false;
        break;
      }
      made_.push_back(fin);
      written_ += fsz[f];
    }
    for (size_t f = 0; f < F; f++) {
      if (fds[f] >= 0) close(fds[f]);
      if (!tmp[f].empty()) unlink(tmp[f].c_str());  // (renamed ones: gone already)
    }
    if (good) {
      std::vector<std::string> dirs;
      for (const auto& o : out_)
        if (std::find(dirs.begin(), dirs.end(), o.dir) == dirs.end()) dirs.push_back(o.dir), dfmt::fsync_dir(o.dir);
    } else {
      remove_made();
    }
    end(good);
  }

  // ---- load ----------------------------------------------------------------------------------------------------------
  bool check(const dfmt::Header& h, const dfmt::Header& w, const std::vector<Dev>& pc, const std::string& what) {
    const char* bad = nullptr;
    if (!(h.vkey == w.vkey)) bad = "version key";
    else if (h.world != w.world || h.rank != w.rank) bad = "world / rank";
    else if (!(h.layout == w.layout)) bad = "cache layout";
    else if (h.kind != w.kind || !(h.name == w.name)) bad = "name";
    else if (h.a != w.a || h.b != w.b || h.aux != w.aux) bad = "positions";
    else if (h.algo != dfmt::kAlgoXxh64) bad = "hash kind";
    else if (h.pieces.size() != pc.size()) bad = "piece count";
    for (size_t i = 0; !bad && i < pc.size(); i++)
      if (h.pieces[i].tag != pc[i].tag || h.pieces[i].bytes != pc[i].bytes) bad = "piece table";
    if (bad) fail(what + ": " + bad + " differs");
    return !bad;
  }
  // open a file and read its header → fd, −1: failed
  int open_hdr(const std::string& path, dfmt::Header& h, std::vector<int>& fds) {
    std::string why;
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return fail("open " + path + ": " + strerror(errno)), -1;
    fds.push_back(fd);
    dfmt::advise(fd, true);
    return dfmt::read_header(fd, h, why) ? fd : (fail(path + ": " + why), -1);
  }
  void run_load() {
    std::vector<int> fds;
    std::vector<Task> t0, t1;
    std::list<std::vector<Dev>> keep;  // (the split pieces outlive the tasks)
    dfmt::Header ph;
    const int pfd = open_hdr(in_.path, ph, fds);
    keep.push_back(split(in_.dst, piece_));
    bool good = pfd != -1 && check(ph, in_.want, keep.back(), "point");
    const long S = seg_want_.b;  // (the segment size)
    if (good && long(ph.segs.size()) * S != ph.a) fail("point: its segments do not reach its rows"), good = false;
    for (size_t i = 0; good && i < keep.back().size(); i++) {
      const Dev& d = keep.back()[i];
      ((d.tag & 0xff) ? t1 : t0).push_back(Task{2, pfd, d.p, d.bytes, ph.pieces[i].off, ph.pieces[i].hash,
                                                 nullptr});
    }
    for (size_t j = 0; good && j < ph.segs.size(); j++) {
      dfmt::Header sh, w = seg_want_;
      w.name = ph.segs[j].base, w.aux = int64_t(ph.segs[j].digest), w.a = long(j) * S, w.b = long(j + 1) * S;
      const int sfd = open_hdr(seg_dir_ + "/" + ph.segs[j].file(), sh, fds);
      keep.push_back(split(seg_dst_(int(j)), piece_));
      good = sfd != -1 && check(sh, w, keep.back(), "segment");
      for (size_t i = 0; good && i < keep.back().size(); i++) {
        const Dev& d = keep.back()[i];
        t0.push_back(Task{2, sfd, d.p, d.bytes, sh.pieces[i].off, sh.pieces[i].hash, nullptr});
      }
    }
    good = good && run(t0) && run(t1);  // (the rows, then the checkpoint's bytes over the open rows)
    for (int fd : fds) close(fd);
    if (good)
      for (const auto* v : {&t0, &t1})
        for (const auto& t : *v) bytes_ += t.bytes;
    end(good);
  }

  int dev_ = 0;
  size_t piece_;
  std::vector<W> ws_;
  std::vector<std::thread> th_;
  std::thread coord_;
  std::mutex m_;
  std::condition_variable cv_, done_;
  std::deque<Task*> q_;
  size_t left_ = 0;
  bool quit_ = false;
  std::atomic<bool> stop_{false};
  std::atomic<int> st_{kIdle};
  std::string err_;
  double secs_ = 0;
  uint64_t bytes_ = 0, written_ = 0;
  std::chrono::steady_clock::time_point t0_;
  std::vector<OutFile> out_;
  std::vector<std::string> made_;
  InFile in_;
  std::function<std::vector<Dev>(int)> seg_dst_;
  std::string seg_dir_;
  dfmt::Header seg_want_;
};

}  // namespace dio
}  // namespace PLUS_NS
