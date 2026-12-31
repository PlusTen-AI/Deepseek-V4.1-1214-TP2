// disk_bind.h — the [prefix] disk calls of iface 1 (*opt*, docs/iface.md §1.2; the server: server/diskcache.py) in a
// model's binding (tests/bind/engine.cpp): dkb::def(m, make) with make() → dkb::Src, the model's part — for an engine on
// core/cache.h's Caches, dkb::caches_src(caches, comm, stream, rank, world, placed, reset): placed(dst, q, ids) = what
// its ckpt_share does to a slot that took a checkpoint at q beyond the caches (its history, the drafter's rows, …),
// reset(dst) = the binding's reset call. An engine with caches of its own fills Src itself. dkb::shutdown() in the
// binding's close (before the engine goes).
// Calls (M = mirrored, every rank; G = it gathers a value of every rank, so every rank takes the same verdict):
//   disk_layout() → (layout, align)                     P  the caches' layout text (hashed into the version key), the
//                                                           positions a segment boundary is a multiple of
//   disk_init(root, vkey, need_gib, segment) → (ok, why, free GiB, held GiB, fixed GiB)   M G  this rank's folder
//       root/r<rank> (seg/, pt/, 0700; other version folders beside root removed), its free space + what its files
//       hold, the minimum over the ranks ≥ need_gib or off on every rank; then the worker threads and their pinned
//       buffers: `fixed` GiB of host memory (16 MiB), before kv_pool_init — the server takes it out of the KV pool's
//       budget (a capped pool's cap less it; a pool sized by the room left is smaller by it as it is), so the reserve
//       and the floors stay; the post-load check reads the memory after it
//   disk_save(slot, id, q, point, aux, segs)            M  a job: checkpoint buffer id (slot's, at q) → segments j <
//       q / segment (their prefix names: segs) and the point file (its last segment's rows + the buffer's bytes)
//   disk_load(dst, q, point, aux, ids, nsegs)           M  a job: empty slot dst takes positions [0, q) (KV pool full:
//       RuntimeError before anything changed), the point and its segments read into it
//   disk_poll() → (verdict, info, error)                M G  0 no job · 1 running · 2 done on every rank (a load: the
//       slot placed — its history q) · 3 failed on a rank (every rank stops it; a save's new files go, a load's slot
//       is reset)
//   disk_cancel() → bool                                M  stop the job (as a failed one)
//   disk_forget(points) → files removed                 M  these points, and the segments no point of this rank uses
//   disk_reconcile(keep) → files removed                M  every point but `keep`, unused segments, temporary files
//   disk_hash(slot, id, q) → (rows, ckpt, bytes)        P  tests: xxh64 of the slot's bytes of positions below q
//       (Src::rows_below) and of buffer id's bytes (id −1: the slot's own state at q, where a restore put them)
//   disk_stats() → {…}                                  P
// The job's pin: a save reads slot's rows below q and buffer id, a load writes slot dst — Caches::disk_guard stops the
// job when an engine call would unmap or rewrite them (the server stops it first; the net).
#pragma once
#include <torch/extension.h>

#include <algorithm>
#include <ctime>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/disk_io.h"

namespace PLUS_NS {
namespace dkb {

struct Src {
  std::function<std::string()> layout;
  std::function<long()> align;
  // positional rows of positions [a, b) of a slot (b: a segment boundary, or a checkpoint's q)
  std::function<std::vector<dio::Dev>(int slot, long a, long b)> rows;
  // tests (disk_hash; null: rows(slot, 0, q)): the bytes that hold positions below q only
  std::function<std::vector<dio::Dev>(int slot, long q)> rows_below;
  // a checkpoint at q as (offset in its buffer, the slot's range) in buffer order (a slot's own state at q)
  std::function<std::vector<std::pair<size_t, dio::Dev>>(int slot, long q)> ck;
  std::function<uint8_t*(int id)> ck_ptr;
  std::function<long(int id)> ck_pos;
  std::function<int(int id)> ck_slot;
  std::function<void(int dst, long q)> reserve;  // an empty slot takes [0, q); KvFull before anything changed
  std::function<void(int dst, long q, const std::vector<int>& ids)> placed;
  std::function<void(int dst)> reset;
  std::function<void(std::function<void(int, int, long)>)> guard;  // install the net
  Comm* comm = nullptr;
  cudaStream_t stream = nullptr;
  int rank = 0, world = 1;
};

inline Src caches_src(Caches& c, Comm& comm, cudaStream_t s, int rank, int world,
                      std::function<void(int, long, const std::vector<int>&)> placed, std::function<void(int)> reset) {
  Src o;
  Caches* C = &c;
  o.layout = [C] { return C->disk_layout(); };
  o.align = [C] { return C->disk_align(); };
  o.rows = [C](int slot, long a, long b) {
    std::vector<dio::Dev> v;
    for (const auto& x : C->disk_rows(slot, a, b)) v.push_back(dio::Dev{x.tag, x.p, x.bytes});
    return v;
  };
  o.rows_below = [C](int slot, long q) {
    std::vector<dio::Dev> v;
    for (const auto& x : C->disk_rows_below(slot, q)) v.push_back(dio::Dev{x.tag, x.p, x.bytes});
    return v;
  };
  o.ck = [C](int slot, long q) {
    std::vector<std::pair<size_t, dio::Dev>> v;
    for (const auto& x : C->disk_ck(slot, q)) v.push_back({x.off, dio::Dev{x.tag, x.live, x.bytes}});
    return v;
  };
  o.ck_ptr = [C](int id) { return C->ckpt_ptr(id); };
  o.ck_pos = [C](int id) { return C->ckpt_pos(id); };
  o.ck_slot = [C](int id) { return C->ckpt_slot(id); };
  o.reserve = [C, s](int dst, long q) { C->disk_reserve(dst, q, s); };
  o.placed = std::move(placed);
  o.reset = std::move(reset);
  o.guard = [C](std::function<void(int, int, long)> g) { C->disk_guard = std::move(g); };
  o.comm = &comm, o.stream = s, o.rank = rank, o.world = world;
  return o;
}

class Disk {
 public:
  Disk(Src src, std::string root, const dfmt::Id& vkey, long segment)
      : s_(std::move(src)), root_(std::move(root)), vkey_(vkey), S_(segment) {
    dir_ = root_ + "/r" + std::to_string(s_.rank);
    layout_ = dfmt::id_of(s_.layout() + " · piece " + std::to_string(dio::piece_bytes()));
    jobs_ = std::make_unique<dio::Jobs>();
    scan();
    s_.guard([this](int slot, int id, long keep) { guard(slot, id, keep); });
  }
  ~Disk() {
    s_.guard(nullptr);
    jobs_.reset();
  }

  void save(int slot, int id, long q, const std::string& point, long aux, const std::vector<std::string>& segs) {
    busy_check();
    dfmt::Id pn;
    const long a = q / S_ * S_;
    std::string bad;
    if (!dfmt::Id::parse(point, pn)) bad = "point name";
    else if (s_.ck_slot(id) != slot || s_.ck_pos(id) != q || !s_.ck_ptr(id)) bad = "buffer " + std::to_string(id) + " is not slot " + std::to_string(slot) + "'s at " + std::to_string(q);
    else if (long(segs.size()) != a / S_) bad = "segment names";
    std::vector<dio::OutFile> out;
    for (size_t j = 0; bad.empty() && j < segs.size(); j++) {
      dio::OutFile f;
      f.dir = dir_ + "/seg";
      f.h = head(dfmt::kSeg, long(j) * S_, long(j + 1) * S_, 0);
      if (!dfmt::Id::parse(segs[j], f.h.name)) bad = "segment name";
      f.src = s_.rows(slot, long(j) * S_, long(j + 1) * S_);
      out.push_back(std::move(f));
    }
    if (bad.empty()) {
      dio::OutFile f;
      f.dir = dir_ + "/pt", f.file = point + ".kv";
      f.h = head(dfmt::kPoint, a, q, aux);
      f.h.name = pn;
      f.src = s_.rows(slot, a, q);
      uint8_t* b = s_.ck_ptr(id);
      for (const auto& c : s_.ck(slot, q)) f.src.push_back(dio::Dev{c.second.tag, b + c.first, c.second.bytes});
      out.push_back(std::move(f));
    }
    kind_ = 1, pin_ = Pin{true, slot, id, q};
    if (!bad.empty()) return refuse("save: " + bad);
    point_path_ = dir_ + "/pt/" + point + ".kv";
    CUDA_CHECK(cudaStreamSynchronize(s_.stream));  // (the rows and the buffer as the engine's queued work leaves them)
    jobs_->save(std::move(out));
  }

  void load(int dst, long q, const std::string& point, long aux, std::vector<int> ids, int nsegs) {
    busy_check();
    dfmt::Id pn;
    if (!dfmt::Id::parse(point, pn) || long(ids.size()) < q || q < 1) qlog::fail("prefix", "load: point %s at %ld", point.c_str(), q);
    s_.reserve(dst, q);  // (KV pool full: thrown before anything changed, every rank alike)
    CUDA_CHECK(cudaStreamSynchronize(s_.stream));  // (the new chunks' zero fill on the engine's stream before the copies)
    const long a = q / S_ * S_;
    kind_ = 2, pin_ = Pin{true, dst, -1, 0}, dst_ = dst, q_ = q, ids_ = std::move(ids);
    ids_.resize(size_t(q));
    if (long(nsegs) * S_ != a) return refuse("load: segment count");
    dio::InFile in;
    in.path = dir_ + "/pt/" + point + ".kv";
    in.want = head(dfmt::kPoint, a, q, aux);
    in.want.name = pn;
    in.dst = s_.rows(dst, a, q);
    for (const auto& c : s_.ck(dst, q)) in.dst.push_back(c.second);
    dfmt::Header sw = head(dfmt::kSeg, 0, S_, 0);
    std::vector<std::vector<dio::Dev>> seg(static_cast<size_t>(nsegs));  // (computed here: Caches is the engine thread's)
    for (int j = 0; j < nsegs; j++) seg[size_t(j)] = s_.rows(dst, long(j) * S_, long(j + 1) * S_);
    jobs_->load(std::move(in), [seg](int j) { return seg.at(size_t(j)); }, dir_ + "/seg", sw);
  }

  std::tuple<int, std::map<std::string, double>, std::string> poll() {
    const int mine = refused_ ? int(dio::Jobs::kFailed) : jobs_->state();
    const auto v = gather(float(mine));
    int verdict = 1;
    bool any_fail = false, all_done = true, all_idle = true;
    for (double x : v) any_fail |= int(x) == dio::Jobs::kFailed, all_done &= int(x) == dio::Jobs::kDone, all_idle &= int(x) == 0;
    std::map<std::string, double> info{{"kind", double(kind_)}, {"seconds", jobs_->seconds()},
                                       {"bytes", double(jobs_->bytes())}, {"written", double(jobs_->written())}};
    std::string err = refused_ ? why_ : jobs_->error();
    if (all_idle) return {0, info, ""};
    if (any_fail) {
      verdict = 3;
      if (mine == dio::Jobs::kBusy) jobs_->stop();
      if (err.empty()) err = "another rank's part failed";
      end(false);
    } else if (all_done) {
      verdict = 2;
      end(true);
    }
    return {verdict, info, err};
  }

  bool cancel() {
    if (!kind_) return false;
    jobs_->stop();
    end(false);
    return true;
  }

  int forget(const std::vector<std::string>& points) {
    if (kind_) return -1;  // (not while a job runs: the server forgets between jobs)
    int n = 0;
    for (const auto& p : points) {
      const std::string path = dir_ + "/pt/" + p + ".kv";
      for (const auto& r : refs_[p]) unref(r);
      refs_.erase(p);
      n += unlink(path.c_str()) == 0;
    }
    return n + sweep();
  }

  int reconcile(const std::vector<std::string>& keep) {
    if (kind_) return -1;
    int n = 0;
    for (const char* sub : {"/pt", "/seg"})
      for (const auto& f : dfmt::list(dir_ + sub))
        if (f.size() > 4 && f.compare(f.size() - 4, 4, ".tmp") == 0) n += unlink((dir_ + sub + "/" + f).c_str()) == 0;
    std::vector<std::string> drop;
    for (const auto& kv : refs_)
      if (std::find(keep.begin(), keep.end(), kv.first) == keep.end()) drop.push_back(kv.first);
    for (const auto& f : dfmt::list(dir_ + "/pt")) {  // (unreadable points: not in refs_)
      const std::string p = f.size() > 3 ? f.substr(0, f.size() - 3) : f;
      if (!refs_.count(p) && std::find(keep.begin(), keep.end(), p) == keep.end()) n += unlink((dir_ + "/pt/" + f).c_str()) == 0;
    }
    return n + forget(drop);
  }

  std::tuple<std::string, std::string, uint64_t> hash(int slot, int id, long q) {
    CUDA_CHECK(cudaStreamSynchronize(s_.stream));
    auto h = [](const std::vector<dio::Dev>& v, uint64_t& n) {
      std::vector<uint64_t> hs;
      std::vector<uint8_t> b;
      for (const auto& d : v) {
        b.resize(d.bytes);
        CUDA_CHECK(cudaMemcpy(b.data(), d.p, d.bytes, cudaMemcpyDeviceToHost));
        hs.push_back(dfmt::xxh64(b.data(), b.size())), n += d.bytes;
      }
      return dfmt::hex16(dfmt::xxh64(hs.data(), hs.size() * 8));
    };
    uint64_t n = 0, m = 0;
    std::vector<dio::Dev> ck;
    uint8_t* b = id >= 0 ? s_.ck_ptr(id) : nullptr;
    for (const auto& c : s_.ck(id >= 0 ? s_.ck_slot(id) : slot, q))
      ck.push_back(id >= 0 ? dio::Dev{c.second.tag, b + c.first, c.second.bytes} : c.second);
    const std::string r = h(s_.rows_below ? s_.rows_below(slot, q) : s_.rows(slot, 0, q), n), c = h(ck, m);
    return {r, c, n + m};
  }

  size_t pinned() { return jobs_->pinned(); }
  std::map<std::string, double> stats() {
    uint64_t pt = 0, seg = 0;
    for (const char* sub : {"/pt", "/seg"})
      for (const auto& f : dfmt::list(dir_ + sub)) (sub[1] == 'p' ? pt : seg) += dfmt::file_bytes(dir_ + sub + "/" + f);
    return {{"points", double(refs_.size())}, {"point_bytes", double(pt)}, {"segment_bytes", double(seg)},
            {"segments", double(segs_.size())}, {"pinned_bytes", double(jobs_->pinned())}, {"job", double(kind_)}};
  }

  // every rank's v (8 bytes a rank: (v, 0) — the transport's small gather takes 8-byte parts; a 4-byte part went to
  // NCCL, core/mem.h all_ranks; the same values)
  std::vector<double> gather(float v) {
    const int W = s_.comm->world();
    if (!dg_) CUDA_CHECK(cudaMalloc(&dg_, size_t(2 * W + 2) * sizeof(float)));
    hv_[0] = v, hv_[1] = 0.f;
    CUDA_CHECK(cudaMemcpyAsync(dg_ + 2 * W, hv_, 8, cudaMemcpyHostToDevice, s_.stream));
    s_.comm->all_gather_f32(dg_ + 2 * W, dg_, 2, s_.stream);
    std::vector<float> h(static_cast<size_t>(2 * W));
    CUDA_CHECK(cudaMemcpyAsync(h.data(), dg_, size_t(2 * W) * 4, cudaMemcpyDeviceToHost, s_.stream));
    CUDA_CHECK(cudaStreamSynchronize(s_.stream));
    std::vector<double> r(static_cast<size_t>(W));
    for (int i = 0; i < W; i++) r[size_t(i)] = h[size_t(2 * i)];
    return r;
  }

 private:
  struct Pin {
    bool on = false;
    int slot = -1, id = -1;
    long q = 0;
  };
  dfmt::Header head(uint32_t kind, long a, long b, long aux) const {
    dfmt::Header h;
    h.vkey = vkey_, h.layout = layout_, h.world = uint32_t(s_.world), h.rank = uint32_t(s_.rank), h.kind = kind;
    h.a = a, h.b = b, h.aux = aux, h.t_saved = int64_t(time(nullptr));
    return h;
  }
  void busy_check() {
    if (kind_) qlog::fail("prefix", "a disk call while a job runs (the server polls it to its end first)");
  }
  void refuse(const std::string& why) {
    refused_ = true, why_ = why;
  }
  // the verdict: a save kept (its point's segments counted) or not (its new files gone); a load's slot placed or reset
  void end(bool ok) {
    const int kind = kind_;
    pin_.on = false;
    if (!refused_) jobs_->finish(ok);
    if (kind == 1 && ok) add(point_path_);
    if (kind == 2) {
      if (ok) s_.placed(dst_, q_, ids_);
      else s_.reset(dst_);
      ids_.clear();
    }
    kind_ = 0, refused_ = false, why_.clear();
  }
  // Caches::disk_guard: an engine call about to unmap or rewrite what the job reads or writes → the job stops
  void guard(int slot, int id, long keep) {
    if (!pin_.on) return;
    (void)keep;  // (any restore or reset of the slot: a restore may remap a chunk below q — KvPool::own)
    const bool hit = (slot >= 0 && slot == pin_.slot) || (kind_ == 1 && id >= 0 && id == pin_.id);
    if (!hit) return;
    qlog::warn("prefix", "rank%d · the %s job stopped: an engine call reached what it %s (slot %d, buffer %d)", s_.rank,
               kind_ == 1 ? "save" : "load", kind_ == 1 ? "reads" : "writes", slot, id);
    pin_.on = false;
    jobs_->stop();  // (its verdict at the next poll: failed on every rank — they made the same call)
  }
  // the points of this rank and the segments they use
  void scan() {
    refs_.clear(), segs_.clear();
    for (const auto& f : dfmt::list(dir_ + "/pt"))
      if (f.size() == 35 && f.compare(32, 3, ".kv") == 0) add(dir_ + "/pt/" + f);
  }
  void add(const std::string& path) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    dfmt::Header h;
    std::string why;
    const bool ok = dfmt::read_header(fd, h, why);
    close(fd);
    if (!ok || h.kind != dfmt::kPoint) return;
    std::vector<std::string> r;
    for (const auto& s : h.segs) r.push_back(s.file()), segs_[s.file()]++;
    refs_[h.name.hex()] = std::move(r);
  }
  void unref(const std::string& seg) {
    auto it = segs_.find(seg);
    if (it != segs_.end() && --it->second <= 0) segs_.erase(it);
  }
  int sweep() {  // segments no point of this rank uses
    int n = 0;
    for (const auto& f : dfmt::list(dir_ + "/seg"))
      if (!segs_.count(f) && !(f.size() > 4 && f.compare(f.size() - 4, 4, ".tmp") == 0)) {
        n += unlink((dir_ + "/seg/" + f).c_str()) == 0;
      }
    return n;
  }

  Src s_;
  std::string root_, dir_, point_path_, why_;
  dfmt::Id vkey_, layout_;
  long S_;
  std::unique_ptr<dio::Jobs> jobs_;
  int kind_ = 0;  // the job: 0 none, 1 save, 2 load
  bool refused_ = false;
  Pin pin_;
  int dst_ = -1;
  long q_ = 0;
  std::vector<int> ids_;
  std::map<std::string, std::vector<std::string>> refs_;  // point (hex) → its segment files
  std::map<std::string, int> segs_;                        // segment file → points using it
  float* dg_ = nullptr;
  float hv_[2] = {0.f, 0.f};
};

inline std::unique_ptr<Disk>& disk() {
  static std::unique_ptr<Disk> d;
  return d;
}
inline void shutdown() { disk().reset(); }

// the calls on module m; make() → the model's Src (called at disk_init / disk_layout: the engine is up by then)
template <class Make>
void def(py::module_& m, Make make) {
  using nogil = py::call_guard<py::gil_scoped_release>;
  auto need = [](const char* call) -> Disk& {
    if (!disk()) qlog::fail("prefix", "%s before disk_init", call);
    return *disk();
  };
  m.def("disk_layout", [make] {  // (the piece size goes in: files of another one are of another version)
    Src s = make();
    return std::make_pair(s.layout() + " · piece " + std::to_string(dio::piece_bytes()), s.align());
  });
  m.def("disk_init", [make](const std::string& root, const std::string& vkey, double need_gib, long segment) {
    disk().reset();
    Src s = make();
    dfmt::Id vk;
    if (!dfmt::Id::parse(vkey, vk)) qlog::fail("prefix", "disk_init: version key %s", vkey.c_str());
    if (segment < 1 || segment % s.align()) qlog::fail("prefix", "disk_init: segment %ld (align %ld)", segment, s.align());
    // root = <base>/w<world>/<vkey>: the other version folders beside it go (never readable again)
    const size_t cut = root.find_last_of('/');
    const std::string parent = cut == std::string::npos ? "." : root.substr(0, cut), me = root.substr(cut + 1);
    const std::string dir = root + "/r" + std::to_string(s.rank);
    bool made = dfmt::mkdirs(dir + "/seg") && dfmt::mkdirs(dir + "/pt");
    if (made)
      for (const auto& n : dfmt::list(parent))
        if (n != me) dfmt::remove_all(parent + "/" + n);
    // free space + what this rank's files hold now (they count toward the cap), every rank's; the least decides
    uint64_t held = 0;
    for (const char* sub : {"/pt", "/seg"})
      for (const auto& f : dfmt::list(dir + sub)) held += dfmt::file_bytes(dir + sub + "/" + f);
    const double free = made ? dfmt::free_gib(dir) : -1.0, hg = double(held) / 1073741824.0;
    const int W = s.comm->world();
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, size_t(2 * W + 2) * sizeof(float)));
    const float mine[2] = {made ? float(free + hg) : -1.0f, 0.f};  // (8 bytes a rank: gather() above)
    CUDA_CHECK(cudaMemcpyAsync(d + 2 * W, mine, 8, cudaMemcpyHostToDevice, s.stream));
    s.comm->all_gather_f32(d + 2 * W, d, 2, s.stream);
    std::vector<float> two(static_cast<size_t>(2 * W)), all(static_cast<size_t>(W));
    CUDA_CHECK(cudaMemcpyAsync(two.data(), d, size_t(2 * W) * 4, cudaMemcpyDeviceToHost, s.stream));
    CUDA_CHECK(cudaStreamSynchronize(s.stream));
    CUDA_CHECK(cudaFree(d));
    for (int r = 0; r < W; r++) all[size_t(r)] = two[size_t(2 * r)];
    double low = 1e30;
    int low_r = 0;
    for (int r = 0; r < W; r++)
      if (all[size_t(r)] < low) low = all[size_t(r)], low_r = r;
    std::string why;
    if (low < 0) why = "rank " + std::to_string(low_r) + " cannot make its folder";
    else if (low < need_gib) {
      char b[160];
      std::snprintf(b, sizeof b, "rank %d has %.0f GiB free (with its prefix files), %.0f needed", low_r, low, need_gib);
      why = b;
    }
    double fixed = 0;  // (its pinned host memory: the workers' buffers — taken now, before the KV pool)
    if (why.empty()) {
      disk() = std::make_unique<Disk>(std::move(s), root, vk, segment);
      fixed = double(disk()->pinned()) / 1073741824.0;
    }
    return std::make_tuple(why.empty(), why, low, hg, fixed);
  }, nogil());
  m.def("disk_save", [need](int slot, int id, long q, const std::string& point, long aux,
                            const std::vector<std::string>& segs) { need("disk_save").save(slot, id, q, point, aux, segs); },
        nogil());
  m.def("disk_load", [need](int dst, long q, const std::string& point, long aux, std::vector<int> ids, int nsegs) {
    need("disk_load").load(dst, q, point, aux, std::move(ids), nsegs);
  }, nogil());
  m.def("disk_poll", [need]() { return need("disk_poll").poll(); }, nogil());
  m.def("disk_cancel", []() { return disk() ? disk()->cancel() : false; }, nogil());
  m.def("disk_forget", [need](const std::vector<std::string>& p) { return need("disk_forget").forget(p); }, nogil());
  m.def("disk_reconcile", [need](const std::vector<std::string>& k) { return need("disk_reconcile").reconcile(k); },
        nogil());
  m.def("disk_hash", [need](int slot, int id, long q) { return need("disk_hash").hash(slot, id, q); }, nogil());
  m.def("disk_stats", [need]() { return need("disk_stats").stats(); }, nogil());
}

}  // namespace dkb
}  // namespace PLUS_NS
