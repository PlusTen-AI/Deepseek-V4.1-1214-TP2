// disk_fmt.h — the prefix files ([prefix], server/diskcache.py; the format's words: server/diskfmt.py, the same bytes):
// XXH64, the header (fixed part, the segment references of a point, the piece table, the header's own xxh64), the
// file names, and the file calls the jobs make (core/disk_io.h). Host only, no CUDA.
#pragma once
#ifndef _GNU_SOURCE
#define _GNU_SOURCE  // (sync_file_range)
#endif
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace PLUS_NS {
namespace dfmt {

constexpr char kMagic[8] = {'P', 'L', 'U', 'S', 'K', 'V', '1', '\0'};
constexpr uint32_t kFormat = 1, kAlgoXxh64 = 1, kSeg = 1, kPoint = 2;
constexpr size_t kFix = 128, kSegRef = 24, kPiece = 56, kAlign = 4096;

// ---- XXH64 (xxHash's 64-bit hash; the same values as server/diskfmt.py xxh64) -------------------------------------
namespace xx {
constexpr uint64_t P1 = 0x9E3779B185EBCA87ULL, P2 = 0xC2B2AE3D27D4EB4FULL, P3 = 0x165667B19E3779F9ULL,
                   P4 = 0x85EBCA77C2B2AE63ULL, P5 = 0x27D4EB2F165667C5ULL;
inline uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }  // (little-endian hosts)
inline uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t round(uint64_t acc, uint64_t v) { return rotl(acc + v * P2, 31) * P1; }
inline uint64_t merge(uint64_t h, uint64_t v) { return (h ^ round(0, v)) * P1 + P4; }
}  // namespace xx

inline uint64_t xxh64(const void* data, size_t n, uint64_t seed = 0) {
  using namespace xx;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  const uint8_t* const end = p + n;
  uint64_t h;
  if (n >= 32) {
    uint64_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
    for (const uint8_t* lim = end - 32; p <= lim; p += 32)
      v1 = round(v1, rd64(p)), v2 = round(v2, rd64(p + 8)), v3 = round(v3, rd64(p + 16)), v4 = round(v4, rd64(p + 24));
    h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
    h = merge(h, v1), h = merge(h, v2), h = merge(h, v3), h = merge(h, v4);
  } else {
    h = seed + P5;
  }
  h += n;
  for (; p + 8 <= end; p += 8) h = rotl(h ^ round(0, rd64(p)), 27) * P1 + P4;
  if (p + 4 <= end) h = rotl(h ^ (uint64_t(rd32(p)) * P1), 23) * P2 + P3, p += 4;
  for (; p < end; p++) h = rotl(h ^ (uint64_t(*p) * P5), 11) * P1;
  h ^= h >> 33, h *= P2, h ^= h >> 29, h *= P3, h ^= h >> 32;
  return h;
}

// a 16-byte name / key as text and back
struct Id {
  uint8_t b[16] = {};
  std::string hex() const {
    static const char* d = "0123456789abcdef";
    std::string s(32, '0');
    for (int i = 0; i < 16; i++) s[2 * i] = d[b[i] >> 4], s[2 * i + 1] = d[b[i] & 15];
    return s;
  }
  static bool parse(const std::string& s, Id& out) {
    if (s.size() != 32) return false;
    for (int i = 0; i < 32; i++) {
      const char c = s[size_t(i)];
      const int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
      if (v < 0) return false;
      out.b[i / 2] = uint8_t(i % 2 ? (out.b[i / 2] | v) : v << 4);
    }
    return true;
  }
  bool operator==(const Id& o) const { return !std::memcmp(b, o.b, 16); }
  bool operator<(const Id& o) const { return std::memcmp(b, o.b, 16) < 0; }
};
// a 16-byte hash of a text (the layout): xxh64 with two seeds
inline Id id_of(const std::string& s) {
  Id r;
  const uint64_t a = xxh64(s.data(), s.size(), 0x6c61796f7574ULL), b = xxh64(s.data(), s.size(), 0x706c7573ULL);
  std::memcpy(r.b, &a, 8), std::memcpy(r.b + 8, &b, 8);
  return r;
}
inline std::string hex16(uint64_t v) {
  char s[17];
  std::snprintf(s, sizeof s, "%016llx", (unsigned long long)v);
  return s;
}

struct SegRef {
  Id base;
  uint64_t digest = 0;
  std::string file() const { return base.hex() + "-" + hex16(digest) + ".kv"; }
};
struct PieceRec {
  uint32_t tag = 0;
  uint64_t off = 0, bytes = 0, hash = 0;
};
struct Header {
  Id vkey, name, layout;
  uint32_t algo = kAlgoXxh64, world = 0, rank = 0, kind = 0;
  int64_t a = 0, b = 0, aux = -1, t_saved = 0;
  uint64_t data = 0;
  std::vector<SegRef> segs;
  std::vector<PieceRec> pieces;
  uint32_t hbytes = 0;  // (read back / set by pack)
};

inline size_t up(size_t n, size_t a) { return (n + a - 1) / a * a; }
inline size_t header_bytes(size_t nsegs, size_t npieces) { return up(kFix + nsegs * kSegRef + npieces * kPiece + 8, kAlign); }

// the pieces' offsets after the header (4096-aligned each) → the file's size
inline uint64_t layout_pieces(Header& h) {
  h.hbytes = uint32_t(header_bytes(h.segs.size(), h.pieces.size()));
  uint64_t o = h.hbytes;
  h.data = 0;
  for (auto& p : h.pieces) p.off = o, o = up(o + p.bytes, kAlign), h.data += p.bytes;
  return o;
}

inline std::vector<uint8_t> pack(const Header& h) {
  std::vector<uint8_t> out(h.hbytes, 0);
  uint8_t* o = out.data();
  auto w32 = [&](size_t at, uint32_t v) { std::memcpy(o + at, &v, 4); };
  auto w64 = [&](size_t at, uint64_t v) { std::memcpy(o + at, &v, 8); };
  std::memcpy(o, kMagic, 8);
  w32(8, kFormat), w32(12, h.algo);
  std::memcpy(o + 16, h.vkey.b, 16);
  w32(32, h.world), w32(36, h.rank), w32(40, h.kind), w32(44, uint32_t(h.pieces.size()));
  std::memcpy(o + 48, h.name.b, 16);
  w64(64, uint64_t(h.a)), w64(72, uint64_t(h.b)), w64(80, uint64_t(h.aux)), w64(88, h.data);
  std::memcpy(o + 96, h.layout.b, 16);
  w32(112, uint32_t(h.segs.size())), w32(116, h.hbytes), w64(120, uint64_t(h.t_saved));
  size_t at = kFix;
  for (const auto& s : h.segs) std::memcpy(o + at, s.base.b, 16), w64(at + 16, s.digest), at += kSegRef;
  for (const auto& p : h.pieces) w32(at, p.tag), w32(at + 4, 0), w64(at + 8, p.off), w64(at + 16, p.bytes), w64(at + 24, p.hash), at += kPiece;
  w64(h.hbytes - 8, xxh64(o, h.hbytes - 8));
  return out;
}

// a header from bytes (`have` of them at b: the file's start) → false with `why` (not this format, damaged, short)
inline bool parse_header(const uint8_t* b, size_t have, Header& h, std::string& why) {
  if (have < kFix) return why = "short header", false;
  auto r32 = [&](size_t at) { uint32_t v; std::memcpy(&v, b + at, 4); return v; };
  auto r64 = [&](size_t at) { uint64_t v; std::memcpy(&v, b + at, 8); return v; };
  if (std::memcmp(b, kMagic, 8) || r32(8) != kFormat) return why = "not a prefix file of this format", false;
  const uint32_t hb = r32(116), ns = r32(112), np = r32(44);
  if (ns > (1u << 20) || np > (1u << 24) || hb != header_bytes(ns, np)) return why = "header size", false;
  if (have < hb) return why = "short header", false;
  if (r64(hb - 8) != xxh64(b, hb - 8)) return why = "header checksum", false;
  h.algo = r32(12);
  std::memcpy(h.vkey.b, b + 16, 16);
  h.world = r32(32), h.rank = r32(36), h.kind = r32(40);
  std::memcpy(h.name.b, b + 48, 16);
  h.a = int64_t(r64(64)), h.b = int64_t(r64(72)), h.aux = int64_t(r64(80)), h.data = r64(88);
  std::memcpy(h.layout.b, b + 96, 16);
  h.hbytes = hb, h.t_saved = int64_t(r64(120));
  size_t at = kFix;
  h.segs.resize(ns), h.pieces.resize(np);
  for (auto& s : h.segs) std::memcpy(s.base.b, b + at, 16), s.digest = r64(at + 16), at += kSegRef;
  for (auto& p : h.pieces) p.tag = r32(at), p.off = r64(at + 8), p.bytes = r64(at + 16), p.hash = r64(at + 24), at += kPiece;
  return true;
}
// a file's header (fd) → false with `why`
inline bool read_header(int fd, Header& h, std::string& why) {
  std::vector<uint8_t> b(kAlign);
  const ssize_t n = pread(fd, b.data(), kAlign, 0);
  if (n < ssize_t(kFix)) return why = "short header", false;
  uint32_t hb;
  std::memcpy(&hb, b.data() + 116, 4);
  if (hb > kAlign && hb <= (64u << 20)) {
    b.resize(hb);
    if (pread(fd, b.data(), hb, 0) != ssize_t(hb)) return why = "short header", false;
    return parse_header(b.data(), hb, h, why);
  }
  return parse_header(b.data(), size_t(n), h, why);
}

// ---- files -----------------------------------------------------------------------------------------------------------
inline bool mkdirs(const std::string& path, mode_t mode = 0700) {  // every missing part made with `mode`
  std::string cur;
  for (size_t i = 0; i <= path.size(); i++) {
    if (i == path.size() || path[i] == '/') {
      if (!cur.empty() && mkdir(cur.c_str(), mode) != 0 && errno != EEXIST) return false;
    }
    if (i < path.size()) cur += path[i];
  }
  struct stat st;
  return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
inline std::vector<std::string> list(const std::string& dir) {  // file names (no . / ..)
  std::vector<std::string> out;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d))
      if (std::strcmp(e->d_name, ".") && std::strcmp(e->d_name, "..")) out.push_back(e->d_name);
    closedir(d);
  }
  return out;
}
inline void remove_all(const std::string& path) {  // a file, or a folder and everything in it
  struct stat st;
  if (lstat(path.c_str(), &st) != 0) return;
  if (S_ISDIR(st.st_mode)) {
    for (const auto& n : list(path)) remove_all(path + "/" + n);
    rmdir(path.c_str());
  } else {
    unlink(path.c_str());
  }
}
inline uint64_t file_bytes(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 ? uint64_t(st.st_size) : 0;
}
inline double free_gib(const std::string& path) {  // the file system's room for this user
  struct statvfs v;
  if (statvfs(path.c_str(), &v) != 0) return 0;
  return double(v.f_bavail) * double(v.f_frsize) / 1073741824.0;
}
inline bool write_all(int fd, const void* p, size_t n, uint64_t off) {
  const uint8_t* c = static_cast<const uint8_t*>(p);
  while (n) {
    const ssize_t w = pwrite(fd, c, n, off_t(off));
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    c += w, n -= size_t(w), off += uint64_t(w);
  }
  return true;
}
inline bool read_all(int fd, void* p, size_t n, uint64_t off) {
  uint8_t* c = static_cast<uint8_t*>(p);
  while (n) {
    const ssize_t r = pread(fd, c, n, off_t(off));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    c += r, n -= size_t(r), off += uint64_t(r);
  }
  return true;
}
// a file read front to back (Linux: readahead advice; elsewhere nothing)
inline void advise(int fd, bool sequential) {
#ifdef POSIX_FADV_SEQUENTIAL
  if (sequential) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#else
  (void)fd, (void)sequential;
#endif
}
// a piece written: on the disk now (its pages stay in the page cache, clean — the OS gives them back when it needs
// them, so a job never holds dirty pages beyond its pieces in flight) (Linux; elsewhere nothing)
inline void flush(int fd, uint64_t off, size_t n) {
#if defined(SYNC_FILE_RANGE_WRITE)
  sync_file_range(fd, off_t(off), off_t(n), SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
#else
  (void)fd, (void)off, (void)n;
#endif
}
inline void fsync_dir(const std::string& dir) {
  const int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY);
  if (fd >= 0) fsync(fd), close(fd);
}

}  // namespace dfmt
}  // namespace PLUS_NS
