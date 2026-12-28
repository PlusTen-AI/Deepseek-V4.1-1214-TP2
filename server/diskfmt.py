"""diskfmt.py — the prefix files' names and headers ([prefix]: server/diskcache.py on rank 0, the engines'
core/disk_fmt.h on every rank, engine/tests/fake_engine.py). Stdlib only.

A file (one rank's part, little-endian): a header of `hbytes` bytes (a multiple of 4096) then its pieces, each at a
4096-aligned offset. Header: the 128-byte fixed part (FIX below), then for a point the full names of the segments below
it (24 bytes each: the segment's 16-byte prefix name + its 8-byte content digest), then the piece table (56 bytes a
piece: tag u32, 0 u32, offset u64, bytes u64, hash 32 bytes — xxh64 in the first 8), the last 8 bytes of the header the
xxh64 of the header before them. Fields: magic, format, algo (1 = xxh64), vkey (the version key's 16 bytes), world,
rank, kind (1 segment, 2 point), npieces, name (16 bytes), a, b (a segment: positions [a, b); a point: its last
segment's start and q), aux (a point: the token at q its drafter rows hold, −1 none; a segment: its content digest as
i64), data bytes, layout (16 bytes: the rank's cache layout hash), nsegs, hbytes, t_saved (unix s).

Names: a segment's prefix name = the 16-byte blake2b of the seed (version key + cache_salt) and the prompt's int32 token
ids [0, b); its file seg/<name hex>-<digest hex16>.kv (the digest: its rank's bytes — two histories of the same tokens
share a segment only when their bytes are the same). A point's name = blake2b-16 of (the prefix name at q, aux); its
file pt/<name hex>.kv."""
import hashlib
import os
import struct
from array import array

MAGIC = b"PLUSKV1\x00"
FORMAT = 1
ALGO_XXH64 = 1
KIND_SEG, KIND_POINT = 1, 2
FIX = struct.Struct("<8sII16sIIII16sqqqQ16sIIq")  # 128 bytes
SEG_REF = 24
PIECE = struct.Struct("<IIQQ32s")
ALIGN = 4096
assert FIX.size == 128 and PIECE.size == 56

M64 = (1 << 64) - 1
P1, P2, P3, P4, P5 = (0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63,
                      0x27D4EB2F165667C5)


def _rotl(x, r):
    return ((x << r) | (x >> (64 - r))) & M64


def _round(acc, v):
    return (_rotl((acc + v * P2) & M64, 31) * P1) & M64


def xxh64(b, seed=0):
    """XXH64 (xxHash's 64-bit hash) in pure Python — headers and tests (the engines hash the data in C++)"""
    n, i = len(b), 0
    if n >= 32:
        v = [(seed + P1 + P2) & M64, (seed + P2) & M64, seed & M64, (seed - P1) & M64]
        while i + 32 <= n:
            for j in range(4):
                v[j] = _round(v[j], int.from_bytes(b[i + 8 * j:i + 8 * j + 8], "little"))
            i += 32
        h = (_rotl(v[0], 1) + _rotl(v[1], 7) + _rotl(v[2], 12) + _rotl(v[3], 18)) & M64
        for x in v:
            h = ((h ^ _round(0, x)) * P1 + P4) & M64
    else:
        h = (seed + P5) & M64
    h = (h + n) & M64
    while i + 8 <= n:
        h = (_rotl(h ^ _round(0, int.from_bytes(b[i:i + 8], "little")), 27) * P1 + P4) & M64
        i += 8
    if i + 4 <= n:
        h = (_rotl(h ^ (int.from_bytes(b[i:i + 4], "little") * P1 & M64), 23) * P2 + P3) & M64
        i += 4
    while i < n:
        h = (_rotl(h ^ (b[i] * P5 & M64), 11) * P1) & M64
        i += 1
    h ^= h >> 33
    h = (h * P2) & M64
    h ^= h >> 29
    h = (h * P3) & M64
    return h ^ (h >> 32)


def seed(vkey, salt=None):
    """the names' seed: the version key's 16 bytes and the request's cache_salt (None: none)"""
    return bytes(vkey) + (b"\x00" if salt is None else b"\x01" + str(salt).encode())


def prefix_names(sd, tokens, bounds):
    """{b: the 16-byte prefix name of tokens[:b]} for each b in bounds (≤ len(tokens)), in one pass over the tokens"""
    h = hashlib.blake2b(sd, digest_size=16)
    out, at = {}, 0
    for b in sorted(set(bounds)):
        if b > at:
            h.update(array("i", tokens[at:b]).tobytes())
            at = b
        out[b] = h.copy().digest()
    return out


def point_name(prefix, aux):
    """a point's 16-byte name from its prefix name at q and aux (the token at q its drafter rows hold, −1 none)"""
    return hashlib.blake2b(bytes(prefix) + struct.pack("<q", int(aux)) + b"pt", digest_size=16).digest()


def seg_file(base, digest):
    return f"{bytes(base).hex()}-{digest & M64:016x}.kv"


def point_file(name):
    return f"{bytes(name).hex()}.kv"


def header_bytes(nsegs, npieces):
    return -(-(FIX.size + nsegs * SEG_REF + npieces * PIECE.size + 8) // ALIGN) * ALIGN


def pack_header(vkey, world, rank, kind, name, a, b, aux, layout, segs, pieces, t_saved):
    """segs: [(base 16 bytes, digest u64)]; pieces: [(tag, offset, bytes, hash bytes)] → the header's bytes"""
    hb = header_bytes(len(segs), len(pieces))
    data = sum(p[2] for p in pieces)
    aux = int(aux) & M64
    aux = aux - (1 << 64) if aux >> 63 else aux  # (a segment's digest: its u64 as i64)
    out = bytearray(hb)
    FIX.pack_into(out, 0, MAGIC, FORMAT, ALGO_XXH64, bytes(vkey), world, rank, kind, len(pieces), bytes(name), a, b,
                  aux, data, bytes(layout), len(segs), hb, int(t_saved))
    o = FIX.size
    for base, dg in segs:
        out[o:o + 16] = bytes(base)
        out[o + 16:o + 24] = struct.pack("<Q", dg & M64)
        o += SEG_REF
    for tag, off, n, hsh in pieces:
        PIECE.pack_into(out, o, tag, 0, off, n, bytes(hsh).ljust(32, b"\x00"))
        o += PIECE.size
    out[hb - 8:] = struct.pack("<Q", xxh64(bytes(out[:hb - 8])))
    return bytes(out)


def read_header(path, check=True):
    """a file's header → dict (None: not a prefix file of this format, or a damaged header)"""
    try:
        with open(path, "rb") as f:
            head = f.read(ALIGN)
            if len(head) < FIX.size:
                return None
            v = FIX.unpack_from(head, 0)
            if v[0] != MAGIC or v[1] != FORMAT:
                return None
            hb = v[15]
            if hb > len(head):
                head += f.read(hb - len(head))
            if len(head) < hb or hb < FIX.size + 8:
                return None
    except OSError:
        return None
    if check and struct.unpack_from("<Q", head, hb - 8)[0] != xxh64(head[:hb - 8]):
        return None
    d = dict(zip(("magic", "format", "algo", "vkey", "world", "rank", "kind", "npieces", "name", "a", "b", "aux",
                  "data", "layout", "nsegs", "hbytes", "t_saved"), v))
    o, segs = FIX.size, []
    for _ in range(d["nsegs"]):
        segs.append((head[o:o + 16], struct.unpack_from("<Q", head, o + 16)[0]))
        o += SEG_REF
    pieces = []
    for _ in range(d["npieces"]):
        tag, _z, off, n, hsh = PIECE.unpack_from(head, o)
        pieces.append((tag, off, n, hsh))
        o += PIECE.size
    d["segs"], d["pieces"] = segs, pieces
    return d


def piece_offsets(hb, sizes):
    """the pieces' offsets after a header of hb bytes (each 4096-aligned)"""
    out, o = [], hb
    for n in sizes:
        out.append(o)
        o = -(-(o + n) // ALIGN) * ALIGN
    return out


def write_atomic(path, blobs, mode=0o600):
    """[(offset, bytes)] into path through path.tmp, fsync, rename (the fake engine's write; the engines' is C++)"""
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        for off, b in blobs:
            os.pwrite(fd, b, off)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.rename(tmp, path)
