// pom.cuh — kernels/persist's partial-merge worker (P815 pers_pom, persist.h): the rank merge of a position-split
// attention's normalized partials in ONE launch over the pair — this rank's partial row (NH heads × D fp32, o / l)
// and its lse [NH] (log2-sum-exp, −inf: no keys) to the peer, then o = core/split.h lse_mix over both in rank order →
// bf16 [NH × D] — in place of the partials' all-gather and the model's merge kernel (the split.h lse_weights /
// lse_mix rule: GLM's / Flash's k_merge). A rows.cuh policy: one CTA a row; the wire row = part ‖ lse (fp32,
// NH·D + NH values). Bits: the same lse_weights (Ex2: the model's exponent, e.g. latent::Exp2) and lse_mix on the
// same fp32 values (the peer's as the gather delivers them), latent::pack2 → the merge kernel's bf16 bytes.
// Device code, header-only: a model's .cu includes it.
#pragma once
#include "core/split.h"
#include "kernels/latent/math.cuh"
#include "kernels/persist/rows.cuh"

namespace PLUS_NS {
namespace persist {

struct PomArgs {
  const float* part = nullptr;  // this rank's partials [rows][ldp]: head h at h·D
  long ldp = 0;
  const float* lse = nullptr;  // [rows][ldl]
  long ldl = 0;
  int rank = 0;      // (two ranks: rank order 0, 1)
  bf16* o = nullptr;  // [rows][ldo] bf16, head h at h·D
  long ldo = 0;
};

// RCP (off by default): lse_mix<2, true> — the merge's · sp_rcp(den) form (core/split.h), as the model's merge kernel
template <int NH, int D, class Ex2, int NT = 1024, bool RCP = false>
struct PomPol {
  static_assert(NH % 4 == 0 && D % 4 == 0, "persist pom: 16-byte pieces");
  using Args = PomArgs;
  static constexpr int kThreads = NT;
  static constexpr size_t kSmemMax = 0;
  static __host__ size_t smem(const Args&) { return 0; }
  static constexpr int kWire = 2 * (NH * D + NH);  // bf16 slots a row: part ‖ lse fp32

  static __device__ __forceinline__ void send(const Args& a, int row, char* wire, uint8_t*) {
    const float4* p = reinterpret_cast<const float4*>(a.part + size_t(row) * a.ldp);
    const float4* l = reinterpret_cast<const float4*>(a.lse + size_t(row) * a.ldl);
    float4* w = reinterpret_cast<float4*>(wire);
    for (int i = threadIdx.x; i < NH * D / 4; i += NT) __stcs(w + i, __ldcs(p + i));
    for (int i = threadIdx.x; i < NH / 4; i += NT) __stcs(w + NH * D / 4 + i, __ldcs(l + i));
  }
  static __device__ __forceinline__ void recv(const Args& a, int row, const char*, const char* peer, uint8_t*) {
    const float* pp = reinterpret_cast<const float*>(peer);
    const float* po = a.part + size_t(row) * a.ldp;
    const float* lo = a.lse + size_t(row) * a.ldl;
    bf16* orow = a.o + size_t(row) * a.ldo;
    for (int it = threadIdx.x; it < NH * D / 4; it += NT) {
      const int h = it / (D / 4), d = 4 * (it % (D / 4));
      const float lm = lo[h], lp = __ldcs(pp + NH * D + h);
      const float4 xm = *reinterpret_cast<const float4*>(po + h * D + d);
      const float4 xp = __ldcs(reinterpret_cast<const float4*>(pp + h * D + d));
      const float4 x0 = a.rank == 0 ? xm : xp, x1 = a.rank == 0 ? xp : xm;
      const float L[2] = {a.rank == 0 ? lm : lp, a.rank == 0 ? lp : lm};
      float w[2];
      const float den = lse_weights(L, w, Ex2{});
      const float v0[2] = {x0.x, x1.x}, v1[2] = {x0.y, x1.y}, v2[2] = {x0.z, x1.z}, v3[2] = {x0.w, x1.w};
      const float z0 = lse_mix<2, RCP>(v0, w, den), z1 = lse_mix<2, RCP>(v1, w, den), z2 = lse_mix<2, RCP>(v2, w, den),
                  z3 = lse_mix<2, RCP>(v3, w, den);
      *reinterpret_cast<uint2*>(orow + h * D + d) = make_uint2(latent::pack2(z0, z1), latent::pack2(z2, z3));
    }
  }
};

}  // namespace persist
}  // namespace PLUS_NS
