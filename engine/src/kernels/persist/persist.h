// persist.h — persistent decode workers (common library kernels/persist; host side): a chain of a decode / verify
// step's ops that crosses a collective, run as ONE launch — the ops before the collective, the exchange with the peer
// inside the kernel (the pair transport's fused path: core/comm.h Comm::ar_rows, kernels/comm/rdma_ar_dev.cuh
// RowsCall, one CTA a row), the ops after it — instead of the ops' launches and the collective's kernels. The step's
// kernel-to-kernel gaps are already small under PDL (Flash P4684: no gain from more programmatic launches); what the
// worker removes is the chain's serial launches around the collective, the collective's own copy kernels, and (in
// the library's workers) one-CTA serial work done again with a whole CTA a row. A worker never changes an op's
// arithmetic: the ops' code is the policy's — the library's (below) or the model's (rows.cuh's hooks).
//
// Pieces (the model includes what it uses; nothing here is compiled into an engine that does not):
//   rows.cuh   the worker skeleton k_rows<Pol> + persist::launch<Pol>(desc, args, stream): the model's policy Pol
//              gives send (this rank's wire row) and recv (both rows → the outputs) — the model hook for op bodies
//   psel.cuh   P814 pers_sel: an idxsel rule's selection (scores → this rank's list → exchange → rank merge)
//   pom.cuh    P815 pers_pom: the rank merge of position-split attention partials (exchange → split.h lse merge)
//   persist.h  persist::op — the program op (core/program.h) that issues one chain's worker, and Chain, the flag by
//              which the chain's replaced ops skip the layer the worker covered
// The patches are the models' patches.def lines (common numbers, default off: an engine switches one on in its own
// patches.def / serve.model.toml); this library reads no patch itself — persist::op takes the patch id.
//
// Wiring a chain in a model's op table (layer.cc), e.g. ops A → [collective] → B replaced by one worker:
//   persist::Chain ch;                                    // (the engine's member: host state while a plan is issued)
//   v.push_back(A);                                       // A's run: what the worker does not cover (or nothing)
//   v.push_back(persist::op("x.worker", patch::my_patch, comm, &ch,
//       [](const PCtx& c, persist::Call& k) { k.buf = …; k.M = c.n; k.wl = MyPol::kWire; return c.n <= 16; },
//       [](const PCtx& c, const ArRowsDesc& d, cudaStream_t s) { persist::launch<MyPol>(d, MyArgs{…}, s); },
//       nullptr));                                        // declined: A's skipped work, if any
//   the collective's op: custom → if (ch.ran(c.layer)) return −1;  B's run: if (ch.take(c.layer)) return;
// The worker op is a kCustom collective with dec_only (lanes plans plan it as nothing) and need = the patch (off:
// every plan exactly as without it); it declares no buffers — it runs on main in the table's order (like the chain
// it replaces), which the chain's ops keep too.
#pragma once
#include <functional>
#include <string>
#include <utility>

#include "core/comm.h"
#include "core/program.h"

namespace PLUS_NS {
namespace persist {

// one call of the fused path: rows M, wl bf16 elements a row on the link (2·M·wl bytes within the transport's fused
// window: above the LL limit, ≤ 1 MiB — else ar_rows declines), buf the rows' 16-byte aligned base (the descriptor's
// a.buf; a worker reads its operands from its own arguments)
struct Call {
  bf16* buf = nullptr;
  int M = 0, wl = 0;
};
// the layer whose worker ran (host, while the plan is issued; −1 none): the collective's op asks ran(), the last
// replaced op take()s it
struct Chain {
  int layer = -1;
  bool ran(int L) const { return layer == L; }
  bool take(int L) {
    if (layer != L) return false;
    layer = -1;
    return true;
  }
};

// the program op of one chain's worker: when(c, call) — this call takes the worker (and its rows), body — the model's
// launch with the transport's descriptor, declined(c) (may be null) — what the chain's first op left to the worker
// when the transport declines the call (nothing was issued; the chain's own ops then run as they are)
inline POp op(std::string name, int patch, Comm* comm, Chain* ch, std::function<bool(const PCtx&, Call&)> when,
              std::function<void(const PCtx&, const ArRowsDesc&, cudaStream_t)> body,
              std::function<void(const PCtx&)> declined) {
  POp o;
  o.name = std::move(name), o.rows = Rows::kHeads, o.sp = false;
  o.coll.kind = PColl::kCustom, o.coll.dec_only = true, o.coll.need = patch;
  o.coll.custom = [=](const PCtx& c, PComm&, bool async) -> int {
    Call k;
    if (!when(c, k)) return -1;
    if (!async && comm &&
        comm->ar_rows(k.buf, k.M, k.wl, k.wl, c.s, [&](const ArRowsDesc& d, cudaStream_t x) { body(c, d, x); }))
      ch->layer = c.layer;
    else if (declined)  // (an asynchronous plan's call, or the transport declined: nothing issued)
      declined(c);
    return -1;
  };
  return o;
}

}  // namespace persist
}  // namespace PLUS_NS
