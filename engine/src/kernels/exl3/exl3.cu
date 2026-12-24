// exl3.cu — DeepSeek-V4.1's instance of the common EXL3 dense library (kernels/exl3/exl3_dense.h): attention wq_a /
// wq_b / wkv / wo_a (group slices) / wo_b, the shared expert, the indexer's wq_b and the head (the drafter's linears:
// K6). Its switches from the model's patches (patches.def 1300–1324, 1402–1403, HY4's numbers: every one keeps the dec bits; P1308
// the prefill rule of the wide shapes). The pair / epilogue entries (the library's P1305 / P1306 / P1311) only act in
// exl3_linear2 / _silu / _round / _acc_bf16, which this model does not call: off, not patches here.
#include "kernels/exl3/exl3_impl.cuh"
#include "model/patches.h"

namespace PLUS_NS {
Exl3Model exl3_model() {
  Exl3Model m;
  m.pdl = patch::on(patch::exl3_pdl), m.nocl = patch::on(patch::exl3_nocl), m.deep = patch::on(patch::exl3_deep);
  m.fin = patch::on(patch::exl3_fin), m.pf = patch::on(patch::exl3_pf), m.pair = false;
  m.epi = false, m.w2 = patch::on(patch::exl3_w2), m.pf2 = patch::on(patch::exl3_pf2);
  m.mid = patch::on(patch::exl3_mid), m.mid_fr = patch::on(patch::exl3_mid_fr);
  m.mid_pair = false, m.mid_tk = patch::on(patch::exl3_mid_tk);
  m.dk = patch::on(patch::exl3_dk), m.pf3 = patch::on(patch::exl3_pf3);
  m.dk2 = patch::on(patch::exl3_dk2), m.dkn = patch::on(patch::exl3_dkn), m.dkt = patch::on(patch::exl3_dkt);
  m.pfa = patch::on(patch::exl3_pfa), m.pf2a = patch::on(patch::exl3_pf2a), m.pfn = patch::on(patch::exl3_pfn);
  return m;
}
}  // namespace PLUS_NS
