// gemm.cu — DeepSeek-V4.1's build of the format GEMM library (common kernels/gemm, contract gemm.h): MXFP8 W8A8 (the
// FP8 32 × 32 block weights as stored — Engram's wkv, kernels/engram) and FP8 block W8A8 (built by default, unused).
// No SwiGLU through it (glu_limit unused: +inf). The library's schedule switches at their defaults (each keeps the bits)
// but P900 tune (the model's tile table, when tools/tune.py has made one: model/tune_table.h; none yet — the rule).
#include "kernels/gemm/gemm_impl.cuh"
#include "model/patches.h"

namespace PLUS_NS {

GemmModel gemm_model() {
  GemmModel m;
  m.tune = patch::on(patch::tune);
  return m;
}

}  // namespace PLUS_NS
