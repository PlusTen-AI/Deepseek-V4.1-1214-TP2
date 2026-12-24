// fitqd_k.cu — the FITQ 2.0 dense linear library (src/kernels/fitq, fitq_dense.h) built for its tests (test_fitqd.py),
// in any engine's tree: the model's switches settable from the test (fitqd_set_model).
#include "kernels/fitq/fitq_impl.cuh"

namespace PLUS_NS {
FitqModel g_fitqd_model;
FitqModel fitq_model() { return g_fitqd_model; }
void fitqd_set_model(bool pdl, bool a8) { g_fitqd_model.pdl = pdl, g_fitqd_model.a8 = a8; }
void fitqd_set_dk(bool on) { g_fitqd_model.dk = on; }
}  // namespace PLUS_NS
