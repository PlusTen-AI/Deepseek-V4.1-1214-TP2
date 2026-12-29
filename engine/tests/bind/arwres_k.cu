// arwres_k.cu — the wide-residual library (src/kernels/wres) built for test_arwres.py at Mistral 5 Flash's shape
// (hidden 5632, three streams): wres_step and wres_ar_step (the pair transport's fused all-reduce + step), any tree.
#define PLUS_WRES_H 5632
#define PLUS_WRES_NS 3
#include "kernels/wres/wres_impl.cuh"
