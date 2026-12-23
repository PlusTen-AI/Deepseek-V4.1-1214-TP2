// linear_mx8.h — test hooks of lin_forward_mx8 (linear.h; linear_mx8.cu). The model calls lin_forward_mx8 only.
#pragma once

namespace PLUS_NS {

// lin_forward_mx8's tile, forced (tests/test_lin_mx8.py): −1 automatic (the rule in linear_mx8.cu), 0 the 128 × 64
// tile, 1 the 256 × 128 tile. The bits never depend on it.
void lin_mx8_force(int cfg);

}  // namespace PLUS_NS
