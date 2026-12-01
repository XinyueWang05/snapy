#pragma once

#include <configure.h>

#include <Eigen/Dense>
#include <limits>

#include "vic_layers.h"

namespace snap {

// A failed column is never back-substituted or redistributed. This sentinel
// lives in the existing solution buffer, avoiding separate CPU/CUDA status
// channels; the host module consumes it before any update is applied.
// delta: a Matrix<T, N, 1>* or its Layers (vic_layers.h)
template <class MV>
bool DISPATCH_MACRO vic_fail_column(MV delta, int il, int iu) {
  using T = typename vic_block_t<MV>::Scalar;
  for (int i = il; i <= iu; ++i)
    delta[i].setConstant(std::numeric_limits<T>::quiet_NaN());
  return false;
}

}  // namespace snap
