#pragma once

// C/C++
#include <cstdint>
#include <type_traits>
#include <utility>

// eigen
#include <Eigen/Dense>

// base
#include <configure.h>

namespace snap {

//! A column's per-layer blocks (the N x N a, b, c or the N vectors delta,
//! z0, z1) at a layer stride s: entry k of layer i's block (column-major, as
//! Eigen stores it) is p[(i * size + k) * s]. s = 1 is the array of Eigen
//! blocks of a Matrix*; the CUDA buffers put the column index innermost
//! (s = the number of columns), so a warp's 32 columns read one entry of
//! their blocks from consecutive addresses. layers[i] maps layer i's block in
//! place, so every expression on it is the one on Matrix* (layers[i]).
template <typename M>
struct Layers {
  using Scalar = typename M::Scalar;
  using Map = Eigen::Map<M, Eigen::Unaligned,
                         Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>>;
  static constexpr int kSize = M::SizeAtCompileTime;

  Scalar* p = nullptr;
  int64_t s = 1;

  DISPATCH_MACRO Map operator[](int i) const {
    return Map(p + int64_t(i) * kSize * s,
               Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(
                   M::RowsAtCompileTime * s, s));
  }
  //! the blocks from layer i on
  DISPATCH_MACRO Layers operator+(int i) const {
    return {p + int64_t(i) * kSize * s, s};
  }
};

//! no blocks (an absent z0, z1)
template <typename M>
DISPATCH_MACRO bool vic_null(M const* v) {
  return v == nullptr;
}
template <typename M>
DISPATCH_MACRO bool vic_null(Layers<M> const& v) {
  return v.p == nullptr;
}

//! the block type (Eigen::Matrix) of a Matrix* or a Layers
template <class P>
using vic_block_t =
    typename std::decay_t<decltype(std::declval<P>()[0])>::PlainObject;

}  // namespace snap
