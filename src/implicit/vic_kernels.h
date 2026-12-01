#pragma once

// eigen
#include <Eigen/Dense>

// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/ReduceOpsUtils.h>

// base
#include <configure.h>

// snap
#include "forward_sweep_impl.h"
#include "implicit_dispatch.hpp"
#include "vic_assemble_impl.h"
#include "vic_layers.h"
#include "vic_redistribute_impl.h"

namespace snap {

//! The operands of the VIC TensorIterator (ImplicitHydroImpl::vic_config);
//! the Woodbury solve adds z0, z1 and the wall coefficients. kVicStatus is
//! the column's VicStatusBit (V3 I-5), one value per column (the operand is
//! broadcast along the rows and layers), in the solve's dtype.
enum VicOperand : int {
  kVicDu = 0,
  kVicMassFix,
  kVicW,
  kVicGamma,
  kVicArea,
  kVicVol,
  kVicA,
  kVicB,
  kVicC,
  kVicDelta,
  kVicSolid,
  kVicWorkLo,
  kVicWorkHi,
  kVicStatus,
  kVicZ0,
  kVicZ1,
  kVicKt0,  //!< the wall slopes' third points, one value per column
  kVicKt1,
  kVicFluid0,  //!< 1 if the column's first (last) cell is fluid, else 0
  kVicFluid1
};

//! a column's layout, the same for every column of the iterator. lstride:
//! the layer stride of a, b, c, delta, z0 and z1 (vic_layers.h), 1 on a CPU
struct VicLayout {
  int nlayer, ny, stride1, stride2;
  int64_t lstride;
};

template <typename T>
DISPATCH_MACRO T* vic_op(char* const* p, int k) {
  return reinterpret_cast<T*>(p[k]);
}

//! the blocks of operand k: on CUDA (S) Layers at the layer stride, so a
//! warp's columns read one entry from consecutive addresses; on a CPU the
//! contiguous Matrix* (lstride 1)
template <bool S, typename M>
DISPATCH_MACRO auto vic_blocks(char* const* p, int k, VicLayout const& L) {
  if constexpr (S)
    return Layers<M>{vic_op<typename M::Scalar>(p, k), L.lstride};
  else
    return vic_op<M>(p, k);
}

//! the predicated FP64 stage (I-6): a column it does not solve
template <typename T>
DISPATCH_MACRO bool vic_skipped(char* const* p) {
  return static_cast<int32_t>(vic_op<T>(p, kVicStatus)[0]) & kVicSkipColumn;
}

//! assemble a[i], b[i], c[i] of cell i; a solid cell gets (1/dt) I
template <bool S, typename T, int N>
DISPATCH_MACRO void vic_assemble_cell(char* const* p, VicLayout const& L, int i,
                                      double dt, double grav, int dir) {
  using Matrix = Eigen::Matrix<T, N, N>;
  using Vector = Eigen::Matrix<T, N, 1>;
  auto du = vic_op<T>(p, kVicDu);
  auto delta = vic_blocks<S, Vector>(p, kVicDelta, L);
  auto w = vic_op<T>(p, kVicW);
  auto gamma = vic_op<T>(p, kVicGamma);
  auto area = vic_op<T>(p, kVicArea);
  auto vol = vic_op<T>(p, kVicVol);
  auto work_lo = vic_op<T>(p, kVicWorkLo);
  auto work_hi = vic_op<T>(p, kVicWorkHi);
  auto a = vic_blocks<S, Matrix>(p, kVicA, L);
  auto b = vic_blocks<S, Matrix>(p, kVicB, L);
  auto c = vic_blocks<S, Matrix>(p, kVicC, L);
  auto solid = vic_op<T>(p, kVicSolid);
  int nlayer = L.nlayer, stride2 = L.stride2;
  if (vic_skipped<T>(p)) return;
  if (solid[i * stride2] != 0) {
    a[i].setIdentity();
    a[i] /= dt;
    b[i].setZero();
    c[i].setZero();
    if constexpr (N == 3) delta[i].setZero();  // no m_t right-hand side
    return;
  }
  bool lower = i > 0 && solid[(i - 1) * stride2] != 0;
  bool upper = i + 1 < nlayer && solid[(i + 1) * stride2] != 0;
  if constexpr (N == 3) {
    vic_assemble_partial_impl(a, b, c, w, gamma, area, vol, work_lo, work_hi, i,
                              0, nlayer - 1, dt, grav, dir, L.ny, L.stride1,
                              stride2, /*first_block=*/true,
                              /*last_block=*/true, lower, upper, du, delta);
  } else {
    vic_assemble_full_impl(a, b, c, w, gamma, area, vol, work_lo, work_hi, i, 0,
                           nlayer - 1, dt, grav, dir, L.ny, L.stride1, stride2,
                           /*first_block=*/true, /*last_block=*/true,
                           /*periodic=*/false, lower, upper);
  }
}

//! the input screen of one column: du, w (every row) and gamma finite
template <typename T>
DISPATCH_MACRO bool vic_column_finite(char* const* p, VicLayout const& L) {
  auto du = vic_op<T>(p, kVicDu);
  auto w = vic_op<T>(p, kVicW);
  auto gamma = vic_op<T>(p, kVicGamma);
  int nvar = ICY + L.ny;
  for (int i = 0; i < L.nlayer; ++i) {
    if (!std::isfinite(gamma[i * L.stride2])) return false;
    for (int n = 0; n < nvar; ++n) {
      int k = n * L.stride1 + i * L.stride2;
      if (!std::isfinite(du[k]) || !std::isfinite(w[k])) return false;
    }
  }
  return true;
}

//! the Woodbury correction of one column (#369's wall third points): the
//! rank-2 update y -= Z (I + V^T Z)^{-1} V^T y with y = delta and Z = (z0,
//! z1) after the back substitution.
template <bool S, typename T, int N>
DISPATCH_MACRO void vic_woodbury_column(char* const* p, VicLayout const& L,
                                        double dt) {
  using Vector = Eigen::Matrix<T, N, 1>;
  int nlayer = L.nlayer;
  auto y = vic_blocks<S, Vector>(p, kVicDelta, L);
  auto z0 = vic_blocks<S, Vector>(p, kVicZ0, L);
  auto z1 = vic_blocks<S, Vector>(p, kVicZ1, L);
  T k0 = -vic_op<T>(p, kVicKt0)[0] / T(dt);  // a tensor / a scalar, in T
  T k1 = -vic_op<T>(p, kVicKt1)[0] / T(dt);
  k0 = k0 * vic_op<T>(p, kVicFluid0)[0];
  k1 = k1 * vic_op<T>(p, kVicFluid1)[0];
  int i0 = 2, i1 = nlayer - 3;
  T m00 = T(1.) + k0 * z0[i0](0), m01 = k0 * z1[i0](0);
  T m10 = k1 * z0[i1](0), m11 = T(1.) + k1 * z1[i1](0);
  T r0 = k0 * y[i0](0), r1 = k1 * y[i1](0);
  T det = m00 * m11 - m01 * m10;
  T al0 = (m11 * r0 - m01 * r1) / det, al1 = (m00 * r1 - m10 * r0) / det;
  for (int i = 0; i < nlayer; ++i) {
    for (int row = 0; row < N; ++row) {
      y[i](row) -= z0[i](row) * al0;
      y[i](row) -= z1[i](row) * al1;
    }
  }
}

//! the column solve: forward sweep and back substitution. K = 2 (Woodbury):
//! the same factorisation also solves the unit E rows at the two wall cells
template <bool S, typename T, int N, int K>
DISPATCH_MACRO void vic_solve_column(char* const* p, VicLayout const& L,
                                     double dt, int dir) {
  using Matrix = Eigen::Matrix<T, N, N>;
  using Vector = Eigen::Matrix<T, N, 1>;
  auto du = vic_op<T>(p, kVicDu);
  auto a = vic_blocks<S, Matrix>(p, kVicA, L);
  auto b = vic_blocks<S, Matrix>(p, kVicB, L);
  auto c = vic_blocks<S, Matrix>(p, kVicC, L);
  auto delta = vic_blocks<S, Vector>(p, kVicDelta, L);
  decltype(delta) z0{}, z1{};  // none
  if constexpr (K == 2) {
    z0 = vic_blocks<S, Vector>(p, kVicZ0, L);
    z1 = vic_blocks<S, Vector>(p, kVicZ1, L);
  }
  int nlayer = L.nlayer;
  auto status = vic_op<T>(p, kVicStatus);
  int32_t bits = static_cast<int32_t>(status[0]);
  if (bits & kVicSkipColumn) return;
  if (!vic_column_finite<T>(p, L)) bits |= kVicInputNonfinite;
  // partial: delta holds the assembly's m_t right-hand-side term
  if (!ForwardSweep<K>(a, b, c, delta, du, dt, 0, nlayer - 1, dir, L.ny,
                       L.stride1, L.stride2, /*first_block=*/true,
                       /*last_block=*/true, N == 3, z0, z1, 0, nlayer - 1)) {
    status[0] = static_cast<T>(bits | kVicSingular);
    return;
  }
  vic_backward_substitute<T, N>(a, delta, 0, nlayer - 1, z0, z1);
  if constexpr (K == 2) vic_woodbury_column<S, T, N>(p, L, dt);
  for (int i = 0; i < nlayer; ++i)
    for (int row = 0; row < N; ++row)
      if (!std::isfinite(delta[i](row))) bits |= kVicResultNonfinite;
  status[0] = static_cast<T>(bits);
}

//! the lanes of one column (vic_solve_column_lanes): a barrier and a vote
//! over mask, the column's kVicLanes threads (CUDA only; the CPU never runs
//! the lane split)
DISPATCH_MACRO inline void vic_lane_sync(unsigned mask) {
#ifdef __CUDA_ARCH__
  __syncwarp(mask);
#endif
}
DISPATCH_MACRO inline bool vic_lane_any(unsigned mask, bool pred) {
#ifdef __CUDA_ARCH__
  return __any_sync(mask, pred);
#else
  return pred;
#endif
}

//! threads per column of the lane-split Woodbury solve: N for the columns of
//! a (and c), one each for y = delta, z0 and z1
constexpr int kVicLanes = 8;

//! The Woodbury column solve (K = 2, N = 5) on kVicLanes threads per column:
//! lane j < N carries column j of a through the elimination, a[i].col(j) -=
//! b[i] a[i-1].col(j) and lubksb on c[i].col(j); lanes N, N+1, N+2 carry y,
//! z0, z1. Each layer's eliminated a[i] goes through sh (2 x N x N, the
//! column's shared memory, double-buffered by layer) and every lane factors
//! it with the same ludcmp, so every value has ForwardSweep's arithmetic, in
//! its order: a column of a block product or of lubksb is computed from that
//! column alone. Then one lane per vector back-substitutes it, and the lanes
//! share the Woodbury correction and the screens layer by layer.
template <typename T, int N>
DISPATCH_MACRO void vic_solve_column_lanes(char* const* p, VicLayout const& L,
                                           double dt, int dir, int lane,
                                           unsigned mask, T* sh) {
  static_assert(N == 5, "the lane split solves the full (5x5) matrix");
  using Matrix = Eigen::Matrix<T, N, N>;
  using Vector = Eigen::Matrix<T, N, 1>;
  constexpr int K = 2;
  constexpr bool rowscale = std::is_same_v<T, float> && N > 4;
  auto du = vic_op<T>(p, kVicDu);
  auto w = vic_op<T>(p, kVicW);
  auto gamma = vic_op<T>(p, kVicGamma);
  auto a = vic_blocks<true, Matrix>(p, kVicA, L);
  auto b = vic_blocks<true, Matrix>(p, kVicB, L);
  auto c = vic_blocks<true, Matrix>(p, kVicC, L);
  auto delta = vic_blocks<true, Vector>(p, kVicDelta, L);
  auto z0 = vic_blocks<true, Vector>(p, kVicZ0, L);
  auto z1 = vic_blocks<true, Vector>(p, kVicZ1, L);
  // this lane's vector: delta, z0 or z1 (lanes >= N)
  auto v = lane == N ? delta : lane == N + 1 ? z0 : z1;
  int nlayer = L.nlayer, il = 0, iu = nlayer - 1, k0 = 0, k1 = nlayer - 1;
  int stride1 = L.stride1, stride2 = L.stride2, ny = L.ny;
  auto status = vic_op<T>(p, kVicStatus);
  int32_t bits = static_cast<int32_t>(status[0]);
  if (bits & kVicSkipColumn) return;

  // vic_column_finite, the layers shared over the lanes
  bool bad = false;
  int nvar = ICY + ny;
  for (int i = lane; i < nlayer && !bad; i += kVicLanes) {
    if (!std::isfinite(gamma[i * stride2])) bad = true;
    for (int n = 0; n < nvar; ++n) {
      int k = n * stride1 + i * stride2;
      if (!std::isfinite(du[k]) || !std::isfinite(w[k])) bad = true;
    }
  }
  if (vic_lane_any(mask, bad)) bits |= kVicInputNonfinite;

  // ForwardSweep<2>, N > 4
  auto unit = [&](int i, int k) {
    Vector e = Vector::Zero();
    if (i == k) e(N - 1) = 1;
    return e;
  };
  auto fail = [&]() {  // vic_fail_column
    if (lane == N)
      for (int i = il; i <= iu; ++i)
        delta[i].setConstant(std::numeric_limits<T>::quiet_NaN());
    if (lane == 0) status[0] = static_cast<T>(bits | kVicSingular);
  };
  int indx[N];
  Eigen::Matrix<T, N, N, Eigen::RowMajor> A;
  Vector x, prev, rhs, s;
  for (int i = il; i <= iu; ++i) {
    if constexpr (rowscale) {
      Matrix ai = a[i], bi = b[i], ci = c[i];
      for (int r = 0; r < N; ++r)
        s(r) = std::exp2(-std::round(std::log2(
            std::fmax(std::fmax(ai.row(r).cwiseAbs().maxCoeff(),
                                bi.row(r).cwiseAbs().maxCoeff()),
                      std::fmax(ci.row(r).cwiseAbs().maxCoeff(), T(1e-30))))));
    }
    Matrix const bi = b[i];
    if (lane < N) {  // the eliminated column j of a[i]
      x = a[i].col(lane);
      if (i > il) x -= bi * prev;
      for (int r = 0; r < N; ++r) sh[(i & 1) * N * N + lane * N + r] = x(r);
    } else if (lane == N) {
      rhs(0) = du[IDN * stride1 + i * stride2];
      for (int n = 0; n < ny; ++n)
        rhs(0) += du[(ICY + n) * stride1 + i * stride2];
      rhs(0) /= dt;
      rhs(1) = du[(IVX + dir) * stride1 + i * stride2] / dt;
      rhs(2) = du[(IVX + (IVY - IVX + dir) % 3) * stride1 + i * stride2] / dt;
      rhs(3) = du[(IVX + (IVZ - IVX + dir) % 3) * stride1 + i * stride2] / dt;
      rhs(4) = du[IPR * stride1 + i * stride2] / dt;
    }
    vic_lane_sync(mask);
    // every lane has read a[i] (the row scales) before a lane writes it
    if (lane < N) a[i].col(lane) = x;
    for (int r = 0; r < N; ++r)
      for (int q = 0; q < N; ++q) A(r, q) = sh[(i & 1) * N * N + q * N + r];
    for (int n = 0; n < N; ++n) indx[n] = n;
    if constexpr (rowscale) A = s.asDiagonal() * A;
    if (ludcmp<T, N, !rowscale>(A, indx) == 0) return fail();  // every lane
    // this lane's column of solved
    if (lane < N) {
      x = c[i].col(lane);
    } else if (i > il) {
      x = (lane == N ? rhs : unit(i, lane == N + 1 ? k0 : k1)) - bi * prev;
    } else {
      x = lane == N ? rhs : unit(i, lane == N + 1 ? k0 : k1);
    }
    if constexpr (rowscale) x = s.asDiagonal() * x;
    // lubksb, this column
    for (int r = 0; r < N; ++r) {
      int ip = indx[r];
      if (ip != r) {
        T tmp = x(ip);
        x(ip) = x(r);
        x(r) = tmp;
      }
      for (int q = 0; q < r; ++q) x(r) -= A(r, q) * x(q);
    }
    for (int r = N - 1; r >= 0; --r) {
      for (int q = r + 1; q < N; ++q) x(r) -= A(r, q) * x(q);
      x(r) /= A(r, r);
    }
    bad = false;
    for (int r = 0; r < N; ++r)
      if (!std::isfinite(x(r))) bad = true;
    if (vic_lane_any(mask, bad)) return fail();
    // stored as solved; ForwardSweep's re-test of these values cannot differ
    if (lane < N)
      a[i].col(lane) = x;
    else
      v[i] = x;
    prev = x;
  }
  vic_lane_sync(mask);  // a and the vectors, for every lane

  // vic_backward_substitute: each vector on its own lane
  if (lane >= N) {
    bool f = true;
    for (int r = 0; r < N; ++r)
      if (!std::isfinite(v[il](r))) f = false;
    if (f) {
      Vector next = v[iu];
      for (int i = iu - 1; i >= il; --i) {
        Matrix const ai = a[i];
        Vector vi = v[i];
        vi -= ai * next;
        v[i] = vi;
        next = vi;
      }
    }
  }
  vic_lane_sync(mask);

  // vic_woodbury_column: every lane forms the same 2x2 correction, then the
  // lanes update the layers in turn
  T kt0 = -vic_op<T>(p, kVicKt0)[0] / T(dt);  // a tensor / a scalar, in T
  T kt1 = -vic_op<T>(p, kVicKt1)[0] / T(dt);
  kt0 = kt0 * vic_op<T>(p, kVicFluid0)[0];
  kt1 = kt1 * vic_op<T>(p, kVicFluid1)[0];
  int i0 = 2, i1 = nlayer - 3;
  T m00 = T(1.) + kt0 * z0[i0](0), m01 = kt0 * z1[i0](0);
  T m10 = kt1 * z0[i1](0), m11 = T(1.) + kt1 * z1[i1](0);
  T r0 = kt0 * delta[i0](0), r1 = kt1 * delta[i1](0);
  T det = m00 * m11 - m01 * m10;
  T al0 = (m11 * r0 - m01 * r1) / det, al1 = (m00 * r1 - m10 * r0) / det;
  vic_lane_sync(mask);  // delta[i0], delta[i1] read before they change
  bad = false;
  for (int i = lane; i < nlayer; i += kVicLanes) {
    for (int row = 0; row < N; ++row) {
      delta[i](row) -= z0[i](row) * al0;
      delta[i](row) -= z1[i](row) * al1;
    }
    for (int row = 0; row < N; ++row)
      if (!std::isfinite(delta[i](row))) bad = true;
  }
  if (vic_lane_any(mask, bad)) bits |= kVicResultNonfinite;
  if (lane == 0) status[0] = static_cast<T>(bits);
}

//! the redistribution's serial column pass, per fluid segment: constituents
//! (and, for the partial matrix, the tangential momenta). It writes mass_fix
//! and the m_t rows of du, which vic_redistribute_one does not touch.
template <bool S, typename T, int N>
DISPATCH_MACRO void vic_redistribute_column(char* const* p, VicLayout const& L,
                                            int dir) {
  using Vector = Eigen::Matrix<T, N, 1>;
  auto du = vic_op<T>(p, kVicDu);
  auto mass_fix = vic_op<T>(p, kVicMassFix);
  auto w = vic_op<T>(p, kVicW);
  auto vol = vic_op<T>(p, kVicVol);
  auto delta = vic_blocks<S, Vector>(p, kVicDelta, L);
  auto solid = vic_op<T>(p, kVicSolid);
  int nlayer = L.nlayer, stride1 = L.stride1, stride2 = L.stride2;
  if (vic_skipped<T>(p)) return;
  for (int lo = 0; lo < nlayer;) {
    if (solid[lo * stride2] != 0) {
      ++lo;
      continue;
    }
    int hi = lo + 1;
    while (hi < nlayer && solid[hi * stride2] == 0) ++hi;
    vic_constituent_column<T, N>(
        du + lo * stride2, w + lo * stride2, mass_fix + lo * stride2,
        delta + lo, vol + lo * stride2, hi - lo, dir, L.ny, stride1, stride2);
    if constexpr (N == 3)
      vic_tangential_momentum_column(
          du + lo * stride2, w + lo * stride2, mass_fix + lo * stride2,
          vol + lo * stride2, hi - lo, dir, stride1, stride2);
    lo = hi;
  }
}

//! the redistribution of fluid cell i
template <bool S, typename T, int N>
DISPATCH_MACRO void vic_redistribute_one(char* const* p, VicLayout const& L,
                                         int i, int dir) {
  using Vector = Eigen::Matrix<T, N, 1>;
  auto solid = vic_op<T>(p, kVicSolid);
  if (vic_skipped<T>(p) || solid[i * L.stride2] != 0) return;
  vic_redistribute_cell<T, N>(vic_op<T>(p, kVicDu), vic_op<T>(p, kVicMassFix),
                              vic_blocks<S, Vector>(p, kVicDelta, L), i, dir,
                              L.ny, L.stride1, L.stride2);
}

//! One VIC stage for N x N blocks, on the launcher's columns. Launch provides
//!   columns<NOPS, NT>(iter, f): f(p) once per column, p the column's operand
//!     pointers (NT: CUDA threads per block);
//!   cells<NOPS, COLS>(iter, nlayer, f): f(p, i) once per (column, layer);
//!     COLS: consecutive CUDA threads take consecutive columns of one layer
//!     (else consecutive layers of one column);
//!   kLayers: the blocks are Layers at the layer stride L.lstride (else
//!     Matrix*, lstride 1).
//! On a CPU every column runs its cells in order, as one serial loop.
template <class Launch, typename T, int N>
void vic_stage_run(at::TensorIterator& iter, VicLayout L,
                   VicParams const& prm) {
  constexpr bool S = Launch::kLayers;
  double host_dt = prm.dt, grav = prm.grav;
  // V3 C4: a captured stage's kernels read the device dt (the same double),
  // so its graph replays with whatever dt the executor wrote there
  double const* dt_device = prm.dt_device;
  int dir = prm.dir;
  switch (prm.stage) {
    case VicStage::assemble:
      // a warp writes one entry of 32 columns' blocks, side by side
      Launch::template cells<14, /*COLS=*/S>(
          iter, L.nlayer, [=] DISPATCH_MACRO(char* const* p, int i) {
            double dt = dt_device ? *dt_device : host_dt;
            vic_assemble_cell<S, T, N>(p, L, i, dt, grav, dir);
          });
      break;
    case VicStage::solve:
      if constexpr (Launch::kLanes && N == 5) {
        if (prm.woodbury) {  // kVicLanes threads per column
          Launch::template lanes<20, T, N>(
              iter, [=] DISPATCH_MACRO(char* const* p, int lane, unsigned mask,
                                       T* sh) {
                double dt = dt_device ? *dt_device : host_dt;
                vic_solve_column_lanes<T, N>(p, L, dt, dir, lane, mask, sh);
              });
          break;
        }
      }
      if (prm.woodbury)  // 32 threads per block: more registers per thread,
                         // and the few columns spread over every SM
        Launch::template columns<20, 32>(
            iter, [=] DISPATCH_MACRO(char* const* p) {
              double dt = dt_device ? *dt_device : host_dt;
              vic_solve_column<S, T, N, 2>(p, L, dt, dir);
            });
      else
        Launch::template columns<14, 128>(
            iter, [=] DISPATCH_MACRO(char* const* p) {
              double dt = dt_device ? *dt_device : host_dt;
              vic_solve_column<S, T, N, 0>(p, L, dt, dir);
            });
      break;
    case VicStage::redistribute:
      Launch::template redistribute<14>(
          iter, L.nlayer,
          [=] DISPATCH_MACRO(char* const* p) {
            vic_redistribute_column<S, T, N>(p, L, dir);
          },
          [=] DISPATCH_MACRO(char* const* p, int i) {
            vic_redistribute_one<S, T, N>(p, L, i, dir);
          });
      break;
  }
}

//! the one VIC kernel definition; CpuColumns and CudaColumns instantiate it
template <class Launch>
void vic_stage(at::TensorIterator& iter, VicParams const& prm) {
  TORCH_CHECK(prm.n == 3 || prm.n == 5, "VIC blocks are 3x3 or 5x5");
  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "vic_stage", [&] {
    VicLayout L;
    L.nlayer = at::native::ensure_nonempty_size(iter.output(), 3);
    L.ny = at::native::ensure_nonempty_size(iter.output(), 0) - ICY;
    L.stride1 = at::native::ensure_nonempty_stride(iter.output(), 0);
    L.stride2 = at::native::ensure_nonempty_stride(iter.output(), 3);
    L.lstride = prm.lstride;
    TORCH_CHECK(Launch::kLayers || L.lstride == 1,
                "VIC blocks on a CPU are contiguous per column");
    if (prm.n == 3)
      vic_stage_run<Launch, scalar_t, 3>(iter, L, prm);
    else
      vic_stage_run<Launch, scalar_t, 5>(iter, L, prm);
  });
}

}  // namespace snap
