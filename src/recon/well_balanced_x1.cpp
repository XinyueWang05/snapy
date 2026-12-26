// torch
#include <torch/csrc/autograd/functions/utils.h>

// snap
#include <snap/snap.h>

#include <snap/coord/coordinate.hpp>
#include <snap/hydro/flux_register.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/hydro/sweep.hpp>
#include <snap/hydro/x1_mass_covariance.hpp>
#include <snap/mesh/precision_policy.hpp>

#include "conversion.hpp"
#include "recon_dispatch.hpp"
#include "reconstruct.hpp"
#include "x1_reference.hpp"

namespace snap {

torch::Tensor WellBalancedX1::forward(torch::Tensor wx1,
                                      ReferenceFaces const& ref,
                                      ReconstructImpl& recon,
                                      RegisterMonitor& monitor) const {
  constexpr int DIM1 = 3;
  bool split = pressure0.defined();
  auto const& psf_lo = ref.psf_lo;
  auto const& pref = ref.pref;
  auto const& dsf = ref.dsf_lr;
  auto const& dref = ref.dref;
  auto fill4 = [&](torch::Tensor a, int c, bool pos, torch::Tensor r) {
    if (wall4[0] || wall4[1])  // key 2 and wall-less blocks never enter
      conv4->fill_walls(a, c, pos, r, {}, conv4_trips);
  };

  // The ordinary FP32 reconstruction owns a narrow working state. Form the
  // two cancellation-sensitive differences before narrowing either row.
  bool narrow_input = split && policy->fp32() && !covariance && !wall4[0] &&
                      !wall4[1] && wx1.scalar_type() == torch::kFloat64;
  auto density = narrow_input ? wx1[IDN] : wx1[IDN].clone();
  torch::Tensor pressure;
  if (narrow_input) {
    wx1 = wx1.to(torch::kFloat32);
    wx1[IPR].copy_(
        ((pressure0 - ref.cell0) + (pressure_delta - ref.cell_delta)) -
        ref.gauge);
    wx1[IDN].copy_(density - dref);
  } else {
    pressure = wx1[IPR].clone();
    if (split)
      wx1[IPR].copy_((pressure0 - ref.cell0) +
                     (pressure_delta - ref.cell_delta));
    else
      wx1[IPR] -= pref;
    if (split && policy->fp32()) wx1[IPR] -= ref.gauge;
    wx1[IDN] -= dref;
  }

  // Even-parity ghost perturbations at the walls: p'(is-m) =
  // p'(is+m-1), rho' likewise. Only apply this at physical x1 walls.
  int ng = coord->options->nghost();
  int is = coord->il();
  int iu = coord->iu();
  for (int c : {(int)IPR, (int)IDN}) {
    if (mirror[0]) {
      wx1[c].narrow(-1, is - ng, ng).copy_(wx1[c].narrow(-1, is, ng).flip(-1));
    }

    if (mirror[1]) {
      wx1[c]
          .narrow(-1, iu + 1, ng)
          .copy_(wx1[c].narrow(-1, iu + 1 - ng, ng).flip(-1));
    }
    // key 4 rho', p' parity ghosts (wall4_rows); runs only with gravity
    fill4(wx1[c], c == IDN ? 2 : 3, true, c == IDN ? dref : pref);
  }

  torch::Tensor velocity;
  if (covariance) {
    velocity = wx1[IVX].clone();
    auto x1v = coord->x1v.to(wx1.device(), wx1.scalar_type());
    auto dx1f = coord->dx1f.to(wx1.device(), wx1.scalar_type());
    bool stretched = coord->options->stretched_x1();
    auto rho_1 = x1_cov_d1_centred(density, x1v, stretched);
    // next to a reflecting wall the even ghost density is not the
    // stratified column: one-sided second order in the first/last cell
    if (mirror[0])
      rho_1.select(-1, is).copy_(
          x1_cov_one_sided(density, x1v, is, 1, stretched));
    if (mirror[1])
      rho_1.select(-1, iu).copy_(
          x1_cov_one_sided(density, x1v, iu, -1, stretched));
    auto w_1 = x1_cov_d1_centred(velocity, x1v, stretched);
    auto dw = dx1f * dx1f / 12. * rho_1 * w_1 / density;
    // key 4: converted cells already hold volume means; only W(u) cells take it
    if (conv4) dw.mul_(conv4->fallback());
    wx1[IVX] -= dw;
    // ghosts at reflecting walls: odd mirror of the corrected interior
    if (mirror[0])
      wx1[IVX]
          .narrow(-1, is - ng, ng)
          .copy_(-wx1[IVX].narrow(-1, is, ng).flip(-1));
    if (mirror[1])
      wx1[IVX]
          .narrow(-1, iu + 1, ng)
          .copy_(-wx1[IVX].narrow(-1, iu + 1 - ng, ng).flip(-1));
  }
  if (wall4[0] || wall4[1]) {
    if (!velocity.defined()) velocity = wx1[IVX].clone();
    fill4(wx1[IVX], 1, false, {});
  }

  // floor=false: reconstruction-stage floors would clamp legitimately
  // negative perturbations.
  auto wtmp = recon.forward(
      policy->fp32() ? policy->cast(Quantity::kFlux, wx1) : wx1, DIM1,
      /*floor=*/false);
  if (!recon.floored.empty()) {  // the faces' totals: the reference put back
    auto& face = recon.floored_density;
    int64_t lo = recon.pinterp1->stencils() / 2 + 1;  // il of the forward
    face =
        face + torch::stack({dsf[ILT], dsf[IRT]}).narrow(-1, lo, face.size(-1));
  }
  post_face_floors(recon, monitor, DIM1, density, {});

  if (!narrow_input) {
    wx1[IPR].copy_(pressure);
    wx1[IDN].copy_(density);
  }
  if (velocity.defined()) wx1[IVX].copy_(velocity);
  // Restore full face pressure/density; floor any nonlinear-WENO overshoot
  // that would go non-positive (the references are tiny near the top) back
  // to the reference. At rest the perturbation is ~0 so the floor never
  // fires and well-balancing is preserved.
  if (split && policy->fp32() && wtmp.is_cuda() &&
      wtmp.scalar_type() == torch::kFloat32 &&
      density.scalar_type() == torch::kFloat64 &&
      psf_lo.scalar_type() == torch::kFloat64 &&
      dsf.scalar_type() == torch::kFloat64 &&
      ref.face_delta.scalar_type() == torch::kFloat64 &&
      ref.gauge.scalar_type() == torch::kFloat64 && !wall4[0] && !wall4[1] &&
      !torch::autograd::compute_requires_grad(wtmp, density, psf_lo,
                                              ref.face_delta, ref.gauge, dsf)) {
    // Retain the FP64 reference and floor comparison. Round each final value
    // into its FP32 face row while writing both masks for the register.
    auto masks =
        torch::empty({2, 2, density.size(0), density.size(1), density.size(2)},
                     wtmp.options().dtype(torch::kBool));
    auto n = density.size(-1);
    auto below = torch::cat(
        {density.narrow(-1, 0, 1), density.narrow(-1, 0, n - 1)}, -1);
    for (int s : {ILT, IRT}) {
      auto iter = at::TensorIteratorConfig()
                      .resize_outputs(false)
                      .check_all_same_dtype(false)
                      .add_owned_output(wtmp[s][IPR])
                      .add_owned_output(wtmp[s][IDN])
                      .add_owned_output(masks[0][s])
                      .add_owned_output(masks[1][s])
                      .add_input(psf_lo)
                      .add_input(ref.face_delta)
                      .add_input(ref.gauge)
                      .add_owned_input(dsf[s])
                      .add_input(s == ILT ? below : density)
                      .build();
      at::native::call_restore_split_face(wtmp.device().type(), iter);
    }
    auto counted = masks.narrow(-1, is, iu + 2 - is);
    // Each counter covers both sides of a face and the same active x1 range.
    if (recon.phydro->options->face_event_counts()) {
      monitor.count("face_floor.p", counted[0]);
      monitor.count("face_floor.rho", counted[1]);
    }
    return wtmp;
  }
  auto pl = wtmp[ILT][IPR] + psf_lo;
  auto pr = wtmp[IRT][IPR] + psf_lo;
  if (split && policy->fp32()) {
    pl += ref.gauge;
    pr += ref.gauge;
  }
  // FaceFloor: the WB fallbacks below count as floors, faces is..iu+1; the
  // positivity mask is computed once and shared with the fallback (V3 S4)
  auto fallback = [&](torch::Tensor const& ok) {
    return ok.narrow(-1, is, iu + 2 - is).logical_not();
  };
  auto okl = pl > 0., okr = pr > 0.;
  bool counts = recon.phydro->options->face_event_counts();
  if (counts) {
    monitor.count("face_floor.p", fallback(okl));
    monitor.count("face_floor.p", fallback(okr));
    auto cells = split ? pressure0 + pressure_delta : pressure;
    for (int s : {ILT, IRT}) {
      auto const& p = s == ILT ? pl : pr;
      auto faces = [&](torch::Tensor const& x) {
        return x.narrow(-1, is, iu + 2 - is);
      };
      record_face_sizes(*recon.phydro, EfStatus::kFloorFacePressure, DIM1, is,
                        fallback(s == ILT ? okl : okr),
                        faces((psf_lo - p).abs()), cells, density, faces(p),
                        faces(wtmp[s][IDN] + dsf[s]), s);
    }
  }
  if (split) {
    wtmp[ILT][IPR].copy_(torch::where(
        okl, wtmp[ILT][IPR] + ref.face_delta,
        policy->fp32() ? ref.face_delta - ref.gauge : ref.face_delta));
    wtmp[IRT][IPR].copy_(torch::where(
        okr, wtmp[IRT][IPR] + ref.face_delta,
        policy->fp32() ? ref.face_delta - ref.gauge : ref.face_delta));
  } else {
    wtmp[ILT][IPR].copy_(torch::where(okl, pl, psf_lo));
    wtmp[IRT][IPR].copy_(torch::where(okr, pr, psf_lo));
  }

  auto dl = wtmp[ILT][IDN] + dsf[ILT];
  auto dr = wtmp[IRT][IDN] + dsf[IRT];
  auto dkl = dl > 0., dkr = dr > 0.;
  if (counts) {
    monitor.count("face_floor.rho", fallback(dkl));
    monitor.count("face_floor.rho", fallback(dkr));
  }
  // positivity fallback: the adjacent cell's density, shifted with edge
  // replication, not torch::roll (lane-c-notes.md)
  auto n1 = density.size(-1);
  auto rho_below =
      torch::cat({density.narrow(-1, 0, 1), density.narrow(-1, 0, n1 - 1)}, -1);
  if (counts)
    for (int s : {ILT, IRT}) {
      auto const& r = s == ILT ? dl : dr;
      auto own = r.narrow(-1, is, iu + 2 - is);
      auto put = (s == ILT ? rho_below : density).narrow(-1, is, iu + 2 - is);
      record_face_sizes(*recon.phydro, EfStatus::kFloorFaceDensity, DIM1, is,
                        fallback(s == ILT ? dkl : dkr), (put - own).abs(),
                        density, density, own, own, s);
    }
  wtmp[ILT][IDN].copy_(torch::where(dkl, dl, rho_below));
  wtmp[IRT][IDN].copy_(torch::where(dkr, dr, density));
  // consistent-temperature closure on the restored faces: FP64 state only
  // (the narrowed FP32 input keeps no full cell state to take T from) and
  // not on the split path, whose face pressure row is the perturbation
  // about pressure_base1, not the total the closure's EOS call needs
  if (recon.options->consistent_temperature() && !narrow_input && !split)
    recon.consistent_faces(wx1, DIM1, wtmp);
  // key 4, after the floors: the wall face mirrors its owned side, v* = 0
  for (int s : {0, 1}) {
    if (!wall4[s]) continue;
    int i = s ? iu + 1 : is, o = s ? ILT : IRT;
    wtmp[1 - o].select(-1, i).copy_(wtmp[o].select(-1, i));
    wtmp[1 - o][IVX].select(-1, i).neg_();
  }
  return wtmp;
}

}  // namespace snap
