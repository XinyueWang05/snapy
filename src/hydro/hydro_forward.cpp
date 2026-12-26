// C/C++
#include <algorithm>
#include <chrono>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <typeinfo>

// torch
#include <torch/csrc/autograd/functions/utils.h>

// snap
#include <snap/snap.h>

#include <snap/coord/gnomonic_equiangle.hpp>
#include <snap/coord/x1_centroid.hpp>
#include <snap/eb/geometry.hpp>
#include <snap/eb/gravity.hpp>
#include <snap/eb/sphere_transport.hpp>
#include <snap/eos/ideal_moist.hpp>
#include <snap/eos/species_sum.hpp>
#include <snap/layout/exchange.hpp>
#include <snap/layout/seam_register.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/recon/conversion.hpp>
#include <snap/utils/log.hpp>

#include "flux_positivity.hpp"
#include "gravity_work.hpp"
#include "gravity_work_radial.hpp"
#include "hydro.hpp"
#include "hydro_dispatch.hpp"
#include "sweep.hpp"
#include "x1_mass_covariance.hpp"

namespace snap {

// #289: the x1 derivative of the pressure for the cells with both x1
// neighbours, centred, but one-sided at the first and last interior cell so
// that no x1 ghost row is read. The pressure part of the centroid term and the
// geometric source must use the SAME difference for the rest balance to stay
// exact, and x2/x3 face states in the x1 ghost rows are not reliable next to a
// cubed-sphere panel edge.
static torch::Tensor d1_pressure(torch::Tensor const& p,
                                 torch::Tensor const& x1v, int is, int ie) {
  int n1 = p.size(-1);
  auto dx1 = x1v.narrow(0, 2, n1 - 2) - x1v.narrow(0, 0, n1 - 2);
  auto d = (p.narrow(-1, 2, n1 - 2) - p.narrow(-1, 0, n1 - 2)) / dx1;
  d.select(-1, is - 1) =
      (p.select(-1, is + 1) - p.select(-1, is)) / (x1v[is + 1] - x1v[is]);
  d.select(-1, ie - 1) =
      (p.select(-1, ie) - p.select(-1, ie - 1)) / (x1v[ie] - x1v[ie - 1]);
  return d;
}

// #289 x1 face-centroid shift, as `like`; undefined where identically zero
static torch::Tensor centroid_shift_x1(CoordinateImpl const& coord,
                                       torch::Tensor const& like) {
  if (coord.face_centroid_shift_zero()) return torch::Tensor();
  return coord.face_centroid_shift_x1()
      .to(like.device(), like.scalar_type())
      .unsqueeze(0)
      .unsqueeze(1);
}

torch::Tensor HydroImpl::_flux_covariance(
    torch::Tensor const& wl, torch::Tensor const& wr, int dim,
    torch::Tensor const& mean_pressure,
    torch::Tensor const& density_scale) const {
  // #289: the finite-volume flux through an x2/x3 face is the FACE AVERAGE of
  // the point flux, but the solver evaluates the flux FROM the cell values.
  // Expanding about the face's AREA centroid, with r_v the centroid of the
  // CELL measure and r_c that of the FACE measure, the enthalpy flux is left
  // short by TWO terms of the same order:
  //
  //   dF = sigma1^2 rho h_1 (u_n)_1 - (r_v - r_c) d_1( rho h u_n ) ,
  //
  // the first a covariance, the second a centroid offset that vanishes
  // identically in Cartesian and is of relative size ~L/r on a curved grid.
  //
  // where sigma1^2 is the x1 second central moment of the face's own area
  // measure (dx1^2/12 in cartesian, face_moment2_x1() in general) and u_n is
  // the face-normal velocity, and h = (W->I + p)/rho is the solver's own
  // specific enthalpy (every species' energy offset included). Differencing h
  // is exact for any p = rho Pi(e, y), and offset-invariant together with the
  // tracer rows below; for a dry ideal gas with zero offset it equals the
  // earlier gamma/(gamma-1) p [ln(p/rho)]_1 form.
  //
  // The covariance along the OTHER in-face coordinate is dropped: only x1
  // carries an O(1) background gradient, so the horizontal one is quadratic in
  // the perturbation.
  //
  // dF is zero at rest by construction: every term below carries a factor of
  // the face-normal velocity or its x1 difference, both exactly zero there, so
  // a balanced state keeps its exact zero tendency bitwise. The COVARIANCE
  // term is also zero for an isothermal state; the CENTROID term is not, so
  // that second exact zero holds in Cartesian only. dF is added to the FACE
  // FLUX, so both terms telescope in the x2/x3 sums exactly like the flux they
  // correct.
  auto pcoord = pmb->pcoord;
  int n1 = wl.size(-1);
  // a centred x1 difference needs both neighbours; nghost >= 1 gives them to
  // every interior cell of a resolved x1 axis, and an unresolved one has no
  // vertical gradient to correct for
  if (n1 < 3) return torch::Tensor();
  // shallow water carries no internal energy row to correct
  if (peos->options->type() == "shallow-water") return torch::Tensor();

  auto wbar = 0.5 * (wl + wr);
  auto p = wbar[IPR];
  // HLLC takes pressure residuals. The face enthalpy takes total pressure.
  if (mean_pressure.defined()) p.copy_(mean_pressure);
  // rho h: the solver's own enthalpy density, W->I (with every species'
  // energy offset) plus p
  auto enth = peos->compute("W->I", {wbar}) + p;

  // the face-normal velocity in the face-local orthonormal frame -- the
  // component the energy flux actually carries. Projected on our own copy:
  // whether the Riemann solver projects its inputs in place is the solver's
  // business (plume_roe does not), so do not read that side effect.
  if (dim == 2) {
    pcoord->prim2local2_(wbar);
  } else {
    pcoord->prim2local3_(wbar);
  }
  auto un = wbar[dim == 2 ? IVY : IVZ];

  // the FP64 master unless the state is FP32 perturbation storage: the fused
  // kernel below reads FP64 x1v, and key off the rounding stays as it was
  auto x1v = pmb->policy.fp32_perturbation() ? pcoord->x1v_as(p) : pcoord->x1v;
  // face_moment2_x1() is grid-only; cache it per block, keyed on the x1f
  // tensor it is built from, the device and the dtype (grid lifetime contract,
  // CoordinateImpl::build_grid_constants: x1f is not written in place)
  auto const& x1f_ = pcoord->x1f;
  if (!(_s2.x1f.defined() && _s2.x1f.is_same(x1f_) && _s2.val.defined() &&
        _s2.val.device() == p.device() &&
        _s2.val.scalar_type() == p.scalar_type())) {
    _s2.val = pcoord->face_moment2_x1()
                  .to(p.device(), p.scalar_type())
                  .unsqueeze(0)
                  .unsqueeze(1);
    _s2.x1f = x1f_;
  }
  auto s2 = _s2.val;
  // Second O(dx1^2) term, nonzero on curved grids only: a cell stores the
  // average over the CELL measure, whose x1 centroid is r_v, while the flux
  // needs the average over the FACE measure, whose centroid is r_c. The
  // offset r_v - r_c costs (r_v - r_c) d_1(enthalpy flux). It is identically
  // zero in Cartesian and is NOT small on a curved grid -- its ratio to the
  // covariance term is ~L/r with L the local gradient scale. See
  // docs/derivations/289-covariance-x3-curved.md.
  // Cartesian (face_centroid_shift_zero): the shift is identically zero, so
  // every centroid part below is an exact zero and is not computed
  if (wbar.is_cuda() && wbar.size(0) == ICY &&
      wbar.scalar_type() == torch::kFloat32 && mean_pressure.defined() &&
      mean_pressure.scalar_type() == torch::kFloat64 &&
      x1v.scalar_type() == torch::kFloat64 && x1v.device() == wbar.device() &&
      !pcoord->face_centroid_shift_zero() &&
      enth.scalar_type() == torch::kFloat32 && wbar.is_contiguous() &&
      enth.sizes() == p.sizes() && mean_pressure.sizes() == p.sizes() &&
      enth.is_contiguous() && mean_pressure.is_contiguous() &&
      x1v.is_contiguous() && s2.is_contiguous() &&
      !torch::autograd::compute_requires_grad(wbar, enth, mean_pressure, x1v,
                                              s2, x1f_)) {
    auto shift = centroid_shift_x1(*pcoord, mean_pressure).contiguous();
    auto out = torch::empty_like(wbar);
    at::native::call_dry_covariance(
        wbar.device().type(), wbar, enth, mean_pressure, x1v, s2, shift, out,
        dim == 2 ? IVY : IVZ, pcoord->il(), pcoord->iu());
    if (dim == 2)
      pcoord->flux2global2_(out);
    else
      pcoord->flux2global3_(out);
    return out;
  }
  auto ds = centroid_shift_x1(*pcoord, p);
  bool centroid = ds.defined();
  TORCH_CHECK(!density_scale.defined() || !centroid,
              "the normalized face-flux covariance is Cartesian only");
  auto rho = wbar[IDN];
  auto dx1 =
      (x1v.narrow(0, 2, n1 - 2) - x1v.narrow(0, 0, n1 - 2)).to(p.options());

  // ---- every row (#289 all-rows, see the derivation, section 4B) -----------
  // Cell values are DENSITY-WEIGHTED: q = (rho q)/rho, u = m/rho
  // (ideal_moist_impl.h:40,44), so the face-average gap of a flux rho u_n q is
  // sigma1^2 rho (u_n)_1 q_1 and no pair contains rho'; the total mass flux m_n
  // is linear in the stored state and has no covariance at all. Every row also
  // keeps its centroid part -delta d_1(F). The covariance parts:
  //   - total mass: 0;
  //   - tracer n: sigma1^2 rho D1[u_n] D1[q_n];
  //   - dry mass: minus the sum of the tracer parts;
  //   - energy: sigma1^2 rho D1[h] D1[u_n], h = (W->I + p)/rho (no KE);
  //   - momentum: none; the centroid part is taken in the face-local frame,
  //     and its pressure part p* = p - delta d_1 p is mirrored in the
  //     geometric source (forward(), step 5), so rest stays exact.
  // The velocity-squared parts of the momentum and energy gaps are the scheme's
  // ordinary second-order truncation and are left out, as is the pressure's J
  // (Hessian of p/rho along the gradient; ~1e-3 of the energy term).
  int ny = wl.size(0) - ICY;  // species rows, dry mass fraction is 1 - sum
  auto cell = [&](torch::Tensor const& q) { return q.narrow(-1, 1, n1 - 2); };
  auto d1 = [&](torch::Tensor const& q) {
    return (q.narrow(-1, 2, n1 - 2) - q.narrow(-1, 0, n1 - 2)) / dx1;
  };
  // sigma1^2 rho a_1 b_1 : the covariance of a density-weighted product;
  // sigma1^2 rho and D1[u_n] are shared by every row, so formed once
  // #405, embedded gravity: wl/wr are normalized by the isothermal
  // reference, the state the embedded reconstruction works on. h, u_n and the
  // mass fractions are ratios, unchanged by the normalization, so they are
  // differenced as normalized; only the density weight takes the face's
  // restoring factor. An isothermal state then keeps D1[h] = 0 as it does
  // without gravity, and rest keeps D1[u_n] = 0.
  auto s2rho = cell(s2) * cell(density_scale.defined()
                                   ? rho * density_scale.to(rho.options())
                                   : rho);
  auto dun = d1(un);
  // -delta d_1(F) : the centroid part, the same rule for every row
  auto ctr = [&](torch::Tensor const& f) { return -cell(ds) * d1(f); };

  auto h = enth / rho;
  auto ys = wbar.narrow(0, ICY, ny);

  // Cartesian: only the IPR row and, with species, the ICY.. and IDN rows are
  // nonzero, and only on the x1-interior cells; write just those, stacked as
  // (IPR, ICY.., IDN), for forward()'s add_cov (no zero-filled full flux)
  if (!centroid) {
    auto rows = torch::empty(
        {ny > 0 ? ny + 2 : 1, rho.size(0), rho.size(1), n1 - 2}, rho.options());
    auto ce = rows[0];
    torch::mul_out(ce, s2rho * d1(h), dun);
    if (ny > 0) {
      // tracer rows, all species at once, each with its own q
      auto cy = rows.narrow(0, 1, ny);
      torch::mul_out(cy, s2rho * dun, d1(ys));
      // the dry row carries minus the sum of the tracer rows
      auto dry = rows[ny + 1];
      torch::neg_out(dry, cy[0]);
      for (int n = 1; n < ny; ++n) torch::sub_out(dry, dry, cy[n]);
    }
    return rows;
  }

  auto dflx = torch::zeros_like(wl);
  // energy row
  dflx[IPR].narrow(-1, 1, n1 - 2) = s2rho * d1(h) * dun + ctr(enth * un);
  // tracer rows, all species at once; the dry row carries minus their sum
  auto mflx = rho * un;
  // dry mass fraction: LMARS carries FLX(IDN) = ubar * rho * rd (dry: 1)
  auto rd = ny > 0 ? torch::ones_like(rho) : torch::Tensor();
  for (int n = 0; n < ny; ++n) rd = rd - wbar[ICY + n];
  auto dry = ctr(ny > 0 ? mflx * rd : mflx);
  if (ny > 0) {
    auto cy = s2rho * dun * d1(ys);
    dflx.narrow(0, ICY, ny).narrow(-1, 1, n1 - 2) = cy + ctr(mflx * ys);
    for (int n = 0; n < ny; ++n) dry = dry - cy[n];
  }
  dflx[IDN].narrow(-1, 1, n1 - 2) = dry;

  // the momentum rows are centroid parts only: momentum rows in the
  // face-local frame, then to the solver's global frame like the Riemann flux
  // (lmars.cpp): normal rho u_n^2 + p, tangential rho u_n u_t
  int ivn = dim == 2 ? IVY : IVZ;
  auto momentum = dflx.narrow(0, IVX, 3).narrow(-1, 1, n1 - 2);
  auto slope = d1(mflx * wbar.narrow(0, IVX, 3));
  auto shift = -cell(ds);
  if (torch::autograd::compute_requires_grad(momentum, slope, shift))
    momentum.copy_(shift * slope);
  else
    torch::mul_out(momentum, shift, slope);
  // the pressure part: p* - p = -delta d_1 p, with the difference step 5 of
  // forward() also uses for the geometric source
  auto const& pressure = mean_pressure.defined() ? mean_pressure : p;
  auto pressure_shift =
      mean_pressure.defined() ? centroid_shift_x1(*pcoord, pressure) : ds;
  dflx[ivn].narrow(-1, 1, n1 - 2) -=
      cell(pressure_shift) *
      d1_pressure(pressure, x1v, pcoord->il(), pcoord->iu());
  if (dim == 2) {
    pcoord->flux2global2_(dflx);
  } else {
    pcoord->flux2global3_(dflx);
  }
  return dflx;
}

torch::Tensor HydroImpl::scalar_flux_covariance(torch::Tensor const& rl,
                                                torch::Tensor const& rr,
                                                int dim) const {
  // A passive scalar s = rho_dry r is a tracer like the hydro species: its
  // x2/x3 face flux needs the tracer row of _flux_covariance,
  // sigma1^2 rho D1[u_n] D1[q] - delta d_1(rho u_n q), with q = s/rho its mass
  // fraction of the total density. On each side of the face q = r rd, rd the
  // dry fraction of the hydro state on that side, and the face value is their
  // mean, as wbar is for a species. Every other factor is the hydro's own,
  // from the same face states and in the same order, so a scalar and the same
  // tracer carried as a species get the same row.
  int k = dim == 2 ? 0 : 1;
  if (!_cov_wl[k].defined()) return torch::Tensor();
  auto const& wl = _cov_wl[k];
  auto const& wr = _cov_wr[k];
  auto pcoord = pmb->pcoord;
  int n1 = wl.size(-1);
  int ny = wl.size(0) - ICY;
  auto dry_fraction = [&](torch::Tensor const& w) {
    return species_complement(w[IDN], w.narrow(0, ICY, ny));
  };
  // past an x1 seam wl/wr hold the neighbour's rows (x1_seam_rows in
  // forward()); the scalar's own face states take the same rows
  // both sides travel in one x1 message (S's merge M5)
  auto sl = rl, sr = rr;
  Exchange ex(pmb);
  auto [below, above] = ex.x1_neighbors();
  if (below >= 0 || above >= 0) {
    sl = rl.clone();
    sr = rr.clone();
    ex.x1_rows({sl, sr}, 1, false, kTagScalarCov + 4 * k);
  }
  auto q = 0.5 * (sl * dry_fraction(wl) + sr * dry_fraction(wr));

  // the face-normal velocity and the geometry, as in _flux_covariance
  auto wbar = 0.5 * (wl + wr);
  if (dim == 2) {
    pcoord->prim2local2_(wbar);
  } else {
    pcoord->prim2local3_(wbar);
  }
  auto un = wbar[dim == 2 ? IVY : IVZ];
  auto x1v = pmb->policy.fp32_perturbation() ? pcoord->x1v_as(un) : pcoord->x1v;
  auto s2 = pcoord->face_moment2_x1_as(un).unsqueeze(0).unsqueeze(1);
  auto ds = centroid_shift_x1(*pcoord, un);
  bool centroid = ds.defined();
  auto rho = wbar[IDN];
  auto dx1 =
      (x1v.narrow(0, 2, n1 - 2) - x1v.narrow(0, 0, n1 - 2)).to(un.options());
  auto cell = [&](torch::Tensor const& a) { return a.narrow(-1, 1, n1 - 2); };
  auto d1 = [&](torch::Tensor const& a) {
    return (a.narrow(-1, 2, n1 - 2) - a.narrow(-1, 0, n1 - 2)) / dx1;
  };
  auto cov = [&](torch::Tensor const& a, torch::Tensor const& b) {
    return cell(s2) * cell(rho) * d1(a) * d1(b);
  };
  auto ctr = [&](torch::Tensor const& f) { return -cell(ds) * d1(f); };

  auto dflx = torch::zeros_like(q);
  auto c = cov(un, q);
  dflx.narrow(-1, 1, n1 - 2) = centroid ? c + ctr(rho * un * q) : c;
  if (_cov_regular[k].defined()) dflx = torch::where(_cov_regular[k], dflx, 0.);
  return dflx;
}

torch::Tensor HydroImpl::forward(StepDt dt, torch::Tensor u,
                                 Variables const& other) {
  TORCH_CHECK(
      !options->acoustic_filter() || !pmb->pscalar || !pmb->pscalar->nvar(),
      "acoustic-filter with passive tracers requires MeshBlock::forward "
      "or Mesh::forward to advance dry air and tracers together");
  return forward_into(dt, u, other, {});
}

torch::Tensor HydroImpl::forward_into(StepDt dt, torch::Tensor u,
                                      Variables const& other,
                                      torch::Tensor const& out) {
  enum { DIM1 = 3, DIM2 = 2, DIM3 = 1 };
  auto eb = pmb->eb_geometry();
  bool sphere_eb = eb && eb->panel >= 0;
  auto start = std::chrono::high_resolution_clock::now();
  // verbose: the time since the last report, then restart the clock
  auto report_time = [&](std::string const& label) {
    if (!options->verbose()) return;
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    SINFO(Hydro) << label << " time (s): " << elapsed.count() << "\n";
    start = std::chrono::high_resolution_clock::now();
  };
  _check_stretched_x1(u);

  auto playout = pmb->get_layout();
  for (int k = 0; k < 2; ++k) {
    _cov_regular[k] = _cov_wl[k] = _cov_wr[k] = _cov_dry[k] = torch::Tensor();
  }
  // S step (4), boundary.prescribed: the walls and solid faces S hands to
  // R's register; R applies them after reconcile and after the implicit step.
  // A wall whose boundary prescribes a temperature (the diffusion's wall
  // temperature, or a fixed-temperature boundary function) has no mass flux
  // but conducts: its energy row stays free
  std::array<std::vector<int>, 2> x1_wall_rows;
  for (int lu = 0; lu < 2; ++lu) {
    double wall_t =
        lu == 0 ? (pdiffusion ? pdiffusion->options->temperature_inner() : 0.)
                : (pdiffusion ? pdiffusion->options->temperature_outer() : 0.);
    auto const& names = pmb->options->bcnames();
    bool fixed = names.size() > static_cast<size_t>(lu) &&
                 names[lu] == (lu == 0 ? "fixed_temperature_inner"
                                       : "fixed_temperature_outer");
    if (wall_t > 0. || fixed) x1_wall_rows[lu] = {IPR};
  }
  supply_prescribed(freg, pmb, {IVX, IVX + 1, IVX + 2}, x1_wall_rows);

  //// ------------ (1) Calculate Primitives ------------ ////
  auto const& w = other.at("hydro_w");

  {
    // the state this stage starts from is the one the last stage left
    EfStatus::FloorRow row(*pmb->pefs, rk_stage);
    peos->forward(u, w);
  }
  // conversion-order 4: x1 ghosts at a reflecting wall from the owned cells
  // (wall4_rows, constraint c); a rho or p ghost whose total (ref + a) is
  // not positive keeps the mirror and counts as a conversion trip
  int i0 = pmb->pcoord->il(), i1 = pmb->pcoord->iu();
  bool wall4[2];
  for (int f : {0, 1}) {
    wall4[f] = options->conversion_order() == 4 && u.size(DIM1) > 1 &&
               is_x1_wall(f) && is_reflecting(pmb->options->bfuncs()[f]);
    if (wall4[f] && i1 - i0 < 3)
      TORCH_WARN_ONCE("fewer than 4 x1 cells: wall ghosts stay mirrored");
    wall4[f] = wall4[f] && i1 - i0 >= 3;
  }
  bool split_flux = options->perturbation_flux() || options->perturbation();
  IdealMoistPerturbations perturb;
  torch::Tensor raw_primitive;
  if (split_flux) {
    TORCH_CHECK(!eb, "perturbation-flux does not support immersed solids");
    TORCH_CHECK(
        w.scalar_type() == torch::kFloat64 || options->perturbation(),
        "perturbation-flux currently requires FP64 compute (M4 enables FP32)");
    if (auto* moist = dynamic_cast<IdealMoistImpl*>(peos.get())) {
      perturb = moist->perturbations(u, /*defer_check=*/true);
    } else {  // ideal gas (Cartesian): rho' and p' = (gamma - 1)(E' - K)
      auto r = u_ref_like(u);
      double gm1 = options->eos()->gammad() - 1.;
      auto ke = 0.5 * u.narrow(0, IVX, 3).square().sum(0) / (r[0] + u[IDN]);
      perturb = {r[0], gm1 * r[1], u[IDN], gm1 * (u[IPR] - ke)};
    }
    if (options->conversion_order() == 4) raw_primitive = w.clone();
  }
  // x1 point values u - L u, the primitives there, and back to cell averages:
  // w = W(u - L u) + L W(u), fourth order where W(u) is second (Conversion)
  if (options->conversion_order() == 4 && u.size(DIM1) > 1) {
    auto const& mo = pmb->options;
    int ng = pmb->pcoord->options->nghost();
    auto const& x1f = pmb->pcoord->x1f;  // rebuilt on a new or rewritten grid
    if (!conv4_ || conv4_->key != X1RowsKey(x1f, w.options()) ||
        conv4_->wall(0) != wall4[0] || conv4_->wall(1) != wall4[1])
      conv4_ = std::make_shared<Conversion>(x1f, i0, i1, ng, wall4, u.size(0),
                                            w.options());
    // Conversion acts on total cell averages, including the static background.
    // Differencing only stored anomalies omits the background curvature.
    // Trips count cells per stage, ghosts included
    conv4_->forward(has_reference() ? total_u(u) : u, w, *peos,
                    peos->options->limiter(),
                    pmb->pefs->slot(EfStatus::kConvTrips));
    // every ghost from the converted owned cells: the block's exchange, the
    // x1 rows again across all x2/x3 columns (the corners past a seam), then
    // the boundary conditions on every ghost layer (outflow from the saved
    // background, as the block's own outflow)
    Variables gv{{"hydro_w", w}};
    pmb->exchange(gv, SyncOptions().interpolate(true).type(kPrimitive));
    Exchange(pmb).x1_rows({w}, ng, false, kTagPrimGhosts);
    BoundaryFuncOptions bop;
    bop.nghost(ng);
    bop.type(kPrimitive);
    if (other.count("boundary_reference_w")) {
      bop.reference = other.at("boundary_reference_w");
      bop.eos = peos.get();
      bop.coord = pmb->pcoord.get();
    }
    for (int f = 0; f < mo->bfuncs().size(); ++f)
      if (mo->bfuncs()[f] &&
          (bop.reference.defined() || !is_outflow(mo->bfuncs()[f])))
        mo->bfuncs()[f](w, 3 - f / 2, bop);
  }
  report_time("EOS");

  if (split_flux && raw_primitive.defined()) {
    // Conversion and its admissibility/ghost decisions remain FP64. Apply its
    // finite correction to the algebraic EOS increment, not to rounded totals.
    perturb.pressure_delta =
        perturb.pressure_delta + (w[IPR] - raw_primitive[IPR]);
    perturb.density_delta =
        perturb.density_delta + (w[IDN] - raw_primitive[IDN]);
  }

  const auto* eg = eb && pgrav && options->grav()->grav1() != 0.
                       ? pmb->eb_gravity()
                       : nullptr;
  auto recon_w = eg ? eg->normalized(w, *pmb) : w;
  auto terrain = eg ? eg->terrain_velocity.get() : nullptr;
  HeightGraphVelocity::Coefficients terrain_coeff;
  if (terrain) terrain_coeff = terrain->fit(w);
  std::optional<CutCellReconstruction> cut;
  if (eb)
    cut.emplace(*eb, recon_w,
                std::max(precon1->pinterp1->stencils(),
                         precon23->pinterp1->stencils()) /
                        2 +
                    1,
                std::array<torch::Tensor, 3>{
                    pmb->pcoord->dx1f, pmb->pcoord->dx2f, pmb->pcoord->dx3f},
                sphere_eb ? pmb : nullptr, true);

  // hydrostatic pressure correction
  torch::Tensor rho_grav = torch::zeros_like(w[IDN]);
  torch::Tensor rho_grav_delta;
  torch::Tensor pressure_base1, pressure_base1_before_seam;
  // lane 5 (L5.3): the sphere keeps the x1 face pressure departure p'* in
  // its own array for the radial metric, never re-formed from totals
  bool const sphere_pert = options->perturbation() && pmb->pcoord &&
                           pmb->pcoord->options->type() == "gnomonic-equiangle";
  torch::Tensor face_dp1;
  torch::Tensor pressure_base2, pressure_base3;
  torch::Tensor background_force1;
  auto face_gradient = [&](torch::Tensor const& p, int dim) {
    auto out = torch::zeros_like(w[IDN]);
    int axis = dim - 1, n = p.size(axis) - 1;
    auto dx = dim == DIM1   ? pmb->pcoord->dx1f_as(w)
              : dim == DIM2 ? pmb->pcoord->dx2f_as(w)
                            : pmb->pcoord->dx3f_as(w);
    std::vector<int64_t> shape(3, 1);
    shape[axis] = n;
    out.narrow(axis, 0, n)
        .copy_((p.narrow(axis, 1, n) - p.narrow(axis, 0, n)) /
               dx.narrow(0, 0, n).view(shape));
    return out;
  };
  int ny = u.size(0) - ICY;
  // the settling part of the x1 species flux, for the positivity carry: the
  // species rows of sedimentation's own P1 buffer (R2)
  torch::Tensor fsed1;
  torch::Tensor net_flux_wlr1;  // integration/vic-net-flux: the x1 face states

  // FaceFloor (C.rst 3.7): the faces a floor changed go to the monitor
  auto& monitor = freg.monitor();
  // the split path's background and increments for the face sweeps
  IdealMoistPerturbations const* split = split_flux ? &perturb : nullptr;
  // Total-pressure sweeps share one narrow primitive field. The vertical
  // hydrostatic reconstruction still takes its reference from the wide state.
  auto face_w = fp32() && !split_flux ? recon_w.to(torch::kFloat32) : recon_w;
  // a disabled direction's hydro flux is zero: its total is rewritten each
  // stage too, so the sources' posts (diffusion energy) never accumulate
  bool const off[3] = {options->disable_flux_x1(), options->disable_flux_x2(),
                       options->disable_flux_x3()};
  for (int d = 1; d <= 3; ++d)
    if (off[d - 1] && freg.total(d).defined()) {
      freg.slot(d, "riemann").zero_();
      freg.post_slot(d, "riemann");
    }
  // Horizontal reconstruction reads the same stage primitives as the
  // vertical sweep. The static-column reconstruction clones its input in
  // each direction and uses separate x1 and x2/x3 reconstructors.
  torch::Tensor wtmp2, wtmp3;
  SyncOptions sync_opts;
  sync_opts.cross_panel_only(true).interpolate(false).type(kPrimitive);
  std::vector<CommWorkPtr> face_works;
  Variables send_vars2, send_vars3;
  FaceDir const dir2{DIM2, kTagFaceX2, options->disable_flux_x2()};
  FaceDir const dir3{DIM3, kTagFaceX3, options->disable_flux_x3()};

  torch::Tensor face_p2, face_p3;
  bool const panel_faces = playout->options->is_cubed_sphere();
  auto reconstruct_horizontal = [&](FaceDir const& dir, torch::Tensor& base,
                                    torch::Tensor& pressure, Variables& send) {
    auto faces =
        reconstruct_faces(*this, dir, face_w, split, base,
                          fp32() && split && panel_faces ? &pressure : nullptr);
    if (sphere_eb)
      faces =
          cut->faces(faces, dir.dim, precon23->pinterp1->stencils() / 2 + 1);
    if (panel_faces) {
      send["hydro_wl:+"] = faces[ILT];
      send["hydro_wr:-"] = faces[IRT];
      if (pressure.defined()) {
        send["pressure_l:+"] = pressure[ILT].unsqueeze(0);
        send["pressure_r:-"] = pressure[IRT].unsqueeze(0);
      }
      pmb->begin_exchange(send, sync_opts.dim(dir.dim));
    }
    return faces;
  };
  bool const exchange_dim2 = u.size(DIM2) > 1;
  bool const exchange_dim3 = u.size(DIM3) > 1;
  bool horizontal_ready = false;
  auto post_horizontal = [&]() {
    if (exchange_dim2)
      wtmp2 = reconstruct_horizontal(dir2, pressure_base2, face_p2, send_vars2);
    if (exchange_dim3)
      wtmp3 = reconstruct_horizontal(dir3, pressure_base3, face_p3, send_vars3);

    // Each pack selects its own face coordinates. The two sets of
    // directional buffer slots are disjoint, so one launch covers both,
    // including rotated seams where an x2 face meets an x3 face.
    if (panel_faces && (exchange_dim2 || exchange_dim3)) {
      int dim = exchange_dim2 && exchange_dim3 ? 0
                : exchange_dim2                ? DIM2
                                               : DIM3;
      pmb->launch_exchange(sync_opts.dim(dim), face_works);
    }
    horizontal_ready = true;
  };
  // The x1 solve has its own reconstruction and face storage. Overlap it
  // with remote panel traffic for both precisions and all state forms.
  if (panel_faces && playout->has_process_group() && u.size(DIM1) > 1)
    post_horizontal();

  //// ------------ (2) Calculate dimension 1 flux ------------ ////
  if (u.size(DIM1) > 1) {
    // Hydrostatic wall revision is a PHYSICAL-boundary operation: it copies
    // the interior side's pressure and density to the ghost side of the x1
    // wall face (_revise_x1*_lr below). On a domain decomposed in x1
    // (cubed nb1>1), a block's local il/iu at an internal seam is NOT a
    // physical boundary — the neighbor's data has already been exchanged
    // there — so applying the wall extrapolation would clobber the true
    // neighbor state. Gate each face on whether it is actually physical.
    // (Slab / single-rank: every block owns the whole x1 column, so both
    // faces are physical and behavior is unchanged — bit-identical.)
    bool grav1 = !eg && options->grav() && (options->grav()->grav1() != 0);
    bool phys_x1inner = pmb->options->is_physical_boundary(0, 0, -1);
    bool phys_x1outer = pmb->options->is_physical_boundary(0, 0, 1);

    // Well-balanced x1 reconstruction: decompose pressure and density into a
    // discretely hydrostatic reference + perturbation, reconstruct only the
    // perturbations, restore the reference at the faces. The restored faces
    // satisfy psf_lo(i) - psf_hi(i) = g*rho(i)*dx1f(i) identically, so a
    // resting stratification generates zero flux residual regardless of the
    // reconstruction. Engaged whenever gravity is on and the scheme is
    // defined: the state carries a pressure row, and the block owns the full
    // x1 column, OR it spans a vertical (nb1>1) decomposition -- in which case
    // _hydro_ref_x1 makes the reference continuous across the x1 block seams
    // with a distributed scan, so WB now engages under x1 decomposition too.
    bool wb_x1 =
        grav1 && w.size(0) > IPR && options->eos()->type() != "shallow-water";

    // SNAP_X1_CENTROID_EXACT (spherical-polar): a cell value is the r^2 dr
    // average, but the reconstruction, the hydrostatic scan and the reference
    // below are formulas for plain averages. They read the plain means instead
    // (x1_centroid.hpp, docs/derivations/x1-centroid-spherical.md); the
    // primitives themselves are not changed.
    torch::Tensor wx1 = recon_w;
    bool const plain_x1 = x1_centroid_exact_enabled() &&
                          pmb->pcoord->options->type() == "spherical-polar";
    if (plain_x1) {
      if (!x1pm_ || x1pm_->stale(w)) {
        x1pm_ = std::make_shared<X1PlainMeanStencils>(x1_plain_mean_stencils(
            pmb->pcoord->x1f, pmb->pcoord->il(), pmb->pcoord->iu(),
            phys_x1inner, phys_x1outer, w.options()));
      }
      wx1 =
          x1_plain_means(*x1pm_, w, IVX, !is_outflow(pmb->options->bfuncs()[0]),
                         !is_outflow(pmb->options->bfuncs()[1]));
      // seam ghosts: the neighbour's centred plain means, not this block's
      // off-centre ones
      Exchange(pmb).x1_rows({wx1}, pmb->pcoord->il(), false, kTagPlainMeans);
    }
    torch::Tensor wtmp;
    if (options->perturbation()) {
      // static column (CANOE-77/82): reconstruct rho', u and p' with no
      // scan; x1 ghosts at a reflecting wall continue rho' linearly and p'
      // hydrostatically (dp'/dz = g rho'): the departures of a stratified
      // state are not even about the wall
      auto wp = wx1.clone();
      wp[IDN] = perturb.density_delta, wp[IPR] = perturb.pressure_delta;
      int il = pmb->pcoord->il(), iu = pmb->pcoord->iu();
      int ng = pmb->pcoord->options->nghost();
      // centre distances dx1v[i] = x1v[i] - x1v[i-1] in the policy's dtype,
      // converted once per grid (a per-stage cast of each 0-d difference was
      // ten hidden kernels under precision float32)
      auto dz = pmb->pcoord->dx1v_as(wp);
      double g1 = options->grav()->grav1();
      for (int f : {0, 1}) {
        if (!(f ? phys_x1outer : phys_x1inner) ||
            !is_reflecting(pmb->options->bfuncs()[f]))
          continue;
        int s = f ? 1 : -1;  // toward the ghosts
        auto at = [&](int row, int i) { return wp[row].select(-1, i); };
        // rho' continues linearly from the last two cells (an even mirror
        // would force its vertical gradient to zero at the wall)
        int b0 = f ? iu : il, b1 = f ? iu - 1 : il + 1;
        for (int k = 1; k <= ng; ++k) {
          double kk = k;
          at(IDN, f ? iu + k : il - k)
              .copy_(at(IDN, b0) + kk * (at(IDN, b0) - at(IDN, b1)));
        }
        // p' follows hydrostatically from the wall cell through the ghosts,
        // dp'/dz = grav1 rho' (trapezoid)
        double gs = g1 * 0.5 * s;  // z[i] - z[h] = s dz[max(i, h)]
        for (int k = 1; k <= ng; ++k) {
          int gk = f ? iu + k : il - k, gp = f ? iu + k - 1 : il - k + 1;
          at(IPR, gk).copy_(at(IPR, gp) + gs * (at(IDN, gk) + at(IDN, gp)) *
                                              dz[std::max(gk, gp)]);
        }
      }
      wtmp = precon1->forward(wp, DIM1, /*floor=*/false);
      // face totals for c and h: rho_h at a face is the mean of its cells
      auto rc = column_cells_as(wtmp)[0];
      auto below =
          torch::cat({rc.narrow(0, 0, 1), rc.narrow(0, 0, rc.size(0) - 1)});
      wtmp.select(1, IDN) += (0.5 * (rc + below)).view({1, 1, -1});
      pressure_base1 = column_faces_as(w)
                           .narrow(0, 0, rc.size(0))
                           .view({1, 1, -1})
                           .expand_as(w[IPR])
                           .contiguous();
      background_force1 = torch::zeros_like(w[IPR]);
    } else if (wb_x1) {
      ReferenceInput input{wx1, {}};
      if (split_flux) {
        input.rho0 = perturb.density0;
        input.pressure0 = perturb.pressure0;
        input.drho = perturb.density_delta;
        input.dp = perturb.pressure_delta;
      }
      auto ref = _hydro_ref_x1(input);
      if (split_flux) {
        pressure_base1 = ref.face0;
        // The unclamped scan satisfies grad(p0)=g*rho0 analytically. Retain
        // the exceptional floor residual, rather than imposing rest balance.
        auto grad = face_gradient(pressure_base1, DIM1);
        auto floor = pressure_base1 <= std::numeric_limits<double>::min();
        auto clamped = floor | torch::roll(floor, {-1}, {-1});
        background_force1 = torch::where(
            clamped, options->grav()->grav1() * perturb.density0 - grad,
            torch::zeros_like(grad));
        if (pmb->policy.fp32()) pressure_base1 = pressure_base1 + ref.gauge;
        if (playout && playout->options->nb(1) > 1)
          pressure_base1_before_seam = pressure_base1.clone();
      }

      WellBalancedX1 wb;
      wb.coord = pmb->pcoord.get();
      wb.policy = &pmb->policy;
      for (int f : {0, 1}) {
        wb.mirror[f] = (f ? phys_x1outer : phys_x1inner) &&
                       !is_outflow(pmb->options->bfuncs()[f]);
        wb.wall4[f] = wall4[f];
      }
      wb.conv4 = conv4_.get();  // key 4: its fallback mask and wall ghosts
      if (wall4[0] || wall4[1])
        wb.conv4_trips = pmb->pefs->slot(EfStatus::kConvTrips);
      wb.covariance = x1_mass_covariance();
      if (split_flux) {
        wb.pressure0 = perturb.pressure0;
        wb.pressure_delta = perturb.pressure_delta;
      }
      wtmp = wb.forward(wx1, ref, *precon1, monitor);
    } else {
      if (pmb->policy.fp32() && split_flux) {
        wtmp = reconstruct_faces(*this, {DIM1, 0, options->disable_flux_x1()},
                                 w, split, pressure_base1);
      } else {
        auto input = wx1.is_same(w) ? face_w : wx1.to(face_w.scalar_type());
        wtmp = precon1->forward(input, DIM1);
        post_face_floors(*precon1, monitor, DIM1, input[IDN],
                         input.size(0) > IPR ? input[IPR] : torch::Tensor());
      }
      if (grav1) {
        if (phys_x1inner) _revise_x1inner_lr(wtmp[ILT], wtmp[IRT]);
        if (phys_x1outer) _revise_x1outer_lr(wtmp[ILT], wtmp[IRT]);
      }
    }

    auto wlr1 =
        cut ? cut->faces(wtmp, DIM1, precon1->pinterp1->stencils() / 2 + 1)
            : wtmp;

    if (terrain) terrain->top_face(wlr1, terrain_coeff);
    if (eg) eg->restore(wlr1, 0);

    // Compute hydrostatic pressure correction
    if (options->grav() && (options->grav()->grav1() != 0) &&
        (options->grav()->non_hydrostatic() < 1.)) {
      int is = pmb->pcoord->il();
      int ie = pmb->pcoord->iu() + 1;
      rho_grav.slice(2, is, ie) = (wlr1[ILT][IPR].slice(2, is + 1, ie + 1) -
                                   wlr1[IRT][IPR].slice(2, is, ie)) /
                                  pmb->pcoord->dx1f_as(w).slice(0, is, ie);
    }

    if (pressure_base1.defined() && options->grav() &&
        options->grav()->non_hydrostatic() < 1.) {
      rho_grav_delta = rho_grav.clone();
      rho_grav += face_gradient(pressure_base1, DIM1);
    }

    // the net-flux column solve reads the same face states
    if (picorr && picorr->options->net_flux_on()) net_flux_wlr1 = wlr1;

    // riemann solver
    if (!options->disable_flux_x1()) {
      auto face_pressure1 = options->eos()->type() == "shallow-water"
                                ? torch::Tensor()
                                : _face_pressure1;
      if (sphere_pert && face_pressure1.defined() && face_pressure1.numel())
        face_dp1 = torch::empty_like(face_pressure1);
      riemann_solve(*this, wlr1, DIM1, freg.slot(1, "riemann"), face_pressure1,
                    pressure_base1, split, torch::Tensor(),
                    energy_split() ? _ueff1 : torch::Tensor(), face_dp1);
      freg.post_slot(1, "riemann");
      report_time("Flux-x1");
    }

    // sedimentation flux (P1); skipped when x1 flux is off (_flux1 not
    // rewritten). Its settling part is read wherever step 4.C can limit
    // species: with the eos limiter, or with the covariance rows that switch
    // it on (cov2, cov3)
    if (psed && !options->disable_flux_x1() && psed->settles()) {
      auto const& sed = psed->post(freg, fp32() ? w.to(torch::kFloat32) : w);
      if ((options->eos()->limiter() || flux_covariance()) && ny > 0)
        fsed1 = sed.narrow(0, ICY, ny);
    }

    // Make internal x1 seam fluxes single-valued (row 9). The two blocks
    // sharing an internal x1 face each compute its flux from their own
    // reconstruction; when the two are not bit-identical the shared face
    // carries two values, a spurious source at the seam. S moves the
    // seam-face slab and R's register sets both sides to the mean
    // (replace(1, faces, peer, SeamRule::mean), S step (4)): averaging is
    // symmetric, so both blocks hold bit-identical values and the conserved
    // sums telescope across the seam. On every x1 seam, process or same
    // process; nothing at nb1 = 1. The companions (face pressure,
    // pressure base) are not register rows: S averages them alongside.
    if (!options->disable_flux_x1() && playout && playout->options->nb(1) > 1) {
      Exchange ex(pmb);
      auto [below, above] = ex.x1_seam_peers(/*process_only=*/false);
      if (above >= 0 || below >= 0) {
        int il = pmb->pcoord->il();
        int iu = pmb->pcoord->iu();
        // R-4's peer rows: the total's, then each kept part's
        std::vector<torch::Tensor> regrows = {_flux1};
        for (auto const& part : freg.kept_parts(1))
          regrows.push_back(freg.kept(1, part));
        int nreg = 0;
        for (auto const& t : regrows) nreg += t.size(0);
        bool has_fp = _face_pressure1.defined() && _face_pressure1.numel() > 0;

        // ONE contiguous tensor per direction: some backends restrict
        // send/recv to a single tensor. torch::cat allocates fresh storage,
        // so the payload cannot alias the flux buffers while it travels.
        auto pack = [&](int face) {
          std::vector<torch::Tensor> rows;
          for (auto const& t : regrows) rows.push_back(t.select(-1, face));
          if (has_fp)
            rows.push_back(_face_pressure1.select(-1, face).unsqueeze(0));
          if (pressure_base1.defined())
            rows.push_back(pressure_base1.select(-1, face).unsqueeze(0));
          if (face_dp1.defined())
            rows.push_back(face_dp1.select(-1, face).unsqueeze(0));
          return torch::cat(rows, 0);
        };
        torch::Tensor up_mine, dn_mine;
        if (above >= 0) up_mine = pack(iu + 1);
        if (below >= 0) dn_mine = pack(il);
        // A split column can reconstruct both horizontal face states
        // while the independent vertical flux slabs are in flight.
        std::function<void()> reconstruct;
        if (!horizontal_ready && playout->has_process_group() &&
            (exchange_dim2 || exchange_dim3))
          reconstruct = post_horizontal;
        auto [from_below, from_above] =
            ex.x1_seam_slab(dn_mine, up_mine, kTagSeamFlux, false, reconstruct);

        auto peer = torch::cat(regrows, 0);
        auto faces = torch::zeros(_flux1.sizes().slice(1),
                                  _flux1.options().dtype(torch::kBool));
        auto companions = [&](int face, torch::Tensor const& mine,
                              torch::Tensor const& theirs) {
          peer.select(-1, face).copy_(theirs.narrow(0, 0, nreg));
          faces.select(-1, face).fill_(true);
          int row = nreg;
          if (has_fp)
            _face_pressure1.select(-1, face).copy_(0.5 *
                                                   (mine[row] + theirs[row]));
          if (has_fp) ++row;
          if (pressure_base1.defined())
            pressure_base1.select(-1, face).copy_(0.5 *
                                                  (mine[row] + theirs[row]));
          if (pressure_base1.defined()) ++row;
          if (face_dp1.defined())  // the departures average on their own
            face_dp1.select(-1, face).copy_(0.5 * (mine[row] + theirs[row]));
        };
        if (above >= 0) companions(iu + 1, up_mine, from_above);
        if (below >= 0) companions(il, dn_mine, from_below);
        freg.replace(1, faces, peer, SeamRule::mean);
      }
    }
    // reconcile, then boundary.prescribed on the x1 faces (R applies S's mask)
    if (!options->disable_flux_x1()) freg.apply_prescribed(1);

    // SNAP_X1_CENTROID_EXACT: the pressure source's six-face window reaches
    // two faces past a seam; they are the neighbour's. Its readers (the
    // spherical-polar coordinate source and the one below) run only on that
    // path; embedded gravity's normalized states also make wx1 != w, but it
    // is Cartesian and reads no face pressure there (#421).
    if (plain_x1 && _face_pressure1.defined() && _face_pressure1.numel() > 0 &&
        options->eos()->type() != "shallow-water") {
      Exchange(pmb).x1_rows({_face_pressure1}, std::min(2, pmb->pcoord->il()),
                            true, kTagFacePressure);
    }

    // SNAP_X1_CENTROID_EXACT: the pressure force is the r^2-weighted
    // (A p*|)/V - (2/V) int r p~ dr (coord/spherical_polar.cpp), so the
    // hydrostatic correction is the same operator on the cell's own face
    // states; at rest (p_L = p_R = p*) the two cancel as the plain
    // differences do without the switch
    if (wx1.data_ptr() != w.data_ptr() && options->grav() &&
        options->grav()->grav1() != 0 &&
        options->grav()->non_hydrostatic() < 1. &&
        !options->disable_flux_x1() && _face_pressure1.defined() &&
        _face_pressure1.numel() > 0) {
      int is = pmb->pcoord->il();
      int ie = pmb->pcoord->iu() + 1;
      if (!x1src_ || x1src_->stale(w)) {
        auto [below, above] = x1_neighbors();
        x1src_ = std::make_shared<X1PressureSourceStencils>(
            x1_pressure_source_stencils(pmb->pcoord->x1f, is, ie - 1, below < 0,
                                        above < 0, w.options()));
      }
      if (x1src_->usable) {
        auto area1 = pmb->pcoord->face_area1_as(w);
        auto volume = pmb->pcoord->cell_volume_as(w);
        rho_grav.slice(2, is, ie) =
            (area1.slice(-1, is + 1, ie + 1) *
                 wlr1[ILT][IPR].slice(2, is + 1, ie + 1) -
             area1.slice(-1, is, ie) * wlr1[IRT][IPR].slice(2, is, ie)) /
                volume.slice(-1, is, ie) -
            x1_pressure_source(*x1src_, _face_pressure1);
      }
    }
  }

  //// ------------ (3) Complete horizontal face states ------------ ////
  if (!horizontal_ready) post_horizontal();
  if (panel_faces) {
    if (exchange_dim2) {
      pmb->finalize_exchange(send_vars2, sync_opts.dim(DIM2), face_works);
    }
    if (exchange_dim3) {
      pmb->finalize_exchange(send_vars3, sync_opts.dim(DIM3), face_works);
    }
  }

  // conserve-axial-momentum: exact: lane A reads the solver's dissipative
  // x2/x3 mass flux M - M_central; the solve writes M_central = 1/2 (F(wL) +
  // F(wR)), riemann.central, in the kernel (C5)
  bool const c2 = paam->mode() == AxialMode::exact;
  //// ------------ (4.A) Calculate dimension 2 flux ------------ ////
  // #289: whether the x2 / x3 face fluxes carry the covariance correction; the
  // geometric pressure source then takes the same shifted pressure (step 5)
  bool cov2 = false, cov3 = false;
  bool has_scalars = pmb->pscalar && pmb->pscalar->nvar() > 0;
  // #44: the x1 differences of _flux_covariance read one row past an x1 seam;
  // there a split column's face states must be the neighbour's own (its
  // interior row), so a seam cell takes the stencil of one block. Physical x1
  // walls and an unsplit column keep their rows and the same tensor.
  // the left and right face states travel in one x1 message (S's merge M4,
  // per direction)
  auto x1_seam_rows = [&](torch::Tensor const& fl, torch::Tensor const& fr,
                          int tag) {
    Exchange ex(pmb);
    auto [below, above] = ex.x1_neighbors();
    if (below < 0 && above < 0) return std::make_pair(fl, fr);
    auto gl = fl.clone(), gr = fr.clone();
    ex.x1_rows({gl, gr}, 1, false, tag);
    return std::make_pair(gl, gr);
  };
  // the covariance increment of _flux_covariance into a face flux: the whole
  // flux on a curved grid, only the nonzero rows' x1 interior in Cartesian
  bool cov_rows = pmb->pcoord->face_centroid_shift_zero();
  auto add_cov = [&](torch::Tensor& flx, torch::Tensor const& dcov) {
    if (!cov_rows) {
      flx += dcov;
      return;
    }
    auto f = flx.narrow(-1, 1, flx.size(-1) - 2);
    f[IPR] += dcov[0];
    if (ny > 0) {
      f.narrow(0, ICY, ny) += dcov.narrow(0, 1, ny);
      f[IDN] += dcov[ny + 1];
    }
  };
  // its dry-mass row, shaped like one flux row, for the passive scalars
  auto cov_dry = [&](torch::Tensor const& dcov, torch::Tensor const& like) {
    if (!cov_rows) return dcov[IDN].clone();
    auto d = torch::zeros_like(like[IDN]);
    if (ny > 0) d.narrow(-1, 1, d.size(-1) - 2).copy_(dcov[ny + 1]);
    return d;
  };
  // the x2 / x3 sweep after reconstruction (solve_faces); #289: the
  // covariance is built from the face states BEFORE the solver may project
  // them into the face-local frame (its before_solve hook), added to the flux
  // after. On the x3 faces it is taken along x1 too, because x1 is the
  // stratified direction whichever horizontal face it crosses
  auto sweep = [&](FaceDir const& dir, torch::Tensor const& faces,
                   torch::Tensor& background, torch::Tensor const& pressure,
                   torch::Tensor& flux, int k) {
    if (pressure.defined() && !dir.disabled) {
      // Both sides now have the same total face pressures, including at seams.
      background = 0.5 * (pressure[ILT] + pressure[IRT]);
      auto residual = faces.select(1, IPR);
      if (torch::autograd::compute_requires_grad(residual, pressure,
                                                 background))
        residual.copy_(pressure - background);
      else
        torch::sub_out(residual, pressure, background);
    }
    torch::Tensor dcov;
    FaceHook covariance;
    // #405, embedded gravity: the face states as the embedded reconstruction
    // made them, normalized by the isothermal reference, before restore()
    torch::Tensor normalized;
    if (flux_covariance()) {
      covariance = [&](torch::Tensor const& wlr, int dim) {
        auto const& src = normalized.defined() ? normalized : wlr;
        auto [cwl, cwr] = x1_seam_rows(src[ILT], src[IRT], dir.seam_tag);
        dcov = _flux_covariance(
            cwl, cwr, dim, pressure.defined() ? background : torch::Tensor(),
            normalized.defined() ? eg->face_sigma[3 - dim] : torch::Tensor());
        if (cut && dcov.defined()) {
          auto near =
              cut->irregular_faces(dim, precon23->pinterp1->stencils() / 2 + 1);
          // Cartesian covariance uses all three x1 rows of the face stencil.
          _cov_regular[k] = ~(near | near.roll(-1, -1) | near.roll(1, -1));
          dcov = torch::where(_cov_regular[k].narrow(-1, 1, dcov.size(-1)),
                              dcov, 0.);
        }
        // the passive scalars' rows are built from the same face states
        // (scalar_flux_covariance), taken before the solver may project them
        if (dcov.defined() && has_scalars) {
          _cov_wl[k] = cwl.clone();
          _cov_wr[k] = cwr.clone();
          _cov_dry[k] = cov_dry(dcov, cwl);
        }
      };
    }
    auto lr =
        cut && !sphere_eb
            ? cut->faces(faces, dir.dim, precon23->pinterp1->stencils() / 2 + 1)
            : faces;
    if (terrain && dir.dim == DIM2) terrain->side_faces(lr, terrain_coeff);
    if (eg && covariance && !dir.disabled) {
      normalized = lr.clone();
      // CANOE-65: the covariance reads the x1-wall ghosts' density and
      // pressure mirrored, as before the continuation; the continued ghosts
      // (EBGravity::continue_wall) stay for every other consumer.
      int ng = pmb->pcoord->options->nghost(), n = normalized.size(-1);
      for (int side = 0; side < 2; ++side) {
        if (!eg->wall_coeff[side].defined()) continue;
        for (int k = 0; k < ng; ++k)
          for (int r : {IDN, IPR})
            normalized.select(1, r)
                .select(-1, side ? n - ng + k : ng - 1 - k)
                .copy_(normalized.select(1, r).select(
                    -1, side ? n - ng - 1 - k : ng + k));
      }
    }
    if (eg) eg->restore(lr, 3 - dir.dim);
    solve_faces(*this, dir, lr, split, background, c2, covariance);
    if (dir.disabled) return false;
    if (dcov.defined()) add_cov(flux, dcov);
    report_time("Flux-x" + std::to_string(4 - dir.dim));
    return dcov.defined();
  };
  if (u.size(DIM2) > 1)
    cov2 = sweep(dir2, wtmp2, pressure_base2, face_p2, _flux2, 0);

  //// ------------ (4.B) Calculate dimension 3 flux ------------ ////
  if (u.size(DIM3) > 1)
    cov3 = sweep(dir3, wtmp3, pressure_base3, face_p3, _flux3, 1);

  // S step (4), row 16r: the panel seams of the cubed sphere take the owning
  // panel's face flux (replace(d, faces, peer, SeamRule::owner_copy)), then
  // boundary.prescribed on the x2/x3 faces
  reconcile_panel_seams(freg, pmb, kTagPanelSeams);
  for (int d : {2, 3})
    if (freg.total(d).defined()) freg.apply_prescribed(d);

  //// ------- (4.C) Tracer flux positivity limiter (flux_positivity.hpp) ----
  ///////
  // Scale each face's species flux by the donor cell's theta so no cell can be
  // drained below zero by transport in this stage (covers advected species AND
  // the sedimentation flux added into _flux1 above). Runs after the x1 seam
  // averaging, so seam-face fluxes are already single-valued; theta's ghost
  // layer is then filled exactly like conserved-variable ghosts (exchange at
  // internal seams, boundary functions at physical faces) so the donor factor
  // of every shared face is identical on both ranks and conservation stays
  // exact. Positivity of the full multi-stage update follows from the SSP
  // structure of the integrators (see flux_positivity.hpp).
  if ((options->eos()->limiter() || cov2 || cov3) && ny > 0) {
    PositivityInputs in;
    in.u = species_total(u);  // totals under dynamics.perturbation
    in.rho_dry = dry_density(u).unsqueeze(0);
    for (int d = 1; d <= 3; ++d) {
      auto t = d == 1 ? _flux1 : d == 2 ? _flux2 : _flux3;
      if (!t.defined()) continue;
      in.flux[d - 1] = t.narrow(0, ICY, ny);
      in.mass[d - 1] = t.narrow(0, IDN, 1);
    }
    in.fsed1 = fsed1;
    in.first = ICY;
    in.dt = dt;
    // the energy each species carries, from w; the withheld mass keeps it
    in.hspec = peos->species_enthalpy(w);
    if (in.hspec.defined()) {
      in.vel = u.narrow(0, IVX, 3) / w[IDN];
      // a lateral face's momentum flux is covariant in the face's own basis
      // (flux2global2_, 3_), and each block of a panel seam holds its own copy
      // of the face: carry each donor's velocity as a face state, synced
      // across the seam like them and taken to that basis, so both copies
      // withhold the same momentum
      if (playout && playout->options->is_cubed_sphere()) {
        std::vector<int> dims;
        if (_flux2.defined() && u.size(DIM2) > 1) dims.push_back(DIM2);
        if (_flux3.defined() && u.size(DIM3) > 1) dims.push_back(DIM3);
        std::vector<Variables> fv(dims.size());
        for (size_t d = 0; d < dims.size(); ++d) {
          int n = w.size(dims[d]);
          auto lo = torch::zeros_like(w), hi = torch::zeros_like(w);
          lo.narrow(0, IVX, 3).narrow(dims[d], 1, n - 1) =
              w.narrow(0, IVX, 3).narrow(dims[d], 0, n - 1);
          hi.narrow(0, IVX, 3) = w.narrow(0, IVX, 3);
          fv[d]["hydro_vlo:+"] = lo;
          fv[d]["hydro_vhi:-"] = hi;
        }
        // a seam's x2 edge may be its neighbour's x3 edge: both directions
        // are in flight together, as for the face states
        SyncOptions fo;
        fo.cross_panel_only(true).interpolate(false).type(kPrimitive);
        std::vector<CommWorkPtr> works;
        for (size_t d = 0; d < dims.size(); ++d)
          pmb->begin_exchange(fv[d], fo.dim(dims[d]));
        if (!dims.empty())
          pmb->launch_exchange(fo.dim(dims.size() == 2 ? 0 : dims[0]), works);
        for (size_t d = 0; d < dims.size(); ++d) {
          pmb->finalize_exchange(fv[d], fo.dim(dims[d]), works);
          for (auto const& t : {fv[d]["hydro_vlo:+"], fv[d]["hydro_vhi:-"]}) {
            if (dims[d] == DIM2) {
              pmb->pcoord->prim2local2_(t);
              pmb->pcoord->flux2global2_(t);
            } else {
              pmb->pcoord->prim2local3_(t);
              pmb->pcoord->flux2global3_(t);
            }
          }
          in.vface[dims[d] == DIM2 ? 0 : 1] =
              torch::stack({fv[d]["hydro_vlo:+"].narrow(0, IVX, 3),
                            fv[d]["hydro_vhi:-"].narrow(0, IVX, 3)});
        }
      }
    }
    PositivityLimiter(pmb, pmb->pefs.get(), EfStatus::kPosHits)
        .apply(freg, in, "hydro", "positivity.withhold");

    report_time("Positivity");
  }

  // the net-flux column solve replaces these explicit x1 transfers
  if (picorr && picorr->options->net_flux_on() && net_flux_wlr1.defined())
    picorr->set_explicit_x1(_flux1, net_flux_wlr1);

  // R-5: limit ends; the Scalar module's dry-mass flux is row IDN of each
  // total now, before the implicit posts enter total(1)
  for (int d = 1; d <= 3; ++d)
    if (freg.keeps(d, "mass.dry.limited"))
      freg.keep(d, "mass.dry.limited", freg.total(d)[IDN]);

  //// ------------ (5) Calculate flux divergence ------------ ////
  // divergence starts with the sources' face-flux posts (ruling
  // A-ph3.diffusion_phase): after limit, so EF's scale never sees them, and
  // before the divergence of the totals below
  sources.post_fluxes(freg, {w, torch::Tensor(), dt});
  // R-5: the posts write the prescribed faces too (diffusion adds its IPR
  // row on every face); the divergence reads the totals next, so the faces
  // are prescribed again here, before any reader, and the removal is booked
  for (int d = 1; d <= 3; ++d)
    if (freg.total(d).defined()) freg.apply_prescribed(d);
  // #289: the normal-momentum face flux carries p* = p - delta d_1 p (its
  // centroid part), so the geometric pressure source must see the same p*, or
  // a hydrostatic rest state is no longer balanced (derivation 4A.3.2). Only
  // the lateral sources read the cell pressure here; the x1 source uses the
  // face pressure and is untouched. The shift is gated per direction: the x2
  // source (the IVY row) takes p* exactly when the x2 faces are corrected, the
  // x3 source (IVZ) exactly when the x3 faces are, so e.g. disable_flux_x3 with
  // nx3 > 1 keeps the x2 balance.
  bool any2 = u.size(DIM2) > 1, any3 = u.size(DIM3) > 1;
  // a zero centroid shift (Cartesian) leaves p* == p, the plain source
  auto sphere_split =
      split_flux ? dynamic_cast<GnomonicEquiangleImpl*>(pmb->pcoord.get())
                 : nullptr;
  // dp: the cell pressure departure the sphere's lateral metric reads
  auto divergence = [&](torch::Tensor const& prim,
                        torch::Tensor const& dp = torch::Tensor()) {
    if (!sphere_split)
      return pmb->pcoord->forward(prim, _flux1, _flux2, _flux3,
                                  _face_pressure1);
    if (sphere_pert)
      return sphere_split->forward_perturbation(
          prim, _flux1, _flux2, _flux3, face_dp1,
          dp.defined() ? dp : perturb.pressure_delta);
    // The radial gradient of the background is already booked as a force.
    auto p1 = pressure_base1.defined() ? _face_pressure1 - pressure_base1
                                       : _face_pressure1;
    return sphere_split->forward_split(prim, _flux1, _flux2, _flux3, p1,
                                       pressure_base2, pressure_base3);
  };
  if (sphere_eb) {
    _div.set_data(sphere_flux_divergence(*this, w, {_flux1, _flux2, _flux3}));
  } else if ((!cov2 && !cov3) || pmb->pcoord->face_centroid_shift_zero()) {
    _div.set_data(divergence(w));
  } else {
    int n1 = w.size(-1);
    auto x1v = pmb->pcoord->x1v_as(w);
    torch::Tensor wsrc, dpsrc;
    if (sphere_pert) {
      // lane 5: the lateral faces carry p', so the shift is of p' alone
      auto dsh = dsh_cast_.get(pmb->pcoord->face_centroid_shift_x1(), w)
                     .narrow(0, 1, n1 - 2);
      wsrc = w;
      dpsrc = perturb.pressure_delta.clone();
      dpsrc.narrow(-1, 1, n1 - 2) -=
          dsh * d1_pressure(perturb.pressure_delta, x1v, pmb->pcoord->il(),
                            pmb->pcoord->iu());
    } else {
      auto dsh = pmb->pcoord->face_centroid_shift_x1()
                     .to(w.device(), w.scalar_type())
                     .narrow(0, 1, n1 - 2);
      wsrc = w.clone();
      wsrc[IPR].narrow(-1, 1, n1 - 2) -=
          dsh * d1_pressure(w[IPR], x1v, pmb->pcoord->il(), pmb->pcoord->iu());
    }
    auto div = divergence(wsrc, dpsrc);
    // a resolved direction whose faces are NOT corrected keeps the plain p
    if ((any2 && !cov2) || (any3 && !cov3)) {
      auto plain = divergence(w);
      if (any2 && !cov2) div[IVY].copy_(plain[IVY]);
      if (any3 && !cov3) div[IVZ].copy_(plain[IVZ]);
    }
    _div.set_data(div);
  }
  // lane 2 (b), CANOE-136: the reference share of the energy flux,
  // (E_ref + p_ref) u_eff, its divergence in FP64, folded into the FP32
  // energy row: the one cross-dtype op of an FP32 perturbation stage
  // (test_perturbation_no_cast.py admits it by name)
  if (energy_split()) _div[IPR].add_(energy_reference_divergence(off));
  // axial angular momentum in flux form (#314): the rotation component of the
  // momentum rows from the same face fluxes, so it telescopes across faces
  bool aam = axial_flux_form();
  if (aam) {
    paam->flux_form(_div,
                    options->disable_flux_x1() || u.size(DIM1) == 1
                        ? torch::Tensor()
                        : _flux1,
                    options->disable_flux_x2() ? torch::Tensor() : _flux2,
                    options->disable_flux_x3() ? torch::Tensor() : _flux3);
  }
  report_time("Divergence");

  //// ------------ (6) Calculate external forcing ------------ ////
  auto interior = pmb->part({0, 0, 0}, PartOptions().exterior(false));
  torch::Tensor du;
  if (!torch::autograd::compute_requires_grad(_div, out, dt.tensor()) &&
      !_div._fw_grad(0).defined() &&
      (!out.defined() || !out._fw_grad(0).defined()) &&
      (!dt.on_device() || !dt.tensor()._fw_grad(0).defined())) {
    // Sources and split graph segments consume this same storage. Reset the
    // ghosts too, since the preceding stage may have written them.
    du = _div.is_cuda() && buffer_matches(out, _div) ? out.zero_()
                                                     : torch::zeros_like(_div);
    auto cells = du.index(interior);
    auto div = _div.index(interior);
    if (dt.on_device())
      at::mul_out(cells, div, dt.tensor().neg());
    else
      at::mul_out(cells, div, -dt.value());
  } else {
    du = torch::zeros_like(_div);
    du.index(interior) = -dt * _div.index(interior);
  }

  if (eb) {
    auto area = eb->wall_area_vector.to(w.options());
    auto norm = area.square().sum(0).sqrt();
    auto normal = area / torch::where(norm > 0., norm, 1.);
    auto wall = cut->wall_state();
    if (eg) {
      for (int row : {IDN, IPR}) wall[row].mul_(eg->wall_sigma);
      if (eg->topography) eg->topography->apply(wall, w, *cut, *eg);
    }
    if (picorr) _eb_wall_state = wall.clone();
    auto vn = (wall.narrow(0, IVX, 3) * normal).sum(0);
    // In the normal frame the stationary slip wall has opposite normal
    // velocities. The tangential velocity is common and drops out of p*.
    wall.narrow(0, IVX, 3).zero_();
    wall[IVX].copy_(vn);
    auto mirror = wall.clone();
    mirror[IVX].neg_();
    auto wall_flux = torch::zeros_like(wall);
    if (sphere_eb)
      priemann->orthonormal(wall, mirror, DIM1, wall_flux);
    else
      priemann->forward(wall, mirror, DIM1, wall_flux);
    auto traction = wall_flux[IVX] * area;
    if (sphere_eb && w.size(-1) == 1)
      traction += sphere_radial_wall_traction(*this, w);
    auto volume = pmb->pcoord->cell_volume_as(du);
    auto force = sphere_eb ? sphere_cart_to_momentum(*pmb, traction) : traction;
    auto wall_du = -dt * force / torch::where(volume > 0., volume, 1.);
    du.narrow(0, IVX, 3).index(interior).add_(wall_du.index(interior));
    if (sphere_eb) {
      freg.post_wall_pressure(2, traction.index(interior).sum({1, 2, 3}));
    } else
      for (int d = 0; d < 3; ++d)
        if (freg.total(d + 1).defined())
          freg.post_wall_pressure(
              d + 1, traction.narrow(0, d, 1).index(interior).sum());
    if (eg) {
      auto balanced = torch::zeros_like(du);
      eg->add(balanced, w[IDN], {_flux1, _flux2, _flux3}, dt.value());
      // #405: the corrected-PE gravity work, the O(dx1^2) partner of the
      // x2/x3 covariance (the regular path books it below as part of its
      // face gravity work). Booked with flux-covariance only, so without it
      // embedded gravity books neither term, and only on cpe_cells, where
      // the x1 slope reads regular fluid. P = sum V (-grav1 dx1^2/12
      // drho/dx1) over those cells is then the corrected PE of E + PE + P.
      if (flux_covariance() && _flux1.defined() &&
          !options->disable_flux_x1()) {
        int is = pmb->pcoord->il();
        int ie = pmb->pcoord->iu() + 1;
        auto area1 = pmb->pcoord->face_area1();
        auto volume1 = pmb->pcoord->cell_volume();
        auto drho =
            -dt.value() *
            pmb->pcoord->x1_face_difference(mass(_flux1, eg->nvar), area1) /
            volume1.slice(-1, is, ie);
        auto [below, above] = x1_neighbors();
        bool seam_lo = below >= 0, seam_hi = above >= 0;
        // corrected_pe_work, block-local or with the seam rows of tag
        auto cpe = [&](std::vector<torch::Tensor> const& d, int tag) {
          return corrected_pe_works(
              d, pmb->pcoord->x1f, pmb->pcoord->x1v, is, ie, eg->g,
              X1Measure::plain, seam_lo, seam_hi,
              [&](std::vector<torch::Tensor>& f) {
                Exchange(pmb).x1_rows(f, 1, false, tag);
              },
              &_pe_work);
        };
        auto work = cpe({drho}, kTagGravityWork)[0];
        auto mask = eg->cpe_cells.to(work.device());
        auto keep = mask.slice(-1, is, ie);
        // the edge work (docs/derivations/405-embedded-corrected-pe-edge-
        // work.md): on x2/x3 faces where the mask switches, the corrected-PE
        // change of the face's mass flux does not cancel between neighbours.
        // corrected_pe_work of q = dt A G / V through such a face books it
        // in the booked cell on its side; the mask is read one column into
        // the halo, so a seam books it once with the shared face flux.
        auto volume =
            pmb->pcoord->cell_volume().reshape_as(mask).to(work.options());
        std::array<torch::Tensor, 2> lateral{_flux2, _flux3};
        std::array<torch::Tensor, 2> areas{pmb->pcoord->face_area2(),
                                           pmb->pcoord->face_area3()};
        for (int k = 0; k < 2; ++k) {
          int ax = 1 - k;  // x2: axis 1, x3: axis 0 of (nc3, nc2, nc1)
          int n = mask.size(ax);
          if (n == 1 || !lateral[k].defined() ||
              (k == 0 ? options->disable_flux_x2()
                      : options->disable_flux_x3()))
            continue;
          auto g_lo = mass(lateral[k], eg->nvar).to(work.options());
          auto g_hi = g_lo.roll(-1, ax);
          auto a = areas[k].to(work.options());
          auto q_lo = dt.value() * a.narrow(ax, 0, n) * g_lo / volume;
          auto q_hi = dt.value() * a.narrow(ax, 1, n) * g_hi / volume;
          // across an x1 seam the slope is the seam-centred one, as above
          auto w = cpe({q_lo.slice(-1, is, ie), q_hi.slice(-1, is, ie)},
                       kTagGravityEdge + k);
          auto off_lo = mask.roll(1, ax).logical_not().slice(-1, is, ie);
          auto off_hi = mask.roll(-1, ax).logical_not().slice(-1, is, ie);
          work = work - torch::where(off_hi, w[1], 0.) +
                 torch::where(off_lo, w[0], 0.);
        }
        balanced[IPR].slice(-1, is, ie) +=
            torch::where(keep, work.to(balanced.dtype()), 0.);
      }
      du.index(interior).add_(balanced.index(interior));
    }
    _eb_transport = du.clone();
  }

  auto temp = peos->compute("W->T", {w});
  // only a block carrying tracers needs the forcings' dry-density increment
  bool track_dry =
      pmb->pscalar && pmb->pscalar->nvar() > 0 && (pgrav || !sources.empty());
  auto dry_before = track_dry && !fp32() ? du[IDN].clone() : torch::Tensor();
  // x1 mass-flux w (step 8): the Coriolis rows that read rho w wait for the
  // stage's final x1 mass transfer, so Coriolis sees w = 0 here
  auto ptype = pmb->pcoord->options->type();
  bool mass_w = px1m->applies();
  auto wc1 = mass_w ? px1m->before_solve(w) : torch::Tensor();
  paam->arm(ny);  // exact: the torque of F_d, in this Coriolis call only
  auto forcing_du = du;
  bool separate_forcing = fp32() && (pgrav || !sources.empty());
  if (separate_forcing) {
    // Keep the source sum independent of the transport tendency. Tracers
    // can then read the dry source directly, even for a sub-ulp increment.
    ensure_like(_forcing_work, du);
    forcing_du = _forcing_work.zero_();
  }
  bool split_gravity =
      background_force1.defined() && !options->disable_flux_x1();
  if (split_gravity && pgrav)
    pgrav->forward_split(forcing_du, w, dt,
                         perturb.density_delta.to(w.options()));
  else if (pgrav && !eg)
    pgrav->forward(forcing_du, w, temp, dt);
  StageState stage{w, temp, dt, wc1};
  for (auto const& r : sources.runs(SourcePhase::pre_implicit))
    sources.run(r, forcing_du, stage);
  if (separate_forcing) du += forcing_du;
  paam->disarm();  // the step-8 Coriolis call must not apply it again
  if (split_flux) {
    auto force = torch::zeros_like(du);
    if (!options->disable_flux_x1() && pressure_base1.defined()) {
      if (split_gravity) {
        auto radial = background_force1 * options->grav()->non_hydrostatic();
        if (pressure_base1_before_seam.defined())
          radial -=
              face_gradient(pressure_base1 - pressure_base1_before_seam, DIM1);
        force[IVX] = radial;
      } else
        force[IVX] = -face_gradient(pressure_base1, DIM1);
    }
    if (!sphere_split && pressure_base2.defined())
      force[IVY] = -face_gradient(pressure_base2, DIM2);
    if (!sphere_split && pressure_base3.defined())
      force[IVZ] = -face_gradient(pressure_base3, DIM3);
    du.index(interior) += dt * force.index(interior);
  }
  _forcing_dry = track_dry ? (fp32() ? forcing_du[IDN] : du[IDN] - dry_before)
                           : torch::Tensor();

  // Face work uses the x1 mass flux after positivity limiting and
  // sedimentation. Implicit face mode consumes it before the solve; the
  // other modes add it after the solve.
  torch::Tensor gravity_energy_correction;
  if (!eg && options->grav() && options->grav()->grav1() != 0. &&
      _flux1.defined() && !options->disable_flux_x1()) {
    auto grav1 = options->grav()->grav1();
    auto non_hydrostatic = options->grav()->non_hydrostatic();
    auto vertical_mass_flux1 = _flux1[IDN].clone();
    if (ny > 0) {
      vertical_mass_flux1 += _flux1.narrow(0, ICY, ny).sum(0);
    }

    int is = pmb->pcoord->il();
    int ie = pmb->pcoord->iu() + 1;
    // the grid in the state's dtype: the FP64 masters themselves when the
    // state is FP64 (an FP32 flux register then promotes, as before), the
    // once-converted FP32 copies under the FP32 perturbation mode
    auto area1 = pmb->pcoord->face_area1_as(w);
    auto volume = pmb->pcoord->cell_volume_as(w);
    auto x1f = pmb->pcoord->x1f_as(w);
    auto x1v = pmb->pcoord->x1v_as(w);
    auto phi_cell = -grav1 * x1v;
    auto vertical_mass_div =
        pmb->pcoord->x1_face_difference(vertical_mass_flux1, area1) /
        volume.slice(-1, is, ie);
    torch::Tensor face_gravity_work;
    // lane 5 (L5.2 energy): under the key the sphere books the face-mass
    // work with A1 F too; key-off non-Cartesian grids keep the potential flux
    if (pmb->pcoord->options->type() == "cartesian" || sphere_pert) {
      auto face_mass = area1.narrow(-1, 0, vertical_mass_flux1.size(-1)) *
                       vertical_mass_flux1;
      face_gravity_work = dt * gravity_work_from_face_mass(
                                   face_mass, x1f, x1v, volume, is, ie, grav1);
    } else {
      auto phi_face = -grav1 * x1f;
      auto potential_flux1 =
          vertical_mass_flux1 *
          phi_face.narrow(0, 0, vertical_mass_flux1.size(-1));
      auto potential_flux_div =
          pmb->pcoord->x1_face_difference(potential_flux1, area1) /
          volume.slice(-1, is, ie);
      face_gravity_work = dt * (phi_cell.slice(0, is, ie) * vertical_mass_div -
                                potential_flux_div);
    }

    // face-based gravity work adds the work of the corrected potential energy
    // for this stage's x1 density change (derivation sec 7), where the grid has
    // a form for it
    bool radial_exact = radial_exact_work();
    if (radial_exact) {
      auto drho = -dt * vertical_mass_div;
      auto measure = x1_measure(pmb->pcoord->options->type());
      // limit: x1_neighbors() is {-1, -1} on a periodic x1 column, so its
      // block edges keep the one-sided slope; a gravitating periodic x1
      // column has no single-valued potential (-g1 x1 jumps at the periodic
      // face), so the corrected PE is not defined there in any case
      // x1 seam: the neighbour's drho one cell past it, so a seam cell
      // takes the centred slope of one block (#303)
      auto [below, above] = x1_neighbors();
      face_gravity_work += corrected_pe_works(
          {drho}, x1f, x1v, is, ie, grav1, measure, below >= 0, above >= 0,
          [&](std::vector<torch::Tensor>& f) {
            Exchange(pmb).x1_rows(f, 1, false, kTagGravityWork);
          },
          &_pe_work)[0];
    }

    auto original_gravity_work = dt * w[IDN].slice(-1, is, ie) *
                                 w[IVX].slice(-1, is, ie) * grav1 *
                                 non_hydrostatic;
    if (non_hydrostatic < 1.) {
      original_gravity_work += dt * w[IVX].slice(-1, is, ie) *
                               rho_grav.slice(-1, is, ie) *
                               (1. - non_hydrostatic);
    }
    gravity_energy_correction = face_gravity_work - original_gravity_work;
  }

  // apply hydrostatic correction
  if (options->grav() && (options->grav()->non_hydrostatic() < 1.)) {
    du[IVX] += dt * (split_gravity ? rho_grav_delta : rho_grav) *
               (1. - options->grav()->non_hydrostatic());
    du[IPR] +=
        dt * w[IVX] * rho_grav * (1. - options->grav()->non_hydrostatic());
  }

  report_time("Forcing");

  //// ------------ (7) Perform implicit correction ------------ ////
  if (picorr) {
    // The implicit correction is NONLINEAR in dt, so the RK stage weight must
    // be applied INSIDE the solve, not to the solve's result:
    //   correct form   : delta = (I + b*dt*J')^-1 * (b*dt*L),  u += delta
    //   snapy (before)  : delta = (I +   dt*J')^-1 * (  dt*L),  u += b*delta
    // The two RHS scalings are equivalent because the solve is linear in its
    // RHS; the OPERATOR is not. At stage 1 of rk3, b = 1/4, so the I/dt
    // regularisation was 4x too weak.
    //
    // Scale ONLY the dt handed to the correction. du, the flux divergence and
    // the forcings stay at the full dt, or this becomes a different operator.
    // Applied for integrators of 3+ stages (rk3, rk3s4), matching the behaviour
    // already in production; generalising would change rk1/rk2 results.
    // V3 C4: dt_corr and the posts' dt are StepDt; in a captured stage they
    // are the block's device dt (scaled on the device, bitwise the host
    // product), so the solve reads no host dt and a dt change replays
    StepDt dt_corr = _implicit_dt(dt);
    // face work in the operator: the solve also sees the explicit face
    // correction, so the energy it inverts is the face-form energy
    if (gravity_energy_correction.defined()) {
      int is = pmb->pcoord->il();
      int ie = pmb->pcoord->iu() + 1;
      du[IPR].slice(-1, is, ie) += gravity_energy_correction;
      gravity_energy_correction = torch::Tensor();
    }
    auto implicit = _apply_implicit_correction(du, w, dt_corr, dt);
    if (eb) _eb_transport.add_(implicit.to(_eb_transport.options()));

    report_time("Implicit");
  }

  if (gravity_energy_correction.defined()) {
    int is = pmb->pcoord->il();
    int ie = pmb->pcoord->iu() + 1;
    du[IPR].slice(-1, is, ie) += gravity_energy_correction;
  }

  // R-5, post_implicit starts: S's prescribed x1 faces on the total and the
  // kept x1 parts, before any reader (a no-op until S sets a mask). After the
  // pre-divergence apply the total is written again by the implicit
  // correction (directly) or through the register's add, scale and replace,
  // which mark the direction. The apply runs when the implicit correction
  // ran or the mark is set; otherwise the faces are already prescribed
  // (main's reporting bitwise)
  if (freg.total(1).defined() && (picorr || freg.written_since_prescribed(1)))
    freg.apply_prescribed(1);

  //// ------------ (8) x1 mass-flux w in Coriolis and metric sources -------
  // -2 Omega w cos(lat) and -u w / r take rho w from the stage's final x1
  // face mass transfers: lane A's m1 (X1Momentum), built once here and read
  // by the post_implicit Coriolis and coord's x1 metric source
  if (mass_w) {
    auto pc = pmb->pcoord;
    auto const& wc2 = px1m->after_solve(_flux1, ny);
    auto m1 = px1m->m1();
    for (auto const& r : sources.runs(SourcePhase::post_implicit))
      sources.run(r, du, {w, temp, dt, wc2});
    if (!aam) {
      if (!sphere_eb) pc->x1_mass_source_(du, w, m1, dt);
    } else {
      // The explicit x1 faces are already in the flux form of step 5 (their
      // AAM flux carries r_f, which is -rho w u / r for the K component), so
      // the K component of this source only has to put the tangential
      // momentum the implicit solve moved between cells i and i+1 at the face
      // radius: with P the transfer through a face (k . p, per unit radius),
      //   r k . src V = (r_lo - r) P_lo - (r_hi - r) P_hi .
      // The component orthogonal to K keeps -m1 v / r.
      auto src = torch::zeros_like(du);
      pc->x1_mass_source_(src, w, m1, dt);
      paam->x1_source(src[IVY], src[IVZ],
                      picorr ? picorr->correction() : torch::Tensor());
      du.narrow(0, IVY, 2) += src.narrow(0, IVY, 2);
    }
  } else if (ptype == "gnomonic-equiangle" && !sphere_eb) {
    // no x1 mass-flux w (nc1 == 1, shallow water): m1 = rho w. Only the
    // gnomonic grid has an x1_mass_source_; the others add nothing
    auto src = torch::zeros_like(du);
    pmb->pcoord->x1_mass_source_(src, w, w[IDN] * w[IVX], dt);
    // conserve-axial-momentum: no K component, as in the branch above
    if (aam) paam->x1_source(src[IVY], src[IVZ], torch::Tensor());
    du.index(interior) += src.index(interior);
  }

  // When tracers ride on dry mass the filter needs their provisional
  // increments too. The mesh runs it after the matching tracer transfers.
  if (options->acoustic_filter() && !has_scalars)
    filter_acoustic_increment(w, du, {}, {}, dt);
  return du;
}

torch::Tensor HydroImpl::energy_reference_divergence(bool const off[3]) const {
  TORCH_CHECK(_energy_split,
              "[Hydro] energy_reference_divergence needs the "
              "energy split");
  // E_ref + p_ref = gamma/(gamma - 1) p0 at the face: the x1 faces take the
  // face column, the x2/x3 faces the cell column (both sides of such a face
  // sit at one level); the FP64 masters, so no cast and no FP32 product
  int n1 = _div.size(-1);
  auto faces = column_faces().narrow(0, 0, n1).view({1, 1, 1, -1});
  auto cells = column_cells()[1].view({1, 1, 1, -1});
  // a prescribed face (a reflecting wall: the register zeroes the booked
  // row) carries no reference share either: u_eff takes the energy row's
  // prescription first
  for (int d = 1; d <= 3; ++d) {
    auto const& u = d == 1 ? _ueff1 : d == 2 ? _ueff2 : _ueff3;
    if (u.defined() && !off[d - 1]) freg.prescribe_face_row(d, u, IPR);
  }
  torch::Tensor f1, f2, f3;
  if (_ueff1.defined() && !off[0])
    f1 = _eref_factor * faces * _ueff1.unsqueeze(0);
  if (_ueff2.defined() && !off[1])
    f2 = _eref_factor * cells * _ueff2.unsqueeze(0);
  if (_ueff3.defined() && !off[2])
    f3 = _eref_factor * cells * _ueff3.unsqueeze(0);
  return pmb->pcoord->wide_divergence(f1, f2, f3)[0];
}

}  // namespace snap
