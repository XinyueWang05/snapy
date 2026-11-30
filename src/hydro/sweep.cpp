#include "sweep.hpp"

// C/C++
#include <algorithm>
#include <cmath>
#include <limits>

// snap
#include <snap/eos/ideal_moist.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/recon/conversion.hpp>

#include "hydro.hpp"

namespace snap {

// the static face gauge: the mean pressure0 of the two cells beside each face
// along `axis` (the first face repeats the first cell)
static torch::Tensor static_face_gauge(torch::Tensor const& p0, int axis) {
  int n = p0.size(axis);
  auto below =
      torch::cat({p0.narrow(axis, 0, 1), p0.narrow(axis, 0, n - 1)}, axis);
  return 0.5 * (p0 + below);
}

void post_face_floors(ReconstructImpl const& recon, RegisterMonitor& monitor) {
  // one mask per floor that ran: the monitor reduces the stage's masks
  // together at its flush
  static char const* const names[] = {"face_floor.rho", "face_floor.p",
                                      "face_floor.species"};
  for (auto const& [row, mask] : recon.floored) monitor.count(names[row], mask);
}

void post_riemann_events(RiemannSolverImpl const& solver,
                         RegisterMonitor& monitor) {
  static char const* const names[] = {"riemann.pstar_clamp", "riemann.llf"};
  for (auto const& [row, mask] : solver.events) monitor.count(names[row], mask);
}

torch::Tensor reconstruct_faces(HydroImpl& hydro, FaceDir const& dir,
                                torch::Tensor const& w,
                                IdealMoistPerturbations const* perturb,
                                torch::Tensor& background,
                                torch::Tensor* total_pressure) {
  enum { DIM1 = 3, DIM2 = 2, DIM3 = 1 };
  int dim = dir.dim;
  auto& monitor = hydro.flux_register().monitor();
  auto recon = dim == DIM1 ? hydro.precon1 : hydro.precon23;
  // conversion order 4: x2/x3 faces read density-weighted u and q (#289)
  auto const* conv = dim == DIM1 ? nullptr : hydro.conversion4();
  auto const& in = conv ? conv->horizontal_input(w) : w;
  if (!hydro.fp32() || !perturb) {
    auto lr = recon->forward(in, dim);
    post_face_floors(*recon, monitor);
    return lr;
  }
  // The gauge: the midrange of pressure0 along the sweep. The mean is a
  // rounded sum over the block's own cells, so on a column that is uniform
  // along the sweep it is 1 ulp off by block extent and the FP32 face states
  // depend on the decomposition. The midrange of a uniform column is the
  // column's value exactly in every block, and elsewhere it bounds
  // |pressure0 - gauge| at half the range, as small as any constant can.
  auto [lo, hi] = torch::aminmax(perturb->pressure0, dim - 1, true);
  auto gauge = 0.5 * (lo + hi);
  auto input = in.to(torch::kFloat32);
  input[IPR].copy_((perturb->pressure0 - gauge) + perturb->pressure_delta);
  auto lr = recon->forward(input, dim, false);
  post_face_floors(*recon, monitor);
  // FaceFloor on the FP32 split path: the total face states this path
  // floors itself, on the faces the reconstruction computes (counted with
  // dynamics/face-event-counts only)
  auto count_floor = [&](char const* name, torch::Tensor const& x, double floor,
                         int axis) {
    if (!hydro.options->face_event_counts()) return;
    int ng = recon->pinterp1->stencils() / 2 + 1;
    int64_t n = x.size(axis);
    int64_t il = ng, iu = n - ng;
    // The configured floor is a double. A scalar comparison on a float
    // tensor rounds it to float, so round the strict upper bound upward.
    if (x.scalar_type() == torch::kFloat32 && static_cast<float>(floor) < floor)
      floor = std::nextafter(static_cast<float>(floor),
                             std::numeric_limits<float>::infinity());
    monitor.count(
        name, (x < floor).narrow(axis, il, std::min<int64_t>(iu + 2, n) - il));
  };
  // Horizontal Cartesian sweeps need FP64 only for pressure cancellation.
  // On the sphere, only total pressure travels separately to the adjacent
  // panel, where the two reconstructed sides determine a common gauge.
  bool active_horizontal = (dim == DIM2 && !hydro.options->disable_flux_x2()) ||
                           (dim == DIM3 && !hydro.options->disable_flux_x3());
  if (total_pressure || (active_horizontal && !hydro.flux_covariance() &&
                         hydro.pmb->pcoord->options->type() == "cartesian")) {
    auto pressure = lr.select(1, IPR) + gauge;
    count_floor("face_floor.p", pressure, hydro.peos->options->pressure_floor(),
                dim);
    pressure.clamp_min_(hydro.peos->options->pressure_floor());
    if (total_pressure) {
      *total_pressure = pressure;
    } else {
      background = static_face_gauge(perturb->pressure0, dim - 1);
      lr.select(1, IPR).copy_(pressure - background);
    }
    count_floor("face_floor.rho", lr.select(1, IDN),
                hydro.peos->options->density_floor(), dim);
    lr.select(1, IDN).clamp_min_(hydro.peos->options->density_floor());
    return lr;
  }
  lr = lr.to(torch::kFloat64);
  for (int side : {ILT, IRT}) {
    lr[side][IPR] += gauge;
    count_floor("face_floor.p", lr[side][IPR],
                hydro.peos->options->pressure_floor(), dim - 1);
    count_floor("face_floor.rho", lr[side][IDN],
                hydro.peos->options->density_floor(), dim - 1);
    lr[side][IPR].clamp_min_(hydro.peos->options->pressure_floor());
    lr[side][IDN].clamp_min_(hydro.peos->options->density_floor());
  }
  return lr;
}

void riemann_solve(HydroImpl& hydro, torch::Tensor lr, int dim,
                   torch::Tensor flux, torch::Tensor face_pressure,
                   torch::Tensor& background,
                   IdealMoistPerturbations const* perturb,
                   torch::Tensor central) {
  // the solve's events (C5): hllc's clamped contact pressure, roe's LLF
  auto post_events = [&] {
    post_riemann_events(*hydro.priemann, hydro.flux_register().monitor());
  };
  if (!perturb) {
    hydro.priemann->forward(lr[ILT], lr[IRT], dim, flux, face_pressure,
                            central);
    post_events();
    return;
  }
  if (!background.defined()) {
    // Horizontal (or gravity-free) sweeps: the shared face gauge need not
    // be hydrostatic. Its full gradient is retained in the momentum source.
    // A static gauge keeps physical pressure increments in the Riemann
    // flux instead of moving them into a difference of large backgrounds.
    // Both panels have the same pair of total interface pressures after
    // face-state exchange. Their mean gives the owner and receiver the same
    // scalar to subtract before rotating and reconciling the residual flux.
    if (dim != 3 && hydro.pmb->options->layout()->is_cubed_sphere())
      background = 0.5 * (lr[ILT][IPR] + lr[IRT][IPR]);
    else
      background = static_face_gauge(perturb->pressure0, dim - 1);
    auto pressure = lr.select(1, IPR) - background;
    lr = hydro.fp32() ? lr.to(torch::kFloat32, /*non_blocking=*/false,
                              /*copy=*/true)
                      : lr.clone();
    lr.select(1, IPR).copy_(pressure);
  }
  if (hydro.fp32()) lr = lr.to(torch::kFloat32);
  hydro.priemann->forward_perturbations(lr[ILT], lr[IRT], dim, flux, background,
                                        face_pressure, central);
  post_events();
  // Public face pressure and all implicit/energy consumers keep TOTALS.
  if (face_pressure.defined() && face_pressure.numel())
    face_pressure += background;
}

void solve_faces(HydroImpl& hydro, FaceDir const& dir,
                 torch::Tensor const& faces, Variables const& other,
                 IdealMoistPerturbations const* perturb,
                 torch::Tensor& background, bool central,
                 FaceHook const& before_solve) {
  auto pmb = hydro.pmb;
  bool has_solid = other.count("solid");
  auto wlr =
      has_solid ? pmb->pib->forward(faces, dir.dim, other.at("solid")) : faces;
  if (dir.disabled) return;
  if (before_solve) before_solve(wlr, dir.dim);
  int d = 4 - dir.dim;
  auto& reg = hydro.flux_register();
  // riemann.central@d, kept for A until the next stage (R-2, C5)
  riemann_solve(
      hydro, wlr, dir.dim, reg.slot(d, "riemann"), torch::Tensor(), background,
      perturb, central ? reg.part_slot(d, "riemann.central") : torch::Tensor());
  reg.post_slot(d, "riemann");
}

}  // namespace snap
