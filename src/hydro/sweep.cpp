#include "sweep.hpp"

// C/C++
#include <algorithm>
#include <cmath>
#include <limits>

// snap
#include <snap/eb/geometry.hpp>
#include <snap/eb/sphere_reconstruction.hpp>
#include <snap/eb/sphere_transport.hpp>
#include <snap/eos/ideal_moist.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/recon/conversion.hpp>

#include "hydro.hpp"

namespace snap {

// The position and least-squares coefficients are fixed by the fluid
// polyhedra. Store only fluid cells whose reconstructed states can replace a
// regular face stencil. For a closed face the neighbour index is the cell
// itself, which also excludes that neighbour from the local extrema.
//
// The fit measures centroid offsets in units of the cell widths. On a
// stretched grid (dx2 = 16 dx1, say) the fluid centroid of an x1 neighbour
// can sit a small fraction of dx2 away along x2. Weighted by the physical
// distance, that neighbour would then set the x2 slope by itself, and the
// slope extrapolated across the cell to an open x2 face made a mode of the
// cells beside a mirror face grow from round-off. On a uniform grid the
// scaling leaves the fit unchanged.
struct CutCellStencil {
  torch::Tensor cells, positions;
  std::vector<torch::Tensor> neighbours, coefficients;
  std::vector<torch::Tensor> face_offsets;
  int width;
  std::shared_ptr<SphereStencil> sphere;
  explicit CutCellStencil(int w) : width(w) {}

  CutCellStencil(EBGeometry const& g, torch::Tensor const& state, int w,
                 std::array<torch::Tensor, 3> const& cell_width)
      : width(w) {
    auto irregular = g.flags.ne(0);
    auto affected = irregular.clone();
    for (int axis = 0; axis < 3; ++axis) {
      if (irregular.size(axis) == 1) continue;
      for (int shift = -w - 1; shift <= w + 1; ++shift)
        affected.logical_or_(irregular.roll(shift, axis));
    }
    cells = (affected & g.volume_fraction.gt(0.)).flatten().nonzero().flatten();
    auto x = g.cell_centroid.flatten(1);
    positions = x.index_select(1, cells);
    auto ids = torch::arange(irregular.numel(), cells.options())
                   .reshape(irregular.sizes());
    // [3, cells]: the width of each stored cell along x1, x2, x3
    auto h = torch::ones_like(positions);
    for (int d = 0; d < 3; ++d) {
      int axis = 2 - d;
      if (irregular.size(axis) == 1 || !cell_width[d].defined()) continue;
      TORCH_CHECK(cell_width[d].numel() == irregular.size(axis),
                  "cut-cell widths do not match the geometry along x", d + 1);
      std::vector<int64_t> shape(3, 1);
      shape[axis] = -1;
      h[d] = cell_width[d]
                 .to(x.options())
                 .view(shape)
                 .expand(irregular.sizes())
                 .reshape(-1)
                 .index_select(0, cells);
    }
    auto matrix = torch::zeros({cells.numel(), 3, 3}, x.options());
    auto add_face = [&](torch::Tensor const& centroid,
                        torch::Tensor const& active) {
      auto dx = centroid.flatten(1).index_select(1, cells) - positions;
      auto mask = active.flatten().index_select(0, cells);
      face_offsets.push_back(torch::where(mask, dx, 0.).to(state.options()));
    };
    for (int d = 0; d < 3; ++d) {
      int axis = 2 - d, n = irregular.size(axis);
      if (n == 1) continue;
      for (int step : {-1, 1}) {
        auto open = g.face_fraction[d].narrow(axis, step > 0, n) > 0.;
        add_face(g.face_centroid[d].narrow(axis + 1, step > 0, n), open);
        open.select(axis, step > 0 ? n - 1 : 0).fill_(false);
        auto neighbour = torch::where(open, ids.roll(-step, axis), ids)
                             .flatten()
                             .index_select(0, cells);
        auto dx = ((x.index_select(1, neighbour) - positions) / h).t();
        auto dist2 = dx.square().sum(1, true);
        auto weighted = dx / torch::where(dist2 > 0., dist2, 1.);
        matrix.add_(weighted.unsqueeze(-1) * dx.unsqueeze(-2));
        coefficients.push_back(weighted.unsqueeze(-1));
        neighbours.push_back(neighbour);
      }
    }
    add_face(g.wall_centroid, g.flags.eq(1));
    // A missing direction (including a degenerate axis) has zero slope.
    auto inverse = torch::linalg_pinv(matrix, 1.e-12, true);
    // Back from slopes per cell width to slopes per unit length.
    for (auto& c : coefficients)
      c = (torch::matmul(inverse, c).squeeze(-1).t() / h).to(state.options());
  }
};

CutCellReconstruction::CutCellReconstruction(
    EBGeometry const& geometry, torch::Tensor const& state, int width,
    std::array<torch::Tensor, 3> const& cell_width, MeshBlockImpl const* sphere,
    bool velocity)
    : _geometry(geometry), _state(state) {
  if (sphere) {
    auto& cached = geometry.reconstruction_stencil;
    if (!cached || !cached->sphere || cached->width < width) {
      cached = std::make_shared<CutCellStencil>(width);
      cached->sphere =
          std::make_shared<SphereStencil>(*sphere, geometry, width);
    }
    _stencil = cached;
    _mapped = std::make_shared<SphereReconstruction>(*cached->sphere, state,
                                                     velocity);
    return;
  }
  auto& cached = geometry.reconstruction_stencil;
  // EBGeometry::to and set_embedded_boundary install fresh geometry objects.
  if (!cached || cached->width < width ||
      cached->cells.device() != state.device() ||
      (!cached->coefficients.empty() &&
       cached->coefficients.front().scalar_type() != state.scalar_type()))
    cached =
        std::make_shared<CutCellStencil>(geometry, state, width, cell_width);
  _stencil = cached;
  auto flat = _state.flatten(1);
  _packed = flat.index_select(1, cached->cells);
  _lower = _upper = _packed;
  _gradient =
      torch::zeros({state.size(0), 3, cached->cells.numel()}, state.options());
  for (size_t i = 0; i < cached->neighbours.size(); ++i) {
    auto neighbour = flat.index_select(1, cached->neighbours[i]);
    _lower = torch::minimum(_lower, neighbour);
    _upper = torch::maximum(_upper, neighbour);
    _gradient.add_((neighbour - _packed).unsqueeze(1) *
                   cached->coefficients[i]);
  }
  // Limit the gradient once per cell and component (Barth-Jespersen).
  // Clipping faces separately lets an outgoing face export high-pressure
  // gas even when the donor is at a local pressure minimum.
  auto rise = torch::zeros_like(_packed), fall = torch::zeros_like(_packed);
  for (auto const& dx : cached->face_offsets) {
    auto delta = (_gradient * dx).sum(1);
    rise = torch::maximum(rise, delta);
    fall = torch::maximum(fall, -delta);
  }
  auto limit = [](torch::Tensor const& peak, torch::Tensor const& room) {
    auto exceeds = peak > room;
    return torch::where(exceeds, room / torch::where(exceeds, peak, 1.), 1.);
  };
  auto factor = torch::minimum(limit(rise, _upper - _packed),
                               limit(fall, _packed - _lower));
  _gradient.mul_(factor.unsqueeze(1));
}

torch::Tensor CutCellReconstruction::evaluate(
    torch::Tensor const& points) const {
  auto const& ids = _stencil->cells;
  auto dx = (points.flatten(1).index_select(1, ids) - _stencil->positions)
                .to(_state.options());
  auto value = torch::clamp(_packed + (_gradient * dx).sum(1), _lower, _upper);
  auto out = _state.contiguous().clone();
  out.flatten(1).index_copy_(1, ids, value);
  return out;
}

torch::Tensor CutCellReconstruction::faces(torch::Tensor const& regular,
                                           int dim, int width) const {
  if (_mapped) return _mapped->faces(regular, dim);
  int d = 3 - dim, n = _state.size(dim);
  auto const& centroid = _geometry.face_centroid[d];
  auto left = evaluate(centroid.narrow(dim, 1, n)).roll(1, dim);
  auto right = evaluate(centroid.narrow(dim, 0, n));
  return torch::where(irregular_faces(dim, width), torch::stack({left, right}),
                      regular);
}

torch::Tensor CutCellReconstruction::irregular_faces(int dim, int width) const {
  int d = 3 - dim, n = _state.size(dim);
  auto irregular = _geometry.flags.ne(0);
  auto use = _geometry.face_fraction[d].narrow(dim - 1, 0, n).ne(1.);
  // The stencil for both sides spans the face, donor cells i-1 and i.
  for (int offset = 1 - width; offset <= width; ++offset)
    use.logical_or_(irregular.roll(offset, dim - 1));
  return use;
}

torch::Tensor CutCellReconstruction::wall_gradient(
    int row, const torch::Tensor& cells) const {
  // Every active Cartesian wall cell belongs to the sorted reconstruction
  // stencil.
  return _gradient[row].index_select(
      1, torch::searchsorted(_stencil->cells, cells));
}

torch::Tensor CutCellReconstruction::wall_state() const {
  return _mapped ? _mapped->wall() : evaluate(_geometry.wall_centroid);
}

// the static face gauge: the mean pressure0 of the two cells beside each face
// along `axis` (the first face repeats the first cell)
static torch::Tensor static_face_gauge(torch::Tensor const& p0, int axis) {
  int n = p0.size(axis);
  auto below =
      torch::cat({p0.narrow(axis, 0, 1), p0.narrow(axis, 0, n - 1)}, axis);
  return 0.5 * (p0 + below);
}

void record_face_sizes(HydroImpl const& hydro, EfStatus::Floor f, int dim,
                       int64_t lo, torch::Tensor const& mask,
                       torch::Tensor const& change, torch::Tensor const& cells,
                       torch::Tensor const& density, torch::Tensor const& value,
                       torch::Tensor const& face, int side) {
  if (!hydro.pmb || !hydro.pmb->pefs || hydro.rk_stage < 0) return;
  if (mask.is_cpu() && !mask.any().item<bool>()) return;
  int64_t n = mask.size(mask.dim() - 4 + dim);
  auto beside = [&](torch::Tensor const& x) {
    auto a = x.abs();
    return torch::minimum(a.narrow(dim - 1, lo - 1, n),
                          a.narrow(dim - 1, lo, n));
  };
  auto volume =
      hydro.pmb->pcoord->cell_volume_as(density).expand_as(density).narrow(
          dim - 1, lo, n);
  auto scale = cells.defined() ? beside(cells) : torch::ones_like(volume);
  auto weight = cells.defined() ? volume : volume * beside(density);
  hydro.pmb->pefs->floor_sizes(f, hydro.rk_stage + 1, mask, mask, change, scale,
                               weight);
  // a mass fraction as a partial density, with the face's own density
  bool y = f == EfStatus::kFloorFaceSpecies;
  hydro.pmb->pefs->floor_cells(f, hydro.rk_stage + 1, 3 * dim + side + 1, mask,
                               y ? change * face : change,
                               y ? value * face : value, face);
}

void post_face_floors(ReconstructImpl const& recon, RegisterMonitor& monitor,
                      int dim, torch::Tensor const& density,
                      torch::Tensor const& pressure) {
  // one mask per floor that ran: the monitor reduces the stage's masks
  // together at its flush
  static char const* const names[] = {"face_floor.rho", "face_floor.p",
                                      "face_floor.species"};
  int64_t lo = recon.pinterp1->stencils() / 2 + 1;  // il of the forward
  for (auto const& [row, mask, change, before] : recon.floored) {
    monitor.count(names[row], mask);
    record_face_sizes(*recon.phydro,
                      row == 0   ? EfStatus::kFloorFaceDensity
                      : row == 1 ? EfStatus::kFloorFacePressure
                                 : EfStatus::kFloorFaceSpecies,
                      dim, lo, mask, change,
                      row == 0   ? density
                      : row == 1 ? pressure
                                 : torch::Tensor(),
                      density, before, recon.floored_density);
  }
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
  if (hydro.options->perturbation() && perturb) {
    // static column (CANOE-77): rho', u, p' along the sweep; the row's
    // reference is the face background, its density the face total
    auto wp = w.clone();
    wp[IDN] = perturb->density_delta, wp[IPR] = perturb->pressure_delta;
    auto lr = recon->forward(wp, dim, /*floor=*/false);
    auto c = hydro.column_cells_as(w);
    lr.select(1, IDN) += c[0].view({1, 1, -1});
    background = c[1].view({1, 1, -1}).expand_as(w[IPR]).contiguous();
    return lr;
  }
  auto const* conv = dim == DIM1 ? nullptr : hydro.conversion4();
  auto const& in = conv ? conv->horizontal_input(w) : w;
  if (!hydro.fp32() || !perturb) {
    auto lr = recon->forward(in, dim);
    post_face_floors(*recon, monitor, dim, in[IDN],
                     in.size(0) > IPR ? in[IPR] : torch::Tensor());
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
  post_face_floors(*recon, monitor, dim, in[IDN], {});
  // FaceFloor on the FP32 split path: the total face states this path
  // floors itself, on the faces the reconstruction computes (counted with
  // dynamics/face-event-counts only)
  // face: the total density on the faces of x; side as in record_face_sizes
  auto count_floor = [&](char const* name, torch::Tensor const& x, double floor,
                         int axis, torch::Tensor const& face, int side) {
    if (!hydro.options->face_event_counts()) return;
    int ng = recon->pinterp1->stencils() / 2 + 1;
    int64_t n = x.size(axis);
    int64_t il = ng, iu = n - ng;
    // The configured floor is a double. A scalar comparison on a float
    // tensor rounds it to float, so round the strict upper bound upward.
    if (x.scalar_type() == torch::kFloat32 && static_cast<float>(floor) < floor)
      floor = std::nextafter(static_cast<float>(floor),
                             std::numeric_limits<float>::infinity());
    int64_t nf = std::min<int64_t>(iu + 2, n) - il;
    auto mask = (x < floor).narrow(axis, il, nf);
    monitor.count(name, mask);
    bool rho = std::string(name) == "face_floor.rho";
    record_face_sizes(
        hydro, rho ? EfStatus::kFloorFaceDensity : EfStatus::kFloorFacePressure,
        dim, il, mask, (floor - x).narrow(axis, il, nf),
        rho ? in[IDN] : perturb->pressure0 + perturb->pressure_delta, in[IDN],
        x.narrow(axis, il, nf), face.narrow(axis, il, nf), side);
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
                dim, lr.select(1, IDN), -1);
    pressure.clamp_min_(hydro.peos->options->pressure_floor());
    if (total_pressure) {
      *total_pressure = pressure;
    } else {
      background = static_face_gauge(perturb->pressure0, dim - 1);
      lr.select(1, IPR).copy_(pressure - background);
    }
    count_floor("face_floor.rho", lr.select(1, IDN),
                hydro.peos->options->density_floor(), dim, lr.select(1, IDN),
                -1);
    lr.select(1, IDN).clamp_min_(hydro.peos->options->density_floor());
    return lr;
  }
  lr = lr.to(torch::kFloat64);
  for (int side : {ILT, IRT}) {
    lr[side][IPR] += gauge;
    count_floor("face_floor.p", lr[side][IPR],
                hydro.peos->options->pressure_floor(), dim - 1, lr[side][IDN],
                side);
    count_floor("face_floor.rho", lr[side][IDN],
                hydro.peos->options->density_floor(), dim - 1, lr[side][IDN],
                side);
    lr[side][IPR].clamp_min_(hydro.peos->options->pressure_floor());
    lr[side][IDN].clamp_min_(hydro.peos->options->density_floor());
  }
  return lr;
}

void riemann_solve(HydroImpl& hydro, torch::Tensor lr, int dim,
                   torch::Tensor flux, torch::Tensor face_pressure,
                   torch::Tensor& background,
                   IdealMoistPerturbations const* perturb,
                   torch::Tensor central, torch::Tensor u_eff,
                   torch::Tensor face_departure) {
  // the solve's events (C5): hllc's clamped contact pressure, roe's LLF
  auto post_events = [&] {
    post_riemann_events(*hydro.priemann, hydro.flux_register().monitor());
  };
  if (auto g = hydro.pmb->eb_geometry(); g && g->panel >= 0) {
    TORCH_CHECK(!u_eff.defined(),
                "the energy split is not on the cubed-sphere panel path");
    sphere_riemann(hydro, lr, dim, flux, face_pressure, central);
    post_events();
    return;
  }
  TORCH_CHECK(!u_eff.defined() || perturb,
              "the energy split is a split-path solve");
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
                                        face_pressure, central, u_eff);
  post_events();
  // Public face pressure and all implicit/energy consumers keep TOTALS; the
  // sphere's radial metric reads the departure itself (lane 5, L5.3)
  if (face_departure.defined()) face_departure.copy_(face_pressure);
  if (face_pressure.defined() && face_pressure.numel())
    face_pressure += background;
}

void solve_faces(HydroImpl& hydro, FaceDir const& dir,
                 torch::Tensor const& faces,
                 IdealMoistPerturbations const* perturb,
                 torch::Tensor& background, bool central,
                 FaceHook const& before_solve) {
  auto wlr = faces;
  if (dir.disabled) return;
  if (before_solve) before_solve(wlr, dir.dim);
  int d = 4 - dir.dim;
  auto& reg = hydro.flux_register();
  // riemann.central@d, kept for A until the next stage (R-2, C5)
  riemann_solve(hydro, wlr, dir.dim, reg.slot(d, "riemann"), torch::Tensor(),
                background, perturb,
                central ? reg.part_slot(d, "riemann.central") : torch::Tensor(),
                hydro.energy_split() ? hydro.u_eff(dir.dim) : torch::Tensor());
  reg.post_slot(d, "riemann");
}

}  // namespace snap
