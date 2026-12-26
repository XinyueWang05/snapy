#include <kintera/utils/format.hpp>

// C/C++
#include <algorithm>
#include <cstdlib>
#include <optional>

// snap
#include <snap/snap.h>

#include <snap/coord/x1_centroid.hpp>
#include <snap/eb/geometry.hpp>
#include <snap/implicit/implicit_dispatch.hpp>
#include <snap/layout/exchange.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/sedimentation/sed_hydro_dispatch.hpp>
#include <snap/utils/log.hpp>

#include "../eos/ideal_moist.hpp"
#include "gravity_work_radial.hpp"
#include "hydro.hpp"
#include "hydro_dispatch.hpp"

namespace snap {
HydroImpl::HydroImpl(const HydroOptions& options_, torch::nn::Module* p)
    : options(options_) {
  pmb = dynamic_cast<MeshBlockImpl const*>(p);
  reset();
}

void HydroImpl::reset() {
  _forcing_work = torch::Tensor();
  TORCH_CHECK(pmb, "[Hydro] Parent MeshBlock is null");
  check_net_flux(*pmb, *options);
  TORCH_CHECK(
      options->conversion_order() == 2 || options->conversion_order() == 4,
      "[Hydro] dynamics/conversion-order must be 2 or 4, got ",
      options->conversion_order());
  TORCH_CHECK(options->precision() == "float64" || fp32(),
              "dynamics/precision must be float64 or float32");
  // conserve-axial-momentum: lane A's consumer makes the mode's refusals
  paam = std::make_shared<AxialMomentum>(this);
  TORCH_CHECK(!fp32() || (options->eos()->type() == "ideal-moist" &&
                          (options->riemann()->type() == "hllc" ||
                           (options->perturbation() &&
                            options->riemann()->type() == "lmars"))),
              "dynamics/precision float32 requires ideal-moist and HLLC "
              "or LMARS with dynamics/perturbation");

  // consistent-temperature closure (#494 study, part 3): shown for the
  // explicit vertical step only; with the column solve (implicit-scheme != 0)
  // it is not yet consistent with the solve's linearisation and gives
  // kelvin-size errors at a slow drift with gravity, so it refuses rather
  // than fail silently (study thread, 2026-12-25). The net-flux solve
  // (integration/vic-net-flux) is designed with it; check_net_flux has then
  // required the closure, at speed gate 0
  bool net_flux = options->icorr() && options->icorr()->net_flux_on();
  for (auto const& recon : {options->recon1(), options->recon23()}) {
    TORCH_CHECK(
        !(recon && recon->consistent_temperature() && options->icorr() &&
          options->icorr()->scheme() != 0 && !net_flux),
        "[Hydro] dynamics/reconstruct consistent-temperature requires "
        "integration/implicit-scheme 0 (explicit vertical step); the "
        "closure with the column solve is not yet designed");
    // the split (perturbation) faces carry p' about pressure_base1, not the
    // total pressure the closure's temperature needs
    TORCH_CHECK(
        !(recon && recon->consistent_temperature() && options->perturbation()),
        "[Hydro] dynamics/reconstruct consistent-temperature is not "
        "available with dynamics/perturbation");
    // the split flux keeps p' about pressure_base on the faces too, and the
    // narrowed FP32 state carries no cell temperature: refuse rather than
    // ignore the key
    TORCH_CHECK(!(recon && recon->consistent_temperature() &&
                  options->perturbation_flux()),
                "[Hydro] dynamics/reconstruct consistent-temperature is not "
                "available with dynamics/perturbation-flux");
    TORCH_CHECK(!(recon && recon->consistent_temperature() && fp32()),
                "[Hydro] dynamics/reconstruct consistent-temperature requires "
                "dynamics/precision float64");
  }

  //// ---- (1) set up equation-of-state model ---- ////
  peos = EquationOfStateImpl::create(options->eos(), this);
  // x1 mass-flux w (#355's gate): needs the EOS type and the grid
  px1m = std::make_shared<X1Momentum>(this);
  if (options->verbose()) {
    SINFO(Hydro) << "EOS type: " << peos->options->type() << "\n";
  }

  //// ---- (3) set up reconstruction-x1 model ---- ////
  precon1 = ReconstructImpl::create(options->recon1(), this, "recon1");
  if (pmb->pcoord) {
    // SNAP_X1_CENTROID_EXACT hands this module plain means (hydro_forward.cpp)
    auto x1f =
        pmb->pcoord->x1_row_faces(options->recon1()->interp()->type(), true);
    if (x1f.defined()) precon1->set_x1_faces(x1f);
  }
  if (options->verbose()) {
    SINFO(Hydro) << "Reconstruction-x1 type: "
                 << precon1->pinterp1->options->type() << "\n";
  }

  //// ---- (4) set up reconstruction-x23 model ---- ////
  precon23 = ReconstructImpl::create(options->recon23(), this, "recon23");
  if (options->verbose()) {
    SINFO(Hydro) << "Reconstruction-x2/x3 type: "
                 << precon23->pinterp1->options->type() << "\n";
  }

  //// ---- (5) set up riemann-solver model ---- ////
  priemann = RiemannSolverImpl::create(options->riemann(), this);
  if (options->verbose()) {
    SINFO(Hydro) << "Riemann solver type: " << priemann->options->type()
                 << "\n";
  }

  if (options->grav() && options->grav()->grav1() != 0.) {
    // the corrected PE needs a single-valued potential; -grav1 * x1 jumps at
    // a periodic x1 face: warn, no change. The layout's x1 wrap is read from
    // its topology: a Python bfuncs() call clears the names.
    auto const& nm = pmb->options->bcnames();
    bool periodic_x1 = pmb->options->layout()->periodic_z();
    for (int f : {0, 1})
      periodic_x1 = periodic_x1 || (f < static_cast<int>(nm.size()) &&
                                    nm[f].compare(0, 8, "periodic") == 0);
    if (periodic_x1)
      TORCH_WARN_ONCE(
          "x1 gravity with periodic x1: -grav1*x1 jumps at the "
          "periodic face, so the corrected PE its work books is not defined "
          "there; use x1 walls");
    // the corrected-PE work has no form on other grids: plain face work there
    if (pmb->pcoord) {
      auto const& type = pmb->pcoord->options->type();
      if (x1_measure(type) == X1Measure::none)
        TORCH_WARN_ONCE("the corrected-PE gravity work has no form on a '",
                        type, "' grid: it books the plain face work there");
    }
    // the conversion-order 4 resolution flag (wb_ref4.cpp) reads scan pressures
    // three cells away, so x1 seam sides agree only with nghost >= 3;
    // SNAP_X1_CENTROID_EXACT keeps the requirement it had while it switched
    // that flag on
    if ((x1_centroid_exact_enabled() || options->conversion_order() == 4) &&
        pmb->pcoord) {
      int ng = pmb->pcoord->options->nghost();
      TORCH_CHECK(ng >= 3,
                  "SNAP_X1_CENTROID_EXACT (or dynamics/conversion-order 4) "
                  "needs nghost >= 3, got ",
                  ng);
    }
    // the one-sided rho_1 at a wall spans three cells: fewer reads the ghost
    if (x1_mass_covariance() && pmb->pcoord) {
      int nx1 = pmb->pcoord->options->nx1();
      TORCH_CHECK(nx1 >= 3,
                  "dynamics/x1-mass-covariance needs at least 3 x1 cells "
                  "per block, got ",
                  nx1, "; set it to false");
    }
  }

  if (options->perturbation()) {
    std::string const why = "dynamics: perturbation is refused: ";
    TORCH_CHECK(options->refcol(), why,
                "it needs a reference column (CANOE-77), set as "
                "dynamics/reference-column (pressure plus temperature or "
                "potential-temperature against height) or passed by the "
                "problem setup; it is never sampled from the initial state");
    TORCH_CHECK(
        !options->anomaly() && !options->perturbation_flux(), why,
        "it replaces dynamics/anomaly and perturbation-flux; unset them");
    auto const& eos = options->eos()->type();
    auto const& rs = options->riemann()->type();
    TORCH_CHECK(eos == "ideal-gas" || eos == "ideal-moist", why,
                "it needs the ideal-gas or ideal-moist equation of state");
    TORCH_CHECK(rs == "lmars" || rs == "hllc", why,
                "it needs the lmars or hllc riemann solver");
    TORCH_CHECK(options->conversion_order() == 2, why,
                "conversion-order 4 is not covered");
    auto const geom = pmb->pcoord ? pmb->pcoord->options->type() : "cartesian";
    TORCH_CHECK(geom == "cartesian" || geom == "gnomonic-equiangle", why,
                "it covers Cartesian grids and the gnomonic-equiangle cubed "
                "sphere only, got '",
                geom, "'");
    if (geom == "gnomonic-equiangle") {  // lane 5 (#436, #419 L5.5)
      TORCH_CHECK(pmb->options->layout()->is_cubed_sphere(), why,
                  "gnomonic-equiangle needs the cubed-sphere layout, got '",
                  pmb->options->layout()->type(), "'");
      TORCH_CHECK(pmb->pcoord->options->nx1() > 1, why,
                  "every block needs nx1 > 1 on the sphere (the radial "
                  "face-pressure form), got nx1 = 1 in this block");
      TORCH_CHECK(options->conserve_axial_momentum() == "off", why,
                  "conserve-axial-momentum ",
                  options->conserve_axial_momentum(),
                  " is not covered on the sphere (#400, CANOE-84); set off");
    }
    TORCH_CHECK(
        options->grav() && options->grav()->grav1() < 0. &&
            options->grav()->grav2() == 0. && options->grav()->grav3() == 0.,
        why, "it needs gravity along -x1 only (const-gravity grav1 < 0)");
  }

  if (fp32_phase()) {
    auto const& th = options->eos()->thermo();
    TORCH_CHECK(fp32_perturbation() && th && th->reactions().size() == 1,
                "dynamics: phase-precision float32 is refused: it needs "
                "dynamics.perturbation with precision: float32 and one "
                "vapor-cloud reaction");
  }

  //// ---- (5b) anomaly storage (fp32 roadmap, Step 1) ---- ////
  if (anomaly()) {
    TORCH_CHECK(
        options->perturbation() || options->eos()->type() == "ideal-moist",
        "dynamics: anomaly is implemented for the ideal-moist "
        "equation of state only, got '",
        options->eos()->type(), "'; unset it (or SNAP_ANOMALY)");
    TORCH_CHECK(
        !pmb->pcoord || pmb->pcoord->options->type() == "cartesian" ||
            pmb->pcoord->options->type() == "gnomonic-equiangle",
        "anomaly storage requires Cartesian or gnomonic-equiangle geometry");
    pref = register_module("ref", Fp64Store());
  }

  if (options->perturbation_flux()) {
    TORCH_CHECK(options->anomaly() && options->riemann()->type() == "hllc",
                "dynamics/perturbation-flux requires anomaly storage and HLLC");
  }

  //// ---- (6) set up implicit solver ---- ////
  if (options->icorr()) {
    picorr = ImplicitHydroImpl::create(options->icorr(), this);
    if (options->verbose()) {
      SINFO(Hydro) << "Implicit correction type: " << picorr->options->type()
                   << "\n";
    }
  }

  //// ---- (7) set up sedimentation ---- ////
  if (options->sed() != nullptr) {
    psed = SedHydroImpl::create(options->sed(), this);
    if (options->verbose()) {
      SINFO(Hydro) << "Sedimentation particle ids: "
                   << fmt::format("{}", psed->options->sedvel()->particle_ids())
                   << "\n";
    }
  }

  //// ---- (8) set up forcings ---- ////
  auto forcing_names = _register_forcings_module();
  if (options->verbose()) {
    SINFO(Hydro) << "Forcings: " << fmt::format("{}", forcing_names) << "\n";
  }

  //// ---- (10) populate buffers ---- ////
  int nc1 = pmb->options->coord()->nc1();
  int nc2 = pmb->options->coord()->nc2();
  int nc3 = pmb->options->coord()->nc3();
  int nvar = peos->nvar();

  // the flux register (R-1): F1/F2/F3 are its stage totals T_d, so every
  // producer still writes them in place; the monitor's tensors are buffers
  // too, so module moves and clones reach them
  RegisterRequest req;
  // EF's names (EF.rst section 4, R.rst 4.5): EfStatus's slots (EF-2) move
  // to the monitor in R-1's second part; nothing writes these yet
  req.counters = {"ef.floor_patch",    "ef.nan",      "ef.vapor_fail",
                  "ef.heat_capacity",  "ef.pos_hits", "ef.pos_severe",
                  "ef.scalar_pos_hits"};
  // C's FaceFloor counts (C.rst 3.7; names adopted in R.rst 2.6): faces a
  // floor changed, which register counts, not flux
  for (auto name : {"face_floor.rho", "face_floor.p", "face_floor.species",
                    "riemann.pstar_clamp", "riemann.llf"})
    req.counters.push_back(name);
  // K's names (K.rst 3.2): the ThermoY counter's rows 1-2, posted once per
  // step by MeshBlock after the saturation adjustment (K2)
  req.counters.push_back("thermo.temp_solve");
  req.counters.push_back("thermo.pres_solve");
  // V3 I-6: the retried columns (R.rst 4.5), last, so the counters above
  // keep their indices
  req.counters.push_back("implicit.fp64_columns");
  req.minima = {"ef.pos_min"};
  // V3 I-5: lane I's cause (R.rst 4.5), the only one flagged here; the EOS
  // causes reach check_redo through the EOS status, not the register
  req.retry = {"implicit.column", "eb.inadmissible"};
  // conserve-axial-momentum exact: A's riemann.central on the x2/x3 faces
  // (R-2), kept until the next stage
  paam->request(req);
  // ruling A-ph3.radial_step_field: radial conduction posts its split halves
  // with post_split, which needs the x1 step field
  if (pdiffusion && pdiffusion->options->implicit_radial() &&
      pdiffusion->options->kappa_iso() != 0.)
    req.step_field.push_back(1);
  // R-5: lane I's kept x1 parts, posted by the implicit solve (I-4)
  if (picorr && nc1 > 1)
    for (auto const* key :
         {"vic.mass_total@1", "vic.mass_dry@1", "vic.momentum_t@1"})
      req.keep.push_back(key);
  // R-5: the scalars' dry-mass flux, row IDN of each total as limit ends
  // (R.rst 4.2 EF c); hydro requests it, the Scalar module does not exist yet
  auto sopts = pmb->options->scalar();
  if (sopts && sopts->nvar() > 0) {
    std::array<int, 3> nc = {nc1, nc2, nc3};
    for (int d = 1; d <= 3; ++d)
      if (nc[d - 1] > 1)
        req.keep.push_back("mass.dry.limited@" + std::to_string(d));
  }
  // R-4's coordinate reset: replace and apply_prescribed (S step (4)) book
  // with the face areas A_f; kFlux is float32 under precision float32, else
  // float64, as before
  freg.reset(pmb->pcoord.get(),
             PrecisionPolicy(options->precision(), torch::kCPU, "auto",
                             options->perturbation()),
             nvar, req);
  _flux1 = register_buffer("F1", freg.totals()[0]);
  _flux2 = register_buffer("F2", freg.totals()[1]);
  _flux3 = register_buffer("F3", freg.totals()[2]);
  register_buffer("monitor_counters", freg.monitor().counters);
  register_buffer("monitor_minima", freg.monitor().minima);
  register_buffer("monitor_retry", freg.monitor().retry_flags);
  for (auto& [key, part] : freg.parts()) {  // "riemann.central@2" -> K_..._2
    std::string name = "K_" + key;
    std::replace(name.begin(), name.end(), '.', '_');
    std::replace(name.begin(), name.end(), '@', '_');
    register_buffer(name, part);
  }
  _face_pressure1 = register_buffer(
      "P1", nc1 > 1 ? torch::zeros({nc3, nc2, nc1}, fp32_perturbation()
                                                        ? torch::kFloat32
                                                        : torch::kFloat64)
                    : torch::Tensor());

  _div = register_buffer("D",
                         torch::zeros({nvar, nc3, nc2, nc1}, torch::kFloat64));

  // lane 2 (b), CANOE-136: the energy split on the dry FP32 split path
  // (energy_split()); U1/U2/U3 are the kernels' u_eff rows, FP64
  auto* moist = dynamic_cast<IdealMoistImpl*>(peos.get());
  auto layout = pmb->options->layout();
  _energy_split = fp32_perturbation() && moist && nvar == ICY &&
                  (priemann->kind == RiemannKind::hllc ||
                   priemann->kind == RiemannKind::lmars) &&
                  !(layout && layout->is_cubed_sphere());
  _ueff1 = _ueff2 = _ueff3 = torch::Tensor();
  _eref_factor = 0.;
  if (_energy_split) {
    double g = moist->gammad_(moist->pthermo->options->cref_R()[0]);
    _eref_factor = g / (g - 1.);
    auto face = [&](int n) {
      return n > 1 ? torch::zeros({nc3, nc2, nc1}, torch::kFloat64)
                   : torch::Tensor();
    };
    _ueff1 = register_buffer("U1", face(nc1));
    _ueff2 = register_buffer("U2", face(nc2));
    _ueff3 = register_buffer("U3", face(nc3));
  }

  // the positivity meters live in the block's EfStatus; the buffers are the
  // same tensors, so they keep their names and move with Module::to
  auto& status = *pmb->pefs;
  register_buffer(
      "positivity_hits",
      status.bind(EfStatus::kPosHits, torch::zeros({1}, torch::kInt64)));
  register_buffer(
      "positivity_severe",
      status.bind(EfStatus::kPosSevere, torch::zeros({1}, torch::kInt64)));
  register_buffer(
      "positivity_min",
      status.bind(EfStatus::kPosMin, torch::ones({1}, torch::kFloat64)));
  if (options->conversion_order() == 4)
    register_buffer(
        "conversion_trips",
        status.bind(EfStatus::kConvTrips, torch::zeros({1}, torch::kInt64)));
  register_buffer("lim_cut", status.bind(EfStatus::kLimCut,
                                         torch::zeros({1}, torch::kFloat64)));
  register_buffer("lim_flux", status.bind(EfStatus::kLimFlux,
                                          torch::zeros({1}, torch::kFloat64)));
}

torch::Tensor HydroImpl::positivity_hits() const {
  return pmb->pefs->slot(EfStatus::kPosHits);
}
torch::Tensor HydroImpl::positivity_severe() const {
  return pmb->pefs->slot(EfStatus::kPosSevere);
}
torch::Tensor HydroImpl::positivity_min() const {
  return pmb->pefs->slot(EfStatus::kPosMin);
}
torch::Tensor HydroImpl::lim_cut() const {
  return pmb->pefs->slot(EfStatus::kLimCut);
}
torch::Tensor HydroImpl::lim_flux() const {
  return pmb->pefs->slot(EfStatus::kLimFlux);
}

bool HydroImpl::is_x1_wall(int f) const {
  // a boundary function that is not a periodic copy (S step (2): FaceKind)
  auto k = Exchange(pmb).kind(f);
  return k == FaceKind::wall || k == FaceKind::outflow || k == FaceKind::custom;
}

void HydroImpl::_check_stretched_x1(torch::Tensor const& u) const {
  auto pcoord = pmb->pcoord;
  if (!pcoord || !pcoord->options->stretched_x1()) return;
  TORCH_CHECK(u.device().type() != torch::kMPS,
              "a stretched x1 (geometry/x1f or cells/x1rat) is not supported "
              "on MPS (#280); run it on CPU or CUDA");
  auto const& bf = pmb->options->bfuncs();
  bool wrap = pmb->options->layout() && pmb->options->layout()->periodic_z();
  for (int f : {0, 1}) {
    bool phys = pmb->options->is_physical_boundary(0, 0, f == 0 ? -1 : 1);
    TORCH_CHECK(
        !wrap && (!phys || is_reflecting(bf[f])),
        "a stretched x1 (geometry/x1f or cells/x1rat) needs reflecting ",
        "x1 boundaries (#280): its ghost faces mirror the interior ",
        "widths; the x1-", f == 0 ? "inner" : "outer",
        " boundary is not reflecting");
  }
}

bool HydroImpl::radial_exact_work() const {
  auto g = options->grav();
  auto const& type = pmb->pcoord->options->type();
  return g && g->grav1() != 0. && x1_measure(type) != X1Measure::none;
}

std::pair<int, int> HydroImpl::x1_neighbors() const {
  return Exchange(pmb).x1_neighbors();
}

double HydroImpl::max_time_step(torch::Tensor w) const {
  auto sub3 = pmb->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));

  auto cs = peos->sound_speed(w);

  if (auto eb = pmb->eb_geometry()) {
    auto covered = eb->volume_fraction.eq(0).to(w.device());
    w = torch::where(covered.unsqueeze(0), 0., w);
    cs = torch::where(covered, 0., cs);
  }

  auto dt_min = torch::tensor({1.e9, 1.e9, 1.e9},
                              torch::dtype(w.dtype()).device(w.device()));

  auto icorr = options->icorr();

  if (icorr) {
    auto adv = pmb->pintg->options->cfl() / icorr->advection_cfl();
    if (cs.size(2) > 1) {
      auto denom1 =
          (!(icorr->scheme() & 1) || (cs.size(0) == 1 && cs.size(1) == 1))
              ? (w[IVX].abs() + cs)
              : w[IVX].abs() * adv;
      dt_min[0] = (pmb->pcoord->center_width1() / denom1).index(sub3).min();
    }

    if (cs.size(1) > 1) {
      auto denom2 = (!((icorr->scheme() >> 1) & 1)) ? (w[IVY].abs() + cs)
                                                    : w[IVY].abs() * adv;
      dt_min[1] = (pmb->pcoord->center_width2() / denom2).index(sub3).min();
    }

    if (cs.size(0) > 1) {
      auto denom3 = (!((icorr->scheme() >> 2) & 1)) ? (w[IVZ].abs() + cs)
                                                    : w[IVZ].abs() * adv;
      dt_min[2] = (pmb->pcoord->center_width3() / denom3).index(sub3).min();
    }

    // A horizontal wind that jumps by more than cs across an x1 face
    if (icorr->shear_cfl() > 0. && cs.size(2) > 1) {
      auto n1 = cs.size(2);
      auto csf = 0.5 * (cs.slice(2, 0, n1 - 1) + cs.slice(2, 1, n1));
      auto scale = icorr->shear_cfl() / pmb->pintg->options->cfl();
      auto face_bound = [&](int iv, torch::Tensor width) {
        auto lo = w[iv].slice(2, 0, n1 - 1);
        auto hi = w[iv].slice(2, 1, n1);
        auto prod = (lo.abs() * hi.abs()).clamp_min(1.e-30);
        auto dts = scale * csf * width.slice(2, 0, n1 - 1) / prod;
        auto shear = (hi - lo).abs() >= csf;
        if (auto eb = pmb->eb_geometry()) {
          // A closed aperture transports no shear. Two covered neighbors
          // would otherwise give csf == dts == 0 and stop the time step.
          auto open =
              eb->face_fraction[0].narrow(-1, 1, n1 - 1).to(w.device()) > 0.;
          shear.logical_and_(open);
        }
        return torch::where(shear, dts, 1.e9).index(sub3).min();
      };
      if (cs.size(1) > 1) {
        dt_min[0] = torch::minimum(
            dt_min[0], face_bound(IVY, pmb->pcoord->center_width2()));
      }
      if (cs.size(0) > 1) {
        dt_min[0] = torch::minimum(
            dt_min[0], face_bound(IVZ, pmb->pcoord->center_width3()));
      }
    }
  } else {
    if (cs.size(2) > 1) {
      dt_min[0] = (pmb->pcoord->center_width1() / (w[IVX].abs() + cs))
                      .index(sub3)
                      .min();
    }

    if (cs.size(1) > 1) {
      dt_min[1] = (pmb->pcoord->center_width2() / (w[IVY].abs() + cs))
                      .index(sub3)
                      .min();
    }

    if (cs.size(0) > 1) {
      dt_min[2] = (pmb->pcoord->center_width3() / (w[IVZ].abs() + cs))
                      .index(sub3)
                      .min();
    }
  }

  double dt = dt_min.min().item<double>();
  double source_dt = sources.max_time_step({w});
  if (options->acoustic_filter()) {
    // The block later multiplies by the requested acoustic CFL. Do not
    // spend that increase on explicit diffusion or particle transport.
    double cfl = pmb->pintg->options->cfl();
    double base = cs.size(0) > 1 && cs.size(1) > 1 ? .7 : .9;
    if (psed && psed->settles()) {
      auto speed = w[IVX].abs() + settling_speed_bound(*psed.ptr(), w);
      auto crossing = pmb->pcoord->center_width1() / speed;
      double settling_dt = crossing.index(sub3).min().item<double>();
      // Zero speed gives +infinity and leaves the step unrestricted.
      TORCH_CHECK(settling_dt > 0.,
                  "invalid particle crossing time for acoustic-filter");
      source_dt = std::min(source_dt, settling_dt);
    }
    if (cfl > base) source_dt *= base / cfl;
  }
  dt = std::min(dt, source_dt);
  return dt;
}

torch::Tensor HydroImpl::implicit_mass_correction() const {
  return picorr ? picorr->mass_correction() : torch::Tensor();
}

void HydroImpl::prepare_implicit(torch::Tensor const& w) {
  if (!picorr) return;
  // the policy's kImplicit row: the solve's dtype, and the FP64 retry's
  auto const& row = pmb->policy.row(Quantity::kImplicit);
  std::optional<torch::Dtype> retry;
  if (row.compute != row.storage && options->icorr()->fallback_fp64())
    retry = row.storage;
  picorr->prepare(w.device(), row.compute, w.sizes(), retry);
}

StepDt HydroImpl::_implicit_dt(StepDt dt) const {
  if (pmb->pintg->stages.size() < 3) return dt;
  if (rk_stage >= 0 && rk_stage < pmb->pintg->stages.size())
    return dt.scaled(pmb->pintg->stages[rk_stage].wght2());
  // Loud, but not fatal: some callers drive HydroImpl::forward directly
  // without the stage loop (tests/test_forcing.cpp), and those must keep
  // working. A silent full-dt operator would be wrong there, so say so.
  TORCH_WARN_ONCE(
      "[Hydro] rk_stage was not published before the implicit "
      "correction, so it is running with the FULL dt -- the operator "
      "this fix replaces. MeshBlockImpl::advance_local publishes it; a "
      "caller invoking HydroImpl::forward directly will see this.");
  return dt;
}

torch::Tensor HydroImpl::_apply_implicit_correction(torch::Tensor& du,
                                                    torch::Tensor const& w,
                                                    StepDt dt, StepDt post_dt) {
  return _solve_increment(du, w, dt, post_dt, {});
}

void HydroImpl::carry_implicit_transfer(Variables const& vars,
                                        torch::Tensor& ds) const {
  auto mass_corr = implicit_mass_correction();
  if (!mass_corr.defined() || mass_corr.numel() == 0 || !vars.count("scalar_r"))
    return;
  auto pcoord = pmb->pcoord;
  // r is per dry air: move it with the clamped dry transfer, not total M
  auto M = mass_corr[IVY];  // slot IVX+(dir+1)%3 with dir == 0 (x1 only)
  auto r = vars.at("scalar_r");
  int nc1 = r.size(-1);
  // V3 S4: the shifted copies in one pad each, no zero fill
  auto r_below = torch::constant_pad_nd(r.slice(-1, 0, nc1 - 1), {1, 0});
  auto P = torch::where(M > 0., r_below, r) * M;
  // cap each donor at what it holds plus what it receives, as in
  // vic_constituent_column: the content is passed SIGNED, so a cell the
  // explicit update left short fills its shortfall from the inflow before it
  // passes anything on (the cut at zero is made inside donor_cap)
  auto held =
      ((vars.at("scalar_s") + ds) * pcoord->cell_volume()).to(P.options());
  at::native::donor_cap(P.device().type(), P, held, pcoord->il(), pcoord->iu());
  auto P_above = torch::zeros_like(P);
  P_above.slice(-1, 0, nc1 - 1) = P.slice(-1, 1, nc1);
  auto vol = pcoord->cell_volume();
  if (pmb->eb_geometry()) vol = torch::where(vol > 0., vol, 1.);
  ds.add_((P - P_above) / vol);
}

void HydroImpl::_add_filter_change(torch::Tensor const& w, torch::Tensor& du,
                                   torch::Tensor const& change,
                                   Variables const& vars, torch::Tensor& ds,
                                   StepDt dt) {
  // The filter changes the pressure after the column solve has set the
  // vertical momentum for the unfiltered one. Left like that, the mismatch
  // feeds gravity waves in a stratified column (#470). With X the solved
  // increment, F the filter and V the solve, take X + V(F(X) - X).
  auto first = picorr->correction().clone();
  std::vector<std::pair<torch::Tensor, torch::Tensor>> kept;
  for (auto const* part : {"vic.mass_total", "vic.mass_dry", "vic.momentum_t"})
    if (freg.keeps(1, part)) {
      auto t = freg.kept(1, part);
      kept.emplace_back(t, t.clone());
    }
  auto solved = change.clone();
  auto correction = _solve_increment(solved, w, _implicit_dt(dt), dt, du);
  du.add_(change).add_(correction);
  // the stage's kept transfers and its reported correction cover both solves
  for (auto& [t, before] : kept) t.add_(before);
  if (freg.total(1).defined()) freg.apply_prescribed(1);
  if (ds.defined()) carry_implicit_transfer(vars, ds);
  picorr->correction().add_(first);
}

torch::Tensor HydroImpl::_solve_increment(torch::Tensor& du,
                                          torch::Tensor const& w, StepDt dt,
                                          StepDt post_dt, torch::Tensor base) {
  if (!picorr) return torch::Tensor();
  // V3 I-4: the solve posts its face transfers into total(1), which the hydro
  // rewrites each stage, its flux on or off

  // Implicit x1 solve has no cross-rank coupling, so nb1 > 1 would silently
  // solve each rank's own sub-column. Full column <=> both x1 faces physical.
  TORCH_CHECK(pmb->options->is_physical_boundary(0, 0, -1) &&
                  pmb->options->is_physical_boundary(0, 0, 1),
              "[Hydro] implicit scheme requires nb1 = 1 (no x1 decomposition): "
              "the vertical solve has no cross-rank coupling.");

  auto destination = du;
  auto const& row = pmb->policy.row(Quantity::kImplicit);
  // a solve narrower than its FP64 stage (on MPS both rows are FP32)
  bool solve_float = row.compute != row.storage;
  TORCH_CHECK(
      !solve_float || (options->eos()->type() == "ideal-moist" &&
                       pmb->pcoord->options->type() == "cartesian"),
      "FP32 vertical implicit correction requires Cartesian ideal-moist");
  bool boundary = fp32() || solve_float;
  if (boundary) du = du.to(row.storage);
  du[IPR].sub_(peos->internal_energy_offset(du));
  if (base.defined()) {
    base = base.to(row.storage, /*non_blocking=*/false, /*copy=*/true);
    base[IPR].sub_(peos->internal_energy_offset(base));
  }
  auto base_as = [&](torch::Tensor const& t) {
    return base.defined() ? base.to(t.scalar_type()) : base;
  };
  torch::Tensor rhs_roundoff;
  auto rhs64 = solve_float ? du.clone() : torch::Tensor();
  if (solve_float) {
    auto narrow_rhs = du.to(torch::kFloat32);
    rhs_roundoff = du - narrow_rhs;
    du = narrow_rhs;
  }
  // A wide solve can receive an FP32 perturbation stage. Conversely,
  // block.to(float32) can narrow a block with the default FP64 policy.
  auto wi = w.to(du.scalar_type());
  auto correction = picorr->forward_stage(du, wi, peos->adiabatic_index(wi), dt,
                                          &freg, post_dt, {}, base_as(du));
  // V3 I-6: the predicated FP64 stage, always run with the FP32 solve and
  // its fallback: only the columns whose FP32 solve failed are solved again,
  // from rhs64 and wi64, and no host read decides it; the other columns keep
  // their FP32 solution
  torch::Tensor retry;
  if (solve_float && options->icorr()->fallback_fp64()) {
    retry = picorr->stage_failed();
    auto wi64 = w.to(rhs64.scalar_type());
    picorr->forward_stage(rhs64, wi64, peos->adiabatic_index(wi64), dt, &freg,
                          post_dt, retry, base_as(rhs64));
    correction = picorr->merge_fp64(retry);
    picorr->count_fp64_columns(retry);
    freg.monitor().count("implicit.fp64_columns", retry);
  }
  // V3 I-5: the column status OR after the whole-block FP64 fallback (until
  // I-6 retries per column); slot 5 of the redo still reads
  // solve_failed_tensor(), the same OR, until lane X reads retry_flags
  freg.monitor().flag_retry("implicit.column", picorr->status());
  // Restore energy offsets in FP64, then write the increment to state dtype.
  if (boundary) {
    du = du.to(row.storage);
    correction = correction.to(row.storage);
  }
  // Apply the narrow solver's change to the original FP64 explicit RHS.
  // The fallback already evolved that RHS directly in its retried columns.
  if (solve_float) du += rhs_roundoff;
  if (retry.defined())
    du = torch::where(retry.unsqueeze(0).unsqueeze(-1), rhs64, du);
  du[IPR].add_(peos->internal_energy_offset(du));
  correction[IPR].add_(peos->internal_energy_offset(correction));
  if (boundary) {
    destination.copy_(du);
    du = destination;
    return correction.to(du.options());
  }
  return correction;
}

void HydroImpl::_revise_x1inner_lr(torch::Tensor const& wl,
                                   torch::Tensor const& wr) {
  int is = pmb->pcoord->il();
  wl[IPR].narrow(-1, is, 1) = wr[IPR].narrow(-1, is, 1);
  wl[IDN].narrow(-1, is, 1) = wr[IDN].narrow(-1, is, 1);
}

void HydroImpl::_revise_x1outer_lr(torch::Tensor const& wl,
                                   torch::Tensor const& wr) {
  int ie = pmb->pcoord->iu();
  wr[IPR].narrow(-1, ie + 1, 1) = wl[IPR].narrow(-1, ie + 1, 1);
  wr[IDN].narrow(-1, ie + 1, 1) = wl[IDN].narrow(-1, ie + 1, 1);
}

ReferenceFaces HydroImpl::_hydro_ref_x1(ReferenceInput const& input) const {
  auto pcoord = pmb->pcoord;
  X1ReferenceConfig cfg;
  cfg.coord = pcoord.get();
  cfg.policy = &pmb->policy;
  cfg.phys_in = pmb->options->is_physical_boundary(0, 0, -1);
  cfg.phys_out = pmb->options->is_physical_boundary(0, 0, 1);
  cfg.wall_clamp = options->wb_wall_clamp();
  auto const& bf = pmb->options->bfuncs();
  for (int f : {0, 1})
    cfg.reflecting[f] = is_x1_wall(f) && is_reflecting(bf[f]);
  cfg.conversion_order = options->conversion_order();
  cfg.interp = options->recon1()->interp()->type();
  cfg.interp_x1_coeffs = precon1->pinterp1->has_x1_coeffs();
  ExchangeX1Link link(pmb);
  // downward magnitude (>0)
  return x1_reference_.evaluate(cfg, input, -options->grav()->grav1(), &link);
}

std::shared_ptr<HydroImpl> HydroImpl::create(HydroOptions const& opts,
                                             torch::nn::Module* p,
                                             std::string const& name) {
  TORCH_CHECK(p, "[Hydro] Parent module is null");
  TORCH_CHECK(opts, "[Hydro] Options pointer is null");

  return p->register_module(name, Hydro(opts, p));
}

/*void check_recon(torch::Tensor wlr, int nghost, int extend_x1, int extend_x2,
                 int extend_x3) {
  auto interior =
      get_interior(wlr.sizes(), nghost, extend_x1, extend_x2, extend_x3);

  int dim = extend_x1 == 1 ? 1 : (extend_x2 == 1 ? 2 : 3);
  TORCH_CHECK(wlr.index(interior).select(1, IDN).min().item<double>() > 0.,
              "Negative density detected after reconstruction in dimension ",
              dim);
  TORCH_CHECK(wlr.index(interior).select(1, IPR).min().item<double>() > 0.,
              "Negative pressure detected after reconstruction in dimension ",
              dim);
}

void check_eos(torch::Tensor w, int nghost) {
  auto interior = get_interior(w.sizes(), nghost);
  TORCH_CHECK(w.index(interior)[IDN].min().item<double>() > 0.,
              "Negative density detected after EOS. ",
              "Suggestions: 1) Reducting the CFL number;",
              " 2) Activate EOS limiter and set the density floor");
  TORCH_CHECK(w.index(interior)[IPR].min().item<double>() > 0.,
              "Negative pressure detected after EOS. ",
              "Suggestions: 1) Reducting the CFL number; ",
              " 2) Activate EOS limiter and set the pressure floor");
}*/

void HydroImpl::set_reference(torch::Tensor const& u_full) {
  TORCH_CHECK(pref, "Hydro::set_reference: anomaly mode is off");
  TORCH_CHECK(u_full.dim() == 4 && u_full.size(0) > IPR,
              "Hydro::set_reference: expected (nvar, n3, n2, n1), got ",
              u_full.sizes());
  auto idx =
      torch::tensor({static_cast<int64_t>(IDN), static_cast<int64_t>(IPR)},
                    torch::dtype(torch::kLong).device(u_full.device()));
  auto r = u_full.index_select(0, idx).to(torch::kFloat64);
  // a horizontally uniform reference is kept as one broadcast column; the
  // test is bit equality, so a column is used only when it changes nothing
  auto col = r.narrow(1, 0, 1).narrow(2, 0, 1);
  if (torch::equal(r, col.expand_as(r))) r = col;
  pref->set("u0", r);
  auto species =
      u_full.narrow(0, ICY, u_full.size(0) - ICY).to(torch::kFloat64);
  auto species_col = species.narrow(1, 0, 1).narrow(2, 0, 1);
  if (torch::equal(species, species_col.expand_as(species)))
    species = species_col;
  pref->set("species0", species);
  store_reference_rows();
}

void HydroImpl::store_reference_rows() {
  // u0 and species0 collapse to a column independently: cat them on their
  // common horizontal shape
  auto s = species_ref();
  if (!s.defined() || s.size(0) == 0) return;
  auto r = u_ref()[0].unsqueeze(0);
  int64_t n3 = std::max(r.size(1), s.size(1)),
          n2 = std::max(r.size(2), s.size(2));
  pref->set("rows0", torch::cat({r.expand({1, n3, n2, r.size(3)}),
                                 s.expand({s.size(0), n3, n2, s.size(3)})}));
}

torch::Tensor HydroImpl::u_ref_like(torch::Tensor const& u) const {
  TORCH_CHECK(has_reference(), "Hydro: no anomaly reference");
  auto r = fp32_perturbation() ? uref_cast_.get(u_ref(), u) : u_ref();
  TORCH_CHECK(u.dim() == 4 && u.size(0) > IPR && u.size(1) >= r.size(1) &&
                  (r.size(1) == 1 || u.size(1) == r.size(1)) &&
                  (r.size(2) == 1 || u.size(2) == r.size(2)) &&
                  u.size(3) == r.size(3),
              "Hydro: the anomaly reference ", r.sizes(),
              " needs a full-block state (nvar, n3, n2, n1), got ", u.sizes(),
              "; a sub-array cannot be converted with the anomaly keys");
  // Keep the master precision when reading totals, including dry_density().
  // In-place encoding helpers retain their destination dtype; callers that
  // need exact totals use total_u(), which promotes before addition.
  return r.expand({2, u.size(1), u.size(2), u.size(3)});
}

void HydroImpl::add_reference_(torch::Tensor u) const {
  if (!has_reference()) return;
  auto r = u_ref_like(u);
  u[IDN].add_(r[0]);
  u[IPR].add_(r[1]);
  if (species_departures(u))
    u.narrow(0, ICY, u.size(0) - ICY).add_(species_ref_as(u));
}

void HydroImpl::sub_reference_(torch::Tensor u) const {
  if (!has_reference()) return;
  auto r = u_ref_like(u);
  u[IDN].sub_(r[0]);
  u[IPR].sub_(r[1]);
  if (species_departures(u))
    u.narrow(0, ICY, u.size(0) - ICY).sub_(species_ref_as(u));
}

bool HydroImpl::species_departures(torch::Tensor const& u) const {
  // dynamics.perturbation (lane 3): rows ICY.. are rho_i - rho_i,h too
  if (!options->perturbation() || !has_reference() || u.size(0) <= ICY)
    return false;
  TORCH_CHECK(
      species_ref().defined() && species_ref().size(0) == u.size(0) - ICY,
      "dynamics: perturbation needs the reference species rows "
      "(hydro_ref_species); this reference has none");
  return true;
}

torch::Tensor HydroImpl::species_total(torch::Tensor const& u) const {
  int ny = u.size(0) - ICY;
  if (!species_departures(u)) return u.narrow(0, ICY, ny);
  // in the state's dtype, the reference cast once (FP64 state: exact FP64)
  return u.narrow(0, ICY, ny) + species_ref_as(u);
}

torch::Tensor HydroImpl::total_u(torch::Tensor const& u) const {
  if (!has_reference()) return u;
  // Promote BEFORE adding the background: casting the rounded total back to
  // double cannot recover the small increment retained by anomaly storage.
  auto t = u.scalar_type() == torch::kFloat32 && !fp32_perturbation()
               ? u.to(torch::kFloat64)
               : u.clone();
  add_reference_(t);
  return t;
}

}  // namespace snap
