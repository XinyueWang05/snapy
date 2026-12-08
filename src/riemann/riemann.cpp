// yaml
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <yaml-cpp/yaml.h>

// snap
#include <snap/snap.h>

#include <snap/coord/coordinate.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/input/check_keys.hpp>
#include <snap/mesh/meshblock.hpp>

#include "../eos/ideal_moist.hpp"
#include "riemann.hpp"

namespace snap {
void to_face_frame_(CoordinateImpl const& coord, int dim,
                    torch::Tensor const& wl, torch::Tensor const& wr) {
  switch (dim) {
    case 1:
      coord.prim2local3_(wl);
      coord.prim2local3_(wr);
      break;
    case 2:
      coord.prim2local2_(wl);
      coord.prim2local2_(wr);
      break;
    case 3:
      coord.prim2local1_(wl);
      coord.prim2local1_(wr);
      break;
    default:
      TORCH_CHECK(false, "Invalid dimension: ", dim);
  }
}

void to_global_frame_(CoordinateImpl const& coord, int dim,
                      torch::Tensor const& flx) {
  switch (dim) {
    case 1:
      coord.flux2global3_(flx);
      break;
    case 2:
      coord.flux2global2_(flx);
      break;
    case 3:
      coord.flux2global1_(flx);
      break;
    default:
      TORCH_CHECK(false, "Invalid dimension: ", dim);
  }
}

RiemannSolverOptions RiemannSolverOptionsImpl::from_yaml(
    std::string const& filename, std::string const& section) {
  auto op = RiemannSolverOptionsImpl::create();

  auto config = YAML::LoadFile(filename);
  if (!config[section]) return op;
  if (!config[section]["riemann-solver"]) return op;
  return from_yaml(config[section]["riemann-solver"],
                   section + "/riemann-solver");
}

RiemannSolverOptions RiemannSolverOptionsImpl::from_yaml(
    YAML::Node const& node, std::string const& path) {
  auto op = RiemannSolverOptionsImpl::create();
  check_keys(node, path, {"type", "dir"});

  // without the key: the type of create() (hllc), as for a deck with no
  // riemann-solver block
  op->type() = node["type"].as<std::string>(op->type());
  op->dir() = node["dir"].as<std::string>(op->dir());

  return op;
}

RiemannKind parse_riemann_kind(std::string const& type) {
  if (type == "hllc") return RiemannKind::hllc;
  if (type == "lmars") return RiemannKind::lmars;
  if (type == "roe") return RiemannKind::roe;
  if (type == "shallow-roe") return RiemannKind::shallow_roe;
  if (type == "upwind") return RiemannKind::upwind;
  if (type == "plume-roe") return RiemannKind::plume_roe;
  TORCH_CHECK(false, "RiemannSolver: unknown type " + type);
}

RiemannSolverImpl::RiemannSolverImpl(const RiemannSolverOptions& options_,
                                     torch::nn::Module* p)
    : RiemannSolverImpl(options_, parse_riemann_kind(options_->type()), p) {}

RiemannSolverImpl::RiemannSolverImpl(const RiemannSolverOptions& options_,
                                     RiemannKind kind_, torch::nn::Module* p)
    : options(options_), kind(kind_) {
  phydro = dynamic_cast<HydroImpl const*>(p);
  reset();
}

void RiemannSolverImpl::reset() {
  if (kind == RiemannKind::upwind) return;
  TORCH_CHECK(phydro, "[RiemannSolver] ", options->type(),
              ": parent Hydro is null");
  if (kind == RiemannKind::hllc || kind == RiemannKind::lmars) {
    auto pcoord = phydro->pmb->pcoord;

    // register buffers
    auto nc1 = pcoord->options->nc1();
    auto nc2 = pcoord->options->nc2();
    auto nc3 = pcoord->options->nc3();

    elr = register_buffer("elr",
                          torch::empty({2, nc3, nc2, nc1}, torch::kFloat64));
    clr = register_buffer("clr",
                          torch::empty({2, nc3, nc2, nc1}, torch::kFloat64));
    glr = register_buffer("glr",
                          torch::empty({2, nc3, nc2, nc1}, torch::kFloat64));
  } else if (kind == RiemannKind::shallow_roe) {
    auto pcoord = phydro->pmb->pcoord;
    if (pcoord->options->type() == "gnomonic-equiangle") {
      TORCH_CHECK(options->dir() == "yz",
                  "ShallowRoeSolver with GnomonicEquiangle coordinate "
                  "only supports options->dir() = 'yz' but got "
                  "options->dir() = ",
                  options->dir());
    }
  }
}

//! flux of the plume equations, w = [R, W, B, V] (lane-c-notes.md)
static void plume_flux(torch::Tensor& flx, torch::Tensor const& prim) {
  auto R = prim[0];
  auto W = prim[1];
  auto B = prim[2];
  auto V = prim[3];

  flx[0] = (1.0 - 1.0 / std::exp(1.0)) * R * R * W;
  flx[1] = 0.5 * R * R * W * V - 0.5 * R * R * R * V - 0.125 * R * R * V * V;
  flx[2] = 0.5 * R * R * B * W;
  flx[3] = 0.25 * R * R * R * V * W + 0.5 * R * R * R * R * W;
}

static torch::Tensor lax_friedrichs_flux(torch::Tensor const& priml,
                                         torch::Tensor const& primr,
                                         torch::Tensor const& csl,
                                         torch::Tensor const& csr) {
  auto flxl = torch::zeros_like(priml);
  auto flxr = torch::zeros_like(primr);

  plume_flux(flxl, priml);
  plume_flux(flxr, primr);

  auto alpha = torch::max(csl, csr);

  return 0.5 * (flxl + flxr) - 0.5 * alpha * (primr - priml);
}

torch::Tensor RiemannSolverImpl::forward(torch::Tensor wl, torch::Tensor wr,
                                         int dim, torch::Tensor vel_or_flux,
                                         torch::Tensor face_pressure,
                                         torch::Tensor central) {
  TORCH_CHECK(!central.defined() || (kind != RiemannKind::upwind &&
                                     kind != RiemannKind::plume_roe),
              "riemann.central is not defined for Riemann solver type ",
              options->type(), " (no hydro mass rows)");
  if (kind == RiemannKind::upwind) {
    TORCH_CHECK(
        !face_pressure.defined(),
        "Face-pressure output is not implemented for Riemann solver type ",
        options->type());
    auto ui = (vel_or_flux > 0).to(torch::kInt);
    return vel_or_flux * (ui * wl + (1 - ui) * wr);
  }

  if (kind == RiemannKind::plume_roe) {
    TORCH_CHECK(!face_pressure.defined(),
                "Face-pressure output is not implemented for PlumeRoeSolver");
    TORCH_CHECK(dim == 1,
                "PlumeRoeSolver only supports dim = 1, but got dim = ", dim);
    auto peos = phydro->peos;

    // Approximate sound speeds
    auto csl = peos->compute("W->L", {wl});
    auto csr = peos->compute("W->L", {wr});

    // Lax-Friedrichs flux
    return lax_friedrichs_flux(wl, wr, csl, csr);
  }

  return solve(wl, wr, dim, vel_or_flux, face_pressure, torch::Tensor(),
               central);
}

torch::Tensor RiemannSolverImpl::forward_perturbations(
    torch::Tensor wl, torch::Tensor wr, int dim, torch::Tensor flx,
    torch::Tensor reference_pressure, torch::Tensor face_pressure_delta,
    torch::Tensor central) {
  TORCH_CHECK(kind == RiemannKind::hllc || kind == RiemannKind::lmars,
              "Riemann solver perturbations need hllc or lmars, not ",
              options->type());
  TORCH_CHECK(
      reference_pressure.defined(),
      "Riemann perturbations require a shared face pressure background");
  if (kind == RiemannKind::lmars) {
    // p* and u* are translation invariant in p at fixed rho c: solve on
    // totals, then take the background's share out of the momentum flux
    auto ref = reference_pressure.to(wl.options()).expand_as(wl[IPR]);
    wl = wl.clone(), wr = wr.clone();
    wl[IPR] += ref, wr[IPR] += ref;
    auto out = solve(wl, wr, dim, flx, face_pressure_delta, {}, central);
    flx[IPR - dim] -= ref;
    if (face_pressure_delta.defined() && face_pressure_delta.numel())
      face_pressure_delta -= ref;
    return out;
  }
  TORCH_CHECK(!central.defined() || central.scalar_type() == flx.scalar_type(),
              "riemann.central must have the flux dtype");
  return solve(wl, wr, dim, flx, face_pressure_delta, reference_pressure,
               central);
}

//! the faces of an x<dim> per-face tensor (nc3, nc2, nc1) the block owns:
//! faces lo..hi+1 normal to dim, the interior cells across it
static torch::Tensor interior_faces(CoordinateImpl const& c, int dim,
                                    torch::Tensor x) {
  int lo[3] = {c.kl(), c.jl(), c.il()}, hi[3] = {c.ku(), c.ju(), c.iu()};
  int axis = dim - 1;
  for (int a = 0; a < 3; ++a) {
    int64_t end = std::min<int64_t>(hi[a] + 1 + (a == axis ? 1 : 0), x.size(a));
    x = x.narrow(a, lo[a], end - lo[a]);
  }
  return x;
}

torch::Tensor RiemannSolverImpl::orthonormal(torch::Tensor wl, torch::Tensor wr,
                                             int dim, torch::Tensor out,
                                             torch::Tensor pressure,
                                             torch::Tensor central) {
  return solve(wl, wr, dim, out, pressure, {}, central, false);
}

torch::Tensor RiemannSolverImpl::solve(torch::Tensor wl, torch::Tensor wr,
                                       int dim, torch::Tensor flx,
                                       torch::Tensor face_pressure,
                                       torch::Tensor reference_pressure,
                                       torch::Tensor central, bool rotate) {
  auto pcoord = phydro->pmb->pcoord;
  auto peos = phydro->peos;
  RiemannParams params;
  torch::Tensor inv_mu_ratio_m1, cv_ratio_m1, u0;

  // FaceThermo: one EOS face pass, (2, ...) e, gamma and c, in each kind's
  // order of the EOS calls
  torch::Tensor e, gamma, c;
  if (kind == RiemannKind::hllc) {
    for (auto* buffer : {&elr, &clr, &glr}) {
      if (buffer->scalar_type() != wl.scalar_type() ||
          buffer->device() != wl.device())
        buffer->set_data(torch::empty(buffer->sizes(), wl.options()));
    }
    // the perturbation entry: the EOS sees the totals
    auto* moist = dynamic_cast<IdealMoistImpl*>(peos.get());
    bool dry_split = reference_pressure.defined() && moist &&
                     wl.scalar_type() == torch::kFloat32 && wl.size(0) == ICY;
    if (reference_pressure.defined())
      reference_pressure =
          reference_pressure.to(wl.options()).expand_as(wl[IPR]);
    if (dry_split) {
      // The dry EOS needs only density and total pressure at a face. Keep
      // both input states in their residual representation for HLLC.
      double gm1 = moist->gammad_(moist->pthermo->options->cref_R()[0]) - 1.;
      if (wl.is_cuda() && wr.scalar_type() == wl.scalar_type() &&
          (moist->u0.scalar_type() == torch::kFloat32 ||
           moist->u0.scalar_type() == torch::kFloat64) &&
          !torch::autograd::compute_requires_grad(wl, wr, reference_pressure,
                                                  moist->u0, elr, glr, clr)) {
        at::TensorIteratorConfig config;
        config.resize_outputs(false).check_all_same_dtype(false);
        for (int side : {ILT, IRT})
          config.add_owned_output(elr[side])
              .add_owned_output(glr[side])
              .add_owned_output(clr[side]);
        for (auto const& w : {wl, wr})
          config.add_owned_input(w[IDN]).add_owned_input(w[IPR]);
        config.add_input(reference_pressure).add_owned_input(moist->u0[0]);
        auto iter = config.build();
        at::native::call_dry_face_thermo(wl.device().type(), iter, gm1);
        for (auto const& out : {elr, glr, clr})
          torch::autograd::increment_version(out);
      } else {
        glr.fill_(1.f + static_cast<float>(gm1));
        for (auto [side, w] : {std::pair{ILT, wl}, std::pair{IRT, wr}}) {
          auto pressure = w[IPR] + reference_pressure;
          elr[side].copy_(pressure / gm1 + w[IDN] * moist->u0[0]);
          clr[side].copy_((glr[side] * pressure / w[IDN]).sqrt());
        }
      }
    } else {
      for (auto [side, w] : {std::pair{ILT, wl}, std::pair{IRT, wr}}) {
        if (reference_pressure.defined()) {
          w = w.clone();
          w[IPR] += reference_pressure;
        }
        auto [ei, g, cs] = peos->energy_gamma_sound_speed(w);
        elr[side] = ei;
        glr[side] = g;
        clr[side] = cs;
      }
    }
    e = elr, gamma = glr, c = clr;
  } else if (kind == RiemannKind::lmars) {
    for (auto [side, w] : {std::pair{ILT, wl}, std::pair{IRT, wr}}) {
      elr[side] = peos->compute("W->I", {w}) / w[IDN];
      glr[side] = peos->adiabatic_index(w);
    }
    e = elr, gamma = glr;
  } else if (kind == RiemannKind::roe) {
    params.ideal_moist = peos->options->type() == "ideal-moist";
    if (params.ideal_moist) {
      auto moist = dynamic_cast<IdealMoistImpl*>(peos.get());
      TORCH_CHECK(moist != nullptr, "[RoeSolver] ideal-moist EOS cast failed");
      params.nvapor = thermo_vapor_rows(moist->pthermo->options);
      inv_mu_ratio_m1 = moist->inv_mu_ratio_m1.to(wl);
      cv_ratio_m1 = moist->cv_ratio_m1.to(wl);
      u0 = moist->u0.to(wl);
    }
    params.gammad = peos->options->gammad();

    auto eil = peos->compute("W->I", {wl});
    auto eir = peos->compute("W->I", {wr});
    auto [gammal, cl] = peos->gamma_sound_speed(wl);
    auto [gammar, cr] = peos->gamma_sound_speed(wr);
    e = torch::stack({eil, eir});
    gamma = torch::stack({gammal, gammar});
    c = torch::stack({cl, cr});
  } else {  // shallow-roe
    TORCH_CHECK(!face_pressure.defined(),
                "Face-pressure output is not implemented for ShallowRoeSolver");
    TORCH_CHECK(options->dir() == "xy" || options->dir() == "yz",
                "ShallowRoeSolver takes options->dir() = 'xy' or 'yz'"
                " but got options->dir() = ",
                options->dir());
    params.dir_yz = options->dir() == "yz";
  }

  // solve in the face-local orthonormal frame
  if (rotate) to_face_frame_(*pcoord, dim, wl, wr);

  at::TensorIteratorConfig config;
  config.resize_outputs(false)
      .check_all_same_dtype(kind != RiemannKind::hllc)
      .declare_static_shape(flx.sizes(), /*squash_dims=*/0)
      .add_output(flx);
  torch::Tensor face_pressure_out;
  if (kind != RiemannKind::shallow_roe) {
    // hllc: a face pressure of another dtype is written through a copy
    bool direct = face_pressure.defined() &&
                  (kind != RiemannKind::hllc ||
                   face_pressure.scalar_type() == wl.scalar_type());
    face_pressure_out = direct ? face_pressure : torch::empty_like(wl[IDN]);
    config.add_owned_output(face_pressure_out.unsqueeze(0));
  }
  // riemann.central: the mass rows of 1/2 (F(w_L) + F(w_R)), in the kernel
  if (central.defined()) config.add_output(central);
  params.central = central.defined();
  // roe's LLF fallback, one flag per face (riemann.llf)
  torch::Tensor llf;
  if (kind == RiemannKind::roe) {
    llf = torch::empty_like(wl[IDN]);
    config.add_owned_output(llf.unsqueeze(0));
    params.llf = true;
  }
  config.add_input(wl).add_input(wr);
  for (auto const& t : {e, gamma, c})
    if (t.defined()) config.add_input(t);
  if (reference_pressure.defined())
    config.add_owned_input(reference_pressure.unsqueeze(0));
  auto iter = config.build();

  at::native::call_riemann(flx.device().type(), iter, static_cast<int>(kind),
                           dim, params, inv_mu_ratio_m1, cv_ratio_m1, u0);
  if (face_pressure.defined() && !face_pressure.is_same(face_pressure_out))
    face_pressure.copy_(face_pressure_out);

  // the solve's events on the interior faces (C.rst 3.6; R.rst 2.6 names):
  // hllc's contact pressure clamped to zero (to -p0 on the perturbation
  // entry), the face pressure it writes; roe's LLF fallback
  events.clear();
  bool counts = phydro->options->face_event_counts();
  if (kind == RiemannKind::hllc && counts) {
    auto clamped = reference_pressure.defined()
                       ? face_pressure_out <= -reference_pressure
                       : face_pressure_out <= 0.;
    events.emplace_back(0, interior_faces(*pcoord, dim, clamped));
  }
  if (llf.defined() && counts)
    events.emplace_back(1, interior_faces(*pcoord, dim, llf > 0.));

  if (rotate) to_global_frame_(*pcoord, dim, flx);

  return flx;
}

RiemannSolver RiemannSolverImpl::create(RiemannSolverOptions const& opts,
                                        torch::nn::Module* p,
                                        std::string const& name) {
  TORCH_CHECK(p, "[RiemannSolver] parent module is nullptr");
  TORCH_CHECK(opts, "[RiemannSolver] options pointer is nullptr");
  parse_riemann_kind(opts->type());
  return p->register_module(name, std::make_shared<RiemannSolverImpl>(opts, p));
}

}  // namespace snap
