// kintere
#include <kintera/constants.h>

#include <kintera/thermo/eval_uhs.hpp>
#include <kintera/thermo/thermo.hpp>

// snap
#include <snap/snap.h>

#include <snap/coord/coord_utils.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/mesh/meshblock.hpp>

#include "ideal_moist.hpp"
#include "species_sum.hpp"

namespace snap {

void IdealMoistImpl::reset() {
  split_cv_ = split_offset_ = split_gas_ = torch::Tensor();
  ef_status().slot(EfStatus::kHeatCapacity) = torch::Tensor();
  split_mu_.clear();
  split_cref_.clear();
  split_uref_.clear();
  split_ngas_ = split_ncloud_ = -1;
  TORCH_CHECK(options->thermo(), "[IdealMoist] thermo pointer is null");
  pthermo = kintera::ThermoYImpl::create(options->thermo(), this);

  // make gammad and weight consistent
  sync_dry_options_();

  // populate buffers
  int ny = nspecies();

  inv_mu_ratio_m1 =
      register_buffer("inv_mu_ratio_m1", torch::zeros({ny}, torch::kFloat64));

  for (int i = 0; i < ny; ++i) {
    inv_mu_ratio_m1[i] = pthermo->inv_mu[i + 1] / pthermo->inv_mu[0] - 1.;
  }

  cv_ratio_m1 =
      register_buffer("cv_ratio_m1", torch::zeros({ny}, torch::kFloat64));

  auto Rd = kintera::constants::Rgas * pthermo->inv_mu[0];
  for (int i = 0; i < ny; ++i) {
    auto Ri = kintera::constants::Rgas * pthermo->inv_mu[i + 1];
    cv_ratio_m1[i] = (options->thermo()->cref_R()[1 + i] * Ri) /
                         (options->thermo()->cref_R()[0] * Rd) -
                     1.;
  }

  u0 = register_buffer(
      "u0", torch::tensor(options->thermo()->uref_R(), torch::kFloat64));

  u0 *= kintera::constants::Rgas * pthermo->inv_mu;
}

torch::Tensor IdealMoistImpl::specific_heat_cv(torch::Tensor prim,
                                               torch::Tensor temp) {
  int ny = nspecies();
  return species_cv_ref() * f_sig(prim.narrow(0, ICY, ny));
}

torch::Tensor IdealMoistImpl::internal_energy_offset(
    torch::Tensor hydro_like) const {
  int ny = nspecies();

  auto offset = hydro_like[IDN] * u0[0];
  if (ny == 0) return offset;

  // (in the promoted type of hydro_like and u0, as the broadcast product was)
  auto dtype = torch::promote_types(hydro_like.scalar_type(), u0.scalar_type());
  auto ys = hydro_like.narrow(0, ICY, ny).to(dtype);
  offset += species_dot(ys, u0.narrow(0, 1, ny).to(ys.device(), dtype));
  return offset;
}

IdealMoistPerturbations IdealMoistImpl::perturbations(
    torch::Tensor const& stored, bool defer_check) const {
  TORCH_CHECK(phydro->has_reference(),
              "ideal-moist perturbations require an anomaly background");
  auto species0 = phydro->species_ref();
  TORCH_CHECK(species0.defined(),
              "ideal-moist perturbations require the original species "
              "background; this legacy restart only supports anomaly storage");
  auto const& thermo = pthermo->options;
  TORCH_CHECK(!thermo->use_nasa9_cp() && !thermo->use_h2_cp(),
              "ideal-moist perturbations require constant heat capacities");
  auto u = stored.to(torch::kFloat64);
  auto ref = phydro->u_ref_like(u);
  int ny = nvar() - ICY;
  TORCH_CHECK(stored.size(0) == nvar() && species0.size(0) == ny,
              "ideal-moist perturbations: species count mismatch");
  auto rho0 = ref[0].unsqueeze(0);
  auto drho = u[IDN].unsqueeze(0);
  if (ny > 0) {
    auto s0 = species0.expand({ny, u.size(1), u.size(2), u.size(3)});
    rho0 = torch::cat({rho0, s0}, 0);
    drho = torch::cat({drho, u.narrow(0, ICY, ny) - s0}, 0);
  }

  // Compare host options, preserving double-valued constants even after
  // Module::to(float32). Warmup populates device tensors before graph capture.
  int ngas = thermo->vapor_ids().size(), ncloud = thermo->cloud_ids().size();
  if (!split_cv_.defined() || split_cv_.device() != u.device() ||
      split_mu_ != thermo->mu() || split_cref_ != thermo->cref_R() ||
      split_uref_ != thermo->uref_R() || split_ngas_ != ngas ||
      split_ncloud_ != ncloud) {
    auto inv_mu = 1. / torch::tensor(thermo->mu(), u.options());
    split_cv_ = torch::tensor(thermo->cref_R(), u.options()) *
                kintera::constants::Rgas * inv_mu;
    split_offset_ = torch::tensor(thermo->uref_R(), u.options()) *
                    kintera::constants::Rgas * inv_mu;
    split_gas_ = kintera::constants::Rgas * inv_mu;
    split_gas_.narrow(0, ngas, ncloud).zero_();
    split_mu_ = thermo->mu();
    split_cref_ = thermo->cref_R();
    split_uref_ = thermo->uref_R();
    split_ngas_ = ngas;
    split_ncloud_ = ncloud;
  }
  auto const& cv = split_cv_;
  auto const& offset = split_offset_;
  auto const& gas = split_gas_;
  auto dot = [](torch::Tensor const& r, torch::Tensor const& c) {
    if (r.size(0) == 1) return r[0] * c[0];
    return (r * c.view({-1, 1, 1, 1})).sum(0);
  };
  auto density0 = ny ? rho0.sum(0) : rho0[0];
  auto density_delta = ny ? drho.sum(0) : drho[0];
  auto density = density0 + density_delta;
  auto momentum = u.narrow(0, IVX, 3);
  auto raised = momentum.clone();
  coord_vec_raise_(raised, phydro->pmb->pcoord->cosine_cell_kj);
  auto ke = 0.5 * (momentum * raised).sum(0) / density;
  auto thermal0 = ref[1] - dot(rho0, offset);
  auto dthermal = u[IPR] - ke - dot(drho, offset);
  auto gas0 = dot(rho0, gas), cv0 = dot(rho0, cv);
  auto dcv = dot(drho, cv);
  auto total_cv = cv0 + dcv;
  auto valid = torch::isfinite(cv0) & (cv0 > 0.) & torch::isfinite(total_cv) &
               (total_cv > 0.);
  if (defer_check) {
    ef_status()
        .flag(EfStatus::kHeatCapacity, u, torch::kBool)
        .logical_or_(valid.all().logical_not());
    // Guard capacity denominators while the host check is deferred.
    // The latched failure rejects the step even if later stages repair them.
    cv0 = torch::where(valid, cv0, 1.);
    dcv = torch::where(valid, dcv, 0.);
  } else {
    TORCH_CHECK(valid.all().item<bool>(),
                "ideal-moist perturbations require finite positive background "
                "and total volumetric heat capacities");
  }
  auto pressure0 = thermal0 * gas0 / cv0;
  auto pressure_delta = kintera::eval_const_cv_pressure_delta(
      thermal0, gas0, cv0, dthermal, dot(drho, gas), dcv);
  return {density0, pressure0, density_delta.to(stored.scalar_type()),
          pressure_delta.to(stored.scalar_type())};
}

torch::Tensor IdealMoistImpl::compute(std::string ab,
                                      std::vector<torch::Tensor> const& args) {
  torch::Tensor out;
  if (ab == "W->U'") {
    // the stored representation: totals, then rows {IDN, IPR} minus the
    // reference (fp32 roadmap Step 1); totals when there is no reference
    auto w = args[0];
    auto u = args.size() > 1 ? args[1] : torch::empty_like(w);
    _prim2cons(w, u);
    phydro->sub_reference_(u);
    return u;
  } else if (ab == "U'->W") {
    // limit the stored anomalies in place (anomaly-space floors), then
    // convert the totals they stand for; `u` itself keeps anomalies
    auto u = args[0];
    auto w =
        args.size() > 1
            ? args[1]
            : torch::empty(u.sizes(), phydro->fp32()
                                          ? u.options().dtype(torch::kFloat64)
                                          : u.options());
    if (!phydro->has_reference()) {
      _cons2prim(u, w);
      return w;
    }
    apply_conserved_limiter_(u);
    _cons2prim(phydro->total_u(u), w, /*limit=*/false);
    return w;
  } else if (compute_common_(ab, args, &out)) {
    return out;
  } else if (ab == "W->A") {
    auto w = args[0];
    int ny = nspecies();
    auto feps = f_eps(w.narrow(0, ICY, ny));
    auto fsig = f_sig(w.narrow(0, ICY, ny));
    return 1. + (gammad_(pthermo->options->cref_R()[0]) - 1.) * feps / fsig;
  } else if (ab == "WA->L") {
    return ideal_sound_speed_(args[0], args[1]);
  } else {
    TORCH_CHECK(false, "Unknown abbreviation: ", ab);
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
IdealMoistImpl::energy_gamma_sound_speed(torch::Tensor const& w) {
  int ny = nspecies();
  if (ny == 0) return EquationOfStateImpl::energy_gamma_sound_speed(w);
  auto yfrac = w.narrow(0, ICY, ny);
  auto fsig = f_sig(yfrac);
  auto feps = f_eps(yfrac);
  auto e = _prim2intEng(w, fsig, feps);
  auto gamma = 1. + (gammad_(pthermo->options->cref_R()[0]) - 1.) * feps / fsig;
  auto c = ideal_sound_speed_(w, gamma);
  return {e, gamma, c};
}

void IdealMoistImpl::_cons2prim(torch::Tensor cons, torch::Tensor& prim,
                                bool limit) {
  if (limit) limit_totals_(cons);
  auto ie = _cons2prim_layout(cons, prim);
  int ny = nspecies();

  // subtract the internal energy offset
  ie -= cons[IDN] * u0[0];

  // (in the promoted type of cons and u0, as the broadcast product was)
  if (ny > 0) {
    auto dtype = torch::promote_types(cons.scalar_type(), u0.scalar_type());
    auto ys = cons.narrow(0, ICY, ny).to(dtype);
    ie -= species_dot(ys, u0.narrow(0, 1, ny).to(ys.device(), dtype));
  }

  // eng -> pr  (TODO(cli) iteration needed here)
  auto gammad = gammad_(pthermo->options->cref_R()[0]);
  auto yfrac = prim.narrow(0, ICY, ny);
  prim[IPR] = (gammad - 1) * ie * f_eps(yfrac) / f_sig(yfrac);

  apply_primitive_limiter_(prim);
}

torch::Tensor IdealMoistImpl::_prim2intEng(torch::Tensor prim) {
  int ny = nspecies();

  auto yfrac = prim.narrow(0, ICY, ny);
  auto gammad = gammad_(pthermo->options->cref_R()[0]);
  // a dry gas has f_sig = f_eps = 1 and yd = 1 exactly, and
  // the empty species matmul adds rho * 0; skip those launches
  if (ny == 0) {
    auto ie0 = prim[IPR] / (gammad - 1);
    ie0 += prim[IDN] * u0[0];
    return ie0;
  }

  return _prim2intEng(prim, f_sig(yfrac), f_eps(yfrac));
}

torch::Tensor IdealMoistImpl::_prim2intEng(torch::Tensor prim,
                                           torch::Tensor const& fsig,
                                           torch::Tensor const& feps) {
  int ny = nspecies();
  auto yfrac = prim.narrow(0, ICY, ny);
  auto gammad = gammad_(pthermo->options->cref_R()[0]);

  // TODO(cli) iteration needed here
  auto ie = prim[IPR] * fsig / feps / (gammad - 1);

  // add the internal energy offset
  auto yd = 1. - species_total(yfrac);
  ie += prim[IDN] * yd * u0[0];
  ie += prim[IDN] * species_dot(yfrac, u0.narrow(0, 1, ny).to(yfrac.options()));
  return ie;
}

torch::Tensor IdealMoistImpl::_prim2temp(torch::Tensor prim) {
  // Recompute so each public call owns its autograd graph.
  int ny = nspecies();
  auto Rd = gas_constant_dry();
  auto yfrac = prim.narrow(0, ICY, ny);
  return prim[IPR] / (prim[IDN] * Rd * f_eps(yfrac));
}

torch::Tensor IdealMoistImpl::species_pressure_share(torch::Tensor prim) {
  int nvapor = thermo_vapor_rows(pthermo->options);
  auto r = torch::zeros({nspecies()}, inv_mu_ratio_m1.options());
  r.narrow(0, 0, nvapor) = (inv_mu_ratio_m1.narrow(0, 0, nvapor) + 1.) *
                           kintera::constants::Rgas / options->weight();
  std::vector<int64_t> vec(prim.dim(), 1);
  vec[0] = nspecies();
  return r.view(vec) * _prim2temp(prim);
}

torch::Tensor IdealMoistImpl::species_enthalpy(torch::Tensor prim) {
  auto pcoord = phydro->pmb->pcoord;
  int nvapor = thermo_vapor_rows(pthermo->options);
  int ny = thermo_species_rows(pthermo->options);

  auto Rd = gas_constant_dry();
  auto cvd = pthermo->options->cref_R()[0] * Rd;

  // the per-species split of the flux enthalpy rho*(W->I/rho + KE + p/rho):
  // u0 + cv T + KE, plus R T for a vapour (a cloud has no pressure share)
  // Recompute to avoid carrying inference tensors into tracked calls.
  auto c = (cv_ratio_m1 + 1.) * cvd;
  c.narrow(0, 0, nvapor) += (inv_mu_ratio_m1.narrow(0, 0, nvapor) + 1.) * Rd;

  auto vel = prim.narrow(0, IVX, 3).clone();
  coord_vec_lower_(vel, pcoord->cosine_cell_kj);
  auto ke = kinetic_energy_(prim, vel);

  std::vector<int64_t> vec(prim.dim(), 1);
  vec[0] = ny;
  return u0.narrow(0, 1, ny).view(vec) + c.view(vec) * _prim2temp(prim) + ke;
}

torch::Tensor IdealMoistImpl::_temp2intEng(torch::Tensor cons,
                                           torch::Tensor temp) {
  int ny = nspecies();

  auto Rd = gas_constant_dry();
  auto cvd = pthermo->options->cref_R()[0] * Rd;
  auto cvy = (cv_ratio_m1 + 1.) * cvd;

  // Heat capacity per unit volume. The DRY channel carries cvd and dominates
  // a mostly-dry column, so leaving it out is not a small error.
  // (in the promoted type of cons and cvy, as the broadcast product was)
  auto rho_cv = cons[IDN] * cvd;
  if (ny > 0) {
    auto dtype = torch::promote_types(cons.scalar_type(), cvy.scalar_type());
    auto ys = cons.narrow(0, ICY, ny).to(dtype);
    rho_cv = rho_cv + species_dot(ys, cvy.to(ys.device(), dtype));
  }

  // u0 is ADDED to the thermal energy, never scaled by temperature: the
  // offset _prim2intEng adds and _cons2prim subtracts, so "UT->I" at a state's
  // own temperature is its "W->I" (the temperature-floor clamp relies on it)
  return internal_energy_offset(cons) + rho_cv * temp;
}

torch::Tensor IdealMoistImpl::f_eps(torch::Tensor const& yfrac) const {
  int nvapor = thermo_vapor_rows(pthermo->options);
  int ncloud = pthermo->options->cloud_ids().size();

  if (nvapor == 0 && ncloud == 0) {
    auto vec = yfrac.sizes().vec();
    vec.erase(vec.begin());
    return torch::ones(vec, yfrac.options());
  }

  // an explicit accumulation over the species axis (see species_dot): the
  // vapours weigh inv_mu_ratio_m1, the clouds -1
  auto mu = inv_mu_ratio_m1.narrow(0, 0, nvapor).to(yfrac.options());
  auto c = torch::cat({mu, -torch::ones({ncloud}, mu.options())});
  return 1. + species_dot(yfrac.narrow(0, 0, nvapor + ncloud), c);
}

torch::Tensor IdealMoistImpl::f_sig(torch::Tensor const& yfrac) const {
  int ny = nspecies();

  if (ny == 0) {
    auto vec = yfrac.sizes().vec();
    vec.erase(vec.begin());
    return torch::ones(vec, yfrac.options());
  }

  // the same explicit accumulation as f_eps, so the result does not depend
  // on where the element sits in memory
  return 1. + species_dot(yfrac, cv_ratio_m1.to(yfrac.options()));
}

}  // namespace snap
