// The net-flux column solve (#454 study, design A): its deck key's values, the
// configurations it refuses, and the stage around net_flux_column (the solve
// of one column, vic_net_flux_impl.h).

// C/C++
#include <atomic>

// torch
#include <ATen/Parallel.h>

// snap
#include <snap/snap.h>

#include <snap/coord/coordinate.hpp>
#include <snap/eos/ideal_moist.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/layout/layout.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/scalar/scalar.hpp>

#include "implicit_dispatch.hpp"
#include "implicit_hydro.hpp"
#include "vic_net_flux_impl.h"

namespace snap {

void check_net_flux_value(std::string const &value) {
  TORCH_CHECK(value == "off" || value == "donor" || value == "flux-recon" ||
                  value == "recon",
              "integration/vic-net-flux must be off, donor, flux-recon or "
              "recon, got '",
              value, "'");
}

namespace {
// x1 faces given in the deck, equal steps to round-off
bool uniform(std::vector<double> const &x1f) {
  if (x1f.size() < 3) return true;
  double dx = (x1f.back() - x1f.front()) / (x1f.size() - 1);
  double most = std::max(std::abs(x1f.front()), std::abs(x1f.back()));
  for (size_t i = 1; i < x1f.size(); ++i)
    if (std::abs(x1f[i] - x1f[i - 1] - dx) > 1.e-10 * dx + 4.e-16 * most)
      return false;
  return true;
}
}  // namespace

void check_net_flux(MeshBlockImpl const &pmb, HydroOptionsImpl const &hydro) {
  auto const &icorr = hydro.icorr();
  if (!icorr) return;
  check_net_flux_value(icorr->net_flux());
  bool const test_only = icorr->test_only_closure_off();
  if (!icorr->net_flux_on()) {
    TORCH_CHECK(!test_only,
                "[Hydro] ImplicitOptions.test_only_closure_off (TEST ONLY) "
                "requires integration/vic-net-flux on");
    return;
  }

  // every message names the key and the setting that failed
  auto require = [](bool ok, auto const &...condition) {
    TORCH_CHECK(ok, "[Hydro] integration/vic-net-flux requires ", condition...);
  };
  auto const &block = *pmb.options;
  // Every check below names a configuration without a derivation or a test.

  //// ---- the column solve and where it runs ---- ////
  require(icorr->scheme() == 1, "integration/implicit-scheme 1, got ",
          icorr->scheme());
  require(block.execution() != "cuda-graph",
          "integration/execution eager: graph capture (cuda-graph) is not "
          "tested");
  require(!(block.execution() == "auto" && block.execution_strict()),
          "integration/execution-strict false with execution auto: graph "
          "capture is not tested");
  require(block.layout()->nb(1) == 1,
          "one block in x1 (distribute/nb1 1), got nb1 ", block.layout()->nb(1),
          ": the solve does not couple blocks");
  require(block.coord()->type() == "cartesian", "geometry/type cartesian, got ",
          block.coord()->type(),
          ": non-Cartesian grids and face areas that vary with height are not "
          "derived");
  require(block.layout()->device() != "cuda",
          "a CPU block (a distribute/backend on CPU): the solve has no CUDA "
          "kernel yet");
  require(uniform(block.coord()->x1f_interior()),
          "uniform x1 spacing (no stretched geometry/x1f): only uniform cells "
          "are tested");
  require(block.intg()->type() == "rk3", "integration/type rk3, got ",
          block.intg()->type());
  require(!pmb.eb_geometry(),
          "no embedded boundary: cut cells and mapped terrain are not derived");

  //// ---- precision and the form of the state ---- ////
  require(hydro.precision() == "float64", "dynamics/precision float64, got ",
          hydro.precision());
  require(icorr->precision() != "float32",
          "integration/implicit-precision auto or float64, got float32");
  require(!hydro.perturbation(), "dynamics/perturbation false");
  require(!hydro.perturbation_flux(), "dynamics/perturbation-flux false");
  require(!hydro.anomaly(), "dynamics/anomaly false");
  require(!hydro.x1_mass_covariance(), "dynamics/x1-mass-covariance false");
  require(!hydro.disable_flux_x1(), "dynamics/disable-flux-x1 false");
  require(!hydro.disable_flux_x2(), "dynamics/disable-flux-x2 false");
  require(!hydro.disable_flux_x3(), "dynamics/disable-flux-x3 false");
  require(hydro.flux_covariance(), "dynamics/flux-covariance true");
  require(hydro.wb_wall_clamp(), "dynamics/wb-wall-clamp true");
  require(!hydro.level_set_velocity(), "dynamics/level-set-velocity false");
  for (auto const &[r, name] :
       {std::pair{hydro.recon1(), "vertical"}, {hydro.recon23(), "horizontal"}})
    require(!r || r->interp()->type() == "weno5", "dynamics/reconstruct/", name,
            "/type weno5, got ", r ? r->interp()->type() : "");
  require(hydro.conversion_order() == 2, "dynamics/conversion-order 2, got ",
          hydro.conversion_order());
  require(hydro.conserve_axial_momentum() == "off",
          "dynamics/conserve-axial-momentum off, got ",
          hydro.conserve_axial_momentum());
  require(bool(hydro.grav()), "forcing/const-gravity (grav1 may be 0)");
  require(hydro.grav()->non_hydrostatic() == 1.,
          "forcing/const-gravity/non-hydrostatic 1, got ",
          hydro.grav()->non_hydrostatic());
  require(hydro.grav()->grav2() == 0. && hydro.grav()->grav3() == 0.,
          "gravity along x1 only (forcing/const-gravity grav2 and grav3 0)");

  //// ---- physics the solve does not carry ---- ////
  require(hydro.eos()->type() == "ideal-moist",
          "dynamics/equation-of-state/type ideal-moist, got ",
          hydro.eos()->type());
  require(hydro.riemann()->type() == "hllc",
          "dynamics/riemann-solver/type hllc, got ", hydro.riemann()->type());
  require(!hydro.sed(),
          "no sedimentation block: native settling is not "
          "derived");
  require(!hydro.diffusion(), "no forcing/diffusion");
  require(!hydro.coriolis(), "no forcing/coriolis");
  require(pmb.user_stage_forcings.empty(), "no user stage forcing");
  require(!hydro.bodyHeat() && !hydro.botHeat() && !hydro.topCool() &&
              !hydro.relaxBotComp() && !hydro.relaxBotTemp() &&
              !hydro.relaxBotVelo() && !hydro.topSpongeLyr() &&
              !hydro.botSpongeLyr() && !hydro.plumeForcing(),
          "const-gravity as the only forcing: heating, cooling, relaxation, "
          "sponge and plume forcings are not tested");
  require(!block.scalar() || block.scalar()->nvar() == 0,
          "no passive scalars (scalar/nvar 0), got ",
          block.scalar() ? block.scalar()->nvar() : 0);
  auto const &thermo = hydro.eos()->thermo();
  require(!thermo || thermo->cloud_ids().empty(),
          "gas species only: condensates (species with a condensed phase) are "
          "not supported yet, got ",
          thermo ? thermo->cloud_ids().size() : 0);

  require(!thermo || (!thermo->use_nasa9_cp() && !thermo->use_h2_cp()),
          "constant heat capacities (no nasa9 or H2 heat capacity)");

  //// ---- the x1 ends; a block with one x1 cell has none ---- ////
  if (block.coord()->nc1() > 1) {
    for (int f : {0, 1}) {
      auto fn = f < static_cast<int>(block.bfuncs().size()) ? block.bfuncs()[f]
                                                            : bcfunc_t{};
      require(fn && (is_reflecting(fn) || is_custom_noop(fn)),
              "boundary-condition/external/", f == 0 ? "x1-inner" : "x1-outer",
              " reflecting or custom (filled by the driver)");
    }
  }

  // the ends across the columns: periodic ones, like block seams, are null
  char const *side[] = {"x2-inner", "x2-outer", "x3-inner", "x3-outer"};
  for (int f = 2; f < std::min<int>(block.bfuncs().size(), 6); ++f)
    require(!block.bfuncs()[f] || is_reflecting(block.bfuncs()[f]),
            "boundary-condition/external/", side[f - 2],
            " periodic or reflecting");

  //// ---- the face closure, at gate 0 ---- ////
  std::string const vertical =
      "dynamics/reconstruct/vertical/consistent-temperature";
  auto on = [](ReconstructOptions const &r) {
    return r && r->consistent_temperature();
  };
  if (test_only) {
    TORCH_CHECK(!on(hydro.recon1()) && !on(hydro.recon23()),
                "[Hydro] ImplicitOptions.test_only_closure_off (TEST ONLY) "
                "requires dynamics/reconstruct consistent-temperature false");
  } else {
    require(on(hydro.recon1()), vertical, " true");
  }
  // the closure's speed gate: the vertical one always, also on the test-only
  // path, the horizontal one where that closure is on
  auto gate = [](ReconstructOptions const &r) {
    return r ? r->consistent_temperature_umin()
             : ReconstructOptionsImpl::create()->consistent_temperature_umin();
  };
  require(gate(hydro.recon1()) == 0., vertical, "-umin 0, got ",
          gate(hydro.recon1()));
  require(!on(hydro.recon23()) || gate(hydro.recon23()) == 0.,
          "dynamics/reconstruct/horizontal/consistent-temperature-umin 0, got ",
          gate(hydro.recon23()));
  // one x1 cell is snapy's own refusal, at the first solve; fewer cells than
  // ghosts (3 with weno5) is its own too, so the check below is a guard
  int nx1 = block.coord()->nx1();
  require(nx1 == 1 || nx1 >= 3, "geometry/cells/nx1 of 3 or more, got ", nx1);
}

void ImplicitHydroImpl::set_explicit_x1(torch::Tensor const &total,
                                        torch::Tensor const &wlr) {
  _nf_total = total.clone();
  if (options->net_flux() != "donor") _nf_wlr.set_data(wlr.clone());
}

torch::Tensor ImplicitHydroImpl::forward_net_flux_(torch::Tensor du,
                                                   torch::Tensor const &w,
                                                   StepDt dt, FluxRegister *reg,
                                                   StepDt post_dt,
                                                   torch::Tensor const &base) {
  auto const &hydro = *phydro;
  auto pcoord = hydro.pmb->pcoord;
  bool const again = base.defined();
  TORCH_CHECK(w.is_cpu() && du.is_cpu(),
              "[ImplicitHydro] integration/vic-net-flux requires a CPU block: "
              "the solve has no CUDA kernel yet");
  TORCH_CHECK(
      w.scalar_type() == torch::kFloat64 && du.scalar_type() == torch::kFloat64,
      "[ImplicitHydro] integration/vic-net-flux requires an FP64 state");
  TORCH_CHECK(hydro.options->grav(),
              "[ImplicitHydro] forcing does not have const-gravity");
  TORCH_CHECK(
      !post_dt.on_device() && post_dt.value() > 0. && _nf_total.defined(),
      "[ImplicitHydro] integration/vic-net-flux runs inside a hydro "
      "stage only: it needs the stage's explicit x1 transfers");
  TORCH_CHECK(!again || _nf_du0.defined(),
              "[ImplicitHydro] integration/vic-net-flux: no first solve");
  ensure_workspace(w.sizes(), w.options());

  auto in = hydro.pmb->part({0, 0, 0}, PartOptions().exterior(false));
  int const nvar = w.size(0), ny = nvar - ICY, ng = 1 + ny;
  int const nx1 = pcoord->options->nx1();
  int const is = pcoord->il();
  auto faces_of = [&](torch::Tensor const &t) {  // faces is .. ie + 1
    return t.slice(-3, pcoord->kl(), pcoord->ku() + 1)
        .slice(-2, pcoord->jl(), pcoord->ju() + 1)
        .narrow(-1, is, nx1 + 1);
  };
  // the gas rows of a hydro-like tensor, the dry gas first
  auto gases = [&](torch::Tensor const &t) {
    return ny > 0 ? torch::cat({t.narrow(0, IDN, 1), t.narrow(0, ICY, ny)}, 0)
                  : t.narrow(0, IDN, 1);
  };
  // columns first and contiguous: [columns, rows, cells or faces]
  auto columns = [](torch::Tensor const &t) {
    return t.reshape({t.size(0), -1, t.size(-1)}).transpose(0, 1).contiguous();
  };
  auto grid = [&](torch::Tensor const &t) {  // columns, undone
    return t.transpose(0, 1).reshape(
        {t.size(1), pcoord->options->nx3(), pcoord->options->nx2(), t.size(2)});
  };

  //// ---- the stage's explicit increment and transfers, at the full step ----
  ///////
  // energies without the internal-energy offsets, as du comes in
  if (!again) {
    _nf_du0 = du.clone();
    auto x = faces_of(_nf_total) * post_dt.value();
    x[IPR].sub_(faces_of(hydro.peos->internal_energy_offset(_nf_total)) *
                post_dt.value());
    _nf_net = x;  // the first solve starts from the explicit transfers
  } else {
    _nf_du0.add_(du);  // the filter's change joins the increment
  }
  auto x1 = faces_of(_nf_total) * post_dt.value();
  x1[IPR].sub_(faces_of(hydro.peos->internal_energy_offset(_nf_total)) *
               post_dt.value());

  //// ---- per-column inputs ---- ////
  auto wi = w.index(in);
  auto yfrac = [&](torch::Tensor const &p) {
    auto y = ny > 0 ? p.narrow(0, ICY, ny) : p.narrow(0, 0, 0);
    return torch::cat({1. - y.sum(0, true), y}, 0);
  };
  auto rho = columns(yfrac(wi) * wi[IDN]);
  auto vel = columns(wi.narrow(0, IVX, 3));
  auto pres = columns(wi.narrow(0, IPR, 1));
  auto Li = _nf_du0.index(in);
  auto Lr = columns(gases(Li)), Lm = columns(Li.narrow(0, IVX, 3)),
       Le = columns(Li.narrow(0, IPR, 1));
  auto Ar = columns(gases(x1)), At = columns(x1.narrow(0, IVY, 2)),
       Ae = columns(x1.narrow(0, IPR, 1));

  auto *moist = dynamic_cast<IdealMoistImpl *>(hydro.peos.get());
  TORCH_CHECK(moist,
              "[ImplicitHydro] integration/vic-net-flux requires "
              "ideal-moist");
  auto [cvt, Rt, offt] = moist->pressure_coefficients(w);
  auto cv = cvt.contiguous(), R = Rt.contiguous();

  auto rule = options->net_flux() == "donor"        ? NetFluxRule::donor
              : options->net_flux() == "flux-recon" ? NetFluxRule::flux_recon
                                                    : NetFluxRule::recon;
  torch::Tensor ylr, Hlr, tlr;
  if (rule != NetFluxRule::donor) {
    std::vector<torch::Tensor> ys, Hs, ts;
    for (int side : {ILT, IRT}) {
      auto f = faces_of(_nf_wlr[side]);
      auto y = yfrac(f);
      auto dot = [&](torch::Tensor const &c) {
        return (y * c.view({-1, 1, 1, 1})).sum(0);
      };
      auto temp = f[IPR] / (f[IDN] * dot(R));
      ys.push_back(y);
      Hs.push_back(
          (dot(cv + R) * temp + .5 * f.narrow(0, IVX, 3).square().sum(0))
              .unsqueeze(0));
      ts.push_back(f.narrow(0, IVY, 2));
    }
    // sides in the order below, above
    static_assert(ILT == 0 && IRT == 1);
    ylr = columns(torch::cat(ys, 0));
    Hlr = columns(torch::cat(Hs, 0));
    tlr = columns(torch::cat(ts, 0));
  }

  double const grav = hydro.options->grav()->grav1();
  auto rows = torch::zeros({3, nx1}, torch::kFloat64);
  double kt0 = 0., kt1 = 0.;
  if (hydro.radial_exact_work()) {
    X1GridKey key(pcoord->x1f, pcoord->x1v, is, is + nx1, is, is + nx1, grav,
                  x1_measure(pcoord->options->type()));
    _gw.update_rows(key, w, nx1);
    rows[0].copy_(_gw.k_lo());
    rows[1].copy_(_gw.k_mid());
    rows[2].copy_(_gw.k_hi());
    kt0 = _gw.k_t0().item<double>();
    kt1 = _gw.k_t1().item<double>();
  }

  //// ---- solve ---- ////
  auto dr = torch::empty_like(Lr), dm = torch::empty_like(Lm),
       de = torch::empty_like(Le);
  auto Fr = torch::empty_like(Ar), Ft = torch::empty_like(At),
       Ge = torch::empty_like(Ae);
  int64_t const ncol = rho.size(0);
  auto bits = torch::zeros({ncol}, torch::kInt32);
  std::atomic<int> most{0}, cycles{0}, limited{0}, shorts{0};
  auto finite = [](torch::Tensor const &t) {
    return torch::isfinite(t).flatten(1).all(1);
  };
  auto good = finite(rho) & finite(vel) & finite(pres) & finite(Lr) &
              finite(Lm) & finite(Le) & finite(Ar) & finite(At) & finite(Ae);
  if (ylr.defined()) good = good & finite(ylr) & finite(Hlr) & finite(tlr);

  NetFluxColumn q0;
  q0.n = nx1, q0.ng = ng;
  q0.dt = post_dt.value(), q0.h = dt.value();
  q0.dz = pcoord->dx1f[is].item<double>(), q0.grav = grav;
  q0.cv = cv.data_ptr<double>(), q0.R = R.data_ptr<double>();
  q0.klo = rows.data_ptr<double>(), q0.kmid = q0.klo + nx1;
  q0.khi = q0.kmid + nx1, q0.kt0 = kt0, q0.kt1 = kt1;
  q0.rule = rule;
  auto at_column = [](torch::Tensor const &t, int64_t c) {
    return t.data_ptr<double>() + c * t.size(1) * t.size(2);
  };
  auto const *ok = good.data_ptr<bool>();
  auto *bit = bits.data_ptr<int32_t>();
  at::parallel_for(0, ncol, 1, [&](int64_t first, int64_t last) {
    NetFluxWork work;
    for (int64_t c = first; c < last; ++c) {
      if (!ok[c]) {
        bit[c] = kVicInputNonfinite;
        continue;
      }
      auto q = q0;
      q.rho = at_column(rho, c), q.vel = at_column(vel, c);
      q.pres = at_column(pres, c);
      q.Lr = at_column(Lr, c), q.Lm = at_column(Lm, c), q.Le = at_column(Le, c);
      q.Ar = at_column(Ar, c), q.At = at_column(At, c), q.Ae = at_column(Ae, c);
      q.ylr = q.Hlr = q.tlr = nullptr;
      if (ylr.defined()) {
        q.ylr = at_column(ylr, c), q.Hlr = at_column(Hlr, c);
        q.tlr = at_column(tlr, c);
      }
      NetFluxResult r{at_column(dr, c), at_column(dm, c), at_column(de, c),
                      at_column(Fr, c), at_column(Ft, c), at_column(Ge, c)};
      if (!net_flux_column(q, r, work)) {
        bit[c] = kVicSingular;
        continue;
      }
      int seen = most.load();
      while (seen < r.iterations &&
             !most.compare_exchange_weak(seen, r.iterations));
      cycles += r.cycle, limited += r.limited, shorts += r.short_cells;
    }
  });
  bits.masked_fill_(
      (bits == 0) & (finite(dr) & finite(dm) & finite(de)).logical_not(),
      int32_t(kVicResultNonfinite));

  //// ---- a failed column keeps its increment; check_redo rejects the step
  ///---- ////
  auto failed = (bits != 0).view({-1, 1, 1});
  auto keep = [&](torch::Tensor &t, torch::Tensor const &old) {
    t = torch::where(failed, old, t);
  };
  keep(dr, Lr), keep(dm, Lm), keep(de, Le);
  keep(Fr, Ar), keep(Ft, At), keep(Ge, Ae);
  auto sbits = torch::zeros_like(_status);
  sbits.slice(0, pcoord->kl(), pcoord->ku() + 1)
      .slice(1, pcoord->jl(), pcoord->ju() + 1)
      .copy_(bits.view({pcoord->options->nx3(), pcoord->options->nx2()}));
  _status.bitwise_or_(sbits);
  _stage_failed.copy_(sbits != 0);
  _nf_stats[0] = std::max(_nf_stats[0].item<double>(), double(most.load()));
  _nf_stats[1] += cycles.load();
  _nf_stats[2] += limited.load();
  _nf_stats[3] += shorts.load();

  //// ---- the result: the solved increment replaces the explicit one ---- ////
  auto put = [&](torch::Tensor const &rho_rows, torch::Tensor const &mom,
                 torch::Tensor const &ene) {
    std::vector<torch::Tensor> r{rho_rows.narrow(0, 0, 1), mom, ene};
    if (ny > 0) r.push_back(rho_rows.narrow(0, 1, ny));
    return torch::cat(r, 0);
  };
  auto solved = put(grid(dr), grid(dm), grid(de));
  // what du holds now: the explicit increment, or the filter's change on top
  // of the first solution
  _du0.copy_(du);
  if (again) _du0.add_(base);
  du.copy_(_du0);
  du.index_put_(in, solved);
  _corr.copy_(du).sub_(_du0);

  // the transfers beyond those already posted
  auto net =
      put(grid(Fr), torch::cat({grid(torch::zeros_like(Ge)), grid(Ft)}, 0),
          grid(Ge));
  auto extra = net - _nf_net;
  _nf_net = net;
  auto area = pcoord->face_area1();
  auto spread = [&](torch::Tensor const &t) {  // to the register's faces
    auto full =
        torch::zeros({t.size(0), w.size(1), w.size(2), w.size(3)}, w.options());
    faces_of(full).copy_(t);
    return full;
  };
  auto mass = gases(extra).sum(0, true);
  auto a = area.narrow(-1, 0, w.size(-1));
  _mass_corr.zero_();
  _mass_corr[IVX].copy_(spread(mass)[0] * a);
  _mass_corr[IVZ].copy_(_mass_corr[IVX]);
  _mass_corr[IVY].copy_(spread(extra.narrow(0, IDN, 1))[0] * a);
  auto below = extra.narrow(-1, 0, nx1), above = extra.narrow(-1, 1, nx1);
  auto cell = (below - above) / pcoord->dx1f.narrow(0, is, nx1);
  _mass_corr[IDN].index_put_({in[1], in[2], in[3]}, cell[IDN]);
  if (ny > 0)
    _mass_corr.narrow(0, ICY, ny).index_put_(in, cell.narrow(0, ICY, ny));

  if (reg != nullptr && reg->keeps(1, "vic.mass_total")) {
    double const rate = 1. / post_dt.value();
    reg->add(1, "vic.mass_dry", {IDN}, spread(extra.narrow(0, IDN, 1)) * rate);
    if (ny > 0) {
      std::vector<int> r(ny);
      for (int n = 0; n < ny; ++n) r[n] = ICY + n;
      reg->add(1, "vic.mass_species", r,
               spread(extra.narrow(0, ICY, ny)) * rate);
    }
    reg->add(1, "vic.momentum_t", {IVY, IVZ},
             spread(extra.narrow(0, IVY, 2)) * rate);
    reg->keep(1, "vic.mass_total", spread(mass) * rate);
    // vertical momentum and energy, the transfers included, as cell amounts
    auto amount = torch::zeros_like(solved);
    for (int r : {int(IVX), int(IPR)})
      amount[r] = _corr[r].index({in[1], in[2], in[3]});
    reg->cell_amount(
        "vic.cell", amount * pcoord->cell_volume().index({in[1], in[2], in[3]}),
        reg->weight2(), AmountKind::cell_source);
  }
  return _corr;
}

}  // namespace snap
