// Booked wall total of the hydro and tracer registers for one rk3 stage 0
// (w2 = 1). A source posts one unit of energy flux on every x1 face; both
// walls are prescribed, so the hydro energy booking is -2 A dt.
#include <gtest/gtest.h>
#include <snap/snap.h>
#include <torch/torch.h>

#include <cstdio>
#include <fstream>
#include <memory>
#include <snap/diagnostics/budget.hpp>
#include <snap/forcing/source_term.hpp>
#include <snap/hydro/flux_register.hpp>
#include <snap/layout/seam_register.hpp>
#include <snap/mesh/meshblock.hpp>
using namespace snap;
#ifndef PROBE_DEVICE
#define PROBE_DEVICE torch::kCUDA  // -DPROBE_DEVICE=torch::kCPU for the CPU run
#endif

struct WallPoster : SourceTerm {
  WallPoster() {
    decl_.name = "test.wall_poster";
    decl_.rows = kEnergy;
  }
  void add(torch::Tensor, StageState const&) override {}
  void post_fluxes(FluxRegister& reg, StageState const&) override {
    auto t = reg.total(1);
    reg.add(1, decl_.name, {IPR},
            torch::ones({1, t.size(1), t.size(2), t.size(3)}, t.options()));
  }
};

std::string deck(bool key, char const* tracer, bool limiter) {
  std::string s = R"(
reference-state: {Tref: 0., Pref: 1.e5}
species:
  - {name: dry, composition: {O: 0.42, N: 1.56, Ar: 0.01}, cv_R: 2.5}
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 6.4e3, x2min: 0., x2max: 1.6e3, x3min: 0., x3max: 1.}
  cells: {nx1: 32, nx2: 4, nx3: 1, nghost: 3}
distribute: {layout: slab, nb2: 1, nb3: 1, verbose: false}
dynamics:
  equation-of-state: {type: ideal-moist,
    density-floor: 1.e-10, pressure-floor: 1.e-10, limiter: )";
  s += limiter ? "true}\n" : "false}\n";
  if (key) {
    s += "  perturbation: true\n  precision: float32\n";
    s += "  reference-column: {pressure: 1.e5, height: [0., 6.4e3],\n"
         "    potential-temperature: [300., 300.]}\n";
    if (std::string(tracer) == "float32") s += "  tracer-precision: float32\n";
  }
  s += R"(  reconstruct:
    vertical: {type: weno5, scale: false, shock: false}
    horizontal: {type: weno5, scale: false, shock: false}
  riemann-solver: {type: lmars}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: periodic, x2-outer: periodic}
integration: {type: rk3, cfl: 0.9, implicit-scheme: 0, nlim: -1, tlim: 1.e6, ncycle_out: 0}
forcing: {const-gravity: {grav1: -9.8}}
)";
  if (std::string(tracer) != "none") s += "scalar: {nvar: 1, names: [dye]}\n";
  return s;
}

MeshBlock make(bool key, char const* tracer, bool limiter, Variables& vars) {
  char f[] = "/tmp/r479-probe-XXXXXX";
  close(mkstemp(f));
  std::ofstream(f) << deck(key, tracer, limiter);
  auto b = MeshBlock(MeshBlockOptionsImpl::from_yaml(f));
  std::remove(f);
  b->to(PROBE_DEVICE);
  auto co = b->pcoord;
  auto w = torch::zeros({b->phydro->peos->nvar(), co->options->nc3(),
                         co->options->nc2(), co->options->nc1()},
                        torch::TensorOptions().dtype(torch::kFloat64).device(PROBE_DEVICE));
  auto x1 = co->x1v.view({1, 1, -1}).to(torch::kFloat64);
  double const Rd = 8.314462618 / 29.e-3, cp = 3.5 * Rd;
  auto T = 300. - 9.8 * x1 / cp;
  w[IPR] = 1.e5 * (T / 300.).pow(cp / Rd);
  w[IDN] = w[IPR] / (Rd * T);
  vars["hydro_w"] = w;
  if (std::string(tracer) != "none")
    vars["scalar_r"] = torch::full_like(w.narrow(0, 0, 1), 1.e-3);
  b->initialize(vars);
  return b;
}

TEST(Probe, full_stage) {
  for (bool key : {true, false})
    for (char const* tr : {"none", "auto", "float32"})
      for (bool lim : {false, true}) {
        if (!key && std::string(tr) == "float32") continue;
        Variables v;
        auto b = make(key, tr, lim, v);
        b->phydro->sources.add(std::make_shared<WallPoster>());
        auto& reg = b->phydro->flux_register();
        for (int d = 1; d <= 3; ++d)
          if (reg.total(d).defined()) reg.request_step_field(d);
        double dt = 0.25;
        b->forward(v, dt, 0);
        auto co = b->pcoord;
        auto a = co->face_area1().to(torch::kFloat64);
        // the register books over total(1)'s whole wall planes, ghosts included
        double A = (a.select(2, co->il()).sum() + a.select(2, co->iu() + 1).sum())
                       .item<double>();
        auto h = reg.monitor().amounts("boundary.prescribed");
        double sw = std::string(tr) == "none" ? 0.
                    : b->pscalar->freg.monitor().amounts("boundary.prescribed")[0].item<double>();
        std::printf("DEV full key=%d tracer=%s lim=%d hydro_u=%s/%s scalar_s=%s/%s "
                    "hydro_amounts=%s/%s tracer_amounts=%s/%s\n", key, tr, lim,
                    v.at("hydro_u").device().str().c_str(),
                    torch::toString(v.at("hydro_u").scalar_type()),
                    v.count("scalar_s") ? v.at("scalar_s").device().str().c_str() : "-",
                    v.count("scalar_s") ? torch::toString(v.at("scalar_s").scalar_type()) : "-",
                    h.device().str().c_str(), torch::toString(h.scalar_type()),
                    std::string(tr) == "none" ? "-" : b->pscalar->freg.monitor().amounts("boundary.prescribed").device().str().c_str(),
                    std::string(tr) == "none" ? "-" : torch::toString(b->pscalar->freg.monitor().amounts("boundary.prescribed").scalar_type()));
        BudgetConsumer bc;
        auto bnd = bc.boundary(*b, v, reg);
        std::printf(
            "FULL key=%d tracer=%-7s limiter=%d F(hydro)=%s F(tracer)=%s booked[E]=%.17g "
            "expected=%.17g budget.boundary[E]=%.3e tracer_booked=%.3e\n",
            key, tr, lim, torch::toString(reg.total(1).scalar_type()),
            std::string(tr) == "none"
                ? "-"
                : torch::toString(b->pscalar->freg.total(1).scalar_type()),
            h[IPR].item<double>(), -A * dt, bnd[IPR].item<double>(), sw);
      }
}

// The block's own hydro and tracer registers, one stage by hand, wired to
// the wall batch(es) the way the tree under test wires them (CAND_C: one
// batch per register). Every row of x1 face fluxes holds v = 1/3 (not exact
// in FP32 or FP64) before the walls are prescribed to zero, so each booked
// row is -v * A, A the two wall planes' face area (ghost faces included).
TEST(Probe, block_registers_manual_stage) {
  for (bool key : {true, false})
    for (char const* tr : {"auto", "float32"}) {
      if (!key && std::string(tr) == "float32") continue;
      Variables v;
      auto b = make(key, tr, false, v);
      auto co = b->pcoord;
      auto& h = b->phydro->flux_register();
      auto& s = b->pscalar->freg;
      auto bh = std::make_shared<WallBatch>();
#ifdef CAND_C
      auto bs = std::make_shared<WallBatch>();
#else
      auto bs = bh;
#endif
      h.set_wall_batch(bh);
      s.set_wall_batch(bs);
      double const val = 1.0 / 3.0;
      auto a = co->face_area1().to(torch::kFloat64);
      double A = (a.select(2, co->il()).sum() + a.select(2, co->iu() + 1).sum())
                     .item<double>();
      for (int step = 0; step < 3; ++step) {
        bh->begin_stage();
        if (bs != bh) bs->begin_stage();
        for (auto* r : {&h, &s}) {
          r->begin_step();
          r->begin_stage(0, b->pintg->stages[0]);
          r->total(1).fill_(val);
          supply_prescribed(*r, b.get(), {});
          r->apply_prescribed(1);
        }
        auto st_h = bh->storage(), st_s = bs->storage();
        bh->flush();
        if (bs != bh) bs->flush();
        for (auto* r : {&h, &s}) r->end_stage(1.);
        auto hb = h.monitor().amounts("boundary.prescribed");
        auto sb = s.monitor().amounts("boundary.prescribed");
        double ex = -val * A;
        std::printf("DEV manual key=%d tracer=%s step=%d hydro_u=%s/%s scalar_s=%s/%s "
                    "F1 hydro=%s tracer=%s hydro_amounts=%s/%s tracer_amounts=%s/%s\n",
                    key, tr, step, v.at("hydro_u").device().str().c_str(),
                    torch::toString(v.at("hydro_u").scalar_type()),
                    v.at("scalar_s").device().str().c_str(),
                    torch::toString(v.at("scalar_s").scalar_type()),
                    h.total(1).device().str().c_str(), s.total(1).device().str().c_str(),
                    hb.device().str().c_str(), torch::toString(hb.scalar_type()),
                    sb.device().str().c_str(), torch::toString(sb.scalar_type()));
        std::printf(
            "MANUAL key=%d tracer=%-7s step=%d F(hydro)=%s F(tracer)=%s "
            "batch=%s/%s amounts=%s/%s hydro[IDN]=%.17g hydro[IPR]=%.17g "
            "tracer=%.17g expected=%.17g err_h=%.3e err_s=%.3e rel_s=%.3e\n",
            key, tr, step, torch::toString(h.total(1).scalar_type()),
            torch::toString(s.total(1).scalar_type()),
            torch::toString(st_h.scalar_type()), torch::toString(st_s.scalar_type()),
            torch::toString(hb.scalar_type()), torch::toString(sb.scalar_type()),
            hb[IDN].item<double>(), hb[IPR].item<double>(), sb[0].item<double>(),
            ex, hb[IPR].item<double>() - ex, sb[0].item<double>() - ex,
            (sb[0].item<double>() - ex) / ex);
      }
    }
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
