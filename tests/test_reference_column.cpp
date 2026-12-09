// The promises of the static column of dynamics.perturbation (CANOE-77).
// std::filesystem is avoided: its symbols clash with libtorch's copy here.
#include <dirent.h>
#include <gtest/gtest.h>
#include <snap/snap.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <fstream>
#include <kintera/thermo/thermo.hpp>
#include <limits>
#include <snap/coord/coordinate.hpp>
#include <snap/hydro/reference_column.hpp>
#include <snap/layout/layout.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/output/restart.hpp>
#include <snap/output/restart_metadata.hpp>

#include "cuda_test_gate.hpp"

using namespace snap;

namespace {
double const kRd = 287., kKappa = 2. / 7.;

ReferenceColumn dry(torch::Tensor x1f, int k0) {
  auto op = std::make_shared<ReferenceColumnOptionsImpl>();
  op->pressure = 1.e5, op->height = {0., 6.4e3}, op->theta = {300., 312.};
  return build_reference_column(
      op, x1f, k0, -9.8, [](std::vector<double> const&) { return 1. / kRd; },
      kKappa, {});
}

//! the fixture deck patched by YAML `patch`: a map merges into its section,
//! "-" removes the key, anything else replaces it
std::string deck(std::string const& name, std::string const& patch = "{}") {
  auto node = YAML::LoadFile("test_reference_column.yaml");
  auto is_cut = [](YAML::Node v) {
    return v.IsScalar() && v.as<std::string>() == "-";
  };
  for (auto sec : YAML::Load(patch)) {
    auto key = sec.first.as<std::string>();
    if (is_cut(sec.second))
      node.remove(key);
    else if (!sec.second.IsMap())
      node[key] = sec.second;
    else
      for (auto kv : sec.second)
        if (is_cut(kv.second))
          node[key].remove(kv.first.as<std::string>());
        else
          node[key][kv.first.as<std::string>()] = kv.second;
  }
  char cwd[4096];
  auto path = std::string(getcwd(cwd, sizeof cwd)) + "/rc_" + name + ".yaml";
  std::ofstream(path) << node;
  return path;
}

MeshBlock make_block(std::string const& path) {
  auto block = MeshBlock(MeshBlockOptionsImpl::from_yaml(path));
  block->to(torch::kCPU, torch::kFloat64);
  return block;
}

//! roughly hydrostatic totals (isothermal 290 K) with a bubble above 2 km
Variables initialize(MeshBlock block, double bubble) {
  auto const& c = block->pcoord;
  auto w = torch::zeros({block->phydro->peos->nvar(), c->options->nc3(),
                         c->options->nc2(), c->options->nc1()},
                        c->x1v.options().dtype(torch::kFloat64));
  auto z = c->x1v.view({1, 1, -1});
  w[IPR] = (1.e5 * torch::exp(-z / (kRd * 290. / 9.8))).expand_as(w[IPR]);
  w[IDN] =
      w[IPR] / (kRd * 290.) * (1. + bubble * (z > 2.e3).to(torch::kFloat64));
  if (w.size(0) > ICY) w[ICY].fill_(5.e-3);
  Variables vars{{"hydro_w", w}};
  block->initialize(vars);
  return vars;
}

//! max over cells of the stored column's own adjustment, |drho_i| / rho,
//! with its rows and e first rounded to `dtype` (CANOE-79)
double own_increment(MeshBlock block, torch::Dtype dtype) {
  auto c = block->phydro->column_cells().to(dtype).to(torch::kFloat64);
  int ny = c.size(0) - 3, n = c.size(1);
  auto w = torch::zeros({ny + ICY, 1, 1, n}, torch::kFloat64);
  w[IDN] = c[0].view({1, 1, n}), w[IPR] = c[1].view({1, 1, n});
  w.narrow(0, ICY, ny) = c.narrow(0, 3, ny).view({ny, 1, 1, n});
  auto e = block->phydro->peos->compute("W->I", {w}).view({n}).to(dtype);
  auto rows =
      torch::cat({(c[0] * (1. - c.narrow(0, 3, ny).sum(0))).unsqueeze(0),
                  c[0] * c.narrow(0, 3, ny)});
  auto inc =
      block->thermo()->equilibrate_reference(rows, e.to(torch::kFloat64)) -
      rows;
  return (inc.abs().amax(0) / c[0]).max().item<double>();
}

//! the restart file `block` writes at t = 0, in a fresh directory
struct Restart {
  std::string old, dir, file;
  Restart(MeshBlock block, Variables const& vars) {
    char cwd[4096], tmpl[] = "/tmp/rc_XXXXXX";
    old = getcwd(cwd, sizeof cwd), dir = mkdtemp(tmpl);
    EXPECT_EQ(chdir(dir.c_str()), 0);
    block->make_outputs(vars, 0., true);
    auto* d = opendir(dir.c_str());
    while (auto* e = readdir(d))
      if (std::string(e->d_name).find("final.restart") != std::string::npos)
        file = dir + "/" + e->d_name;
    closedir(d);
  }
  ~Restart() {
    EXPECT_EQ(chdir(old.c_str()), 0);
    std::system(("rm -rf " + dir).c_str());
  }
};
}  // namespace

// (1) C1 to 2 ulp of p, up and down from the bottom face, uniform (false)
// and stretched (true); theta comes back from T and p_c; p_c is the mean of
// its faces
class Hydrostatic : public testing::TestWithParam<bool> {};

TEST_P(Hydrostatic, to_round_off) {
  auto k = torch::arange(0, 49, torch::kFloat64) - 4.;
  auto x1f = GetParam() ? 100. * k + 2. * k * k.abs()
                        : torch::linspace(-400., 6800., 73, torch::kFloat64);
  auto c = dry(x1f, 4);
  int n = c.rho_c.size(0);
  auto lo = c.pres_f.narrow(0, 0, n), hi = c.pres_f.narrow(0, 1, n);
  auto dz = x1f.narrow(0, 1, n) - x1f.narrow(0, 0, n);
  auto ulps = ((hi - lo) + 9.8 * c.rho_c * dz).abs() /
              (torch::maximum(lo, hi) * std::numeric_limits<double>::epsilon());
  std::printf("C1 residual: max %.2f ulp of p\n", ulps.max().item<double>());
  EXPECT_LE(ulps.max().item<double>(), 2.);
  EXPECT_EQ(c.pres_f[4].item<double>(), 1.e5);
  std::printf(
      "dry: max |p_c - face mean| / p_c = %.3e\n",
      ((c.pres_c - 0.5 * (lo + hi)).abs() / c.pres_c).max().item<double>());
  EXPECT_TRUE(torch::equal(c.pres_c, 0.5 * (lo + hi)));
  auto zc = 0.5 * (x1f.narrow(0, 0, n) + x1f.narrow(0, 1, n));
  auto want = 300. + 12. * (zc / 6.4e3).clamp(0., 1.);
  auto theta = c.temp_c * torch::pow(1.e5 / c.pres_c, kKappa);
  EXPECT_LE(((theta - want).abs() / want).max().item<double>(), 1.e-13);
}
INSTANTIATE_TEST_SUITE_P(Grid, Hydrostatic, testing::Values(false, true));

// (2) every block of an nb1 split holds the undecomposed column's bits, and
// a block's reference is that column whatever its initial state: stored =
// total - column, the H2O row is the deck profile
class SameBits : public testing::TestWithParam<int> {};

TEST_P(SameBits, on_every_block_whatever_the_initial_state) {
  auto make = [] {
    auto op = CoordinateOptionsImpl::create();
    op->global_x1min(0.).global_x1max(6.4e3).global_nx1(32);
    op->global_x2min(0.).global_x2max(1.).global_nx2(1);
    op->global_x3min(0.).global_x3max(1.).global_nx3(1);
    op->x1min(0.).x1max(6.4e3).nx1(32).nghost(3);
    return op;
  };
  auto whole = make();
  whole->resolve_global_grid();
  auto [cells0, faces0] =
      column_slice(dry(whole->global_x1f(), whole->x1f_ghosts()), *whole);
  for (int rank = 0; rank < GetParam(); ++rank) {
    auto op = make();
    auto layout = LayoutOptionsImpl::create();
    layout->type("cubed").pz(GetParam()).world_size(GetParam()).rank(rank);
    op->repartition(layout);
    auto [cells, faces] =
        column_slice(dry(op->global_x1f(), op->x1f_ghosts()), *op);
    EXPECT_EQ(cells.size(1), op->nx1() + 2 * op->nghost());
    EXPECT_TRUE(torch::equal(cells, cells0.narrow(1, op->ix1(), op->nc1())));
    EXPECT_TRUE(
        torch::equal(faces, faces0.narrow(0, op->ix1(), op->nc1() + 1)));
  }
  auto path = deck("same_bits");
  torch::Tensor u0[2], col[2];
  for (int b : {0, 1}) {
    auto block = make_block(path);
    auto vars = initialize(block, 0.01 * b);
    u0[b] = block->phydro->u_ref().clone();
    col[b] = block->phydro->column_cells().clone();
    auto f = block->phydro->column_faces();
    auto mean =
        0.5 * (f.narrow(0, 0, f.size(0) - 1) + f.narrow(0, 1, f.size(0) - 1));
    std::printf("moist: max |p_c - face mean| / p_c = %.3e\n",
                ((col[b][1] - mean).abs() / col[b][1]).max().item<double>());
    auto in = block->part({0, 0, 0}, PartOptions().exterior(false));
    auto total =
        block->phydro->peos->compute("W->U", {vars["hydro_w"].clone()});
    auto sum = block->phydro->total_u(vars["hydro_u"]).index(in);
    for (int row : {(int)IDN, (int)IPR}) {
      auto t = total.index(in)[row];
      EXPECT_LE(((sum[row] - t).abs() / t.abs()).max().item<double>(), 1.e-14);
    }
    // the deck's water, now vapor + condensate after the equilibration
    auto y = 1.e-2 - 9.e-3 * (block->pcoord->x1v / 6.4e3).clamp(0., 1.);
    EXPECT_LE((col[b][3] + col[b][4] - y).abs().max().item<double>(), 1.e-16);
  }
  EXPECT_TRUE(torch::equal(u0[0], u0[1]));
  EXPECT_TRUE(torch::equal(col[0], col[1]));
  EXPECT_EQ(u0[0].scalar_type(), torch::kFloat64);
  std::remove(path.c_str());
}
INSTANTIATE_TEST_SUITE_P(Nb1, SameBits, testing::Values(2, 4));

// (5) the stage path holds the column at rest: stored rows exactly 0 after
// N RK3 steps (ideal-gas with LMARS and HLLC; ideal-moist, no reactions)
using RestCase = std::tuple<char const*, char const*>;
class Rest : public testing::TestWithParam<RestCase> {};

TEST_P(Rest, stays_exactly_at_rest) {
  auto [name, patch] = GetParam();
  auto path = deck(name, patch);
  for (auto dev : {torch::kCPU, torch::kCUDA}) {
    if (dev == torch::kCUDA && !snapy_cuda_test_enabled()) continue;
    auto block = make_block(path);
    block->to(dev);
    auto vars = initialize(block, 0.);
    // the state at rest is the column itself: stored rows of W->U(column)
    auto c = block->phydro->column_cells();
    auto w = torch::zeros_like(vars["hydro_w"]);
    w[IDN] = c[0].view({1, 1, -1}), w[IPR] = c[1].view({1, 1, -1});
    for (int n = 0; n < w.size(0) - ICY; ++n)
      w[ICY + n] = c[3 + n].view({1, 1, -1});
    auto u = block->phydro->peos->compute("W->U", {w});
    block->phydro->sub_reference_(u);
    vars["hydro_u"] = u, vars["hydro_w"] = w;
    auto u0 = u.clone();
    int nsteps = 10;
    for (int step = 0; step < nsteps; ++step) {
      double dt = block->max_time_step(vars);
      for (int stage = 0; stage < block->pintg->stages.size(); ++stage)
        block->forward(vars, dt, stage);
    }
    auto du = (vars["hydro_u"] - u0).abs();
    auto rho = block->phydro->dry_density(vars["hydro_u"]);
    auto vel = vars["hydro_u"].narrow(0, IVX, 3).abs().amax(0) / rho;
    std::printf(
        "rest %s (%s, %s), %d RK3 steps: max |rho'| %.3e, |u| %.3e, |E'| %.3e, "
        "|species - ref| %.3e\n",
        name, block->phydro->options->riemann()->type().c_str(),
        c10::DeviceTypeName(dev).c_str(), nsteps, du[IDN].max().item<double>(),
        vel.max().item<double>(), du[IPR].max().item<double>(),
        du.narrow(0, ICY, du.size(0) - ICY).numel()
            ? du.narrow(0, ICY, du.size(0) - ICY).max().item<double>()
            : 0.);
    EXPECT_EQ(du.max().item<double>(), 0.);
  }
  std::remove(path.c_str());
}
#define DRY                                                                   \
  "{reactions: '-', species: [{name: dry, composition: {N: 2}, cv_R: 2.5}], " \
  "dynamics: {equation-of-state: {type: ideal-gas, gammad: 1.4, weight: "     \
  "29.e-3}, reference-column: {pressure: 1.e5, potential-temperature: [300.]}"
INSTANTIATE_TEST_SUITE_P(
    Solver, Rest,
    testing::Values(
        RestCase{"dry_lmars", DRY "}}"},
        RestCase{"dry_hllc", DRY ", riemann-solver: {type: hllc}}}"},
        RestCase{"ideal_moist_lmars",
                 "{reactions: '-', dynamics: {reference-column: {pressure: "
                 "1.e5, potential-temperature: [300., 312.], height: [0., "
                 "6.4e3]}}}"}),
    [](auto const& p) { return std::string(std::get<0>(p.param)); });

// (6) initialize fills kintera's reference cache on the fresh and the restart
// path (CANOE-79 F4): the stage's zero-departure call returns exactly 0 and
// hits it (no reference solve: faster than a forced miss)
TEST(ReferenceColumn, initialize_fills_the_reference_cache) {
  for (auto dev : {torch::kCPU, torch::kCUDA}) {
    if (dev == torch::kCUDA && !snapy_cuda_test_enabled()) continue;
    // a restart loads onto the layout's device, which DEVICE sets
    setenv("DEVICE", dev == torch::kCUDA ? "cuda" : "cpu", 1);
    auto path = deck("cache");
    auto a = make_block(path);
    a->to(dev);
    auto va = initialize(a, 0.);
    Restart r(a, va);
    auto b = make_block(path);
    b->to(dev);
    Variables vb;
    b->initialize(vb, r.file.c_str());
    for (auto block : {a, b}) {
      auto rho = block->phydro->reference_rows();
      auto const& ub = block->phydro->u_ref_like(va["hydro_u"]);
      auto [rb, e] = block->phydro->reference_for(ub.sizes().slice(1));
      // the rows the setup call passed are the stored ones: a later call
      // returns the same storage (kintera#170 matches by storage in capture)
      auto again = block->phydro->reference_rows();
      EXPECT_EQ(again.data_ptr(), rho.data_ptr());
      EXPECT_EQ(again.strides(), rho.strides());
      // the setup call's views (reference_for) are the ones a stage forms
      // from the stored tensors (lane 3: expand to the block), rows and e
      auto const& u = block->phydro->u_ref_like(va["hydro_u"]);
      auto [rp, ep] = block->phydro->reference_for(u.sizes().slice(1));
      int64_t rows = rho.size(0);
      std::vector<int64_t> rs = {rows, u.size(1), u.size(2), u.size(3)};
      auto rstage = block->phydro->reference_rows().expand(rs);
      auto estage = block->phydro->u_ref()[1].expand(u.sizes().slice(1));
      for (auto [x, y] : {std::pair{rp, rstage}, std::pair{ep, estage}}) {
        EXPECT_EQ(x.data_ptr(), y.data_ptr());
        EXPECT_EQ(x.strides(), y.strides());
        EXPECT_EQ(x.sizes(), y.sizes());
      }
      auto call = [&] {
        auto t0 = std::chrono::steady_clock::now();
        auto out = block->thermo()->forward_increments(
            rb, e, torch::zeros_like(rb), torch::zeros_like(e), false);
        EXPECT_EQ(out.abs().max().item<double>(), 0.);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             t0)
            .count();
      };
      double hit = call();  // the first call after initialize
      block->thermo()->reset_reference_increment();
      double miss = call();
      std::printf("cache %s %s: first call %.3e s, forced miss %.3e s\n",
                  c10::DeviceTypeName(dev).c_str(),
                  block.get() == a.get() ? "fresh" : "restart", hit, miss);
      EXPECT_LT(hit, 0.8 * miss);
    }
    std::remove(path.c_str());
  }
  unsetenv("DEVICE");
}

// (7) a reference that varies across the block with uniform species (u0
// full, species0 a column) stores its kintera rows on the common shape
TEST(ReferenceColumn, rows_of_a_horizontally_varying_reference) {
  auto path =
      deck("varying", "{dynamics: {perturbation: false, anomaly: true}}");
  auto block = make_block(path);
  auto const& c = block->pcoord;
  auto w = torch::zeros({block->phydro->peos->nvar(), c->options->nc3(),
                         c->options->nc2(), c->options->nc1()},
                        torch::kFloat64);
  auto z = c->x1v.view({1, 1, -1});
  auto x = torch::arange(c->options->nc2(), torch::kFloat64).view({1, -1, 1});
  w[IPR] =
      1.e5 * torch::exp(-z / (kRd * 290. / 9.8)) * (1. + 1.e-3 * torch::cos(x));
  w[IDN] = 1.e5 * torch::exp(-z / (kRd * 290. / 9.8)).expand_as(w[IDN]) /
           (kRd * 290.);  // uniform across: the species rows collapse
  w[ICY].fill_(5.e-3);
  Variables vars{{"hydro_w", w}};
  block->initialize(vars);
  auto rows = block->phydro->reference_rows();
  EXPECT_EQ(block->phydro->u_ref().size(2), c->options->nc2());
  EXPECT_EQ(block->phydro->species_ref().size(2), 1);
  EXPECT_EQ(rows.sizes(),
            torch::IntArrayRef({3, 1, c->options->nc2(), c->options->nc1()}));
  EXPECT_TRUE(torch::equal(
      rows.narrow(0, 1, 2),
      block->phydro->species_ref().expand_as(rows.narrow(0, 1, 2))));
  std::remove(path.c_str());
}

// (3) the column rides the restart with the #367 metadata and comes back bit
// for bit, as do the reference and the stored state
TEST(ReferenceColumn, restart_round_trip_is_bitwise) {
  auto path = deck("restart");
  auto a = make_block(path);
  auto va = initialize(a, 0.01);
  Restart r(a, va);
  ASSERT_FALSE(r.file.empty());
  auto data = load_restart(r.file, 0);
  for (auto key : kHydroReferenceColumn) EXPECT_TRUE(data.count(key)) << key;
  ASSERT_TRUE(data.count(kHydroRestartMetadata));
  EXPECT_EQ(data.at(kHydroRestartMetadata)[0].item<int64_t>(),
            kHydroRestartVersion);
  auto b = make_block(path);
  Variables vb;
  b->initialize(vb, r.file.c_str());
  EXPECT_TRUE(
      torch::equal(b->phydro->column_cells(), a->phydro->column_cells()));
  EXPECT_TRUE(
      torch::equal(b->phydro->column_faces(), a->phydro->column_faces()));
  EXPECT_TRUE(torch::equal(b->phydro->u_ref(), a->phydro->u_ref()));
  EXPECT_TRUE(torch::equal(vb.at("hydro_u"), va.at("hydro_u")));
  // the equilibrated column stays under kintera's bound across the restart
  double eps = std::numeric_limits<double>::epsilon();
  double bound = kintera::ThermoYImpl::kReferenceIncrementBound;
  double rels[3] = {own_increment(a, torch::kFloat64),
                    own_increment(b, torch::kFloat64),
                    own_increment(b, torch::kFloat32)};
  for (auto [name, r] : {std::pair{"setup", rels[0]},
                         {"restart", rels[1]},
                         {"FP32 cast", rels[2]}})
    std::printf(
        "own increment, %s: %.3e of rho = %.1f eps64 (64 eps %.3e, "
        "bound %.3e)\n",
        name, r, r / eps, 64. * eps, bound);
  EXPECT_LE(rels[0], bound);
  EXPECT_EQ(rels[1], rels[0]);
  std::remove(path.c_str());
}

// (4) key on is refused naming the reason: at construction for a deck the
// mode does not cover; on resume from a restart without a column (written
// by an anomaly run)
using Refusal = std::tuple<char const*, char const*, char const*>;
class Refused : public testing::TestWithParam<Refusal> {};

TEST_P(Refused, naming_the_reason) {
  auto [name, patch, reason] = GetParam();
  auto path = deck(name, patch);
  try {
    if (std::string(name) == "restart_without_column") {
      auto run =
          deck("run", "{dynamics: {perturbation: false, anomaly: true}}");
      auto a = make_block(run);
      Restart r(a, initialize(a, 0.));
      std::remove(run.c_str());
      Variables vb;
      make_block(path)->initialize(vb, r.file.c_str());
    } else {
      initialize(make_block(path), 0.);
    }
    ADD_FAILURE() << name << ": accepted";
  } catch (c10::Error const& e) {
    EXPECT_NE(std::string(e.what()).find(reason), std::string::npos)
        << e.what();
  }
  std::remove(path.c_str());
}
INSTANTIATE_TEST_SUITE_P(
    Case, Refused,
    testing::Values(
        Refusal{"no_column", "{dynamics: {reference-column: '-'}}",
                "needs a reference column"},
        Refusal{"restart_without_column", "{}", "no reference column"},
        Refusal{"anomaly_on", "{dynamics: {anomaly: true}}",
                "replaces dynamics/anomaly"},
        Refusal{"perturbation_flux_on", "{dynamics: {perturbation-flux: true}}",
                "replaces dynamics/anomaly"},
        Refusal{"non_cartesian",
                "{geometry: {type: cylindrical, bounds: {x1min: 1.e3, x1max: "
                "7.4e3, x2min: 0., x2max: 0.1, x3min: 0., x3max: 1.}}}",
                "Cartesian grids only"},
        Refusal{"gravity_not_along_x1",
                "{forcing: {const-gravity: {grav1: -9.8, grav2: -1.}}}",
                "gravity along -x1 only"},
        Refusal{"unequilibrated_column",
                "{dynamics: {equation-of-state: {type: ideal-moist, uv-solver: "
                "kkt, max-iter: 1}}}",
                "perturbation is refused: the reference column is not"},
        Refusal{"riemann_roe", "{dynamics: {riemann-solver: {type: roe}}}",
                "it needs the lmars or hllc riemann solver"},
        Refusal{"x1_outflow",
                "{boundary-condition: {external: {x1-inner: outflow, x1-outer: "
                "reflecting, x2-inner: periodic, x2-outer: periodic}}}",
                "x1 inner boundary must be a reflecting wall"}),
    [](auto const& p) { return std::string(std::get<0>(p.param)); });

// (8) the x1 wall ghosts carry p' by even parity of its non-hydrostatic part:
// a cold layer on the ground in hydrostatic balance stays as near rest as
// with key off (an even mirror of p' drops rho' g dz at the wall)
TEST(ReferenceColumn, wall_ghosts_hold_a_cold_layer) {
  double const rd = 8.31446261815324 / 29.e-3, cp = 3.5 * rd;
  std::string path[2] = {
      deck("cold_off", DRY ", perturbation: false, reference-column: '-'}}"),
      deck("cold_on", DRY "}}")};
  for (auto dev : {torch::kCPU, torch::kCUDA}) {
    if (dev == torch::kCUDA && !snapy_cuda_test_enabled()) continue;
    double wmax[2];
    for (bool on : {false, true}) {
      auto block = make_block(path[on]);
      block->to(dev);
      auto const& c = block->pcoord;
      int ng = c->options->nghost();
      // theta 290 K at the ground to 300 K at 1 km; Exner integrated upward
      auto z = c->x1v.to(torch::kCPU, torch::kFloat64);
      auto th = 300. - 10. * (1. - z / 1.e3).clamp_min(0.);
      auto pi = torch::empty_like(z);
      auto zp = z.accessor<double, 1>();
      auto tp = th.accessor<double, 1>();
      auto pp = pi.accessor<double, 1>();
      pp[0] = 1. - 9.8 * zp[0] / (cp * tp[0]);
      for (int i = 1; i < z.size(0); ++i)
        pp[i] = pp[i - 1] -
                9.8 * (zp[i] - zp[i - 1]) / (cp * 0.5 * (tp[i] + tp[i - 1]));
      auto w = torch::zeros({block->phydro->peos->nvar(), c->options->nc3(),
                             c->options->nc2(), c->options->nc1()},
                            c->x1v.options().dtype(torch::kFloat64));
      auto p = (1.e5 * pi.pow(cp / rd)).to(w.device()).view({1, 1, -1});
      w[IPR] = p.expand_as(w[IPR]);
      w[IDN] = (p / (rd * (th * pi).to(w.device()).view({1, 1, -1})))
                   .expand_as(w[IDN]);
      Variables vars{{"hydro_w", w}};
      block->initialize(vars);
      for (int step = 0; step < 200; ++step)
        for (int stage = 0; stage < block->pintg->stages.size(); ++stage)
          block->forward(vars, 0.5, stage);
      wmax[on] = vars["hydro_w"][IVX]
                     .narrow(-1, ng, c->options->nc1() - 2 * ng)
                     .abs()
                     .max()
                     .item<double>();
      std::printf("cold layer key %s (%s), 100 s: max |w| %.3e m/s\n",
                  on ? "on" : "off", c10::DeviceTypeName(dev).c_str(),
                  wmax[on]);
    }
    EXPECT_LE(wmax[1], 2. * wmax[0]);
  }
  for (auto const& f : path) std::remove(f.c_str());
}
