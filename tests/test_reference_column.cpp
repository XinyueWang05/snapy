// external
#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

// C/C++
#include <cmath>
#include <dirent.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <fstream>
#include <limits>

// torch
#include <torch/torch.h>

// snap
#include <snap/snap.h>

#include <snap/coord/coordinate.hpp>
#include <snap/hydro/reference_column.hpp>
#include <snap/layout/layout.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/output/restart.hpp>
#include <snap/output/restart_metadata.hpp>

using namespace snap;

// The static column of dynamics.perturbation (CANOE-77): built once per run
// on the global x1 grid from the deck profile, never from the initial state.

namespace {
double const kRd = 287., kKappa = 2. / 7., kGrav1 = -9.8;

ReferenceColumnOptions theta_column() {
  auto op = std::make_shared<ReferenceColumnOptionsImpl>();
  op->pressure = 1.e5;
  op->height = {0., 6.4e3};
  op->theta = {300., 312.};
  return op;
}

ReferenceColumn dry(ReferenceColumnOptions const& op, torch::Tensor x1f,
                    int k0) {
  return build_reference_column(
      op, x1f, k0, kGrav1, [](std::vector<double> const&) { return 1. / kRd; },
      kKappa, {});
}

//! max over cells of |(p_hi - p_lo) - grav1 rho dz| / ulp(max(p_lo, p_hi))
double c1_residual_ulps(ReferenceColumn const& c, torch::Tensor const& x1f) {
  auto dz = x1f.narrow(0, 1, x1f.size(0) - 1) - x1f.narrow(0, 0, x1f.size(0) - 1);
  int n = dz.size(0);
  auto dp = c.pres_f.narrow(0, 1, n) - c.pres_f.narrow(0, 0, n);
  auto res = (dp - kGrav1 * c.rho_c * dz).abs();
  auto pmax = torch::maximum(c.pres_f.narrow(0, 1, n), c.pres_f.narrow(0, 0, n));
  return (res / (pmax * std::numeric_limits<double>::epsilon()))
      .max()
      .item<double>();
}

std::string deck(std::string const& name,
                 std::function<void(YAML::Node&)> edit) {
  auto node = YAML::LoadFile("test_reference_column.yaml");
  edit(node);
  char cwd[4096];
  auto path = std::string(getcwd(cwd, sizeof cwd)) + "/test_reference_column_" +
              name + ".yaml";
  std::ofstream(path) << node;
  return path;
}

Variables initial_state(MeshBlock const& block, double bubble) {
  auto const& c = block->pcoord;
  auto w = torch::zeros({block->phydro->peos->nvar(), c->options->nc3(),
                         c->options->nc2(), c->options->nc1()},
                        torch::kFloat64);
  auto z = c->x1v.view({1, 1, -1});
  // isothermal 290 K: hydrostatic only roughly, which the reference must
  // not notice
  w[IPR] = (1.e5 * torch::exp(-z / (kRd * 290. / 9.8))).expand_as(w[IPR]);
  w[IDN] = w[IPR] / (kRd * 290.) * (1. + bubble * (z > 2.e3).to(torch::kFloat64));
  w[ICY].fill_(5.e-3);
  return {{"hydro_w", w}};
}

// std::filesystem is avoided: its symbols clash with libtorch's copy here
std::string one_restart(std::string const& dir) {
  std::string found;
  if (auto* d = opendir(dir.c_str())) {
    while (auto* e = readdir(d))
      if (std::string(e->d_name).find("final.restart") != std::string::npos)
        found = dir + "/" + e->d_name;
    closedir(d);
  }
  return found;
}

struct TmpDir {
  std::string old, dir;
  TmpDir() {
    char cwd[4096], tmpl[] = "/tmp/test_reference_column_XXXXXX";
    old = getcwd(cwd, sizeof cwd);
    dir = mkdtemp(tmpl);
    EXPECT_EQ(chdir(dir.c_str()), 0);
  }
  ~TmpDir() {
    EXPECT_EQ(chdir(old.c_str()), 0);
    std::system(("rm -rf " + dir).c_str());
  }
};
}  // namespace

// (1) C1 holds to rounding, on a uniform and on a stretched grid, both ways
// from the bottom face; theta is recovered from T and p_c
TEST(ReferenceColumn, face_recurrence_is_discretely_hydrostatic) {
  auto uniform = torch::linspace(-400., 6800., 73, torch::kFloat64);
  auto k = torch::arange(0, 49, torch::kFloat64);
  auto stretched = 100. * (k - 4.) + 2. * (k - 4.) * (k - 4.).abs();
  for (auto [x1f, k0] : {std::pair{uniform, 4}, std::pair{stretched, 4}}) {
    auto c = dry(theta_column(), x1f, k0);
    EXPECT_EQ(c.pres_f[k0].item<double>(), 1.e5);
    double ulps = c1_residual_ulps(c, x1f);
    std::printf("C1 residual: max %.2f ulp of p over %ld cells\n", ulps,
                (long)c.rho_c.size(0));
    EXPECT_LE(ulps, 2.);
    auto zc = 0.5 * (x1f.narrow(0, 0, x1f.size(0) - 1) + x1f.narrow(0, 1, x1f.size(0) - 1));
    auto theta = c.temp_c * torch::pow(1.e5 / c.pres_c, kKappa);
    auto want = 300. + 12. * (zc / 6.4e3).clamp(0., 1.);
    EXPECT_LE(((theta - want).abs() / want).max().item<double>(), 1.e-13);
    EXPECT_TRUE(torch::equal(c.pres_c, 0.5 * (c.pres_f.narrow(0, 0, zc.size(0)) +
                                              c.pres_f.narrow(0, 1, zc.size(0)))));
  }
}

// (2) every block of every x1 decomposition holds the same bits as the
// undecomposed column at the same cells and faces
TEST(ReferenceColumn, identical_on_every_block) {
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
  auto c0 = dry(theta_column(), whole->global_x1f(), whole->x1f_ghosts());
  auto [cells0, faces0] = column_slice(c0, *whole);
  for (int nb1 : {2, 4}) {
    for (int rank = 0; rank < nb1; ++rank) {
      auto op = make();
      auto lo = LayoutOptionsImpl::create();
      lo->type("cubed").pz(nb1).world_size(nb1).rank(rank);
      op->repartition(lo);
      auto c = dry(theta_column(), op->global_x1f(), op->x1f_ghosts());
      auto [cells, faces] = column_slice(c, *op);
      int ng = op->nghost(), i0 = op->ix1();
      EXPECT_TRUE(torch::equal(cells, cells0.narrow(1, i0, op->nc1())))
          << "nb1=" << nb1 << " rank=" << rank;
      EXPECT_TRUE(torch::equal(faces, faces0.narrow(0, i0, op->nc1() + 1)))
          << "nb1=" << nb1 << " rank=" << rank;
      EXPECT_EQ(cells.size(1), op->nx1() + 2 * ng);
    }
  }
}

// (3) the reference is the deck column, not the initial state: two initial
// states give the same hydro.ref bits, and the stored state is the departure
TEST(ReferenceColumn, reference_is_the_deck_column_not_the_initial_state) {
  auto path = deck("initial", [](YAML::Node&) {});
  torch::Tensor u0[2], cells[2];
  for (int b : {0, 1}) {
    auto block = MeshBlock(MeshBlockOptionsImpl::from_yaml(path));
    block->to(torch::kCPU, torch::kFloat64);
    auto vars = initial_state(block, b ? 0.01 : 0.);
    block->initialize(vars);
    u0[b] = block->phydro->u_ref().clone();
    cells[b] = block->phydro->column_cells().clone();
    // the stored rows are the departure: stored + u0 = W->U(total), interior
    auto in = block->part({0, 0, 0}, PartOptions().exterior(false));
    auto total = block->phydro->peos->compute("W->U", {vars.at("hydro_w").clone()});
    auto sum = block->phydro->total_u(vars.at("hydro_u"));
    for (int row : {(int)IDN, (int)IPR}) {
      auto err = (sum.index(in)[row] - total.index(in)[row]).abs() /
                 total.index(in)[row].abs();
      EXPECT_LE(err.max().item<double>(), 1.e-14) << "row " << row;
    }
    // the vapor row of the column is the deck profile at the cell centres
    auto z = block->pcoord->x1v;
    auto y = 1.e-2 + (1.e-3 - 1.e-2) * (z / 6.4e3).clamp(0., 1.);
    EXPECT_LE((cells[b][3] - y).abs().max().item<double>(), 1.e-17);
  }
  EXPECT_TRUE(torch::equal(u0[0], u0[1]));
  EXPECT_TRUE(torch::equal(cells[0], cells[1]));
  EXPECT_EQ(u0[0].scalar_type(), torch::kFloat64);
  std::remove(path.c_str());
}

// (4) the column rides the restart with the #367 metadata and comes back
// bit for bit; the resumed state is the stored state
TEST(ReferenceColumn, restart_round_trip) {
  auto path = deck("restart", [](YAML::Node&) {});
  TmpDir tmp;
  auto a = MeshBlock(MeshBlockOptionsImpl::from_yaml(path));
  a->to(torch::kCPU, torch::kFloat64);
  auto va = initial_state(a, 0.01);
  a->initialize(va);
  a->make_outputs(va, 0., true);
  auto file = one_restart(tmp.dir);
  ASSERT_FALSE(file.empty());

  auto data = load_restart(file, 0);
  for (auto key : kHydroReferenceColumn) EXPECT_TRUE(data.count(key)) << key;
  ASSERT_TRUE(data.count(kHydroRestartMetadata));
  EXPECT_EQ(data.at(kHydroRestartMetadata)[0].item<int64_t>(),
            kHydroRestartVersion);

  auto b = MeshBlock(MeshBlockOptionsImpl::from_yaml(path));
  b->to(torch::kCPU, torch::kFloat64);
  Variables vb;
  b->initialize(vb, file.c_str());
  EXPECT_TRUE(torch::equal(b->phydro->column_cells(), a->phydro->column_cells()));
  EXPECT_TRUE(torch::equal(b->phydro->column_faces(), a->phydro->column_faces()));
  EXPECT_TRUE(torch::equal(b->phydro->u_ref(), a->phydro->u_ref()));
  EXPECT_TRUE(torch::equal(vb.at("hydro_u"), va.at("hydro_u")));
  std::remove(path.c_str());
}

// (5) key on without a reference is refused, naming the reason: no column in
// the deck, and a restart file without one
TEST(ReferenceColumn, key_on_without_a_reference_is_refused) {
  auto none = deck("none", [](YAML::Node& n) { n["dynamics"].remove("reference-column"); });
  try {
    MeshBlock(MeshBlockOptionsImpl::from_yaml(none));
    FAIL() << "a perturbation deck without a reference column was accepted";
  } catch (c10::Error const& e) {
    EXPECT_NE(std::string(e.what()).find("needs a reference column"),
              std::string::npos)
        << e.what();
  }

  // a restart written by an anomaly run carries no column
  auto anomaly = deck("anomaly", [](YAML::Node& n) {
    n["dynamics"]["perturbation"] = false;
    n["dynamics"]["anomaly"] = true;
  });
  auto key_on = deck("key_on", [](YAML::Node&) {});
  TmpDir tmp;
  auto a = MeshBlock(MeshBlockOptionsImpl::from_yaml(anomaly));
  a->to(torch::kCPU, torch::kFloat64);
  auto va = initial_state(a, 0.);
  a->initialize(va);
  a->make_outputs(va, 0., true);
  auto file = one_restart(tmp.dir);
  ASSERT_FALSE(file.empty());
  auto b = MeshBlock(MeshBlockOptionsImpl::from_yaml(key_on));
  b->to(torch::kCPU, torch::kFloat64);
  Variables vb;
  try {
    b->initialize(vb, file.c_str());
    FAIL() << "a restart without a reference column was accepted";
  } catch (c10::Error const& e) {
    EXPECT_NE(std::string(e.what()).find("no reference column"),
              std::string::npos)
        << e.what();
  }
  for (auto p : {none, anomaly, key_on}) std::remove(p.c_str());
}
