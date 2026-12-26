// C/C++
#include <cmath>
#include <cstdio>

// external
#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include "cuda_test_gate.hpp"

// torch
#include <torch/torch.h>

// snap
#include <snap/snap.h>

#include <snap/forcing/forcing.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/hydro/sweep.hpp>
#include <snap/mesh/meshblock.hpp>

using namespace snap;

namespace {

// Reflecting column, WENO5, gravity on, implicit correction off.
// One upper cell is dipped (1e-4) and the cell below it is cut to 0.2, so the
// well-balanced reconstruction overshoots non-positive and the positivity
// floor fires. When the floor writes the adjacent cell's density, the mass
// flux at that face is -6.3e-11. Writing the density reference dsf instead,
// with that same reference, makes it -9.5e-8. When the reference is still the
// bottom-anchored isentrope, it is -1.3e-6.
std::shared_ptr<MeshBlockImpl> make_block(torch::Device device) {
  auto options = MeshBlockOptionsImpl::from_yaml("test_face_floor.yaml");
  auto gravity = ConstGravityOptionsImpl::create();
  gravity->grav1(-10.);
  options->hydro()->grav() = gravity;
  options->hydro()->icorr() = nullptr;
  auto block = std::make_shared<MeshBlockImpl>(options);
  block->to(device, torch::kFloat64);
  return block;
}

//! the dipped column, one forward; returns the block (fluxes in flux1())
std::shared_ptr<MeshBlockImpl> dipped_column(torch::Device device,
                                             double pscale) {
  auto block = make_block(device);
  auto coord = block->pcoord;
  int iu = coord->iu();
  int dipped = iu - 1;

  auto w = torch::zeros({block->phydro->peos->nvar(), coord->options->nc3(),
                         coord->options->nc2(), coord->options->nc1()},
                        torch::dtype(torch::kFloat64).device(device));
  auto rho = torch::exp(-coord->x1v / 2.);
  rho.select(-1, dipped).mul_(1.e-4);
  rho.select(-1, dipped - 1).mul_(0.2);
  w[IDN].copy_(rho);
  w[IPR].copy_(torch::exp(-coord->x1v / 2.) * pscale);

  auto u = block->phydro->peos->compute("W->U", {w});
  Variables vars;
  vars["hydro_w"] = torch::empty_like(w);
  block->phydro->forward(1.e-4, u, vars);
  return block;
}

void face_floor_uses_adjacent_density(torch::Device device) {
  auto block = dipped_column(device, 1.e5);
  int dipped = block->pcoord->iu() - 1;

  auto mass = block->phydro->flux1()[IDN];
  auto mom = block->phydro->flux1()[IVX];
  ASSERT_EQ(mass.device(), device);
  double dipped_mass = mass.select(-1, dipped).item<double>();
  double dipped_mom = mom.select(-1, dipped).item<double>();
  double lower_mass = mass.select(-1, 4).item<double>();

  // The column is not in balance, so a face away from the dip still carries
  // an O(1) mass flux. A run that dropped every flux would not pass.
  EXPECT_NEAR(lower_mass, 4.07888, 1.e-3);
  // The cell reference does not follow the dip, rho' there stays large and
  // the floor fires on this face, in every arm (ctest test_face_floor and
  // test_face_floor_x1_centroid), to every digit.
  EXPECT_LT(std::abs(dipped_mass), 1.e-9);
  EXPECT_GT(dipped_mom, 0.03042);
}

// at p = 10 e^{-x/2} the kernel's reference does not follow the dip; the
// overshoot is floored to the adjacent density: the same flux in every arm
// (with the linear/ln wall continuation of rho/p, and the face density from
// the x1 linear rows on dref, which sets the flux of the floored face:
// 2.83191e-8 with the earlier face density)
void face_floor_fires_on_an_unresolved_column(torch::Device device) {
  auto block = dipped_column(device, 10.);
  int dipped = block->pcoord->iu() - 1;
  double dipped_mass =
      block->phydro->flux1()[IDN].select(-1, dipped).item<double>();
  std::printf("p = 10 e^{-x/2}: dipped face mass flux %.4e\n", dipped_mass);
  EXPECT_NEAR(dipped_mass, 1.28524e-8, 1.e-5 * 1.28524e-8);
}

// C5, FaceFloor (C.rst 3.7, section 5 "floor counts equal the faces
// changed"): the reconstruction's floors count exactly the faces they
// change. One cell has a negative density and another a negative pressure,
// so their faces reconstruct below the floors. V3 C10: the shock path
// (one scheme for every variable) floors density and pressure too.
void floor_counts_equal_the_faces_changed(torch::Device device,
                                          bool shock = false) {
  constexpr int kX1 = 3;  // the x1 axis of w (nvar, nc3, nc2, nc1)
  auto options = MeshBlockOptionsImpl::from_yaml("test_face_floor.yaml");
  options->hydro()->eos()->limiter() = true;
  options->hydro()->recon1()->shock() = shock;
  auto block = std::make_shared<MeshBlockImpl>(options);
  block->to(device, torch::kFloat64);
  auto coord = block->pcoord;
  auto w = torch::ones({block->phydro->peos->nvar(), coord->options->nc3(),
                        coord->options->nc2(), coord->options->nc1()},
                       torch::dtype(torch::kFloat64).device(device));
  w[IPR].fill_(1.e5);
  w[IDN].select(-1, 10).fill_(-5.);
  w[IPR].select(-1, 20).fill_(-5.e5);

  auto recon = block->phydro->precon1;
  auto raw = recon->forward(w, kX1, /*floor=*/false).clone();
  auto out = recon->forward(w, kX1);
  // the one counting path: the sweep's post of the masks, the monitor's sum
  auto& mon = block->phydro->flux_register().monitor();
  post_face_floors(*recon, mon, kX1, w[IDN], w[IPR]);
  mon.flush_counts();
  auto n = [&](char const* name) {
    return mon.counters[mon.counter_index(name)].item<int64_t>();
  };

  int nghost = recon->pinterp1->stencils() / 2 + 1;
  int il = nghost, iu = w.size(kX1) - nghost;
  auto changed = [&](int var) {
    return (out.select(1, var) != raw.select(1, var))
        .narrow(kX1, il, iu + 2 - il)
        .sum()
        .item<int64_t>();
  };
  EXPECT_GT(changed(IDN), 0);
  EXPECT_GT(changed(IPR), 0);
  EXPECT_EQ(n("face_floor.rho"), changed(IDN));
  EXPECT_EQ(n("face_floor.p"), changed(IPR));
  EXPECT_EQ(n("face_floor.species"), 0);
}

// ... and the hydro posts them, with the well-balanced fallbacks, into the
// monitor's face_floor.* counters: the dipped column's fallback on the
// dipped face shows in face_floor.rho
void face_floor_counter_sees_the_fallback(torch::Device device) {
  auto block = dipped_column(device, 1.e5);
  auto& mon = block->phydro->flux_register().monitor();
  auto count = [&](std::string const& name) {
    mon.flush_counts();  // the masks wait in the stage's batch (V3 S4)
    return mon.counters[mon.counter_index(name)].item<int64_t>();
  };
  EXPECT_GE(count("face_floor.rho"), 1);
  EXPECT_EQ(count("face_floor.species"), 0);
}

}  // namespace

TEST(hydro, face_floor_uses_adjacent_density) {
  face_floor_uses_adjacent_density(torch::kCPU);
}

TEST(hydro, face_floor_fires_on_an_unresolved_column) {
  face_floor_fires_on_an_unresolved_column(torch::kCPU);
}

TEST(hydro, face_floor_uses_adjacent_density_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  face_floor_uses_adjacent_density(torch::Device(torch::kCUDA, 0));
}

// the unresolved column on the GPU floors the same face: its mass flux is the
// CPU's, to the CPU check's relative tolerance (the CPU value is pinned above)
TEST(hydro, face_floor_fires_on_an_unresolved_column_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  auto dipped_mass = [](torch::Device device) {
    auto block = dipped_column(device, 10.);
    int dipped = block->pcoord->iu() - 1;
    return block->phydro->flux1()[IDN].select(-1, dipped).item<double>();
  };
  double cpu = dipped_mass(torch::kCPU);
  double cuda = dipped_mass(torch::Device(torch::kCUDA, 0));
  std::printf(
      "p = 10 e^{-x/2}: dipped face mass flux %.4e (CUDA), %.4e (CPU)\n", cuda,
      cpu);
  EXPECT_NEAR(cuda, cpu, 1.e-5 * std::abs(cpu));
}

TEST(hydro, floor_counts_equal_the_faces_changed) {
  floor_counts_equal_the_faces_changed(torch::kCPU);
}

TEST(hydro, shock_path_floors_density_and_pressure) {
  floor_counts_equal_the_faces_changed(torch::kCPU, /*shock=*/true);
}

TEST(hydro, shock_path_floors_density_and_pressure_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  floor_counts_equal_the_faces_changed(torch::Device(torch::kCUDA, 0),
                                       /*shock=*/true);
}

// V3 C10: one shock default, false, in code as in YAML (a deck with no
// reconstruct section, or no shock key, reads false)
TEST(hydro, shock_defaults_to_false) {
  EXPECT_FALSE(ReconstructOptionsImpl::create()->shock());
  auto node = YAML::Load("vertical: {type: weno5}");
  EXPECT_FALSE(ReconstructOptionsImpl::from_yaml(node, "vertical")->shock());
  EXPECT_FALSE(ReconstructOptionsImpl::from_yaml(node, "horizontal")->shock());
}

TEST(hydro, face_floor_counter_sees_the_fallback) {
  face_floor_counter_sees_the_fallback(torch::kCPU);
}

TEST(hydro, floor_counts_equal_the_faces_changed_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  floor_counts_equal_the_faces_changed(torch::Device(torch::kCUDA, 0));
}
