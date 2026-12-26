// C/C++
#include <cstdio>

// external
#include <gtest/gtest.h>

// torch
#include <torch/torch.h>

// snap
#include <snap/snap.h>

#include <snap/hydro/hydro.hpp>
#include <snap/mesh/meshblock.hpp>

#include "device_testing.hpp"

using namespace snap;

namespace {

//! WENO5 faces along x2 of a one-cell dry slot between two moist cells, the
//! shape of the TJ16 species trigger; `limiter` switches the EOS limiter
torch::Tensor slot_faces(bool limiter) {
  auto options =
      MeshBlockOptionsImpl::from_yaml("test_species_face_clamp.yaml");
  options->hydro()->eos()->limiter() = limiter;
  auto block = std::make_shared<MeshBlockImpl>(options);
  block->to(torch::kCPU, torch::kFloat64);
  auto coord = block->pcoord;
  EXPECT_TRUE(block->phydro->precon23->options->shock());

  auto w = torch::zeros({block->phydro->peos->nvar(), coord->options->nc3(),
                         coord->options->nc2(), coord->options->nc1()},
                        torch::kFloat64);
  w[IDN].fill_(0.8);
  w[IPR].fill_(1.e5);
  w[ICY].fill_(1.e-16);
  int slot = coord->jl() + 6;
  w[ICY].select(1, slot - 1).fill_(4.7e-3);
  w[ICY].select(1, slot).fill_(2.5e-9);
  w[ICY].select(1, slot + 1).fill_(1.9e-5);
  return block->phydro->precon23->forward(w, /*DIM2=*/2);
}

}  // namespace

// Under shock: true the hydro reconstruction returned before the species
// floor of the non-shock path, so a WENO5 undershoot left negative vapor
// faces. With the EOS limiter on they are floored at zero, and the faces that
// were not negative keep their values bit for bit.
TEST(recon, shock_species_faces_are_floored) {
  auto raw = slot_faces(/*limiter=*/false);
  auto floored = slot_faces(/*limiter=*/true);

  double raw_min = raw.narrow(1, ICY, 1).min().item<double>();
  double floored_min = floored.narrow(1, ICY, 1).min().item<double>();
  std::printf("vapor faces: min %.6g unfloored, %.6g with the limiter on\n",
              raw_min, floored_min);
  ASSERT_LT(raw_min, 0.);  // the slot does undershoot
  EXPECT_GE(floored_min, 0.);

  auto keep = raw.narrow(1, ICY, 1) >= 0.;
  EXPECT_TRUE(torch::equal(raw.narrow(1, ICY, 1).masked_select(keep),
                           floored.narrow(1, ICY, 1).masked_select(keep)));
  // the non-species rows are not touched
  EXPECT_TRUE(torch::equal(raw.narrow(1, 0, ICY), floored.narrow(1, 0, ICY)));
}

TEST_P(DeviceTest, grouped_weno5_faces_use_active_coefficients) {
  auto options =
      MeshBlockOptionsImpl::from_yaml("test_species_face_clamp.yaml");
  options->hydro()->eos()->limiter(false);
  options->hydro()->recon1()->shock(false);
  auto block = std::make_shared<MeshBlockImpl>(options);
  auto recon = block->phydro->precon1;
  recon->to(device, torch::kFloat64);
  constexpr int n = 17, nvar = ICY + 2;
  auto opts = torch::TensorOptions().device(device).dtype(dtype);
  auto i = torch::arange(nvar * 2 * n * n, opts).reshape({nvar, 2, n, n});
  auto w = 2. + torch::sin(0.47 * i);
  auto face = torch::arange(n, opts.dtype(torch::kLong)).clamp(3, n - 3);
  double tol = dtype == torch::kFloat32 ? 2.e-6 : 2.e-13;
  auto check = [&](int dim) {
    auto actual = recon->forward(w, dim);
    for (int v = 0; v < nvar; ++v) {
      SCOPED_TRACE(::testing::Message() << "variable " << v << " dim " << dim);
      // Density and species use WENO5, velocity and pressure use CP5.
      auto interp = v == IDN || v >= ICY ? recon->pinterp1 : recon->pinterp2;
      auto [minus, plus] = interp->forward(w.narrow(0, v, 1), dim);
      EXPECT_TRUE(torch::allclose(actual[IRT].narrow(0, v, 1),
                                  minus.index_select(dim, face - 2), tol, tol));
      EXPECT_TRUE(torch::allclose(actual[ILT].narrow(0, v, 1),
                                  plus.index_select(dim, face - 3), tol, tol));
    }
    return actual;
  };
  auto before = check(2);
  // Change the candidate polynomial rows independently on each side. A
  // paired kernel must honor the registered tables, including cached casts.
  recon->pinterp1->cm.narrow(0, 0, 15).mul_(0.5);
  recon->pinterp1->cp.narrow(0, 0, 15).mul_(2.);
  auto after = check(2);
  EXPECT_TRUE(
      torch::allclose(after[IRT][IDN], before[IRT][IDN] * 0.5, tol, tol));
  EXPECT_TRUE(
      torch::allclose(after[ILT][IDN], before[ILT][IDN] * 2., tol, tol));

  auto x = torch::linspace(0., 1., n + 1, torch::kFloat64);
  recon->set_x1_faces(x + 0.3 * x.square());
  check(3);
  EXPECT_THROW(recon->forward(w, 2), c10::Error);
}

TEST_P(DeviceTest, paired_floors_match_the_unlimited_faces_and_masks) {
  auto opts = torch::TensorOptions().device(device).dtype(dtype);
  auto options =
      MeshBlockOptionsImpl::from_yaml("test_species_face_clamp.yaml");
  auto eos = options->hydro()->eos();
  eos->density_floor() = 0.5;
  eos->pressure_floor() = 0.75;
  for (auto scheme : {"plm", "weno5"}) {
    options->hydro()->recon23()->interp()->type(scheme);
    auto block = std::make_shared<MeshBlockImpl>(options);
    auto recon = block->phydro->precon23;
    recon->to(device, dtype);
    auto i =
        torch::arange((ICY + 2) * 19 * 3, opts).reshape({ICY + 2, 1, 19, 3});
    auto w = (i * .3).sin();
    w[ICY].slice(1, 0, 8).fill_(-0.);
    w[IDN].slice(1, 0, 8).fill_(-0.);
    eos->limiter() = false;
    auto raw = recon->forward(w, 2);
    eos->limiter() = true;
    auto ng = recon->pinterp1->stencils() / 2 + 1;
    for (bool floor : {true, false}) {
      auto expected = raw.clone();
      auto density = expected.select(1, IDN),
           pressure = expected.select(1, IPR);
      auto species = expected.narrow(1, ICY, 2);
      std::vector<std::pair<int, torch::Tensor>> masks;
      if (floor) {
        masks.emplace_back(0, density < .5);
        masks.emplace_back(1, pressure < .75);
        density.clamp_min_(.5);
        pressure.clamp_min_(.75);
      }
      masks.emplace_back(2, (species < 0.).any(1));
      species.clamp_min_(0.);
      auto bits = dtype == torch::kFloat32 ? torch::kInt32 : torch::kInt64;
      options->hydro()->face_event_counts() = false;
      EXPECT_TRUE(torch::equal(recon->forward(w, 2, floor).view(bits),
                               expected.view(bits)));
      EXPECT_TRUE(recon->floored.empty());
      options->hydro()->face_event_counts() = true;
      EXPECT_TRUE(torch::equal(recon->forward(w, 2, floor).view(bits),
                               expected.view(bits)));
      ASSERT_EQ(recon->floored.size(), masks.size());
      for (size_t k = 0; k < masks.size(); ++k) {
        auto const& [row, mask, change, before] = recon->floored[k];
        EXPECT_EQ(row, masks[k].first);
        EXPECT_TRUE(
            torch::equal(mask, masks[k].second.slice(2, ng, 19 - ng + 2)));
        // the size of each floor's change: positive on its faces only
        EXPECT_TRUE(torch::equal(change > 0., mask));
        // and what it found on the face, with the face's density
        auto faces = raw.slice(3, ng, 19 - ng + 2);
        EXPECT_TRUE(torch::equal(before.nan_to_num(),
                                 (row == 0   ? faces.select(1, IDN)
                                  : row == 1 ? faces.select(1, IPR)
                                             : faces.narrow(1, ICY, 2).amin(1))
                                     .nan_to_num()));
        EXPECT_TRUE(torch::equal(recon->floored_density.nan_to_num(),
                                 faces.select(1, IDN).nan_to_num()));
      }
    }
    if (dtype == torch::kFloat32) {
      // A positive double bound can round to zero or overflow in FP32.
      eos->density_floor() = 1.e-100;
      auto expected = raw.clone();
      expected.select(1, IDN).clamp_min_(eos->density_floor());
      auto actual = recon->forward(w, 2).select(1, IDN);
      EXPECT_TRUE(torch::equal(actual.view(torch::kInt32),
                               expected.select(1, IDN).view(torch::kInt32)));
      eos->density_floor() = 1.e100;
      EXPECT_THROW(recon->forward(w, 2), std::exception);
      eos->density_floor() = .5;
    }
  }
}
