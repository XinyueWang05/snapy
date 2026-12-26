// external
#include <gtest/gtest.h>

// snap
#include <snap/eos/ef_status.hpp>

// The one sum per cell over the floors of partial densities: density, species,
// species_roundoff and w_species, over the states of a step. The largest sum
// of each floor alone may be in another cell.

namespace {

using snap::EfStatus;
constexpr int kCells = 4;

struct Record {
  EfStatus status;
  torch::Tensor rho = torch::full({1, 1, kCells}, 2., torch::kFloat64);
  Record() {
    auto shape = std::vector<int64_t>{4, EfStatus::kNumFloors};
    status.bind(EfStatus::kFloorCounts, torch::zeros(shape, torch::kInt64));
    status.bind(EfStatus::kFloorSizes, torch::zeros(shape, torch::kFloat64));
    status.bind(EfStatus::kFloorAmounts, torch::zeros(shape, torch::kFloat64));
    shape.push_back(EfStatus::kNumCell);
    status.bind(EfStatus::kFloorCells, torch::zeros(shape, torch::kFloat64));
    begin();
  }
  void begin() {
    status.reset_floors(rho);
    status.floor_scales(torch::stack({rho, rho}), torch::ones_like(rho), 1, 2);
  }
  // floor f moves cell i by change, from a state of total density `total`
  void floor(EfStatus::Floor f, int row, int i, double change, double total = 2,
             bool closing = false) {
    status.next_floor_state();
    EfStatus::FloorRow in(status, row, closing);
    auto mask = torch::zeros({1, 1, kCells}, torch::kBool);
    mask[0][0][i] = true;
    auto moved = torch::where(mask, change, 0.).to(torch::kFloat64);
    bool y = f == EfStatus::kFloorWSpecies;  // a fraction, and its density
    status.floored(f, mask, y ? moved / total : moved, false, [&] {
      return EfStatus::Before{-moved, torch::full_like(rho, total),
                              y ? moved : torch::Tensor()};
    });
  }
  std::vector<double> partial() const {
    auto x = status.floor_partial();
    return {x[0].item<double>(), x[1].item<double>(), x[2].item<double>()};
  }
};

using V = std::vector<double>;

}  // namespace

TEST(floor_partial, no_floor_is_zero) {
  Record r;
  EXPECT_EQ(r.partial(), (V{0., 0., 0.}));
}

TEST(floor_partial, names_of_one_cell_add_up) {
  Record r;
  r.floor(EfStatus::kFloorDensity, 1, 2, 0.25);
  r.floor(EfStatus::kFloorSpecies, 1, 2, 0.5);
  r.floor(EfStatus::kFloorWSpecies, 2, 2, 0.125, 1.);  // the smallest density
  r.floor(EfStatus::kFloorRoundoff, 3, 2, 0.0625);
  EXPECT_EQ(r.partial(), (V{0.9375, 0.9375, 0.}));
}

TEST(floor_partial, different_cells_do_not) {
  Record r;
  r.floor(EfStatus::kFloorDensity, 1, 0, 0.25);
  r.floor(EfStatus::kFloorSpecies, 1, 1, 0.5);
  r.floor(EfStatus::kFloorWSpecies, 1, 3, 0.125, 0.125);
  EXPECT_EQ(r.partial(), (V{0.5, 1., 0.}));
  auto alone = r.status.floor_steps().select(1, EfStatus::kStepChange);
  EXPECT_EQ(alone[EfStatus::kFloorDensity].item<double>(), 0.25);
  EXPECT_EQ(alone[EfStatus::kFloorWSpecies].item<double>(), 0.125);
}

TEST(floor_partial, other_floors_stay_out) {
  Record r;
  for (auto f : {EfStatus::kFloorTemperature, EfStatus::kFloorWDensity,
                 EfStatus::kFloorWPressure, EfStatus::kFloorForcing,
                 EfStatus::kFloorDryClamp, EfStatus::kFloorSpeciesClamp})
    r.floor(f, 1, 1, 0.5);
  EXPECT_EQ(r.partial(), (V{0., 0., 0.}));
}

TEST(floor_partial, no_scale_and_a_new_step) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  Record r;
  r.floor(EfStatus::kFloorDensity, 1, 0, 0.25, -1.);
  r.floor(EfStatus::kFloorSpecies, 2, 0, 0.25);
  EXPECT_EQ(r.partial(), (V{0.5, inf, 1.}));
  r.begin();
  EXPECT_EQ(r.partial(), (V{0., 0., 0.}));
}

// the last state of an accepted step is the next one's input: once only
TEST(floor_partial, the_shared_state_counts_once) {
  Record r;
  r.floor(EfStatus::kFloorDensity, 3, 1, 0.25, 2., /*closing=*/true);
  EXPECT_EQ(r.partial(), (V{0.25, 0.125, 0.}));
  r.status.end_floor_step(true);
  r.begin();
  r.floor(EfStatus::kFloorDensity, 0, 1, 0.25);
  EXPECT_EQ(r.partial(), (V{0., 0., 0.}));
  r.floor(EfStatus::kFloorSpecies, 1, 1, 0.5);
  EXPECT_EQ(r.partial(), (V{0.5, 0.25, 0.}));
}

// a floor that was counted without its changes is not recorded, never small
TEST(floor_partial, a_count_without_a_sum_is_not_recorded) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  Record r;
  r.status.slot(EfStatus::kFloorCounts)[1][EfStatus::kFloorWSpecies] = 1;
  EXPECT_EQ(r.partial(), (V{inf, inf, -1.}));
}
