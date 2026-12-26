// external
#include <gtest/gtest.h>

// C/C++
#include <vector>

// snap
#include <snap/implicit/vic_redistribute_impl.h>

// The dry-gas clamp of the column redistribution must count a cell's inflow
// through the face above (what that face delivers after its own limit) before
// it limits the cell's outflow through the face below (#484). Three dry cells,
// unit volume, unit density. The explicit update leaves cell 1 short (-0.1),
// the solve sends 0.5 down into it from cell 2 and 0.3 down out of it into
// cell 0: the cell ends at +0.1, so no clamp may act.

namespace {

constexpr int kCell = 3;
constexpr int kVar = snap::ICY + 2;  // room for two species
constexpr int kStride1 = kCell;
constexpr int kStride2 = 1;

struct Column {
  std::vector<double> w, du, mass, vol;
  std::vector<Eigen::Matrix<double, 3, 1>> delta;
  Column()
      : w(kVar * kCell, 0.),
        du(kVar * kCell, 0.),
        mass(kVar * kCell, 0.),
        vol(kCell, 1.),
        delta(kCell, Eigen::Matrix<double, 3, 1>::Zero()) {
    for (int i = 0; i < kCell; ++i) w[snap::IDN * kStride1 + i] = 1.;
  }
  // explicit increments and the solve's increments (explicit + implicit
  // transfer)
  void set(double const* explicit_du, double const* phi) {
    for (int i = 0; i < kCell; ++i) {
      du[snap::IDN * kStride1 + i] = explicit_du[i];
      delta[i](0) = explicit_du[i] + phi[i];
    }
  }
  // the same with one species of uniform mass fraction y in every cell and
  // in the explicit update, so the mixture must stay uniform
  void set_uniform(double const* explicit_du, double const* phi, double y) {
    for (int i = 0; i < kCell; ++i) {
      w[snap::ICY * kStride1 + i] = y;
      du[snap::IDN * kStride1 + i] = explicit_du[i] * (1 - y);
      du[snap::ICY * kStride1 + i] = explicit_du[i] * y;
      delta[i](0) = explicit_du[i] + phi[i];
    }
  }
  void run(int ny = 0) {
    snap::vic_constituent_column<double, 3>(du.data(), w.data(), mass.data(),
                                            delta.data(), vol.data(), kCell, 0,
                                            ny, kStride1, kStride2, cut);
  }
  double cut[kCell] = {};  // the species mass each donor cell held back
  // > 0 where the dry-gas clamp acted: the mass it withheld
  double mark(int i) const { return mass[snap::IPR * kStride1 + i]; }
  double face(int f) const { return mass[(snap::IVX + 1) * kStride1 + f]; }
  double total(int f) const { return mass[(snap::IVX + 2) * kStride1 + f]; }
  double dry(int i) const { return mass[snap::IDN * kStride1 + i]; }
  double species(int i) const { return mass[snap::ICY * kStride1 + i]; }
};

}  // namespace

TEST(vic_clamp_inflow, downward_outflow_counts_delivered_inflow) {
  Column c;
  double const explicit_du[kCell] = {0.5, -1.1, 0.2};
  double const phi[kCell] = {0.3, 0.2,
                             -0.5};  // implicit transfer into each cell
  c.set(explicit_du, phi);
  c.run();
  for (int i = 0; i < kCell; ++i) EXPECT_EQ(c.mark(i), 0.) << "cell " << i;
  EXPECT_NEAR(c.face(1), -0.3, 1e-12);  // cell 1 -> cell 0
  EXPECT_NEAR(c.face(2), -0.5, 1e-12);  // cell 2 -> cell 1
  EXPECT_NEAR(c.dry(0), 0.3, 1e-12);
  EXPECT_NEAR(c.dry(1), 0.2, 1e-12);
  EXPECT_NEAR(c.dry(2), -0.5, 1e-12);
}

TEST(vic_clamp_inflow, real_shortfall_still_marks) {
  Column c;
  double const explicit_du[kCell] = {0.5, -1.4, 0.2};  // cell 1 at -0.4
  double const phi[kCell] = {
      0.3, 0.2, -0.5};  // inflow 0.5 covers only 0.1 of the 0.3 request
  c.set(explicit_du, phi);
  c.run();
  EXPECT_NEAR(c.mark(1), 0.2, 1e-12);  // the 0.3 asked for less the 0.1 sent
  EXPECT_EQ(c.mark(0), 0.);
  EXPECT_EQ(c.mark(2), 0.);
  EXPECT_NEAR(c.face(1), -0.1, 1e-12);
  EXPECT_NEAR(c.face(2), -0.5, 1e-12);
}

TEST(vic_clamp_inflow, upward_outflow_limited_as_before) {
  Column c;
  double const explicit_du[kCell] = {-0.9, 0.2, 0.2};  // cell 0 keeps 0.1
  double const phi[kCell] = {-0.3, 0.3,
                             0.};  // the solve asks cell 0 to send 0.3 up
  c.set(explicit_du, phi);
  c.run();
  EXPECT_NEAR(c.mark(0), 0.2, 1e-12);  // the 0.3 asked for less the 0.1 sent
  EXPECT_EQ(c.mark(1), 0.);
  EXPECT_NEAR(c.face(1), 0.1, 1e-12);
  EXPECT_NEAR(c.face(2), 0.0, 1e-12);
}

// The species pass must count the delivered inflow the same way, or dry gas
// passes through a cell while its species are held back and the mixture
// changes (the "through" case of test_tracer_dry_convention).
TEST(vic_clamp_inflow, species_follow_the_dry_gas_through_a_cell) {
  Column c;
  double const explicit_du[kCell] = {0.5, -1.1, 0.2};
  double const phi[kCell] = {0.3, 0.2, -0.5};
  double const y = 0.2;
  c.set_uniform(explicit_du, phi, y);
  c.run(1);
  for (int i = 0; i < kCell; ++i) EXPECT_EQ(c.mark(i), 0.) << "cell " << i;
  EXPECT_NEAR(c.face(1), -0.3 * (1 - y), 1e-12);
  EXPECT_NEAR(c.face(2), -0.5 * (1 - y), 1e-12);
  EXPECT_NEAR(c.total(1), -0.3, 1e-12);
  EXPECT_NEAR(c.total(2), -0.5, 1e-12);
  for (int i = 0; i < kCell; ++i)
    EXPECT_NEAR(c.species(i), c.dry(i) * y / (1 - y), 1e-12) << "cell " << i;
}

// A negative species fraction in the donor cell sends the species the other
// way from the dry gas: Mf > 0 (total mass up) with y < 0 asks for a DOWNWARD
// species transfer, which must be limited by the upper cell's species
// content, as main does, and not pass unchecked because Mf is positive.
TEST(vic_clamp_inflow,
     negative_species_fraction_keys_on_the_requested_transfer) {
  Column c;
  double const explicit_du[kCell] = {0.0, 0.0, 0.0};
  double const phi[kCell] = {-0.9, 0.9,
                             0.0};  // the solve sends 0.9 up from cell 0
  c.set(explicit_du, phi);
  c.w[snap::ICY * kStride1 + 0] = -0.2;  // donor species fraction below zero
  c.w[snap::ICY * kStride1 + 1] = 0.1;   // the upper cell holds 0.1 of species
  c.w[snap::ICY * kStride1 + 2] = 0.1;
  c.run(1);
  EXPECT_NEAR(c.face(1), 0.9 * 1.2, 1e-12);  // dry goes up with dryfrac 1.2
  EXPECT_EQ(c.mark(0), 0.);
  // species: requested 0.9 * (-0.2) = -0.18 downward out of cell 1, which
  // holds 0.1 (less the 4096 ulp margin): limited to just under 0.1
  EXPECT_LE(c.species(1), 0.);
  EXPECT_NEAR(c.species(1), -0.1, 1e-9);
  EXPECT_GE(c.species(1) + 0.1, 0.);  // never below the kept margin
  EXPECT_NEAR(c.species(0), -c.species(1), 1e-12);
  EXPECT_EQ(c.species(2), 0.);
}

// The species a donor cell was asked for and did not send is reported on that
// cell, in both directions, and only there; the transfer still conserves it.
TEST(vic_clamp_inflow, species_cut_reports_the_donor_cell) {
  double const gone[2] = {0.15, 0.18};
  double const still[kCell] = {0., 0., 0.};
  double const up[kCell] = {-0.5, 0.5, 0.}, down[kCell] = {0., 0.5, -0.5};
  for (bool rises : {true, false}) {
    Column c;
    c.set(still, rises ? up : down);
    int donor = rises ? 0 : 2;
    // the explicit step took 0.15 and 0.18 of the donor's 0.2 of each species,
    // the solve asks for 0.1 of each, so 0.05 + 0.08 is held back; dry gas
    // replaces them, so that the solve's request stays the same
    for (int n = 0; n < 2; ++n) {
      for (int i = 0; i < kCell; ++i)
        c.w[(snap::ICY + n) * kStride1 + i] = 0.2;
      c.du[(snap::ICY + n) * kStride1 + donor] = -gone[n];
      c.du[snap::IDN * kStride1 + donor] += gone[n];
    }
    c.run(2);
    for (int i = 0; i < kCell; ++i) {
      EXPECT_EQ(c.mark(i), 0.) << "cell " << i;
      EXPECT_NEAR(c.cut[i], i == donor ? 0.13 : 0., 1e-11) << "cell " << i;
    }
    EXPECT_NEAR(c.species(donor), -0.05, 1e-11);
    EXPECT_NEAR(c.species(0) + c.species(1) + c.species(2), 0., 1e-15);
  }
}
