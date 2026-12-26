// The net-flux column solve (#454 study, design A): its deck key's values and
// the configurations it refuses. The solve itself is not written yet: the one
// place it goes is the stop in ImplicitHydroImpl::forward_stage.

// snap
#include <snap/snap.h>

#include <snap/coord/coordinate.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/layout/layout.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/scalar/scalar.hpp>

#include "implicit_hydro.hpp"

namespace snap {

void check_net_flux_value(std::string const &value) {
  TORCH_CHECK(value == "off" || value == "donor" || value == "flux-recon" ||
                  value == "recon",
              "integration/vic-net-flux must be off, donor, flux-recon or "
              "recon, got '",
              value, "'");
}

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
  require(!hydro.grav() || hydro.grav()->non_hydrostatic() == 1.,
          "forcing/const-gravity/non-hydrostatic 1, got ",
          hydro.grav() ? hydro.grav()->non_hydrostatic() : 1.);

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
  require(!block.scalar() || block.scalar()->nvar() == 0,
          "no passive scalars (scalar/nvar 0), got ",
          block.scalar() ? block.scalar()->nvar() : 0);
  auto const &thermo = hydro.eos()->thermo();
  require(!thermo || thermo->cloud_ids().empty(),
          "gas species only: condensates (species with a condensed phase) are "
          "not supported yet, got ",
          thermo ? thermo->cloud_ids().size() : 0);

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
}

}  // namespace snap
