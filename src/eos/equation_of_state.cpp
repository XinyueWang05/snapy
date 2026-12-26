// C/C++
#include <algorithm>
#include <limits>
#include <type_traits>

// yaml
#include <yaml-cpp/yaml.h>

// torch
#include <ATen/TensorIterator.h>

// kintera
#include <kintera/constants.h>

#include <kintera/species.hpp>

// snap
#include <snap/snap.h>

#include <snap/coord/coord_utils.hpp>
#include <snap/hydro/flux_positivity.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/input/check_keys.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/utils/log.hpp>

#include "aneos.hpp"
#include "eos_dispatch.hpp"
#include "equation_of_state.hpp"
#include "ideal_gas.hpp"
#include "ideal_moist.hpp"
#include "moist_base.hpp"
#include "moist_mixture.hpp"
#include "shallow_water.hpp"
#include "species_sum.hpp"

namespace snap {

namespace {

// The nearest representable anomaly can reconstruct below the requested
// floor (even as zero when the reference is large). Round the bound upward
// only when necessary. Inactive cells are never re-encoded through totals.
torch::Tensor float_anomaly_floor(torch::Tensor const& floor,
                                  torch::Tensor const& ref) {
  auto bound = (floor - ref).to(torch::kFloat32);
  auto up = torch::nextafter(
      bound, torch::full_like(bound, std::numeric_limits<float>::infinity()));
  return torch::where(bound.to(torch::kFloat64) + ref < floor, up, bound);
}

// The one floor encoder for a conserved row (V3 EF D5). Totals: the row is
// clamped at floor (a number or a tensor). Anomalies (ref defined): at
// floor - ref, in FP32 storage the upward-rounded float_anomaly_floor, so the
// total the row reconstructs is not below floor. Inactive cells keep their
// bits as they are.
template <typename Floor>
void floor_row_(torch::Tensor row, Floor const& floor, torch::Tensor const& ref,
                bool float_anomaly) {
  if (!ref.defined()) {
    row.clamp_min_(floor);
    return;
  }
  torch::Tensor f;
  if constexpr (std::is_arithmetic_v<Floor>)
    f = floor * torch::ones_like(ref);
  else
    f = floor;
  row.clamp_min_(float_anomaly ? float_anomaly_floor(f, ref) : f - ref);
}

}  // namespace

EquationOfStateOptions EquationOfStateOptionsImpl::from_yaml(
    std::string const& filename, bool verbose) {
  auto config = YAML::LoadFile(filename);
  auto op = EquationOfStateOptionsImpl::create();

  if (!config["dynamics"]) return op;
  TORCH_CHECK(config["dynamics"].IsMap() || config["dynamics"].IsNull(),
              "EquationOfStateOptions: dynamics must be a map.");
  if (config["dynamics"].IsNull()) return op;
  if (!config["dynamics"]["equation-of-state"]) return op;

  auto node = config["dynamics"]["equation-of-state"];

  TORCH_CHECK(
      node.IsMap() || node.IsNull(),
      "EquationOfStateOptions: dynamics/equation-of-state must be a map.");
  if (node.IsNull()) return op;
  check_keys(node, "dynamics/equation-of-state",
             {"type", "gammad", "weight", "density-floor", "pressure-floor",
              "temperature-floor", "limiter", "eos-file", "verbose"},
             "kintera", {"max-iter", "ftol", "uv-solver"});

  op->verbose() = node["verbose"].as<bool>(verbose);

  op->type() = node["type"].as<std::string>(op->type());
  if (op->verbose()) {
    SINFO(EquationOfStateOptions) << "EOS type = " << op->type() << std::endl;
  }

  op->gammad() = node["gammad"].as<double>(op->gammad());
  op->weight() = node["weight"].as<double>(op->weight());

  op->density_floor() = node["density-floor"].as<double>(op->density_floor());
  if (op->verbose()) {
    SINFO(EquationOfStateOptions)
        << "density floor = " << op->density_floor() << std::endl;
  }

  op->pressure_floor() =
      node["pressure-floor"].as<double>(op->pressure_floor());
  op->temperature_floor() =
      node["temperature-floor"].as<double>(op->temperature_floor());

  op->limiter() = node["limiter"].as<bool>(op->limiter());
  if (op->verbose()) {
    SINFO(EquationOfStateOptions)
        << "limiter = " << (op->limiter() ? "true" : "false") << std::endl;
  }

  op->eos_file() = node["eos-file"].as<std::string>(op->eos_file());
  if (op->verbose() && !op->eos_file().empty()) {
    SINFO(EquationOfStateOptions)
        << "eos file = " << op->eos_file() << std::endl;
  }

  op->thermo() = kintera::ThermoOptionsImpl::from_yaml(filename, op->verbose());

  if (op->thermo()) {
    TORCH_CHECK(
        NMASS == 0 || (op->thermo()->vapor_ids().size() +
                           op->thermo()->cloud_ids().size() ==
                       1 + NMASS),
        "Athena++ style indexing is enabled (NMASS > 0), but the number of "
        "vapor and cloud species in the thermodynamics options does not match "
        "the expected number of vapor + cloud species = ",
        1 + NMASS);
  }

  return op;
}

EquationOfStateImpl::EquationOfStateImpl(EquationOfStateOptions const& options_,
                                         torch::nn::Module* p)
    : options(options_) {
  phydro = dynamic_cast<HydroImpl const*>(p);
  TORCH_CHECK(phydro, "[EquationOfState] Parent module is null.");
  cache_cloud_parents_();
}

void EquationOfStateImpl::cache_cloud_parents_() {
  if (!options->thermo()) return;

  auto const& thermo = options->thermo();
  int const nvapor = thermo->vapor_ids().size();
  int const ncloud = thermo->cloud_ids().size();
  cloud_parent_cache_.assign(ncloud, {});

  auto const nucleation = thermo->nucleation();
  if (!nucleation) return;

  // names()/mu() are this thermo's own copy of the species table, in
  // species() order (vapors, then clouds), taken when its card was parsed.
  // kintera's global table (species_names, species_weights) refills when a
  // later card declares other species (kintera #121), so vapor_ids/cloud_ids
  // must not be resolved through it here (issue #234). A thermo not built
  // from a card has no copy yet; populate_thermo takes one from the table as
  // it is now, as kintera does when its own modules are built.
  kintera::populate_thermo(thermo);
  auto const& names = thermo->names();
  auto const& mu = thermo->mu();
  TORCH_CHECK(names.size() == nvapor + ncloud && mu.size() == names.size(),
              "[EquationOfState] thermo carries ", names.size(),
              " species names and ", mu.size(), " molar masses for ",
              nvapor + ncloud, " species.");

  for (int j = 0; j < ncloud; ++j) {
    double parent_mass = 0.;
    for (auto const& reaction : nucleation->reactions()) {
      if (!reaction.products().count(names[nvapor + j])) continue;

      for (auto const& [parent, coefficient] : reaction.reactants()) {
        // vapor slot 0 is the dry gas and is never a parent
        auto vapor_it =
            std::find(names.begin() + 1, names.begin() + nvapor, parent);
        if (vapor_it == names.begin() + nvapor) continue;

        int vapor_index = std::distance(names.begin(), vapor_it);
        double mass = coefficient * mu[vapor_index];
        cloud_parent_cache_[j].emplace_back(ICY + vapor_index - 1, mass);
        parent_mass += mass;
      }
      break;
    }

    if (parent_mass <= 0.) {
      cloud_parent_cache_[j].clear();
      continue;
    }
    for (auto& parent : cloud_parent_cache_[j]) {
      parent.second /= parent_mass;
    }
  }
}

torch::Tensor EquationOfStateImpl::internal_energy_offset(
    torch::Tensor hydro_like) const {
  return torch::zeros_like(hydro_like[IDN]);
}

double EquationOfStateImpl::gas_constant_dry() const {
  return kintera::constants::Rgas / options->weight();
}

torch::Tensor EquationOfStateImpl::specific_heat_cv(torch::Tensor prim,
                                                    torch::Tensor temp) {
  return torch::zeros_like(temp);
}

torch::Tensor EquationOfStateImpl::compute(
    std::string ab, std::vector<torch::Tensor> const& args) {
  TORCH_CHECK(false, "[EquationOfState] compute() is not implemented.",
              "Please use this method in a derived class.");
}

std::pair<torch::Tensor, torch::Tensor> EquationOfStateImpl::gamma_sound_speed(
    torch::Tensor const& w) {
  auto gamma = compute("W->A", {w});
  auto c = compute("WA->L", {w, gamma});
  return {gamma, c};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
EquationOfStateImpl::energy_gamma_sound_speed(torch::Tensor const& w) {
  auto e = compute("W->I", {w});
  auto [gamma, c] = gamma_sound_speed(w);
  return {e, gamma, c};
}

torch::Tensor EquationOfStateImpl::ideal_sound_speed_(
    torch::Tensor const& w, torch::Tensor const& gamma) {
  return torch::sqrt(gamma * w[IPR] / w[IDN]);
}

torch::Tensor EquationOfStateImpl::kinetic_energy_(torch::Tensor const& prim,
                                                   torch::Tensor const& m) {
  return 0.5 * (prim.narrow(0, IVX, 3) * m).sum(0);
}

torch::Tensor EquationOfStateImpl::cons_kinetic_energy_(
    torch::Tensor const& cons, torch::Tensor const& dry, int ny) const {
  // (species_total accumulates in species order, see species_sum.hpp)
  auto rho = dry;
  if (ny > 0) rho = rho + species_total(cons.narrow(0, ICY, ny));
  auto mom = cons.narrow(0, IVX, 3).clone();
  coord_vec_raise_(mom, phydro->pmb->pcoord->cosine_cell_kj_as(mom));
  return 0.5 * (mom * cons.narrow(0, IVX, 3)).sum(0) / rho;
}

torch::Tensor EquationOfStateImpl::adiabatic_index(torch::Tensor const& w) {
  return compute("W->A", {w});
}

torch::Tensor EquationOfStateImpl::sound_speed(torch::Tensor const& w) {
  return gamma_sound_speed(w).second;
}

bool EquationOfStateImpl::convert_(std::string const& ab,
                                   std::vector<torch::Tensor> const& args,
                                   torch::Tensor* out) {
  if (ab == "W->U") {
    auto w = args[0];
    auto u = args.size() > 1 ? args[1] : torch::empty_like(w);
    _prim2cons(w, u);
    *out = u;
  } else if (ab == "U->W") {
    auto u = args[0];
    auto w = args.size() > 1 ? args[1] : torch::empty_like(u);
    _cons2prim(u, w);
    *out = w;
  } else {
    return false;
  }
  return true;
}

void EquationOfStateImpl::_prim2cons(torch::Tensor, torch::Tensor&) {
  TORCH_CHECK(false, "[EquationOfState] _prim2cons() is not implemented.");
}

void EquationOfStateImpl::_cons2prim(torch::Tensor, torch::Tensor&) {
  TORCH_CHECK(false, "[EquationOfState] _cons2prim() is not implemented.");
}

void EquationOfStateImpl::_mom_from_vel_(torch::Tensor const& prim,
                                         torch::Tensor& cons) const {
  auto out = cons.narrow(0, IVX, 3);
  torch::mul_out(out, prim.narrow(0, IVX, 3), prim[IDN]);
  coord_vec_lower_(out, phydro->pmb->pcoord->cosine_cell_kj_as(out));
}

torch::Tensor EquationOfStateImpl::forward(torch::Tensor cons,
                                           torch::optional<torch::Tensor> out) {
  auto prim = out.value_or(torch::empty_like(cons));
  // the stored representation: anomalies when the block keeps a reference
  bool anomaly = phydro && phydro->has_reference();
  return compute(anomaly ? "U'->W" : "U->W", {cons, prim});
}

void EquationOfStateImpl::apply_conserved_limiter_(torch::Tensor const& cons,
                                                   bool whole_column,
                                                   bool totals) {
  auto pmb = phydro->pmb;
  auto pcoord = pmb->pcoord;

  if (!options->limiter()) return;  // no limiter

  // Anomaly storage: rows {IDN, IPR} of cons are u - ref. Every floor is
  // applied to the anomaly against (floor - ref); the totals are formed only
  // to be read. Never limit a total and write total - ref back: that
  // re-rounds the anomaly on every call.
  // (the FP32 perturbation form keeps its reference in FP32: its floors are
  // plain FP32 differences, lane 3)
  bool float_anomaly = !totals && phydro->has_reference() &&
                       cons.scalar_type() == torch::kFloat32 &&
                       !phydro->fp32_perturbation();
  auto ref = (!totals && phydro->has_reference()) ? phydro->u_ref_like(cons)
                                                  : torch::Tensor();
  bool anom = ref.defined();
  auto dry_total = [&](torch::Tensor const& c) {
    return anom ? c[IDN] + ref[0] : c[IDN];
  };
  // every call marks a repaired interior, so MeshBlock::check_redo redoes it
  auto interior = pmb->part({0, 0, 0}, PartOptions().exterior(false));
  auto& status = ef_status();
  bool mark = status.marks_armed();
  auto nan = torch::isnan(cons);
  bool rec = status.floors_armed();
  if (mark) status.mark(1, nan.index(interior).any());
  // a cell that held a NaN has no size in any column of this call
  torch::Tensor nan_cell;
  if (rec) {
    nan_cell = nan.index(interior).any(0);
    status.floored(EfStatus::kFloorNan, nan_cell, {}, /*again=*/true);
  }
  auto sized = [&](torch::Tensor const& change) {
    return torch::where(nan_cell, std::numeric_limits<double>::infinity(),
                        change);
  };
  // the same for what the floors found there
  auto found = [&](torch::Tensor const& x) {
    return torch::where(nan_cell, std::numeric_limits<double>::quiet_NaN(), x);
  };
  cons.masked_fill_(nan, 0.);
  auto dens_energy = [&] {  // density only where the EOS has no energy row
    auto u = cons.index(interior);
    return nvar() > IPR ? torch::stack({u[IDN], u[IPR]}) : u[IDN].clone();
  };
  auto before = mark || rec ? dens_energy() : torch::Tensor();
  floor_row_(cons[IDN], options->density_floor(),
             anom ? ref[0] : torch::Tensor(), float_anomaly);

  auto const& thermo = options->thermo();
  int nvapor = thermo_vapor_rows(thermo);
  int ncloud = thermo ? static_cast<int>(thermo->cloud_ids().size()) : 0;
  int ny = thermo_species_rows(thermo);

  // dynamics.perturbation: the species rows are departures too; KE, UT->I
  // and the species repairs read totals formed in FP64 (lane 3, 3.4)
  bool dep = !totals && ny > 0 && phydro->species_departures(cons);
  // (in the stored dtype under the FP32 perturbation form, else FP64)
  auto with_species = [&] {
    auto t = phydro->fp32_perturbation()
                 ? cons.clone()
                 : cons.to(torch::kFloat64, /*non_blocking=*/false,
                           /*copy=*/true);
    t.narrow(0, ICY, ny).add_(phydro->species_ref_as(t));
    return t;
  };
  torch::Tensor tot;  // the one totals clone under departures, per call
  if (nvar() > IPR) {
    auto cons_r = dep ? (tot = with_species()) : cons;
    auto ke = cons_kinetic_energy_(cons_r, dry_total(cons_r), ny);
    auto min_temp = options->temperature_floor() * torch::ones_like(ke);
    // UT->I reads the dry density: hand it the total
    auto cons_t = cons_r;
    if (anom) {
      cons_t = dep             ? cons_r
               : float_anomaly ? cons.to(torch::kFloat64)
                               : cons.clone();
      cons_t[IDN].add_(ref[0]);
    }
    auto min_ie = compute("UT->I", {cons_t, min_temp});
    floor_row_(cons[IPR], ke + min_ie, anom ? ref[1] : torch::Tensor(),
               float_anomaly);
    // the repairs reuse the clone: its rows before ICY back to cons (exact)
    if (dep) tot.narrow(0, 0, ICY).copy_(cons.narrow(0, 0, ICY));
  }
  if (before.defined()) {
    auto now = dens_energy();
    auto raised = now.ne(before);
    if (mark) status.mark(0, raised.any());
    if (rec) {
      bool energy = nvar() > IPR;
      // the stored rows' own difference: an anomaly's reference cancels
      auto change = now - before;
      // the totals the floors found; no species row has moved yet
      auto row = [&](int k) {
        auto x = energy ? before[k] : before;
        if (!anom) return x;
        return x + ref[k].expand_as(cons[IDN]).index(pmb->part(
                       {0, 0, 0}, PartOptions().exterior(false).ndim(3)));
      };
      auto total = [&] {
        auto x = row(0);
        if (cons.size(0) <= ICY) return x;
        return x + (dep ? with_species() : cons)
                       .index(interior)
                       .slice(0, ICY)
                       .sum(0)
                       .to(x.scalar_type());
      };
      status.floored(
          EfStatus::kFloorDensity, energy ? raised[0] : raised,
          sized(energy ? change[0] : change), /*again=*/true,
          [&] { return EfStatus::Before{found(row(0)), found(total()), {}}; });
      if (energy)
        status.floored(EfStatus::kFloorTemperature, raised[1], sized(change[1]),
                       /*again=*/true, [&] {
                         return EfStatus::Before{
                             found(row(1)), found(total()), {}};
                       });
    }
  }

  if (options->thermo() && ny > 0) {
    // the repairs run on totals: the rows themselves, or an FP64 copy
    auto cs = dep ? (tot.defined() ? tot : with_species()) : cons;
    auto old = dep ? cs.narrow(0, ICY, ny).clone() : torch::Tensor();
    auto species = [&] { return cs.index(interior).narrow(0, ICY, ny); };
    auto species_before = mark || rec ? species().clone() : torch::Tensor();

    // A negative condensate value means the tracer flux over-drained the cell;
    // the mass is in a neighbour, not missing. Zeroing it (`clamp_min_(0.)`)
    // invented mass one-way -- measured at 102% of the total-mass drift in
    // silicate cloud runs. Instead, borrow the deficit from the parent vapor in
    // the SAME cell: exactly conservative in mass, energy and elements, and
    // per-cell, so ghost copies receive the identical repair and ranks stay in
    // sync. A cell whose vapor cannot cover the deficit goes vapor-negative and
    // is handled by the columnar fix_vapor below. The phase shift is ~1% of the
    // local value and the saturation adjustment re-equilibrates it at the end
    // of the same cycle.
    bool parentless = false;
    for (int j = 0; j < ncloud; ++j) {
      int slot = ICY + nvapor + j;
      auto c = cs[slot];
      auto const& parents = cloud_parent_cache_[j];
      if (parents.empty()) {
        // Clouds not produced by nucleation have no parent-vapor metadata;
        // they are repaired along the column below.
        parentless = true;
        continue;
      }

      auto deficit = c.clamp_max(0.);
      for (auto const& [parent_slot, mass_fraction] : parents) {
        cs[parent_slot] += deficit * mass_fraction;
      }
      c.clamp_min_(0.);  // condensate to exactly zero
    }

    // cell volumes, so a column repair conserves mass, not density (#241)
    auto vol =
        pcoord->cell_volume_as(cs).unsqueeze(0).contiguous().index(interior);

    auto eb = pmb->eb_geometry();
    auto lower_face = eb ? eb->face_fraction[0]
                               .narrow(-1, 0, cs.size(-1))
                               .to(cs.options())
                               .unsqueeze(0)
                               .contiguous()
                               .index(interior)
                         : torch::Tensor();
    // Keep the two repairs separate: clouds tolerate an unrepairable column
    // and clamp it; vapor must throw before a gathered column is copied back.
    auto repair_column = [&](torch::Tensor field, bool require_success) {
      int count = field.size(0);
      auto major =
          dry_total(cs).to(field.options()).unsqueeze(0).index(interior);
      auto layout = pmb->get_layout();
      bool split =
          count > 0 && whole_column && layout && layout->options->nb(1) > 1;
      torch::Tensor column;
      if (split) {
        std::vector<torch::Tensor> rows{field, major, vol.expand_as(major)};
        if (eb) rows.push_back(lower_face);
        column = layout->gather_x1(torch::cat(rows));
      }
      auto repaired = split ? column.narrow(0, 0, count) : field;
      auto cmajor = split ? column.narrow(0, count, 1) : major;
      auto cvol = split ? column.narrow(0, count + 1, 1) : vol;
      at::TensorIteratorConfig config;
      config.resize_outputs(false)
          .declare_static_shape(repaired.sizes(),
                                /*squash_dim=*/repaired.dim() - 1)
          .add_output(repaired)
          .add_owned_input(cmajor.expand_as(repaired))
          .add_owned_input(cvol.expand_as(repaired));
      if (eb) {
        auto face = split ? column.narrow(0, count + 2, 1) : lower_face;
        config.add_owned_input(face.expand_as(repaired));
      }
      auto iter = config.build();
      // deferred: the count waits for check_redo (on CUDA, on the device)
      bool defer = require_success && defer_vapor_check_;
      auto sink = defer ? status.flag(EfStatus::kVaporFail, cs, torch::kInt)
                        : torch::Tensor();
      int err = at::native::call_fix_vapor(cs.device().type(), iter,
                                           require_success, sink);
      if (defer && err > 0) sink += err;  // the CPU returns it
      TORCH_CHECK(!require_success || defer || err == 0,
                  "[EquationOfState] apply_conserved_limiter_: "
                  "Failed to fix vapor mass fractions.");
      if (split) {
        int nx1 = field.size(-1);
        int rz = std::get<2>(layout->loc_of(layout->options->rank()));
        field.copy_(repaired.narrow(-1, rz * nx1, nx1));
      }
    };

    if (parentless) {
      repair_column(cs.index(interior).narrow(0, ICY + nvapor, ncloud), false);
      cs.narrow(0, ICY + nvapor, ncloud).clamp_min_(0.);
    }
    repair_column(cs.index(interior).narrow(0, ICY, nvapor), true);
    // mark on the deficit the repair covered, not on how far it moved the
    // donors: a deficit below kSpeciesRepairMarkUlp of the cell's total gas
    // density is repaired without a redo; kinetics leaves ~1e-304 in a
    // cloud-free cell that no smaller dt removes (#256)
    if (mark || rec) {
      auto rho =
          dry_total(cs).unsqueeze(0).index(interior)[0] + species_before.sum(0);
      auto tol = species_repair_mark(cons.scalar_type()) * rho.abs();
      auto deficit = species_before < -tol;
      if (mark) status.mark(0, deficit.any());
      if (rec) {
        auto cell = deficit.any(0);
        // the cell's deficits, summed over its negative species
        auto change = sized(-species_before.clamp_max(0.).sum(0));
        auto held = [&] {  // the most negative species, and the cell's total
          return EfStatus::Before{
              found(species_before.amin(0)), found(rho), {}};
        };
        status.floored(EfStatus::kFloorSpecies, cell, change, /*again=*/true,
                       held);
        status.floored(EfStatus::kFloorRoundoff,
                       (species_before < 0.).any(0) & ~cell, change,
                       /*again=*/true, held);
      }
    }
    if (dep) {  // write back only the cells a repair changed, cast once
      auto rows = cons.narrow(0, ICY, ny), now = cs.narrow(0, ICY, ny);
      auto moved =
          rows.scalar_type() == now.scalar_type()
              ? rows + (now - old)
              : (rows.to(torch::kFloat64) + (now - old)).to(rows.scalar_type());
      rows.copy_(torch::where(now.ne(old), moved, rows));
    }
  }
}

void EquationOfStateImpl::apply_primitive_limiter_(torch::Tensor const& prim) {
  if (!options->limiter()) return;  // no limiter
  auto& status = ef_status();
  auto nan = torch::isnan(prim);
  bool rec = status.floors_armed();
  torch::Tensor nan_cell;  // as in the conserved limiter: no size there
  if (rec) {
    auto interior = phydro->pmb->part({0, 0, 0}, PartOptions().exterior(false));
    nan_cell = nan.index(interior).any(0);
  }
  auto sized = [&](torch::Tensor const& change) {
    return torch::where(nan_cell, std::numeric_limits<double>::infinity(),
                        change);
  };
  auto found = [&](torch::Tensor const& x) {
    return torch::where(nan_cell, std::numeric_limits<double>::quiet_NaN(), x);
  };
  if (status.marks_armed()) {  // floors on a prim are floor_hit's to judge
    auto interior = phydro->pmb->part({0, 0, 0}, PartOptions().exterior(false));
    status.mark(1, nan.index(interior).any());
    if (rec) status.floored(EfStatus::kFloorNan, nan_cell, {});
  }
  prim.masked_fill_(nan, 0.);
  // the floor record counts them all the same: a primitive floor that acts
  // before the last stage raises no redo flag (floor_hit sees the last state)
  auto below = [&](EfStatus::Floor f, int row, double floor) {
    if (!rec) return;
    auto interior =
        phydro->pmb->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
    auto x = prim[row].index(interior);
    status.floored(f, x < floor, sized(floor - x), /*again=*/false, [&] {
      return EfStatus::Before{found(x), found(prim[IDN].index(interior)), {}};
    });
  };
  below(EfStatus::kFloorWDensity, IDN, options->density_floor());
  prim[IDN].clamp_min_(options->density_floor());
  if (nvar() <= IPR) return;  // shallow water: no pressure or species row

  if (options->thermo()) {
    int ny = thermo_species_rows(options->thermo());
    if (status.marks_armed()) {  // floor_hit sees no species row
      auto interior =
          phydro->pmb->part({0, 0, 0}, PartOptions().exterior(false));
      // mass fractions: the same round-off bound as the conserved repair
      auto y = prim.index(interior).narrow(0, ICY, ny);
      auto negative = y < -positivity_roundoff(prim.scalar_type());
      status.mark(0, negative.any());
      if (rec) {
        auto cell = negative.any(0);
        auto change = -y.clamp_max(0.).sum(0);
        auto held = [&] {  // as partial densities
          auto rho = prim.index(interior)[IDN];
          return EfStatus::Before{found(y.amin(0) * rho), found(rho),
                                  sized(change * rho)};
        };
        status.floored(EfStatus::kFloorWSpecies, cell, sized(change),
                       /*again=*/false, held);
        // that column is a density's: the fraction times the cell's density
        status.floored(EfStatus::kFloorRoundoff, (y < 0.).any(0) & ~cell,
                       sized(change * prim.index(interior)[IDN]),
                       /*again=*/false, held);
      }
    }
    prim.narrow(0, ICY, ny).clamp_min_(0.);
  }

  below(EfStatus::kFloorWPressure, IPR, options->pressure_floor());
  prim[IPR].clamp_min_(options->pressure_floor());
}

EfStatus& EquationOfStateImpl::ef_status() const {
  if (phydro && phydro->pmb && phydro->pmb->pefs) return *phydro->pmb->pefs;
  if (!own_status_) own_status_ = std::make_shared<EfStatus>();
  return *own_status_;
}

EquationOfState EquationOfStateImpl::create(EquationOfStateOptions const& opts,
                                            torch::nn::Module* p,
                                            std::string const& name) {
  TORCH_CHECK(p, "[EquationOfState] Parent module pointer is null.");
  TORCH_CHECK(opts, "[EquationOfState] Options pointer is null.");

  if (opts->type() == "ideal-gas") {
    // an ideal gas has no species rows and no "U->K": a moist card would fail
    // in the first limiter or saturation adjustment instead of here
    TORCH_CHECK(!opts->thermo() || (thermo_species_rows(opts->thermo()) == 0 &&
                                    opts->thermo()->reactions().empty()),
                "[EquationOfState] ideal-gas has no vapor, cloud or reaction "
                "support; use ideal-moist or moist-mixture for a card with ",
                thermo_species_rows(opts->thermo()), " species and ",
                opts->thermo() ? opts->thermo()->reactions().size() : 0,
                " reactions");
    return p->register_module(name, IdealGas(opts, p));
  } else if (opts->type() == "ideal-moist") {
    return p->register_module(name, IdealMoist(opts, p));
  } else if (opts->type() == "moist-mixture") {
    return p->register_module(name, MoistMixture(opts, p));
  } else if (opts->type() == "aneos") {
    return p->register_module(name, ANEOS(opts, p));
  } else if (opts->type() == "shallow-water") {
    return p->register_module(name, ShallowWater(opts, p));
  } else {
    TORCH_CHECK(false, "EquationOfState: Unknown type: ", opts->type());
  }
}

}  // namespace snap
