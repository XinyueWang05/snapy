// MeshBlock, part BlockAdvance (owner X; ops from R, S, EF, K): the time step
// and one stage. (V3 X5: src/mesh/meshblock.cpp in six parts)

// C/C++
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

// torch
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <torch/csrc/autograd/functions/utils.h>

// snap
#include <snap/chemistry/chemistry_source.hpp>
#include <snap/coord/coord_utils.hpp>
#include <snap/coord/gnomonic_equiangle.hpp>
#include <snap/eos/ideal_moist.hpp>
#include <snap/hydro/flux_positivity.hpp>
#include <snap/hydro/gravity_work_radial.hpp>
#include <snap/implicit/implicit_dispatch.hpp>
#include <snap/mesh/signal_handler.hpp>
#include <snap/output/restart.hpp>
#include <snap/output/restart_metadata.hpp>
#include <snap/output/writer_core.hpp>
#include <snap/utils/log.hpp>

#include "meshblock.hpp"
#include "meshblock_internal.hpp"
#include "rk_stage.hpp"
#include "stage_executor.hpp"

namespace at::native {
DEFINE_DISPATCH(call_rk_stage);
REGISTER_NO_CPU_DISPATCH(call_rk_stage);
}  // namespace at::native

namespace snap {

static c10::impl::GenericDict stage_forcing_variables(
    MeshBlockImpl const& block, Variables const& vars) {
  c10::impl::GenericDict inputs(c10::StringType::get(), c10::TensorType::get());
  for (auto const& item : block.named_buffers(/*recurse=*/true)) {
    inputs.insert(item.key(), item.value());
  }
  for (auto const& [name, value] : vars) {
    inputs.insert_or_assign(name, value);
  }
  return inputs;
}

static Variables stage_forcing_result(c10::IValue const& result, size_t index) {
  TORCH_CHECK(result.isGenericDict(), "User stage forcing ", index,
              " must return Dict[str, Tensor], but returned ", result.tagKind(),
              ".");
  Variables output;
  for (auto const& item : result.toGenericDict()) {
    TORCH_CHECK(item.key().isString(), "User stage forcing ", index,
                " returned a dictionary with a non-string key.");
    TORCH_CHECK(item.value().isTensor(), "User stage forcing ", index,
                " returned a non-Tensor value for key '",
                item.key().toStringRef(), "'.");
    output.emplace(item.key().toStringRef(), item.value().toTensor());
  }
  return output;
}

double MeshBlockImpl::max_time_step(Variables const& vars) {
  return global_time_step(local_max_time_step(vars));
}

double MeshBlockImpl::global_time_step(double dt_local) const {
  std::vector<at::Tensor> dt_reduce = {
      torch::tensor({dt_local}, torch::dtype(torch::kFloat64))};
  if (_playout->has_process_group())
    _playout->comm->allreduce(dt_reduce, c10d::ReduceOp::MIN);
  auto dt = dt_reduce[0].item<double>();
  return pow(2., -pintg->current_redo) * pintg->options->cfl() * dt;
}

double MeshBlockImpl::local_max_time_step(Variables const& vars) const {
  auto const& w = vars.at("hydro_w");
  return phydro->max_time_step(w);
}

void MeshBlockImpl::forward(Variables& vars, double dt, int stage) {
  // Exchange BEFORE reconstruction consumes the ghosts (same count per step):
  // host-side operator-split source terms applied between forward calls
  // (e.g. condensation on hydro_u) are then synced before use, removing a
  // one-signed seam bias on the cubed sphere.
  if (stage == 0) step_dt = dt;
  // the block's schedule: the stage-entry exchange, then the stage's ops,
  // eagerly or as graphs
  _executor->run_stage(_executor_index, vars, dt, stage);
  // the global phase of a bare block, as Mesh::forward runs it over its blocks
  if (phydro->paam->closes()) {
    apply_axial_closure(vars, dt, stage,
                        global_phase_sum({axial_closure_sums()}, *_playout));
    apply_boundaries(
        vars, vars.at("hydro_u"),
        vars.count("scalar_s") ? vars.at("scalar_s") : torch::Tensor());
  }
}

void MeshBlockImpl::advance_local(Variables& vars, double dt, int stage) {
  _executor->run_local(_executor_index, vars, dt, stage);
}

void MeshBlockImpl::keep_stage_tendency(char const* name, torch::Tensor& slot,
                                        torch::Tensor const& value) {
  // allocated once (eager: a first stage or a capture's warm-up), then
  // written in place; a new one bumps the store generation
  if (!buffer_matches(slot, value)) {
    slot = torch::empty_like(value);
    _state.register_storage(name, slot);
  }
  slot.copy_(value);
}

// A dry source is inside the RK tendency. Addition carries the ratio at
// source entry; removal carries the complete source-free stage result so it
// cannot amplify a ratio that transport or the implicit solve just changed.
void MeshBlockImpl::carry_dry_source(Variables& vars, int stage,
                                     torch::Tensor const& dry,
                                     torch::Tensor const& scalar_base) {
  if (!dry.defined() || !vars.count("scalar_r")) return;
  auto hydro_u = vars.at("hydro_u");
  auto scalar_s = vars.at("scalar_s");
  auto rho_base = pintg->forward(stage, _state.u0()[IDN], hydro_u[IDN],
                                 _stage_du[IDN] - dry);
  // anomaly storage: the stage weights of the two states sum to one, so
  // the total is the combined anomaly plus the reference
  if (phydro->has_reference())
    rho_base = rho_base + phydro->u_ref_like(hydro_u)[0];
  auto s_base = pintg->forward(stage, _state.s0(), scalar_s, scalar_base);
  auto remove_r = torch::where(rho_base.unsqueeze(0) == 0., vars.at("scalar_r"),
                               s_base / rho_base.unsqueeze(0));
  auto carry_r =
      torch::where(dry.unsqueeze(0) < 0., remove_r, vars.at("scalar_r"));
  _stage_ds.add_(carry_r * dry.unsqueeze(0));
}

void MeshBlockImpl::stage_advance(Variables& vars, StepDt dt, int stage) {
  TORCH_CHECK(stage >= 0 && stage < pintg->stages.size(),
              "Invalid stage: ", stage);
  DeferVaporCheck defer(phydro->peos.get());

  // Publish the stage: the vertical implicit correction is nonlinear in dt and
  // must weight dt INSIDE the solve, so it needs to know which stage it is in.
  phydro->rk_stage = stage;
  auto& freg = phydro->flux_register();

  _state.adopt(vars);  // a rebound hydro_u/scalar_s is copied in
  if (_wall_batch) _wall_batch->begin_stage();
  if (_scalar_wall_batch) _scalar_wall_batch->begin_stage();
  auto hydro_u = vars.at("hydro_u");
  auto scalar_s =
      vars.count("scalar_s") ? vars.at("scalar_s") : torch::Tensor();

  // -------- (1) save initial state --------
  if (stage == 0) {
    // the register's step sums and monitor start the step (R.rst 3.4),
    // before the split sources' step-start half, whose post_split must
    // survive into the step
    freg.begin_step();
    if (_wall_batch) _wall_batch->clear();  // a rejected attempt's bookings
    if (_scalar_wall_batch) _scalar_wall_batch->clear();
    auto splits = phydro->sources.splits();
    for (auto& s : splits) s->begin_split(hydro_u, dt, freg);
    if (!splits.empty()) {
      apply_boundaries(vars, hydro_u, scalar_s);
      exchange_ghost_zones(vars);
    }
    _state.backup();
    // the tracer check of check_redo (#489): each tracer's largest ratio over
    // this block's interior at the step's start; covered cells count as 0
    if (vars.count("scalar_r") && pscalar->nvar() > 0) {
      auto interior = part({0, 0, 0}, PartOptions().exterior(false));
      auto r = vars.at("scalar_r").index(interior);
      if (_eb) {
        auto fluid = _eb->flags.ne(2).index(
            part({0, 0, 0}, PartOptions().exterior(false).ndim(3)));
        r = torch::where(fluid.unsqueeze(0), r, torch::zeros({}, r.options()));
      }
      // fixed slots: a captured stage rewrites the same memory on replay
      keep_stage_tendency("tracer.r_max0", _tracer_r_max0, r.amax({1, 2, 3}));
      keep_stage_tendency("tracer.r_min0", _tracer_r_min0, r.amin({1, 2, 3}));
    } else {
      _tracer_r_max0 = torch::Tensor();
      _tracer_r_min0 = torch::Tensor();
    }
    // the EfStatus meters too: a rejected attempt's census is dropped
    for (int s = EfStatus::kPosHits; s < EfStatus::kNumSlots; ++s)
      if (pefs->slot(EfStatus::Slot(s)).defined())
        keep_stage_tendency(("efs0." + std::to_string(s)).c_str(), _meters0[s],
                            pefs->slot(EfStatus::Slot(s)));
    // K4 (K.rst 3.4, 3.5): after the u0 backup, the active set of this
    // attempt's start
    prepare_thermo(hydro_u);
    if (auto pthermo = thermo()) pthermo->snapshot_active_set(_active_set0);
    if (auto moist = dynamic_cast<IdealMoistImpl*>(phydro->peos.get()))
      moist->clear_heat_capacity_failure();
    if (phydro->picorr) {
      phydro->picorr->reset_dry_clamp_step();
      phydro->picorr->reset_status();
    }
    phydro->peos->reset_limiter_marks(hydro_u);
    pefs->reset_floors(hydro_u[IDN].index(
        part({0, 0, 0}, PartOptions().exterior(false).ndim(3))));
    // the floors' scales come from the step's start, before any floor
    pefs->floor_scales(phydro->total_u(hydro_u).index(
                           part({0, 0, 0}, PartOptions().exterior(false))),
                       pcoord->cell_volume_as(hydro_u).index(part(
                           {0, 0, 0}, PartOptions().exterior(false).ndim(3))),
                       IPR, ICY);
    if (!_floor_referenced) {
      auto const& at = pefs->slot(EfStatus::kFloorScale);
      _floor_reference.narrow(0, 0, 2).copy_(
          (at.narrow(0, 0, 2) * at[2])
              .flatten(1)
              .sum({1}, false, torch::kFloat64));
    }
    // K2 (K.rst 3.2): the device counter is zeroed in place, no host read;
    // a failure counted before the step is not its own
    if (auto pthermo = thermo()) pthermo->reset_failures();
    if (phydro->peos->vapor_failures().defined())
      phydro->peos->vapor_failures().zero_();  // nor is a vapor failure
  }

  freg.begin_stage(stage, pintg->stages[stage]);

  // -------- (2) set containers for future results --------
  // the stage tendencies are fixed block storage (A3b): the forcing and
  // combine ops read them across a segment boundary
  auto& fut_hydro_du = _stage_du;
  auto& fut_scalar_ds = _stage_ds;

  // -------- (3) launch all jobs --------
  // (3.A) hydro forward
  auto du = phydro->forward_into(dt, hydro_u, vars, _stage_du);
  if (!du.is_same(_stage_du)) keep_stage_tendency("stage.du", _stage_du, du);
  if (stage == 0 && !_floor_referenced) {
    // the run's initial pressure x volume, from the forward's own primitives
    if (hydro_u.size(0) > IPR) {
      auto cells = part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
      auto p = vars.at("hydro_w")[IPR];
      _floor_reference[2].copy_(
          (p * pcoord->cell_volume_as(p)).index(cells).sum(torch::kFloat64));
    }
    _floor_referenced = true;
  }

  // (3.B) scalar forward
  if (pscalar->nvar() > 0) {
    keep_stage_tendency("stage.ds", _stage_ds,
                        pscalar->forward(dt, scalar_s, vars));
    phydro->carry_implicit_transfer(vars, fut_scalar_ds);
  }
  if (_eb) {
    auto const& weight = pintg->stages[stage];
    double substep = weight.wght2() / weight.wght1();
    auto transport = phydro->eb_transport_increment();
    auto before = hydro_u + substep * transport;
    auto after = before.clone();
    torch::Tensor tracer, tracer_before;
    if (scalar_s.defined()) {
      tracer_before = scalar_s + substep * fut_scalar_ds;
      tracer = tracer_before.clone();
    }
    auto bad = redistribute(after, tracer, hydro_u);
    freg.monitor().flag_retry("eb.inadmissible", bad);
    // A rejected candidate must not reach a thermodynamic solve before
    // the global decision. Keep its transport state at the stage input.
    after = torch::where(bad, hydro_u, after);
    if (tracer.defined()) tracer = torch::where(bad, scalar_s, tracer);
    auto adjusted = (after - hydro_u) / substep;
    fut_hydro_du.copy_(torch::where(
        after.ne(before), (fut_hydro_du - transport) + adjusted, fut_hydro_du));
    if (tracer.defined())
      fut_scalar_ds.add_((tracer - tracer_before) / substep);
  }
  if (pscalar->nvar() > 0) {
    // Native dry sources follow transport and the implicit tracer transfer.
    carry_dry_source(vars, stage, phydro->forcing_dry_increment(),
                     fut_scalar_ds);
    if (phydro->options->acoustic_filter())
      phydro->filter_acoustic_increment(vars.at("hydro_w"), fut_hydro_du, vars,
                                        fut_scalar_ds, dt);
  }
}

void MeshBlockImpl::stage_forcing(Variables& vars, StepDt dt, int stage) {
  DeferVaporCheck defer(phydro->peos.get());
  auto hydro_u = vars.at("hydro_u");
  auto& fut_hydro_du = _stage_du;
  auto& fut_scalar_ds = _stage_ds;

  // (3.C) user stage forcings
  auto apply_extra_forcing = [&](Variables const& extra_forcing,
                                 std::string const& source) {
    // the two keys in map order (hydro_du, then scalar_ds), as added before
    for (auto const& [name, d] : extra_forcing) {
      TORCH_CHECK(name == "hydro_du" || name == "scalar_ds", source,
                  " returned unsupported key '", name,
                  "'. Expected one or both of: hydro_du, scalar_ds.");
      bool scalar = name == "scalar_ds";
      if (scalar) {
        TORCH_CHECK(
            pscalar->nvar() > 0, source,
            " returned scalar_ds, but no scalar variables are configured on "
            "this MeshBlock.");
        TORCH_CHECK(fut_scalar_ds.defined(), source,
                    " returned scalar_ds before native scalar tendencies were "
                    "initialized.");
      }
      auto& target = scalar ? fut_scalar_ds : fut_hydro_du;
      TORCH_CHECK(d.sizes() == target.sizes(), source, " returned ", name,
                  " with shape ", d.sizes(), ", expected ", target.sizes(),
                  ".");
      target.add_(d);
    }
  };

  // User scalar_ds is an independent additive tracer source. Keep the scalar
  // base from before the callbacks so a simultaneous dry removal does not debit
  // that explicitly supplied tracer.
  bool track_user_dry = !user_stage_forcings.empty() && pscalar->nvar() > 0 &&
                        vars.count("scalar_r");
  auto user_dry_before =
      track_user_dry ? fut_hydro_du[IDN].clone() : torch::Tensor();
  auto user_scalar_before =
      track_user_dry ? fut_scalar_ds.clone() : torch::Tensor();
  // A user forcing's species increment comes after the flux positivity
  // limiter and the implicit correction, and nothing else bounds it by what
  // they left: clip it so that u + du stays >= 0 in every species cell the
  // forcing would take below zero. The withheld amount is not applied (the
  // forcing removes less than it asked for there). Where the clip does not
  // bind, du is unchanged bit for bit.
  int nspec = hydro_u.size(0) - ICY;
  bool clip_species = !user_stage_forcings.empty() && nspec > 0 &&
                      phydro->options->eos()->limiter();
  auto species_base = clip_species ? fut_hydro_du.narrow(0, ICY, nspec).clone()
                                   : torch::Tensor();
  if (!user_stage_forcings.empty()) {
    auto inputs = stage_forcing_variables(*this, vars);
    for (size_t i = 0; i < user_stage_forcings.size(); ++i) {
      auto result =
          user_stage_forcings[i]->forward({inputs, dt.value(), stage});
      apply_extra_forcing(stage_forcing_result(result, i),
                          "User stage forcing " + std::to_string(i));
    }
  }
  if (clip_species) {
    auto du = fut_hydro_du.narrow(0, ICY, nspec);
    auto floor = torch::minimum(species_base, -phydro->species_total(hydro_u));
    {
      EfStatus::FloorRow row(*pefs, stage + 1);
      if (pefs->floors_armed()) {
        // what the cut withholds, summed over the species it binds
        auto cut =
            (floor - du).index(part({0, 0, 0}, PartOptions().exterior(false)));
        pefs->floored(
            EfStatus::kFloorForcing,
            (du < floor)
                .index(part({0, 0, 0}, PartOptions().exterior(false)))
                .any(0),
            cut.clamp_min(0.).sum(0), /*again=*/true, [&] {
              // the species as the uncut increment would leave them
              auto cells = part({0, 0, 0}, PartOptions().exterior(false));
              auto after = phydro->species_total(hydro_u) + du;
              return EfStatus::Before{
                  after.index(cells).amin(0),
                  phydro->total_u(hydro_u).index(cells)[IDN] +
                      phydro->species_total(hydro_u).index(cells).sum(0),
                  {}};
            });
      }
    }
    // only the binding cells are rewritten (signed zeros stay as they are)
    du.copy_(torch::where(du < floor, floor, du));
  }

  if (user_dry_before.defined()) {
    carry_dry_source(vars, stage, fut_hydro_du[IDN] - user_dry_before,
                     user_scalar_before);
  }
}

void MeshBlockImpl::rk_stage_delta(torch::Tensor const& initial,
                                   torch::Tensor& state,
                                   torch::Tensor const& tendency, double w1,
                                   double w2) {
  auto d = state - initial;
  state.copy_(initial.add(d, w1).add(tendency, w2));
}

void MeshBlockImpl::rk_stage_pair_rows(torch::Tensor const& initial,
                                       torch::Tensor& state,
                                       torch::Tensor const& tendency, double w0,
                                       double w1, double w2) {
  TORCH_CHECK(state.size(0) == ICY + 2,
              "rk_stage_pair_rows: needs ICY + 2 rows, got ", state.size(0));
  TORCH_CHECK(std::abs(w0 + w1 - 1.) < 1.e-14,
              "rk_stage_pair_rows: the delta form needs w0 + w1 = 1, got ",
              w0 + w1);
  // FP32 rows only: an FP64 initial or tendency would alias the FP64 work
  // buffers below and be overwritten in place
  TORCH_CHECK(state.scalar_type() == torch::kFloat32 &&
                  initial.scalar_type() == torch::kFloat32 &&
                  tendency.scalar_type() == torch::kFloat32,
              "rk_stage_pair_rows: FP32 rows only, got state ",
              state.scalar_type(), ", initial ", initial.scalar_type(),
              ", tendency ", tendency.scalar_type());
  // both rows at once in FP64 from the pre-stage FP32 rows, in place in one
  // buffer; the condensate is cast first and the vapour absorbs its residual
  auto f64 = torch::kFloat64;
  auto pair = state.narrow(0, ICY, 2);
  auto v = initial.narrow(0, ICY, 2).to(f64);
  auto d = pair.to(f64).sub_(v).mul_(w1);
  v.add_(d).add_(tendency.narrow(0, ICY, 2).to(f64).mul_(w2));
  auto r = v[1].to(state.scalar_type()).to(f64).sub_(v[1]);
  v[0].sub_(r);
  pair.copy_(v);
}

bool MeshBlockImpl::water_pair_rows_() {
  if (pair_rows_cache_ < 0) {
    pair_rows_cache_ = 0;
    // the thermo card (kintera ThermoOptions): vapor_ids() holds the dry gas
    // in slot 0; names() is its own species table (vapours, then clouds),
    // populated when the EOS was built
    auto eos = phydro->options->eos();
    auto th = eos ? eos->thermo() : nullptr;
    if (th && !phydro->fp32_phase() && th->vapor_ids().size() == 2 &&
        th->cloud_ids().size() == 1 && th->names().size() == 3 &&
        th->nucleation()) {
      auto const& names = th->names();
      for (auto const& reaction : th->nucleation()->reactions()) {
        if (reaction.reactants().count(names[1]) &&
            reaction.products().count(names[2])) {
          pair_rows_cache_ = 1;
          break;
        }
      }
    }
  }
  return pair_rows_cache_ == 1;
}

// The monitor's face_floor.* counters run over the step's stages, and a
// rejected step zeroes them: this stage's part goes into its row.
void MeshBlockImpl::record_face_floors(int row) {
  if (!phydro->options->face_event_counts()) return;
  auto& counts = pefs->slot(EfStatus::kFloorCounts);
  if (!counts.defined()) return;
  auto const& mon = phydro->flux_register().monitor();
  std::pair<int, char const*> const faces[] = {
      {EfStatus::kFloorFaceDensity, "face_floor.rho"},
      {EfStatus::kFloorFacePressure, "face_floor.p"},
      {EfStatus::kFloorFaceSpecies, "face_floor.species"}};
  auto& sizes = pefs->slot(EfStatus::kFloorSizes);
  auto& amounts = pefs->slot(EfStatus::kFloorAmounts);
  auto& cells = pefs->slot(EfStatus::kFloorCells);
  for (auto const& [f, name] : faces) {
    counts[row][f].copy_(mon.counters[mon.counter_index(name)] -
                         counts.select(1, f).narrow(0, 0, row).sum());
    // a counted face whose path gave no size: unbounded, not zero
    auto lost = counts[row][f].gt(0) & sizes[row][f].le(0.);
    sizes[row][f].masked_fill_(lost, std::numeric_limits<double>::infinity());
    amounts[row][f].masked_fill_(lost, std::numeric_limits<double>::infinity());
    cells[row][f][EfStatus::kCellChange].masked_fill_(
        lost, std::numeric_limits<double>::infinity());
  }
}

void MeshBlockImpl::stage_combine(Variables& vars, StepDt dt, int stage) {
  DeferVaporCheck defer(phydro->peos.get());
  auto& freg = phydro->flux_register();
  auto hydro_u = vars.at("hydro_u");
  auto scalar_s =
      vars.count("scalar_s") ? vars.at("scalar_s") : torch::Tensor();
  auto& fut_hydro_du = _stage_du;
  auto& fut_scalar_ds = _stage_ds;

  // the stage's prescribed-wall rates, one batch per register
  if (_wall_batch) _wall_batch->flush();
  if (_scalar_wall_batch) _scalar_wall_batch->flush();
  // the stage total is final: S_d <- w1 S_d + w2 dt T_d
  freg.end_stage(dt);

  // -------- (4) multi-stage averaging --------
  auto combine = [&](torch::Tensor const& initial, torch::Tensor& state,
                     torch::Tensor const& tendency) {
    // the fused kernel (rk_stage.cu) rounds as pyharp does in FP64, bitwise
    // with the integrator; in FP32 it takes the delta form instead (below);
    // the FP32 state is the perturbation form's, the anomaly path keeps FP64
    // the FP32 (delta-form) combine belongs to the perturbation form: with
    // the key off an FP32 state takes the integrator's path on every device
    auto fused_dtype = state.scalar_type() == torch::kFloat64 ||
                       (state.scalar_type() == torch::kFloat32 &&
                        phydro->options->perturbation());
    if (state.is_cuda() && fused_dtype &&
        initial.options().type_equal(state.options()) &&
        tendency.options().type_equal(state.options()) &&
        initial.device() == state.device() &&
        tendency.device() == state.device() && !state.is_neg() &&
        !initial.is_neg() && !tendency.is_neg() &&
        !torch::autograd::compute_requires_grad(initial, state, tendency) &&
        !initial._fw_grad(0).defined() && !state._fw_grad(0).defined() &&
        !tendency._fw_grad(0).defined() &&
        at::native::call_rk_stage.is_device_supported(at::kCUDA)) {
      auto const& weight = pintg->stages.at(stage);
      if (state.scalar_type() == torch::kFloat32 && state.is_same(hydro_u) &&
          state.size(0) == ICY + 2 && water_pair_rows_()) {
        // R2-5: the water pair conserved (rk_stage_pair_rows), the fused
        // stage on the other rows; two rows that are not a vapour and its
        // condensate take the plain path below
        rk_stage_pair_rows(initial, state, tendency, weight.wght0(),
                           weight.wght1(), weight.wght2());
        auto head = state.narrow(0, 0, ICY);
        at::native::call_rk_stage(at::kCUDA, initial.narrow(0, 0, ICY), head,
                                  tendency.narrow(0, 0, ICY), weight.wght0(),
                                  weight.wght1(), weight.wght2());
      } else {
        at::native::call_rk_stage(at::kCUDA, initial, state, tendency,
                                  weight.wght0(), weight.wght1(),
                                  weight.wght2());
      }
      torch::autograd::increment_version(state);
    } else if (state.scalar_type() == torch::kFloat32 &&
               phydro->options->perturbation() &&
               std::abs(pintg->stages.at(stage).wght0() +
                        pintg->stages.at(stage).wght1() - 1.) < 1.e-14) {
      // the perturbation form's FP32 state without the fused kernel (CPU,
      // or the kernel's guards failing): the delta form (rk_stage_delta),
      // the same form as rk_stage.cu but not its operation order, so this
      // path and the fused CUDA path are not bitwise; both leave a state at
      // rest exactly unchanged. Without the key an FP32 state (MPS, which
      // has no FP64) keeps the integrator's weighted form as before.
      auto const& weight = pintg->stages.at(stage);
      if (state.is_same(hydro_u) && state.size(0) == ICY + 2 &&
          water_pair_rows_()) {
        // R2-5: the water pair conserved, the delta form on the other rows;
        // two rows that are not a vapour and its condensate take the plain
        // delta form below
        rk_stage_pair_rows(initial, state, tendency, weight.wght0(),
                           weight.wght1(), weight.wght2());
        auto head = state.narrow(0, 0, ICY);
        rk_stage_delta(initial.narrow(0, 0, ICY), head,
                       tendency.narrow(0, 0, ICY), weight.wght1(),
                       weight.wght2());
      } else {
        rk_stage_delta(initial, state, tendency, weight.wght1(),
                       weight.wght2());
      }
    } else {
      pintg->forward(stage, initial, state, tendency, state);
    }
  };
  combine(_state.u0(), hydro_u, fut_hydro_du);
  if (stage + 1 == static_cast<int>(pintg->stages.size()))
    for (auto& s : phydro->sources.splits()) s->finish_split(hydro_u, dt, freg);
  // The RK combination and external sources never evolve covered storage.
  auto covered = _eb ? _eb->flags.eq(2) : torch::Tensor();
  if (_eb) hydro_u.copy_(torch::where(covered, _state.u0(), hydro_u));
  // the new state's own row of the floor record; the advance has filled the
  // clamp, forcing and face columns of this row
  pefs->next_floor_state();
  record_face_floors(stage + 1);
  EfStatus::FloorRow floor_row(*pefs, stage + 1);
  // skipped dry and scalar-free before the last stage: next U->W applies it
  if (hydro_u.size(0) > ICY || pscalar->nvar() > 0 ||
      stage + 1 == static_cast<int>(pintg->stages.size()))
    phydro->peos->apply_conserved_limiter_(hydro_u, /*whole_column=*/true);

  if (pscalar->nvar() > 0) {
    combine(_state.s0(), scalar_s, fut_scalar_ds);
    if (_eb) scalar_s.copy_(torch::where(covered, _state.s0(), scalar_s));
    set_scalar_primitive(vars, scalar_s, hydro_u, *phydro);
  }
}

void MeshBlockImpl::stage_saturation(Variables& vars, StepDt dt, int stage) {
  DeferVaporCheck defer(phydro->peos.get());
  auto& freg = phydro->flux_register();
  auto hydro_u = vars.at("hydro_u");

  // -------- (6) saturation adjustment --------
  if (stage == pintg->stages.size() - 1 && phydro->options->eos()->thermo() &&
      phydro->options->eos()->thermo()->reactions().size() > 0) {
    {
      EfStatus::FloorRow floor_row(*pefs, stage + 1);
      phydro->peos->apply_conserved_limiter_(hydro_u, /*whole_column=*/true);
    }

    int ny = hydro_u.size(0) - ICY;  // number of species

    // thermodynamics needs totals; only the species rows are written back
    auto ut = phydro->total_u(hydro_u);
    auto pthermo = thermo();
    TORCH_CHECK(pthermo, "saturation adjustment needs hydro.eos.thermo");
    if (phydro->species_departures(hydro_u)) {
      // dynamics.perturbation (CANOE-79 option A, closure (ii)): one FP64
      // solve about the stored FP64 reference, passed as the interior of
      // reference_for's views (the ones the setup call filled kintera's
      // cache with) on prepare_thermo's interior shape, so a capture keeps
      // kintera's buffers; kintera returns the species increments less the
      // reference's own, exactly zero where the solve changed nothing
      auto drho =
          torch::cat({hydro_u[IDN].unsqueeze(0), hydro_u.narrow(0, ICY, ny)});
      // E' less the kinetic energy in the stored dtype (kintera upcasts the
      // departures exactly for its FP64 solve)
      auto de = hydro_u[IPR] - phydro->peos->compute("U->K", {ut});
      auto [rho_ref, e_ref] = phydro->reference_for(de.sizes());
      auto sub = part({0, 0, 0}, PartOptions().exterior(false));
      auto sub3 = part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
      // phase-precision float32 (option B): the same increments, solved in the
      // stored FP32 for the departures themselves
      auto d = drho.index(sub), q = de.index(sub3);
      torch::Tensor inc;
      if (phydro->fp32_phase()) {
        inc = pthermo->saturation_increments(phydro->phase_ref_as(q), d, q);
      } else {
        // R2-5 (happysky19/snapy#12): a zero density at a level where the
        // reference holds c_ref is stored as fl32(-c_ref); its FP64 total
        // c_ref - fl32(c_ref) can be an O(1e-10) negative that kintera prints
        // and clamps per cell. Clamp the upcast departure at -rho_ref so that
        // total is exactly zero, and cast the increment back to the stored
        // dtype
        auto rho_ref_i = rho_ref.index(sub);
        auto drho64 = torch::maximum(d.to(torch::kFloat64), -rho_ref_i);
        inc =
            pthermo->forward_increments(rho_ref_i, e_ref.index(sub3), drho64, q)
                .to(hydro_u.scalar_type());
      }
      // R2-5: an FP32 vapour and its condensate: conserve the stored pair;
      // any other two species rows keep the plain write-back
      if (ny == 2 && hydro_u.scalar_type() == torch::kFloat32 &&
          water_pair_rows_())
        apply_phase_increments_pair_(hydro_u.narrow(0, ICY, ny).index(sub),
                                     inc.narrow(0, 1, ny));
      else
        apply_phase_increments_(hydro_u.narrow(0, ICY, ny).index(sub),
                                inc.narrow(0, 1, ny));
    } else if (_eb) {
      // Kintera stores one warm-start active set per adjusted cell. Its
      // ordering agrees with prepare_thermo and stays fixed across retries.
      auto const& ids = eb_fluid_indices();
      if (ids.numel() > 0) {
        auto packed =
            ut.flatten(1).index_select(1, ids).view({ut.size(0), 1, 1, -1});
        auto rho = packed[IDN] + packed.narrow(0, ICY, ny).sum(0);
        // Evaluate kinetic energy in the coordinate module's native layout.
        auto ke = phydro->peos->compute("U->K", {ut})
                      .flatten()
                      .index_select(0, ids)
                      .view_as(rho);
        auto ie = packed[IPR] - ke;
        auto y = packed.narrow(0, ICY, ny) / rho;
        pthermo->forward(rho, ie, y, /*warm_start=*/true);
        auto species = hydro_u.narrow(0, ICY, ny);
        species.copy_(
            species.flatten(1)
                .index_copy(1, ids, (y * rho).flatten(1).to(species.options()))
                .view_as(species));
      }
    } else {
      auto ke = phydro->peos->compute("U->K", {ut});
      auto rho = ut[IDN] + ut.narrow(0, ICY, ny).sum(0);
      auto ie = ut[IPR] - ke;
      auto yfrac = hydro_u.narrow(0, ICY, ny) / rho;
      auto sub = part({0, 0, 0}, PartOptions().exterior(false));
      auto sub3 = part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
      pthermo->forward(rho.index(sub3), ie.index(sub3), yfrac.index(sub),
                       /*warm_start=*/true);
      hydro_u.narrow(0, ICY, ny) = yfrac * rho;
    }
    // K2 (K.rst 3.2): rows 1-2 of the counter, the step's temperature and
    // pressure solves that did not converge, posted once per step; they are
    // not retry causes. Row 0 is consumed by local_redo_flag_tensor.
    auto const& fails = pthermo->failures();
    freg.monitor().count("thermo.temp_solve", fails[1]);
    freg.monitor().count("thermo.pres_solve", fails[2]);
  }
}

void apply_phase_increments_(torch::Tensor rows, torch::Tensor const& inc) {
  // Cheng's ruling 2 (lane 3): skip every element whose increment is exactly
  // zero (+0.0 and -0.0 alike, so a stored -0.0 survives); NaN is not zero
  // and is written
  rows.copy_(torch::where(inc.eq(0), rows, rows + inc));
}

void apply_phase_increments_pair_(torch::Tensor rows,
                                  torch::Tensor const& inc) {
  // rows = [vapour, condensate]: the condensate takes its increment as above;
  // the vapour takes minus the change actually stored in the condensate
  auto vap = rows[0], cloud = rows[1];
  auto cloud_old = cloud.to(torch::kFloat64);
  auto cloud_new = torch::where(inc[1].eq(0), cloud, cloud + inc[1]);
  auto stored = cloud_new.to(torch::kFloat64) - cloud_old;
  vap.copy_((vap.to(torch::kFloat64) - stored).to(vap.scalar_type()));
  cloud.copy_(cloud_new);
}

void MeshBlockImpl::stage_chemistry(Variables& vars, StepDt dt, int stage) {
  DeferVaporCheck defer(phydro->peos.get());
  // S-K4 (K.rst 3.5): the chemistry step, the last op of the last stage, on a
  // bare block and on a Mesh's block alike (before the axial closure)
  if (stage == pintg->stages.size() - 1 && _chemistry)
    _chemistry->forward(*this, vars, dt.value());
}

void MeshBlockImpl::stage_boundaries(Variables& vars, StepDt dt, int stage) {
  DeferVaporCheck defer(phydro->peos.get());
  // Physical ghosts must include the final-stage species adjustment.
  auto hydro_u = vars.at("hydro_u");
  auto scalar_s =
      vars.count("scalar_s") ? vars.at("scalar_s") : torch::Tensor();
  apply_boundaries(vars, hydro_u, scalar_s);
}

torch::Tensor MeshBlockImpl::axial_closure_sums() const {
  auto const& s = phydro->axial_closure_sums();  // device, FP64 (MPS: FP32)
  auto wide = PrecisionPolicy::wide(pcoord->x1v.device());
  return s.defined() ? s.clone()
                     : torch::zeros({2}, pcoord->x1v.options().dtype(wide));
}

void MeshBlockImpl::apply_axial_closure(Variables& vars, double dt, int stage,
                                        torch::Tensor const& global) {
  // lane A's fixer (A.rst 3.3), with this stage's weight; R and I stay on
  // the device (X4): a mask replaces the host branch
  AxialClosureFixer(phydro->paam.get())
      .apply(vars.at("hydro_u"), global, dt, pintg->stages[stage].wght2(),
             phydro->flux_register());
}

}  // namespace snap
