#pragma once

// C/C++
#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

// torch
#include <torch/nn/cloneable.h>
#include <torch/nn/module.h>
#include <torch/nn/modules/common.h>
#include <torch/nn/modules/container/any.h>
#include <torch/script.h>

// harp
#include <harp/integrator/integrator.hpp>

// snap
#include <snap/bc/bc_func.hpp>
#include <snap/coord/coordinate.hpp>
#include <snap/eb/geometry.hpp>
#include <snap/eos/ef_status.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/layout/exchange.hpp>
#include <snap/layout/layout.hpp>
#include <snap/mesh/precision_policy.hpp>
#include <snap/mesh/stage_executor.hpp>
#include <snap/mesh/state_store.hpp>
#include <snap/scalar/scalar.hpp>

// arg
#include <snap/add_arg.h>

namespace kintera {
class ThermoYImpl;
struct KineticsOptionsImpl;
}  // namespace kintera

namespace snap {

struct OutputOptionsImpl;
using OutputOptions = std::shared_ptr<OutputOptionsImpl>;

//! \brief  container for parameters to initialize a MeshBlock
/*!
 * This struct holds all the options required to initialize a MeshBlock.
 * It can be initialized from a YAML input file using the `from_yaml` method,
 * or by setting the individual options manually.
 */
struct MeshBlockOptionsImpl {
  static std::shared_ptr<MeshBlockOptionsImpl> create() {
    return std::make_shared<MeshBlockOptionsImpl>();
  }
  static std::shared_ptr<MeshBlockOptionsImpl> from_yaml(std::string input_file,
                                                         bool verbose = false);

  MeshBlockOptionsImpl() = default;
  bool is_physical_boundary(int dy, int dx, int dz) const;

  //! true if the face carries a physical wall, i.e. a boundary function whose
  //! ghost is NOT a real neighbour state. A periodic boundary function (a block
  //! wrapping onto itself) counts as physical for is_physical_boundary but is
  //! not a wall; with the layout's periodic x1 (periodic_z) the x1 boundary
  //! functions are nulled (meshblock.cpp), so is_physical_boundary is false on
  //! both x1 faces there, as at an internal x1 seam.
  bool is_wall_boundary(int dy, int dx, int dz) const;

  //! the boundary half of FaceKind (the layout's half is Exchange::kind):
  //! interior with no boundary function, else periodic, wall (reflecting,
  //! fixed temperature), outflow or custom; an unnamed function is custom
  FaceKind face_kind(int dy, int dx, int dz) const;

  //! Replace every boundary function at once. The names describe the functions
  //! they were parsed with, so this invalidates all of them; set bcnames
  //! afterwards to opt a face back into wall treatment.
  //! (Declared here, not beside bfuncs: ADD_ARG leaves the class private.)
  MeshBlockOptionsImpl& set_bfuncs(std::vector<bcfunc_t> const& funcs);

  std::string device_str() const;

  //! verbose
  ADD_ARG(bool, verbose) = false;

  //! integration.execution: auto (default), eager or cuda-graph. auto runs
  //! cuda-graph when the block is on a CUDA device and eager otherwise; a
  //! segment that cannot be captured runs eager and its reason is logged.
  //! With integration.execution-strict a case that cannot be captured is
  //! refused instead (auto then means cuda-graph)
  ADD_ARG(std::string, execution) = "auto";
  ADD_ARG(bool, execution_strict) = false;
  //! Check accepted steps for retry causes (integration.redo).
  ADD_ARG(bool, redo) = true;

  //! output
  ADD_ARG(std::string, basename) = "";
  ADD_ARG(std::string, output_dir) = ".";
  ADD_ARG(std::vector<OutputOptions>, outputs);
  //! depth of the process's output queue (one queue for all its streams);
  //! 0 keeps the synchronous writer. Read at the block level, not per output
  //! entry, because the queue is shared by every stream of the process.
  ADD_ARG(int, output_queue_depth) = 0;

  //! submodule options
  ADD_ARG(harp::IntegratorOptions, intg) = nullptr;
  ADD_ARG(CoordinateOptions, coord) = nullptr;
  ADD_ARG(HydroOptions, hydro) = nullptr;
  ADD_ARG(ScalarOptions, scalar) = nullptr;

  //! boundary functions
  ADD_ARG(std::vector<bcfunc_t>, bfuncs);

  //! name of each installed boundary function, parallel to bfuncs
  ADD_ARG(std::vector<std::string>, bcnames);

  //! distribution layout
  ADD_ARG(LayoutOptions, layout) = nullptr;
};
using MeshBlockOptions = std::shared_ptr<MeshBlockOptionsImpl>;

using Variables = std::map<std::string, torch::Tensor>;
class OutputType;

struct ExchangeBufferSet {
  std::vector<std::vector<torch::Tensor>> send;
  std::vector<std::vector<torch::Tensor>> recv;
  std::vector<std::vector<torch::Tensor>> work;
};

struct PartOptions {
  //! if true, return the exterior part (with ghost zones);
  //! if false, return the interior part (without ghost zones)
  ADD_ARG(bool, exterior) = true;
  ADD_ARG(int, extend_x1) = 0;
  ADD_ARG(int, extend_x2) = 0;
  ADD_ARG(int, extend_x3) = 0;
  ADD_ARG(int, depth) = 99;
  ADD_ARG(int, ndim) = 4;
};

class StageExecutor;
class ChemistrySource;
class EmbeddedBoundaryUpdate;
struct EBGravity;
struct SeamRotationCache;

class MeshBlockImpl : public torch::nn::Cloneable<MeshBlockImpl> {
  friend class StageExecutor;

 public:
  //! options with which this `MeshBlock` was constructed
  MeshBlockOptions options;

  //! user output
  std::function<Variables(Variables const&)> user_output_callback;

  //! immutable TorchScript forcings applied in registration order
  std::vector<std::shared_ptr<torch::jit::Module>> user_stage_forcings;

  void set_user_stage_forcings(std::vector<std::string> const& filenames);

  //! outputs
  std::vector<std::shared_ptr<OutputType>> output_types;

  //! current cycle number
  int cycle = 0;

  //! the length of the step being taken, set at its stage 0; the budget
  //! output observes it once the step is accepted
  double step_dt = 0.;

  //! Exchange buffers owned by the MeshBlock so Layout stays stateless.
  mutable std::vector<std::vector<torch::Tensor>> send_bufs, recv_bufs;
  mutable std::map<std::string, ExchangeBufferSet> exchange_buffer_cache;
  //! V3 B3: fixed buffers of the block-to-block messages that are not a ghost
  //! exchange (the cubed-sphere panel seams' register rows), keyed (tag,
  //! side, 0 send / 1 receive): a captured segment's graphs read and write
  //! them across a cut, so they outlive the capture
  mutable std::map<std::tuple<int, int, int>, torch::Tensor> board_buffers;
  //! the buffer at `key`, reallocated only when it does not match `like`
  torch::Tensor board_buffer(std::tuple<int, int, int> key,
                             torch::Tensor const& like) const;
  //! the panel seams' grid-only rotation operands (seam_register.hpp), built
  //! at the first reconcile and rebuilt only when the grid tensors change
  mutable std::shared_ptr<SeamRotationCache> seam_rotation_cache;

  //! submodules
  harp::Integrator pintg = nullptr;
  Coordinate pcoord = nullptr;
  void set_embedded_boundary(EBGeometry const& geometry);
  //! the geometry the dynamics uses; null without geometry or while an
  //! all-regular cubed-sphere geometry is suspended
  EBGeometry const* eb_geometry() const { return _eb.get(); }
  //! counts the geometry installs and suspensions on this block. With the
  //! pointer it keys caches derived from the geometry: a replaced geometry
  //! can be freed and its address reused by the next one
  uint64_t eb_generation() const { return _eb_generation; }
  //! geometry installed on this block, active or suspended
  bool has_embedded_boundary() const { return _eb || _eb_regular; }
  //! true if the installed cubed-sphere geometry cuts or covers a cell or a
  //! face of this block, ghosts included
  bool sphere_eb_cuts_cells() const;
  //! a cubed-sphere geometry with no cut or covered cell on any panel takes
  //! the regular gnomonic discretization: Mesh::initialize keeps the geometry
  //! (restart, device moves) but the dynamics run without it
  void suspend_regular_embedded_boundary();
  //! Flat indices into the full block tensor, owned fluid cells only.
  torch::Tensor const& eb_fluid_indices() const { return _eb_fluid_indices; }
  void prepare_embedded_boundary();
  const EBGravity* eb_gravity() const;
  void write_eb_restart(Variables& data) const;
  void read_eb_restart(Variables const& data);
  Hydro phydro = nullptr;
  Scalar pscalar = nullptr;

  //! dtypes per quantity for the block's device, built in reset() and to()
  PrecisionPolicy policy;

  //! counts the state store's address changes (reset, to, restart, adopt)
  int state_generation() const { return _state.generation(); }

  //! the block's EOS/floor/positivity status: limiter marks, vapor-repair
  //! failures, heat-capacity latch and the positivity meters (V3 EF D4).
  //! Created before hydro and scalar, which register their meters in it.
  std::shared_ptr<EfStatus> pefs;

  Layout get_layout() const { return _playout; }

  //! Constructor to initialize the layers
  MeshBlockImpl() : options(MeshBlockOptionsImpl::create()) {}
  explicit MeshBlockImpl(MeshBlockOptions const& options_);
  ~MeshBlockImpl() override;
  void reset() override;
  //! An explicit precision policy owns dtypes; Module::to still moves devices.
  using torch::nn::Module::to;
  void to(torch::Device device, torch::Dtype dtype,
          bool non_blocking = false) override;
  void to(torch::Dtype dtype, bool non_blocking = false) override;
  void to(torch::Device device, bool non_blocking = false) override;

  //! index of part of the block; offset (x3, x2, x1) in {-1, 0, 1} each
  std::vector<torch::indexing::TensorIndex> part(
      std::tuple<int, int, int> offset, PartOptions const& opts) const;

  //! initialize the variables; returns the initial simulation time
  double initialize(Variables& vars, char const* restart_file = nullptr);
  void initialize_local(Variables& vars);
  bool has_radiating_boundary() const;
  void apply_boundaries(Variables& vars, torch::Tensor hydro,
                        torch::Tensor tracers = {}, bool primitive = false);

  //! Mesh-owned initialization path that preserves multi-block exchange order.
  void initialize_under_mesh(Variables& vars);
  void finalize_initialization(Variables& vars);

  //! the maximum allowable time step
  double max_time_step(Variables const& vars);
  double local_max_time_step(Variables const& vars) const;
  //! the global dt from a local one: MIN over the ranks, cfl, 2^-redo
  double global_time_step(double dt_local) const;

  //! advance the variables by one stage of the integrator
  void forward(Variables& vars, double dt, int stage);
  //! the stage without its entry exchange: the executor's schedule, eagerly
  void advance_local(Variables& vars, double dt, int stage);
  //! the stage's ops, which the executor's schedule runs in this order (A3a,
  //! A3b): the tendencies (begin, hydro, scalar, native dry carry), the user
  //! stage forcings (species clip, user dry carry), the combine (end_stage,
  //! RK combine, limiter, scalar combine, solid fill), the last stage's
  //! saturation adjustment and chemistry step, the physical boundaries. Each
  //! takes the StepDt; one that needs the host dt reads dt.value(), which
  //! throws on the device dt of a capture.
  void stage_advance(Variables& vars, StepDt dt, int stage);
  void stage_forcing(Variables& vars, StepDt dt, int stage);
  void stage_combine(Variables& vars, StepDt dt, int stage);
  //! the FP32 RK combine of the perturbation form without the fused kernel
  //! (CPU, or the kernel's guards failing): the delta form
  //! u0 + w1 (u1 - u0) + w2 du as u0.add(d, w1).add(du, w2), torch's
  //! add-with-alpha rounding (CANOE-136); exact at rest. stage_combine takes
  //! it for an FP32 state under dynamics.perturbation when w0 + w1 = 1
  //! (every Shu-Osher stage); tests/test_rk_stage_eager.cpp calls it.
  static void rk_stage_delta(torch::Tensor const& initial, torch::Tensor& state,
                             torch::Tensor const& tendency, double w1,
                             double w2);
  //! R2-5: the delta-form stage of the FP32 rows ICY (vapour) and ICY + 1 (its
  //! condensate) as a pair, combined in FP64 and stored in FP32; the vapour
  //! absorbs the condensate's cast residual, so the stored sum misses the FP64
  //! sum by the vapour's own rounding only; needs w0 + w1 = 1.
  static void rk_stage_pair_rows(torch::Tensor const& initial,
                                 torch::Tensor& state,
                                 torch::Tensor const& tendency, double w0,
                                 double w1, double w2);
  //! R2-5, test hook: false turns the water pair off in this block, so the RK
  //! combine and the phase write-back take the plain FP32 paths, as they do
  //! with phase-precision: float32; true restores the default decision
  void set_water_pair(bool on) {
    pair_rows_cache_ = on ? -1 : 0;
    bump_config_generation();
  }
  void stage_saturation(Variables& vars, StepDt dt, int stage);
  void stage_chemistry(Variables& vars, StepDt dt, int stage);
  void stage_boundaries(Variables& vars, StepDt dt, int stage);

  //! V3 S-K4 (K.rst 3.6): the chemistry step after the last stage, from a
  //! by-value copy of the reaction options; one adapter for this block,
  //! built on the calling thread. A Mesh registers its blocks through
  //! Mesh::set_chemistry; each block runs it in its own last stage.
  void set_chemistry(kintera::KineticsOptionsImpl reactions);
  ChemistrySource* chemistry() const { return _chemistry.get(); }

  //! the stage executor's counters: captures, replays, eager stages, graphs
  std::map<std::string, int64_t> execution_report() const;
  //! this block's row of the capability matrix for vars (V3 X7)
  Capability execution_capability(Variables const& vars) const;
  //! an option or prescribed-mask change a captured stage depends on
  void bump_config_generation();
  //! the executor that runs this block's stages: its own, or its Mesh's
  std::shared_ptr<StageExecutor> executor() const { return _executor; }
  //! a Mesh hands its blocks its executor; this block is its index-th block
  void use_executor(std::shared_ptr<StageExecutor> executor, int index);

  //! dynamics.perturbation (CANOE-77): build the static column into
  //! hydro.ref and the reference u0 from it
  void build_reference_column(torch::Tensor const& hydro_w);
  //! fill kintera's per-reference cache with the rows and energy a stage
  //! passes (outside capture); refuses an unequilibrated reference. With
  //! phase-precision: float32, build that solve's reference rows instead
  void prime_reference_increment();
  //! build the anomaly reference (hydro.ref) from the initial hydro_w;
  //! called by finalize_initialization and by a restart without one
  void build_hydro_reference(Variables& vars);

  //! conserve-axial-momentum exact: this block's {R, I} of the stage
  //! (device, FP64; zeros if off) and the stage's solid-body increment from
  //! the global sums (lane A's AxialClosureFixer), applied in the global
  //! phase (forward, Mesh::forward)
  torch::Tensor axial_closure_sums() const;
  void apply_axial_closure(Variables& vars, double dt, int stage,
                           torch::Tensor const& global);
  void exchange(Variables& vars, SyncOptions const& opts) const;

  //! Serialize state into MeshBlock-owned buffers without launching comms yet.
  void begin_exchange(Variables& vars, SyncOptions const& opts) const;

  //! Launch remote exchange work after begin_exchange prepared the buffers.
  void launch_exchange(SyncOptions const& opts,
                       std::vector<CommWorkPtr>& works) const;

  //! Wait on launched work and deserialize results back into the variables.
  void finalize_exchange(Variables& vars, SyncOptions const& opts,
                         std::vector<CommWorkPtr>& works) const;
  void exchange_ghost_zones(Variables& vars);

  //! write the outputs due at current_time (all of them if final_write)
  void make_outputs(Variables const& vars, double current_time,
                    bool final_write = false);

  //! print cycle info
  void print_cycle_info(Variables const& vars, double time, double dt) const;

  //! make final output and print diagnostics
  //! \return 0, or 1 if the run terminated abnormally
  int finalize(Variables const& vars, double time);
  //! the end of a run for one block or a Mesh's blocks: the termination
  //! report, buffers released, the process group shut down; returns 1 if the
  //! run ended abnormally
  static int finish_run(std::vector<MeshBlockImpl*> const& blocks, double time);

  //! > 0: redo the step; 0: accepted; < 0: terminate
  int check_redo(Variables& vars);
  int check_redo(Variables& vars, bool refresh_primitives);
  //! Fixed-step callers that only consume conserved state can skip the
  //! final U->W when retry checks are off and there are no outputs.
  int accept_unchecked(Variables& vars, bool refresh_primitives);

  //! this block's retry causes (one host read; no reduction)
  std::array<bool, 6> local_redo_flags(Variables const& vars);
  //! Device flags (six causes plus vapor/capacity failure latches), folded
  //! into the retry causes by read_redo_flags; built without a host read.
  //! Drains kintera's saturation-failure count
  torch::Tensor local_redo_flag_tensor(Variables const& vars);
  //! one device-to-host read of a local_redo_flag_tensor (or their max):
  //! slots 0-5 are causes 0-5, slots 6-7 cause 2
  //! *floored: whether the floor record holds anything (no retry cause).
  static std::array<bool, 6> read_redo_flags(torch::Tensor const& flags,
                                             bool* floored = nullptr);
  //! the one retry decision for a bare block or a Mesh's blocks: their flag
  //! tensors stacked, amax, one host read, one MAX allreduce; the causes bits
  static int decide_retry(std::vector<MeshBlockImpl*> const& blocks,
                          std::vector<Variables const*> const& vars);

  //! the EOS's kintera ThermoY (hydro.eos.thermo), or null
  std::shared_ptr<kintera::ThermoYImpl> thermo() const;

  //! roll back (causes != 0: 1 floor, 2 clamp, 4 limiter, 8 nan,
  //! 16 saturation) or accept it
  int apply_redo(Variables& vars, int causes);

 protected:
  //! initialize from a restart file; returns its last simulation time
  double _init_from_restart(Variables& vars, std::string fname);

 private:
  //! R2-5: true when the two species rows are a vapour and its own
  //! condensate (the thermo holds the dry gas, one vapour and one cloud, and
  //! a nucleation reaction turns that vapour into that cloud); any other
  //! two-row layout keeps the plain stage and write-back. False with
  //! phase-precision: float32, whose stages convert nothing to FP64 (#463).
  //! Decided once.
  bool water_pair_rows_();
  int pair_rows_cache_ = -1;
  std::shared_ptr<EBGeometry> _eb;
  uint64_t _eb_generation = 0;
  //! an installed all-regular cubed-sphere geometry while suspended
  std::shared_ptr<EBGeometry> _eb_regular;
  torch::Tensor _eb_fluid_indices, _eb_neutral_w, _eb_neutral_u;
  mutable std::shared_ptr<EmbeddedBoundaryUpdate> _eb_update;
  //! stage: the stage-input hydro state; the moist redistribution reference
  //! takes its vapor mass fractions (default: hydro itself)
  torch::Tensor redistribute(torch::Tensor hydro, torch::Tensor scalar,
                             torch::Tensor stage = {});
  void _reinstall_embedded_boundary();

  void _reset_policy(torch::Device device);
  //! one communication round; `exchange` splits a subdivided cubed-sphere
  //! sync into two of these
  void _exchange_once(Variables& vars, SyncOptions const& opts) const;
  //! Exchange hydro and passive scalars together, rotating only hydro.
  void exchange_state(Variables& vars, char const* hydro, int type,
                      char const* scalar);

  //! K4 (K.rst 3.4): the ThermoY active set at the step's start, taken at
  //! stage 0 of each attempt and restored on a retry, so a retry repeats
  //! the first attempt (reaction_set, nactive buffers of the interior shape)
  std::pair<torch::Tensor, torch::Tensor> _active_set0;
  //! the tracer check of check_redo (#489): each passive tracer's largest
  //! and smallest mixing ratio over this block's interior at the step's
  //! start, on the device (undefined without tracers); decide_retry takes
  //! the max (and the min) over blocks and ranks
  torch::Tensor _tracer_r_max0, _tracer_r_min0;
  //! the four per-tracer entries local_redo_flag_tensor forms for the
  //! decision ([largest start, minus smallest end, minus smallest start,
  //! NaN present]),
  //! kept in the tracers' own dtype so no cross-dtype op enters an FP32
  //! perturbation step (test_perturbation_no_cast)
  torch::Tensor _tracer_stats;
  //! the run's floor record, int64 [2, 1 + stages, EfStatus::kNumFloors]:
  //! [0] accepted attempts, [1] rejected ones
  torch::Tensor _floor_totals;
  //! the same shape in FP64: the largest relative change of any attempt, and
  //! the sums of the volume-weighted changes (EfStatus::FloorKind)
  torch::Tensor _floor_size_totals, _floor_amount_totals;
  //! [3]: the block's mass, |energy| and pressure x volume at the start of its
  //! first step
  torch::Tensor _floor_reference;
  //! EfStatus::FloorCell and FloorStep: the run's [accepted, rejected] worst
  //! cells per state, one attempt's sums per cell and the run's worst of them
  torch::Tensor _floor_cell_totals, _floor_steps, _floor_step_totals;
  //! EfStatus::FloorPartial: one attempt's, and the run's [accepted, rejected]
  torch::Tensor _floor_partial, _floor_partial_totals;
  //! int64 [2]: accepted steps, rejected attempts
  torch::Tensor _floor_attempts;
  bool _floor_referenced = false;
  //! whether this attempt's record holds anything, from decide_retry's one
  //! host read; unset when that did not run (redo off)
  std::optional<bool> _floored;
  //! the stage's face_floor.* counts into row `row` of the record
  void record_face_floors(int row);
  //! add this attempt's record to the run's, and log it if it is not empty
  void close_floor_record(int causes);
  //! the run's record, one line per block, stated also when it is empty
  void report_floor_totals() const;
  //! "stage 1 w_pressure=3 (max 1.2e-03, sum 4.5e+02 J = 1.1e-08 of the
  //! block's)"; the input state is "input"
  std::string floor_text(torch::Tensor const& counts,
                         torch::Tensor const& sizes,
                         torch::Tensor const& amounts,
                         torch::Tensor const& cells) const;
  //! "w_pressure 5.0e+01 Pa = 5.6e-04 of its own value; ...": the largest sum
  //! in one cell over a step; amounts (undefined: none) adds the run's total
  std::string floor_step_text(torch::Tensor const& steps,
                              torch::Tensor const& amounts) const;
  //! the same for the one sum over the floors of partial densities; empty: none
  std::string floor_partial_text(torch::Tensor const& row) const;
  //! S-K4: this block's chemistry adapter (null: none registered)
  std::shared_ptr<ChemistrySource> _chemistry;
  //! K.rst 3.5: the ThermoY prepared for the interior shape (idempotent) and
  //! _active_set0 made for it; at stage 0 and before a graph warm-up
  void prepare_thermo(torch::Tensor const& hydro_u);
  //! the same from the state's device, dtype and shape (an Op's prepare)
  void prepare_thermo(torch::Device device, torch::Dtype dtype,
                      at::IntArrayRef shape);

  //! distribution layout
  Layout _playout;

  //! hydro_u, scalar_s, scalar_r and the RK backups in fixed storage
  StateStore _state;
  //! V3 S4: the stage's prescribed-wall bookings of the hydro and
  //! scalar registers, flushed once per stage in stage_combine
  std::shared_ptr<WallBatch> _wall_batch;
  std::shared_ptr<WallBatch> _scalar_wall_batch;

  //! registers the flux register's tensors in _state (a moved one bumps
  //! the store generation)
  void register_flux_storage();
  //! moves the monitor's amounts to the register's device (a synchronizing
  //! copy, as begin_step's; the executor's sync-exempt prepare step)
  void place_flux_storage();

  //! runs each stage of forward() eagerly or as a captured graph (X3); a
  //! Mesh's when the block is one of its blocks (B), else the block's own
  std::shared_ptr<StageExecutor> _executor;
  int _executor_index = 0;  //!< this block in _executor
  //! the stage's hydro and scalar tendencies (A3b), fixed storage registered
  //! as stage.du / stage.ds: written by stage_advance, read by stage_forcing
  //! and stage_combine, possibly across a segment boundary
  torch::Tensor _stage_du, _stage_ds;
  //! the EfStatus meters at the attempt's start (efs0.<slot>), for a redo
  std::array<torch::Tensor, EfStatus::kNumSlots> _meters0;
  void keep_stage_tendency(char const* name, torch::Tensor& slot,
                           torch::Tensor const& value);
  void carry_dry_source(Variables& vars, int stage, torch::Tensor const& dry,
                        torch::Tensor const& scalar_base);
  bool _mesh_executor = false;  //!< _executor is a Mesh's: reset keeps it
};

TORCH_MODULE(MeshBlock);

//! dynamics.perturbation's phase write-back: rows += inc where inc != 0
//! (a -0.0 increment is zero, a NaN one is written)
void apply_phase_increments_(torch::Tensor rows, torch::Tensor const& inc);
void apply_phase_increments_pair_(torch::Tensor rows, torch::Tensor const& inc);
}  // namespace snap

#undef ADD_ARG
