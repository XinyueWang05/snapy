// MeshBlock, part BlockInit (owner X): options, modules, the state store,
// initial state. (V3 X5: src/mesh/meshblock.cpp in six parts)

// C/C++
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

// snap
#include <kintera/species.hpp>
#include <kintera/thermo/thermo.hpp>
#include <snap/chemistry/chemistry_source.hpp>
#include <snap/coord/coord_utils.hpp>
#include <snap/coord/gnomonic_equiangle.hpp>
#include <snap/diagnostics/budget.hpp>
#include <snap/eos/ideal_moist.hpp>
#include <snap/hydro/flux_positivity.hpp>
#include <snap/hydro/gravity_work_radial.hpp>
#include <snap/implicit/implicit_dispatch.hpp>
#include <snap/mesh/signal_handler.hpp>
#include <snap/output/budget_series.hpp>
#include <snap/output/restart.hpp>
#include <snap/output/restart_metadata.hpp>
#include <snap/output/writer_core.hpp>
#include <snap/utils/log.hpp>

#include "meshblock.hpp"
#include "meshblock_internal.hpp"
#include "stage_executor.hpp"

namespace snap {

// the block's dtypes for the device its tensors are on (MPS holds no FP64):
// reset() builds them on the factories' default device and to() moves them,
// so each caller passes that device (a coordinate may hold no tensor)
void MeshBlockImpl::_reset_policy(torch::Device device) {
  auto const &icorr = phydro->options->icorr();
  auto implicit = icorr ? icorr->precision() : "auto";
  // The spherical column solve requires the wide metric and state. Keep
  // the prognostic departures in FP32 and respect explicit precision choices.
  if (icorr && implicit == "auto" && phydro->fp32_perturbation() &&
      pcoord->options->type() == "gnomonic-equiangle")
    implicit = "float64";
  policy = PrecisionPolicy(phydro->options->precision(), device, implicit,
                           phydro->options->perturbation(),
                           phydro->options->tracer_precision());
}

namespace {
// what is attached to a built block, refused there and not at the first solve
void check_net_flux_attach(HydroImpl const *phydro, bool ok, char const *what) {
  auto icorr = phydro ? phydro->options->icorr() : nullptr;
  TORCH_CHECK(ok || !icorr || !icorr->net_flux_on(),
              "[MeshBlock] integration/vic-net-flux requires ", what);
}
constexpr char const *kNetFluxCpu =
    "a CPU block: the solve has no CUDA kernel yet";
}  // namespace

void MeshBlockImpl::to(torch::Device device, torch::Dtype dtype,
                       bool non_blocking) {
  check_net_flux_attach(phydro.get(), device.is_cpu(), kNetFluxCpu);
  if (policy.owns_dtypes())
    torch::nn::Module::to(device, non_blocking);
  else
    torch::nn::Module::to(device, dtype, non_blocking);
  if (pcoord) pcoord->build_grid_constants();  // on the new device/dtype
  if (phydro && phydro->picorr) phydro->picorr->build_grid_constants();
  _reinstall_embedded_boundary();
  _state.reallocate();  // like the moved u0 and s0
  _reset_policy(device);
  if (_executor) _executor->invalidate(_executor_index);
}
void MeshBlockImpl::to(torch::Dtype dtype, bool non_blocking) {
  if (policy.owns_dtypes()) return;
  torch::nn::Module::to(dtype, non_blocking);
  if (pcoord) pcoord->build_grid_constants();  // on the new device/dtype
  if (phydro && phydro->picorr) phydro->picorr->build_grid_constants();
  _reinstall_embedded_boundary();
  _state.reallocate();
  if (_executor) _executor->invalidate(_executor_index);
}
void MeshBlockImpl::to(torch::Device device, bool non_blocking) {
  check_net_flux_attach(phydro.get(), device.is_cpu(), kNetFluxCpu);
  torch::nn::Module::to(device, non_blocking);
  if (pcoord) pcoord->build_grid_constants();  // on the new device/dtype
  if (phydro && phydro->picorr) phydro->picorr->build_grid_constants();
  _reinstall_embedded_boundary();
  _state.reallocate();
  _reset_policy(device);
  if (_executor) _executor->invalidate(_executor_index);
}

void set_scalar_primitive(Variables &vars, torch::Tensor const &scalar_s,
                          torch::Tensor const &hydro_u,
                          HydroImpl const &hydro) {
  // the tracers ride the TOTAL dry density (anomaly storage: + ref)
  auto scalar_r = (scalar_s / hydro.dry_density(hydro_u).unsqueeze(0))
                      .to(scalar_s.options());
  auto it = vars.find("scalar_r");
  if (it != vars.end()) {
    it->second.set_data(scalar_r);
  } else {
    vars["scalar_r"] = scalar_r;
  }
}

MeshBlockImpl::MeshBlockImpl(MeshBlockOptions const &options_)
    : options(options_) {
  // Output-slice validation below reads the global grid directly, long before
  // pcoord exists.
  options->coord()->resolve_global_grid();

  // two boundary functions per active dimension x1, x2, x3
  auto const &c = *options->coord();
  std::array<int, 3> nc = {c.nc1(), c.nc2(), c.nc3()};
  for (int d = 0; d < 3; ++d)
    if (nc[d] > 1 && options->bfuncs().size() < 2 * (d + 1))
      throw std::runtime_error("MeshBlockImpl: bfuncs size must be at least " +
                               std::to_string(2 * (d + 1)));

  reset();
}

MeshBlockImpl::~MeshBlockImpl() {
  // destroy signal handler
  SignalHandler::Destroy();
}

void MeshBlockImpl::set_user_stage_forcings(
    std::vector<std::string> const &filenames) {
  check_net_flux_attach(phydro.get(), filenames.empty(),
                        "no user stage forcing");
  std::vector<std::shared_ptr<torch::jit::Module>> loaded;
  loaded.reserve(filenames.size());
  auto device = torch::Device(options->device_str());
  for (auto const &filename : filenames) {
    auto module =
        std::make_shared<torch::jit::Module>(torch::jit::load(filename));
    module->to(device);
    module->eval();
    loaded.push_back(std::move(module));
  }
  user_stage_forcings = std::move(loaded);
}

void MeshBlockImpl::reset() {
  //// ---- (1) set up distributed environment ---- ////
  // blocks are built one after another (MeshImpl::reset): no lock
  if (_playout == nullptr)
    _playout = LayoutImpl::create(options->layout(), this);
  send_bufs.resize(_playout->num_exchange_buffers());
  recv_bufs.resize(_playout->num_exchange_buffers());
  exchange_buffer_cache.clear();

  int px = options->layout()->px();
  int py = options->layout()->py();
  int pz = options->layout()->pz();

  int nranks = px * py * pz;
  if (options->layout()->is_cubed_sphere()) {
    nranks *= 6;
  }
  int rank = options->layout()->rank();

  TORCH_CHECK(options->layout()->world_size() == nranks,
              "MeshBlockImpl: world_size (", options->layout()->world_size(),
              ") does not match layout partitioning (", nranks, ").");

  //// ---- (2) reset internal block boundaries ---- ////
  if (!options->layout()->is_cubed_sphere()) {  // slab or cubed layout
    auto [lx2, lx3, lx1] = _playout->loc_of(rank);

    // a face inside the layout (or periodic) has no external boundary:
    // x1 runs over pz blocks, x2 over px, x3 over py
    auto const &lo = *options->layout();
    std::array<std::array<int, 3>, 3> faces = {{{lx1, pz, lo.periodic_z()},
                                                {lx2, px, lo.periodic_x()},
                                                {lx3, py, lo.periodic_y()}}};
    for (int d = 0; d < 3; ++d) {
      auto [l, n, periodic] = faces[d];
      if (l != 0 || periodic) options->bfuncs()[2 * d] = nullptr;
      if (l != n - 1 || periodic) options->bfuncs()[2 * d + 1] = nullptr;
    }
  }

  //// --------- (3) set up output --------- ////
  for (auto const &out_op : options->outputs()) {
    out_op->check_domain(*options->coord());
    // the writer of this entry's type, and that type's key rules
    output_types.push_back(make_output_type(out_op));
    // refuse an nczarr path netCDF-C cannot open now, not at the first write
    if (out_op->file_type() == "nczarr")
      nczarr_path(*out_op, options->output_dir() + "/" + options->basename());
  }

  //// -------- (4) set up integrator -------- ////
  pintg = harp::IntegratorImpl::create(options->intg(), this);

  //// ----- (5) set up coordinate model ------ ////
  pcoord = CoordinateImpl::create(options->coord(), this);

  //// -------- (6) set up hydro model -------- ////
  pefs = std::make_shared<EfStatus>();
  phydro = HydroImpl::create(options->hydro(), this);
  _reset_policy(torch::TensorOptions().device());

  //// -------- (7) set up scalar model ------- ////
  pscalar = ScalarImpl::create(options->scalar(), this);

  // an s-point stencil reads s / 2 + 1 ghosts on each axis it runs on (S184)
  auto co = options->coord();
  for (auto [r, nc] : {std::pair{phydro->precon1, co->nc1()},
                       {phydro->precon23, co->nc2() * co->nc3()},
                       {pscalar->precon, co->nc1() * co->nc2() * co->nc3()}})
    TORCH_CHECK(
        !r || nc == 1 || r->pinterp1->stencils() / 2 + 1 <= co->nghost(),
        "[MeshBlock] ", r->pinterp1->options->type(),
        " reconstruction needs nghost >= ", r->pinterp1->stencils() / 2 + 1,
        ", got ", co->nghost());

  //// ------ (8) set up internal boundary ---- ////
  _eb.reset();
  _eb_regular.reset();
  _eb_update.reset();

  // dimensions
  int nc1 = options->coord()->nc1();
  int nc2 = options->coord()->nc2();
  int nc3 = options->coord()->nc3();

  //// ------- (9) set up the state store and its RK backups ------ ////
  TORCH_CHECK(phydro->peos->nvar() > 0, "Hydro model must have nvar > 0.");
  _state.reset(policy, phydro->peos->nvar(), pscalar->nvar(), nc3, nc2, nc1);
  register_buffer("u0", _state.u0());
  register_buffer("s0", _state.s0());
  // the floor record (EfStatus::Floor): this attempt's, and the run's
  // [accepted, rejected] sums
  int64_t nstate = 1 + static_cast<int64_t>(pintg->stages.size());
  register_buffer(
      "floor_counts",
      pefs->bind(EfStatus::kFloorCounts,
                 torch::zeros({nstate, EfStatus::kNumFloors}, torch::kInt64)));
  _floor_totals = register_buffer(
      "floor_totals",
      torch::zeros({2, nstate, EfStatus::kNumFloors}, torch::kInt64));
  // how far the floors moved the state: the largest relative change and the
  // volume-weighted sum, and the mass and energy the sums are stated against
  for (auto [slot, name] : {std::pair{EfStatus::kFloorSizes, "floor_sizes"},
                            {EfStatus::kFloorAmounts, "floor_amounts"}})
    register_buffer(
        name, pefs->bind(slot, torch::zeros({nstate, EfStatus::kNumFloors},
                                            torch::kFloat64)));
  _floor_size_totals = register_buffer(
      "floor_size_totals",
      torch::zeros({2, nstate, EfStatus::kNumFloors}, torch::kFloat64));
  _floor_amount_totals = register_buffer(
      "floor_amount_totals",
      torch::zeros({2, nstate, EfStatus::kNumFloors}, torch::kFloat64));
  _floor_reference =
      register_buffer("floor_reference", torch::zeros({3}, torch::kFloat64));
  // the absolute changes with what the floors found, and the sums per cell
  // over a step; the attempts [accepted, rejected]
  auto cells = torch::zeros({nstate, EfStatus::kNumFloors, EfStatus::kNumCell},
                            torch::kFloat64);
  EfStatus::clear_cells(cells);
  register_buffer("floor_cells", pefs->bind(EfStatus::kFloorCells, cells));
  _floor_cell_totals =
      register_buffer("floor_cell_totals", torch::stack({cells, cells}));
  _floor_steps = register_buffer(
      "floor_steps", torch::zeros({EfStatus::kNumFloors, EfStatus::kNumStep},
                                  torch::kFloat64));
  _floor_step_totals = register_buffer(
      "floor_step_totals",
      torch::zeros({2, EfStatus::kNumFloors, EfStatus::kNumStep},
                   torch::kFloat64));
  _floor_partial = register_buffer(
      "floor_partial", torch::zeros({EfStatus::kNumPartial}, torch::kFloat64));
  _floor_partial_totals = register_buffer(
      "floor_partial_totals",
      torch::zeros({2, EfStatus::kNumPartial}, torch::kFloat64));
  _floor_attempts =
      register_buffer("floor_attempts", torch::zeros({2}, torch::kInt64));
  _floor_referenced = false;
  for (auto &output_type : output_types) output_type->bind(this);
  // V3 S4: the monitor's per-stage amount slots, sized for the integrator
  // before the executor's save list is taken
  phydro->flux_register().monitor().set_stage_count(
      static_cast<int>(pintg->stages.size()));
  // a wall batch per register, so that each batch holds one dtype
  _wall_batch = std::make_shared<WallBatch>();
  phydro->flux_register().set_wall_batch(_wall_batch);
  _scalar_wall_batch = std::make_shared<WallBatch>();
  pscalar->freg.set_wall_batch(_scalar_wall_batch);
  register_flux_storage();

  //// ------- (10) stage executor (StageExecutor::mode) ------- ////
  // a Mesh's executor is kept only by the block it holds (a clone gets its own)
  if (_mesh_executor && _executor &&
      _executor_index < _executor->num_blocks() &&
      _executor->block_at(_executor_index) == this) {
    _executor->invalidate(_executor_index);
  } else {
    _executor = std::make_shared<StageExecutor>(this);
    _executor_index = 0;
    _mesh_executor = false;
  }
}

std::vector<torch::indexing::TensorIndex> MeshBlockImpl::part(
    std::tuple<int, int, int> offset, PartOptions const &opts) const {
  int nc1 = options->coord()->nc1();
  int nc2 = options->coord()->nc2();
  int nc3 = options->coord()->nc3();
  int nghost_coord = options->coord()->nghost();

  int is_ghost = opts.exterior() ? 1 : 0;

  auto [o3, o2, o1] = offset;
  // per dimension x1, x2, x3: the offset (-1 inner, 0 interior, 1 outer),
  // the cell count with ghosts and the interior extension
  std::array<int, 3> off = {o1, o2, o3}, nc = {nc1, nc2, nc3},
                     ext = {opts.extend_x1(), opts.extend_x2(),
                            opts.extend_x3()};
  std::array<torch::indexing::Slice, 3> sl;
  for (int d = 0; d < 3; ++d) {
    int nx = nc[d] > 1 ? nc[d] - 2 * nghost_coord : 1;
    int nghost = nx == 1 ? 0 : nghost_coord;
    int start, len;
    if (off[d] == -1) {
      start = nghost * (1 - is_ghost);
      len = std::min(nghost, opts.depth());
    } else if (off[d] == 0) {
      start = nghost - ext[d];
      len = nx + 2 * ext[d];
    } else {  // 1
      start = nx + nghost * is_ghost;
      len = std::min(nghost, opts.depth());
    }
    sl[d] = torch::indexing::Slice(start, start + len);
  }
  auto slice1 = sl[0], slice2 = sl[1], slice3 = sl[2];
  auto slice4 = torch::indexing::Slice();

  if (opts.ndim() == 1) {
    return {slice1};
  } else if (opts.ndim() == 2) {
    return {slice2, slice1};
  } else if (opts.ndim() == 3) {
    return {slice3, slice2, slice1};
  } else if (opts.ndim() == 4) {
    return {slice4, slice3, slice2, slice1};
  } else {
    throw std::runtime_error("part: ndim must be 1-4.");
  }
}

double MeshBlockImpl::initialize(Variables &vars, char const *restart_file) {
  if (_playout->has_process_group()) {
    _playout->comm->barrier();
  }

  //// ------------ (1) Set up a signal handler ------------ ////
  SignalHandler::GetInstance();

  if (restart_file != nullptr) {
    return _init_from_restart(vars, std::string(restart_file));
  }

  initialize_under_mesh(vars);
  return 0.;  // default start time is 0.0
}

void MeshBlockImpl::initialize_local(Variables &vars) {
  TORCH_CHECK(!vars.count("solid"),
              "solid was retired; use set_embedded_boundary");
  torch::Tensor hydro_w, scalar_r;

  //// ------------ (2) Check hydro primitive ------------ ////
  int64_t nc3 = options->coord()->nc3();
  int64_t nc2 = options->coord()->nc2();
  int64_t nc1 = options->coord()->nc1();

  TORCH_CHECK(vars.count("hydro_w"),
              "initialize: hydro_w is required for hydro model.");
  // The FP32 perturbation mode keeps the initial primitives in FP64 until
  // the stored departures are formed (finalize_initialization): casting the
  // totals first would round every cell's departure at the ulp of the total
  // (8e-3 Pa, 4e-5 K at 1e5 Pa, 300 K), a seed the flow then amplifies.
  // Conversely, user-supplied FP32 totals must be promoted before W->U
  // for FP64 perturbations so that the first step matches its RK backups.
  if (policy.owns_dtypes() && !policy.fp32_perturbation())
    vars["hydro_w"] = policy.cast(Quantity::kPrimitive, vars.at("hydro_w"));
  hydro_w = vars.at("hydro_w");

  TORCH_CHECK(hydro_w.sizes() ==
                  std::vector<int64_t>({phydro->peos->nvar(), nc3, nc2, nc1}),
              "initialize: hydro_w has incorrect shape.", " Expected [",
              phydro->peos->nvar(), ", ", nc3, ", ", nc2, ", ", nc1,
              "] but got ", hydro_w.sizes());

  if (pscalar->nvar() > 0) {
    TORCH_CHECK(vars.count("scalar_r"), "initialize: scalar_r is required");
    if (phydro->options->perturbation() && !policy.fp32())
      vars["scalar_r"] =
          policy.cast(Quantity::kScalarState, vars.at("scalar_r"));
    scalar_r = vars.at("scalar_r");
    TORCH_CHECK(scalar_r.sizes() ==
                    std::vector<int64_t>({pscalar->nvar(), nc3, nc2, nc1}),
                "initialize: scalar_r has incorrect shape");
  }
  // The dense EOS and face solvers require admissible storage in solid
  // cells. Their primitive state is a resting dry gas at reference conditions.
  if (_eb) {
    auto covered = _eb->flags.eq(2);
    hydro_w.copy_(
        torch::where(covered, _eb_neutral_w.to(hydro_w.options()), hydro_w));
    if (scalar_r.defined()) scalar_r.masked_fill_(covered, 0.);
  }
  // Capture before any physical face fill, independently of mutable inputs.
  if (has_radiating_boundary()) {
    vars["boundary_reference_w"] = hydro_w.clone();
    if (scalar_r.defined()) vars["boundary_reference_r"] = scalar_r.clone();
  }
  apply_boundaries(vars, hydro_w, scalar_r, true);
}

void MeshBlockImpl::initialize_under_mesh(Variables &vars) {
  initialize_local(vars);
  exchange_state(vars, "hydro_w", kPrimitive, "scalar_r");
  finalize_initialization(vars);
  // Initial redistribution can also change the neighbouring block's donor
  // cells after the primitive ghost exchange. Publish the conserved result.
  if (_eb) exchange_ghost_zones(vars);
}

void MeshBlockImpl::build_hydro_reference(Variables &vars) {
  // the initial state with the velocities zeroed, in totals; its ghosts
  // come from the same boundary functions as the state, so for the linear
  // fills (reflect, periodic, exchange copies) BC(ref + u') = BC(ref) + BC(u')
  TORCH_CHECK(!phydro->has_reference(),
              "build_hydro_reference: the reference already exists");
  if (phydro->options->perturbation()) {
    build_reference_column(vars.at("hydro_w"));
    return;
  }
  auto w_ref = vars.at("hydro_w").clone();
  w_ref.narrow(0, IVX, 3).zero_();
  auto u_ref = phydro->peos->compute("W->U", {w_ref});
  Variables tmp = vars;  // apply_boundaries reads only the references
  apply_boundaries(tmp, u_ref, torch::Tensor());
  if (options->layout()->is_cubed_sphere()) {
    // The state exchange interpolates conserved cell averages. Its static
    // part must use exactly the same stencil, including subdivided corners.
    Variables background{{"hydro_u", u_ref}};
    exchange(background, SyncOptions().interpolate(true).type(kConserved));
  }
  phydro->set_reference(u_ref);
  if (options->verbose()) {
    SINFO(MeshBlock) << "anomaly reference built, shape "
                     << phydro->u_ref().sizes() << std::endl;
  }
}

void MeshBlockImpl::build_reference_column(torch::Tensor const &hydro_w) {
  // CANOE-77: the whole global x1 column in FP64, the same arithmetic on
  // every block, then this block's slice; ghosts stay hydrostatic
  auto const &co = pcoord->options;
  auto peos = phydro->peos;
  for (int f : {0, 1})  // the parity of rho', p' is for reflecting walls
    TORCH_CHECK(!phydro->is_x1_wall(f) || is_reflecting(options->bfuncs()[f]),
                "dynamics: perturbation is refused: the x1 ",
                f ? "outer" : "inner",
                " boundary must be a reflecting wall, periodic or an exchange");
  int nvar = peos->nvar(), ny = nvar - ICY;
  auto f64 = torch::TensorOptions().dtype(torch::kFloat64);
  auto probe = torch::zeros({nvar, 1, 1, 1}, f64);
  probe[IDN].fill_(1.), probe[IPR].fill_(1.);
  double gamma = peos->adiabatic_index(probe).item<double>();
  auto inv_rf = [&](std::vector<double> const &y) {
    for (int n = 0; n < ny; ++n) probe[ICY + n].fill_(y[n]);
    return peos->compute("W->T", {probe}).item<double>();
  };
  std::vector<std::string> names;
  for (int n = 0; n < ny; ++n)
    names.push_back(kintera::species_names.at(n + 1));
  auto col = snap::build_reference_column(
      phydro->options->refcol(), co->global_x1f(), co->x1f_ghosts(),
      phydro->options->grav()->grav1(), inv_rf, (gamma - 1.) / gamma, names);
  // CANOE-79: a column with reacting species is equilibrated once by
  // kintera's solve, in FP64 before the slice and cast, at fixed rho and
  // e = W->I (the IPR row of W->U at rest); p and T follow from (rho, e, y)
  auto const &th = phydro->options->eos()->thermo();
  int n = col.rho_c.size(0);
  if (ny > 0 && th && th->reactions().size() > 0) {
    // the solve runs where the EOS and kintera live (the block's device)
    for (auto *t :
         {&col.rho_c, &col.pres_c, &col.temp_c, &col.yfrac, &col.pres_f})
      *t = t->to(hydro_w.device());
    auto w = torch::zeros({nvar, 1, 1, n}, f64.device(hydro_w.device()));
    auto energy = [&](torch::Tensor const &p) {
      w[IDN].copy_(col.rho_c.view({1, 1, n}));
      w[IPR].copy_(p.view({1, 1, n}));
      w.narrow(0, ICY, ny).copy_(col.yfrac.view({ny, 1, 1, n}));
      return peos->compute("W->I", {w}).view({n}).clone();
    };
    auto rows = [&] {
      return torch::cat({(col.rho_c * (1. - col.yfrac.sum(0))).unsqueeze(0),
                         col.rho_c * col.yfrac});
    };
    auto e = energy(col.pres_c);
    auto eq = thermo()->equilibrate_reference(rows(), e);
    col.yfrac = eq.narrow(0, 1, ny) / col.rho_c;  // the builder's rho kept
    auto e0 = energy(torch::zeros_like(e));       // W->I is linear in p
    col.pres_c = (e - e0) / (energy(torch::ones_like(e)) - e0);
    e = energy(col.pres_c);
    col.temp_c = peos->compute("W->T", {w}).view({n}).clone();
    // the setup refusal: the stored column's own increment, kintera's bound
    auto inc = thermo()->equilibrate_reference(rows(), e) - rows();
    double rel = (inc.abs().amax(0) / col.rho_c).max().item<double>();
    TORCH_CHECK(rel <= kintera::ThermoYImpl::kReferenceIncrementBound,
                "dynamics: perturbation is refused: the reference column is "
                "not equilibrated: its own adjustment moves a species row by ",
                rel, " of the cell density, above kintera's bound ",
                kintera::ThermoYImpl::kReferenceIncrementBound);
  }
  // CANOE-82 A1: how far the stored p_c is from the mean of its faces (the
  // centre's point value: O(dz^2) of the column's curvature)
  auto mean = 0.5 * (col.pres_f.narrow(0, 0, n) + col.pres_f.narrow(0, 1, n));
  SINFO(MeshBlock)
      << "reference column: max |p_c - face mean| / p_c = "
      << ((col.pres_c - mean).abs() / col.pres_c).max().item<double>() << "\n";
  auto [cells, faces] = column_slice(col, *co);
  phydro->pref->set("column_faces", faces.to(hydro_w.device()));
  phydro->pref->set("column_cells", cells.to(hydro_w.device()));
  // u0 = W->U of the column at rest, on the block's full shape
  auto c = phydro->column_cells().to(hydro_w.device());
  auto w_ref =
      torch::zeros_like(hydro_w, hydro_w.options().dtype(torch::kFloat64));
  for (int row : {(int)IDN, (int)IPR})
    w_ref[row] = c[row == IDN ? 0 : 1].view({1, 1, -1});
  for (int n = 0; n < ny; ++n) w_ref[ICY + n] = c[3 + n].view({1, 1, -1});
  phydro->set_reference(peos->compute("W->U", {w_ref}));
  prime_reference_increment();
}

void MeshBlockImpl::prime_reference_increment() {
  auto const &th = phydro->options->eos()->thermo();
  if (!th || th->reactions().empty() || !phydro->species_ref().defined() ||
      phydro->species_ref().size(0) == 0)
    return;
  // the views a stage passes: reference_for's, on the interior (lane 3)
  auto const &c = pcoord->options;
  auto [rho_b, e_b] = phydro->reference_for({c->nc3(), c->nc2(), c->nc1()});
  auto rho = rho_b.index(part({0, 0, 0}, PartOptions().exterior(false)));
  auto e = e_b.index(part({0, 0, 0}, PartOptions().exterior(false).ndim(3)));
  if (phydro->fp32_phase()) {
    // the FP32 solve's own reference: FP64 rows, cast once by the first stage;
    // a column reference stays a column
    auto rows = phydro->reference_rows();
    if (rows.size(1) == 1 && rows.size(2) == 1) {
      rho = rho.narrow(1, 0, 1).narrow(2, 0, 1);
      e = e.narrow(0, 0, 1).narrow(1, 0, 1);
    }
    try {
      phydro->pref->set("phase", thermo()->saturation_reference(rho, e));
    } catch (c10::Error const &err) {
      TORCH_CHECK(false, "dynamics: phase-precision float32 is refused: ",
                  err.what_without_backtrace());
    }
    return;
  }
  thermo()->forward_increments(rho, e, torch::zeros_like(rho),
                               torch::zeros_like(e), /*warm_start=*/false);
}

void MeshBlockImpl::finalize_initialization(Variables &vars) {
  auto hydro_w = vars.at("hydro_w");
  auto scalar_r =
      vars.count("scalar_r") ? vars.at("scalar_r") : torch::Tensor();
  //// ------ (7) Computer hydro and scalar conserved -------- ////

  vars["hydro_u"] = phydro->peos->compute("W->U", {hydro_w});
  // anomaly storage (fp32 roadmap Step 1, D1): the static reference is the
  // initial state at rest, built here from totals
  if (phydro->anomaly()) build_hydro_reference(vars);
  if (pscalar->nvar() > 0) {
    // Seed with the conserved (dry) density, as set_scalar_primitive divides.
    vars["scalar_s"] = vars.at("hydro_u")[IDN] * scalar_r;
  }
  // from here on hydro_u holds rows {IDN, IPR} as anomalies
  if (phydro->has_reference()) phydro->sub_reference_(vars.at("hydro_u"));
  if (policy.fp32()) {
    vars["hydro_u"] = policy.store(Quantity::kHydroState, vars.at("hydro_u"));
    if (vars.count("scalar_s"))
      vars["scalar_s"] =
          policy.store(Quantity::kScalarState, vars.at("scalar_s"));
    // the departures are stored; the primitives now take their dtype
    if (policy.fp32_perturbation()) {
      vars["hydro_w"] = policy.cast(Quantity::kPrimitive, vars.at("hydro_w"));
      hydro_w = vars.at("hydro_w");
    }
  }

  if (_eb) {
    auto u = vars.at("hydro_u");
    auto scalar =
        vars.count("scalar_s") ? vars.at("scalar_s") : torch::Tensor();
    auto bad = redistribute(u, scalar);
    TORCH_CHECK(!bad.item<bool>(),
                "inadmissible initial embedded-boundary neighborhood state");
    phydro->peos->forward(u, hydro_w);
    if (scalar.defined()) set_scalar_primitive(vars, scalar, u, *phydro);
  }

  apply_boundaries(
      vars, vars.at("hydro_u"),
      vars.count("scalar_s") ? vars.at("scalar_s") : torch::Tensor());
}

std::map<std::string, int64_t> MeshBlockImpl::execution_report() const {
  return _executor->report();
}

Capability MeshBlockImpl::execution_capability(Variables const &vars) const {
  return _executor->capability(_executor_index, vars);
}

void MeshBlockImpl::bump_config_generation() {
  _executor->bump_config_generation();
}

void MeshBlockImpl::use_executor(std::shared_ptr<StageExecutor> executor,
                                 int index) {
  TORCH_CHECK(executor && index >= 0 && index < executor->num_blocks(),
              "MeshBlock::use_executor: block index ", index,
              " not in the executor");
  _executor = std::move(executor);
  _executor_index = index;
  _mesh_executor = true;
}

void MeshBlockImpl::register_flux_storage() {
  auto &freg = phydro->flux_register();
  for (int d = 1; d <= 3; ++d) {
    auto name = std::to_string(d);
    if (freg.total(d).defined())
      _state.register_storage("freg.total" + name, freg.total(d));
    if (freg.split_direct(d).defined()) {
      _state.register_storage("freg.rec" + name, freg.split_rec(d));
      _state.register_storage("freg.direct" + name, freg.split_direct(d));
    }
    if (freg.has_step_field(d))
      _state.register_storage("freg.step" + name, freg.step_field(d));
  }
  auto &mon = freg.monitor();
  for (auto [name, t] :
       {std::pair<char const *, torch::Tensor>{"freg.counters", mon.counters},
        {"freg.minima", mon.minima},
        {"freg.retry_flags", mon.retry_flags}})
    if (t.defined()) _state.register_storage(name, t);
  // the amounts, once they are on the register's device: a warm-up or
  // capture pass books and folds them like a stage. Nothing is moved here
  // (a copy would sync in a step); place_flux_storage moves them
  if (mon.counters.defined()) {
    auto amounts = mon.amount_storage();
    char const *names[] = {"freg.amount.rate", "freg.amount.post",
                           "freg.amount.step"};
    for (size_t i = 0; i < amounts.size(); ++i)
      if (amounts[i].device() == mon.counters.device())
        _state.register_storage(names[i], amounts[i]);
  }
  // V3 S4: the stage's count masks and the wall planes sit in fixed storage
  // that the advance writes and the combine reduces, then zeroes; a warm-up
  // of the combine leaves them zeroed, so they are restored like the amounts
  // before the capture reads them (allocated at a stage's first post, so a
  // later registration finds them)
  if (mon.count_storage().defined())
    _state.register_storage("freg.counts", mon.count_storage());
  if (pscalar && pscalar->freg.monitor().count_storage().defined())
    _state.register_storage("sreg.counts",
                            pscalar->freg.monitor().count_storage());
  if (_wall_batch && _wall_batch->storage().defined())
    _state.register_storage("wall_batch", _wall_batch->storage());
  if (_scalar_wall_batch && _scalar_wall_batch->storage().defined())
    _state.register_storage("scalar_wall_batch", _scalar_wall_batch->storage());
  // V3 C1: the implicit correction's step status, FP64-stage predicate and
  // meters, written in every stage with the solve
  if (phydro->picorr)
    for (auto const &[name, t] : phydro->picorr->capture_storage())
      _state.register_storage(name, t);
}

void MeshBlockImpl::place_flux_storage() {
  auto &mon = phydro->flux_register().monitor();
  if (mon.counters.defined()) mon.place_amount_storage(mon.counters.device());
}

std::shared_ptr<kintera::ThermoYImpl> MeshBlockImpl::thermo() const {
  // by name: the EOS types keep their ThermoY private
  auto modules = named_modules();
  auto m = modules.find("hydro.eos.thermo");
  return m ? std::dynamic_pointer_cast<kintera::ThermoYImpl>(*m) : nullptr;
}

void MeshBlockImpl::set_chemistry(kintera::KineticsOptionsImpl reactions) {
  check_net_flux_attach(phydro.get(), false, "no chemistry (set_chemistry)");
  auto pthermo = thermo();
  TORCH_CHECK(pthermo, "MeshBlock::set_chemistry needs an EOS with a thermo");
  _chemistry =
      std::make_shared<ChemistrySource>(std::move(reactions), pthermo->options);
}

void MeshBlockImpl::prepare_thermo(torch::Tensor const &hydro_u) {
  prepare_thermo(hydro_u.device(), hydro_u.scalar_type(), hydro_u.sizes());
}

void MeshBlockImpl::prepare_thermo(torch::Device device, torch::Dtype dtype,
                                   at::IntArrayRef shape) {
  auto pthermo = thermo();
  if (!pthermo) return;
  // prepare() (idempotent) gives the counter, the active-set buffers and the
  // table their interior shape, device and dtype before the first adjustment
  // or a capture (K.rst 3.3, 3.5); an unprepared module throws in a capture
  auto sub3 = part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
  // the interior's shape, from a meta tensor of the state's shape (no data)
  auto interior =
      torch::empty(shape,
                   torch::TensorOptions().device(torch::kMeta).dtype(dtype))[0]
          .index(sub3)
          .sizes()
          .vec();
  if (_eb) interior = {1, 1, _eb_fluid_indices.numel()};
  // the EOS computes in the state's dtype; the adjustment takes total_u(),
  // FP64 for an FP32 anomaly state (HydroImpl::total_u). The module's own
  // table is the adjustment's (prepare), so no call inside a capture swaps
  // it (alloc_epoch(m) stays put, K.rst 3.3); the state's table only has to
  // exist in kintera's store before the capture (tables_for)
  // (dynamics.perturbation: the phase step's solve is FP64 whatever the state,
  // CANOE-79 option A, lane 3)
  auto const &th = phydro->options->eos()->thermo();
  bool phase64 =
      phydro->options->perturbation() && th && !th->reactions().empty();
  auto totals = (dtype == torch::kFloat32 && phydro->has_reference() &&
                 !phydro->options->perturbation()) ||
                        phase64
                    ? torch::kFloat64
                    : dtype;
  if (totals != dtype)
    kintera::tables_for(
        pthermo->options,
        torch::empty({0}, torch::TensorOptions().device(device).dtype(dtype)));
  pthermo->prepare(device, totals, interior);
  if (!_active_set0.second.defined() ||
      _active_set0.second.device() != device ||
      !_active_set0.second.sizes().equals(interior))
    _active_set0 = pthermo->make_active_set_storage();
}

}  // namespace snap
