Execution: eager and CUDA graphs
================================

On a CUDA device ``snapy`` runs each stage as captured CUDA graphs by default,
and eagerly wherever a case cannot be captured; on CPU and MPS it runs
eagerly. Eager execution is the reference: a graph replay gives the same bits.

Selecting the execution
-----------------------

The deck selects it under ``integration``::

  integration:
    execution: auto           # auto | eager | cuda-graph
    execution-strict: false   # true: refuse a case that cannot be captured

The two key names are provisional until the V3 naming is confirmed.

- ``auto`` (default, also when the key is absent): ``cuda-graph`` when the
  block is on a CUDA device, ``eager`` otherwise. With
  ``execution-strict: true`` it means ``cuda-graph``.
- ``eager``: every stage runs eagerly, on any device. ``execution-strict:
  true`` with ``eager`` is refused when the options are read.
- ``cuda-graph``: a case that can be captured runs each stage as a graph; any
  other case runs eagerly, and each reason is logged once per block (a
  warning). With ``execution-strict: true`` such a case is refused before its
  first launch, and the error lists the reasons.
- A ``Mesh`` can capture multiple blocks, including cubed-sphere panels.
  With ``dynamics.acoustic-filter`` enabled, graph capture supports a
  cubed sphere with all panels in one process on one GPU, in FP32 or
  FP64. Other filtered geometries and distributed filtered meshes use
  eager execution. All other
  capture conditions apply, including the exclusion of passive tracers
  with the EOS limiter enabled.

Capability matrix
-----------------

Numerical support is the eager columns; graph support is separate.

.. csv-table::
   :header: "Case", "eager FP64", "eager FP32", "graph FP64", "graph FP32"

   "Cartesian dry, 1 block", "yes", "yes", "yes (below)", "yes (below)"
   "Cartesian, N blocks, UCX ranks", "yes", "yes", "yes (ranks, below)", "yes (ranks, below)"
   "kintera moist", "yes", "partly", "no (G2)", "no (G2)"
   "vertical implicit correction", "yes", "Cartesian or wide sphere solve", "yes (below)", "yes (below)"
   "cubed sphere", "yes", "yes", "yes (below)", "yes (below)"
   "acoustic filter", "yes", "yes", "local cubed sphere", "local cubed sphere"
   "user TorchScript forcing", "yes", "yes", "no", "no"
   "radiation (pyharp/pydisort)", "not on the step path", "no", "no", "no"

CPU and MPS run eager only. CUDA graph tests include a dry Cartesian Straka
case with one species, no reactions, the EOS limiter off, an ideal-moist EOS,
HLLC, RK3, one block, no solid mask and constant gravity. Its vertical
implicit solve reads the block's device timestep. Cubed-sphere graph tests
use six dry gnomonic-equiangle panels with a radial reference column.

The stage executor supports both ``rk2`` and ``rk3``. The production
Double Mach reflection example captures one graph per RK2 stage on CUDA
with the default ``execution: auto``. The driver updates the moving shock
boundary before each stage and checks step acceptance after both stages.
Its output reports ``graph_captures`` and ``graph_replays``.

CUDA graphs support
``const-gravity``, ``coriolis``, ``diffusion``, ``body-heat``, ``bot-heat``,
``top-cool``, ``relax-bot-comp``, ``relax-bot-temp``, ``relax-bot-velo``,
``top-sponge-lyr`` and ``bot-sponge-lyr``, individually or together.
Capture eligibility follows each registered source's ``capturable``
declaration in both source phases. A noncapturable built-in (including
``plume-forcing``) makes the entire block eager; in a Mesh this makes every
block eager. Strict execution refuses the configuration before launch.
This is a registry-level guarantee for plume: the current EOS factory does
not implement ``plume-eos``, so an end-to-end plume deck cannot be constructed.
A ``plume-forcing`` entry under another EOS does not register a plume source.
User TorchScript forcings run in an eager segment between graphs when strict
execution is disabled, including when built-ins and radial diffusion are present.

The implicit radial half-steps and their flux-register posts read the device
timestep. Changing a finite, nonnegative timestep, including between RK
stages or returning to a previous value, does not invalidate their graphs.
A zero radial timestep is a no-op; negative or nonfinite values are refused.
Previously, radial splitting keyed both advance and combine on the host dt,
so every stage's compute segments recaptured on every dt change, including
the middle stage, which performs neither radial half-step.

``MeshBlock.execution_capability(vars)`` returns a block's row for its own
configuration and variables: ``eager_fp64``/``eager_fp32`` (its precision),
``graph_fp64``/``graph_fp32`` (whether it can be captured) and
``eager_reasons`` (why its stages run eagerly).

What a graph depends on
-----------------------

A stage's graph is captured again when any of these changes: the device, the
shapes, strides or dtypes of the state, the state store's generation, the
configuration generation or the stage. Ordinary forcing kernels read ``dt``
from a device scalar at replay. A segment that reads the host timestep
also includes ``dt`` in its capture key. The store's generation changes
when its buffers move: ``to()``, a restart, or a variable that the caller
replaced between steps (it is copied into the block's fixed storage).
``bump_config_generation()`` recaptures after a change the graph cannot see,
such as the acoustic filter switch, its configured CFL,
``implicit-fallback-fp64`` or a live forcing scalar (``type: 123``
Coriolis ``omega*``, heating ``flux``/``dTdt``, relaxation ``tau``, diffusion
``nu_iso``/``kappa_iso``
and wall temperatures). These host options are baked into captures; after
mutating them, call ``block.bump_config_generation()`` before advancing.
This does not rebuild module caches: for example, ``type: xyz`` Coriolis
precomputes rotation fields during construction; construct a new block to
change those options.
The generation belongs to the executor: for a Mesh it invalidates all blocks'
compute segments, which recapture as their stages next execute. Even a
block-local invalidation aligns recapture of the corresponding stage/segment
across all Mesh blocks so their panel exchanges rendezvous correctly.
Diffusion profiles are immutable after construction and remain refused if
changed, even with a generation bump; construct a new block to change them.
A restart never serializes graphs.

Capture warms each stage up eagerly first, with the step's ``dt``, and then
restores the state, the registered flux-register storage and ``hydro_w``.
Retries stay on the host after the replay: ``check_redo`` restores the
step's backup, and a smaller ``dt`` reuses the graphs unless another capture
key component changed.

``MeshBlock.execution_report()`` counts captures, replays, eager stages and
held graphs.

Ranks
-----

The ranks of a process group (``torchrun``, one or more blocks per rank)
capture their stages as one process does. This needs a communicator that
sends CUDA tensors: ``BACKEND=ucx`` with a ``commux`` built with CUDA. A
stage's graphs stay on the rank's device. The ghost exchange after each
stage runs on the host between the graphs, and an exchange inside a stage
(conversion-order 4's primitive ghosts, the cubed sphere's panel seams) cuts
its segment in two graphs with the sends and receives between them.

Each rank captures on its own, when its own graphs are missing or stale (its
first step, a restart, ``bump_config_generation()``), and the ranks need not
run the same execution: a rank that captures, a rank that replays and a rank
that runs eagerly all meet at an exchange once per stage. A capture runs its
segment five times (three warm-ups, the capture and the replay) and keeps
only the replay's result, so in the first four an exchange with another rank
does not reach that rank: what it would receive is replaced by the block's
own values (its edge cells for ghosts, its own rows for a seam's fluxes).
The replay exchanges with the other ranks as an eager stage does: each
exchange posts its sends and receives in one host step and waits for them in
a later one, so two exchanges can be in flight together. Blocks of the same
process still capture together.

An x1 split (``nb1 > 1``) still runs eager, in one process or several.

Step acceptance and pressure flux
---------------------------------

``integration.redo`` defaults to ``true``. Setting it to ``false`` accepts
each completed step without evaluating retry flags, reading them back to the
host, or reducing them across ranks. Use the same setting on every rank.
Accepted-step observers still run. By default ``check_redo(vars)`` refreshes
``hydro_w`` for adaptive timesteps and diagnostics. A fixed-step caller that
reads only conserved variables can call
``check_redo(vars, refresh_primitives=False)`` to skip this conversion when
redo is disabled and the run has no configured outputs. In that case
``hydro_w`` contains the primitives at the start of the last RK stage.

With ``dynamics.perturbation: true``, FP32 storage requires ``ideal-moist``
and supports both HLLC and LMARS on Cartesian and cubed-sphere grids.
Both solvers compute face pressure departures from the prescribed column.

With ``dynamics.perturbation`` off, mixed precision uses HLLC and keeps
the conserved state in FP64. Setting ``dynamics.perturbation-flux: false``
makes HLLC carry the total pressure in its momentum flux. This skips the
perturbation EOS, background pressure shifts at faces, and separate
background gradient.
The Cartesian shock sweeps share one FP32 copy of the primitive state.
The Double Mach reflection example uses total pressure. In a stratified
atmosphere, use ``perturbation-flux: true`` when the pressure differences
that drive the flow approach the spacing between FP32 values at the
background pressure. At 100,000 Pa that spacing is 0.0078125 Pa. Splitting
subtracts the reference before rounding the face pressure to FP32, so the
Riemann solver can resolve a smaller difference. Both treatments compute
the gravity-enabled x1 hydrostatic reference in FP64 on CPU and CUDA.

Floor record
------------

Each block counts how many interior cells every floor or clamp changed in the
state each Runge-Kutta stage left. The counts are never read back into the
state, the retry decision or the time step. They matter because a pressure
floor that acts after stage 1 or 2, and is gone at the end of the step, raises
no retry.

``dict(block.named_buffers())`` holds two integer tables. ``floor_counts``
``[1 + stages, 14]`` is the last attempt's: row 0 is the step's input state, row
``s`` the state stage ``s`` left. ``floor_totals`` ``[2, 1 + stages, 14]`` sums
the run's accepted steps ``[0]`` and rejected attempts ``[1]``. The columns:

- 0 ``nan``: a NaN set to zero;
- 1 ``density``: the conserved first row (the dry gas) at ``density-floor``;
- 2 ``temperature``: the energy raised to ``temperature-floor``;
- 3 ``species``, 4 ``species_roundoff``: a negative species repaired, above
  round-off and within it. The cells that gave the mass are not counted;
- 5 ``w_density``, 6 ``w_pressure``, 7 ``w_species``: the primitive density,
  pressure and mass fractions at their floors;
- 8 ``forcing``: a user forcing's species increment cut;
- 9 ``dry_clamp``: the dry-gas clamp of the vertical implicit correction;
- 10 to 12 ``face_density``, ``face_pressure``, ``face_species``: reconstructed
  faces, not cells, in all directions. Zero unless ``dynamics.face-event-counts``
  is ``true``;
- 13 ``species_clamp``: the vertical implicit correction asked a cell for more of
  a species than it held, and the transfer was cut. Unlike ``dry_clamp`` it
  raises no retry.

The size of each change is kept beside the counts, in FP64 tables of the same
shapes: ``floor_sizes`` and, over the run, ``floor_size_totals`` hold the largest
change of one cell or face relative to a scale of that cell or face;
``floor_amounts`` and ``floor_amount_totals`` hold the sum of the changes, each
times its cell's volume. The scale is never the repaired value:

- columns 1, 3, 4, 5, 8, 9 and 13, a density: the cell's total density at the
  start of the step, ``|dry| + sum |species|``. A cell's negative species are added up;
- columns 2 and 6, an energy density or a pressure: the cell's total energy
  density ``|E|`` at the start of the step;
- columns 7 and 12, a mass fraction: 1;
- columns 10 and 11, a face: the smaller magnitude of the same quantity in the
  two cells beside it.

A size is infinite where the scale is zero or not finite, where the change is
not finite, and in every cell that held a NaN; it is never NaN, and it is above
zero wherever the count is. The sums are in kg, or in J for columns 2, 6 and 11,
and are printed also as a fraction of ``floor_reference``, the block's mass,
``|E|`` and pressure times volume at the start of its first step. They add up
every stage's change without the Runge-Kutta weights. A face floor changes a flux and adds nothing to a cell:
its sum weights each face with the volume of the cell above it, a mass fraction
also with the smaller density beside it.

The absolute changes are kept too, on the CPU. ``floor_cells`` ``[1 + stages, 14,
5]`` and the run's ``floor_cell_totals`` ``[2, 1 + stages, 14, 5]`` hold, per state
and column: the largest absolute change; that cell's value before the floor; its
total density before the floor; and the smallest value and the smallest total
density before the floor of all the cells the floor changed (infinite: none).
Species changes are partial densities and are added up over a cell's negative
species, whose lowest value is the one kept; mass fractions are multiplied by the
total density of the cell or face. The dry clamp's value before is the negative
density the cell would have ended at; the species clamp's is minus the density it
withheld, added up over the species it cut. A face has its own value and its own
total density, on its own side.

``floor_steps`` ``[14, 5]`` and ``floor_step_totals`` ``[2, 14, 5]`` add the absolute
changes of one cell, or one side of a face, over the states of a step, and hold
the largest sum; the largest sum over the cell's total density; the largest sum
over the cell's own value before the floor; and in how many cells the density,
and the own value, is no scale. The scale is the smallest the cell had where the
floor acted. Zero, negative, NaN or infinite, it is none: the ratio is infinite
and the cell is counted, whatever the size. Columns 3 and 4 share one sum. An
energy or a pressure has no ratio to a density (NaN). On other devices the sums
are not recorded: infinite, with ``-1`` cells.

``floor_partial`` ``[3]`` and ``floor_partial_totals`` ``[2, 3]`` add the changes of
all floored partial densities of one cell, columns 1, 3, 4 and 7, over the states
of a step: the largest sum in one cell; the largest sum over the smallest total
density the cell had where one of them acted; and in how many cells that density
is no scale. The largest sums of the single columns may lie in different cells,
so they do not give it. The clamps and the forcing (8, 9, 13) are not in it. Over
the run, the sum of columns 1, 3, 4 and 7 of ``floor_amount_totals`` is their mass.

``floor_attempts`` holds the number
of accepted steps and rejected attempts, and ``floor_reference`` also the sum of
pressure times volume. All of them start again at a restart, and each block has
its own: for a domain, add the sums, the references and the counts of cells over
the blocks, and take the largest of the ratios.

Row 0 looks at the state the last step left. A floor that acted on the last state
of an accepted step acts on it again there. The count shows it again, but the
sums do not, neither per cell nor over the run: a cell whose floor finds the same
value and density and makes the same change belongs to the step before. That holds
for a retry too, and on the CPU only; other devices add both.

A cell counts once per state and column. An attempt with a count prints one line
that says ``accepted`` or ``rejected``; an attempt without one prints nothing.
``finalize`` prints the run's sums, ``none`` included. On CUDA with
``integration.redo: false`` only the tables are kept, so that the log adds no
device synchronization. Floors applied by ``initialize`` are not counted, and
with ``integration.redo: false`` and ``refresh_primitives=False`` a primitive
floor on a step's last state shows in row 0 of the next step.

Benchmark
---------

``tools/bench_execution.py`` (run from ``tests/``) times the four
precision/execution combinations of the dry Straka case on one GPU, with the
run order alternated between repeats, and reports the wall time per step, its
spread, the captures and replays, the peak memory and the speed-up over the
eager run of the same precision.
