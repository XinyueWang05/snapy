# Output formats design

## Campaign order and review gates

At kickoff, Xi put the running perturbation-form, cut-cell and Fridica work,
including each author's reviews, ahead of output formats. The cut-cell PRs
have since merged ([#424], [#425]). The perturbation-form wall fix and its lane 2
gate were priorities in that campaign. Output-formats lane 1 supplies the
shared writer interface.

Xi placed the lane 4 tracer design section (CANOE-71) of the perturbation
note on [PR #419](https://github.com/chengcli/snapy/pull/419) ahead of this note
in message `1796841842.615509`. Xi closed that section with one fold-in
commit in thread `1796744217.586119` (ruling `1796843578.300939`).

The design note and author contributions can start now. Xi allows local or fork
prototypes without a PR. Each author files the lane's code issue and opens its
code PR once both conditions hold:

1. Cheng's rulings from the kickoff thread are recorded in this note.
2. The author's open items in the running campaigns are **READY**, meaning with
   Cheng for review or merged.

At that point the author posts an ETA in their lane section, counted from when
both conditions are met. Output-formats lane 1 goes first. Lanes 2–6 stack on
lane 1. Each lane needs **three independent reviews of its current full commit
SHA**, with one of those reviews including a CUDA run, plus green CI and
resolved findings.

The source map below is pinned to
[`6a66fc02eadd131c31862e93c136a943a8b7df8d`][source]. This branch includes
main at [`481719be53b545837d8ee6824c14052f9af58414`][base]. The diff
between them covers the stage executor, hydro and embedded-boundary paths,
boundary documentation and two tests. The cited output and restart
implementations are identical at the two revisions.

## Kickoff questions

Xi orders the work against the running campaigns. Design questions and each
READY PR go to Cheng. Cheng confirmed the two roles in his kickoff reply
(`1796801063.628449`). The Jira links below follow Cheng's sprint
reconciliation receipt (`1796801368.351289`).
[CANOE sprint 9][canoe-sprint] · [CANOE-100 ordering comment][canoe-order]

Xi routed Linfeng's lane 2 questions in kickoff message `1796803612.794949`.
Linfeng confirmed the split in `1796803629.233249`.

### Ordering questions for Xi

- At what lane 1 milestone may lanes 2–6 stack their code PRs? Confirm whether
  authors may base them on the lane 1 branch once it is READY or wait for its
  merge.
- How should eligible output-formats lanes and their review slots be sequenced
  after lane 1 when authors or reviewers still hold higher-priority campaign
  work? Use the existing READY and ETA trigger above.
- Should the unchecked netCDF return-code fix land first, as its own issue
  and PR ahead of lane 2?

### Design rulings for Cheng

- **Q1, native Zarr library.** Choose a small in-house writer using libzstd
  or a library. Lane 3's fallback is zarrs through its C FFI. [CANOE-107][q1]
- **Q2, cubed-sphere layout.** Ruled: an explicit face axis,
  `[time, x1, face, x3, x2]`. [CANOE-108][q2]
- **Q3, write cost.** Cost is measured before review. **Still open, for
  Cheng:** the write limits for lanes 3–5. Those lanes may propose numbers.
  Lane 6's provisional limits, in its gate 8, do not apply to them.
  [CANOE-109][q3] · [CANOE-124](https://fridica.atlassian.net/browse/CANOE-124)
- **Q4, async collectives.** Keep collectives on the step thread as lane 4
  proposes, or allow a separate worker communicator with a defined failure
  protocol. This includes lane 6’s per-step tile exchange. [CANOE-110][q4]
- **Q5, website layout on the cubed sphere.** Ruled: per-face pyramids, with
  no regridding in the model. Lane 6 writes one array per level with a face
  axis, plus `lon` and `lat`. The browser does the projection.
  [CANOE-111][q5]
- **Lane 6 chunk shape and ownership.** Ruled: 256×256 horizontal tiles.
  Lane 6 gives the chunk owner, the tile exchange and the publish order. Its
  x1 extent of 1 is a proposal. **Still open:** who writes the coordinate and
  reduced-field chunks. Lane 6 names a writer only for `time`, the root. Lane 3
  names the blocks for its own store. [CANOE-115][chunk-ruling]
- **Q6, packaging.** Decide whether release wheels enable native Zarr and
  ADIOS2, including whether libzstd ships with Zarr. Confirm CI coverage
  for those configurations. [CANOE-112][q6]
- **Lane 1 writer lifecycle.** Should gridded formats share one stream per
  process, with block-free writes, all local blocks counted at step end and
  collective completion separate from optional file combining?
- **Lane 1 keys and precision.** Which formats accept the `double_precision`
  alias, how should conflicting explicit keys be diagnosed, and may time and coordinates
  use different precisions from the fields? Should sink capabilities select
  host or device preparation, and should `output_queue_depth` live on the
  block or the output entry? The queue's use of the table remains open below.
- **Queue access to lane 1's device table.** Rule on whether the queue
  consults the per-sink dtype/device table to prepare the ADIOS2 host
  snapshot. Cheng recorded this open question on the lane 4 Epic.
  [CANOE-104 comment 10336][queue-agreement]
- **Q7, BP5 ownership.** Decide whether to ship serial per-rank BP5 with an
  index first or require a shared MPI dataset. If serial ships first, decide
  whether the shared dataset belongs in CI or a follow-up.
- **Other lane 5 decisions.** For serial BP5, how does a reader find the
  last complete step common to all ranks? Should ADIOS2 reject ghost
  zones? Should SST CI use a Python or C++ reader? [CANOE-114][sst-reader]
- **Other lane-specific decisions for Cheng.** Lane 3 asks about committed
  length versus consolidated metadata, time precision and reorder/truncation
  errors. Lane 4 asks where combine and root
  error propagation run, which publication calls are collective and what
  readers see between drains. Lane 6 asks about quantization ranges,
  cut-cell weights, model versus pressure levels and transform scales.
  Each lane’s Questions subsection carries the detailed alternatives.
- **NCZarr stores.** Settled: merged in
  [#459](https://github.com/chengcli/snapy/pull/459) under CANOE-118. `type: nczarr`
  writes one store per block and never combines them. An explicit
  `combine: true` is refused by name at setup.
  [Refusal](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/writer_core.cpp#L351-L357) ·
  [No merge](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/netcdf.cpp#L320-L329)
- **NCZarr chunk shape and block alignment.** Settled for lane 2: merged in
  [#459](https://github.com/chengcli/snapy/pull/459) under CANOE-115. Each
  field chunk holds one record, the block's whole x1 extent and a horizontal
  tile of at most 256×256. Each store holds one block, so no chunk crosses a
  block edge, and the block's owner writes every chunk. A chunk is smaller
  than the block when a horizontal extent exceeds 256. Lanes 3 and 6 give
  their chunk shapes in their own sections.
  [Merged chunking](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/netcdf.cpp#L254-L268) ·
  [Shape test](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/tests/test_nczarr_python.py#L162-L165) ·
  [CANOE-115][chunk-ruling]
- **NCZarr compression.** Settled for the merged writer (#459): stores are
  uncompressed, and the `compression` key is refused by name. The configure
  probe tests no filter.
  [Type row](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/writer_core.cpp#L249-L259) ·
  [Key refusal](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/writer_core.cpp#L312-L324)
- **NCZarr version floor and CI.** Settled: merged in #459 under CANOE-120.
  Configure requires netCDF-C 4.8.1 or later built with NCZarr, and a store
  probe that passes. The Ubuntu job `build-and-test-nczarr` builds with
  `NCZARR=ON`.
  [Version check and probe](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/cmake/parameters.cmake#L49-L63) ·
  [CI job](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/.github/workflows/ci.yml#L214-L275)

#### Chunk shape and writer ownership inputs

| Lane | Sourced shape and owner | Reported evidence and gaps |
| --- | --- | --- |
| 2, NCZarr (Linfeng) | `(1, nx1, ≤256, ≤256)` and chunks aligned to block edges. The rank that owns the block writes its per-block store and metadata. | The kickoff read-back reports bitwise float32 equality for supported configurations on netCDF-C 4.10.1, including blosc on a 2×256×256 array stored in 128×128 chunks. Distributed writer, block stitching, and write-cost numbers for this proposal are unavailable. Kickoff messages `1796799863.238719` (read-back and tuple) and `1796801063.628449` (Cheng's attribution and block alignment). |
| 3, native Zarr v3 (Jiheng) | One writer per chunk, implemented by assigning each whole shard and all its inner chunks to one block owner. Shards are `[1, nc1, nc3, nc2]` for slabs or `[1, nc1, 1, nc3, nc2]` for the cubed sphere. Proposed slab inner chunks are `[1, 1, nc3, nc2]`, with a singleton face axis for the cubed sphere. Overrides divide the block. The root publishes shared metadata. | The Python model used 24 blocks on 6 processes, shards `[1,6,1,4,4]` and inner chunks `[1,6,1,2,2]`. It reported 48 distinct shard keys per step and 140,544 stored bytes versus 110,592 raw for `rho`. Production 256×256 performance numbers are unavailable. `lane3-zarr-v3-draft.md`, lines 84–89 and 166–183. |
| 6, website output (Zoey) | **256×256** is the horizontal contract. In the proposed `.ms.zarr` store, the process owning a chunk’s first cell gathers tiles and writes it. Root publishes level metadata and `0/time/zarr.json` last. CANOE-115 keeps 256×256 tiles. | Zoey reports local-server reads. Jiheng reports full-column, single-level prototype writes on a different grid and machine. The RTT figures are calculated. SNAPy pyramid write cost is unmeasured. [Measurements](#reported-read-requests-and-write-costs-for-the-lane-6-chunk-decision) |

The current cubed-sphere panel and process maps give the block boundaries and
ownership that any proposed stored layout needs to account for.
[Panel map][panel] · [Process owner][owner]

Cheng also owns the design decisions in each lane’s Questions subsection.
Each author should update their section with the kickoff ruling and the
agreed test criteria.

## Lane 1 — Shared output interface

**Author:** Jiachen Liu. Lane 1 supplies the gridded writer interface and the
shared output-deck vocabulary. Under Xi's ordering, lanes 2–6 stack on
lane 1. Their storage formats, queue implementation and website
layout belong to their respective lanes. The interfaces and key policies
below are my proposals for Cheng.

### What the writer does at the pinned revision

Each entry in `outputs` gets a zero-based `fid` in deck order and the file
ID `out<fid>`. Each block validates the options against its coordinate
domain and constructs its own writer. NetCDF and PNetCDF use
`GriddedWriter`. Budget and restart have dedicated writers with access to
the simulation state. A PNetCDF request in a build without PNetCDF fails
at setup. In a build without NetCDF, the NetCDF sink warns once on write.
[Deck order][l1-order] · [File ID][l1-fid] · [Dispatch][l1-dispatch] ·
[NetCDF build fallback][l1-fallback] · [Budget hooks][l1-hooks]

The mesh visits each local block. A due gridded output loads fields, sets
the index bounds, copies each field to contiguous CPU float64, then applies
slices and sums. A slice that misses the block skips the sink write. With
`combine: true`, that block still calls the combine hook. NetCDF counts
local block arrivals before the process barrier and root merge. PNetCDF
writes a shared file and requires one block per process. A gridded final
write returns immediately. [Block iteration][l1-visit] · [Writer][writer] ·
[Host copy][host-copy] · [Transforms][l1-transform] · [Root combine][root-combine] ·
[PNetCDF][pnetcdf]

### Proposed writer interface

Keep scheduling and statistics on each block. Replace the gridded format
selection with a table keyed by `type`. Each entry supplies a sink factory,
the supported keys, and its accepted field types and memory locations.
Keep the injectable sink constructor for callers and tests. Keep restart's
state dump and budget's observe/save/load hooks on their existing paths.
[Sink and constructor][l1-sink] · [Budget hooks][l1-hooks] · [Restart dump][restart-dump]

| Call | Proposed owner and contract |
| --- | --- |
| `open(stream)` | Once per output entry per process, shared by that process's local blocks. Pass the file ID, directory, basename, resolved options and fresh/resume state. Open lazily on the first due step after the counters are known. A per-step file sink can still open and close its physical file within a write. |
| `begin_step(time, file_number)` | Once per due stream per process. Use the pre-increment counter. Track arrivals by stream and counter, including blocks with an empty selection. |
| `write(context, frame)` | Once per contributing local block. The step thread supplies an immutable context with block ID, process rank, local and global extents, offsets, face and panel location, slice offsets, coordinate values and field metadata. A sink can issue one put per field. Deferred puts retain owned buffers until completion. |
| `end_step()` | Once per step on every process, after all of its local blocks have checked in, including blocks with an empty selection and whether or not `combine` is set. The step's collectives and failure sharing are not part of it. They run in the merge, which the stream calls right after `end_step`, in the same stream order on all processes, and only when `combine` is true. Ruled in CANOE-130 and merged in [#433](https://github.com/chengcli/snapy/pull/433). [Merged step end](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/writer_core.cpp#L469-L482) |
| `close()` | Once for each opened stream, after outstanding work completes and before process-group shutdown. Propagate errors with the stream, step and, for a block write, block ID. Closing a stream must not create a final gridded record. |

Construct the context while the block and its coordinates are available.
The current layout distinguishes a block rank from its owning process and
maps cubed-sphere faces into a 3×2 panel grid. Supplying both face-local
indices and panel placement lets each sink choose its layout. On main,
NetCDF and PNetCDF keep the 3×2 panel mosaic, and the ADIOS2 sink writes the
explicit face axis of CANOE-108
([layouts](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/adios2.cpp#L6-L9)).
For any synchronous device sink, the step thread synchronizes the
producing stream before each put. The sink owns references to the exact
buffers it passes, including cast and packed temporaries, until end-of-step
completion. Borrowed storage must remain stable throughout. Lane 4’s queued path would receive
an owned host snapshot before statistics reset. Whether it consults this
table to prepare that snapshot remains with Cheng.
[Owner mapping][l1-owner] · [Panel map][panel] · [Block finalization][block-finalize] ·
[Lane 4 handoff](#snapshot-and-adios2-handoff)

### Deck keys and precision

The output schema generates the reader, members, Python bindings and stub.
It requires `type`. Existing keys include `variables`, `dt` (default 0),
`combine` (true), `double_precision` (false), `include_ghost_zones`
(false), and the per-axis `x1_slice` and `output_sumx1` families. Slice
ordering, bounds and incompatibility with sums are already checked. The
reader rejects unknown keys with the deck path. Keep that schema as the
entry point for new keys and validate format-specific values at setup.
[Schema and defaults][l1-schema] · [Slice validation][l1-domain] ·
[Reader generation][l1-reader] · [Key errors][l1-errors]

| Proposed spelling in an output entry | Meaning and compatibility question |
| --- | --- |
| `precision: float32` or `float64` | Request the stored field type per stream. Preserve omitted-key behavior. NetCDF uses `double_precision` for fields, time, and cell and face coordinates. PNetCDF refuses double precision and slice lists at setup. I propose accepting equivalent old and new precision settings on NetCDF and rejecting conflicting explicit settings. Cheng decides the alias policy for new formats and whether time and coordinate precisions are format-specific. [NetCDF types][netcdf-layout] · [PNetCDF refusals][l1-pnetcdf] |
| `chunks`, `shards`, `compression` | Reserve these for sinks that implement them. The sink validates rank, extents and allowed codecs. Zarr v3 proposes block shards and zstd. NCZarr merged with fixed chunks and no compression, and it refuses all three keys. No type on main implements them yet ([type table](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/writer_core.cpp#L225-L287)). **Still open:** the shapes, alignment and defaults for Zarr v3. |
| `engine`, `engine_params` | Lane 5 proposes `type: adios2` with BP5, then SST. Pass the parameter map to that sink and diagnose these keys on unrelated formats. |
| `type` | Keep `netcdf`, `pnetcdf`, `budget` and `restart`. Lanes 2, 3 and 5 would register `nczarr`, `zarr` and `adios2` respectively, each with its build check and allowed keys. An unavailable new format should fail at setup with its name and required build option. |

For example, an existing `type: netcdf` entry with `double_precision: true`
would keep its current field, time and coordinate types. Under the proposal,
`precision: float32` in that same entry would be a setup error naming both
keys. Tracking explicit key presence is necessary to distinguish a user
request from the legacy default. Lane 4 proposes a separate block-level
`output_queue_depth`, default zero. Its placement remains open.

Keep the legacy CPU-float64 transform for existing decks. It sums in index
order before narrowing NetCDF fields for storage. For a new sink accepting
host float32, I propose casting once before transfer where the transform
permits it. For synchronous device-direct ADIOS2, pass the tensor at the
requested precision and declare its lifetime through `end_step`.
**Unverified:** bitwise equivalence on CUDA, especially if a reduction moves
across the cast, and the effect on copy time and host memory.
[Transforms][l1-transform] · [NetCDF conversion][netcdf] · [Lane 5 CUDA paths](#adios2-cuda-paths)

### Restart and compatibility gates

`file_number` follows deck position on restore because it names `out<fid>`
files. Cadence follows a different rule. The legacy and precise schedule
keys both use file type, cadence and ordered variables. The reader prefers
a same-slot key match, then an unused matching key, then an unused
same-position slot. With positive `dt`, a saved time later than
`current_time + dt` is clamped to that value. An unmatched new stream
starts on the restored time grid. A scheduled
restart includes the increment for itself and subsequent due writers in
the same pass. Preserve those rules and both generations of keys. Pass the
restored number to the sink and let each format define its append or
overwrite policy. [Schedule loop][schedule] · [Key inputs][keys] ·
[Saved counters][restart-dump] · [Restore algorithm][l1-resume]

| Planned gate | Acceptance criterion |
| --- | --- |
| Legacy decks | Run the same inputs on the pinned base and implementation using matching build options. Compare output names and bytes for NetCDF (both precisions, parts and combined), PNetCDF, budget and restart. Diagnose a mismatch by comparing dimensions, attributes, dtypes, values, budget carry and schedule tensors. Include slices, sums, ghosts and a slice that misses one block. |
| Stream lifecycle | Use a recording sink with two local blocks, two streams and two scheduled writes. Expect one open and close and two begin/end pairs per stream per process. Record the selected block writes and every block arrival. Repeat with a missed slice, a rank with no payload, a sink failure and a final-only call. Require no duplicate publication, hung peer or extra gridded record. |
| Deck and resume | Exercise missing, unsupported, conflicting and omitted keys. Resume with legacy-only and precise keys, then reorder entries and change a cadence. Compare the next file names, next due times and first resumed record against the base. |
| Precision and device | Compare the proposed host and device paths to a reference at each requested precision, including nonfinite fields and reduced fields. Record host bytes and transfer time separately. Capture equivalence stays open pending the lane 5 CUDA gate. |

Existing registrations include the output barrier, axis attributes and
restart schedule cases. A starting selection in a configured build is
`ctest -R 'test_(user_output|budget|output_barrier|netcdf_axis_attrs|restart_)' --output-on-failure`.
The recording-sink and new-key cases are proposed additions. **Unverified:**
runtime compatibility, multi-process call counts, failure recovery and
performance. The evidence here is source inspection.
[Parallel test][parallel-tests] · [Restart and axis tests][l1-tests]

### Implementation estimate and open rulings

My planning estimate is 120–200 net source lines for stream coordination,
context and format adapters, plus 40–70 for schema and key validation,
and 120–200 test lines for the recording sink, deck errors and restart
comparisons. I anticipate no new build dependency. Generated bindings and
stub churn are outside the estimate. These are estimates pending an
implementation diff. Cheng's list carries the lifecycle, key and precision
decisions. Xi's list carries the downstream stacking milestone.

## Lane 2 — NCZarr output

**Author:** Linfeng. The code map is pinned to [6a66fc02eadd131c31862e93c136a943a8b7df8d][source]. The cited files have the same contents on the [merged main revision][base]. Claims I have not tested are marked **(hypothesis)**.

### Scope and dependencies

- **In scope:** a new deck output type `type: nczarr`. It writes the same variables, axes and attributes as `type: netcdf`, but into a Zarr v2 store through netCDF-C's NCZarr layer (`file://<abs path>.zarr#mode=zarr,file`). The build option is `NCZARR`, off by default. A build without it refuses `type: nczarr` at setup and names the format. A non-snapy reader (zarr-python and xarray) opens the output in CI.
- **Not in scope:** Zarr v3 (lane 3), multiscale pyramids (lane 6), the async queue (lane 4), remote or object stores, and compression in the first PR (see lane 2 question 3). Existing decks change only if they add the new output type.
- **Depends on:** lane 1's sink seam and deck keys. Lane 2 stacks on lane 1 and adds a sink behind the seam, without its own dispatch. Library: netCDF-C built with NCZarr (`NC_HAS_NCZARR 1`). I tested 4.8.1 (EL9 rpm) and 4.10.1 (bundled in the netCDF4 1.7.5.1.post1 wheel).
- **Prerequisite bug, which also affects `type: netcdf`:** the NetCDF sink ignores the return codes of `nc_def_dim` and most `nc_def_var` calls ([`src/output/netcdf.cpp:92,95,97,111,120,138`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L92-L138)), and of every `nc_put_var*` in `Values::put` ([`:53-59`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L53-L59)). Under NCZarr 4.8.1 the unlimited `time` dim fails with "Invalid dimension size". The puts then fail with "Variable not found", `nc_close` returns 0, and the result is an empty store with no error. This should be a separate bug issue with a RED/GREEN test that lands before lane 2.

### Design and restart behavior

**Write path.** `NetcdfSink::write` ([`netcdf.cpp:71-230`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L71-L230)) already does create → def → enddef → put → close. NCZarr reuses that sequence unchanged except for:
1. The path ([`netcdf.cpp:76-80`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L76-L80)): `<abs output_dir>/<basename>.block<rank>.<fileid>.<NNNNN>.zarr`, passed as the URL `file://…#mode=zarr,file`. The URL needs an absolute path, so a relative `output_dir` is resolved first **(hypothesis: relative `file://` URLs fail; I only tested absolute paths)**.
2. Define `time` with length 1 for each per-step NCZarr store. This worked on 4.8.1 and 4.10.1 in the reported standalone experiment. Today’s combine path requires an unlimited dimension containing exactly one record.
3. `nc_def_var_chunking(ifile, iv, NC_CHUNKED, chunks)` goes right after the field `nc_def_var` ([`netcdf.cpp:177-179`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L177-L179)), before `nc_enddef` ([`:187`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L187)). A filter call (`nc_def_var_filter`/`nc_def_var_zstandard`) would go in the same place if Cheng allows compression.
4. Every def/put return code is checked (the prerequisite bug above).

**Chunk shape and who writes each chunk** (for Cheng's 256×256 and block-alignment ruling, together with lanes 3 and 6). Field axes on disk are `(time, x1, x3, x2)` ([`netcdf.cpp:170`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L170)). Proposed chunk: `(1, nx1_block, min(256, nx3_block), min(256, nx2_block))`, so each chunk holds one full column stack over a horizontal tile of up to 256×256.
- *Per-block stores:* the rank that owns the block writes every chunk of its own store. netCDF-C splits the single `nc_put_vara` per variable ([`netcdf.cpp:215-227`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L215-L227)) into chunk objects. No chunk is shared between ranks, so block alignment does not matter for correctness. When a block extent is not a multiple of 256, the edge chunks are partial, which Zarr allows. A 256×256×nx1 float32 chunk with nx1=100 is 26 MB uncompressed.
- *Root-combined store:* the root rank writes every chunk serially, as `combine_parts` does today for NetCDF. Alignment matters only for a later direct parallel write into one store, where a chunk must not straddle two blocks. That needs block extents that are multiples of the chunk, or chunk = block. netCDF-C cannot coordinate that across processes **(hypothesis: NCZarr has no parallel/MPI create; not tested)**, so that route belongs to lane 3's native writer.

**Per-block stores vs a root-combined store**

| | Per-block stores (`combine: false`) | Root-combined store |
|---|---|---|
| Pros | No combine code changes. Each rank writes only its own chunks, with no extra I/O pass. Works on 4.8.1. Any chunk shape is legal. | One dataset per step, the same as `type: netcdf` today. Simplest for users. Matches what lanes 3 and 6 produce. |
| Cons | N stores per step, and each is a directory of chunk files (inode pressure). Users must mosaic them; `xr.open_mfdataset(..., combine="by_coords")` should work because block coordinates are disjoint, cubed-sphere panels included **(hypothesis, not tested)**. | Root reads every part and rewrites every chunk serially, so step I/O doubles. Combine needs the rework below. `combine_parts` defines output vars without chunking ([`combine_parts.cpp:99`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_parts.cpp#L99)), so it also needs the chunk call. |

**Recommendation:** the first PR ships per-block stores only, and `type: nczarr` with `combine: true` is refused at setup with a message naming the reason. A root-combined NCZarr store follows only if Cheng requests it after the lane 3/6 ruling. A single shared store is better done by lane 3's native writer than by a serial root rewrite.

**What combine would need for store URLs** ([`combine_netcdf.cpp:33-67`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_netcdf.cpp#L33-L67), [`combine_parts.cpp:50-170`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_parts.cpp#L50-L170), [`writer_core.cpp:357-372`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L357-L372)):
- For fixed-length `time`, `nc_inq` returns no unlimited dimension. [`combine_parts.cpp:117`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_parts.cpp#L117) returns `NC_EINVAL` in that case. A combined implementation would need to recognize the fixed one-record time axis explicitly.
- The glob suffix `.nc` ([`combine_netcdf.cpp:42`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_netcdf.cpp#L42)) and the output name ([`:53`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_netcdf.cpp#L53)) become type-dependent (`.zarr`). `glob()` matches directories, so the glob itself works.
- `remove(outfile)` ([`:56`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_netcdf.cpp#L56)) is `rmdir` on a directory and fails silently on a non-empty store. `combine_parts` then sees `stat(outfile)==0` ([`combine_parts.cpp:54`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_parts.cpp#L54)), returns `NC_EEXIST`, and combine throws. This needs `std::filesystem::remove_all`.
- `std::rename` of a single part ([`:58`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_netcdf.cpp#L58)) works for directories when the target is absent.
- `nc_create`/`nc_open` ([`combine_parts.cpp:57,66`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_parts.cpp#L57-L66)) need the `file://…#mode=zarr,file` URL, not the bare path. The `filename` global attribute ([`:109-111`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_parts.cpp#L109-L111)) would then hold the URL.
- `unlink(part)` ([`combine_parts.cpp:167`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_parts.cpp#L167)) fails on a directory (EISDIR) and the error is ignored, so part stores would be left behind. This needs `remove_all`.
- `nc_set_fill(NC_NOFILL)` ([`:58`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_parts.cpp#L58)) under NCZarr is untested **(hypothesis: harmless)**.

**Restart behavior.** Restart files are separate ([`restart.cpp:118-140`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/restart.cpp#L118-L140), `kintera::save_tensors` → `.part`/`.restart`) and untouched. A restart carries each output's `file_number` and `next_time`, so a resumed run writes the next store number. If a crash left a store with the same number, the rewrite replaces it: I checked that `nc_create` in zarr mode clobbers the whole store directory, and a stale extra subdirectory was removed, on both 4.8.1 and 4.10.1. A crash in the middle of a write leaves a partial store. NetCDF has the same risk with a partial `.nc`, and lane 2 does not change that. [`output_type.cpp:15,27`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/output_type.cpp#L15-L27) hashes `file_type` into the output key, so `nczarr` and `netcdf` outputs with the same `dt` do not collide.

**Build option and minimum netCDF-C version.**
- `option(NCZARR "Build NCZarr output" OFF)` next to [`CMakeLists.txt:11`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/CMakeLists.txt#L11). It requires `NETCDF=ON` and adds a block in `cmake/parameters.cmake` after [`:20-25`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/cmake/parameters.cmake#L20-L25).
- Detection has two parts. (a) Read `netcdf_meta.h` next to `NETCDF_INCLUDES` and require `NC_HAS_NCZARR 1` and version ≥ 4.8.1. (b) A `try_run` probe that creates a `#mode=zarr,file` store with a chunked float var, writes it, closes it and checks every return code. Both are needed because 4.8.1's `nc-config` has no plugin/filter lines, and `--has-nczarr` alone does not show which features work. If the probe fails with `NCZARR=ON`, configure stops with `FATAL_ERROR` and names the found version.
- **Minimum: netCDF-C 4.8.1**, the oldest I tested. With a fixed-length time and no compression it is enough. Compression would raise the floor to a version that accepts NCZarr filters: 4.8.1 refuses `nc_def_var_deflate` and `nc_def_var_filter` (zstd) with "Attempting netcdf-4 operation on netcdf-3 file", and 4.10.1 accepts both. The exact first version in between is not checked **(hypothesis: 4.9.x)**.
- Wheels: the manylinux image installs `netcdf-devel` via yum ([`release.yml:157`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/.github/workflows/release.yml#L157)). Its version and NCZarr support are unchecked **(hypothesis: too old for NCZarr)**, which is one more reason for off by default.

### Evidence and gate tests

**Measured so far** (local box; Python 3.11.13, numpy 2.4.6; data `rho[t,6,8] = 1/(i+3)` as float32, chunks `(1,3,4)`; reference = the same array written as plain NetCDF-4 by netCDF-C 4.8.1 (C) and 4.10.1 (netCDF4-python), and the two references are bit-identical):

| Store (writer) | Write | zarr 2.18.7 | zarr 3.1.6 | xarray 2026.9.0 (engine zarr, zarr 3) |
|---|---|---|---|---|
| fixed time, no compressor (C, 4.8.1) | ok | bitwise ✓ | bitwise ✓ | bitwise ✓, dims `(time,x3,x2)`, chunks `(1,3,4)` |
| same, `mode=nczarr` (C, 4.8.1) | ok | — | bitwise ✓ | bitwise ✓ |
| unlimited time (C, 4.8.1) | `nc_def_dim` → Invalid dimension size, `nc_close` → 0 | store empty (KeyError) | empty | no variables |
| deflate / zstd requested (C, 4.8.1) | filter call refused; data written uncompressed | bitwise ✓, compressor null | ✓ | ✓ |
| fixed time (py, 4.10.1) | ok | ✓ | ✓ | ✓ |
| unlimited time, 2 steps (py, 4.10.1) | ok | ✓ shape (2,6,8) | ✓ | ✓ time `[2.5, 5.0]` |
| zstd level 3 (py, 4.10.1) | ok | ✓ `{'id':'zstd','level':3}` | ✓ | ✓ |
| zstd + shuffle requested (py, 4.10.1) | ok, shuffle silently dropped | ✓ | ✓ | ✓ |
| zlib level 3, shuffle off (py, 4.10.1) | ok | ✓ | ✓ | ✓ |
| **zlib + shuffle** (netCDF4-python's default for zlib, 4.10.1) | ok | **✗ values scrambled** | **✗** | **✗** |
| blosc_lz4, 2×256×256, chunks 128² (py, 4.10.1) | ok | ✓ | ✓ | ✓ |
| blosc_lz4 on a 48-byte chunk (py, 4.10.1) | fails: "Buffer is uncompressible", filter error | — | — | — |

The zlib+shuffle store carries `"filters": [{"id": "shuffle", "elementsize": 0}]`. netCDF-C reads it back correctly, but numcodecs reads elementsize 0 as a no-op, so third-party readers get byte-shuffled floats. Any future compression must keep shuffle off, or the CI reader test must cover it. xarray 2026.9.0 needs zarr ≥ 3 (`open_group(zarr_format=…)` fails on zarr 2.18.7), so the CI reader pins `zarr>=3`.

**Gate tests for the PR:**
1. *RED/GREEN for the prerequisite bug* (C++ gtest, separate issue): a forced `nc_def_dim` failure must throw. On main it is silent (RED).
2. *Setup refusal:* with `NCZARR=OFF`, a deck with `type: nczarr` throws at setup and the message names `nczarr` and `NCZARR=ON` (pattern of [`meshblock.cpp:171-176`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock.cpp#L171-L176)). It must not warn-and-skip like `NoNetcdfSink` ([`netcdf.cpp:247-258`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L247-L258)).
3. *Combine refusal:* `type: nczarr` with `combine: true` is refused at setup pending Cheng’s decision on per-block versus root-combined stores (lane 2 question 1).
4. *Non-snapy reader in CI:* a Python ctest runs a small 2-block deck with both `type: netcdf` and `type: nczarr` at float32. It opens every block store with zarr-python ≥ 3 and `xarray.open_dataset(engine="zarr")` (no netCDF-C involved) and checks dims, `_ARRAY_DIMENSIONS`, units/long_name attrs, chunk shape, and values bit for bit against the NetCDF files read with netCDF4. One CI job (ubuntu) builds with `-DNCZARR=ON` and adds `zarr>=3 xarray` to the pip line at [`ci.yml:67`](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/.github/workflows/ci.yml#L67). Whether the apt `libnetcdf-dev` on `ubuntu-latest` has NCZarr is unchecked **(hypothesis: yes, 4.9.x)**. If it does not, the job uses the netCDF4 wheel's libnetcdf or builds netCDF-C.
5. *Restart:* a restart run rewrites store number N over a pre-existing store and the reader sees only the new variables.
6. CUDA: `GriddedWriter` copies fields to host float64 before dispatch. For float32 output the NetCDF sink narrows them at write time. Under lane 1 the NCZarr sink would declare its host path. Compare the CUDA build’s NCZarr read-back bit for bit against its NetCDF float32 output. [Writer][writer] · [Host copy][host-copy] · [NetCDF conversion][netcdf]

### Estimated net source and test lines (CANOE-94 counting)

I am assuming CANOE-94 counts net added minus removed lines in `src/` + `cmake/` (source) and `tests/` (test), with docs and CI YAML excluded. Please correct me if that is wrong.

| Piece | Source | Tests |
|---|---|---|
| Prerequisite bug fix (checked defs/puts), separate PR | ~25 | ~40 |
| `NCZARR` option, header check, `try_run` probe, configure define | ~45 | — |
| Sink: URL path, fixed time, chunking, deck chunk key on lane 1's seam | ~55 | — |
| Setup refusals (unbuilt format, combine) | ~15 | ~35 |
| Reader ctest + registration, restart rewrite test | — | ~120 |
| **Lane 2 total (excl. bug fix)** | **~115 (range 100-160)** | **~155 (range 130-200)** |
| Optional later: root-combined NCZarr | +~80 | +~60 |

CI YAML: about 6 lines. These are estimates, not measurements.

### Lane 2 questions 1–4 for Cheng (design) and 5 for Xi (ordering)

1. **Per-block or combined:** do you accept per-block stores only in the first PR, with `combine: true` refused for `nczarr`, and a single store left to lane 3? Or is a root-combined NCZarr store required?
2. **Chunk shape (joint with lanes 3 and 6):** `(1, nx1_block, min(256,nx3_block), min(256,nx2_block))` with the owning rank writing all chunks of its store. Or chunk = block? Is block alignment required in lane 2 even though per-block stores make it moot?
3. **Compression:** out of lane 2's first PR (my proposal), or in? If in, the floor rises above 4.8.1, zlib+shuffle must be forbidden, and the probe must test the filter.
4. **Version floor and CI:** is netCDF-C 4.8.1 acceptable as the minimum, and which CI job builds `NCZARR=ON`?
5. **Prerequisite bug:** may I open the unchecked-return-code fix for `type: netcdf` as its own issue and PR ahead of lane 2, per the issue-first rule?

## Lane 3 — Native Zarr v3

### Scope and dependencies

**Author:** Jiheng. **ETA:** pending. Proposed `type: zarr` writes one v3 store
per stream with float32 fields, zstd and sharding by default, with float64
as an option. Lane 1 supplies the stream lifecycle, offsets, step counter
and key validation. Lane 3 carries the direct host-float32 path:
`Frame::to_host()` stops casting to float64 for a sink that does not want it,
with a test on the float32 sink. Jiheng identified how the
existing sink and combine hook could support the core mechanism. Xi's
ordering still puts the lane 1 seam first. Proposed `ZARR=OFF` by default.
Current PNetCDF defaults to on for Linux and off for Apple. [Sink][sink] ·
[Writer][writer] · [Build options][build-options]

### Design and restart

Use `<output_dir>/<basename>.<file_id>.zarr/` with arrays per field and
coordinate, `dimension_names`, axis, units and long name metadata, and NaN
fill for unwritten data. Use `[time, x1, x3, x2]` for slabs and
`[time, x1, face, x3, x2]` for the cubed sphere, leaving panel coordinates
unshifted and representing lon and lat as `[face, x3, x2]`.
[CANOE-108][q2] Write
float64 time, comparing its float32 cast against the default NetCDF time.
For fields missing an axis, use the blocks at index zero along that axis.
Static coordinates use the matching edge blocks. [Panel map][panel] ·
[Range and axes][axes] · [NetCDF dimensions and metadata][netcdf-layout]

Use one block-interior shard per time and face, with the proposed inner chunk
in the chunk shape and writer ownership inputs. `shards: block` is the default.
Smaller shards and overridden `chunks` must divide the block.
Keep one writer for each chunk by assigning
each whole shard to one block owner, with no root gather. Proposal for v1 is
to refuse unsupported keys
by name, including oversized shards, ghosts, other codecs, and the ADIOS2
`engine` option. A slice or sum along an axis split over blocks is refused by
name at setup, and accepted along an unsplit axis. [CANOE-129](https://fridica.atlassian.net/browse/CANOE-129)
**Proposed:** the `zarr` type row lists float32 and float64. Of the float32
fields, only those being summed are widened to float64, so that accepted sums
match NetCDF, and the sink narrows once at the end. `precision: float64` data
is never narrowed. Integer, bool and half-precision fields are still cast to
float64. `to_host()` without an argument behaves as it does today: it copies
every field to the host and casts it to float64. With or without the cast,
`to_host` always copies, so a field that keeps its dtype never shares memory
with the model. [Host copy on main](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/writer_core.cpp#L71-L78)
A face-grid field is written when its face axis lies in one block, with nc+1
points along that axis in the shard, and refused by name when the axis is
split. Horizontal face-grid fields on the cubed sphere stay refused.
[CANOE-128](https://fridica.atlassian.net/browse/CANOE-128) Proposed `compression` values
are `zstd` (the library default level), `zstd:<level>`, and `none`.
Decide whether to alias `double_precision` to `precision: float64`. **Proposed:**
publish in the combine call right after `end_step`, and refuse
`combine: false` by name at setup. The refusal tests the value of `combine`,
so options built in code are caught, and the sink repeats the check at every
step in case options change after setup. It cannot leave this to the merge,
because the stream skips the merge when `combine` is false. The merge uses
`run_on_root`, not `combine_on_root`. `combine_on_root` waits for
`blocks_per_process` calls, but the stream calls the merge once per step on
each process, so with more than one block per process it would never complete.
[Merge call](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/writer_core.cpp#L472-L482) ·
[Call count](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/writer_core.cpp#L668-L726)
Also refuse by name a deck that lists a
restart output before a `zarr` output or a lane 6 multiscale output. In that
order the restart file counts the step before the store publishes it, so a
crash in between leaves the store one step behind.

Each block writes its shards by temporary file and rename. After the final
block of each process checks in, the ranks rendezvous and the root writes
the time chunk, atomically replaces each array's metadata and publishes
`time/zarr.json` last. **Proposed:** a failure on any rank is shared before
the root publishes, as proposed below. A failure of the root's own work
propagates through the existing status reduction. A reader using `len(time)` as its committed length can
slice arrays to that extent. A plain xarray open during successive renames
can encounter inconsistent lengths. A single consolidated metadata update
is an alternative pending a ruling and has v3 compatibility limits.
[Root rendezvous][root-combine] · [Zarr v3 metadata][zarr-spec]

A fresh run recreates the stream. After resume at restored `file_number=n`,
the root requires a time array with at least `n` steps and
`time[n-1] ≤` the resumed write time. **Proposed:** it truncates the store to
`n` steps, shrinking `time` first, and only then replaces retried shards
whole, the first step's through the staging step below. A store behind
the restart counter would raise an error naming the stream and counts.
The time check cannot catch every reorder of outputs because the counter
is restored by position. **Proposed:** adding a `zarr` output before the
restart output in a resumed run stays an error when the counter it takes over
is ahead of its store. The message names the position-based output counter as
a possible cause. [Restart dump][restart-dump] ·
[Counter restore][restart-restore]

**Proposed failure sharing.** The sink catches a write error on any rank and
keeps it until the combine call, which starts with an allreduce of a failure
flag. If any rank failed, every rank throws and the root publishes nothing
for that step. Publishing a step waits for that step's own writes on every
rank and uses that step's own time, also when lane 4's queue is on.

**Proposed first step.** On a stream's first step in a run, each rank writes
its shards to a staging directory beside the store, on the same filesystem.
In the combine call the root then:

1. prepares the store. A fresh run renames any old store to an unused sibling
   name on the same filesystem, logs that path, and creates the new store with
   time length zero. It never deletes a store in place. A restart checks the
   names, shapes, shards, dtypes and codecs against the deck, then shrinks
   `time` first and the field arrays second;
2. moves in exactly the shards it expects, and fails if one is missing;
3. publishes the step, growing the field arrays first and `time` last;
4. on a fresh run, removes the renamed copy.

The root removes the renamed copy only after the first step is published. If
the run fails before that, the copy stays and the error names its path. The
path is also logged at the rename, since a killed run raises no error. This
order is open to objections until noon EST on 2026-12-31.

Steps 2 and 3 are the same for fresh runs and restarts. Create or truncate,
move, and publish are separate helpers that accept several levels, so that
lane 6 can reuse them. Lane 3 passes one level.

A failed restart check leaves the old store untouched. Later steps write
straight into the store.
A store shorter than the restart file expects remains an error. None of this
is built or tested in SNAPy.

**Proposed all-fill rule, open to objections until noon EST on 2026-12-31 and
subject to anything CANOE-127 says.** SNAPy always writes full shards and also
stores all-fill inner chunks, so that NaN bits are kept. The port must change
the prototype encoder, which skips all-fill chunks today.

No old shard may become visible again after a resume. Shrinking the metadata
leaves old shards on disk, so each retried shard is replaced whole before
`time` grows over it. This works because a field shard holds exactly one step;
a `shards` or `chunks` override that spans several steps is refused by name.
A `time` chunk can hold several steps. For each step the root replaces that
chunk whole, with the committed times, the new time, and fill after it.

### Evidence and gates

**Reported Python model.** Jiheng modelled two float32 variables, six
8×8 panels, 24 blocks, six processes and four blocks per process. The model
used zarr-python 3.1.6, xarray 2026.9.0, shards `[1,6,1,4,4]`, inner chunks
`[1,6,1,2,2]` and zstd level 3. The author reported the following results
from a 456-line prototype script. Its invocation was not supplied.

| Check | Reported result |
| --- | --- |
| Shard ownership and encoding | 48 distinct keys per step, and 288/288 shard files identical to zarr-python with Morton-ordered inner chunks. C-order gave 0/288 byte-identical files with the same decoded values. Float32 values matched a NetCDF-4 `f4` write bit for bit by comparing unsigned 32-bit views. |
| Concurrent reader, 300 steps | Zero incomplete newest steps in 41 and 38 opens. The publish-before-write control exposed incomplete steps in 25/61 and 17/36 opens. |
| Crash and resume | Failed after writing step 9 without publishing it. Nine steps were visible with 48 orphan shards. Resuming from counter 7 produced 12 strictly increasing times from 0 to 5.5, with values matching each attempt's expected steps. |
| Size and xarray | The small `rho` chunks occupied 140,544 bytes versus 110,592 raw, despite zstd. xarray opened the plain and consolidated stores with sizes `{time:12, x1:6, face:6, x3:8, x2:8}`, float32 and attributes. |

The model did not measure SNAPy write cost, native distributed I/O or NFS and
Lustre visibility. Proposed gates cover CPU and CUDA NetCDF bitwise read-back,
xarray metadata, shard ownership in slab and cubed-sphere layouts with
multi-block processes, deterministic publication ordering with an injected
pause, restart with a store ahead of or behind the saved counter, and
existing output and schedule compatibility. Proposed distributed runs use
`torchrun` with 2 and 4 processes (including two blocks per process) and 6 and 3
for the six-panel runs. The proposed CI row enables `ZARR` and adds xarray and
pinned versions of zarr-python, numcodecs and libzstd. Only that row pins
them and requires byte identity with zarr-python. Elsewhere the test compares
the bytes outside the zstd payloads and the decoded frames.
[CANOE-127](https://fridica.atlassian.net/browse/CANOE-127) **Proposed,
open to objections until noon EST on 2026-12-31 and subject to anything
CANOE-127 says:** the CI reference uses zarr-python 3.1.6, the prototype's
version, and sets `zarr.config.set({"array.write_empty_chunks": True})`
globally. The setting is not recorded in `zarr.json`, and in 3.1.6
`open_array(config=...)` on an existing array silently ignores it. Zoey
measured zarr-python 3.1.6 and 3.5.0. By default an all-fill shard gets no
file, all-fill inner chunks are marked missing, and a chunk of NaNs with other
bits reads back as the fill NaN. With the setting on, everything is stored and
the bits are kept. Byte identity with SNAPy's own shards is untested.
**Proposed cast test:** a
signaling NaN in an unsummed float32 field reaches the sink with its bits
unchanged, which shows that the field skipped the float64 cast. Keep signaling
NaNs out of the NetCDF comparison, because the cast on that path changes
their bits.
**Proposed:** measure write cost before review. Lane 3's limits are not set
yet. [CANOE-109][q3] · [CANOE-124](https://fridica.atlassian.net/browse/CANOE-124)
[Parallel test registration][parallel-tests]

### Line estimate

Jiheng estimates 380–460 net sink and build lines for the proposed
in-house v3 writer (about 250 common), and 350–500 test lines. The
alternatives were estimated at 360–440 (zarrs FFI), 390–480 (TensorStore)
and 330–410 (libzarr), including build changes. The in-house option keeps
the library dependency to libzstd and uses an explicit shard encoder and
rename protocol. The FFI estimate assumes per-step handle recreation
without a resize API. TensorStore would require a C++20 boundary and has
untested reopen cost. The libzarr filesystem adapter would need an atomic
store wrapper. [FFI header][zarrs-header] · [TensorStore requirements][tensorstore] ·
[libzarr adapter][libzarr]

At the pinned source map revision, Jiheng reported baseline counts of 225
for `netcdf.cpp`, 178 for `pnetcdf.cpp` and 58 for `combine_netcdf.cpp`.
The draft used `grep -v '^\s*$' | grep -v '^\s*//' | wc -l` on each file.
The proposal counts net non-blank, non-comment lines under source and CMake
with tests and docs separate. The reported baseline command omits blank and
line-comment-only rows. [NetCDF][netcdf] · [PNetCDF][pnetcdf] · [Combine][combine]

### Questions

Q1 and Q2 are ruled: a small in-house writer using libzstd
([CANOE-107][q1]), and an explicit face axis on the cubed sphere
([CANOE-108][q2]). Resolve Q6 and the default inner chunk with lane 6. Decide on the
committed-length reader rule or consolidated metadata, float64 time,
truncation errors and reordered schedules, and precision-key
compatibility. Verification of yaml-cpp
parsing the emitted JSON and filesystem visibility on NFS and Lustre is
pending.

## Lane 4 — Asynchronous output queue

### Scope and dependencies

**Author:** Xinyue. **ETA:** pending. Queue rank-local NetCDF and NCZarr
writes and native Zarr shards. ADIOS2 can use the proposed host path when
its write and `EndStep` are rank-local. Restart, budget and PNetCDF stay
synchronous in the first PR, as ruled in [CANOE-110][q4]. Lane 6's
multiscale sink is synchronous in its own first PR, as ruled in
[CANOE-115][chunk-ruling]. **Proposed:** the step thread also computes
lane 6's device pyramid, and sinks that require device tensors run
synchronously in the first version. The lane needs lane 1's
block-free context, lifecycle, dtype and device declaration, and a split
between rank-local I/O and collectives. The queue is off at depth zero.
`make_outputs` currently writes synchronously before resetting stats and
advancing counters. [Step loop][schedule] · [Writer][writer] ·
[PNetCDF][pnetcdf] · [Budget reduction][budget]

### Design and restart

Use one bounded FIFO and one I/O worker per process across all local
blocks and streams. The block-level option `output_queue_depth` defaults
to zero, as ruled (part 1, ruling 3). Main reads it, but no queue uses it
yet. Depth two is the depth of the write-cost limit. The step thread blocks when
full and tracks the count and duration of blocked pushes. Each item owns
a host snapshot in reusable pinned buffers, an immutable write context,
an options snapshot, the time and the pre-increment `file_number`. Build
grid metadata once per stream if fixed. The step thread runs callbacks,
captures the state before stats reset or subsequent graph replay, casts
to the sink dtype and completes the copy on its current stream. The
worker touches neither CUDA nor live block data. The phase separation is
needed because output fields can be live views and single-block capture
uses global mode. Thread safety of metadata reads and stability of the
grid are hypotheses to confirm. [Live views][views] · [Reset stats][reset] ·
[Graph capture mode][capture] · [Coordinate setup][coordinates]

#### Snapshot and ADIOS2 handoff

Sihe and Xinyue propose using the pinned host snapshot with the ADIOS2
queue enabled. The step thread casts to float32 on the GPU unless
`precision: float64` was requested, completes the copy to pinned host
memory before enqueueing, and gives the worker that snapshot. Worker
`Put` and `EndStep` use host memory. With the queue off, device-direct
`Put` runs on the step thread in a CUDA-enabled ADIOS2 build. See the
[lane 5 CUDA paths](#adios2-cuda-paths). The queue reads the lane 1
per-sink dtype/device table to prepare its snapshot, as ruled (part 1,
ruling 2). See the kickoff exchange (`1796800824.501599` and
`1796800898.848159`). [CANOE-104 comment 10336][queue-agreement]

#### Collective ordering and drains

As ruled in CANOE-110, the worker makes no inter-rank call and only
rank-local I/O runs on the queue. The step thread runs all inter-rank
collectives, including Gloo, UCX, pinc and any MPI. Following local writes, it runs the deferred
NetCDF rendezvous at the next push or drain. The root worker merges the parts
and the step thread shares failures across ranks. The merge can appear one
output interval later than today or at a drain. Native Zarr uses rank-local
shard writes and root metadata publication after a step-thread rendezvous.
The step thread exchanges lane 6's weighted tiles before the owning
process writes, and the multiscale sink is synchronous in its first PR
(CANOE-115). No tile enters the queue. The ruling does not say whether
the process group carries host or device tensors. A worker that calls
collectives is reopened only if the timing against the Q3 number shows it
is needed. It would need a dedicated worker communicator with matching
collective ordering, cancellation and failure propagation, and
`MPI_THREAD_MULTIPLE` where real MPI is used. [Process group][process-group] ·
[Root rendezvous][root-combine] · [Current merge][combine]

Drain before a restart dump, at the end of a pass that dumped a restart,
at finalize before process-group shutdown, and at explicit `flush_outputs()`.
The step thread retains the existing counter and schedule-key semantics.
A worker failure stops later writes and is surfaced at the next push or
drain with rank, stream, path, number and time. Share failures in the
step-thread rendezvous so all ranks can exit. On a step-loop exception, stop
accepting pushes, drain accepted rank-local writes and join the worker before
rethrowing the original error. Record any worker failure. A failed sink
reports unfinished items. Never start a collective from a destructor during
unwinding. Coordinate failure on the common step-thread error path. [Restart dump][restart-dump] ·
[Schedule keys][keys] · [Block finalize][block-finalize] ·
[Mesh finalize][mesh-finalize]

### Evidence and gates

**Reported copy timings.** Xinyue reports medians of 10 runs on a
Quadro RTX 4000 with torch 2.10.0+cu128 for a 270 MB float64 tensor.

| Copy | Median |
| --- | ---: |
| Pageable CPU float64 copy | 38.0 ms |
| Pinned CPU float64 copy | 20.6 ms |
| Device float32 cast then pinned CPU copy | 11.4 ms |
| Device clone | 1.5 ms |

The 1024×4096 Straka workload scales both axes of the 64×256 deck by 16.
The payload assumes three ghosts on each side and eight fields: density,
pressure, three velocities, callback outputs `temp` and `theta`, and one
tracer. The writer copies whole fields before packing. [Grid][straka-grid] ·
[Callback][straka-callback] · [Outputs][straka-deck]

For this scaled workload, the draft calculates
`8 × 1030 × 4102 × 8 = 270,403,840` bytes (about 258 MiB) per float64 item
or about 129 MiB per float32 item. The calculated float64 payload is about
774 MiB at depth two with one item in flight. The source deck and the
copy test describe a payload envelope and microbenchmark. End-to-end
timings, memory at run time, the device clone hand-off and CI library
behavior still need validation. Xinyue also reports equal SHA-256 for two
identical-content NETCDF4 files written two seconds apart using
python-netCDF4 1.7.5, netCDF-C 4.10.1 and HDF5 2.2.0. The copy bench
invocation and hash command were absent from the draft. [Straka deck][straka-deck]

**Planned gates.** After the final drain, compare the file lists at depth
zero and two, then use `cmp` on output payloads or on shard bytes and
metadata. If CI's NetCDF library
varies in encoding, compare dimensions, attributes and values bitwise.
Exercise two ranks and multi-block runs, restart and flush semantics,
finalize cleanup, and rank-wide failure with a 60 s timeout. For a depth-one
queue with 20 pushes and a 50 ms mock sink, require all 20 contiguous
outputs and at least one blocked push. Run CUDA graph and eager comparisons
with one and several blocks, FP32 and FP64, and a dt change that forces
recapture. Capture equivalence with the CUDA-free worker remains a
hypothesis pending the [lane 5 equal-values gate](#adios2-cuda-equal-values-gate)
covering both ADIOS2 paths. For Q3, time the scaled Straka deck on GPU
with output disabled and with synchronous and queued writes, both every
step and at deck cadence. At depth two, the step thread's cost per output,
snapshot plus any blocked push, is at most half of the float32 NetCDF
write, and no push blocks at the deck's cadence ([CANOE-109][q3]). Replace the deck’s synchronous PNetCDF entry
with NetCDF, then native Zarr when lane 3 is available. Report per-step
cost with and without the queue separately for both formats. Record medians
over 50 steps after 10 warm-up steps with `torch.cuda.synchronize()` around
timing, plus snapshot and blocked-push times. The draft proposes a one-GPU
and a two-rank run. [Output barrier test][barrier-test] ·
[Capture test][capture-test]

### Line estimate

About 300–415 source lines and 300–400 test lines. The estimate uses added
minus removed from `git diff --numstat <lane1-head>...HEAD` by directory
and excludes generated option includes from the source count. A worker
communicator could add about 100–150 source lines. Final counts depend on
how much write context and dtype work lands in lane 1.

### Questions

Q3, Q4, the per-sink dtype and device table, the block-level queue
option, and where the merge and the status exchange run are ruled.
Resolve the seam and lifetime of the block-free context. Confirm when Zarr
metadata publication and BP5 `EndStep` are collective, and what output
visibility drivers can rely on between drains. The
[lane 5 CUDA paths](#adios2-cuda-paths) give the proposed answer for
GPU-backed ADIOS2 output. Queue access to the lane 1 device table is
ruled (part 1, ruling 2). [CANOE-104 comment 10336][queue-agreement]

## Lane 5 — ADIOS2

**Author:** Sihe. **ETA:** pending. The BP5 and SST proposals come from
Sihe’s two kickoff posts and the recovered standalone lane 5 section.

### Scope and dependencies

Use one `Adios2Sink` behind the lane 1 output seam. PR 1 adds the BP5 file
engine. PR 2 adds the SST streaming engine to the same sink. A deck selects
`type: adios2` and `engine: BP5` or `engine: SST`. BP5 is the proposed default,
and `engine_params` holds engine-specific parameters.
[CANOE-105 BP5][bp5-epic] · [CANOE-113 SST][sst-epic]

Lane 5 depends on the lane 1 sink lifecycle, per-sink dtype/device table,
and `precision` and `engine` deck keys. The proposed lifecycle is one open
per output stream, `begin_step(time)`, one deferred `Put` per field for
each block's selection, `end_step`, and `close` at finalization.

Require ADIOS2 2.10 or later. Add an `ADIOS2` build option, off by default, using the optional-output pattern from PNETCDF with `find_package(ADIOS2)` and `-DADIOS2OUTPUT`. A build without ADIOS2 would reject `type: adios2` at setup and name the unavailable format. Sihe reported that ADIOS2 was absent in the development environment and identified the serial PyPI `adios2` 2.13 wheel for readers and prototyping. The planned C++ sink CI job would build against ADIOS2 built from source with SNAPy’s `ADIOS2=ON`.

### Design and restart

#### ADIOS2 CUDA paths

Sihe and Xinyue's proposal uses the [lane 4 snapshot](#snapshot-and-adios2-handoff)
for a queued, rank-local ADIOS2 write. The step thread casts on the GPU to
float32 unless the stream requests `precision: float64`, then copies into
pinned host memory before enqueueing. The worker passes host memory to
`Put`. With the queue disabled
and CUDA-enabled ADIOS2, the step thread synchronizes the producing CUDA
stream before each device-direct `Put`. It sets the variable’s memory space
to `adios2::MemorySpace::GPU` and retains the exact device buffers passed
to `Put`, including cast and packed temporaries, until `EndStep` returns
on the step thread. ADIOS2 2.10.0 exposes `SetMemorySpace` and the
`ADIOS2_USE_CUDA` build option. [C++ variable][a2-variable] ·
[GPU memory space][a2-memory] · [CUDA build option][a2-cuda]
The stream's requested precision applies to both paths. Whether the queue
reads the lane 1 per-sink dtype/device table is still open with Cheng.
[CANOE-104 comment 10336][queue-agreement]

#### PR 1 — BP5 file output

Follow the shared layout from lanes 2 and 3. Each field has one variable with logical global shape `[x1, x3, x2]` and block `Start` and `Count` derived from `output_block_location`. On the cubed sphere every global field array carries a face axis, `[x1, face, x3, x2]`, with lon and lat as `[face, x3, x2]` arrays: lane 3’s layout verbatim, as ruled in [CANOE-108][q2] and as merged in #441 (`d089d4bf3e83ec129d8600e50e33f3f78205972b`). The 3×2 panel fold of `output_block_location` stays in the netcdf and pnetcdf files only; the sink undoes it so a block’s x2/x3 offsets are panel-local (`src/output/adios2.cpp:465-470` at `5c9370f02d5034fec7521b1c0c0f11aec6ca56de`). Plane fields, face-centred and cell-centred columns, and scalars (kinds `p`, `f`, `z`, `s`, assigned from the field grid by `Frame::kind`) use the corresponding lower-rank variables; slices and sums are applied before the sink and change only the extents. Face-grid kinds `1`/`2`/`3` keep the cell axes on the other two dimensions and take a face axis of `nc_d*nb_d + 1` points along d, each block writing `nc_d + 1` values at `start = nc_d*loc_d`, so neighbouring blocks overlap on their one shared face with identical values (the same layout the netcdf combine uses, `field_dims` writer_core.cpp:264-271); on the cubed sphere, x1 face grids carry the face axis like cell fields, and x2 and x3 face grids are refused by name (`src/output/adios2.cpp:500-508` at `5c9370f02d5034fec7521b1c0c0f11aec6ca56de`).

**Source limits.** `field_dims` selects the axes. `Frame::transform` can also change values when summing. For an unsliced horizontal axis, the current NetCDF fold uses one extra face point over the whole mosaic axis, sharing the boundary index between panels. Concatenating complete panel axes would retain an extra endpoint for each panel. The combine routine copies into overlapping positions without checking equality. Identical shared-face values and BP5 overlapping selections are **unverified**. [Field kinds and packing][frame-kinds] · [Dimensions](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L265-L271) · [Transform][l1-transform] · [Panel fold][panel] · [NetCDF decomposition][netcdf-layout] · [Combine placement](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_parts.cpp#L139-L149)

Write x1, x2, x3 and face coordinates as global arrays once at step 0, store `time` as a per-step global scalar, and carry the axis and units text from `axis_text` as attributes. The proposal would reject `include_ghost_zones` to avoid overlapping writes. Ghost-zone handling is pending confirmation.

**Q7 — BP5 writer ownership is pending.** BP5 writes one `.bp` dataset per communicator. Sihe cites Jiheng’s finding that SNAPy ranks communicate through the Torch process group. An MPI-initialized SNAPy run for this design is unconfirmed. Sihe proposes shipping serial BP5 first, with each rank writing `<stream>.r<rank>.bp` and recording `start`, `count`, and `global_shape` attributes. An `index.json` would list the rank streams so the reader could assemble the logical global array directly from the stored selections, without a separate combine step. The serial per-rank form departs from the kickoff contract of one `.bp` per output stream. Only the shared MPI form meets the multi-block-under-MPI gate. Cheng must rule on Q7 before the serial form could qualify as READY. The contract calls for one BP5 dataset per stream with every rank writing at its global offset. That requires an MPI-enabled ADIOS2 build, an MPI-initialized run, and a communicator whose ranks are mapped to SNAPy’s process-group world ranks. The ruling would decide whether the MPI form belongs in a CI-only job or a follow-up if the serial form ships first.

`begin_step` calls `BeginStep`. For deferred `Put`, the sink retains references to the exact submitted buffers until `EndStep` returns. The unverified BP5 visibility assumption is that the step index is published last, so readers see complete steps. Confirm how readers detect a common complete step across the rank datasets. `close` calls `Close` to flush the index. The sink would rethrow ADIOS2 exceptions as `std::runtime_error` with the rank, stream, and step.

**BP5 restart proposal.**

On BP5 restart the sink opens the dataset in `Mode::Append` with `AppendAfterSteps` set to the number of stored steps whose `time` is at or below the restart time (the restart counter), so steps written beyond the restart point before the crash are overwritten rather than kept; readers see one record per `time`. Keep the writer schedule (`file_number` and `next_time`) and the existing restart schedule keys; `adios2` is an additional `file_type`. SST always starts fresh.

**Unverified in SNAPy:** the count selected by `time` need not equal the restored `file_number`. SNAPy restores the counter by deck position and matches `next_time` by schedule key with a positional fallback. BP5 accepts a retained step count and clamps a count beyond the stored extent. The proposed sink would check the retained prefix against the restored counter before opening for append and refuse a short or inconsistent store. For serial BP5, how to establish a common committed prefix across ranks remains with Cheng. [SNAPy schedule restore][l1-resume] · [BP5 append parameter][a2-append] · [IO parameter API][a2-parameter]

BP5 — truncate at the Append open to the restart counter via `AppendAfterSteps`; same outcome as lane 2's file-N overwrite and lanes 3/6's hide-and-overwrite.

The comparison describes the records after replay. Lane 2 overwrites each numbered store when that output is due. Sihe withdrew append-then-deduplicate-by-`time` because the old and replayed values can differ at the same time.

#### PR 2 — SST streaming

Select `SetEngine("SST")` in the same sink and use the proposed defaults below.

| Engine parameter | Proposed default | Intended behavior |
| --- | --- | --- |
| `RendezvousReaderCount` | `0` | Open succeeds without waiting for a reader. |
| `QueueLimit` | `3` | Bound the queue to three steps. |
| `QueueFullPolicy` | `Discard` | A slow reader sees gaps in `time` while the writer keeps advancing. |
| `ReserveQueueLimit` | `1` | A late reader receives the latest available step. |
| `MarshalMethod` | `BP5` | Use the same step payload as the BP5 file engine. |
| `DataTransport` | `WAN` | Use the proposed WAN transport setting. |

The intended behavior is for the writer to continue if a reader exits and for `Close` to return at finalization even when no reader is attached. The proposed queue payload budget is `QueueLimit` × per-step payload. The queue cost and size must be evaluated against Q3. The proposed example attaches to a running Straka deck with `OpenTimeoutSecs` and prints the time and per-field minima and maxima for each received step. `examples/adios2_sst_reader.py` is Sihe’s Python option. The reader language for CI, Python bindings or C++, remains pending.

### Evidence and gates

**Source evidence.** At the cited commit, `Frame::to_host()` copies to CPU float64, `axis_text` provides axis metadata, and `output_block_location` maps cubed-sphere panels into a 3×2 layout. The source also shows the Torch process-group path and the existing restart schedule fields. This supports the proposed reuse of the layout and restart fields and the need for a direct float32 host path. `src/output/writer_core.cpp` [line 69](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L69), [line 258](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L258), and [line 274](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L274). `src/layout/process_group.cpp` [line 239](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/layout/process_group.cpp#L239). `src/output/restart.cpp` [line 114](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/restart.cpp#L114) and `src/mesh/meshblock_restart.cpp` [line 106](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock_restart.cpp#L106).

**Planned gates.** The proposal supplies no executed ADIOS2 gate results. The comparisons and timing below describe the planned checks and their expected outcomes.

| Gate | Planned check |
| --- | --- |
| BP5 read-back and layout | In CI, write the two-block Straka deck and six-panel cubed-sphere deck with ADIOS2 and NetCDF side by side. Inspect BP5 with `bpls` and read with the ADIOS2 Python reader. Check field, time, cell-center and face-coordinate types as well as values. Compare every variable bit for bit with NetCDF at float32 and under `precision: float64`. Use `bpls -D` to check for exactly one expected selection per writing block per step (with the proposed one-block-per-rank gate) and compare the assembled global array with the combined NetCDF output. For serial BP5, assemble using `index.json`. |
| BP5 restart | Store ahead of the restart counter: write 5 steps, restart from counter 3, assert the dataset holds exactly 3 + the new steps with no repeated `time` (`bpls` step count and the `time` scalar). |
| CUDA | Run the [ADIOS2 equal-values gate](#adios2-cuda-equal-values-gate) with the queued host path and the synchronous device-direct path. |
| SST read-back | Run a ten-step Straka writer and reader as separate processes and compare the reader’s steps with BP5 output from the same run. |
| SST reader absence, failure, and backpressure | Measure on the L40S. With no reader, expect completion within noise of BP5 wall time. Kill the reader after step 3 and check that the writer finishes. Have a reader sleep for ten times the step time and check for gaps through `time` and for unchanged writer step time. |
| Existing output and restart | Compare NetCDF, PnetCDF, budget, and restart outputs for the test decks against main. Check that existing restart schedule keys stay unchanged. |
| Write cost (Q3, 16× scale-up of the 64×256 Straka deck) | Measure per-step wall time for Straka at 1024×4096 with BP5 on and off and with SST on and off. Set the write-cost threshold for lanes 3–5 before timing and report the results against it before adopting it as a gate. |

With `double_precision: true`, the NetCDF reference selects `NC_DOUBLE` for fields, time, cell coordinates and face coordinates. Use that setting for the float64 BP5 gate. [NetCDF type and axis definitions][netcdf-layout]

#### ADIOS2 CUDA equal-values gate

Capture equivalence remains a hypothesis. In a build with
`ADIOS2_USE_CUDA`, run the same deck in eager and CUDA graph modes, with
the queue enabled for host snapshots and disabled for device-direct
writes. For both float32 and float64 output, require equal simulation
states between eager and graph at each step and bitwise-equal read-back
values across all four runs at the same precision. Exercise
single-block global-mode capture and a change in dt that forces
recapture. Verify that queued `Put` and `EndStep` use host memory on the
worker and that synchronous `Put` receives a device pointer on the step
thread. For each device-direct `Put`, verify the producing stream was
synchronized first and the exact submitted cast/packed buffers stayed live
through the return from `EndStep`. Exercise allocator reuse between the put
and step completion. Equal-values and capture results remain unverified.

### Line estimate

All counts are Sihe’s estimates. The CANOE-94 source metric counts net lines under `src`, omits blank and comment-only lines, and excludes tests and documentation. Sihe’s PR 1 subtotal includes the CMake estimate. If the CMake changes land outside `src`, the proposed source subtotal under the literal metric is about 245 lines, with about 25 additional build lines.

| Scope | Estimated source and build lines | Estimated test lines |
| --- | --- | --- |
| PR 1 — BP5 | `src/output/adios2.cpp` ≈220, registry and dispatch ≈10, deck keys ≈15, CMake option and discovery ≈25. Total ≈270 including CMake. | ≈180 |
| PR 2 — SST | Engine selection and parameters ≈60. The reader under `examples/` is outside the count. | ≈120 |
| Single-file MPI BP5, if ruled in | ≈40 additional source lines. | Pending scope |

### Questions

1. **Q7 — BP5 ownership.** Should serial per-rank BP5 with `index.json` be the READY form? Decide whether and where to take up single-file MPI BP5.
2. **Q3 — Write cost.** Set the acceptable per-step write cost for lanes 3–5 before timing and assess the proposed SST queue budget against it.
3. **SST example reader.** Choose Python bindings or C++ for the CI reader. [CANOE-114][sst-reader]
4. **Q2 — Cubed-sphere layout: ruled.** Lane 3’s face-axis layout verbatim ([CANOE-108][q2]), merged in #441; see “PR 1 — BP5 file output” above.
5. **Ghost zones.** Confirm whether to reject `include_ghost_zones` for ADIOS2 because of overlapping global selections.
6. **Serial BP5 visibility.** How should a reader determine the common complete prefix across rank files, including after a restart?

## Lane 6 — Website output

Labels used in this section: **Sourced** (read in the source at
[`6a66fc02`][source] or in a cited spec), **Calculated** (arithmetic from
stated sizes, not run), **Estimate**, **Proposal** (awaits a ruling),
**Planned gate** (not yet run) and **Hypothesis** (not yet tested). No
SNAPy build or run backs this section.

### Scope and dependencies

**Author:** Zoey. **ETA:** open; it follows lane 3's confirmed date. **Stacking:** lane 6 stacks
on lane 3, which stacks on lane 1. It reuses lane 3's store writer and
publication protocol, and lane 1's step lifecycle, key registry and
device-tensor path. Proposed `type: zarr-multiscale`. It is built with
lane 3's `ZARR` option and adds no new library.

The product is a visualization store written beside lane 3's full-precision
store. It is never a restart or analysis source. It holds only the fields the
website shows, at every 2× horizontal coarsening, in **256×256** horizontal
chunks (the campaign contract, Cheng's kickoff message `1796801063.628449`).
The website frontend, query backend and CDN are out of scope.

**Sourced, main at `5c9370f0`.** `Frame::to_host()` still copies a field to
CPU float64, but a sink whose type-table row lists the device first gets the
field where the model holds it, through `Frame::to_frame()`. Lane 6 uses that
path for its device-side pyramid.
[Device path](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/writer_core.cpp#L562-L571)

**Variables** (sourced status at `6a66fc02`; "new" means lane 6 adds it).

| Name [units] | Derived from | Status |
| --- | --- | --- |
| `temp` [K] | `peos->compute("W->T")`, implemented for the ideal-gas ([W->T][l6-wt]) and moist ([W->T][l6-wt-moist]) EOS | Exists only inside the `thermo` group, which needs a kintera thermo and also computes θ, θ_v, entropy and RH ([thermo][l6-thermo]). New: a standalone `temp` selector. |
| `wind_up` [m s⁻¹] | `vel1` | Exists ([velocity][l6-vel]) |
| `wind_east`, `wind_north` [m s⁻¹] | Cubed sphere: `cs_contra_to_sph_` of the velocity, giving (v_r, v_θ, v_φ), so east = v_φ and north = −v_θ ([transform][l6-sph]). Spherical-polar: east = `vel3`, north = −`vel2`. Cartesian: `vel2`, `vel3`. | New. **Hypothesis:** the component mapping, until the wind gate below passes. Winds are rotated before averaging. |
| `q_<vapor>` [kg kg⁻¹] | `w[ICY+i]`, a mass fraction of total density ([moist layout][l6-moist]) | Exists, but only through `prim`, which also writes ρ, p and the velocities ([species][l6-species], [names][l6-names]). New: selecting a species by name. |
| `r_<vapor>` [kg kg⁻¹] | `y_v / (1 − Σ_j y_j)` over all species rows | New |
| `rh_<vapor>` [1] | kintera `relative_humidity` | Exists inside `thermo`. Needs nucleation reactions ([RH][l6-rh]). |
| `q_cloud` [kg kg⁻¹] | `Σ` of the cloud-species mass fractions | New. Each cloud species already exists through `prim`. |
| `path_<species>` [kg m⁻²] | existing column integral | Exists ([path][l6-path]) |
| `lon`, `lat` [degrees] | `cs_ab_to_lonlat` at each level's cell centres ([lon/lat][l6-lonlat]) | Exists at full resolution only, in radians. New per level, converted to degrees (proposal) and evaluated rather than averaged. |
| `area` [sr or m²] | the level's horizontal weight `W_l` | New |

### Design and restart

**Physical store (proposal).** One Zarr v3 store per output stream,
`<output_dir>/<basename>.<file_id>.ms.zarr/`, beside lane 3's
`<basename>.<file_id>.zarr/`. It uses lane 3's in-house writer and
temporary-file-plus-rename writes, without the shard encoder.

- Level groups `0/`, `1/`, … `L/`. Each holds the variables and `time`.
- Each level also holds `x1v`, plus per-level `lon`, `lat` and `area`.
- Cubed-sphere variables use lane 3's axis order `[time, x1, face, x3, x2]`. Other grids use `[time, x1, x3, x2]`.
- The root group carries the zarr-conventions `multiscales` v0.1 attribute ([spec][l6-ms-spec], [schema][l6-ms-schema]), declared in `zarr_conventions`, with `resampling_method: "average"` and `"weights": "area"`.
- No sharding: the browser fetches each 256×256 chunk as its own object.

**Why this convention.** It is a Zarr v3 group attribute that records only
what resampling does to the coordinates. The coordinate system stays in
separate arrays, which fits per-face 2D `lon`/`lat`. OME-NGFF 0.5 puts typed
microscopy axes and units into the multiscale metadata, and a `face` axis
fits it poorly. The cost: `multiscales` is at "Pilot" maturity, so the store
pins v0.1 by `schema_url` and CI validates against that schema. GeoZarr lists
it as its multiscale convention ([GeoZarr][l6-geozarr]).

**Face axis ([CANOE-108][q2], [CANOE-111][q5]).** Cubed-sphere arrays carry
an explicit face axis, and each level is one array per variable over all six
faces. Coarsening needs that axis.

- A 2×2 merge on the current 3×2 net would mix cells that are not neighbours on the sphere. [Panel map][panel]
- With a face axis, a coarse cell is always four children on one panel, and each level stays an equiangular grid.
- The pyramid is built per face, and no level merges cells from two faces.
- The model does not regrid to latitude and longitude. The store gives `lon` and `lat` at every level, and the browser does the projection.

**Levels.**

- Level 0 is the full-resolution interior grid: no ghosts, no averaging, after any `x1_slice`.
- Along x1, slices, sums and x1 face fields follow lane 3: accepted when x1 lies in one block, refused by name at setup when it is split ([CANOE-129](https://fridica.atlassian.net/browse/CANOE-129), [CANOE-128](https://fridica.atlassian.net/browse/CANOE-128)). An x1 face field then has `nc1+1` points along x1 and is coarsened horizontally like a cell field.
- **Proposal, not a ruling:** refuse x2 and x3 slices and sums by name at setup, even along an unsplit axis. Lane 3 can accept them because it stores one resolution and only the array's extent changes. A pyramid needs both horizontal axes whole: sliced planes need not be neighbours, so a 2×2 mean could mix distant cells, and a summed axis has nothing left to coarsen.
- **Proposal, not a ruling:** refuse x2 and x3 face-grid fields by name on every grid. Lane 3 refuses them on the cubed sphere and accepts them elsewhere when the face axis is unsplit. Here a 2×2 mean is not defined on `nc+1` face points. No variable in the table above is a face-grid field.
- Level l+1 is `F = Σ₂ₓ₂(w F) / W` with `W = Σ₂ₓ₂ w`. The pyramid is horizontal only, and x1 is kept.
- `w₀` is `solid_angle_kj` on the cubed sphere. It is built on ghost-inclusive faces, so the interior is sliced first ([solid angle][l6-solid], [extent][l6-nc2]). Elsewhere `w₀` is `dx2f·dx3f` or the interior slice of `face_area1` ([Cartesian][l6-cart-area], [spherical][l6-sph-area]).
- On one x1 level, the `r²` factor of `face_area1` ([gnomonic area][l6-area1]) is common to all cells and cancels.
- **Calculated:** `Σ W_{l+1} F_{l+1} = Σ w_l F_l` holds exactly in real arithmetic, so each level's area mean equals the full field's up to summation round-off.
- The pyramid stops at the first level whose face extent is ≤ 256 or odd, or at the deck's `levels`.
- It is computed on the device from the step's tensors, before any host copy.

**Chunk owner (256×256, [CANOE-115][chunk-ruling]).**

- Chunks are `(1, 1, 1, 256, 256)`, or `(1, 1, 256, 256)` without a face axis. The contract fixes only the horizontal 256×256. The x1 extent of 1 is a proposal.
- The chunk grid is anchored at each face's origin. Chunks never cross a face edge; the last chunk along an axis is a partial edge chunk.
- Each chunk has exactly one writer: the process that owns the block containing the chunk's first cell at that level. Block-to-process mapping: [process owner][owner].
- The other processes whose blocks overlap that chunk send it their coarse tiles, as `(ΣwF, Σw)` partial sums, before it is written.
- Once a level's chunk covers a whole face, the owner of that face's first block writes it.
- This keeps 256×256 and lane 3's one-writer-per-chunk rule, at the cost of per-step tile exchange wherever block extents are not multiples of 256·2^l. The exchange runs on the step thread today, in the merge right after `end_step` (CANOE-130). Its place once lane 4's queue is on depends on question 4, which is still open. [CANOE-110][q4]
- **Calculated example:** a 384-cell face in 2×2 blocks has 192-cell blocks. At level 0 its chunks are 256 and 128 cells wide along each axis, and three of the four chunks per face span more than one block.

**Block-aligned chunks (not chosen).** [CANOE-115][chunk-ruling] keeps 256×256
tiles. The block-aligned layout B in the sizes and measurements below is a
comparison only.

**Metadata publisher and publish order (CANOE-130).** The root process
publishes. Nothing is created when the stream opens, because `open` has no
layout and no collective. All of this lane's collectives run in the merge that
the stream calls right after `end_step`.

On the stream's first step the merge starts with the store. The root creates
the root group, its `multiscales` attribute and every level's arrays, or on a
resume checks and truncates them. The processes share any failure and meet
before the first chunk is written. The chunks are therefore written straight
into the store, and this lane needs no staging directory. If it ever stages
chunks, lane 3's rules apply: staging sits beside the store on the same
filesystem, and the root moves only the chunks it expects and fails if one is
missing.

Each step then runs in this order:

1. The processes share any failure from coarsening or from preparing the tiles. If none failed, they exchange the tiles that cross block edges.
2. Every chunk owner writes its chunks at every level by temporary file and rename.
3. The processes share any failure from the exchange, from coarsening the tiles received or from the chunk writes, and meet. If one failed, every process throws and nothing is published.
4. The root grows every level's field arrays, coarsest level first, and then `time` at every level except level 0.
5. The root replaces `0/time/zarr.json` last. This one replacement commits the step for all levels.

**Proposed failure sharing, as in lane 3.** A process that hits a local error
keeps it until the next sharing point instead of throwing at once, so that no
other process is left waiting. Item 1 starts with an allreduce of a failure
flag, which carries errors from coarsening. On the stream's first step, the
sharing after the store is prepared carries them already. If any process
failed, every process throws before any tile is sent. A local error during the
exchange does not end it early: that process still sends and receives every
tile it owes, skips its own chunk writes and reports the error in item 3. A
failure of the root's own work propagates through the existing status
reduction, which on main shares only the root's failures. A failure inside the
process group itself (MPI or Gloo) is not covered, and this note promises no
recovery from it.
[Root status](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/output/writer_core.cpp#L680-L718)

If lane 4 later queues the chunk writes, item 3 waits for that step's writes,
and the root publishes that step's own time.

**Proposed, open to objection until noon EST on Thursday 2026-12-31:**
`combine: false` is refused by name at setup, as in lane 3's proposal. The
stream calls the merge only when `combine` is true, so without it no step
would be published.

A reader takes `len(0/time)` as the committed step count. **Proposed cache
rule:** require revalidation of mutable metadata and time-dependent chunk
keys on reuse (including browser and CDN caches), with a strong validator
that changes when the representation changes. After resume, readers reopen
the committed extent and revalidate any cached chunk before displaying
the rewritten step. [Root rendezvous][root-combine]

**Quantization (proposal; default off, float32).**

- `quantize: uint16` takes a deck range `[lo, hi]` per variable.
- `scale_factor = (hi − lo)/65534`, `add_offset = lo`, and `q = round((x − lo)/scale_factor)`, computed in float64 on the device.
- Codes run 0–65534, and 65535 is the `_FillValue`.
- Out-of-range or non-finite values become fill and are counted in a per-step warning. They are never clamped.
- **Calculated:** every non-fill decoded value is within `scale_factor/2` of the input.
- The attributes are static CF attributes, which xarray decodes.

**Restart.** Lane 3's resume rule applies to this store too: require
`len(0/time) ≥ n` at restored `file_number = n`. The root hides later steps by
shrinking `0/time` first, then `time` at the other levels, then the field
arrays. Only then are retried chunks overwritten whole. A stop at any point
leaves the first n steps readable at every level. **Proposal:** a fresh run
renames an older store away before creating the new one, because deleting it
in place could leave committed steps with missing chunks.
[Counter restore][restart-restore]

**Calculated sizes.**

- The logical cell count over all levels is at most 4/3 of level 0. For C768, the logical ratio through level 2 is `(768² + 384² + 192²)/768² = 1.3125`. With uncompressed, full-sized 256² chunks, the padded payload is `768² + 512² + 256² = 917,504` cells per face and x1 level, about 1.56× level 0. This excludes metadata. Actual encoded bytes depend on the codec.
- uint16 halves float32.
- For one variable at one time and x1 level on a square face of width `N_l`, baseline A needs `⌈N_l/256⌉²` chunk requests per face. For B, sum the chunk counts over the blocks on that face. On Zoey’s C768 grid each of the 4×4 blocks fits in one B chunk at each level. Across six faces A needs 54, 24 and 6 chunks at levels 0, 1 and 2. B needs 96 at each level. Each level-2 B chunk is 48×48 (9 KiB of float32).

### Evidence and gates

**Reported prototypes.** Zoey measured local-server read latency and chunk
requests. Jiheng timed a full-column, single-level lane 3 writer. Neither
experiment measures SNAPy’s device pyramid or its tile exchange. The
lane 6 per-step cost is measured before review, against gate 8. [Measurements](#reported-read-requests-and-write-costs-for-the-lane-6-chunk-decision) · [CANOE-109][q3]

**Planned gates:**

1. **Area mean (proposed tolerances).** The area mean of every level equals that of the full field to round-off. Read stored fields and weights with zarr-python and accumulate the reference in float64. The full field is level 0. Run this gate on unquantized output, since quantization alone can move a mean by up to half a step. For `N` level-0 cells, require `abs(mean_l − mean_0) ≤ τ × Σ(w₀ abs(F₀))/Σw₀`, including fields with zero mean. Use `τ = 8 ε₃₂ max(1, log₂ N)` for float32 and `1e-12` for float64. When every field value is zero, require an exactly zero mean. For the uncut cubed sphere, compare each level’s stored weight with its float64 corner-formula solid angle and the six-face sum with 4π. Proposed absolute tolerances in steradians are `τ × Ω_ref` per cell and `τ × 4π` globally, using the stored weights’ precision. Validate the tolerances on the planned grids.
2. **Quantization.** Every non-fill decoded value is at most `scale_factor/2` from the level value that was quantized. Decode and compare in float64. Only the float64 round-off of the comparison itself is allowed. Out-of-range input becomes fill and is counted.
3. **Readers.** zarr-python 3 opens every level in CI. xarray opens each level group and decodes the scale and offset. The root `multiscales` attribute validates against the v0.1 schema.
4. **Ownership.** A multi-block slab run and the six-face cubed sphere under `torchrun` write no chunk twice: each process logs its chunk keys, and the union has no duplicates. Faces must include block extents that are not multiples of 256.
5. **Wind frame (tests the hypothesis).** Solid-body rotation gives `wind_north = 0` and `wind_east = Ω r cos(lat)` on all six faces, to round-off.
6. **Compatibility.** With no `zarr-multiscale` output in the deck, every existing output and restart file of the test decks is identical to main. With the website cache primed through step 4, resume at counter 3 and rewrite steps 3 and 4 with distinguishable values. Reopen the site through the same cache and require the new values and committed extent at every level.
7. **Device.** On the CUDA run, the device pyramid equals the CPU pyramid within gate 1's tolerance, and graph capture still equals eager.
8. **Write cost ([CANOE-109][q3], [CANOE-124](https://fridica.atlassian.net/browse/CANOE-124); provisional limits).** Measured before review. Synchronous: at most 2.0× float32 NetCDF. Queued: at most 0.5× on the step thread, which applies only once lane 4 can queue this sink. **Open:** the deck, and what counts as write cost.

### Line estimate

**Estimate:** about 400 net source lines (range 330–500), counted as in
lane 3: net non-blank, non-comment lines under source and CMake, with tests
and docs separate. This assumes the CANOE-94 rule; please correct it if it
differs.

| Piece | Source lines |
| --- | --- |
| Device pyramid and weights | ≈80 |
| Tile exchange and face-level reduction | ≈60 |
| Quantizer | ≈30 |
| Multiscale sink on lane 3's writer (level groups, metadata, chunk ownership) | ≈150 |
| New variables (`temp`, east/north wind, mixing ratio, condensate, per-species selection) | ≈70 |
| Key registration | ≈10 |

Test lines are pending, estimated in the same range as lane 3's.

### Questions

1. **x1 chunk extent:** 1 (proposed). The horizontal 256×256 is settled. [CANOE-115][chunk-ruling]
2. **Write cost:** the deck for gate 8 and the definition of write cost. [CANOE-124](https://fridica.atlassian.net/browse/CANOE-124)
3. **Quantization ranges:** fixed per variable in the deck (proposed), or per step. Per step would need time-indexed scale and offset arrays, which xarray does not decode.
4. **Cut-cell weighting:** plain area, or area times the open fraction in `eb_geometry()` runs.
5. **Vertical levels:** model levels (x1) or pressure levels. Interpolation is outside this lane.
6. **`multiscales` v0.1 `transform.scale`:** relative to `derived_from` or to level 0. The spec text and its power-of-2 example disagree. The store will state its choice, and a test will pin it.
7. **Wind rotation:** the component mapping above stays a hypothesis until gate 5 passes.

[l6-wt]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/eos/ideal_gas.cpp#L37
[l6-wt-moist]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/eos/moist_base.cpp#L59
[l6-thermo]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/load_diag_output_data.cpp#L52-L117
[l6-vel]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/load_hydro_output_data.cpp#L108-L122
[l6-sph]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/coord/cubed_sphere_utils.hpp#L200-L206
[l6-moist]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/eos/moist_base.hpp#L10-L30
[l6-species]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/load_hydro_output_data.cpp#L124-L136
[l6-names]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/output_utils.cpp#L276-L298
[l6-rh]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/load_diag_output_data.cpp#L120-L129
[l6-path]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/load_diag_output_data.cpp#L199-L210
[l6-lonlat]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/coord/gnomonic_equiangle.cpp#L75-L84
[l6-solid]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/coord/gnomonic_equiangle.cpp#L146-L155
[l6-nc2]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/coord/coordinate.hpp#L46
[l6-cart-area]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/coord/coordinate.cpp#L545-L553
[l6-sph-area]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/coord/spherical_polar.cpp#L130-L135
[l6-area1]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/coord/gnomonic_equiangle.cpp#L272-L276
[l6-ms-spec]: https://github.com/zarr-conventions/multiscales/blob/9b78efa75fef0fed302d9cf880037c569354d860/README.md
[l6-ms-schema]: https://github.com/zarr-conventions/multiscales/blob/9b78efa75fef0fed302d9cf880037c569354d860/schema.json
[l6-geozarr]: https://github.com/zarr-developers/geozarr-spec/blob/0fa484b9177529624d2dd8a4f289198b663ee198/README.md

## Reported read requests and write costs for the lane 6 chunk decision

Zoey and Jiheng supplied the following measurements after the lane 6 draft.
Neither experiment was rerun for this note. CANOE-115 keeps 256×256 tiles, so
the block-aligned results are a comparison. The provisional lane 6 write-cost
limits are in its gate 8.
[Chunk shape and ownership][chunk-ruling] · [Write cost][q3]

### Zoey’s website reads

Zoey read `temp` at one time and one x1 level across all six faces of
a synthetic float32 C768 grid, with 4×4 blocks of 192×192 per face.
Level 2 has 192 cells per face axis. The table counts chunk requests.
Cold reads add two metadata requests, for the root and array `zarr.json`.
Zoey counted requests for the same view at each resolution using a local
server with no network round trip. Cheng cited her report (Slack
`1796910729`) in `1796930501.781609`. Zoey reported median time to
last byte in milliseconds for cold and warm reads.

| View | 256×256 chunk requests | 256×256 median ms, cold (warm) | Block-aligned chunk requests | Block-aligned median ms, cold (warm) |
| --- | ---: | ---: | ---: | ---: |
| Full resolution | 54 | 16.9 (13.7) | 96 | 23.3 (20.5) |
| Coarsest level | 6 | 3.3 (1.7) | 96 | 20.7 (18.0) |

Zoey used A for 256×256 chunks and B for block-aligned chunks. Xi quoted
her control and calculation in Slack message `1796931285.531189`.

> A stock HTTP/1.0 server gives the same pattern, cold: A 22.5 / 3.9 ms, B 33.6 / 30.7 ms (full res / coarsest).

> *Calculation, not a measurement:* at an assumed 50 ms RTT with 6 connections per host, reads would take about 550 ms (A full res), 900 ms (B full res), 150 ms (A coarsest) and 900 ms (B coarsest). With HTTP/2, all four come to about 150 ms plus per-request overhead.

This RTT-only model assumes HTTP/1.1 with six connections, two sequential
metadata requests and `⌈chunk requests / 6⌉` data rounds. HTTP/2 assumes
one data round. Connection setup, bandwidth and decoding are excluded.
At full resolution, transferring 13.5 MiB of uncompressed float32 at
100 Mb/s would add about 1.1 s to both layouts. The relative difference
would shrink while the calculated 350 ms absolute RTT gap would remain.

### Jiheng’s prototype writes

Jiheng ran six MPICH 4.1.1 ranks bound to cores on one workstation. Each
of six 384×384 faces contained four 192×192 blocks, giving 24 blocks,
four per rank. Five float32 fields on 32 vertical levels yielded
566,231,040 bytes per step (566 MB). After one warm-up run per
configuration, he interleaved five repeats of eight steps each. The table
gives his buffered per-step median and range, excluding field generation,
and the bytes on disk after eight steps. Jiheng reported the results in
`details-33847.md` (Slack `1796915496`).

| Layout | Uncompressed, s/step, median [min, max] | Uncompressed, bytes/8 steps | zstd-3, s/step, median [min, max] | zstd-3, bytes/8 steps |
| --- | ---: | ---: | ---: | ---: |
| A · Zarr v3, 256×256 | 0.295 [0.277, 0.322] | 8,056,441,715 | 0.490 [0.469, 0.545] | 3,648,408,225 |
| B · Zarr v3, block-aligned 192×192 | 0.107 [0.102, 0.226] | 4,533,226,355 | 0.350 [0.279, 0.670] | 3,638,382,910 |
| C · Float32 NetCDF per block | 0.154 [0.145, 0.169] | 4,538,945,472 | 0.461 [0.403, 0.539] | 3,593,524,576 |

These are lane 3 prototype timings for level 0. The 120 Zarr objects
per step (six faces × four horizontal chunks × five fields) imply one
full-column chunk spanning all 32 x1 levels. **Unverified in the writer:**
the report gives the object count and horizontal extents but no explicit x1
chunk tuple. With one x1 level per chunk, lane 6 would write 3,840 field
chunks at level 0 alone on this grid. The experiment omitted the pyramid,
weighted tile exchange and quantization. Its per-file costs cannot be
applied directly to the lane 6 product.

Both Zarr layouts used one object per chunk in `[time, x1, face, x3, x2]`
order without sharding. In A, the process owning the block with the first
cell gathered any other pieces and padded edge chunks with NaNs. That
padding brought uncompressed disk use to 1.78× B’s. C used netCDF4-python
with default chunking and SNAPy’s NetCDF layout, one file per block per step.

In the variant with a face’s four blocks on four ranks, assembly for A
took about 0.15 s of a 0.338 s step. With an `fsync` on every file, C
became fastest. A, B and C took 9.25, 7.07 and 4.45 s per step,
respectively, with 120 Zarr chunk files versus 24 NetCDF files per step.
Bitwise read-back found zero mismatches across 1,132,462,080 float32
values per pair (A–B, A–C, B–C and A against regenerated input).

The workstation had an AMD Threadripper PRO 5975WX (32 cores), 125 GiB
RAM and ext4 on one local 7200 rpm HDD. Software versions were Python
3.11.13, zarr 3.1.6, numcodecs 0.16.6, netCDF4-python 1.7.5.1.post1,
netCDF-C 4.10.1, HDF5 2.2.0 and mpi4py 4.1.2.

Jiheng excluded SNAPy’s C++ sink, the GPU-to-host copy, root NetCDF
combine, shared or parallel filesystems, multi-node gather, a 3×2 mosaic,
Zarr sharding and zarr-python’s write API. The synthetic data compressed
to about 0.80 of their original size with zstd-3. Load averaged about 4
during buffered runs and 8 during the `fsync` runs, with possible I/O
from other users. Jiheng cautioned that his write experiment and Zoey’s
read experiment used different machines and grids, so their figures
cannot be compared directly.

## Author inputs still needed

- **Lane 1:** implementation diff and runtime evidence for the proposed gates.
- **Lane 2:** exact read-back commands and raw receipts, CI and wheel netCDF-C
  versions, SNAPy reader and restart test results, and ETA.
- **Lanes 3–5:** confirm the lane-specific questions and supply any missing
  measurement commands and ETAs when Xi's trigger is met.
- **Lane 6:** test-line estimate, an ETA that follows lane 3's confirmed date,
  and the deck and definition of write cost for gate 8. The eight planned
  gates still need execution. The write-cost measurement comes before review.

[#424]: https://github.com/chengcli/snapy/pull/424
[#425]: https://github.com/chengcli/snapy/pull/425
[canoe-sprint]: https://fridica.atlassian.net/issues/?jql=sprint%20%3D%209
[canoe-order]: https://fridica.atlassian.net/browse/CANOE-100?focusedCommentId=10339
[queue-agreement]: https://fridica.atlassian.net/browse/CANOE-104?focusedCommentId=10336
[bp5-epic]: https://fridica.atlassian.net/browse/CANOE-105
[q1]: https://fridica.atlassian.net/browse/CANOE-107
[q2]: https://fridica.atlassian.net/browse/CANOE-108
[q3]: https://fridica.atlassian.net/browse/CANOE-109
[q4]: https://fridica.atlassian.net/browse/CANOE-110
[q5]: https://fridica.atlassian.net/browse/CANOE-111
[q6]: https://fridica.atlassian.net/browse/CANOE-112
[sst-epic]: https://fridica.atlassian.net/browse/CANOE-113
[sst-reader]: https://fridica.atlassian.net/browse/CANOE-114
[chunk-ruling]: https://fridica.atlassian.net/browse/CANOE-115
[source]: https://github.com/chengcli/snapy/commit/6a66fc02eadd131c31862e93c136a943a8b7df8d
[base]: https://github.com/chengcli/snapy/commit/481719be53b545837d8ee6824c14052f9af58414
[panel]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L274-L294
[owner]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/layout/layout.hpp#L68-L77
[sink]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.hpp#L50-L60
[writer]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L192-L215
[host-copy]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L69-L76
[schedule]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock_output.cpp#L33-L46
[keys]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/output_type.cpp#L14-L42
[restart-dump]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/restart.cpp#L89-L116
[restart-restore]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock_restart.cpp#L103-L107
[netcdf]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L28-L60
[netcdf-layout]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L108-L195
[combine]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_netcdf.cpp#L33-L68
[pnetcdf]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/pnetcdf.cpp#L64-L185
[build-options]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/CMakeLists.txt#L11-L18
[axes]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L217-L272
[root-combine]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L296-L355
[parallel-tests]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/tests/CMakeLists.txt#L302-L307
[zarr-spec]: https://github.com/zarr-developers/zarr-specs/blob/6e42439084ca766e80ca0877fed9e0d076905cba/docs/v3/core/index.rst
[zarrs-header]: https://github.com/zarrs/zarrs_ffi/blob/ce141aaa09f850ccb9db461549cd7324f89ff243/zarrs.h#L402-L450
[tensorstore]: https://github.com/google/tensorstore/blob/495a771c5e8f277dcfddb9297f8b4aeabdf1fe1d/docs/installation.rst#L205-L249
[libzarr]: https://github.com/kharchenkolab/libzarr/blob/18e538c51697785506401a760892d0e2f4534b9c/include/libzarr/adapters/filesystem_store.hpp#L92-L100
[budget]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/diagnostics/budget.cpp#L263-L270
[views]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/load_hydro_output_data.cpp#L40-L77
[reset]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/output_type.cpp#L159-L170
[capture]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/stage_executor.cpp#L1072-L1073
[coordinates]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/coord/coordinate.cpp#L358-L363
[process-group]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/layout/process_group.cpp#L127-L132
[block-finalize]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock_output.cpp#L54-L96
[mesh-finalize]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/mesh.cpp#L558-L561
[barrier-test]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/tests/test_output_barrier.cpp#L62-L82
[capture-test]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/tests/test_mesh_capture.cpp#L140-L170
[straka-deck]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/examples/straka.yaml#L50-L55
[straka-grid]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/examples/straka.yaml#L4
[straka-callback]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/examples/straka.cpp#L40-L50
[l1-order]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock_options.cpp#L79-L85
[l1-fid]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/output_type.hpp#L31-L39
[l1-dispatch]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock.cpp#L161-L180
[l1-fallback]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L244-L263
[l1-hooks]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/output_type.hpp#L88-L101
[l1-visit]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/mesh.cpp#L481-L490
[l1-transform]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L78-L144
[l1-sink]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.hpp#L50-L74
[l1-owner]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/layout/layout.hpp#L67-L79
[l1-schema]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/options/output.yaml#L1-L39
[l1-domain]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/options/output.yaml#L40-L69
[l1-reader]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/tools/gen_options.py#L178-L196
[l1-errors]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/input/check_keys.cpp#L12-L30
[l1-pnetcdf]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/pnetcdf.cpp#L191-L205
[l1-resume]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock_restart.cpp#L62-L127
[l1-tests]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/tests/CMakeLists.txt#L895-L936
[frame-kinds]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L146-L181
[a2-variable]: https://github.com/ornladios/ADIOS2/blob/6b7b4e43b9187c99b39657e0eae1fa49393bf6b4/bindings/CXX11/adios2/cxx11/Variable.h#L148-L155
[a2-memory]: https://github.com/ornladios/ADIOS2/blob/6b7b4e43b9187c99b39657e0eae1fa49393bf6b4/source/adios2/common/ADIOSTypes.h#L45-L53
[a2-cuda]: https://github.com/ornladios/ADIOS2/blob/6b7b4e43b9187c99b39657e0eae1fa49393bf6b4/cmake/DetectOptions.cmake#L232-L242
[a2-append]: https://github.com/ornladios/ADIOS2/blob/6b7b4e43b9187c99b39657e0eae1fa49393bf6b4/docs/user_guide/source/engines/bp5.rst#L92-L101
[a2-parameter]: https://github.com/ornladios/ADIOS2/blob/6b7b4e43b9187c99b39657e0eae1fa49393bf6b4/bindings/CXX11/adios2/cxx11/IO.h#L80-L85
