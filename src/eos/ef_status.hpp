#pragma once

// C/C++
#include <array>
#include <functional>
#include <limits>
#include <map>

// torch
#include <torch/torch.h>

namespace snap {

//! The EOS/floor/positivity status of one MeshBlock, in named slots (V3
//! lane EF, D4). The hydro and scalar modules and the EOS write to it in
//! place; MeshBlock::check_redo reads the redo causes from it in its one
//! device-to-host copy. It replaces the EOS's mark queues and vapor-failure
//! count, the ideal-moist heat-capacity latch, and the positivity meters of
//! HydroImpl and ScalarImpl.
//!
//! A meter slot is the tensor its module registers as a buffer (the same
//! TensorImpl), so the buffer names stay and Module::to moves both.
class EfStatus {
 public:
  enum Slot : int {
    kMarks = 0,      //!< bool [2]: [0] a floor patched an interior cell,
                     //!< [1] an interior NaN; undefined until armed
    kVaporFail,      //!< int32 0-d: deferred vapor-repair failures
    kHeatCapacity,   //!< bool 0-d: ideal-moist heat-capacity failure latch
    kFloorCounts,    //!< int64 [1 + stages, kNumFloors]: the floor record
    kFloorSizes,     //!< FP64, like kFloorCounts: the largest relative change
    kFloorAmounts,   //!< FP64, like kFloorCounts: the volume-weighted sum
    kFloorCells,     //!< FP64 [1 + stages, kNumFloors, kNumCell]
    kFloorScale,     //!< [3, cells], as the state: its start (floor_scales)
    kFloorSeen,      //!< bool [kNumFloors, cells]: cells already counted in
                     //!< the current row; undefined until armed
    kPosHits,        //!< int64 [1]: (cell, species) entries with theta < 1
    kPosSevere,      //!< int64 [1]: theta < 0.9, withheld above round-off
    kPosMin,         //!< FP64 [1]: the smallest theta
    kLimCut,         //!< FP64 [1]: x1 face flux the limiter removed
    kLimFlux,        //!< FP64 [1]: x1 face flux it was offered
    kScalarPosHits,  //!< int64 [1]: scalar entries with theta < 1
    kConvTrips,      //!< int64 [1]: conversion-order 4 cells that kept the
                     //!< second-order w; undefined at other orders
    kNumSlots
  };

  //! The floor record: how many interior cells each floor or clamp changed in
  //! one state of the step. Row 0 is the step's input, row s the state stage s
  //! left, whichever call floors it: the combine, the saturation adjustment,
  //! the next stage's conversion, or check_redo's for the last. A cell counts
  //! once per row and column. The record only watches: nothing reads it back
  //! into the state, the retry decision or the time step.
  enum Floor : int {
    kFloorNan = 0,      //!< a NaN set to zero, conserved or primitive
    kFloorDensity,      //!< conserved first row (the dry gas) at density-floor
    kFloorTemperature,  //!< energy raised to temperature-floor
    kFloorSpecies,      //!< negative species density repaired, above round-off
    kFloorRoundoff,     //!< negative species within round-off (no redo mark)
    kFloorWDensity,     //!< primitive total density at density-floor
    kFloorWPressure,    //!< primitive pressure at pressure-floor
    kFloorWSpecies,  //!< primitive mass fraction set to zero, above round-off
    kFloorForcing,   //!< a user forcing's species increment cut
    kFloorDryClamp,  //!< the column solve's dry-gas clamp emptied the cell
    kFloorFaceDensity,   //!< faces, from the monitor's face_floor.* counters:
    kFloorFacePressure,  //!< zero unless dynamics/face-event-counts is on
    kFloorFaceSpecies,
    kFloorSpeciesClamp,  //!< the column solve's clamp cut a species transfer
                         //!< out of the cell; raises no retry
    kNumFloors
  };
  //! What a floor's change is measured against, in the same cell. Never the
  //! repaired value: that may be zero, negative or nearly so.
  //! kByMass: a density, against the cell's total density at the step's start,
  //!   |dry| + sum |species|. A face density against the smaller of the
  //!   densities of the two cells beside the face.
  //! kByEnergy: an energy density or a pressure (J/m^3 = Pa), against the
  //!   cell's total energy density |E| at the step's start. A face pressure
  //!   against the smaller pressure of the two cells beside the face.
  //! kByFraction: a mass fraction, against 1.
  //! kUnsized: a NaN has no size.
  //! A size is never NaN: it is +inf where the scale is not a positive finite
  //! number or the change is not finite, so it cannot pass for a small one.
  enum FloorKind : int { kByMass, kByEnergy, kByFraction, kUnsized };
  static FloorKind floor_kind(int f) {
    switch (f) {
      case kFloorNan:
        return kUnsized;
      case kFloorTemperature:
      case kFloorWPressure:
      case kFloorFacePressure:
        return kByEnergy;
      case kFloorWSpecies:
      case kFloorFaceSpecies:
        return kByFraction;
      default:
        return kByMass;
    }
  }
  static char const* floor_name(int f) {
    static char const* const names[kNumFloors] = {
        "nan",         "density",          "temperature",
        "species",     "species_roundoff", "w_density",
        "w_pressure",  "w_species",        "forcing",
        "dry_clamp",   "face_density",     "face_pressure",
        "face_species", "species_clamp"};
    return names[f];
  }

  //! kFloorCells, one row of a stage and floor. The first three belong to the
  //! cell or face that changed most, the last two to all that changed; NaN is
  //! a value that was not a number, or not recorded.
  enum FloorCell : int {
    kCellChange = 0,  //!< the largest absolute change
    kCellBefore,      //!< that cell's value before the floor
    kCellDensity,     //!< and its total density before the floor
    kCellMinBefore,   //!< the smallest value before the floor; +inf: none
    kCellMinDensity,  //!< the smallest total density before it; +inf: none
    kNumCell
  };
  //! One floor over a whole step (floor_steps): what one cell or face changed
  //! by, its absolute changes added over the step's states.
  enum FloorStep : int {
    kStepChange = 0,  //!< the largest sum
    kStepByDensity,   //!< the largest sum / the cell's total density; NaN
                      //!< for an energy or a pressure, which it cannot scale
    kStepByBefore,    //!< the largest sum / the cell's own value before
    kStepNoDensity,   //!< cells whose total density is no scale
    kStepNoBefore,    //!< cells whose own value is no scale
    kNumStep
  };
  //! The floors that change a partial density of a cell, whose changes also
  //! make one sum per cell over a step (floor_partial): the dry gas's, the
  //! conserved species' and the mass fractions' as partial densities.
  static bool partial_density(int f) {
    return f == kFloorDensity || f == kFloorSpecies || f == kFloorRoundoff ||
           f == kFloorWSpecies;
  }
  enum FloorPartial : int {
    kPartialChange = 0,  //!< the largest sum over those floors in one cell
    kPartialByDensity,   //!< the largest sum / the cell's total density
    kPartialNoDensity,   //!< cells whose total density is no scale
    kNumPartial
  };
  //! A cell's scale is the smallest it had before the floor in any state of
  //! the step where the floor acted. Zero, negative, NaN or infinite, it is
  //! none: the ratio is +inf and the cell is counted.
  //!
  //! What a floor found: its value and the total density of the cell or face,
  //! before it acted. change replaces floored's where that is a mass fraction:
  //! as a partial density.
  struct Before {
    torch::Tensor value, density, change;
  };

  //! stage 0: zero the record; seen has the interior cells' shape of like
  void reset_floors(torch::Tensor const& like) {
    auto& c = slots_[kFloorCounts];
    if (!c.defined()) return;
    c.zero_();
    slots_[kFloorSizes].zero_();
    slots_[kFloorAmounts].zero_();
    clear_cells(slots_[kFloorCells]);
    step_.clear();
    partial_ = {};
    closed_.clear();
    auto& seen = slots_[kFloorSeen];
    auto shape = like.sizes().vec();
    shape.insert(shape.begin(), kNumFloors);
    if (seen.defined() && seen.device() == like.device() &&
        seen.sizes() == at::IntArrayRef(shape))
      seen.zero_();
    else
      seen = torch::zeros(shape, like.options().dtype(torch::kBool));
  }
  //! stage 0: the scales the step's floors are measured against. u: the
  //! interior of the step's start as totals [nvar, cells], before any floor;
  //! volume: its cells'
  void floor_scales(torch::Tensor const& u, torch::Tensor const& volume,
                    int energy_row, int species_row) {
    if (!slots_[kFloorSizes].defined()) return;
    auto rho = u[0].abs();
    if (u.size(0) > species_row)
      rho = rho + u.slice(0, species_row).abs().sum(0);
    auto e =
        u.size(0) > energy_row ? u[energy_row].abs() : torch::zeros_like(rho);
    auto s = torch::stack({rho, e, volume.expand_as(rho).to(rho.options())});
    auto& kept = slots_[kFloorScale];
    if (kept.defined() && kept.device() == s.device() &&
        kept.dtype() == s.dtype() && kept.sizes() == s.sizes())
      kept.copy_(s);
    else
      kept = s;
  }
  //! a new state: its cells have not been counted yet
  void next_floor_state() {
    if (slots_[kFloorSeen].defined()) slots_[kFloorSeen].zero_();
  }

  //! While alive, the floors that act are recorded in `row`; outside any,
  //! nothing is (initialization, the restore of a rejected step). closing: the
  //! conversion of the step's last state, which the next step's input repeats.
  class FloorRow {
   public:
    FloorRow(EfStatus& status, int row, bool closing = false)
        : status_(status), old_(status.row_) {
      status_.row_ = row;
      status_.closing_ = closing;
      if (closing) status_.closed_.clear();
    }
    ~FloorRow() { status_.row_ = old_, status_.closing_ = false; }
    FloorRow(FloorRow const&) = delete;
    FloorRow& operator=(FloorRow const&) = delete;

   private:
    EfStatus& status_;
    int old_;
  };
  bool floors_armed() const {
    return row_ >= 0 && slots_[kFloorSeen].defined() &&
           row_ < slots_[kFloorCounts].size(0);
  }
  //! count the interior cells of mask not yet counted in this row, and record
  //! how far the floor moved them: change >= 0 in the floor's own unit
  //! (floor_kind), read where mask is true. again: a repaired value that is
  //! written back into the state, so that a second call that finds the cell
  //! below the floor changes it once more; a primitive is recomputed from the
  //! same state and adds nothing new.
  //! before: called where a floor acts on the CPU only. Other devices cannot
  //! tell without a host read, and keep no sum per cell.
  void floored(Floor f, torch::Tensor const& mask, torch::Tensor const& change,
               bool again = false, std::function<Before()> const& before = {}) {
    if (!floors_armed()) return;
    if (mask.is_cpu() && !mask.any().item<bool>()) return;
    auto seen = slots_[kFloorSeen][f];
    auto fresh = mask & ~seen;
    slots_[kFloorCounts][row_][f].add_(fresh.sum());
    auto const& at = slots_[kFloorScale];
    bool scaled = at.defined() && at[0].sizes() == mask.sizes();
    auto one = torch::ones_like(
        mask, (change.defined() ? change : slots_[kFloorSizes]).options());
    auto none = torch::zeros_like(one);  // no scale: +inf
    auto kind = floor_kind(f);
    auto scale = kind == kByFraction ? one
                 : !scaled           ? none
                 : kind == kByEnergy ? at[1]
                                     : at[0];
    auto weight = !scaled ? none : kind == kByFraction ? at[0] * at[2] : at[2];
    auto summed = again ? mask : fresh;
    if (mask.is_cpu() && before) {
      auto b = before();
      if (kind == kByFraction && scaled) weight = b.density * at[2];
      if (!b.change.defined()) b.change = change;
      if (closing_) closed_[f] = b;
      // the input is the state the last accepted step left: a cell that its
      // floor found and moved exactly alike has been added up in that step
      if (auto it = accepted_.find(f); row_ == 0 && it != accepted_.end()) {
        auto const& a = it->second;
        if (a.value.sizes() == b.value.sizes())
          summed = summed & ~(a.change.eq(b.change) & a.value.eq(b.value) &
                              a.density.eq(b.density));
        // recorded, also if nothing is left to add
        sum_of(f, 0, mask);
        if (partial_density(f)) begin(partial_, mask);
      }
      floor_cells(f, row_, 0, summed, b.change, b.value, b.density);
    }
    floor_sizes(f, row_, mask, summed, change, scale, weight);
    seen.logical_or_(mask);
  }
  //! The absolute changes of mask's cells or faces, into the stage's row and
  //! the step's sums, in FP64 on the CPU. part: which set of faces, 0 for the
  //! cells; a set keeps its shape over the step.
  void floor_cells(Floor f, int row, int part, torch::Tensor const& mask,
                   torch::Tensor const& change, torch::Tensor const& value,
                   torch::Tensor const& density) {
    auto& cells = slots_[kFloorCells];
    if (!cells.defined() || !mask.is_cpu() || row < 0 || row >= cells.size(0))
      return;
    if (!mask.any().item<bool>()) return;
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto wide = [&](torch::Tensor const& x) {
      return x.to(torch::kFloat64).expand_as(mask);
    };
    auto d = wide(change), v = wide(value), r = wide(density);
    d = torch::where(torch::isfinite(d) & (d >= 0.), d, inf);
    auto moved = torch::where(mask, d, -1.).flatten();
    auto at = moved.argmax();
    auto now =
        torch::stack({moved[at], v.flatten()[at], r.flatten()[at],
                      least_of(mask, v).amin(), least_of(mask, r).amin()})
            .to(cells.options());
    merge_cells(cells[row][f], now);
    auto add = [&](StepSum& sum) {
      TORCH_CHECK(sum.change.sizes() == mask.sizes(),
                  "[EfStatus] floor record: ", floor_name(f), " changed shape");
      sum.change.add_(torch::where(mask, d, 0.));
      sum.value = torch::minimum(sum.value, least_of(mask, v));
      sum.density = torch::minimum(sum.density, least_of(mask, r));
    };
    add(sum_of(f, part, mask));
    if (partial_density(f)) add(begin(partial_, mask));
  }
  //! an attempt's end: the state its closing conversion saw is the next step's
  //! input only if the attempt is accepted; a retry starts from the old one
  void end_floor_step(bool accept) {
    if (accept) accepted_ = std::move(closed_);
    closed_.clear();
  }
  //! no floor yet, in every row of a [..., kNumCell] table
  static void clear_cells(torch::Tensor& cells) {
    if (!cells.defined()) return;
    cells.zero_();
    cells.narrow(-1, kCellMinBefore, 2)
        .fill_(std::numeric_limits<double>::infinity());
  }
  //! join two [..., kNumCell] tables: the larger change with its cell, and the
  //! smaller minima
  static void merge_cells(torch::Tensor into, torch::Tensor const& from) {
    auto larger =
        from.narrow(-1, kCellChange, 1) > into.narrow(-1, kCellChange, 1);
    auto worst = into.narrow(-1, 0, kCellMinBefore);
    worst.copy_(
        torch::where(larger, from.narrow(-1, 0, kCellMinBefore), worst));
    auto low = into.narrow(-1, kCellMinBefore, 2);
    low.copy_(torch::minimum(low, from.narrow(-1, kCellMinBefore, 2)));
  }
  //! The step's per-cell sums as [kNumFloors, kNumStep], at the attempt's end.
  //! species and species_roundoff are one repair and share the sum. A counted
  //! floor without a sum is +inf, with -1 cells: not recorded.
  torch::Tensor floor_steps() const {
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    auto const& counts = slots_[kFloorCounts];
    auto acted = counts.ne(0).any(0);
    auto out =
        torch::zeros({kNumFloors, kNumStep}, slots_[kFloorSizes].options());
    out.narrow(1, 0, kStepNoDensity).masked_fill_(acted.unsqueeze(1), inf);
    out.narrow(1, kStepNoDensity, 2).masked_fill_(acted.unsqueeze(1), -1.);
    std::array<bool, kNumFloors> begun{};
    for (auto const& [key, sum] : step_) {
      int f = key[0];
      auto [by_density, no_density] = ratio(sum, sum.density);
      auto [by_value, no_value] = ratio(sum, sum.value);
      if (floor_kind(f) == kByEnergy)
        by_density = torch::where(sum.change.amax() > 0., nan, by_density);
      auto now = torch::stack({sum.change.amax(), by_density, by_value,
                               no_density, no_value})
                     .to(out.options());
      if (begun[f]) {
        now.narrow(0, 0, kStepNoDensity)
            .copy_(torch::maximum(now.narrow(0, 0, kStepNoDensity),
                                  out[f].narrow(0, 0, kStepNoDensity)));
        now.narrow(0, kStepNoDensity, 2)
            .add_(out[f].narrow(0, kStepNoDensity, 2));
      }
      begun[f] = true;
      out[f].copy_(now);
    }
    // the shared sum shows in the columns that acted
    if (begun[kFloorSpecies]) {
      out[kFloorRoundoff].copy_(torch::where(
          acted[kFloorRoundoff], out[kFloorSpecies], out[kFloorRoundoff]));
      out[kFloorSpecies].masked_fill_(~acted[kFloorSpecies], 0.);
    }
    return out;
  }
  //! The step's one sum per cell over the floors of partial_density, as
  //! [kNumPartial]. The largest sum of each floor alone is in floor_steps, and
  //! those may be in different cells. Not recorded: as there.
  torch::Tensor floor_partial() const {
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto out = torch::zeros({kNumPartial}, slots_[kFloorSizes].options());
    if (partial_.change.defined()) {
      auto [by_density, no_density] = ratio(partial_, partial_.density);
      out.copy_(torch::stack({partial_.change.amax(), by_density, no_density}));
      return out;
    }
    auto acted = slots_[kFloorCounts].ne(0).any(0);
    auto any = acted[kFloorDensity] | acted[kFloorSpecies] |
               acted[kFloorRoundoff] | acted[kFloorWSpecies];
    out.narrow(0, 0, kPartialNoDensity).masked_fill_(any, inf);
    out.narrow(0, kPartialNoDensity, 1).masked_fill_(any, -1.);
    return out;
  }
  //! The largest change / scale over mask, and the sum of change * weight over
  //! summed, into row `row` of column f; see FloorKind for what is unbounded.
  //! In the change's own precision: only the reductions widen, so that an FP32
  //! step converts no field.
  void floor_sizes(Floor f, int row, torch::Tensor const& mask,
                   torch::Tensor const& summed, torch::Tensor const& change,
                   torch::Tensor const& scale, torch::Tensor const& weight) {
    auto& sizes = slots_[kFloorSizes];
    if (!sizes.defined() || mask.numel() == 0) return;
    if (row < 0 || row >= sizes.size(0)) return;
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto wide = sizes.scalar_type();
    auto d = change.defined() ? change
                              : torch::full_like(mask, inf, scale.options());
    auto t = d.scalar_type();
    auto s = scale.to(t);
    auto ratio = d / s;
    auto known = torch::isfinite(d) & torch::isfinite(s) & (s > 0.) &
                 torch::isfinite(ratio) & (d >= 0.);
    // a floor that acted has a size above zero, also where it underflows
    double least = t == torch::kFloat ? std::numeric_limits<float>::min()
                                      : std::numeric_limits<double>::min();
    ratio = torch::where(known, ratio.clamp_min(least), inf);
    auto largest = torch::where(mask, ratio, 0.).amax().sum(wide);
    sizes[row][f].copy_(torch::maximum(sizes[row][f], largest));
    auto w = weight.to(t);
    auto part = d * w;
    part =
        torch::where(torch::isfinite(part) & (d >= 0.) & (w > 0.), part, inf);
    slots_[kFloorAmounts][row][f].add_(
        torch::where(summed, part, 0.).sum(wide));
  }

  torch::Tensor& slot(Slot s) { return slots_[s]; }
  torch::Tensor const& slot(Slot s) const { return slots_[s]; }

  //! store a module's meter in slot s; returns it for register_buffer
  torch::Tensor& bind(Slot s, torch::Tensor t) {
    slots_[s] = std::move(t);
    return slots_[s];
  }

  //! arm the limiter marks, all false, on the device of like
  void reset_marks(torch::Tensor const& like) {
    auto& m = slots_[kMarks];
    if (m.defined() && m.device() == like.device())
      m.zero_();
    else
      m = torch::zeros({2}, like.options().dtype(torch::kBool));
  }

  //! OR a 0-d bool into mark i (0: floor patch, 1: NaN) if armed
  void mark(int i, torch::Tensor const& any) {
    if (slots_[kMarks].defined()) slots_[kMarks][i].logical_or_(any);
  }
  bool marks_armed() const { return slots_[kMarks].defined(); }

  //! a 0-d slot of dtype on the device of like, allocated zero on first use
  //! or after a device change; never zeroed here
  torch::Tensor& flag(Slot s, torch::Tensor const& like,
                      torch::ScalarType dtype) {
    auto& f = slots_[s];
    if (!f.defined() || f.device() != like.device())
      f = torch::zeros({}, like.options().dtype(dtype));
    return f;
  }

  //! zero a 0-d flag if it exists
  void clear(Slot s) {
    if (slots_[s].defined()) slots_[s].zero_();
  }

 private:
  //! x where mask is true, -inf where it is no finite number, +inf elsewhere
  static torch::Tensor least_of(torch::Tensor const& mask,
                                torch::Tensor const& x) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    return torch::where(mask, torch::where(torch::isfinite(x), x, -inf), inf);
  }
  static int step_floor(int f) {
    return f == kFloorRoundoff ? int(kFloorSpecies) : f;
  }
  //! per cell or face: the step's sum, and the smallest scales
  struct StepSum {
    torch::Tensor change, value, density;
  };
  //! zero, if it is not begun yet in this step
  static StepSum& begin(StepSum& sum, torch::Tensor const& mask) {
    if (sum.change.defined()) return sum;
    auto zero = torch::zeros(mask.sizes(), torch::kFloat64);
    auto none = torch::full_like(zero, std::numeric_limits<double>::infinity());
    sum = {zero, none, none.clone()};
    return sum;
  }
  //! the largest sum / scale where a floor acted, and how many have no scale
  static std::pair<torch::Tensor, torch::Tensor> ratio(
      StepSum const& sum, torch::Tensor const& scale) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto held = sum.value < inf;
    auto known = torch::isfinite(scale) & (scale > 0.);
    auto x = (sum.change / scale).clamp_min(std::numeric_limits<double>::min());
    x = torch::where(known & torch::isfinite(x), x, inf);
    return {torch::where(held, x, 0.).amax(),
            (held & ~known).sum().to(torch::kFloat64)};
  }
  std::map<std::array<int, 2>, StepSum> step_;  // {floor, part}
  StepSum partial_;  // of the floors of partial_density together
  StepSum& sum_of(int f, int part, torch::Tensor const& mask) {
    return begin(step_[{step_floor(f), part}], mask);
  }
  // what the floors found in the last state: of this attempt, and of the last
  // accepted step. Every cell is held; those above their floor never match a
  // mask.
  std::map<int, Before> closed_, accepted_;
  bool closing_ = false;
  std::array<torch::Tensor, kNumSlots> slots_;
  int row_ = -1;  // the state being floored; -1: not recorded
};

}  // namespace snap
