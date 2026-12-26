#pragma once

// C/C++
#include <array>
#include <limits>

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
        "face_species"};
    return names[f];
  }

  //! stage 0: zero the record; seen has the interior cells' shape of like
  void reset_floors(torch::Tensor const& like) {
    auto& c = slots_[kFloorCounts];
    if (!c.defined()) return;
    c.zero_();
    slots_[kFloorSizes].zero_();
    slots_[kFloorAmounts].zero_();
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
  //! nothing is (initialization, the restore of a rejected step).
  class FloorRow {
   public:
    FloorRow(EfStatus& status, int row) : status_(status), old_(status.row_) {
      status_.row_ = row;
    }
    ~FloorRow() { status_.row_ = old_; }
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
  void floored(Floor f, torch::Tensor const& mask, torch::Tensor const& change,
               bool again = false) {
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
    floor_sizes(f, row_, mask, again ? mask : fresh, change, scale, weight);
    seen.logical_or_(mask);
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
  std::array<torch::Tensor, kNumSlots> slots_;
  int row_ = -1;  // the state being floored; -1: not recorded
};

}  // namespace snap
