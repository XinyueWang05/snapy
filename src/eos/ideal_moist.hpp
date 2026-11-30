#pragma once

// snap
#include "moist_base.hpp"

namespace snap {

//! Static totals and small changes, kept separate through reconstruction.
struct IdealMoistPerturbations {
  torch::Tensor density0, pressure0, density_delta, pressure_delta;
};

class IdealMoistImpl final : public torch::nn::Cloneable<IdealMoistImpl>,
                             public MoistEOSImpl {
 public:
  //! data
  torch::Tensor inv_mu_ratio_m1, cv_ratio_m1, u0;

  // Constructor to initialize the layers
  IdealMoistImpl() = default;
  explicit IdealMoistImpl(EquationOfStateOptions const& options_,
                          torch::nn::Module* p = nullptr)
      : MoistEOSImpl(options_, p) {
    reset();
  }
  void reset() override;
  using EquationOfStateImpl::forward;

  torch::Tensor specific_heat_cv(torch::Tensor prim,
                                 torch::Tensor temp) override;
  torch::Tensor internal_energy_offset(torch::Tensor hydro_like) const override;
  torch::Tensor species_enthalpy(torch::Tensor prim) override;

  //! Read a full-block stored state without limiting or rewriting it. Reference
  //! and nonlinear thermodynamic arithmetic are FP64; deltas return in the
  //! stored dtype. Requires the original species background (new restarts).
  //! defer_check is for hydro stages: latch invalid capacity on-device for
  //! MeshBlock::check_redo; direct calls retain immediate exceptions.
  IdealMoistPerturbations perturbations(torch::Tensor const& stored,
                                        bool defer_check = false) const;
  //! the latch, slot kHeatCapacity of the block's EfStatus
  torch::Tensor const& heat_capacity_failure() const {
    return ef_status().slot(EfStatus::kHeatCapacity);
  }
  void clear_heat_capacity_failure() {
    ef_status().clear(EfStatus::kHeatCapacity);
  }

  //! \brief Implementation of ideal gas equation of state.
  torch::Tensor compute(std::string ab,
                        std::vector<torch::Tensor> const& args) override;

  //! "W->I" and "W->A", "WA->L" of w with f_sig, f_eps formed once
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
  energy_gamma_sound_speed(torch::Tensor const& w) override;

  //! \brief Virtual factor
  /*!
   *! Eq.16 in Li2019
   *! $ \frac{R}{R_d} = \frac{\mu_d}{\mu}$
   *! \return $1/\mu$
   */
  torch::Tensor f_eps(torch::Tensor const& yfrac) const;
  static double gammad_(double c) { return (c + 1) / c; }  //!< dry gamma

  //! \brief Correction to specific heat capacity at constant volume
  /*!
   *! Eq.17 in Li2019
   *! $ f_\sigma = 1 + \sum_i (\frac{c_{v,i}}{c_{v,d}} - 1.) y_i$
   *! \return $f_\sigma$
   */
  torch::Tensor f_sig(torch::Tensor const& yfrac) const;

 private:
  // Private work, not restart state or dtype-converted module buffers.
  mutable torch::Tensor split_cv_, split_offset_, split_gas_;
  mutable std::vector<double> split_mu_, split_cref_, split_uref_;
  mutable int split_ngas_ = -1, split_ncloud_ = -1;
  //! \brief Convert conserved variables to primitive variables.
  /*
   * \param[in] cons  conserved variables
   * \param[ou] out   primitive variables
   */
  void _cons2prim(torch::Tensor cons, torch::Tensor& out) override {
    _cons2prim(cons, out, /*limit=*/true);
  }
  //! `cons` holds totals; `limit` false skips the conserved limiter (the
  //! anomaly key "U'->W" has already limited the stored anomalies)
  void _cons2prim(torch::Tensor cons, torch::Tensor& out, bool limit);
  //! the layout code's conserved limiter: its `cons` holds totals
  void limit_totals_(torch::Tensor const& cons) override {
    apply_conserved_limiter_(cons, /*whole_column=*/false, /*totals=*/true);
  }

  //! \brief calculate internal energy
  /*
   * \param[in] prim  primitive variables
   * \return          total internal energy [J/m^3]
   */
  torch::Tensor _prim2intEng(torch::Tensor prim) override;
  //! _prim2intEng with f_sig, f_eps of prim's species already formed
  torch::Tensor _prim2intEng(torch::Tensor prim, torch::Tensor const& fsig,
                             torch::Tensor const& feps);

  //! \brief calculate temperature.
  /*
   * \param[in] prim  primitive variables
   * \return          temperature
   */
  torch::Tensor _prim2temp(torch::Tensor prim) override;

  torch::Tensor species_pressure_share(torch::Tensor prim) override;

  //! \brief Convert temperature to kinetic energy.
  /*
   * \param[in] cons    conserved variables
   * \param[in] temp    temperature
   * \return            internal energy
   */
  torch::Tensor _temp2intEng(torch::Tensor cons, torch::Tensor temp) override;
};
TORCH_MODULE(IdealMoist);

}  // namespace snap
