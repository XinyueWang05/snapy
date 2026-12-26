#pragma once

// C/C++
#include <array>
#include <functional>
#include <map>
#include <string>

// torch
#include <torch/torch.h>

// snap
#include <snap/snap.h>

#include <snap/eos/ef_status.hpp>

namespace snap {

class HydroImpl;
class MeshBlockImpl;
struct EBGeometry;
struct CutCellStencil;
class SphereReconstruction;

// Linear reconstruction on physically connected volume centroids. Only faces
// whose ordinary stencil intersects the embedded wall use this reconstruction.
// `cell_width` holds the cell widths along x1, x2, x3 (dx1f, dx2f, dx3f); the
// least-squares fit measures centroid offsets in these units.
class CutCellReconstruction {
 public:
  CutCellReconstruction(EBGeometry const& geometry, torch::Tensor const& state,
                        int width,
                        std::array<torch::Tensor, 3> const& cell_width,
                        const MeshBlockImpl* sphere_block = nullptr,
                        bool velocity = false);
  torch::Tensor faces(torch::Tensor const& regular, int dim, int width) const;
  torch::Tensor wall_state() const;
  torch::Tensor wall_gradient(int row, const torch::Tensor& cells) const;
  torch::Tensor irregular_faces(int dim, int width) const;

 private:
  torch::Tensor evaluate(torch::Tensor const& points) const;
  EBGeometry const& _geometry;
  std::shared_ptr<SphereReconstruction> _mapped;
  std::shared_ptr<CutCellStencil> _stencil;
  torch::Tensor _state, _packed, _gradient, _lower, _upper;
};
class ReconstructImpl;
class RegisterMonitor;
class RiemannSolverImpl;
struct IdealMoistPerturbations;
using Variables = std::map<std::string, torch::Tensor>;

//! what differs between the face sweeps; everything else is shared
struct FaceDir {
  int dim;        // DIM1 = 3, DIM2 = 2, DIM3 = 1
  int seam_tag;   // x1_seam_rows tag: kTagFaceX2 / kTagFaceX3 (exchange.hpp)
  bool disabled;  // disable-flux-x<n>
};

//! FaceFloor (C.rst 3.7): the faces the reconstruction's floors changed, and
//! for the floor record how far. density, pressure: the cells' totals the
//! faces were reconstructed from along dim (record_face_sizes)
void post_face_floors(ReconstructImpl const& recon, RegisterMonitor& monitor,
                      int dim, torch::Tensor const& density,
                      torch::Tensor const& pressure);
//! the sizes of a face floor into the running stage's row of the floor record
//! (dynamics/face-event-counts). mask, change: [nc3, nc2, nc1], or both sides
//! [2, nc3, nc2, nc1], narrowed along dim to the faces from lo on. cells: the
//! scale's row, the smaller magnitude beside the face (undefined: 1, for a
//! mass fraction). The sums weight a face with the volume of the cell above
//! it, a mass fraction also with the smaller density beside it. value, face:
//! the face's own value and total density before the floor; side: ILT or IRT,
//! or -1 for both.
void record_face_sizes(HydroImpl const& hydro, EfStatus::Floor f, int dim,
                       int64_t lo, torch::Tensor const& mask,
                       torch::Tensor const& change, torch::Tensor const& cells,
                       torch::Tensor const& density, torch::Tensor const& value,
                       torch::Tensor const& face, int side = -1);
//! C5: the solver's events of its last solve (riemann.pstar_clamp,
//! riemann.llf)
void post_riemann_events(RiemannSolverImpl const& solver,
                         RegisterMonitor& monitor);

//! the face states [wl, wr] of w along dir. perturb: the split path's
//! background and increments (null on the total path); the FP32 split path
//! reconstructs the gauge perturbation, floors the totals itself and, on an
//! active Cartesian sweep, sets its static face gauge. Cubed-sphere sweeps
//! request the FP64 total pressure separately for the cross-panel exchange.
torch::Tensor reconstruct_faces(HydroImpl& hydro, FaceDir const& dir,
                                torch::Tensor const& w,
                                IdealMoistPerturbations const* perturb,
                                torch::Tensor& background,
                                torch::Tensor* total_pressure = nullptr);

//! one Riemann solve of the face states lr into flux, with its events. On the
//! split path (perturb) the solver sees perturbations about background (the
//! static face gauge if undefined) and face_pressure keeps totals
//! u_eff: the energy split's FP64 face row (HydroImpl::u_eff(dim)) on the
//! split path; undefined otherwise
void riemann_solve(HydroImpl& hydro, torch::Tensor lr, int dim,
                   torch::Tensor flux, torch::Tensor face_pressure,
                   torch::Tensor& background,
                   IdealMoistPerturbations const* perturb,
                   torch::Tensor central = torch::Tensor(),
                   torch::Tensor u_eff = torch::Tensor(),
                   torch::Tensor face_departure = torch::Tensor());

//! called with the unrotated face states before the solve
using FaceHook = std::function<void(torch::Tensor const&, int)>;

//! the x2/x3 sweep after reconstruction: before_solve ->
//! Riemann into slot(d, "riemann"), riemann.central@d when central, then
//! post_slot. Disabled sweeps return immediately
void solve_faces(HydroImpl& hydro, FaceDir const& dir,
                 torch::Tensor const& faces,
                 IdealMoistPerturbations const* perturb,
                 torch::Tensor& background, bool central,
                 FaceHook const& before_solve = {});

}  // namespace snap
