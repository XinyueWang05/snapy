// Static Cartesian embedded boundaries and the halo of provisional states
// consumed by weighted state redistribution.
#include <kintera/constants.h>

#include <algorithm>
#include <atomic>
#include <kintera/thermo/thermo.hpp>
#include <snap/bc/bc_func.hpp>
#include <snap/eb/gravity.hpp>
#include <snap/eb/redistribution.hpp>
#include <snap/eb/sphere_exchange.hpp>
#include <snap/eb/sphere_transport.hpp>
#include <snap/eos/equation_of_state.hpp>
#include <snap/mesh/meshblock.hpp>
#include <vector>

namespace snap {
namespace {
using Tensor = torch::Tensor;
using Bounds = std::array<int64_t, 3>;
// One receiving edge, two reconstruction layers, and three layers for
// the members, their overlap counts, and neighboring donor geometry.
constexpr int halo = 6;
constexpr int first_centroid = 14;
constexpr int valid_cell = 32;

// The highest cfl at which a sphere sloped-floor rest deck stayed clean with
// the cut-cell limiter and the half-cell weighted SRD (snapy #376 F7b).
constexpr double sphere_cut_cell_tested_cfl = 0.30;
std::atomic<bool> sphere_cut_cell_cfl_warned{false};

// Logs once per process. It changes no time step, state or control flow.
void warn_sphere_cut_cell_cfl(double cfl) {
  if (cfl <= sphere_cut_cell_tested_cfl ||
      sphere_cut_cell_cfl_warned.load(std::memory_order_relaxed) ||
      sphere_cut_cell_cfl_warned.exchange(true))
    return;
  TORCH_WARN(
      "cubed-sphere cut cells run at cfl ", cfl,
      ", above 0.30. The cut-cell cfl limit was measured on one sphere "
      "geometry at rest (a sloped floor in thin radial layers): runs were "
      "clean through cfl 0.30, degraded from 0.32 and failed at 0.36. It is "
      "not a general stability bound. Runs above 0.30 can degrade without an "
      "error or a redo. See https://github.com/chengcli/snapy/issues/401");
}

Tensor box(Tensor t, Bounds const& lo, Bounds const& hi) {
  for (int d = 0; d < 3; ++d) t = t.slice(-1 - d, lo[d], hi[d]);
  return t;
}

// Exchange successive layers, including previously received transverse
// layers. This also handles a block narrower than the stencil and corners.
Tensor extend(MeshBlockImpl const& block, Tensor t, std::array<int, 3> blocks,
              bool geometry, std::array<double, 3> const& periods) {
  Exchange ex(&block);
  auto layout = block.get_layout();
  auto [x2, x3, x1] = layout->loc_of(layout->options->rank());
  std::array<int, 3> loc{x1, x2, x3};
  for (int d = 0; d < 3; ++d) {
    if (blocks[d] == 1) continue;
    int ax = t.dim() - 1 - d;
    auto n = t.size(ax);
    for (int depth = 0; depth < halo; ++depth) {
      // Send the next unsent cell toward each peer.
      auto low = t.narrow(ax, 2 * depth, 1).contiguous();
      auto high = t.narrow(ax, n - 1, 1).contiguous();
      int tag = 21300 + 32 * d + 4 * depth;
      auto peers = d == 0 ? ex.x1_seam_slab(low, high, tag, false)
                          : ex.seam_slab(d + 1, low, high, tag, false);
      auto receive = [&](Tensor value, bool lower) {
        if (!value.defined()) {
          value = torch::zeros_like(low);
          if (geometry)
            value[1].fill_(
                1);  // exterior: covered, with a valid background volume
        } else if (geometry && periods[d] &&
                   loc[d] == (lower ? 0 : blocks[d] - 1)) {
          value = value.clone();
          double shift = lower ? -periods[d] : periods[d];
          value[2 + d].add_(shift);
          for (int face = 0; face < 6; ++face)
            value[first_centroid + 3 * face + d].add_(shift);
        }
        return value;
      };
      t = torch::cat(
          {receive(peers.first, true), t, receive(peers.second, false)}, ax);
    }
  }
  return t;
}

// A reflecting boundary function fills the ghost states with the mirror image
// of the owned cells (bc_func.cpp). The cut-cell reconstruction of the face
// states on a reflecting face reads the ghost geometry too, so the ghost
// geometry must be the same mirror image; otherwise the two face states are
// not mirror images and mass, with its tangential momentum, crosses the face.
// Replace the ghost layers beside each reflecting physical face by the mirror
// of the owned layers. The face on the boundary itself is unchanged.
EBGeometry mirror_reflecting_ghosts(EBGeometry const& in,
                                    MeshBlockOptionsImpl const& options,
                                    Coordinate const& coord) {
  EBGeometry g;
  g.volume_fraction = in.volume_fraction.clone();
  g.cell_centroid = in.cell_centroid.clone();
  g.wall_area_vector = in.wall_area_vector.clone();
  g.wall_centroid = in.wall_centroid.clone();
  for (int d = 0; d < 3; ++d) {
    g.face_fraction[d] = in.face_fraction[d].clone();
    g.face_centroid[d] = in.face_centroid[d].clone();
  }
  int ng = coord->options->nghost();
  auto const& bf = options.bfuncs();
  std::array<Tensor, 3> xf{coord->x1f, coord->x2f, coord->x3f};
  for (int d = 0; d < 3; ++d) {
    int ax = -1 - d;
    int64_t n = g.volume_fraction.size(ax);
    if (n == 1 || n < 2 * ng) continue;
    for (int side = 0; side < 2; ++side) {
      size_t f = 2 * d + side;
      if (f >= bf.size() || !bf[f] || !is_reflecting(bf[f])) continue;
      // cells (and faces normal to another axis): ghost layer k <- owned k
      int64_t ghost = side ? n - ng : 0, owned = side ? n - 2 * ng : ng;
      // faces normal to x(d+1): skip the boundary face itself
      int64_t ghost_face = side ? n - ng + 1 : 0,
              owned_face = side ? n - 2 * ng : ng + 1;
      double xb = xf[d][side ? n - ng : ng].item<double>();
      auto copy = [&](Tensor& t, int64_t to, int64_t from) {
        t.narrow(ax, to, ng).copy_(t.narrow(ax, from, ng).flip(ax));
      };
      auto reflect = [&](Tensor const& x, int64_t to) {
        auto s = x.narrow(ax, to, ng);
        s.copy_(2. * xb - s);
      };
      copy(g.volume_fraction, ghost, owned);
      copy(g.cell_centroid, ghost, owned);
      reflect(g.cell_centroid[d], ghost);
      copy(g.wall_centroid, ghost, owned);
      reflect(g.wall_centroid[d], ghost);
      copy(g.wall_area_vector, ghost, owned);
      g.wall_area_vector[d].narrow(ax, ghost, ng).neg_();
      for (int e = 0; e < 3; ++e) {
        auto& ff = g.face_fraction[e];
        auto& fc = g.face_centroid[e];
        if (e == d) {
          copy(ff, ghost_face, owned_face);
          // The normal coordinate of a face centroid is the face itself.
          for (int comp = 0; comp < 3; ++comp)
            if (comp != d) {
              auto component = fc[comp];
              copy(component, ghost_face, owned_face);
            }
        } else {
          copy(ff, ghost, owned);
          copy(fc, ghost, owned);
          reflect(fc[d], ghost);
        }
      }
    }
  }
  return g;
}
}  // namespace

class EmbeddedBoundaryUpdate {
 public:
  std::unique_ptr<EBGravity> gravity;
  explicit EmbeddedBoundaryUpdate(MeshBlockImpl const& block) {
    if (auto g = block.phydro->options->grav(); g && g->grav1() != 0.)
      gravity = std::make_unique<EBGravity>(block);
    auto const& eb = *block.eb_geometry();
    auto c = block.pcoord;
    auto const& l = *block.options->layout();
    blocks_ = {l.pz(), l.px(), l.py()};
    std::array<bool, 3> periodic{
        l.periodic_z() || Exchange(&block).kind(0) == FaceKind::periodic,
        l.periodic_x(), l.periodic_y()};
    auto co = c->options;
    periods_ = {co->global_x1max() - co->global_x1min(),
                co->global_x2max() - co->global_x2min(),
                co->global_x3max() - co->global_x3min()};
    for (int d = 0; d < 3; ++d) {
      if (!periodic[d]) periods_[d] = 0;
      periodic[d] = periodic[d] && blocks_[d] == 1;
      int n = eb.volume_fraction.size(-1 - d);
      lo_[d] = n == 1 ? 0 : co->nghost();
      hi_[d] = n - lo_[d];
      inner_lo_[d] = blocks_[d] == 1 ? 0 : halo;
      inner_hi_[d] = inner_lo_[d] + hi_[d] - lo_[d];
    }
    auto eos = block.phydro->peos;
    hydro_rows_ = eos->nvar();
    // Species rows ICY.. list the vapors (thermo gas species after the dry
    // one) before the condensates.
    if (gravity && hydro_rows_ > ICY)
      vapors_ =
          static_cast<int>(eos->options->thermo()->vapor_ids().size()) - 1;
    const int constituents = 1 + hydro_rows_ - ICY;
    auto basis =
        torch::zeros({hydro_rows_, 1, 1, constituents}, c->x1f.options());
    basis[IDN].flatten()[0] = 1;
    for (int i = 1; i < constituents; ++i) basis[ICY + i - 1].flatten()[i] = 1;
    auto tmin = torch::full(
        {1, 1, constituents},
        eos->options->limiter() ? eos->options->temperature_floor() : 1.e-12,
        basis.options());
    min_energy_ = eos->compute("UT->I", {basis, tmin}).flatten();
    if (eb.panel >= 0) {
      sphere_cut_ = block.sphere_eb_cuts_cells();
      sphere_ = std::make_unique<SphereExchange>(block);
      std::vector<Tensor> fields{eb.volume_fraction, eb.background_volume};
      for (int d = 0; d < 3; ++d) fields.push_back(eb.cell_centroid[d]);
      for (int d = 0; d < 3; ++d) fields.push_back(eb.wall_area_vector[d]);
      for (int side = 0; side < 6; ++side) {
        int d = side / 2, start = side % 2, n = eb.volume_fraction.size(-1 - d);
        auto at_side = [&](Tensor t) { return t.narrow(-1 - d, start, n); };
        fields.push_back(at_side(eb.face_fraction[d]));
        for (int k = 0; k < 3; ++k)
          fields.push_back(at_side(eb.face_centroid[d][k]));
        double sign = start ? 1. : -1.;
        for (int k = 0; k < 3; ++k)
          fields.push_back(sign * at_side(eb.face_area_vector[d][k]));
      }
      auto global = sphere_->gather(box(torch::stack(fields), lo_, hi_));
      int64_t n = global.size(1);
      auto sides = global.slice(0, 8).reshape({6, 7, n});
      auto adj = sphere_->adjacency().clone();
      auto back = sphere_->back_faces();
      auto reciprocal = (back.clamp_min(0) * n + adj.clamp_min(0)).flatten();
      // Compare vectors on their physical scale: a component can vanish by
      // symmetry even when the full face has a planetary radius or area.
      auto peer = [&](Tensor local) {
        return local.flatten().index_select(0, reciprocal).reshape_as(local);
      };
      auto valid = adj.ge(0);
      auto fraction = sides.select(1, 0);
      auto open = fraction.gt(0);
      double tol = global.scalar_type() == torch::kFloat64 ? 5.e-10 : 8.e-6;
      auto different =
          (open != peer(open)) | ((fraction - peer(fraction)).abs() > tol);
      TORCH_CHECK(!(different & valid).any().item<bool>(),
                  "cubed-sphere open apertures disagree across owned cells");
      for (int first : {1, 4}) {
        auto here = sides.narrow(1, first, 3);
        std::vector<Tensor> images;
        for (int k = 0; k < 3; ++k) images.push_back(peer(here.select(1, k)));
        auto there = torch::stack(images, 1);
        if (first == 4)
          there = -there;  // outward areas have opposite orientation
        auto scale = torch::maximum(here.norm(2, 1), there.norm(2, 1));
        auto mismatch = (here - there).norm(2, 1) > tol * scale;
        TORCH_CHECK(!(mismatch & valid & open).any().item<bool>(),
                    "cubed-sphere ", first == 1 ? "centroids" : "vector areas",
                    " disagree across owned faces");
      }
      adj.masked_fill_(~open, -1);
      EBGeometry packed;
      packed.volume_fraction = global[0].reshape({1, 1, n});
      packed.cell_centroid = global.slice(0, 2, 5).reshape({3, 1, 1, n});
      packed.wall_area_vector = global.slice(0, 5, 8).reshape({3, 1, 1, n});
      op_ = std::make_unique<WeightedStateRedistribution>(
          packed, global[1], std::array<bool, 3>{}, std::array<double, 3>{},
          Bounds{0, 0, 0}, Bounds{-1, -1, -1}, adj);
      return;
    }
    auto background =
        c->dx3f.view({-1, 1, 1}) * c->dx2f.view({1, -1, 1}) * c->dx1f;
    std::vector<Tensor> channels{eb.volume_fraction, background};
    for (int d = 0; d < 3; ++d) channels.push_back(eb.cell_centroid[d]);
    for (int d = 0; d < 3; ++d) channels.push_back(eb.wall_area_vector[d]);
    for (int d = 0; d < 3; ++d) {
      auto face = eb.face_fraction[d];
      auto n = eb.volume_fraction.size(-1 - d);
      channels.push_back(face.narrow(-1 - d, 0, n));
      channels.push_back(face.narrow(-1 - d, 1, n));
    }
    for (int d = 0; d < 3; ++d) {
      auto n = eb.volume_fraction.size(-1 - d);
      for (int side = 0; side < 2; ++side)
        for (int comp = 0; comp < 3; ++comp)
          channels.push_back(eb.face_centroid[d][comp].narrow(-1 - d, side, n));
    }
    channels.push_back(torch::ones_like(eb.volume_fraction));
    auto data = extend(block, box(torch::stack(channels), lo_, hi_), blocks_,
                       true, periods_);
    EBGeometry g;
    g.volume_fraction = data[0];
    g.cell_centroid = data.slice(0, 2, 5);
    g.wall_area_vector = data.slice(0, 5, 8);
    for (int d = 0; d < 3; ++d) {
      auto left = data[8 + 2 * d], right = data[9 + 2 * d];
      auto n = left.size(-1 - d);
      // At a physical exterior the packed padding cells have zero aperture.
      // The domain-side face is still allowed to carry an exterior BC flux.
      auto adjacent = data[valid_cell].narrow(-1 - d, 0, n - 1).ne(0) &
                      data[valid_cell].narrow(-1 - d, 1, n - 1).ne(0);
      auto compare = [&](Tensor lower, Tensor upper) {
        TORCH_CHECK(torch::allclose(upper, lower, 1.e-8, 1.e-12),
                    "embedded boundary metrics disagree at shared faces in x",
                    d + 1);
      };
      auto compare_adjacent = [&](Tensor lower, Tensor upper, Tensor mask) {
        compare(lower.narrow(-1 - d, 1, n - 1).masked_select(mask),
                upper.narrow(-1 - d, 0, n - 1).masked_select(mask));
      };
      compare_adjacent(left, right, adjacent);
      // A single-block periodic axis wraps locally, without exchanged halos.
      // Transverse halo padding at a physical exterior has no matching face.
      Tensor open_wrap;
      if (periodic[d] && n > 1) {
        auto valid = data[valid_cell];
        auto mask =
            valid.select(-1 - d, 0).ne(0) & valid.select(-1 - d, n - 1).ne(0);
        auto low = left.select(-1 - d, 0), high = right.select(-1 - d, n - 1);
        compare(low.masked_select(mask), high.masked_select(mask));
        TORCH_CHECK(
            !(mask & (low.gt(0) != high.gt(0))).any().item<bool>(),
            "embedded boundary open faces disagree at periodic seam in x",
            d + 1);
        open_wrap = mask & low.gt(0);
      }
      auto faces = [&](Tensor lower, Tensor upper) {
        return torch::cat({lower, upper.narrow(-1 - d, n - 1, 1)}, -1 - d);
      };
      g.face_fraction[d] = faces(left, right);
      std::vector<Tensor> coords;
      for (int comp = 0; comp < 3; ++comp) {
        int i = first_centroid + 6 * d + comp;
        compare_adjacent(data[i], data[i + 3],
                         adjacent & right.narrow(-1 - d, 0, n - 1).gt(0));
        if (open_wrap.defined()) {
          auto low = data[i].select(-1 - d, 0).masked_select(open_wrap);
          auto high =
              data[i + 3].select(-1 - d, n - 1).masked_select(open_wrap);
          compare(comp == d ? low + periods_[d] : low, high);
        }
        coords.push_back(faces(data[i], data[i + 3]));
      }
      g.face_centroid[d] = torch::stack(coords);
    }
    op_ = std::make_unique<WeightedStateRedistribution>(
        g, data[1], periodic, periods_, inner_lo_, inner_hi_);
    if (gravity) book_corrected_pe(block, periodic);
    if (gravity) {
      // Static reference on the redistribution stencil: rows IDN and IPR
      // hold rho0 and energy0, and the last row the potential phi.
      auto ref =
          torch::zeros({hydro_rows_ + 1, eb.volume_fraction.size(0),
                        eb.volume_fraction.size(1), eb.volume_fraction.size(2)},
                       c->x1f.options());
      ref[IDN].copy_(gravity->rho0);
      ref[IPR].copy_(gravity->energy0);
      ref[hydro_rows_].copy_(gravity->phi);
      reference_ = extend(block, box(ref, lo_, hi_), blocks_, false, periods_);
    }
  }
  Tensor apply(MeshBlockImpl const& block, Tensor state,
               Tensor stage = {}) const {
    auto owned = box(state, lo_, hi_);
    if (sphere_) {
      if (sphere_cut_) warn_sphere_cut_cell_cfl(block.pintg->options->cfl());
      auto work = state.clone();
      work.narrow(0, IVX, 3).copy_(
          sphere_momentum_to_cart(block, state.narrow(0, IVX, 3)));
      auto global = sphere_->gather(box(work, lo_, hi_));
      Tensor bad;
      auto result = op_->apply(global.reshape({global.size(0), 1, 1, -1}),
                               hydro_rows_, &bad, min_energy_);
      auto updated = sphere_->take(result.flatten(1));
      // Only rotate the increment back. Identity rows thus remain bitwise
      // unchanged, including regular cells on panels far from the boundary.
      auto difference = updated - box(work, lo_, hi_);
      auto delta = torch::zeros_like(state);
      box(delta, lo_, hi_).copy_(difference);
      delta.narrow(0, IVX, 3).copy_(
          sphere_cart_to_momentum(block, delta.narrow(0, IVX, 3)));
      owned.add_(box(delta, lo_, hi_));
      return bad;
    }
    if (gravity) {
      // Redistribute departures in conservative (rho, m, E + rho*phi)
      // variables. A reference fixed during the call remains a fixed point
      // even in a sliver, and redistribution stays conservative. rho*phi uses
      // the total density; condensate rows depart from zero. The joint
      // limiter tests the absolute states rebuilt from the reference.
      const auto& ref = *gravity;
      auto departure = owned.clone();
      auto phi = box(ref.phi, lo_, hi_);
      Tensor reference = reference_;
      if (vapors_ > 0) {
        // A dry reference would mix the vapor and energy of a moist column
        // across heights (#407). Take the moist reference with the vapor of
        // the stage input instead; halo members use their owner's reference.
        auto r = ref.moist_reference(
            box(stage.defined() ? stage : state, lo_, hi_),
            box(ref.rho0, lo_, hi_), phi, *block.phydro->peos, vapors_);
        departure.narrow(0, 0, hydro_rows_).sub_(r.narrow(0, 0, hydro_rows_));
        departure[IPR].add_(mass(departure, hydro_rows_) * phi);
        reference = extend(block, r, blocks_, false, periods_);
      } else {
        departure[IDN].sub_(box(ref.rho0, lo_, hi_));
        departure[IPR].add_(mass(departure, hydro_rows_) * phi -
                            box(ref.energy0, lo_, hi_));
      }
      auto full = extend(block, departure, blocks_, false, periods_);
      Tensor bad;
      auto change =
          box(op_->apply(full, hydro_rows_, &bad, min_energy_, reference),
              inner_lo_, inner_hi_) -
          departure;
      change[IPR].sub_(mass(change, hydro_rows_) * phi);
      owned.add_(change);
      auto rho = owned[IDN];
      auto total = mass(owned, hydro_rows_);
      auto ie = owned[IPR] - 0.5 * owned.narrow(0, IVX, 3).square().sum(0) /
                                 torch::where(total > 0., total, 1.);
      auto floor = rho * min_energy_[0];
      auto negative = rho <= 0.;
      for (int i = ICY; i < hydro_rows_; ++i) {
        floor = floor + owned[i] * min_energy_[1 + i - ICY];
        negative = negative | (owned[i] < 0.);
      }
      auto fluid = box(block.eb_geometry()->volume_fraction, lo_, hi_) > 0.;
      return bad |
             (fluid & (~owned.isfinite().all(0) | negative | (ie <= floor)))
                 .any();
    }
    auto full = extend(block, owned, blocks_, false, periods_);
    Tensor bad;
    owned.copy_(box(op_->apply(full, hydro_rows_, &bad, min_energy_), inner_lo_,
                    inner_hi_));
    return bad;
  }

 private:
  // #405: the cells state redistribution can write are those within one
  // cell, diagonals included, of a cut or covered cell it sees: the owned
  // box extended across seams by the same exchange as its geometry, wrapped
  // on a single-block periodic axis. Taken there, the reach does not depend
  // on the ghost depth (one column past a seam needs the neighbour's
  // geometry two columns deep). It is mapped back to the block's cells; a
  // ghost beside a physical boundary takes its mirror image, as the
  // installed geometry does. The booking mask is built from it.
  void book_corrected_pe(MeshBlockImpl const& block,
                         std::array<bool, 3> const& periodic) const {
    auto const& eb = *block.eb_geometry();
    auto irregular =
        box(eb.flags.ne(0).to(eb.volume_fraction.options()), lo_, hi_);
    auto reach = extend(block, irregular, blocks_, false, periods_).gt(0.);
    for (int d = 0; d < 3; ++d) {
      int ax = reach.dim() - 1 - d;
      auto n = reach.size(ax);
      if (n == 1) continue;
      auto grown = reach.clone();
      if (periodic[d]) {
        for (int k : {-1, 1}) grown.logical_or_(reach.roll(k, ax));
      } else {
        grown.narrow(ax, 1, n - 1).logical_or_(reach.narrow(ax, 0, n - 1));
        grown.narrow(ax, 0, n - 1).logical_or_(reach.narrow(ax, 1, n - 1));
      }
      reach = grown;
    }
    auto layout = block.get_layout();
    auto [l2, l3, l1] = layout->loc_of(layout->options->rank());
    std::array<int, 3> loc{l1, l2, l3};
    auto writable = reach;
    for (int d = 0; d < 3; ++d) {
      int ax = writable.dim() - 1 - d;
      int n = eb.volume_fraction.size(-1 - d);
      if (n == 1) continue;
      int owned = hi_[d] - lo_[d];
      bool split = blocks_[d] > 1;
      bool below = split ? loc[d] > 0 || periods_[d] > 0 : periodic[d];
      bool above =
          split ? loc[d] < blocks_[d] - 1 || periods_[d] > 0 : periodic[d];
      std::vector<int64_t> index(n);
      for (int i = 0; i < n; ++i) {
        int k = i - lo_[d];  // offset from the first owned cell
        if (k < 0 && !below)
          k = std::min(-1 - k, owned - 1);  // mirror
        else if (k >= owned && !above)
          k = std::max(2 * owned - 1 - k, 0);
        else if (!split)
          k = (k % owned + owned) % owned;  // single-block periodic wrap
        // The booking reads one cell past the owned box; a ghost layer
        // deeper than the exchanged halo is never read and takes the
        // outermost exchanged layer.
        index[i] = std::clamp<int64_t>(k + inner_lo_[d], 0, reach.size(ax) - 1);
      }
      writable = writable.index_select(
          ax, torch::tensor(index, torch::kInt64).to(writable.device()));
    }
    gravity->book_corrected_pe(block, writable);
  }

  std::unique_ptr<SphereExchange> sphere_;
  bool sphere_cut_ = false;
  int hydro_rows_;
  int vapors_ = 0;  // vapor rows of a moist EOS with embedded gravity
  Tensor min_energy_, reference_;
  Bounds lo_, hi_, inner_lo_, inner_hi_;
  std::array<int, 3> blocks_;
  std::array<double, 3> periods_;
  std::unique_ptr<WeightedStateRedistribution> op_;
};

void MeshBlockImpl::set_embedded_boundary(EBGeometry const& g) {
  auto const& icorr = phydro->options->icorr();
  TORCH_CHECK(!(icorr && icorr->net_flux_on()),
              "[MeshBlock] integration/vic-net-flux requires no embedded "
              "boundary: cut cells and mapped terrain are not derived");
  bool sphere = g.panel >= 0;
  auto coord_type = options->coord()->type();
  TORCH_CHECK(
      sphere ? (coord_type == "gnomonic-equiangle" &&
                options->layout()->type() == "cubed-sphere" &&
                g.panel == std::get<2>(
                               get_layout()->loc_of(options->layout()->rank())))
             : coord_type == "cartesian",
      "embedded geometry must match the block coordinate system and panel");
  TORCH_CHECK(!phydro->options->perturbation_flux() && !phydro->anomaly(),
              "embedded boundaries require total-state dynamics");
  std::array<bool, 3> disabled{phydro->options->disable_flux_x1(),
                               phydro->options->disable_flux_x2(),
                               phydro->options->disable_flux_x3()};
  if (sphere) {
    TORCH_CHECK(!phydro->options->icorr(),
                "mapped embedded boundaries require explicit dynamics");
    auto coord = pcoord->options;
    std::array<int, 3> cells{coord->global_nx1(), coord->global_nx2(),
                             coord->global_nx3()};
    for (int d = 0; d < 3; ++d)
      TORCH_CHECK(
          !disabled[d] || cells[d] == 1,
          "mapped embedded boundaries require flux in resolved direction x",
          d + 1);
    TORCH_CHECK(
        phydro->options->conserve_axial_momentum() == "off" &&
            !phydro->flux_covariance() && !phydro->x1_mass_covariance(),
        "mapped embedded boundaries require conserve-axial-momentum: off, "
        "flux-covariance: false and x1-mass-covariance: false");
  }
  auto type = phydro->peos->options->type();
  TORCH_CHECK(
      type == "ideal-gas" || type == "ideal-moist" || type == "moist-mixture",
      "unsupported embedded-boundary EOS: ", type);
  if (phydro->options->icorr()) {
    auto scheme = phydro->options->icorr()->scheme();
    TORCH_CHECK(scheme == 1 || scheme == 9,
                "embedded-boundary VIC supports x1 schemes 1 and 9");
    auto solver = phydro->options->riemann()->type();
    TORCH_CHECK(solver == "hllc" || solver == "lmars",
                "embedded-boundary VIC supports HLLC or LMARS wall pressure");
    TORCH_CHECK(options->coord()->nx1() > 1 && options->layout()->pz() == 1 &&
                    !phydro->options->disable_flux_x1() &&
                    Exchange(this).kind(0) == FaceKind::wall &&
                    Exchange(this).kind(1) == FaceKind::wall,
                "embedded-boundary VIC requires one resolved x1 column with "
                "reflecting endpoints");
  }
  auto gravity = phydro->options->grav();
  if (phydro->options->level_set_velocity())
    TORCH_CHECK(g.height.defined() && gravity && gravity->grav1() != 0. &&
                    options->coord()->global_nx3() == 1 &&
                    options->coord()->nx2() > 1 &&
                    options->coord()->nghost() >= 2,
                "level-set-velocity requires a 2-D x1-x2 height field with "
                "vertical gravity and at least two horizontal ghost cells");
  if (gravity && (gravity->grav1() != 0. || gravity->grav2() != 0. ||
                  gravity->grav3() != 0.)) {
    const auto& e = phydro->peos->options;
    TORCH_CHECK(
        !sphere && gravity->grav2() == 0. && gravity->grav3() == 0. &&
            gravity->non_hydrostatic() == 1. && !pscalar->nvar() &&
            !phydro->fp32() && phydro->options->conversion_order() == 2 &&
            options->coord()->nx1() > 1 && !disabled[0] &&
            (!disabled[1] || options->coord()->global_nx2() == 1) &&
            (!disabled[2] || options->coord()->global_nx3() == 1) &&
            !options->layout()->periodic_z() &&
            Exchange(this).kind(0) != FaceKind::periodic,
        "experimental embedded gravity requires Cartesian FP64 dynamics, "
        "vertical gravity, nonperiodic x1, second-order conversion and no "
        "passive scalars");
    // #405: flux-covariance is paired with the corrected-PE gravity work.
    // x1-mass-covariance corrects the well-balanced x1 reconstruction, which
    // the embedded path replaces with the normalized one.
    TORCH_CHECK(!phydro->x1_mass_covariance(),
                "experimental embedded gravity does not support "
                "x1-mass-covariance: true (its x1 reconstruction is the "
                "normalized one, which the correction does not reach); "
                "flux-covariance is supported with explicit x1 dynamics");
    TORCH_CHECK(options->layout()->pz() == 1 || options->coord()->nghost() >= 2,
                "experimental embedded gravity on a mesh split along x1 needs "
                "at least two ghost layers: with one, cut cells on the seam "
                "make the blocks differ from one block (#421)");
    TORCH_CHECK(!phydro->flux_covariance() || !phydro->options->icorr(),
                "experimental embedded gravity with flux-covariance: true "
                "requires explicit x1 dynamics (implicit-scheme 0): the "
                "vertical implicit solve books no corrected-PE gravity work "
                "to pair with the covariance");
    TORCH_CHECK(
        (options->layout()->px() == 1 && options->layout()->py() == 1) ||
            options->coord()->nghost() >= 2,
        "experimental embedded gravity on a mesh split along x2 or x3 "
        "needs at least two ghost layers: with one, cut cells on a "
        "seam lose mass there (#422)");
    TORCH_CHECK(
        e->thermo() && eb_background_temperature(*this) > 0. &&
            e->thermo()->Pref() > 0.,
        "embedded gravity requires a positive isothermal background "
        "temperature (dynamics eb-background-temperature, or reference-state "
        "Tref when it is 0) and a positive reference-state Pref");
  }
  TORCH_CHECK(
      !phydro->options->diffusion(),
      "embedded-boundary diffusive face and wall fluxes are unsupported");
  TORCH_CHECK(!options->execution_strict(),
              "embedded boundaries require eager stage execution");
  auto c = pcoord;
  // Reflecting faces mirror the Cartesian ghost geometry. Mapped (cubed-sphere)
  // metrics are physical XYZ, not reflections about a coordinate face, so they
  // are installed as given.
  auto mirrored = sphere ? g : mirror_reflecting_ghosts(g, *options, c);
  auto next = std::make_shared<EBGeometry>(
      (sphere ? EBGeometry::from_cubed_sphere_metrics(
                    g.volume_fraction, g.cell_centroid, g.face_fraction,
                    g.face_centroid, g.face_area_vector, g.wall_area_vector,
                    g.wall_centroid, c->x1f, c->x2f, c->x3f, g.panel)
              : EBGeometry::from_metrics(
                    mirrored.volume_fraction, mirrored.cell_centroid,
                    mirrored.face_fraction, mirrored.face_centroid,
                    mirrored.wall_area_vector, mirrored.wall_centroid, c->x1f,
                    c->x2f, c->x3f))
          .to(c->x1f.device()));
  if (g.height.defined()) {
    TORCH_CHECK(!sphere && g.height.dim() == 2 &&
                    g.height.size(0) == c->x3f.numel() &&
                    g.height.size(1) == c->x2f.numel() &&
                    g.height.is_floating_point() &&
                    g.height.isfinite().all().item<bool>(),
                "invalid Cartesian topographic heights");
    next->height = g.height.to(c->x1f.options()).clone();
  }
  for (int d = 0; d < 3; ++d) {
    if (disabled[d] || next->volume_fraction.size(-1 - d) == 1) {
      auto af = next->face_fraction[d];
      TORCH_CHECK(torch::allclose(af.slice(-1 - d, 0, -1), af.slice(-1 - d, 1),
                                  1.e-9, 1.e-12),
                  "embedded wall varies along inactive flux direction x",
                  d + 1);
    }
  }
  auto owned = torch::zeros_like(next->flags, torch::kBool);
  auto sub = part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
  owned.index(sub).copy_(next->volume_fraction.index(sub) > 0);
  auto indices = owned.flatten().nonzero().flatten();
  auto const& eos = phydro->peos->options;
  auto const& th = eos->thermo();
  double temp = std::max(th ? th->Tref() : 300., 2 * eos->temperature_floor());
  double rd = kintera::constants::Rgas / eos->weight();
  double rho = std::max({(th ? th->Pref() : 1.e5) / (rd * temp),
                         2 * eos->density_floor(),
                         2 * eos->pressure_floor() / (rd * temp)});
  auto neutral_w =
      torch::zeros({phydro->peos->nvar(), 1, 1, 1}, c->x1f.options());
  neutral_w[IDN].fill_(rho);
  neutral_w[IPR].fill_(rho * rd * temp);
  auto neutral_u = neutral_w.clone();
  neutral_u[IPR].copy_(phydro->peos->compute("W->I", {neutral_w}));
  // A device move passes the currently installed geometry back into this
  // setter. Keep it alive until validation and all derived tensors are ready.
  _eb = std::move(next);
  ++_eb_generation;
  _eb_regular.reset();
  _eb_fluid_indices = std::move(indices);
  _eb_neutral_w = std::move(neutral_w);
  _eb_neutral_u = std::move(neutral_u);
  _eb_update.reset();
  bump_config_generation();
}

bool MeshBlockImpl::sphere_eb_cuts_cells() const {
  auto const* g = _eb ? _eb.get() : _eb_regular.get();
  if (!g || g->panel < 0) return false;
  bool cut = g->flags.ne(0).any().item<bool>() ||
             g->volume_fraction.ne(1.).any().item<bool>() ||
             g->wall_area_vector.ne(0.).any().item<bool>();
  for (int d = 0; d < 3; ++d)
    cut = cut || g->face_fraction[d].ne(1.).any().item<bool>();
  return cut;
}

void MeshBlockImpl::suspend_regular_embedded_boundary() {
  if (!_eb) return;
  TORCH_CHECK(_eb->panel >= 0 && !sphere_eb_cuts_cells(),
              "only an all-regular cubed-sphere geometry can be suspended");
  _eb_regular = std::move(_eb);
  _eb.reset();
  ++_eb_generation;
  _eb_fluid_indices = torch::Tensor();
  _eb_neutral_w = torch::Tensor();
  _eb_neutral_u = torch::Tensor();
  _eb_update.reset();
  bump_config_generation();
}

// After a device or dtype move: install the geometry again on the block's
// device, and keep a suspended all-regular geometry suspended.
void MeshBlockImpl::_reinstall_embedded_boundary() {
  if (_eb) {
    set_embedded_boundary(*_eb);
  } else if (_eb_regular) {
    set_embedded_boundary(*_eb_regular);
    suspend_regular_embedded_boundary();
  }
}

void MeshBlockImpl::prepare_embedded_boundary() { eb_gravity(); }

const EBGravity* MeshBlockImpl::eb_gravity() const {
  if (_eb && !_eb_update)
    _eb_update = std::make_shared<EmbeddedBoundaryUpdate>(*this);
  return _eb_update ? _eb_update->gravity.get() : nullptr;
}

Tensor MeshBlockImpl::redistribute(Tensor hydro, Tensor scalar, Tensor stage) {
  prepare_embedded_boundary();
  if (!scalar.defined()) {
    return _eb_update->apply(*this, hydro, stage);
  }
  auto state = torch::cat({hydro, scalar}, 0);
  auto bad = _eb_update->apply(*this, state, stage);
  hydro.copy_(state.narrow(0, 0, hydro.size(0)));
  scalar.copy_(state.narrow(0, hydro.size(0), scalar.size(0)));
  return bad;
}

void MeshBlockImpl::write_eb_restart(Variables& data) const {
  if (!has_embedded_boundary()) return;
  auto const& g = _eb ? *_eb : *_eb_regular;
  data["eb.volume_fraction"] = g.volume_fraction.cpu();
  if (g.panel >= 0) data["eb.panel"] = torch::tensor(g.panel, torch::kInt64);
  data["eb.cell_centroid"] = g.cell_centroid.cpu();
  data["eb.wall_area_vector"] = g.wall_area_vector.cpu();
  if (g.height.defined()) data["eb.height"] = g.height.cpu();
  data["eb.wall_centroid"] = g.wall_centroid.cpu();
  for (int d = 0; d < 3; ++d) {
    auto i = std::to_string(d + 1);
    if (g.panel >= 0) data["eb.face_vector" + i] = g.face_area_vector[d].cpu();
    data["eb.face_fraction" + i] = g.face_fraction[d].cpu();
    data["eb.face_centroid" + i] = g.face_centroid[d].cpu();
  }
}

void MeshBlockImpl::read_eb_restart(Variables const& data) {
  TORCH_CHECK(!data.count("solid"),
              "restart contains retired solid mask; initialize with embedded "
              "boundary geometry");
  if (!data.count("eb.volume_fraction")) {
    TORCH_CHECK(
        !has_embedded_boundary(),
        "restart contains no embedded boundary geometry for this block");
    return;
  }
  EBGeometry g;
  if (data.count("eb.panel")) g.panel = data.at("eb.panel").item<int>();
  if (data.count("eb.height")) g.height = data.at("eb.height");
  g.volume_fraction = data.at("eb.volume_fraction");
  g.cell_centroid = data.at("eb.cell_centroid");
  g.wall_area_vector = data.at("eb.wall_area_vector");
  g.wall_centroid = data.at("eb.wall_centroid");
  for (int d = 0; d < 3; ++d) {
    auto i = std::to_string(d + 1);
    if (g.panel >= 0) g.face_area_vector[d] = data.at("eb.face_vector" + i);
    g.face_fraction[d] = data.at("eb.face_fraction" + i);
    g.face_centroid[d] = data.at("eb.face_centroid" + i);
  }
  set_embedded_boundary(g);
}
}  // namespace snap
