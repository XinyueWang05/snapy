// C/C++
#include <limits>

// torch
#include <torch/csrc/autograd/functions/utils.h>

// yaml
#include <yaml-cpp/yaml.h>

// snap
#include <snap/snap.h>

#include <snap/eos/equation_of_state.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/input/check_keys.hpp>

#include "recon_dispatch.hpp"
#include "reconstruct.hpp"
#include "x1_rows.hpp"

namespace snap {

Scheme parse_scheme(std::string const& type) {
  if (type == "dc") return Scheme::dc;
  if (type == "plm") return Scheme::plm;
  if (type == "ppm") return Scheme::ppm;
  if (type == "cp3") return Scheme::cp3;
  if (type == "weno3") return Scheme::weno3;
  if (type == "cp5") return Scheme::cp5;
  if (type == "weno5") return Scheme::weno5;
  if (type == "wenoz") return Scheme::wenoz;
  TORCH_CHECK(false, "Interp: unknown type " + type);
}

Scheme velocity_pressure_scheme(Scheme s) {
  if (s == Scheme::weno3) return Scheme::cp3;
  if (s == Scheme::weno5 || s == Scheme::wenoz) return Scheme::cp5;
  return s;
}

Interp InterpImpl::create(InterpOptions const& opts, Scheme s,
                          torch::nn::Module* p, std::string const& name) {
  TORCH_CHECK(opts, "Interp options is null");
  TORCH_CHECK(p, "Parent module is null");
  return p->register_module(name, std::make_shared<InterpImpl>(opts, s));
}

InterpImpl::InterpImpl(InterpOptions const& options_)
    : InterpImpl(options_, parse_scheme(options_->type())) {}

InterpImpl::InterpImpl(InterpOptions const& options_, Scheme s)
    : options(options_), scheme(s) {
  reset();
}

void InterpImpl::reset() {
  switch (scheme) {
    case Scheme::cp3:
      cm = register_buffer(
          "cm", torch::tensor({1. / 3., 5. / 6., -1. / 6.}, torch::kFloat64));
      cp = register_buffer("cp", cm.flip({0}));
      break;
    case Scheme::weno3:
      cm = register_buffer("cm", torch::tensor({{1. / 2., 1. / 2., 0.},
                                                {0., 3. / 2., -1. / 2.},
                                                {1., -1., 0.},
                                                {0., 1., -1.}},
                                               torch::kFloat64));
      cp = register_buffer("cp", cm.flip({1}));
      break;
    case Scheme::cp5:
      cm = register_buffer("cm", torch::tensor({-1. / 20., 9. / 20., 47. / 60.,
                                                -13. / 60., 1. / 30.},
                                               torch::kFloat64));
      cp = register_buffer("cp", cm.flip({0}));
      x1_reset_tables(*this, cm_x1, cp_x1, kPoly5NuCoeff);
      break;
    case Scheme::weno5:
    case Scheme::wenoz: {
      auto table = [](bool plus) {
        auto weights = torch::empty({kWeno5NuCoeff}, torch::kFloat64);
        auto* values = weights.data_ptr<double>();
        for (int j = 0; j < kWeno5NuCoeff; ++j)
          values[j] = kUniformWeno5(j, plus);
        return weights;
      };
      cm = register_buffer("cm", table(false));
      cp = register_buffer("cp", table(true));
      x1_reset_tables(*this, cm_x1, cp_x1, kWeno5NuCoeff);
      break;
    }
    default:
      break;
  }
}

int InterpImpl::stencils() const {
  using S = Scheme;  // indexed in Scheme's order
  constexpr int n[] = {
      SchemeTraits<S::dc>::stencil,    SchemeTraits<S::plm>::stencil,
      SchemeTraits<S::ppm>::stencil,   SchemeTraits<S::cp3>::stencil,
      SchemeTraits<S::weno3>::stencil, SchemeTraits<S::cp5>::stencil,
      SchemeTraits<S::weno5>::stencil, SchemeTraits<S::wenoz>::stencil};
  return n[static_cast<int>(scheme)];
}

void InterpImpl::set_x1_coeffs(torch::Tensor const& x1f) {
  if (scheme == Scheme::weno5 || scheme == Scheme::wenoz)
    return x1_set_coeffs(*this, x1f, &weno5_x1_coeffs);
  if (scheme == Scheme::cp5) return x1_set_coeffs(*this, x1f, &cp5_x1_coeffs);
  TORCH_CHECK(
      false, "[", options->type(),
      "] has no stretched-x1 reconstruction: route A builds "
      "per-face coefficients for weno5, wenoz and cp5 only, and running ",
      options->type(),
      " here would silently apply uniform-grid arithmetic to a "
      "non-uniform x1.  A deck that declares a stretched x1 "
      "(cells/x1rat or geometry/x1f) must reconstruct x1 with "
      "weno5, wenoz or cp5 (note Sec. 4.7)");
}

namespace {
torch::Tensor face_table(InterpImpl& interp, const torch::Tensor& w, int side) {
  if (interp.has_x1_coeffs())
    return side == IRT ? interp.cm_x1_cast.get(interp.cm_x1, w)
                       : interp.cp_x1_cast.get(interp.cp_x1, w);
  return side == IRT ? interp.cm_cast.get(interp.cm, w)
                     : interp.cp_cast.get(interp.cp, w);
}

void paired_faces(InterpImpl& interp, const torch::Tensor& w, int dim,
                  torch::Tensor faces, bool compact, bool nonnegative = false) {
  if (interp.scheme == Scheme::ppm)
    throw std::runtime_error("PPM interpolation is not implemented yet.");
  TORCH_CHECK(
      !torch::autograd::compute_requires_grad(w) && !w._fw_grad(0).defined(),
      "paired reconstruction does not support autograd");
  TORCH_CHECK(w.numel() <= std::numeric_limits<int>::max(),
              "paired reconstruction requires 32-bit cell indices");
  torch::Tensor cm, cp;
  if (interp.cm.defined()) {
    cm = face_table(interp, w, IRT);
    cp = face_table(interp, w, ILT);
  }
  at::native::call_recon_faces(
      w.device().type(),
      w.is_neg() ? w.resolve_neg().contiguous() : w.contiguous(), faces, dim,
      static_cast<int>(interp.scheme), interp.options->scale(), cm, cp,
      interp.has_x1_coeffs(), compact, nonnegative);
}
}  // namespace

std::pair<torch::Tensor, torch::Tensor> InterpImpl::forward(
    torch::Tensor w, int dim, torch::optional<torch::Tensor> wl,
    torch::optional<torch::Tensor> wr) {
  dim = c10::maybe_wrap_dim(dim, w.dim(), /*wrap_scalar=*/false);
  auto vec = w.sizes().vec();
  vec[dim] -= stencils() - 1;
  TORCH_CHECK(vec[dim] >= 0, "line is too short for reconstruction");
  vec.insert(vec.begin(), 2);
  auto faces = torch::empty(vec, w.options());
  paired_faces(*this, w, dim, faces, /*compact=*/true);
  auto destination = [&](int side, const torch::optional<torch::Tensor>& out) {
    auto value = faces[side];
    if (!out) return value;
    TORCH_CHECK(out->sizes() == value.sizes(),
                "incorrect interpolation output shape");
    return out->copy_(value);
  };
  return {destination(IRT, wl), destination(ILT, wr)};
}

void InterpImpl::left(torch::Tensor w, int dim, torch::Tensor const& out) {
  forward(w, dim, out, torch::nullopt);
}

void InterpImpl::right(torch::Tensor w, int dim, torch::Tensor const& out) {
  forward(w, dim, torch::nullopt, out);
}

ReconstructOptions ReconstructOptionsImpl::from_yaml(
    std::string const& filename, std::string const& section) {
  auto op = ReconstructOptionsImpl::create();
  auto config = YAML::LoadFile(filename);
  if (!config["dynamics"] || !config["dynamics"]["reconstruct"]) return op;
  return from_yaml(config["dynamics"]["reconstruct"], section);
}

ReconstructOptions ReconstructOptionsImpl::from_yaml(
    const YAML::Node& node, std::string const& section) {
  check_keys(node, "dynamics/reconstruct", {"vertical", "horizontal"});
  if (!node[section]) return ReconstructOptionsImpl::create();
  return from_node(node[section], "dynamics/reconstruct/" + section);
}

ReconstructOptions ReconstructOptionsImpl::from_node(
    const YAML::Node& node, std::string const& path,
    std::vector<std::string> const& keys) {
  auto op = ReconstructOptionsImpl::create();
  check_keys(node, path, keys);
  op->shock() = node["shock"].as<bool>(op->shock());
  op->interp()->type() = node["type"].as<std::string>(op->interp()->type());
  op->interp()->scale() = node["scale"].as<bool>(op->interp()->scale());
  op->consistent_temperature() =
      node["consistent-temperature"].as<bool>(op->consistent_temperature());
  op->consistent_temperature_umin() =
      node["consistent-temperature-umin"].as<double>(
          op->consistent_temperature_umin());
  return op;
}

ReconstructImpl::ReconstructImpl(const ReconstructOptions& options_,
                                 torch::nn::Module* p)
    : options(options_) {
  phydro = dynamic_cast<HydroImpl const*>(p);
  reset();
}

void ReconstructImpl::reset() {
  // the group table: interp1 reconstructs density and the species,
  // interp2 velocity and pressure (fifth-order WENO with cp5, weno3 with cp3)
  auto s = parse_scheme(options->interp()->type());
  pinterp1 = InterpImpl::create(options->interp(), s, this, "interp1");
  pinterp2 = InterpImpl::create(options->interp(), velocity_pressure_scheme(s),
                                this, "interp2");
}

void ReconstructImpl::set_x1_faces(torch::Tensor const& x1f) {
  pinterp1->set_x1_coeffs(x1f);
  pinterp2->set_x1_coeffs(x1f);
}

torch::Tensor ReconstructImpl::forward(torch::Tensor w, int dim, bool floor) {
  dim = c10::maybe_wrap_dim(dim, w.dim(), /*wrap_scalar=*/false);
  auto vec = w.sizes().vec();
  vec.insert(vec.begin(), 2);
  int nghost = pinterp1->stencils() / 2 + 1;
  int il = nghost;
  int iu = w.size(dim) - nghost;
  int nvar = w.size(0);
  TORCH_CHECK(il <= iu, "il > iu");

  auto result = torch::empty(vec, w.options());
  if (phydro == nullptr || options->shock() ||
      pinterp1->scheme == Scheme::plm || pinterp1->scheme == Scheme::dc) {
    const bool scalar = phydro == nullptr;
    paired_faces(*pinterp1, w, dim, result, /*compact=*/false,
                 scalar && w.is_cuda());
    if (scalar) {
      if (!w.is_cuda()) result.clamp_min_(0.);
      return result;
    }
  } else {
    auto group = [&](Interp& interp, int first, int count) {
      paired_faces(*interp, w.narrow(0, first, count), dim,
                   result.narrow(1, first, count), /*compact=*/false);
    };
    group(pinterp1, IDN, 1);
    group(pinterp2, IVX, std::min(int(IPR), nvar - 1));
    if (nvar > ICY) group(pinterp1, ICY, nvar - ICY);
  }

  // the closure acts on full primitive faces only: a caller reconstructing
  // perturbations (floor=false) restores its references and calls it itself
  if (floor && options->consistent_temperature() && nvar > ICY)
    consistent_faces(w, dim, result);

  floored.clear();
  floored_density = torch::Tensor();
  auto eos = phydro->options->eos();
  if (!eos->limiter() || (!floor && nvar <= ICY)) return result;
  // The monitor counts changes only on faces il..iu+1. The full state,
  // including repeated ghost faces, receives the same floors.
  const bool counts = phydro->options->face_event_counts();
  // the faces before their floors, kept for the size of the change only
  auto raw =
      counts ? result.slice(dim + 1, il, iu + 2).clone() : torch::Tensor();
  if (counts) floored_density = raw.select(1, IDN);
  auto record = [&](int row, const torch::Tensor& mask) {
    auto change = row == 0 ? eos->density_floor() - raw.select(1, IDN)
                  : row == 1
                      ? eos->pressure_floor() - raw.select(1, IPR)
                      : -raw.narrow(1, ICY, nvar - ICY).clamp_max(0.).sum(1);
    auto before = row == 0   ? raw.select(1, IDN)
                  : row == 1 ? raw.select(1, IPR)
                             : raw.narrow(1, ICY, nvar - ICY).amin(1);
    floored.push_back({row, mask.slice(dim, il, iu + 2), change, before});
  };
  // A positive bound can round to zero in the face dtype. Keep ATen's
  // backend-specific signed-zero behavior in that case.
  auto positive_bound = [&](double x) {
    if (w.scalar_type() == torch::kFloat32)
      return x <= std::numeric_limits<float>::max() &&
             static_cast<float>(x) > 0.f;
    return x > 0.;
  };
  if (counts && result.numel() <= std::numeric_limits<int>::max() &&
      (w.is_cpu() || w.is_cuda()) &&
      (!floor || (positive_bound(eos->density_floor()) &&
                  positive_bound(eos->pressure_floor())))) {
    // Store just the active masks, in density, pressure, species order.
    const int nmask = int(floor) + int(floor && nvar > IPR) + int(nvar > ICY);
    auto shape = result.sizes().vec();
    shape[0] = nmask;
    shape[1] = 2;
    auto masks = torch::empty(shape, result.options().dtype(torch::kBool));
    at::native::call_face_floors(w.device().type(), result, masks, floor,
                                 eos->density_floor(), eos->pressure_floor());
    int next = 0;
    if (floor) record(0, masks[next++]);
    if (floor && nvar > IPR) record(1, masks[next++]);
    if (nvar > ICY) record(2, masks[next]);
  } else {
    if (floor) {
      auto d = result.select(1, IDN);
      if (counts) record(0, d < eos->density_floor());
      d.clamp_min_(eos->density_floor());
      if (nvar > IPR) {
        auto pr = result.select(1, IPR);
        if (counts) record(1, pr < eos->pressure_floor());
        pr.clamp_min_(eos->pressure_floor());
      }
    }
    if (nvar > ICY) {
      auto y = result.narrow(1, ICY, nvar - ICY);
      if (counts) record(2, (y < 0.).any(1));
      y.clamp_min_(0.);
    }
  }
  return result;
}

void ReconstructImpl::consistent_faces(torch::Tensor const& w, int dim,
                                       torch::Tensor faces) {
  int nvar = w.size(0);
  int ny = nvar - ICY;
  if (phydro == nullptr || ny <= 0 || !phydro->peos) return;
  dim = c10::maybe_wrap_dim(dim, w.dim(), /*wrap_scalar=*/false);
  int radius = pinterp1->stencils() / 2;
  int64_t length = w.size(dim);
  // the faces both of whose sides the kernel wrote and the solver reads:
  // radius + 1 .. length - radius - 1 (il .. iu + 1 with nghost = radius + 1)
  int64_t start = radius + 1;
  int64_t nface = length - 2 * radius - 1;
  if (nface <= 0) return;

  // the cell temperature, computed per call (a cache keyed on the state was
  // tried and dropped: a kernel that refills the state in place does not raise
  // the version counter, and the saving was not measurable)
  auto tcell = phydro->peos->compute("W->T", {w});
  auto tvec = faces.sizes().vec();
  tvec[1] = 1;
  auto tface = torch::empty(tvec, faces.options());
  paired_faces(*pinterp1, tcell.unsqueeze(0).to(faces.scalar_type()), dim,
               tface, /*compact=*/false);

  // where the closure acts: (a) the composition varies across the face's
  // stencil, cells i - radius - 1 .. i + radius of face i (window j of
  // unfold = face j + radius + 1), in any species, beyond round-off;
  // (b) the face carries transport, |u_n| > umin on either side. The error
  // being closed is advective (heat carried with the mass flux at the wrong
  // temperature), so a face at rest is left as reconstructed: there the
  // gravity-balanced references keep a steep contact stable, and a
  // consistent face density would re-open that growth (study part 3).
  // window j = cells j .. j + 2 radius + 1 = the stencil of face j + radius
  // + 1, whose own cell i sits at window position radius + 1; the criterion
  // is |y(cell) - y(i)| > 1e-14 for any cell of the window and any species
  auto win = w.narrow(0, ICY, ny).unfold(dim, 2 * radius + 2, 1);
  auto centre = win.narrow(-1, radius + 1, 1);
  auto act = ((win - centre).abs().amax(-1) > 1e-14).any(0);
  int ivx = IVX + (w.dim() - 1 - dim);  // normal velocity row of `dim`
  auto ul = faces[ILT][ivx].narrow(dim - 1, start, nface).abs();
  auto ur = faces[IRT][ivx].narrow(dim - 1, start, nface).abs();
  act = act & (torch::maximum(ul, ur) > options->consistent_temperature_umin());

  // one EOS call for both sides: the face temperatures as reconstructed
  auto wl = faces[ILT].narrow(dim, start, nface);
  auto wr = faces[IRT].narrow(dim, start, nface);
  auto timp = phydro->peos->compute("W->T", {torch::cat({wl, wr}, dim)});
  auto tl = timp.narrow(dim - 1, 0, nface);
  auto tr = timp.narrow(dim - 1, nface, nface);
  auto trec_l = tface[ILT][0].narrow(dim - 1, start, nface);
  auto trec_r = tface[IRT][0].narrow(dim - 1, start, nface);
  // a non-finite temperature fails the positivity test, so no isfinite
  auto rho_l = wl[IDN];
  auto rho_r = wr[IDN];
  rho_l.copy_(torch::where(act & (trec_l > 0) & (tl > 0), rho_l * (tl / trec_l),
                           rho_l));
  rho_r.copy_(torch::where(act & (trec_r > 0) & (tr > 0), rho_r * (tr / trec_r),
                           rho_r));
}

std::shared_ptr<ReconstructImpl> ReconstructImpl::create(
    ReconstructOptions const& opts, torch::nn::Module* p,
    std::string const& name) {
  TORCH_CHECK(p, "[Reconstruct] Parent module is null");
  TORCH_CHECK(opts, "[Reconstruct] Options pointer is null");
  return p->register_module(name, Reconstruct(opts, p));
}

}  // namespace snap
