// C/C++
#include <algorithm>
#include <cmath>

// snap
#include <snap/coord/coordinate.hpp>
#include <snap/input/check_keys.hpp>

#include "reference_column.hpp"

namespace snap {

ReferenceColumnOptions ReferenceColumnOptionsImpl::from_yaml(
    YAML::Node const& node) {
  if (!node) return nullptr;
  std::string path = "dynamics/reference-column";
  TORCH_CHECK(node.IsMap(), path, " must be a map");
  check_keys(node, path,
             {"pressure", "reference-pressure", "height", "temperature",
              "potential-temperature", "mass-fractions"});
  auto op = std::make_shared<ReferenceColumnOptionsImpl>();
  op->pressure = node["pressure"].as<double>(0.);
  op->reference_pressure = node["reference-pressure"].as<double>(0.);
  auto vec = [&](char const* key) {
    return node[key] ? node[key].as<std::vector<double>>()
                     : std::vector<double>{};
  };
  op->height = vec("height");
  op->temperature = vec("temperature");
  op->theta = vec("potential-temperature");
  if (node["mass-fractions"])
    op->mass_fractions =
        node["mass-fractions"].as<std::map<std::string, std::vector<double>>>();
  return op;
}

namespace {
//! the profile f at z: piecewise linear in h, constant past the ends; no
//! heights means one constant value
double profile(std::vector<double> const& h, std::vector<double> const& f,
               double z) {
  if (h.empty() || f.size() == 1) return f[0];
  if (z <= h.front()) return f.front();
  if (z >= h.back()) return f.back();
  auto i = std::upper_bound(h.begin(), h.end(), z) - h.begin();
  double w = (z - h[i - 1]) / (h[i] - h[i - 1]);
  return f[i - 1] + w * (f[i] - f[i - 1]);
}
}  // namespace

ReferenceColumn build_reference_column(ReferenceColumnOptions const& op,
                                       torch::Tensor const& x1f, int k0,
                                       double grav1, ColumnThermo const& inv_rf,
                                       double kappa,
                                       std::vector<std::string> const& names) {
  std::string path = "dynamics/reference-column";
  TORCH_CHECK(op && op->pressure > 0., path, ": 'pressure' (at the global ",
              "x1min face) must be positive");
  TORCH_CHECK(
      op->temperature.empty() != op->theta.empty(), path,
      ": give exactly one of 'temperature' and 'potential-temperature'");
  bool use_theta = !op->theta.empty();
  auto const& prof = use_theta ? op->theta : op->temperature;
  size_t nh = op->height.empty() ? 1 : op->height.size();
  TORCH_CHECK(prof.size() == nh, path, ": the profile has ", prof.size(),
              " values for ", nh, " heights");
  TORCH_CHECK(std::is_sorted(op->height.begin(), op->height.end()), path,
              ": 'height' must increase");
  for (auto const& [name, f] : op->mass_fractions) {
    TORCH_CHECK(std::find(names.begin(), names.end(), name) != names.end(),
                path, ": mass fraction of '", name, "', not a species row");
    TORCH_CHECK(f.size() == nh, path, ": '", name, "' has ", f.size(),
                " values for ", nh, " heights");
  }
  double p0 =
      op->reference_pressure > 0. ? op->reference_pressure : op->pressure;
  TORCH_CHECK(grav1 < 0., path, ": needs gravity along -x1 (grav1 < 0)");

  auto zf = x1f.to(torch::kFloat64).contiguous();
  auto const* f = zf.data_ptr<double>();
  int n = zf.size(0) - 1, ny = names.size();
  TORCH_CHECK(k0 >= 0 && k0 <= n, path, ": bottom face out of range");
  std::vector<double> rho(n), pc(n), tc(n), yv(ny * n), pf(n + 1);
  std::vector<double> y(ny);

  // one cell: rho at p_c = (p_known + p_other) / 2, iterated on p_other
  auto cell = [&](int i, double p_known, int sign) {
    double zc = 0.5 * (f[i] + f[i + 1]), dz = f[i + 1] - f[i];
    for (int k = 0; k < ny; ++k) {
      auto it = op->mass_fractions.find(names[k]);
      y[k] = it == op->mass_fractions.end()
                 ? 0.
                 : profile(op->height, it->second, zc);
      yv[k * n + i] = y[k];
    }
    double a = inv_rf(y), q = profile(op->height, prof, zc);
    double other = p_known, prev = p_known, p = p_known, temp = q, r = 0.;
    for (int it = 0; it < 200; ++it) {
      p = 0.5 * (p_known + other);
      temp = use_theta ? q * std::pow(p / p0, kappa) : q;
      r = p * a / temp;
      double next = p_known + sign * grav1 * r * dz;
      // a repeat or a two-value cycle (CANOE-82 A1): the face from this r
      bool stop = next == other || next == prev;
      prev = other, other = next;
      if (stop) break;
    }
    TORCH_CHECK(other > 0. && std::isfinite(other), path,
                ": the column reaches p <= 0 at x1 = ", zc,
                "; lower the domain top or raise 'pressure'");
    rho[i] = r, pc[i] = p, tc[i] = temp;
    return other;
  };

  pf[k0] = op->pressure;
  for (int i = k0; i < n; ++i) pf[i + 1] = cell(i, pf[i], +1);
  for (int i = k0 - 1; i >= 0; --i) pf[i] = cell(i, pf[i + 1], -1);

  auto t = [](std::vector<double> const& v) {
    return torch::tensor(v, torch::kFloat64);
  };
  return {t(rho), t(pc), t(tc), t(yv).view({ny, n}), t(pf)};
}

std::pair<torch::Tensor, torch::Tensor> column_slice(
    ReferenceColumn const& col, CoordinateOptionsImpl const& co) {
  TORCH_CHECK(co.nx1() > 1, "reference column: needs more than one x1 cell");
  int f0 = co.ix1() - co.nghost() + co.x1f_ghosts(), nc1 = co.nc1();
  auto cells = torch::cat(
      {torch::stack({col.rho_c, col.pres_c, col.temp_c}), col.yfrac});
  return {cells.narrow(1, f0, nc1).clone(),
          col.pres_f.narrow(0, f0, nc1 + 1).clone()};
}

}  // namespace snap
