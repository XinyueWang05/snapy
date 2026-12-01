// (xs copy: HAVE_EXEC guards APIs absent at 3c891cb; cg copy: CHEM=1 registers chemistry; prints execution_report)
// Eager multi-block cubed-sphere moist benchmark (jupiter_gcm-style deck).
// usage: gcm_bench deck.yaml nwarm ntimed dt out_prefix
// Times each cycle (sync before/after), writes per-cycle ms to
// out_prefix.r<rank>.times and the final hydro_u of each block as raw
// bytes to out_prefix.r<rank>.b<i>.bin
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <yaml-cpp/yaml.h>
#include <torch/cuda.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cuda_runtime.h>
#include <kintera/constants.h>
#include <kintera/thermo/thermo.hpp>
#include <kintera/kinetics/kinetics.hpp>
#include <cstdlib>
#include <snap/mesh/mesh.hpp>
#include <snap/mesh/meshblock.hpp>
#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

using namespace snap;

static void sync_all() { c10::cuda::device_synchronize(); }

int main(int argc, char** argv) {
  TORCH_CHECK(argc == 6, "usage: gcm_bench deck nwarm ntimed dt out_prefix");
  torch::set_num_threads(1);
  torch::set_num_interop_threads(1);
  std::string infile = argv[1];
  int nwarm = std::stoi(argv[2]), ntimed = std::stoi(argv[3]);
  double dt_fixed = std::stod(argv[4]);
  std::string prefix = argv[5];

  auto config = YAML::LoadFile(infile);
  auto Ps = config["problem"]["Ps"].as<double>(1.e5);
  auto Ts = config["problem"]["Ts"].as<double>(300.);
  auto Tmin = config["problem"]["Tmin"].as<double>(200.);
  auto grav = -config["forcing"]["const-gravity"]["grav1"].as<double>();

  auto opts = MeshOptionsImpl::from_yaml(infile);
  int local_rank = opts->block()->layout()->local_rank();
  torch::Device device(torch::kCUDA, local_rank);
  c10::cuda::set_device(local_rank);
  opts->block()->layout()->device("cuda").device_id(local_rank);
  auto mesh = Mesh(opts);
  int nb = mesh->blocks.size();
  MeshVariables vars(nb);

  // one radial column (CPU, FP64), identical for every block
  auto b0 = mesh->blocks[0];
  auto pcoord = b0->pcoord;
  auto peos = b0->phydro->peos;
  auto m = b0->named_modules()["hydro.eos.thermo"];
  auto thermo_y = std::dynamic_pointer_cast<kintera::ThermoYImpl>(m);
  int nc3 = pcoord->x3v.size(0), nc2 = pcoord->x2v.size(0),
      nc1 = pcoord->x1v.size(0);
  int ny = thermo_y->options->species().size() - 1;
  int nvar = peos->nvar();
  kintera::ThermoX thermo_x(thermo_y->options);
  thermo_x->to(torch::kCPU);
  auto cpu = torch::TensorOptions().dtype(torch::kDouble);
  auto temp = Ts * torch::ones({1, 1}, cpu);
  auto pres = Ps * torch::ones({1, 1}, cpu);
  auto xfrac = torch::zeros({1, 1, 1 + ny}, cpu);
  for (int i = 1; i <= ny; ++i) {
    auto name = thermo_y->options->species()[i];
    xfrac.select(2, i) = config["problem"]["x" + name].as<double>(0.);
  }
  xfrac.select(2, 0) = 1. - xfrac.narrow(-1, 1, ny).sum(-1);
  auto x1v = pcoord->x1v.cpu(), dx1f = pcoord->dx1f.cpu(),
       dx1v = pcoord->dx1v.cpu();
  int il = pcoord->il(), iu = pcoord->iu();
  auto col = torch::zeros({nvar, 1, 1, nc1}, cpu);
  double dz = dx1f[il].item<double>();
  thermo_x->extrapolate_dz(temp, pres, xfrac,
                           kintera::ExtrapOptions().dz(dz / 2.).grav(grav).ds_dz(0.));
  int i = il;
  for (; i <= iu; ++i) {
    auto conc = thermo_x->compute("TPX->V", {temp, pres, xfrac});
    col[IPR].select(2, i) = pres;
    col[IDN].select(2, i) = thermo_x->compute("V->D", {conc});
    col.narrow(0, ICY, ny).select(3, i) = thermo_x->compute("X->Y", {xfrac});
    if ((temp < Tmin).any().item<bool>()) break;
    dz = dx1v[i + 1].item<double>();
    thermo_x->extrapolate_dz(temp, pres, xfrac,
                             kintera::ExtrapOptions().dz(dz).grav(grav).ds_dz(0.));
  }
  for (; i <= iu; ++i) {
    auto mu = (thermo_x->mu * xfrac).sum(-1);
    dz = dx1v[i].item<double>();
    pres *= exp(-grav * mu * dz / (kintera::constants::Rgas * temp));
    auto conc = thermo_x->compute("TPX->V", {temp, pres, xfrac});
    col[IPR].select(2, i) = pres;
    col[IDN].select(2, i) = thermo_x->compute("V->D", {conc});
    col.narrow(0, ICY, ny).select(3, i) = thermo_x->compute("X->Y", {xfrac});
  }

  for (int ib = 0; ib < nb; ++ib) {
    auto b = mesh->blocks[ib];
    auto dev = device;
    auto w = col.expand({nvar, nc3, nc2, nc1}).clone();
    // deterministic noise per global block id
    auto gen = at::detail::createCPUGenerator(1234 + b->options->layout()->rank());
    w[IVY] += 0.01 * at::rand({nc3, nc2, nc1}, gen, cpu);
    w[IVZ] += 0.01 * at::rand({nc3, nc2, nc1}, gen, cpu);
    vars[ib]["hydro_w"] = w.to(dev);
  }
  mesh->to(device);
#ifdef HAVE_EXEC
  if (std::getenv("CHEM") && std::string(std::getenv("CHEM")) == "1")
    mesh->set_chemistry(*kintera::KineticsOptionsImpl::from_yaml(infile));
#endif
  mesh->initialize(vars);
  sync_all();

  int rank = b0->options->layout()->process_rank();
  if (dt_fixed < 0.) {
    double dtm = mesh->max_time_step(vars);
    std::printf("rank %d max_time_step %.17g\n", rank, dtm);
    dt_fixed = -dt_fixed * dtm;
  }
  std::printf("rank %d dt %.17g\n", rank, dt_fixed);
  int nredo = 0;
  std::vector<double> ms;
  int nstage = b0->pintg->stages.size();
  for (int cycle = 1; cycle <= nwarm + ntimed; ++cycle) {
    sync_all();
#ifdef USE_NVTX
    if (cycle == nwarm + 1) nvtxRangePushA("timed");
#endif
    auto t0 = std::chrono::steady_clock::now();
    double dt = dt_fixed;
    mesh->set_cycle(cycle);
    for (;;) {
      for (int s = 0; s < nstage; ++s) mesh->forward(vars, dt, s);
      int redo = mesh->check_redo(vars);
      TORCH_CHECK(redo >= 0, "step retry limit");
      if (redo == 0) break;
      ++nredo;
      dt *= .5;
    }
    sync_all();
    auto t1 = std::chrono::steady_clock::now();
    if (cycle > nwarm)
      ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
#ifdef USE_NVTX
  nvtxRangePop();
#endif
  {
    std::ofstream f(prefix + ".r" + std::to_string(rank) + ".times");
    f.precision(9);
    for (auto x : ms) f << x << "\n";
    size_t freeb = 0, totb = 0;
    cudaMemGetInfo(&freeb, &totb);
    f << "# redo " << nredo << " blocks " << nb << " dt " << dt_fixed
      << " usedMiB " << (totb - freeb) / 1048576 << "\n";
  }
  for (int ib = 0; ib < nb; ++ib) {
    auto u = vars[ib]["hydro_u"].cpu().contiguous();
    std::ofstream f(prefix + ".r" + std::to_string(rank) + ".b" +
                        std::to_string(ib) + ".bin",
                    std::ios::binary);
    f.write(reinterpret_cast<char const*>(u.data_ptr()), u.nbytes());
  }
#ifdef HAVE_EXEC
  for (auto const& [k, v] : mesh->execution_report())
    std::printf("rank %d exec %s %lld\n", rank, k.c_str(), (long long)v);
#endif
  std::vector<double> s = ms;
  std::sort(s.begin(), s.end());
  if (!s.empty())
    std::printf("rank %d blocks %d cycles %zu redo %d min %.3f med %.3f ms\n",
                rank, nb, s.size(), nredo, s.front(), s[s.size() / 2]);
  return 0;
}
