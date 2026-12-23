# r479-gpu-probe: booked wall totals of the hydro and FP64 tracer registers (snapy#479)

A standalone gtest probe. It is not registered in the snapy build or tests.

- `probe_gpu.cpp` sha256: `c68dfa2f350077bc235fde4a4d54f9c8d6009c7ee8154112e3e877cba4f75540`
- This is the exact file that was built and run.

## Flags

| flag | use |
|---|---|
| `-DCAND_C` | at the #479 fix head (C+W: one wall batch per register). Omit at main. |
| `-DPROBE_DEVICE=torch::kCPU` | for the CPU run. The default is CUDA. |

## Build

The probe uses the compile and link line of the build's `test_prescribed_after_sources.release` target, with the source, object and output swapped. Placeholders:
- `<snapy source>`, `<snapy build>`: the snapy checkout and its CMake build
- `<libtorch>`: the torch package
- `<kintera install>`: kintera 2.7.8
- `<pyharp install>`, `<pydisort install>`, `<pinc install>`, `<commux install>`: those packages
- `<cuda>`: CUDA 12.9
- `<dir>`: where `probe_gpu.cpp` is

The commands below are from a Ninja CUDA build on Linux, run from `<snapy build>`. Get your own with:
- `ninja -t commands tests/CMakeFiles/test_prescribed_after_sources.release.dir/test_prescribed_after_sources.cpp.o`
- `ninja -t commands tests/test_prescribed_after_sources.release`

Compile:
```bash
/usr/bin/c++ -DHAVE_AVX2_CPU_DEFINITION=1 -DHAVE_AVX512_CPU_DEFINITION=1 -DYAML_CPP_STATIC_DEFINE -D_GLIBCXX_USE_CXX11_ABI=1 -I<snapy build>/_deps/fmt-src -I<snapy build>/_deps/gtest-src -I<snapy build>/_deps/gtest-src/include -I<snapy build>/_deps/yaml-cpp-src -I<snapy build>/_deps/yaml-cpp-src/include -I<snapy build>/_deps/eigen-src -I<snapy build> -I<kintera install> -I<snapy source>/src/.. -I<pyharp install> -I<libtorch>/include -I<libtorch>/include/torch/csrc/api/include -I<snapy build>/_deps/fmt-src/include -isystem <snapy build>/_deps/gtest-src/googletest/include -isystem <commux install>/include -isystem <cuda>/targets/x86_64-linux/include -isystem <snapy build>/_deps/gtest-src/googletest -O3 -funroll-loops -funroll-all-loops -fstrict-aliasing -std=c++17 -fPIE -O3 -funroll-loops -funroll-all-loops -fstrict-aliasing -o probe_gpu.o -DCAND_C -c <dir>/probe_gpu.cpp
```

Link:
```bash
/usr/bin/c++ -O3 -funroll-loops -funroll-all-loops -fstrict-aliasing -Wl,--no-as-needed probe_gpu.o -o probe_gpu -L<pyharp install>.libs -Wl,-rpath,<pyharp install>.libs:<snapy build>/lib:<pydisort install>/lib:<pyharp install>/lib:<kintera install>/lib:<pinc install>/lib:<libtorch>/lib:<commux install>/lib:<cuda>/targets/x86_64-linux/lib  <snapy build>/lib/libsnap_release.so  <snapy build>/lib/libsnap_cuda_release.so  <snapy build>/lib/libgtest_main.a  <pydisort install>/lib/libdisort_release.so  <pyharp install>/lib/libharp_release.so  <kintera install>/lib/libkintera_release.so  /lib64/libnetcdf.so  <pinc install>/lib/libpinc.so  <libtorch>/lib/libtorch.so  <libtorch>/lib/libtorch_cpu.so  <libtorch>/lib/libc10.so  <snapy build>/lib/libfmt.a  <snapy build>/lib/libyaml-cpp.a  <commux install>/lib/libcommux.so  <commux install>/lib/libcommux_cuda.so  <cuda>/targets/x86_64-linux/lib/libcudart.so  <cuda>/lib64/libcudart_static.a  -ldl  /usr/lib64/librt.a  <kintera install>/lib/libkintera_cuda_release.so  <libtorch>/lib/libtorch_cuda.so  <libtorch>/lib/libc10_cuda.so  <snapy build>/lib/libgtest.a
```

For a CPU-only build tree, use that tree's flags and link line, and add `-DPROBE_DEVICE=torch::kCPU`.

## Run

```bash
cd <snapy build>/tests
LD_LIBRARY_PATH=<kintera install>/lib CUDA_VISIBLE_DEVICES=0 <dir>/probe_gpu
```

The `DEV` lines print the device and dtype of the state and of both registers' booked amounts.

## Settings

Both tests use a deck built in code:
- Cartesian, 32×4×1 cells, nghost 3
- dry ideal-moist gas, weno5, lmars, rk3
- reflecting x1 walls
- FP32 perturbation key on: precision float32, reference column at θ = 300 K
- one tracer, FP64 by default

The two totals come from two different runs:
- **Hydro, `Probe.full_stage`:** the normal block path. One `forward(v, 0.25, 0)`, which is one rk3 stage 0 with dt 0.25. A test source posts unit energy flux on every x1 face. Run with the limiter on and with it off. Analytic value: −A·dt = −2000.
- **Tracer, `Probe.block_registers_manual_stage`:** stages driven by hand. Limiter off; 3 steps, each running stage 0: every x1 face row is set to 1/3, then the walls are prescribed and flushed, then `end_stage(1.)`. Analytic value: −(1/3)·8000 = −2666.6666666666665 in FP64.

## Measured totals

| build | device | hydro (FP32) | rel | tracer | dtype | rel |
|---|---|---|---|---|---|---|
| caab0612 + C+W diff sha256 691fc701…, `-DCAND_C` | CUDA | −1999.9915771484375 | −4.211e-6 | −2666.6666666666661 | Double | −1.705e-16 |
| same | CPU | −1999.990234375 | −4.883e-6 | −2666.6666666666661 | Double | −1.705e-16 |
| main 29df4491, CPU build, no `-DCAND_C` | CPU | −1999.990234375 | −4.883e-6 | −2666.667236328125 | Float | +2.136e-7 |

## The lines guarded by CAND_C

Lines 148–152 of `probe_gpu.cpp`:

```cpp
148 #ifdef CAND_C
149       auto bs = std::make_shared<WallBatch>();
150 #else
151       auto bs = bh;
152 #endif
```

The probe never refers to snapy's batch members by name; it builds its own WallBatch objects in the manual test. So Jiachen's names (`_tracer_batch`, `"tracer_batch"`) need no edit here.

What differs in Jiachen's C+W is *when* the tracer gets its own batch: only when the FP32 key is on and the tracer dtype differs from the flux dtype. Otherwise it shares the hydro batch. To mirror that wiring when Jiachen's version is committed, replace lines 148–152 with this line. **This edit has not been built or run.**

```cpp
      auto bs = (key && std::string(tr) == "auto") ? std::make_shared<WallBatch>() : bh;
```

`Probe.full_stage` uses the block's own wiring, so it needs no edit for either version.
