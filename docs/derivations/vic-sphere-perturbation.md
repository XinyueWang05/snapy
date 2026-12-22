# Vertical implicit correction on the cubed sphere under `dynamics.perturbation`

R2-4 (#444, CANOE-149/150). This note gives the departure form of the
vertical implicit correction (VIC) on `gnomonic-equiangle` and its metric and
nonorthogonal terms. It also records why `precision: float32` keeps an FP64
column solve on the sphere. It extends lane 5 of the design note
([perturbation-form.md](perturbation-form.md), "Lane 5 — cubed sphere"),
which left the vertical implicit correction out of scope. Code references are
at main `899c6d70e8f02446a47e56688a22d42b55929ae8`. **Hypothesis** marks a
cause that has not been tested.

## 1. The column system

For each radial column the VIC replaces the explicit stage increment
$\Delta u_E$ of $q = (\rho, m_1, m_2, m_3, E)$ by the solution $\delta$ of a
block-tridiagonal system. Scheme 9 solves all five rows; scheme 1 solves
$\rho, m_1, E$ and folds the tangential columns into its right-hand side.

$$\Big(\tfrac{1}{\Delta t} I + \mathcal{D}_r J - \Phi\Big)\,\delta = \tfrac{1}{\Delta t}\Delta u_E,\qquad
(\mathcal{D}_r J\,\delta)_i = \frac{A_{i+1/2}\hat F_{i+1/2}(\delta) - A_{i-1/2}\hat F_{i-1/2}(\delta)}{V_i}$$

$\hat F$ is the Roe-linearized radial flux about the current primitive state
$w$, and $\Phi$ is the gravity Jacobian. With
$\hat F_{i+1/2} = \tfrac12(J_i\delta_i + J_{i+1}\delta_{i+1}) - \tfrac12|A|_{i+1/2}(\delta_{i+1}-\delta_i)$,
the blocks are
([vic_assemble_impl.h#L141-L146](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/implicit/vic_assemble_impl.h#L141-L146)):

$$a_i = \frac{|A|_{i-1/2}A_{i-1/2} + |A|_{i+1/2}A_{i+1/2} + (A_{i+1/2}-A_{i-1/2})J_i}{2V_i} - \Phi + \tfrac{1}{\Delta t}I,\quad
b_i = -\frac{(|A|_{i-1/2}+J_{i-1})A_{i-1/2}}{2V_i},\quad
c_i = -\frac{(|A|_{i+1/2}-J_{i+1})A_{i+1/2}}{2V_i}.$$

The energy row adds the gravitational face work, plus the corrected-potential
rows coupled by Woodbury
([implicit_hydro.cpp#L434](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/implicit/implicit_hydro.cpp#L434)).
These rows keep $E + P$ exact, with

$$P = \sum V\big[\rho\,\phi(r_c) - g_1\langle(r-r_c)^2\rangle\,\partial_r\rho\big],$$

where $r_c$ is the $r^2$-weighted cell centroid
([gravity_work.hpp#L210-L216](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/hydro/gravity_work.hpp#L210-L216)).

### 1.1 Departure form

Under the key the stored rows are $u' = u - \bar u(r)$, where $\bar u$ is
the key's discrete hydrostatic column, fixed in time. So $\delta' = \delta$
and $\Delta u'_E = \Delta u_E$: **the departure increment solves the
total-form system.** The key changes two things.

1. The hydrostatic cancellation happens in the explicit stage (face pressure
   $p'^*$, gravity on $\rho'$), so $\Delta u_E$ arrives small and already
   balanced.
2. The dtypes change. The solve linearizes about the total $w$, which is
   stored in FP32 under the key, and $\Delta u_E$ arrives in the FP32 state
   dtype.

The operator never reads the reference. The reference enters only through
$\Delta u_E$.

### 1.2 Metric and nonorthogonal terms

On `gnomonic-equiangle`, $x_1 = r$, and the panel coordinates meet at an
angle $\theta$, with $\cos\theta$ = `cosine_cell_kj`.

- **Radial metric.** $A_{i\pm1/2} \propto r_{i\pm1/2}^2$ and
  $V_i \propto (r_{i+1/2}^3 - r_{i-1/2}^3)/3$, times the panel's angular
  element. The term $(A_{i+1/2}-A_{i-1/2})J_i/(2V_i)$ is the linearized
  geometric divergence; in the momentum row it is the $2p/r$ shell
  curvature force. It is exactly 0 on Cartesian. On the sphere
  $(A_{i+1/2}-A_{i-1/2})/A \approx 2\Delta r/r$.
- **Frame.** Before the solve, the tangential velocity and increment are
  projected onto a local orthonormal frame: $v_2 \leftarrow v_2 + v_3\cos\theta$
  and $v_3 \leftarrow v_3\sin\theta$
  ([implicit_hydro.cpp#L362-L366](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/implicit/implicit_hydro.cpp#L362-L366)).
  $\sin\theta = \sqrt{1-\cos^2\theta}$ is formed from the FP64 metric
  ([#L250-L252](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/implicit/implicit_hydro.cpp#L250-L252)).
  $\hat r$ is orthogonal to both panel directions, so the radial block does
  not see $\theta$. The tangential rows are advected radially (scheme 9) or
  folded into the right-hand side (scheme 1).
- **Curvature sources** ($v_t^2/r$ in $m_1$, $-v_r v_t/r$ in $m_t$) stay
  explicit in $\Delta u_E$. **Hypothesis:** they are not stiff
  ($|v|/r \sim 10^{-5}\,\mathrm{s^{-1}}$ against
  $c/\Delta r \sim 0.2\,\mathrm{s^{-1}}$ on the test deck).

## 2. Precision policy

On the sphere under the key, `implicit-precision: auto` selects an FP64
column solve
([meshblock.cpp#L45-L47](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/mesh/meshblock.cpp#L45-L47)).
The FP32 primitives are widened into it
([hydro.cpp#L544](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/hydro/hydro.cpp#L544)),
and the areas and volumes follow the solve dtype
([gravity_work.hpp#L328-L329](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/hydro/gravity_work.hpp#L328-L329)).
An FP32 solve stays refused off Cartesian
([hydro.cpp#L527-L531](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/hydro/hydro.cpp#L527-L531)).
The per-column FP64 retry exists only behind an FP32 solve
([#L552](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/hydro/hydro.cpp#L552)),
so it does not apply on the sphere. A failed FP64 column still raises the
redo ([#L564](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/hydro/hydro.cpp#L564)).

With $u_{32} = 2^{-24}$, $r = 6.371\times10^6$ m and $\Delta r = 1500$ m:

| term | FP64 solve (policy) | FP32 solve (refused) |
|---|---|---|
| $w$ the Jacobians are formed from (FP32 under the key) | relative $u_{32}$ in the coefficients | same |
| $\Delta u_E$ from the FP32 stage | carries the stage rounding; consistent with the measured error (§3), not isolated | narrowed, with the rounding added back afterwards ([hydro.cpp#L537-L541](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/hydro/hydro.cpp#L537-L541), [#L572](https://github.com/chengcli/snapy/blob/899c6d70e8f02446a47e56688a22d42b55929ae8/src/hydro/hydro.cpp#L572)) |
| $A_{i+1/2}-A_{i-1/2}$ in $a_i$ | harmless | **Hypothesis H1:** two FP32 areas that differ by $2\Delta r/r \approx 4.7\times10^{-4}$ leave a relative error of about $2u_{32}\,r/(2\Delta r) \approx 2.5\times10^{-4}$ in the difference |
| $V_i$, face-work and corrected-potential rows | harmless | relative $u_{32}$; formed from FP64 $x_1$ differences, so no cancellation |
| frame projection | harmless | $u_{32}\lvert v\rvert$ moves between the tangential rows |

## 3. Measured

Test: `tests/test_vic_sphere_fp32.py`. The deck is the lane-5 sphere deck
(six panels, $8\times8\times16$ over 24 km, 250 K isothermal, HLLC/WENO5,
reflecting radial walls) with dt = 20 s, so the vertical acoustic Courant
number is about 4. A $10^{-3}$ pressure pulse sits on panel 1, and the run
is 20 steps. P32 (`precision: float32`, `implicit-precision: auto`) is
compared with P64 (`precision: float64`).

Gate, from #419 ("Dry moving flow and closed-domain budgets"):
- relative L2 ≤ 2e-4 and normalized L∞ ≤ 1e-3 per field;
- mass and $E+P$ residuals ≤ 1e-6 per step and ≤ 1e-5 over the window,
  normalized by the initial totals.

Build: main's `src/`, CUDA source build, torch 2.10.0+cu128, nvcc 12.9.86,
kintera 2.7.4, Quadro RTX 4000.

| case | worst rel. L2 | worst norm. L∞ | P32 mass / step | P32 $E+P$ / step (P64) |
|---|---|---|---|---|
| dry VIC 9, CPU / CUDA | 6.2e-7 / 6.6e-7 | 2.0e-6 | 1.1e-14 / 1.9e-14 | 4.1e-14 / 4.8e-14 (3.3e-14) |
| dry VIC 1, CPU / CUDA | 8.1e-7 / 6.3e-7 | 2.6e-6 / 2.1e-6 | 9.2e-15 / 1.7e-14 | 4.3e-14 / 4.7e-14 (3.3e-14) |
| moist VIC 9, CPU / CUDA | 1.2e-5 / 1.16e-5 ($\rho u_1$) | 1.9e-5 / 2.1e-5 | 1.5e-11 / 1.6e-11 | 2.3e-7 (2.3e-7) |
| two ranks, VIC 9, Gloo (CPU) / UCX (2 GPUs) | 6.2e-7 / 6.6e-7 | 2.0e-6 | 1.1e-14 / 1.9e-14 | 4.1e-14 / 4.8e-14 |

- **Two ranks.** P32 on two ranks (three panels each) is bitwise equal to
  P32 in one process, on both backends.
- **Moist energy.** The moist $E+P$ residual (2.3e-7) passes the gate but is
  identical in P64, so it does not come from precision; its source in the
  moist path has not been isolated.
- **Longer run.** Over 100 steps the dry worst rel. L2 is ≤ 5.3e-7.

### 3.1 Why the FP32 solve stays refused

Mutant: `auto` keeps the FP32 solve on the sphere and the guard admits
`gnomonic-equiangle` (local, not committed). The unchanged test fails on
CPU and CUDA in the dry VIC 9, moist and two-rank cases. On CPU, dry VIC 9
gives rel. L2:
- $E'$ 3.45e-4;
- $\rho u_3$ 2.8e-4;
- $\rho'$ 2.5e-4;
- $\rho u_2$ 2.4e-4.

Moist VIC 9 reaches $\rho u_2$ 5.3e-3. Dry VIC 1 passes. Budgets stay within
the gate, so it is the field scores that catch the mutant.

Radius scan of the FP32 solve (dry VIC 9, worst rel. L2, CPU / CUDA):

| $R$ (m) | H1 estimate | FP32 solve | FP64-solve control |
|---|---|---|---|
| 6.371e5 | 2.5e-5 | 1.4e-4 / 7.7e-5 | 2.5e-7 |
| 6.371e6 | 2.5e-4 | 3.45e-4 / 3.42e-4 (fail) | 2.7e-7 |
| 6.371e7 | 2.5e-3 | 8.1e-3 / 3.5e-3 (fail) | 6.4e-4 on $\rho u_1$ (fail) |

The error grows with $R$, as H1 predicts in direction. It grows only
2.4× between the first two radii, however, against H1's 10×. **H1 is
unproven.** Testing it means an FP32 solve with $\Delta A$ formed in FP64,
which has not been run.

At $R = 6.371\times10^7$ the explicit run (VIC off, dt = 2 s, 200 steps)
already drifts: $\rho u_1$ rel. L2 1.2e-4, against 2.6e-6 at Earth
radius. **Hypothesis H3 (untested):** FP32 radial geometry in the explicit
stage is the source at large radius. This is outside the VIC.
