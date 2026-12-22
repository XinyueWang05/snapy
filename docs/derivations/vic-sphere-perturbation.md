# Vertical implicit correction on the cubed sphere under `dynamics.perturbation`

R2-4 (#444). This note extends lane 5 of
[perturbation-form.md](perturbation-form.md), which left the vertical
implicit correction (VIC) out of scope. Test:
`tests/test_vic_sphere_fp32.py`. **Hypothesis** marks a cause that has not
been tested.

## The column system

For each radial column, the VIC replaces the explicit stage increment
$\Delta u_E$ by the solution $\delta$ of

$$\Big(\tfrac{1}{\Delta t} I + \mathcal{D}_r J - \Phi\Big)\delta = \tfrac{1}{\Delta t}\Delta u_E,\qquad
(\mathcal{D}_r J\delta)_i = \frac{A_{i+1/2}\hat F_{i+1/2} - A_{i-1/2}\hat F_{i-1/2}}{V_i}.$$

Here $\hat F$ is the Roe-linearized radial flux about the total primitive
state $w$, and $\Phi$ is the gravity Jacobian. The diagonal block
(`src/implicit/vic_assemble_impl.h`) is

$$a_i = \frac{|A|_{i-1/2}A_{i-1/2} + |A|_{i+1/2}A_{i+1/2} + (A_{i+1/2}-A_{i-1/2})J_i}{2V_i} - \Phi + \tfrac{1}{\Delta t}I.$$

The energy row books the corrected-potential work, which keeps $E + P$
exact for
$P = \sum V[\rho\,\phi(r_c) - g_1\langle(r-r_c)^2\rangle\partial_r\rho]$,
where $r_c$ is the $r^2$ centroid (`src/hydro/gravity_work.hpp`) and $\rho$
is the gas density: dry air plus all water, vapour and condensate.

**Departure form.** The stored rows are $u' = u - \bar u(r)$, and the
reference $\bar u$ is fixed in time. So $\delta' = \delta$, and the
departure increment solves the total-form system. The hydrostatic
cancellation happens in the explicit stage, so $\Delta u_E$ arrives small;
the operator itself never reads the reference.

**Metric.** On `gnomonic-equiangle`, $x_1 = r$, with
$A \propto r^2$ and $V \propto \Delta(r^3)/3$. The term
$(A_{i+1/2}-A_{i-1/2})J_i/(2V_i)$ is the linearized shell divergence; in
the momentum row it is the $2p/r$ curvature force. It vanishes on
Cartesian. On the sphere $(A_{i+1/2}-A_{i-1/2})/A \approx 2\Delta r/r$.

**Nonorthogonal frame.** The panel coordinates meet at angle $\theta$.
Before the solve, the tangential velocity and increment are projected onto
an orthonormal frame:

$$v_2 \leftarrow v_2 + v_3\cos\theta,\qquad v_3 \leftarrow v_3\sin\theta,$$

with $\sin\theta = \sqrt{1-\cos^2\theta}$ formed from the FP64 metric
(`src/implicit/implicit_hydro.cpp`). $\hat r$ is orthogonal to both panel
directions, so the radial block does not depend on $\theta$.

The curvature sources $v_t^2/r$ and $v_r v_t/r$ stay explicit.
**Hypothesis:** they are not stiff, since $|v|/r \ll c/\Delta r$.

**Budgets.** On the dry test deck, mass and $E+P$ close to about
$10^{-14}$ per step in FP32. On the moist deck (vapour and cloud), mass
closes to about $1.5\times10^{-11}$ per step in FP32. $E+P$ leaves about
$2\times10^{-7}$ per step, the same in FP64, which is within the #419 limit of
$10^{-6}$. With the VIC off, the moist $E+P$ closes to round-off. The
residual also falls with $\Delta t$ and $\Delta r$, so it comes from the VIC
step on moist columns and not from precision. **Hypothesis:** the VIC
books the water's share of the gravity work less exactly than the dry air's;
this has not been isolated.

## Precision policy

Under the key with `precision: float32`, `implicit-precision: auto` selects
an FP64 column solve on the sphere (`MeshBlockImpl::_reset_policy`). The
FP32 primitives are widened into it, and the areas and volumes follow the
solve dtype.

An FP32 column solve is refused off Cartesian (`HydroImpl::_apply_implicit_correction`).
The FP64 per-column retry follows only an FP32 solve, so it never runs on
the sphere. A failed FP64 column still asks for a redo.

**Why the FP32 solve is refused.** It was forced on locally, with the guard
relaxed. On the test deck ($r = 6.371\times10^6$ m, $\Delta r = 1.5$ km) it
misses the #419 gate: $E'$ relative $L_2$ is $3.45\times10^{-4}$, against
the limit of $2\times10^{-4}$. Its error grows with planet radius.

**Hypothesis (H1):** the cause is the area difference in $a_i$. Two FP32
areas differ by only $2\Delta r/r \approx 4.7\times10^{-4}$, so their
difference carries a relative error of about
$u_{32}\,r/\Delta r \approx 2.5\times10^{-4}$. The growth with $r$ fits H1
in direction but not in rate, and an FP32 solve with $\Delta A$ formed in
FP64 has not been tried.
