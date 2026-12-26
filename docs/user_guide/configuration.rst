Configuration
=============

Snapy simulations are configured using YAML files that specify mesh parameters, time integration settings, physical models, and output options.

Basic Configuration
-------------------

A minimal configuration file looks like this:

.. code-block:: yaml

    mesh:
      nx1: 100        # Grid points in x1 direction
      nx2: 100        # Grid points in x2 direction
      nx3: 1          # Grid points in x3 direction (1 for 2D)
      x1min: 0.0      # Domain minimum in x1
      x1max: 1.0      # Domain maximum in x1
      x2min: 0.0      # Domain minimum in x2
      x2max: 1.0      # Domain maximum in x2

    time:
      cfl: 0.8        # CFL number for time step control
      tlim: 1.0       # Simulation end time

    dynamics:
      equation-of-state: {type: ideal-gas, gammad: 1.4, weight: 0.029}
      riemann-solver: {type: hllc}

    output:
      dt: 0.1         # Output interval

Mesh Configuration
------------------

The mesh section defines the computational domain:

.. code-block:: yaml

    mesh:
      # Grid dimensions
      nx1: 100
      nx2: 100
      nx3: 50

      # Domain extent
      x1min: 0.0
      x1max: 10.0
      x2min: 0.0
      x2max: 10.0
      x3min: 0.0
      x3max: 5.0

      # Boundary conditions
      bc_x1: periodic
      bc_x2: periodic
      bc_x3: outflow

Coordinate Systems
~~~~~~~~~~~~~~~~~~

Snapy supports multiple coordinate systems:

* **Cartesian**: Standard rectangular coordinates
* **Cylindrical**: (r, θ, z) coordinates
* **Spherical**: (r, θ, φ) coordinates

.. code-block:: yaml

    coordinate:
      type: cartesian  # or cylindrical, spherical

Time Integration
----------------

Configure time stepping and integration schemes:

.. code-block:: yaml

    time:
      cfl: 0.8              # CFL number (0 < CFL < 1)
      tlim: 100.0           # Simulation end time
      nlim: 10000           # Maximum number of steps
      integrator: rk3       # Integration scheme (rk2, rk3, rk4)

Hydrodynamics
-------------

FP32 perturbations use the ``ideal-moist`` equation of state with ``hllc``
or ``lmars``. The following fragment selects LMARS for a Cartesian atmosphere
with a constant dry potential temperature of 300 K. Specify the species and
thermodynamic constants separately, as in ``examples/bryan_perturbation.yaml``.

.. code-block:: yaml

    dynamics:
      perturbation: true
      precision: float32
      reference-column: {pressure: 100000.0, potential-temperature: [300.0]}
      equation-of-state: {type: ideal-moist}
      riemann-solver: {type: lmars}
      reconstruct:
        vertical: {type: weno5, scale: false, shock: false}
        horizontal: {type: weno5, scale: false, shock: false}
    forcing:
      const-gravity: {grav1: -9.81}

Either direction can also use ``wenoz``. Leave ``anomaly`` and
``perturbation-flux`` unset when using ``perturbation: true``.
The separate ``anomaly: true`` and ``perturbation-flux: true`` combination
requires HLLC.
See :ref:`acoustic-filter` for the optional RK3 correction and its use
with vertical implicit integration, diffusion, sedimentation and tracers.

Physical Forcing
----------------

Set constant gravity and rotation under ``forcing``. Vertical gravity uses
the mass flux through cell faces to compute its work in the energy equation.

.. code-block:: yaml

    forcing:
      const-gravity:
        grav1: -9.81        # Downward acceleration along x1
      coriolis:
        omega1: 7.27e-5     # Rotation about x1 (rad/s)

When migrating older decks, delete ``gravity-work`` and ``gravity-work-fixer``
from ``const-gravity``. Both are rejected as unknown keys.

Add constant isotropic viscosity and heat conduction on a Cartesian mesh:

.. code-block:: yaml

    forcing:
      diffusion:
        nu_iso: 0.0         # Kinematic viscosity, or dynamic viscosity mu if dynamic
        kappa_iso: 0.0      # Thermal diffusivity (length^2 / time), or conductivity k if dynamic
        dynamic: false      # Read the two above as DYNAMIC coefficients
        nu_scale_x1:        # optional x1 profile multiplying nu_iso
          x1: [0., 5.e4, 1.e5]
          scale: [1., 10., 100.]
        kappa_scale_x1:     # optional x1 profile multiplying kappa_iso
          x1: [0., 1.e5]
          scale: [1., 10.]

Diffusion is integrated explicitly and contributes a parabolic time-step
limit, which uses the largest scale of each profile. Curved coordinates and
anisotropic coefficients are not supported.

``nu_scale_x1`` and ``kappa_scale_x1`` multiply the kinematic coefficients by
a profile in the x1 coordinate: a table of x1 knots (strictly increasing, at
least two) and scale values (finite, strictly positive), linear between knots
and held beyond the ends, interpolated onto each block's cell centres. The
table works with any number of blocks along x1. A profile is refused with
``dynamic: true``. From Python the same table is the ``(2, n)`` tensor
``nu_scale_x1_table``; a per-cell tensor ``nu_scale_x1`` (one value per x1
cell of the block, ghosts included) is accepted only when a single block
spans x1. Either must be set before the MeshBlock is built.

With ``dynamic: false`` (the default) the coefficients are kinematic: the
viscous flux carries the face-averaged density and heat conduction uses the
energy flux ``-rho * cv * kappa_iso * grad(T)``, where ``cv`` is the local
mixture specific heat supplied by the equation of state. An EOS without a
positive reference specific heat at constant volume cannot enable heat
conduction.

With ``dynamic: true`` the same two numbers are read as the dynamic viscosity
``mu`` and the conductivity ``k``: the fluxes are ``-mu * stress`` and
``-k * grad(T)`` with no face density, and the time-step bound uses
``mu / rho_min`` and ``k / (rho_min * cv)``.

Implicit Correction
-------------------

To treat the vertical (x1) direction implicitly, which removes its acoustic
time-step bound, set an implicit scheme under ``integration``:

.. code-block:: yaml

    integration:
      implicit-scheme: 1          # 0 none, 1 vic-partial, 9 vic-full
      implicit-advection-cfl: 1.0 # optional, > 0: advective bound in x1
      shear-cfl: 0.0              # optional, >= 0; 0 switches it off
      vic-net-flux: off           # net-flux solve; only off is implemented

See :class:`~snapy.ImplicitOptions` for what each key does.

Output Configuration
--------------------

Control simulation output:

.. code-block:: yaml

    output:
      # Basic output settings
      dt: 0.1               # Output interval
      format: netcdf        # Output format (netcdf, hdf5)

      # Variables to output
      variables:
        - density
        - velocity
        - pressure
        - temperature

      # Output file settings
      basename: simulation
      directory: output/

Advanced Output
~~~~~~~~~~~~~~~

Configure multiple output streams:

.. code-block:: yaml

    output:
      streams:
        - id: 1
          dt: 0.1
          variables: [density, velocity, pressure]

        - id: 2
          dt: 1.0
          variables: [temperature, energy]

        - id: 3
          dt: 10.0
          variables: [diagnostics]

Loading Configuration
---------------------

Load configuration in Python:

.. code-block:: python

    import snapy

    # Load from YAML file
    options = snapy.MeshBlockOptions.from_yaml("config.yaml")

    # Create mesh block
    block = snapy.MeshBlock(options)

You can also configure individual components:

.. code-block:: python

    # Configure hydrodynamics
    hydro_opts = snapy.HydroOptions.from_yaml("config.yaml")
    hydro_opts.riemann().type("hllc")
    hydro_opts.eos().gamma(1.4)

    # Configure EOS separately
    eos_opts = snapy.EquationOfStateOptions()
    eos_opts.type("ideal")
    eos_opts.gamma(1.4)
    hydro_opts.eos(eos_opts)


Vertical implicit correction with embedded boundaries
-----------------------------------------------------

For a static Cartesian embedded boundary, set ``integration.implicit-scheme``
to ``1`` for the three-variable vertical implicit correction or ``9`` for
the five-variable correction. Supply the cut-cell geometry before initialization.
The vertical direction must have reflecting lower and upper boundaries and
must fit on one block. Use HLLC or LMARS. For the Cartesian gravity
configuration described in :doc:`../api/boundary` (ideal-gas, ideal-moist or
moist-mixture), both schemes accept constant vertical gravity. The implicit solve uses the fluid centroid and
open-face heights to compute the gravitational work of the mass it moves.
For the Agnesi mountain-wave example, set ``x1-outer: reflecting`` under
``boundary-condition.external`` and select the scheme under ``integration``.

The column solve uses each open horizontal face area and the fluid volume in
each cell. A closed face divides the column into independent fluid segments.
At a stationary slip facet the wall Riemann pressure contributes momentum
along the outward facet area vector. Its linearization freezes the wall
reconstruction offsets, mixture composition, and heat-capacity ratio during
the stage. The wall transfers zero mass and energy. The partial scheme
applies the transverse wall impulse to the two momenta outside its solve.
Weighted state redistribution acts once on the combined explicit and implicit
transport increment before the Runge--Kutta update.
