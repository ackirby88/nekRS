# nekRS in the WAKE3D overset driver

`libnekrs-wake3d.so` (near-body) and `libnekrs-wake3d-offbody.so` (off-body) are flow
solver libraries for `wake3d.mpi`, next to NSU3D's and dg4est's. They are built from the
same sources (`src/wake3d`); WAKE3D recognizes the off-body solver by one more function,
`driver_interface_bounding_box_intersection`. Use the library of the group's role:

```
off_body_group: 0
number_fields: 5
number_solver_so_files: 2
so0: libs/libdg4est3d.so
so1: libs/libnekrs-wake3d.so
number_groups: 2
group0: 0 64
group1: 1 4          # one rank per GPU
```

Each group runs in its directory `group<N>`, which holds the nekRS case (`.par`, `.re2`,
`.udf`, `.usr`) and `input.nekrs`. nekRS' output is in `log.nekrs` there.
`examples/wake3d/setup_case.py` writes complete cases for both roles.

nekRS can be the solver of both groups: use one library per role. Do not set
`NEKRS_CACHE_DIR` then: the groups would compile into the same directory at the same time.
By default each has its own, `group<N>/.cache`. With `device_id: LOCAL-RANK` ranks are
counted within the group, so that the groups share the GPUs of a node.

## input.nekrs

`key: value`, text after `#` is a comment.

| key | default | |
|---|---|---|
| `casename` | required | name of the `.par` file |
| `wake3d_dt` | required | time between two exchanges, in the units of the other solvers (dg4est's `wake3d_dt`) |
| `mach`, `density`, `pressure` | required | free stream, in the units of the other solvers: dg4est `density: 1`, `pressure: 0.714286`; NSU3D 1 and 1 |
| `gamma` | 1.4 | |
| `backend`, `device_id` | nekRS' | as `--backend`, `--device-id` of `nekrs` |
| `density_model` | `isentropic` | the density sent to the other solvers: from the pressure, or `constant` |
| `pressure_level` | `auto` | `match`: shift the pressure by a constant so that it agrees on average with the received one; `fixed`: do not; `auto`: `match` if the case has no outflow |
| `receptor_penalty` | 100 | strength of the forcing in receptor elements, in units of 1/dt |
| `receptor_soft` | 0 | > 0: force receptor elements softly, at this times (speed of sound / element size), without the penalty. Use 1 when nekRS is the off-body solver of a compressible near-body solver: the default forcing is unstable there. Leave it off with nekRS in both groups |
| `receptor_extrapolation` | 0 | 1: extrapolate received values linearly in time. More accurate for a vortex, **unstable for the cylinder**, also on a fixed mesh |
| `wall_boundaries`, `overset_boundaries` | by type | boundary ids; default: `zeroDirichlet`, and `int` |
| `log_file` | `log.nekrs` | |

### Donor only, and atmospheric boundary layers

`receive: 0` (default 1): nekRS takes nothing back from WAKE3D. It registers no wall or outer nodes and
applies no forcing; the case must have no interpolation boundaries.

With `abl_theta_ref` (needs `receive: 0`, no `scalars`), a Boussinesq ABL (y up, temp = theta/theta_ref - 1)
is sent as the variables of a compressible solver with z up and a stratified hydrostatic base state (dg4est's
`initial_condition: 9`): (x, y, z) sent = nekRS' (x, z, y). The conversion is in `src/wake3d/ablState.hpp`.

| key | meaning |
|---|---|
| `abl_theta_ref` | nekRS' theta_ref [K] |
| `abl_uref`, `abl_lref` | nekRS' units [m/s], [m] |
| `abl_grid_unit` | the receiver's length unit [m] (default `abl_lref`) |
| `abl_latitude` | of the receiver's gravity [deg] |
| `abl_gravity` | nekRS' g [m/s^2] (9.81) |
| `abl_theta_heights`, `abl_theta_values` | the receiver's base profile (grid units, K) |
| `abl_temperature` | nekRS' temp scalar (temperature) |

nekRS' pressure holds the hydrostatic part of its buoyancy against theta_ref; it is removed, and only the
rest, less its domain mean, is added to the base pressure. Before the first step of a fresh start it is taken
as zero. Turbulent kinetic energy is not sent (no SGS model with k yet).

Tests: `tests/wake3d/abl_state_test.cpp` (the conversion) and `tests/wake3d/abl_donor_test.cpp` (a GABLS1 case
through the library).

## The case

* nekRS works in units of the free stream: velocity 1, density 1, and the same unit of
  length as the other meshes. The viscosity is 1/Re with the free-stream velocity.
* `dt` in the `.par` file must be a number. It is lowered so that a whole number of steps
  fits between two exchanges. Received values are held constant during these steps, except for
  the correction for a moving mesh (below).
* With nekRS in both groups, exchange every nekRS step: `wake3d_dt` = `dt` / `mach`, as `wake3d_dt` is in
  the other solvers' units (`dt` 0.005 at Mach 0.2: 0.025). With two steps per exchange the cylinder's
  lift was 19% too large, see "Vortex shedding" below.
* Boundary type `int` is an overset boundary. The `.oudf` needs an `udfDirichlet`, which may
  be empty for these boundaries.
* Elements should be about as large as the other solver's cells in the overlap: TIOGA
  takes the solution of the smaller cell. The polynomial order is at most 10.
* Periodic directions need at least 3 elements.
* The off-body mesh must extend at least two cells past the overset boundary of the near-body mesh.
* The initial velocity must satisfy the wall condition. An impulsive start gives a pressure of
  order 1/dt, which the other solver cannot take.
* With nekRS in both groups, only one may adjust the pressure level: give the off-body group
  `pressure_level: fixed`.
* Checkpoints are written at WAKE3D's `plot_interval`.

## Method

Every element is a high-order cell for TIOGA: its GLL nodes receive and donate (with nekRS'
own interpolation). nekRS takes over the velocity on `int` boundaries, and in receptor
elements inside of the mesh by a forcing. The pressure is nekRS' own, up to the constant.
Hole elements are computed, but not used.

In receptor elements the forcing also has the gradient of the received pressure, so that nekRS'
own pressure continues smoothly into them.

## Rotating mesh

Set `mesh_motion: 1` in `input.wake3d` and `solver = user` in `[GEOM]`, and set the mesh velocity
`nrs->geom->o_U` in `udf_ExecuteStep` (`setup_case.py cylinder --omega <w>` writes such a case). A
moving wall is an `udfDirichlet` boundary with the wall's velocity; name it in `wall_boundaries`.

The received velocity belongs to a node's position at the exchange. nekRS corrects it for the node's
motion since then, by `dt (w . grad) u`. The pressure sees this difference divided by dt: without the
correction its error does not vanish with dt.

Checked for a cylinder with nekRS in both groups, omega = 1, t = 2: with the mesh spinning the pressure
lift is -0.554 and the pressure drag 0.656; with only the wall spinning (same flow) -0.555 and 0.669.
These runs had two nekRS steps per exchange.

## Vortex shedding

Cylinder at Re = 100, fixed mesh, nekRS in both groups, background [-16,16] x [-16,16], averaged over the
last 5 periods. The reference is one body-fitted nekRS mesh of the same domain (`--nekrs alone`).
Intervals and steps are in nekRS' units.

| exchange interval | nekRS `dt` | steps per exchange | drag | Strouhal number | lift amplitude |
|---|---|---|---|---|---|
| one mesh | 0.005 | - | 1.354 | 0.1669 | 0.332 |
| 0.01 | 0.005 | 2 | 1.367 (+0.9%) | 0.1684 (+0.9%) | 0.396 (+19%) |
| 0.005 | 0.005 | 1 | 1.368 (+1.0%) | 0.1686 (+1.0%) | 0.326 (-1.9%) |
| 0.0025 | 0.0025 | 1 | 1.361 (+0.5%) | 0.1677 (+0.5%) | 0.328 (-1.2%) |

The lift error of the first two-mesh run is in the pressure; the friction part agrees. Whether the longer
interval or the second step with old boundary values causes it has not been separated: both changed
together in these runs. The run with `dt` 0.0025 has no reference with that `dt`.

The size of the domain matters too: with the default background, [-8,16] x [-8,8], and interval 0.01, drag is
1.424, the Strouhal number 0.174 and the lift amplitude 0.426. To repeat the third row:

```
setup_case.py cylinder <dir> --nekrs both --libs <libs> --np 2 2 --perturb 0.2 \
    --background -16 16 16 --dt 0.025 --nek-dt 0.005 --steps 20000
```

`--perturb` starts the shedding; the amplitude is steady from about t = 60.

## Limitations

* nekRS near-body around a wall with a compressible off-body solver (dg4est) is **unstable**: the
  pressure oscillates and grows, with any setting above.
* The flow is incompressible, the other solvers' is not: use it at low Mach numbers.
  Pressure waves do not enter the nekRS mesh. The low-Mach equations are not supported.
* Scalars (temperature, turbulence) are not exchanged.
* First-order coupling in time. The optional time samples of WAKE3D
  (`overset_coupling`) and the exchange at faces are not implemented.
* Double precision only.
