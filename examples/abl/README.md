# ABL cases for nekRS

A reusable atmospheric boundary layer over flat ground, generalized from `examples/gabls1`: precursors
for dg4est (Phase 9b of the ABL plan). Coarse versions first.

```
python3 make_case.py --list
python3 make_case.py gabls1 <dir> [--key value ...]     # [CASEDATA] or run settings (end_time [s], num_steps, order, dt, ...)
cd <dir> && mpiexec -n <ranks> nekrs --setup abl.par --backend CUDA --device-id LOCAL-RANK
python3 compare_wall.py <dir>/wall.dat <reference>/wall.dat    # windowed means and ratios
python3 abl_report.py <dir> --target neutral|nrel5mw [--window t0 t1]   # Kynema-style table vs the benchmark
```

Restart: set `startFrom = "abl0.f0000N"` in `[GENERAL]` (or `make_case.py ... --start_from abl0.f0000N`) in the
same directory. The hub-height controller's integral is appended to `abl_forcing_state.dat` (t [s], integral east,
north [m/s^2]) by every step that writes a checkpoint and read back at the start (the line whose time matches
the restart time; `forcing_integral_x/_z` only when none does): no hand edits. Statistics files are appended;
`abl_report.py` keeps the last line/block of a repeated time. Checkpoints are 64-bit; `make_case.py --checkpoint`
takes steps (an int) or simulated seconds (a float, `checkpointControl = simulationTime`).

Note on `examples/gabls1`: its udf reads the scalar's diffusion coefficient as `SCALAR00 DIFFUSIVITY`,
which this nekRS no longer sets (`SCALAR00 DIFFUSIONCOEFF`). The variable stays uninitialized, so the
top flux define `p_cond` differs between ranks or is NaN: kernels then fail to compile or to load
(`Cannot load kernel <coriolis>`) with more than one rank, and the top heat flux is wrong even when they
load. `abl.udf` reads the right key.

Restarts: the `.re2` box is the unit cube and `UDF_Setup` scales it to `xlen` x `ylen` x `zlen` on every
start (the log prints `ABL: mesh extents`). nekRS restart files after the first hold no coordinates, so a
udf that scales only when there is no restart file (`examples/gabls1`, and this one before the fix) runs a
restart on the unit cube: 4x finer spacing, so CFL 4x higher at a given dt, and the wrong physics.
Fixed dt above CFL ~1 needs `advectionSubCyclingSteps` (`dt = targetCFL=...` turns it on by itself).

Buoyancy (`buoyancy_reference`): `constant` is g (theta/theta_ref - 1), as `examples/gabls1`; the pressure then has
to balance the hydrostatic part, and with `residualTol = 1e-4` (one CG iteration per step) the residual left a
plane-mean vertical velocity growing linearly with height (0.014 m/s at 860 m in the neutral case, 0.05 m/s at
1500 m in the NREL 5MW case), which advected theta: the column lost heat at a rate proportional to dt (the NREL
5MW column mean fell from 305.6 K to 300.3 K in 20000 s, which wiped out the inversion and doubled zi; the
neutral column lost 1.1 K in 50000 s). `plane_mean` uses g (theta - <theta>(z))/theta_ref, the plane average of
the previous step removed (it is hydrostatic in a horizontally periodic box): mean w ~1e-9 and the heat budget
closes (+0.0010 K against +0.00065 K expected from the surface flux in 250 s). The Kynema presets use
`plane_mean`; `gabls1` keeps `constant` to reproduce ex20_ic (its temp is small and dt short, but the same drift
is there in principle).

## Conventions
* y is the vertical; x and z are horizontal and periodic. Boundary ids: 1 top, 2 ground.
* Axes: x east, y up, z north. This frame is left-handed; (x, z, y) = (east, north, up) is the right-handed
  frame in which the equations are written (and the one the wake3d interface sends to dg4est).
* `[CASEDATA]` is dimensional (m, m/s, K, s); the case runs nondimensionally with `lref`, `uref` and
  `lref/uref`; temperature `temp = theta/theta_ref - 1`. `endTime` in the `.par` is nondimensional (make_case
  converts `end_time` in s).
* Output: `wall.dat` (the example's nondimensional columns: step, t, |U|, temp, u_tau, theta_tau, 1/L) and
  `abl_wall.dat` (step, t [s], u* [m/s], theta* [K], w'theta'_s [K m/s], L [m]) every 20 steps;
  `profiles.dat` at the last step (time averages from `start_time_statistics`).
* Kynema-style statistics (`stats_interval` steps, `profile_interval` s):
  * `abl_stats.dat`: step, t, u*, theta*, Q, L (wall model), w*, zi (Kynema's `compute_zi`: the height of the
    largest dtheta/dz in each column, here each column of GLL nodes, averaged over the plane), zi_mean (the same
    for the plane-averaged theta), hub speed and direction (where the wind comes from), TI_TKE = sqrt(2/3 TKE)/U and
    TI_horiz = sqrt(uu + vv)/U at the hub (resolved moments), SGS k at the hub, shear exponent and veer [deg/m]
    between the first and last `stats_heights`, the speeds and directions there, the controller force.
  * `abl_profiles.dat`: blocks `# t = ...` of plane-averaged profiles at 2 N_y N + 1 uniform heights plus
    `stats_heights` and the hub: U V W theta (Kynema axes: U east, V north, W up), resolved second moments uu vv ww
    uv uw vw uT vT wT thth (<ab> - <a><b>, as Kynema's `_r`), SGS k, nu_t, SGS stresses tau_uw tau_vw (-2 nu_t S),
    SGS heat flux, dtheta/dz.
  * `abl_report.py`: averages over a window (the benchmark's by default) and prints the table of the benchmarks'
    `printReport` (Uhoriz, WindDir, TI_TKE, TI_horiz, Alpha, Alpha-Fit, ObukhovL, Veer, Veer-Fit at the report
    heights; u*, zi) next to the published Kynema-SGF values, resolved vs SGS fluxes, and a time trend.

## Options (`abl.udf` header has the full list)
* Forcing: geostrophic wind `ug_x ug_z`, Coriolis at `latitude` (`omega`, default sidereal; Kynema's inputs use
  a 86400 s period). `coriolis_horizontal`: 1 the full -2 Omega x u, 0 drops the 2 Omega cos(lat) terms
  (Kynema's `turn_off_vertical_force`), -1 the horizontal terms of `examples/gabls1` (see Coriolis below; the
  `gabls1` preset uses it to reproduce ex20_ic). Boussinesq buoyancy.
* Hub-height wind controller (Kynema `ABLForcing`): `forcing_height` [m], `forcing_speed` [m/s],
  `forcing_direction` [deg, the wind comes from it], `forcing_tau` [s]. A uniform horizontal acceleration
  F = 2 e/tau + int e dt/tau^2, e = target - plane-averaged velocity at the height (critically damped for
  d<u>/dt = F; the integral part carries the steady balance, for instance against Coriolis). The run starts
  from the target wind everywhere. History in `abl_forcing.dat`: step, t [s], F east, F north [m/s^2],
  <u> east, north at the height [m/s], integral part east, north [m/s^2] (restart: `abl_forcing_state.dat`, above).
  `theta_profile_interval` [s] writes `avg_theta.dat` (z [m], plane-averaged theta [K]) for the target run's
  buoyancy reference.
* Initial theta: `theta_heights` / `theta_values` (piecewise linear), perturbation below `theta_perturb_height`:
  `theta_perturb_mode sin` (the example's sin sin) or `random` (Kynema: `theta_perturb` x N(0,1), from a hash of
  the node position, so independent of the partitioning). Velocity: `perturb_velocity 1` adds Kynema's
  `ABL.perturb_velocity` (u_east += dU e^0.5/h z e^(-(z/h)^2/2) cos(2 pi nU y_north/L_north), u_north likewise
  with x_east; `perturb_ref_height` h, `perturb_periods` nU nV, `perturb_delta` dU dV). Top: `theta_top_gradient`; `top_bc dirichlet` (geostrophic wind, the example) or `slip`;
  `sponge none | exp` (the example's) `| rayleigh` (`sponge_start` m, `sponge_rate` 1/s).
* Sponge: `sponge rayleigh_mean` relaxes u, w to their plane averages and v to 0 above `sponge_start` (damps
  fluctuations only, for the controller-driven cases; not used by the presets).
* Ground: planar-averaged Monin-Obukhov at `z1` (the plane-averaged ground values stand for z1, as in the
  example), or, with `wall_sample_height` h [m] > 0, from the plane averages at h above the ground nodes, at the
  height z1 + h (dg4est's `abl_wall_sample_height`); the traction (along the wind there) and the heat flux
  are then uniform. `surface_mode cooling` (`surface_theta`, `surface_cooling_rate` K/h) or `flux`
  (`surface_heat_flux` K m/s, > 0 heats). Stable: linear functions (`beta_m beta_h`), the example's closed
  form with prescribed temperature; unstable: Businger-Dyer (`gamma_m gamma_h`), fixed-point iteration.
* Closure: `mfev` (the example: `regularization = hpfrt` plus the mean-field eddy viscosity), `smagorinsky`
  (`cs`, `prandtl_turb`; Delta = element volume^(1/3)/N, Mason-Thomson damping toward the ground), `m84`
  (below), `none`.

## M84: one-equation SGS TKE (Kynema-SGF `OneEqKsgsM84`)
Scalar `K` (make_case.py adds it, zero flux at ground and top), Delta = element volume^(1/3)/N:

    N^2 = g/theta_ref dtheta/dy
    l = min(Delta, C_l sqrt(k)/N) where N^2 > 0, else Delta          (l >= 1e-3 Delta)
    nu_t = C_k l sqrt(k);   Pr_t = 1/(1 + 2 l/Delta)
    dk/dt + u.grad k = div((nu + 2 nu_t) grad k) + nu_t 2 S_ij S_ij - nu_t/Pr_t N^2 - C_eps k^(3/2)/l
    C_eps = C_e1 + C_e2 l/Delta, and C_eps_ground below the height Delta (Kynema's first cell)
    viscosity nu + nu_t; temperature diffusivity kappa + nu_t/Pr_t

`tke_constants` C_k C_e1 C_e2 C_l C_eps_ground = 0.1 0.19 0.74 0.76 3.9 (Kynema: Ce 0.1, Ceps 0.93 scaling
0.19 + 0.74 l/Delta, CepsGround 3.9). Dissipation is implicit (lagged C_eps sqrt(k)/l), production explicit;
k is clipped at k_min after each step. `tke_initial` k0 z_top exponent k_min: k = k0 (1 - z/z_top)^exponent
below z_top (Beare et al. 2006 with 0.4 250 3, Kynema's `init_tke_beare_profile`), `tke_initial_value`
(default k_min) above; z_top 0 and `tke_initial_value 0.1` is Kynema's default uniform `init_tke`.

Against dg4est's SGS TKE (iturb 7):
| | Kynema M84 / here | dg4est |
|---|---|---|
| C_k, C_e1, C_e2, C_l | 0.1, 0.19, 0.74, 0.76 | same |
| Pr_t (heat flux and buoyancy term) | 1/(1 + 2 l/Delta) (1/3 at l = Delta) | constant `prandtl_turb` (0.9 in our GABLS1 run) |
| C_eps at the ground | 3.9 in the first cell | no ground value |
| Delta | cell size (Kynema), element size/N (here) | element size/(p+1) times `tke_filter_scaler` |
| N^2 | g/theta_ref dtheta/dz (Boussinesq) | -g.grad(ln theta) (compressible, exact) |
| k diffusivity | 2 nu_t (Kynema has nu = 0) | mu + 2 mu_t (sigma_k 1/2) |
| shear production | full strain | fluctuating strain S' with the MFEV split (`abl_les_fluctuating_strain`) |
| negative k | clipped at k_min (here) | mu_t = 0, eps with the sign of k, element positivity limiter |
| l floor | 1e-3 Delta (here) / none | 1e-3 Delta |

## Coriolis
In the right-handed (east, north, up) frame with Omega = Omega (0, cos(lat), sin(lat)) and velocity
(u, w, v) (nekRS' x, z, y components):

    -2 Omega x u = (f w - b v,  -f u,  b u),   f = 2 Omega sin(lat), b = 2 Omega cos(lat)

so in nekRS' components: F_x = f w - b v, F_y (up) = b u, F_z (north) = -f u. The geostrophic wind replaces
the pressure gradient in the f terms (f (w - Wg), -f (u - Ug)). Both parts do no work: u (f w - b v) + v b u
+ w (-f u) = 0. `examples/gabls1` has F_y = b w and F_z = -f u - b v instead: the horizontal rotation about
the x (east-west) axis, not the north axis (no work either, but the wrong axis; f is right). It is kept as
`coriolis_horizontal -1` to reproduce runs made with the example (ex20, ex20_ic); `1` is the correct form.

## Presets
| preset | case | mesh |
|---|---|---|
| `gabls1` | GABLS1, as our NekRS run `ex20_ic` | 20^3, N = 7 (400 m cube) |
| `neutral_coarse` | Kynema-SGF neutral (Berg et al. 2020, `abl_neutral.inp`), 4x coarser; M84 with the Beare k profile, f = 1e-4 (the input's 125663.7 s period), Kynema perturbations | 18 x 7 x 18, N = 7 (2560 x 896 x 2560 m) |
| `unstable_coarse` | Kynema-SGF unstable (Sullivan & Patton 2011), 4x coarser | 18 x 8 x 18, N = 7 (5120 x 2160 x 5120 m) |
| `nrel5mw_coarse` | Kynema-SGF convective ABL for the NREL 5MW (`convective_abl.inp`), 4x coarser; M84 (k = 0.1 at the start), controller to 11.4 m/s at 90 m from 240 deg, latitude 40, `coriolis_horizontal 0` (the input's `turn_off_vertical_force = True`), Kynema perturbations | 18 x 7 x 18, N = 7 (5120 x 1920 x 5120 m) |

Cost (A100, 0.8 M points, one rank per GPU): about 0.03 s per step. Two ranks on two GPUs of the same node
were several times slower per step (0.07-0.17 s; host-staged MPI, `MPICH_GPU_SUPPORT_ENABLED=0`): run these
coarse cases on one GPU each.

## Files for dg4est
A stand-alone run writes what a dg4est run through WAKE3D needs, one-way: planes in time for its open boundaries
and one volume snapshot for its initial field.

    output_planes_x = 0 400          # m east; one file per plane: abl_plane_x0.bin, abl_plane_x1.bin
    output_planes_z = 0 400          # m north: abl_plane_z0.bin, ...
    output_plane_interval = 2.5      # s
    output_start_time = 28800        # s
    output_end_time = 32400          # s
    output_volume = 1                # abl_volume.bin at the first step from output_start_time

Contents ("NEKABL 1", described in `abl.udf`): whole elements on GLL nodes, axes east, north, up, SI units; u, v, w,
theta, p/rho0 less its plane average, k (0 without M84), and the plane-averaged theta per record. A restart
continues the plane files after the last record before its start. `check_files.py` checks them, and thins them in
time. WAKE3D reads them with `precursor_volume_file` and `precursor_plane_files` (its README).

## Not yet
* Kynema's precursor samples the wall model at `log_law_height` (5 m); the presets still take the plane averages
  at the ground nodes as standing for `z1`, as the example does (`wall_sample_height` changes that).
* Spectra and integral length scales.
