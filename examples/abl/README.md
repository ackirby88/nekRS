# ABL cases for nekRS

A reusable atmospheric boundary layer over flat ground, generalized from `examples/gabls1`: precursors
for dg4est (Phase 9b of the ABL plan). Coarse versions first.

```
python3 make_case.py --list
python3 make_case.py gabls1 <dir> [--key value ...]     # [CASEDATA] or run settings (end_time [s], num_steps, order, dt, ...)
cd <dir> && mpiexec -n <ranks> nekrs --setup abl.par --backend CUDA --device-id LOCAL-RANK
python3 compare_wall.py <dir>/wall.dat <reference>/wall.dat    # windowed means and ratios
```

Note on `examples/gabls1`: its udf reads the scalar's diffusion coefficient as `SCALAR00 DIFFUSIVITY`,
which this nekRS no longer sets (`SCALAR00 DIFFUSIONCOEFF`). The variable stays uninitialized, so the
top flux define `p_cond` differs between ranks or is NaN: kernels then fail to compile or to load
(`Cannot load kernel <coriolis>`) with more than one rank, and the top heat flux is wrong even when they
load. `abl.udf` reads the right key.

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
  <u> east, north at the height [m/s], integral part east, north [m/s^2] (restart: `forcing_integral_x/_z`).
  `theta_profile_interval` [s] writes `avg_theta.dat` (z [m], plane-averaged theta [K]) for the target run's
  buoyancy reference.
* Initial theta: `theta_heights` / `theta_values` (piecewise linear), sinusoidal perturbation below
  `theta_perturb_height`. Top: `theta_top_gradient`; `top_bc dirichlet` (geostrophic wind, the example) or `slip`;
  `sponge none | exp` (the example's) `| rayleigh` (`sponge_start` m, `sponge_rate` 1/s).
* Ground: planar-averaged Monin-Obukhov at `z1` (the plane-averaged ground values stand for z1, as in the
  example). `surface_mode cooling` (`surface_theta`, `surface_cooling_rate` K/h) or `flux`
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
below z_top (Beare et al. 2006 with 0.4 250 3), k_min elsewhere.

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
| `neutral_coarse` | Kynema-SGF neutral (Berg et al. 2020), 4x coarser | 18 x 7 x 18, N = 7 (2560 x 896 x 2560 m) |
| `unstable_coarse` | Kynema-SGF unstable (Sullivan & Patton 2011), 4x coarser | 18 x 8 x 18, N = 7 (5120 x 2160 x 5120 m) |
| `nrel5mw_coarse` | Kynema-SGF convective ABL for the NREL 5MW (`convective_abl.inp`), 4x coarser; M84, controller to 11.4 m/s at 90 m from 240 deg, latitude 40, full Coriolis | 18 x 7 x 18, N = 7 (5120 x 1920 x 5120 m) |

## Not yet
* Kynema-style velocity perturbations (deltaU, deltaV, periods) and random theta perturbations (ours are
  sinusoidal).
* Kynema's precursor samples the wall model at `log_law_height` (5 m); ours takes the plane averages at the
  ground nodes as standing for `z1`, as the example does.
* Boundary planes and volume snapshots for dg4est (Phase 11); Kynema-style statistics.
