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
* `[CASEDATA]` is dimensional (m, m/s, K, s); the case runs nondimensionally with `lref`, `uref` and
  `lref/uref`; temperature `temp = theta/theta_ref - 1`. `endTime` in the `.par` is nondimensional (make_case
  converts `end_time` in s).
* Output: `wall.dat` (the example's nondimensional columns: step, t, |U|, temp, u_tau, theta_tau, 1/L) and
  `abl_wall.dat` (step, t [s], u* [m/s], theta* [K], w'theta'_s [K m/s], L [m]) every 20 steps;
  `profiles.dat` at the last step (time averages from `start_time_statistics`).

## Options (`abl.udf` header has the full list)
* Forcing: geostrophic wind `ug_x ug_z`, Coriolis at `latitude`; `coriolis_horizontal 0` drops the
  2 Omega cos(lat) terms (Kynema's `turn_off_vertical_force`). Boussinesq buoyancy.
* Initial theta: `theta_heights` / `theta_values` (piecewise linear), sinusoidal perturbation below
  `theta_perturb_height`. Top: `theta_top_gradient`; `top_bc dirichlet` (geostrophic wind, the example) or `slip`;
  `sponge none | exp` (the example's) `| rayleigh` (`sponge_start` m, `sponge_rate` 1/s).
* Ground: planar-averaged Monin-Obukhov at `z1` (the plane-averaged ground values stand for z1, as in the
  example). `surface_mode cooling` (`surface_theta`, `surface_cooling_rate` K/h) or `flux`
  (`surface_heat_flux` K m/s, > 0 heats). Stable: linear functions (`beta_m beta_h`), the example's closed
  form with prescribed temperature; unstable: Businger-Dyer (`gamma_m gamma_h`), fixed-point iteration.
* Closure: `mfev` (the example: `regularization = hpfrt` plus the mean-field eddy viscosity), `smagorinsky`
  (`cs`, `prandtl_turb`; Delta = element volume^(1/3)/N, Mason-Thomson damping toward the ground), `none`.

## Presets
| preset | case | mesh |
|---|---|---|
| `gabls1` | GABLS1, as our NekRS run `ex20_ic` | 20^3, N = 7 (400 m cube) |
| `neutral_coarse` | Kynema-SGF neutral (Berg et al. 2020), 4x coarser | 18 x 7 x 18, N = 7 (2560 x 896 x 2560 m) |
| `unstable_coarse` | Kynema-SGF unstable (Sullivan & Patton 2011), 4x coarser | 18 x 8 x 18, N = 7 (5120 x 2160 x 5120 m) |

## Not yet
* One-equation Moeng (1984) SGS TKE model (Kynema `OneEqKsgsM84`), matched to dg4est's SGS TKE.
* Hub-height wind controller with the force history (Kynema `ABLForcing`), for the convective NREL 5MW precursor.
* Kynema-style velocity perturbations and Beare k profile; mean-theta profile output.
* Boundary planes and volume snapshots for dg4est (Phase 11); Kynema-style statistics.
