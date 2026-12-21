#!/usr/bin/env python3
"""Writes an ABL case for nekRS from a preset: the box mesh (.re2), the .par with dimensional [CASEDATA],
and copies of abl.udf and abl.oudf.

    python3 make_case.py <preset> <dir> [--key value ...]      overrides of [CASEDATA] / run settings
                                                               (run: end_time [s], num_steps, checkpoint [an int:
                                                               steps, a float: s], dt, order, start_from <file>)
    python3 make_case.py --list

The box: x and z horizontal and periodic, y vertical (ground id 2, top id 1); elements numbered x
fastest, then y, then z (as genbox, which planarAvg expects). Optional vertical stretching: --stretch r
(ratio of neighbouring element heights, first element at the ground).
"""
import argparse
import os
import shutil
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Presets: dimensional inputs (abl.udf header lists the keys); "run" holds settings of the .par.
PRESETS = {
    # GABLS1 as our NekRS 20^3 N=7 run ex20_ic (Gannett Peak): the nekRS example with the standard initial
    # theta (265 K up to 100 m).
    "gabls1": dict(
        casedata=dict(lref=100.0, uref=8.0, theta_ref=263.5, xlen=400.0, ylen=400.0, zlen=400.0,
                      number_elements_x=20, number_elements_y=20, number_elements_z=20,
                      ug_x=8.0, ug_z=0.0, latitude=73.0, coriolis_horizontal=-1,
                      theta_heights="0 100 400", theta_values="265 265 268", theta_top_gradient=0.01,
                      theta_perturb=0.1, theta_perturb_height=50.0, theta_perturb_kx=23, theta_perturb_kz=13,
                      surface_mode="cooling", surface_theta=265.0, surface_cooling_rate=-0.25,
                      z0=0.1, z1=1.0, kappa=0.4, beta_m=4.8, beta_h=7.8, gamma_m=16.0, gamma_h=16.0,
                      closure="mfev", top_bc="dirichlet", sponge="exp", start_time_statistics=8 * 3600.0),
        run=dict(order=7, cubature=9, end_time=9 * 3600.0, dt="targetCFL=2 + max=2e-2", checkpoint=500,
                 filter="hpfrt + nModes=3 + scalingCoeff=10", nu=1 / 50e6)),
    # Kynema-SGF neutral (Berg et al. 2020, abl_neutral.inp) at about 4x the benchmark spacing (20 m):
    # 2560 x 896 x 2560 m. M84 with the Beare k profile, f = 1e-4 1/s (rotational period 125663.7 s), Kynema's
    # perturbations (velocity: dU dV 1 m/s, 4 periods, 50 m; theta: 0.8 K N(0,1) below 50 m).
    "neutral_coarse": dict(
        casedata=dict(lref=100.0, uref=5.0, theta_ref=290.0, xlen=2560.0, ylen=896.0, zlen=2560.0,
                      number_elements_x=18, number_elements_y=7, number_elements_z=18,
                      ug_x=5.0, ug_z=0.0, latitude=90.0, omega=5.0e-5, coriolis_horizontal=0,
                      theta_heights="0 920", theta_values="290 292.76", theta_top_gradient=0.003,
                      theta_perturb=0.8, theta_perturb_height=50.0, theta_perturb_mode="random",
                      perturb_velocity=1, perturb_ref_height=50.0, perturb_periods="4 4", perturb_delta="1 1",
                      surface_mode="flux", surface_heat_flux=0.0,
                      z0=0.05, z1=10.0, kappa=0.41, beta_m=4.8, beta_h=7.8, gamma_m=16.0, gamma_h=16.0,
                      closure="m84", tke_initial="0.4 250 3 1e-6", top_bc="slip", sponge="none",
                      buoyancy_reference="plane_mean", stats_interval=20, profile_interval=50.0, stats_hub_height=90.0,
                      stats_heights="27 90 153 175 200 250", start_time_statistics=1e9),
        run=dict(order=7, cubature=9, end_time=125000.0, dt="targetCFL=2 + max=5e-2", checkpoint=5000.0,
                 filter="hpfrt + nModes=1 + scalingCoeff=10", nu=1 / 50e6)),
    # Kynema-SGF unstable (Sullivan & Patton 2011) at about 4x the benchmark spacing (40 m): 5120 x 2160 x 5120 m.
    "unstable_coarse": dict(
        casedata=dict(lref=100.0, uref=1.0, theta_ref=300.0, xlen=5120.0, ylen=2160.0, zlen=5120.0,
                      number_elements_x=18, number_elements_y=8, number_elements_z=18,
                      ug_x=1.0, ug_z=0.0, latitude=90.0, coriolis_horizontal=0,
                      theta_heights="0 974 1074 2160", theta_values="300 300 308 311.258", theta_top_gradient=0.003,
                      theta_perturb=0.1, theta_perturb_height=50.0, theta_perturb_kx=8, theta_perturb_kz=5,
                      surface_mode="flux", surface_heat_flux=0.24,
                      z0=0.1, z1=10.0, kappa=0.41, beta_m=4.8, beta_h=7.8, gamma_m=16.0, gamma_h=16.0,
                      closure="smagorinsky", cs=0.135, prandtl_turb=1 / 3, top_bc="slip", sponge="none",
                      buoyancy_reference="plane_mean", start_time_statistics=1e9),
        run=dict(order=7, cubature=9, end_time=20000.0, dt="targetCFL=2 + max=2e-2", checkpoint=2000,
                 filter="hpfrt + nModes=1 + scalingCoeff=10", nu=1 / 50e6)),
    # Kynema-SGF convective ABL for the NREL 5MW (convective_abl.inp) at about 4x the benchmark spacing (40 m):
    # 5120 x 1920 x 5120 m (x east, y up, z north). Wind 11.4 m/s at 90 m from 240 deg by the hub-height
    # controller (no geostrophic wind), Coriolis at 40 deg with a 86400 s period and without the 2 Omega cos(lat)
    # terms (the input's turn_off_vertical_force = True; --coriolis_horizontal 1 for the full rotation vector),
    # M84 SGS TKE with k = 0.1 m^2/s^2 at the start (Kynema's init_tke default), Kynema's perturbations.
    "nrel5mw_coarse": dict(
        casedata=dict(lref=100.0, uref=10.0, theta_ref=300.0, xlen=5120.0, ylen=1920.0, zlen=5120.0,
                      number_elements_x=18, number_elements_y=7, number_elements_z=18,
                      ug_x=0.0, ug_z=0.0, latitude=40.0, omega=7.27220521664304e-5, coriolis_horizontal=0,
                      theta_heights="0 750 850 2000", theta_values="300 300 308 311.45", theta_top_gradient=0.003,
                      theta_perturb=0.8, theta_perturb_height=50.0, theta_perturb_mode="random",
                      perturb_velocity=1, perturb_ref_height=50.0, perturb_periods="4 4", perturb_delta="1 1",
                      surface_mode="flux", surface_heat_flux=0.005,
                      z0=0.01, z1=5.0, kappa=0.41, beta_m=4.8, beta_h=7.8, gamma_m=16.0, gamma_h=16.0,
                      closure="m84", tke_initial="0.4 0 3 1e-6", tke_initial_value=0.1, top_bc="slip",
                      sponge="none",
                      forcing_height=90.0, forcing_speed=11.4, forcing_direction=240.0, forcing_tau=300.0,
                      theta_profile_interval=1000.0, buoyancy_reference="plane_mean", stats_interval=20, profile_interval=50.0,
                      stats_heights="27 90 153", start_time_statistics=1e9),
        run=dict(order=7, cubature=9, end_time=20000.0, dt="targetCFL=2 + max=1e-1", checkpoint=1000.0,
                 filter="hpfrt + nModes=1 + scalingCoeff=10", nu=1 / 50e6)),
}

VELOCITY_TOP = {"dirichlet": "udfDirichlet", "slip": "zeroDirichletN/zeroNeumann"}


def write_re2(path, n, lo, hi, stretch=1.0):
    """Box with x, z periodic, y walls; ids: y- (ground) 2, y+ (top) 1."""
    nx, ny, nz = n
    xs = [lo[0] + (hi[0] - lo[0]) * i / nx for i in range(nx + 1)]
    zs = [lo[2] + (hi[2] - lo[2]) * k / nz for k in range(nz + 1)]
    if stretch == 1.0:
        ys = [lo[1] + (hi[1] - lo[1]) * j / ny for j in range(ny + 1)]
    else:
        h = [stretch ** j for j in range(ny)]
        s = sum(h)
        ys = [lo[1]]
        for j in range(ny):
            ys.append(ys[-1] + (hi[1] - lo[1]) * h[j] / s)
    num = lambda i, j, k: 1 + i + nx * (j + ny * k)
    xyz, bcs = [], []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                # nek corner order: (i,j,k) (i+1,j,k) (i+1,j+1,k) (i,j+1,k), then k+1
                c = [(i, j, k), (i + 1, j, k), (i + 1, j + 1, k), (i, j + 1, k),
                     (i, j, k + 1), (i + 1, j, k + 1), (i + 1, j + 1, k + 1), (i, j + 1, k + 1)]
                X = [xs[a] for a, b, cc in c]
                Y = [ys[b] for a, b, cc in c]
                Z = [zs[cc] for a, b, cc in c]
                xyz.append(struct.pack("<25d", 0.0, *X, *Y, *Z))
                e = num(i, j, k)
                # faces (nek 1..6): 1 y-, 2 x+, 3 y+, 4 x-, 5 z-, 6 z+
                if j == 0:
                    bcs.append(struct.pack("<7d8s", e, 1, 0, 0, 0, 0, 2, b"MSH     "))
                if j == ny - 1:
                    bcs.append(struct.pack("<7d8s", e, 3, 0, 0, 0, 0, 1, b"MSH     "))
                if i == nx - 1:
                    bcs.append(struct.pack("<7d8s", e, 2, num(0, j, k), 4, 0, 0, 0, b"P       "))
                if i == 0:
                    bcs.append(struct.pack("<7d8s", e, 4, num(nx - 1, j, k), 2, 0, 0, 0, b"P       "))
                if k == nz - 1:
                    bcs.append(struct.pack("<7d8s", e, 6, num(i, j, 0), 5, 0, 0, 0, b"P       "))
                if k == 0:
                    bcs.append(struct.pack("<7d8s", e, 5, num(i, j, nz - 1), 6, 0, 0, 0, b"P       "))
    ne = len(xyz)
    with open(path, "wb") as f:
        f.write(("#v002%9d%3d%9d this is the hdr" % (ne, 3, ne)).ljust(80).encode())
        f.write(struct.pack("<f", 6.54321))
        f.write(b"".join(xyz))
        f.write(struct.pack("<d", 0))          # no curved edges
        f.write(struct.pack("<d", len(bcs)) + b"".join(bcs))


def write_par(path, cd, run):
    closure = cd["closure"]
    variable = "+variableViscosity"   # the example sets it for the MFEV case too
    reg = "regularization = %s\n" % run["filter"] if run.get("filter") else ""
    with open(path, "w") as f:
        f.write("userSections = CASEDATA\n\n[GENERAL]\n")
        f.write("polynomialOrder = %d\ncubaturePolynomialOrder = %d\n\n" % (run["order"], run["cubature"]))
        if run.get("start_from"):   # restart (scripts usually edit this line of an existing .par instead)
            f.write("startFrom = \"%s\"\n" % run["start_from"])
        f.write("stopAt = %s\n" % ("numSteps" if run.get("num_steps") else "endTime"))
        if run.get("num_steps"):
            f.write("numSteps = %d\n" % run["num_steps"])
        else:
            f.write("endTime = %.10g # %.0f s\n" % (run["end_time"] * cd["uref"] / cd["lref"], run["end_time"]))
        # checkpoint: an int is steps, a float is simulated seconds (written in lref/uref units)
        if isinstance(run["checkpoint"], float):
            ck = "checkpointControl = simulationTime\ncheckpointInterval = %.10g # %.0f s\n" % (
                run["checkpoint"] * cd["uref"] / cd["lref"], run["checkpoint"])
        else:
            ck = "checkpointInterval = %d\n" % run["checkpoint"]
        f.write("\ndt = %s\ntimeStepper = tombo2\n\n%scheckpointPrecision = 64\n\n%s\nscalars = TEMPERATURE%s\n\n"
                % (run["dt"], ck, reg, ", K" if closure == "m84" else ""))
        f.write("[PROBLEMTYPE]\nequation = navierStokes%s\n\n" % variable)
        f.write("[FLUID PRESSURE]\nsolver = cg+flexible\nresidualTol = %s\npreconditioner = multigrid\n" % run.get("p_tol", "1e-04") +
                "smootherType = JAC+Chebyshev\n\n")
        f.write("[FLUID VELOCITY]\nboundaryTypeMap = %s, zeroDirichletN/udfNeumann\nresidualTol = 1e-06\n"
                "rho = 1.0\nviscosity = %.10g\n\n" % (VELOCITY_TOP[cd["top_bc"]], run["nu"]))
        f.write("[SCALAR TEMPERATURE]\nboundaryTypeMap = udfNeumann, udfNeumann\nresidualTol = 1e-06\n"
                "rhoCp = 1.0\nconductivity = %.10g\n\n" % run["nu"])
        if closure == "m84":   # diffusivity set by the udf (mu + 2 nu_t)
            f.write("[SCALAR K]\nboundaryTypeMap = zeroNeumann, zeroNeumann\nresidualTol = 1e-06\n"
                    "transportCoeff = 1.0\ndiffusionCoeff = %.10g\n\n" % run["nu"])
        f.write("[FLUID PRESSURE BOOMERAMG]\niterations = 1\n\n[CASEDATA]\n")
        for k, v in cd.items():
            f.write("%s = %s\n" % (k, v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", nargs="?")
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--stretch", type=float, default=1.0)
    o, rest = ap.parse_known_args()
    if o.list or not o.preset:
        for k, v in PRESETS.items():
            print(k, v["casedata"]["xlen"], v["casedata"]["ylen"], v["casedata"]["zlen"], v["casedata"]["closure"])
        return
    p = PRESETS[o.preset]
    cd, run = dict(p["casedata"]), dict(p["run"])
    for key, val in zip(rest[0::2], rest[1::2]):
        key = key.lstrip("-")
        target = run if key in run or key in ("num_steps", "start_from", "p_tol") else cd
        old = target.get(key)
        target[key] = int(val) if key == "num_steps" else (type(old)(val) if old is not None and not isinstance(old, str) else val)
    os.makedirs(o.dir, exist_ok=True)
    n = (cd["number_elements_x"], cd["number_elements_y"], cd["number_elements_z"])
    # mesh in [0,1]^3 (abl.udf rescales it to the domain in lref units)
    write_re2(os.path.join(o.dir, "abl.re2"), n, (0, 0, 0), (1, 1, 1), o.stretch)
    write_par(os.path.join(o.dir, "abl.par"), cd, run)
    for f in ("abl.udf", "abl.oudf"):
        shutil.copy(os.path.join(HERE, f), o.dir)
    print("%s: %s, %d x %d x %d elements, N = %d" % (o.dir, o.preset, *n, run["order"]))


if __name__ == "__main__":
    main()
