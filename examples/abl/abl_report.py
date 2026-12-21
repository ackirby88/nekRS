#!/usr/bin/env python3
"""Kynema-style report of an ABL case from abl_stats.dat and abl_profiles.dat (abl.udf), against the
published Kynema-SGF benchmark values (the printReport tables of the benchmarks' AVG_horiz_profiles
notebooks). Pure Python (no numpy).

    python3 abl_report.py <case dir> --target neutral|nrel5mw [--window t0 t1] [--trend n]

Definitions (as amrwind-frontend's postproamrwindabl.printReport):
  Uhoriz = |<U>, <V>| of the time-averaged plane means; WindDir where the wind comes from;
  TI_TKE = sqrt(2/3 TKE)/Uhoriz, TKE = (uu + vv + ww)/2;  TI_horiz = sqrt(uu + vv)/Uhoriz (resolved moments);
  Alpha = d ln U / d ln z;  Veer = d WindDir / dz [deg/m];  *-Fit: least squares over the span (first to last
  report height); ObukhovL(z) = -ustar^3 theta(z) / (kappa g <w'theta'>_r(z)); ustar, zi: time means.
Time windows: --window t0 t1 (default: the benchmark's window, clipped to the data; if the run has not reached
it, the last 5000 s / the last fifth of the run).
"""
import argparse
import math
import os
import sys

TARGETS = {
    # Kynema-SGF C grid (5 m), 120000-125000 s
    "neutral": dict(window=(120000.0, 125000.0), kappa=0.41, ustar=0.208411, zi=352.066531, rows={
        27.0: (3.708206, 251.2376, 0.08576047, 0.1372803, 0.1361276, 0.1459290, 25534.76, 0.02977003, 0.02371547),
        90.0: (4.391980, 252.7041, 0.06034973, 0.09263573, 0.1465347, 0.1459290, 7298.625, 0.02418350, 0.02371547),
        153.0: (4.778414, 254.2837, 0.04779809, 0.07307615, 0.1701005, 0.1459290, 4329.382, 0.02549453, 0.02371547),
        175.0: (4.891523, 254.8359, 0.04406486, 0.06730979, 0.1742311, 0.1459290, 3808.723, 0.02514261, 0.02371547),
        200.0: (5.008495, 255.4880, 0.04002792, 0.06123848, 0.1745819, 0.1459290, 3363.388, 0.02759098, 0.02371547),
        250.0: (5.218808, 256.9843, 0.03190635, 0.04900745, 0.1943910, 0.1459290, 2788.147, 0.03478596, 0.02371547)}),
    # convective ABL for the NREL 5MW, 15000-20000 s
    "nrel5mw": dict(window=(15000.0, 20000.0), kappa=0.41, ustar=0.468587, zi=803.132957, rows={
        27.0: (9.898237, 239.7437, 0.08294232, 0.1396770, 0.1299356, 0.09446530, -2447.446, 0.008765632, 0.001515664),
        90.0: (11.39983, 240.0028, 0.06173801, 0.09830029, 0.08154171, 0.09446530, -2017.924, 0.0006082818, 0.001515664),
        153.0: (11.89863, 240.0229, 0.05387763, 0.08458292, 0.06932999, 0.09446530, -2341.192, 0.0001245154, 0.001515664)}),
}
COLS = ["Uhoriz", "WindDir", "TI_TKE", "TI_horiz", "Alpha", "Alpha-Fit", "ObukhovL", "Veer", "Veer-Fit"]
PROF = ["z", "U", "V", "W", "theta", "uu", "vv", "ww", "uv", "uw", "vw", "uT", "vT", "wT", "thth", "k", "nu_t",
        "tau_uw_sgs", "tau_vw_sgs", "q_sgs", "dthetadz"]
SER = ["step", "t", "ustar", "thetastar", "Q", "L", "wstar", "zi", "zi_mean", "U_hub", "dir_hub", "TI_TKE_hub",
       "TI_horiz_hub", "k_hub", "alpha", "veer", "U_lo", "U_hi", "dir_lo", "dir_hi", "F_east", "F_north"]


def read_series(path):
    rows = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            v = [float(x) for x in line.split()]
            rows[round(v[1], 3)] = dict(zip(SER, v))   # a restart repeats times: the later line wins
    return [rows[t] for t in sorted(rows)]


def read_profiles(path):
    blocks, cur, t = {}, None, None
    with open(path) as f:
        for line in f:
            if line.startswith("# t ="):
                t = round(float(line.split()[3]), 3)
                cur = blocks[t] = []
            elif line.startswith("#") or not line.strip():
                continue
            elif cur is not None:
                cur.append([float(x) for x in line.split()])
    return [(t, blocks[t]) for t in sorted(blocks)]


def wdir(u, v):
    d = (270.0 - math.degrees(math.atan2(v, u))) % 360.0
    return d


def lsq_slope(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx if sxx > 0 else float("nan")


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def analyse(series, profiles, window, heights, kappa):
    t0, t1 = window
    sw = [r for r in series if t0 <= r["t"] <= t1]
    pw = [b for t, b in profiles if t0 <= t <= t1]
    if not sw or not pw:
        return None
    ustar = mean([r["ustar"] for r in sw])
    out = dict(t0=t0, t1=t1, nser=len(sw), nprof=len(pw), ustar=ustar, zi=mean([r["zi"] for r in sw]),
               zi_mean=mean([r["zi_mean"] for r in sw]), L=mean([r["L"] for r in sw]), Q=mean([r["Q"] for r in sw]),
               wstar=mean([r["wstar"] for r in sw]))
    nz, nc = len(pw[0]), len(pw[0][0])
    avg = [[sum(b[i][j] for b in pw) / len(pw) for j in range(nc)] for i in range(nz)]
    P = {name: [row[j] for row in avg] for j, name in enumerate(PROF)}
    z = P["z"]
    S = [math.hypot(u, v) for u, v in zip(P["U"], P["V"])]
    D = [wdir(u, v) for u, v in zip(P["U"], P["V"])]
    for i in range(1, nz):   # unwrap the direction for derivatives
        D[i] -= 360 * round((D[i] - D[i - 1]) / 360)
    lo, hi = min(heights), max(heights)
    span = [i for i in range(nz) if lo - 1e-6 <= z[i] <= hi + 1e-6 and z[i] > 0]
    afit = lsq_slope([math.log(z[i]) for i in span], [math.log(S[i]) for i in span])
    vfit = lsq_slope([z[i] for i in span], [D[i] for i in span])
    rows = {}
    for h in heights:
        i = min(range(nz), key=lambda k: abs(z[k] - h))
        a, b = max(i - 1, 1), min(i + 1, nz - 1)
        alpha = (math.log(S[b]) - math.log(S[a])) / (math.log(z[b]) - math.log(z[a]))
        veer = (D[b] - D[a]) / (z[b] - z[a])
        tke = max(0.0, 0.5 * (P["uu"][i] + P["vv"][i] + P["ww"][i]))   # (interpolated moments can dip below 0)
        wT = P["wT"][i]
        Lz = -ustar ** 3 * P["theta"][i] / (kappa * 9.81 * wT) if wT != 0 else float("inf")
        rows[h] = dict(z=z[i], Uhoriz=S[i], WindDir=D[i] % 360, TI_TKE=math.sqrt(2.0 / 3.0 * tke) / S[i],
                       TI_horiz=math.sqrt(max(0.0, P["uu"][i] + P["vv"][i])) / S[i], Alpha=alpha, **{"Alpha-Fit": afit},
                       ObukhovL=Lz, Veer=veer, **{"Veer-Fit": vfit}, k_sgs=P["k"][i], nu_t=P["nu_t"][i],
                       uw_res=P["uw"][i], uw_sgs=P["tau_uw_sgs"][i], wT_res=wT, wT_sgs=P["q_sgs"][i])
    out["rows"] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--target", choices=list(TARGETS), required=True)
    ap.add_argument("--window", nargs=2, type=float)
    ap.add_argument("--trend", type=int, default=8, help="number of windows for the time trend")
    o = ap.parse_args()
    T = TARGETS[o.target]
    series = read_series(os.path.join(o.case, "abl_stats.dat"))
    profiles = read_profiles(os.path.join(o.case, "abl_profiles.dat"))
    tEnd = series[-1]["t"]
    if o.window:
        window, note = tuple(o.window), "requested"
    elif tEnd >= T["window"][1] - 0.01 * (T["window"][1] - T["window"][0]):   # (the last line may fall short of the end)
        window, note = T["window"], "the benchmark's"
    else:
        w = min(5000.0, tEnd / 5)
        window, note = (tEnd - w, tEnd), "the run's last %.0f s (benchmark window %.0f-%.0f s not reached)" % (w, *T["window"])
    heights = sorted(T["rows"])
    r = analyse(series, profiles, window, heights, T["kappa"])
    print("case %s, target %s; data to t = %.0f s (%d series lines, %d profiles)" % (o.case, o.target, tEnd, len(series), len(profiles)))
    if r is None:
        print("no data in the window %.0f-%.0f s" % window)
        return 1
    print("window %.0f-%.0f s (%s): %d series lines, %d profiles\n" % (window[0], window[1], note, r["nser"], r["nprof"]))
    print("%-8s %10s %10s %7s" % ("", "NekRS", "Kynema", "ratio"))
    for key in ("ustar", "zi"):
        print("%-8s %10.4g %10.4g %7.3f" % (key, r[key], T[key], r[key] / T[key]))
    print("%-8s %10.4g (plane-mean profile)\n%-8s %10.4g m (wall model)\n%-8s %10.4g K m/s\n%-8s %10.4g m/s"
          % ("zi_mean", r["zi_mean"], "L_wall", r["L"], "Q", r["Q"], "wstar", r["wstar"]))
    print()
    print("%7s  %-9s" % ("z", "") + "".join("%12s" % c for c in COLS))
    for h in heights:
        row = r["rows"][h]
        print("%7.1f  %-9s" % (h, "NekRS") + "".join("%12.5g" % row[c] for c in COLS))
        print("%7s  %-9s" % ("", "Kynema") + "".join("%12.5g" % v for v in T["rows"][h]))
    print("\nresolved vs SGS (NekRS, window): z, k_sgs [m2/s2], nu_t [m2/s], uw res/sgs [m2/s2], wT res/sgs [K m/s]")
    for h in heights:
        row = r["rows"][h]
        print("%7.1f %10.4g %10.4g %11.4g %11.4g %11.4g %11.4g" % (h, row["k_sgs"], row["nu_t"], row["uw_res"],
                                                                 row["uw_sgs"], row["wT_res"], row["wT_sgs"]))
    # trend: consecutive windows over the run
    n = max(1, o.trend)
    hub = min(heights, key=lambda h: abs(h - 90))
    print("\ntrend (consecutive windows): t0-t1 [s], ustar, zi, U_%g, dir_%g, TI_TKE_%g, L_wall" % (hub, hub, hub))
    t0 = series[0]["t"]
    for k in range(n):
        w = (t0 + (tEnd - t0) * k / n, t0 + (tEnd - t0) * (k + 1) / n)
        a = analyse(series, profiles, w, heights, T["kappa"])
        if a:
            row = a["rows"][hub]
            print("%7.0f-%7.0f %8.4f %8.1f %8.3f %8.2f %8.4f %10.4g" % (w[0], w[1], a["ustar"], a["zi"], row["Uhoriz"],
                                                                      row["WindDir"], row["TI_TKE"], a["L"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
