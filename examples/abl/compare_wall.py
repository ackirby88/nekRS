#!/usr/bin/env python3
"""Compares two wall.dat files (step, t, |U|, temp, u_tau, theta_tau, 1/L; nondimensional) over windows.

    python3 compare_wall.py <ours/wall.dat> <reference/wall.dat> [--lref 100 --uref 8 --tref 263.5 --window 600]
Prints means per window (s) of u* [m/s], w'theta' [K m/s] and L [m], and their ratios ours/reference.
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("ours")
ap.add_argument("ref")
ap.add_argument("--lref", type=float, default=100.0)
ap.add_argument("--uref", type=float, default=8.0)
ap.add_argument("--tref", type=float, default=263.5)
ap.add_argument("--window", type=float, default=600.0)
o = ap.parse_args()


def load(p):
    d = np.loadtxt(p, usecols=range(7))
    d = d[np.isfinite(d).all(axis=1)]
    t = d[:, 1] * o.lref / o.uref
    ut = d[:, 4] * o.uref
    q = -d[:, 4] * d[:, 5] * o.uref * o.tref
    return t, ut, q, d[:, 6] / o.lref


a, b = load(o.ours), load(o.ref)
tend = min(a[0][-1], b[0][-1])
print("%-12s %21s %27s %21s" % ("window [s]", "u* ours ref ratio", "w'th' ours ref ratio", "L ours ref"))
t0 = 0.0
while t0 < tend - 1:
    t1 = min(t0 + o.window, tend)
    ma = [x[(a[0] >= t0) & (a[0] < t1)].mean() for x in a[1:]]
    mb = [x[(b[0] >= t0) & (b[0] < t1)].mean() for x in b[1:]]
    L = lambda m: 1 / m[2] if m[2] != 0 else float("inf")
    print("%5.0f-%-6.0f %6.4f %6.4f %6.4f   %9.3e %9.3e %6.4f   %7.1f %7.1f" %
          (t0, t1, ma[0], mb[0], ma[0] / mb[0], ma[1], mb[1], ma[1] / mb[1], L(ma), L(mb)))
    t0 = t1
