#!/usr/bin/env python3
"""Checks and thins the files for dg4est ("NEKABL 1", see abl.udf). Needs numpy; run it on a compute node.
  check_files.py abl_volume.bin abl_plane_x0.bin ...     sizes, times, ranges; the planes' first record against
                                                         the volume where a plane lies on element faces
  check_files.py --every N out.bin abl_plane_x0.bin      a copy with every N-th record"""
import sys
import numpy as np


class File:
    def __init__(self, name):
        self.name = name
        raw = np.memmap(name, np.uint8, "r")
        head = bytes(raw[:4096]).decode().split("end\n")[0].splitlines()
        assert head[0] == "NEKABL 1", name
        self.h = dict(l.split(" ", 1) for l in head[1:])
        self.n = int(self.h["cells"]) * int(self.h["nodes_per_cell"])
        m = int(self.h["profile"])
        self.xyz = np.frombuffer(raw, "<f8", 3 * self.n, 4096).reshape(-1, 3)
        self.start = 4096 + 24 * self.n + 8 * m
        self.heights = np.frombuffer(raw, "<f8", m, 4096 + 24 * self.n)
        self.rec = np.dtype([("t", "<f8"), ("theta", "<f8", m), ("q", "<f4", (self.n, 6))])
        self.nrec = (len(raw) - self.start) // self.rec.itemsize
        self.rest = (len(raw) - self.start) % self.rec.itemsize
        self.raw = raw

    def record(self, r):
        return np.frombuffer(self.raw, self.rec, 1, self.start + r * self.rec.itemsize)[0]


def main(args):
    if args[0] == "--every":
        n, out, f = int(args[1]), args[2], File(args[3])
        with open(out, "wb") as o:
            o.write(bytes(f.raw[: f.start]))
            for r in range(0, f.nrec, n):
                a = f.start + r * f.rec.itemsize
                o.write(bytes(f.raw[a : a + f.rec.itemsize]))
        return 0
    files, bad = [File(a) for a in args], 0
    for f in files:
        t = np.array([f.record(r)["t"] for r in range(f.nrec)])
        a, b = f.record(0), f.record(f.nrec - 1)
        print("%s: %s, order %s, %d cells, %d records (%.6g to %.6g s), %d bytes left over" % (
            f.name, f.h["kind"], f.h["order"], int(f.h["cells"]), f.nrec, t[0], t[-1], f.rest))
        if len(t) > 1: print("   interval %.6g to %.6g s" % (np.diff(t).min(), np.diff(t).max()))
        for k, q in enumerate(f.h["names"].split()):
            print("   %-5s first [%.5g %.5g] last [%.5g %.5g]" % (
                q, a["q"][:, k].min(), a["q"][:, k].max(), b["q"][:, k].min(), b["q"][:, k].max()))
        ok = all(np.isfinite(r["q"]).all() for r in (a, b)) and f.rest == 0 and (np.diff(t) > 0).all()
        # the plane-averaged theta and p' of the file's own field (a volume)
        if f.h["kind"] == "volume":
            z = np.round(f.xyz[:, 2], 6)
            u, i = np.unique(z, return_inverse=True)
            w = np.bincount(i)
            print("   |p' average| over a height, at most %.2g m2/s2 (unweighted mean)" % np.abs(np.bincount(i, a["q"][:, 4]) / w).max())
        bad += not ok
    vols = [f for f in files if f.h["kind"] == "volume"]
    for f in files if vols else []:
        if f.h["kind"] != "plane": continue
        v, d = vols[0], "xy".index(f.h["plane"].split()[0])
        at = float(f.h["plane"].split()[1])
        on = np.abs(v.xyz[:, d] - at) < 1e-6 * (1 + abs(at))
        if not on.any() or f.record(0)["t"] != v.record(0)["t"]:
            print("%s: not compared with the volume" % f.name)
            continue
        key = lambda x: [tuple(r) for r in np.round(np.delete(x, d, 1), 4)]
        table = dict(zip(key(v.xyz[on]), v.record(0)["q"][on]))
        diff = np.abs(np.array([table[k] for k in key(f.xyz)]) - f.record(0)["q"]).max(0)
        print("%s against the volume: max difference %s" % (f.name, " ".join("%.2g" % x for x in diff)))
        bad += diff.max() > 1e-3
    print("OK" if not bad else "%d PROBLEM(S)" % bad)
    return bad


sys.exit(main(sys.argv[1:]))
