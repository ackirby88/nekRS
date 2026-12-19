#!/usr/bin/env python3
"""
Sets up 3D overset cases for wake3d with nekRS in one of the groups and dg4est in
the other one:

  uniform   free stream; a block in a box with characteristic boundaries
  tgv       Taylor-Green vortex at Re = 1600 in the periodic box [-pi,pi]^3, with a
            block of [-pi/2,pi/2]^3 (so the block's grid does not move or blow up:
            the exact overset solution is the one of the box alone)
  cylinder  viscous flow around a cylinder of diameter 1, periodic in z: an O-grid
            [0.5,2.5] in a Cartesian background

    python3 setup_case.py <case> <dir> --nekrs near|off|both|alone --libs <dir of the libraries>
    cd <dir> && mpiexec -n <ranks> <wake3d.mpi> input.wake3d

group0 is the off-body solver, group1 the near-body solver. <dir of the libraries>
holds libtioga.so, libdg4est3d.so, libnekrs-wake3d.so, libnekrs-wake3d-offbody.so.
"""
import argparse
import math
import os
import re
import struct
import sys

PI = math.pi
FACES = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (0, 3, 2, 1), (4, 5, 6, 7)]  # nek's, outward
GAMMA, RHO, P = 1.4, 1.0, 1 / 1.4  # dg4est's reference state
BOUNDARY_TYPES = {"WALL": "zeroDirichlet", "OVERSET": "int", "FREESTREAM": "udfDirichlet", "OUTFLOW": "zeroNeumann"}


class Mesh:
    """Structured hexahedra: (i,j,k) -> xyz, with a boundary name (or 'periodic') for each of
    the sides (i-, i+, j-, j+, k-, k+); None: the side closes on itself (O-grid)."""

    def __init__(self, n, xyz, sides, hole=None):
        self.n, self.xyz, self.sides = n, xyz, sides
        self.hole = hole or (lambda i, j, k: False)  # elements to leave out (write_re2 only)

    def elements(self):
        ni, nj, nk = self.n
        for k in range(nk):
            for j in range(nj):
                for i in range(ni):
                    if not self.hole(i, j, k):
                        yield i, j, k

    def corners(self, i, j, k):
        return [(i, j, k), (i + 1, j, k), (i + 1, j + 1, k), (i, j + 1, k),
                (i, j, k + 1), (i + 1, j, k + 1), (i + 1, j + 1, k + 1), (i, j + 1, k + 1)]

    def boundary(self, e):
        """(nek face 0..5, side name, opposite element) of an element's faces on the boundary"""
        for face, d, end in ((3, 0, 0), (1, 0, 1), (0, 1, 0), (2, 1, 1), (4, 2, 0), (5, 2, 1)):
            if e[d] == (self.n[d] - 1 if end else 0):
                name = self.sides[2 * d + end]
                if name:
                    other = list(e)
                    other[d] = 0 if end else self.n[d] - 1
                    yield face, name, tuple(other)

    def re2_parts(self, ids, first=1):
        """elements, curved edges, boundary conditions; numbered from first"""
        for d in range(3):
            if self.sides[2 * d] == "periodic" and self.n[d] < 3:
                raise ValueError("nek needs at least 3 elements in a periodic direction")
        number = {e: first + m for m, e in enumerate(self.elements())}
        num = number.__getitem__
        opposite = {0: 2, 2: 0, 1: 3, 3: 1, 4: 5, 5: 4}
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        xyz, curves, bcs = [], [], []
        for e in self.elements():
            c = self.corners(*e)
            v = [self.xyz(*p) for p in c]
            xyz.append(struct.pack("<25d", 0.0, *[p[d] for d in range(3) for p in v]))
            for m, (a, b) in enumerate(edges):
                mid = self.xyz(*[0.5 * (s + t) for s, t in zip(c[a], c[b])])
                if max(abs(mid[d] - 0.5 * (v[a][d] + v[b][d])) for d in range(3)) > 1e-12:
                    curves.append(struct.pack("<7d8s", num(e), m + 1, *mid, 0.0, 0.0, b"m       "))
            for face, name, other in self.boundary(e):
                if name == "periodic":
                    bcs.append(struct.pack("<7d8s", num(e), face + 1, num(other), opposite[face] + 1, 0, 0, 0, b"P       "))
                else:
                    bcs.append(struct.pack("<7d8s", num(e), face + 1, 0, 0, 0, 0, ids[name], b"MSH     "))
        return xyz, curves, bcs

    def write_re2(self, path, ids, fields=1):
        write_re2(path, *self.re2_parts(ids), fields)

    def write_msh(self, path):
        """Gmsh 4.1, periodic sides as patches KLO, KHI, ..."""
        ni, nj, nk = self.n
        wrap = [self.sides[2 * d] is None for d in range(3)]
        dims = [self.n[d] + (0 if wrap[d] else 1) for d in range(3)]
        nid = lambda p: 1 + (p[0] % dims[0] if wrap[0] else p[0]) + dims[0] * (
            (p[1] % dims[1] if wrap[1] else p[1]) + dims[1] * p[2])
        patches, hexes = {}, []
        for e in self.elements():
            c = self.corners(*e)
            hexes.append([nid(p) for p in c])
            for face, name, _ in self.boundary(e):
                if name == "periodic":
                    name = {4: "KLO", 5: "KHI", 0: "JLO", 2: "JHI", 3: "ILO", 1: "IHI"}[face]
                patches.setdefault(name, []).append([nid(c[v]) for v in FACES[face]])
        names = list(patches)
        nphys = len(names) + 1
        nn = dims[0] * dims[1] * dims[2]
        with open(path, "w") as f:
            f.write("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n%d\n" % nphys)
            for k, name in enumerate(names):
                f.write('2 %d "%s"\n' % (k + 1, name))
            f.write('3 %d "FLUID"\n$EndPhysicalNames\n$Entities\n0 0 %d 1\n' % (nphys, len(names)))
            for k in range(len(names)):
                f.write("%d -1e3 -1e3 -1e3 1e3 1e3 1e3 1 %d 0\n" % (k + 1, k + 1))
            f.write("1 -1e3 -1e3 -1e3 1e3 1e3 1e3 1 %d 0\n$EndEntities\n" % nphys)
            f.write("$Nodes\n1 %d 1 %d\n3 1 0 %d\n" % (nn, nn, nn))
            for t in range(1, nn + 1):
                f.write("%d\n" % t)
            for k in range(dims[2]):
                for j in range(dims[1]):
                    for i in range(dims[0]):
                        f.write("%.17g %.17g %.17g\n" % tuple(self.xyz(i, j, k)))
            total = len(hexes) + sum(len(s) for s in patches.values())
            f.write("$EndNodes\n$Elements\n%d %d 1 %d\n" % (nphys, total, total))
            t = 0
            for k, name in enumerate(names):
                f.write("2 %d 3 %d\n" % (k + 1, len(patches[name])))
                for q in patches[name]:
                    t += 1
                    f.write("%d %d %d %d %d\n" % (t, *q))
            f.write("3 1 5 %d\n" % len(hexes))
            for h in hexes:
                t += 1
                f.write("%d %s\n" % (t, " ".join(map(str, h))))
            f.write("$EndElements\n")


class Blocks:
    """Several meshes as one for nekRS, conforming where they touch (nekRS connects them by coordinates)"""

    def __init__(self, *meshes):
        self.meshes = meshes
        self.sides = tuple(name for m in meshes for name in m.sides)

    def write_re2(self, path, ids, fields=1):
        parts = ([], [], [])
        for m in self.meshes:
            for part, new in zip(parts, m.re2_parts(ids, 1 + len(parts[0]))):
                part.extend(new)
        write_re2(path, *parts, fields)


def write_re2(path, xyz, curves, bcs, fields=1):
    """fields: how often to write the boundaries. nekRS reads them once if the case has a boundaryTypeMap,
    and for the velocity and each scalar if it has none (a periodic box)"""
    n = len(xyz)
    with open(path, "wb") as f:
        f.write(("#v002%9d%3d%9d this is the hdr" % (n, 3, n)).ljust(80).encode())
        f.write(struct.pack("<f", 6.54321))
        f.write(b"".join(xyz))
        for part in (curves,) + (bcs,) * fields:
            f.write(struct.pack("<d", len(part)) + b"".join(part))


def cylinder_in_box(near, off, refine):
    """One mesh for the cylinder: the O-grid near without its last 4 layers, 3 layers from there to the square
    [-2,2]^2, and the elements of the box off (of size 0.5) outside of it"""
    n, layers, between = near.n[0], near.n[1] - 4 * refine, 3 * refine

    def square(i):
        m, f = int(math.floor(i)), i - math.floor(i)
        def point(m):  # clockwise from (2,0), as the O-grid
            along = 8 * (m % n) / (n / 2)  # arc length from (2,0), one side is 4
            corner = lambda a: max(-2.0, min(2.0, a))
            tri = lambda a: corner(abs((a % 16) - 8) - 4)  # 2 on the side at a = 0, -2 at a = 8
            return tri(along), -tri(along - 4)
        p, q = point(m), point(m + 1)
        return [(1 - f) * p[d] + f * q[d] for d in range(2)]

    def xyz(i, j, k):
        if j <= layers:
            return near.xyz(i, j, k)
        c, q, b = near.xyz(i, layers, k), square(i), (j - layers) / between
        return [(1 - b) * c[0] + b * q[0], (1 - b) * c[1] + b * q[1], c[2]]

    inner = Mesh((n, layers + between, near.n[2]), xyz, near.sides[:3] + (None,) + near.sides[4:])

    def hole(i, j, k):
        x = off.xyz(i + 0.5, j + 0.5, k)
        return max(abs(x[0]), abs(x[1])) < 2

    return Blocks(inner, Mesh(off.n, off.xyz, off.sides, hole))


def box(lo, hi, n, sides):
    return Mesh(n, lambda *p: [lo[d] + (hi[d] - lo[d]) * p[d] / n[d] for d in range(3)], sides)


def ogrid(r0, r1, lz, n, growth=1.0):
    """i: clockwise around, j: radius (so that i, j, k is right-handed), k: z"""
    def xyz(i, j, k):
        s = j / n[1]
        s = s if growth == 1.0 else (growth ** j - 1) / (growth ** n[1] - 1)
        r, t = r0 + (r1 - r0) * s, -2 * PI * i / n[0]
        return [r * math.cos(t), r * math.sin(t), lz * k / n[2]]
    return Mesh(n, xyz, (None, None, "WALL", "OVERSET", "periodic", "periodic"))


UDF = """#include "udf.hpp"
%(include)s
#ifdef __okl__

void udfDirichlet(bcData *bc)
{
  // boundaries of type "int" already have the values that wake3d received
  if (bc->id == %(freestream)d) {
    bc->uxFluid = 1.0;
    bc->uyFluid = 0.0;
    bc->uzFluid = 0.0;
  }
  if (bc->id == %(spinning)d) { // a wall that turns around the z axis
    bc->uxFluid = -(%(omega).16g) * bc->y;
    bc->uyFluid = (%(omega).16g) * bc->x;
    bc->uzFluid = 0.0;
  }
  if (isField("fluid pressure")) {
    bc->pFluid = 0.0;
  }
  %(scalar_bc)s
}

@kernel void meshRotation(const dlong N,
                          const dlong offset,
                          @ restrict const dfloat *x,
                          @ restrict const dfloat *y,
                          @ restrict dfloat *W)
{
  for (dlong n = 0; n < N; ++n; @tile(p_blockSize, @outer, @inner)) {
    W[n + 0 * offset] = -(%(omega).16g) * y[n];
    W[n + 1 * offset] = (%(omega).16g) * x[n];
    W[n + 2 * offset] = 0.0;
  }
}

#endif
%(functions)s
void UDF_Setup()
{
  auto mesh = nrs->meshV;
  if (platform->options.getArgs("RESTART FILE NAME").empty()) {
    const auto [x, y, z] = mesh->xyzHost();
    std::vector<dfloat> U(mesh->dim * nrs->fluid->fieldOffset, 0.0);
    std::vector<dfloat> P(mesh->Nlocal, 0.0);
    for (int n = 0; n < mesh->Nlocal; n++) {
      dfloat u = 1, v = 0, w = 0, p = 0;
      %(ic)s
      U[n + 0 * nrs->fluid->fieldOffset] = u;
      U[n + 1 * nrs->fluid->fieldOffset] = v;
      U[n + 2 * nrs->fluid->fieldOffset] = w;
      P[n] = p;
    }
    nrs->fluid->o_U.copyFrom(U.data(), U.size());
    nrs->fluid->o_P.copyFrom(P.data(), P.size());
    %(scalar_ic)s
  }
  %(setup)s
}

void UDF_ExecuteStep(double time, int tstep)
{
  if (platform->options.compareArgs("MOVING MESH", "TRUE")) {
    auto mesh = nrs->meshV;
    meshRotation(mesh->Nlocal, nrs->geom->fieldOffset, mesh->o_x, mesh->o_y, nrs->geom->o_U);
  }
  %(step)s
}
"""

# k-tau models. tau = 1 / omega is zero at the wall, and near it beta y^2 / (6 nu)
RANS_FUNCTIONS = """
void userq(double time) { RANSktau::updateSourceTerms(); }

void uservp(double time) { RANSktau::updateProperties(); }
"""
RANS_BC = """if (isField("scalar k")) {
    bc->sScalar = (bc->id == %(freestream)d) ? %(k).10g : (bc->id == %(wall)d) ? 0.0 : bc->sScalar;
  }
  if (isField("scalar tau")) {
    bc->sScalar = (bc->id == %(freestream)d) ? %(tau).10g : (bc->id == %(wall)d) ? 0.0 : bc->sScalar;
  }"""
RANS_IC = """std::vector<dfloat> k(mesh->Nlocal), tau(mesh->Nlocal);
    for (int n = 0; n < mesh->Nlocal; n++) {
      k[n] = %(k).10g;
      tau[n] = %(tau).10g;
      %(shape)s
    }
    nrs->scalar->o_solution("k").copyFrom(k.data(), k.size());
    nrs->scalar->o_solution("tau").copyFrom(tau.data(), tau.size());"""
RANS_SHAPE = {"cylinder": """const double d = std::max(std::hypot(x[n], y[n]) - 0.5, 0.0);
      k[n] *= std::min(1.0, d * d / 0.01);
      tau[n] = std::min<double>(tau[n], 0.075 * d * d / (6 * %(nu).10g));""",
              "tgv": """k[n] *= 1 + 0.5 * cos(x[n]) * cos(y[n]) * cos(z[n]);
      tau[n] *= 1 + 0.3 * cos(x[n]) * cos(y[n]);"""}

FORCES = """static const std::vector<int> wall = {%d};
  static auto o_wall = platform->device.malloc<int>(wall.size(), wall.data());
  if (tstep %% 10 == 0) {
    std::unique_ptr<AeroForce> f(nrs->aeroForces(o_wall));
    const auto fp = f->pressure(), fv = f->viscous();
    if (platform->comm.mpiRank() == 0) {
      printf("forces: time= %%.6e pressure %%.8e %%.8e viscous %%.8e %%.8e\\n", time, fp[0], fp[1], fv[0], fv[1]);
    }
  }"""

TGV_IC = """u = sin(x[n]) * cos(y[n]) * cos(z[n]);
      v = -cos(x[n]) * sin(y[n]) * cos(z[n]);
      w = 0;
      p = (cos(2 * x[n]) + cos(2 * y[n])) * (cos(2 * z[n]) + 2) / 16;"""


# stream function y g(r), g from 0 at the wall to 1 at r = 2 with zero slopes: no divergence, at rest
# at the wall. (A uniform flow that stops at once gives a pressure of order 1/dt in the first step.)
CYLINDER_IC = """const double r = std::hypot(x[n], y[n]), s = std::min(std::max((r - 0.5) / 1.5, 0.0), 1.0);
      const double g = s * s * s * (10 - 15 * s + 6 * s * s), dg = 30 * s * s * (1 - s) * (1 - s) / 1.5;
      u = g + (r > 0 ? y[n] * y[n] * dg / r : 0);
      v = r > 0 ? -x[n] * y[n] * dg / r : 0;"""
# one-sided disturbance that starts vortex shedding early: stream function eps g(r) exp(-(x-1.5)^2 - y^2)
CYLINDER_PERTURBATION = """
      const double a = (%.16g) * std::exp(-(x[n] - 1.5) * (x[n] - 1.5) - y[n] * y[n]);
      u += a * ((r > 0 ? dg * y[n] / r : 0) - 2 * y[n] * g);
      v -= a * ((r > 0 ? dg * x[n] / r : 0) - 2 * (x[n] - 1.5) * g);"""


def write_nekrs(d, o, case, mesh, role):
    os.makedirs(d, exist_ok=True)
    ids = {name: i + 1 for i, name in enumerate(n for n in BOUNDARY_TYPES if n in mesh.sides)}
    mesh.write_re2(os.path.join(d, "case.re2"), ids, 3 if o.rans and not ids else 1)
    spinning = o.omega != 0 and "WALL" in ids
    types = dict(BOUNDARY_TYPES, **({"WALL": "udfDirichlet"} if spinning else {}))
    velocity = "boundaryTypeMap = %s\n" % ", ".join(types[n] for n in ids) if ids else ""
    geom = "[GEOM]\nsolver = user\n\n" if spinning and not o.fixed_mesh else ""
    rans = dict(include="", scalar_bc="", functions="", scalar_ic="", setup="")
    if o.rans:
        nu = 1 / case["re"]
        v = dict(k=case["k"], tau=case["tau"], nu=nu, freestream=ids.get("FREESTREAM", 0), wall=ids.get("WALL", 0))
        rans = dict(include='#include "RANSktau.hpp"\n', functions=RANS_FUNCTIONS, scalar_bc=RANS_BC % v,
                    scalar_ic=RANS_IC % dict(v, shape=RANS_SHAPE.get(case["name"], "") % v),
                    setup="nrs->userProperties = &uservp;\n  nrs->userSource = &userq;\n"
                          '  RANSktau::setup(nrs->scalar->nameToIndex.find("k")->second, "%s", {%s});'
                          % (o.rans, ids["WALL"] if spinning else ""))  # a moving wall: its type does not tell
    scalar_types = dict(BOUNDARY_TYPES, WALL="udfDirichlet")
    scalar_map = "boundaryTypeMap = %s\n" % ", ".join(scalar_types[n] for n in ids) if ids else ""
    with open(os.path.join(d, "case.par"), "w") as f:
        f.write("[GENERAL]\npolynomialOrder = %d\nstopAt = numSteps\nnumSteps = 1000000\ndt = %g\n"
                "timeStepper = tombo2\ncheckpointInterval = 0\n%s\n"
                "[MESH]\nfile = case.re2\n\n"
                "[PROBLEMTYPE]\nequation = navierStokes%s\n\n"
                "%s[FLUID PRESSURE]\nresidualTol = 1e-5\n\n"
                "[FLUID VELOCITY]\n%sresidualTol = 1e-7\nrho = 1\nviscosity = %.10g\n"
                % (o.order, o.nek_dt, ("scalars = k, tau\n" if o.rans else "") +
                   ("regularization = hpfrt + nModes=1 + scalingCoeff=%g\n" % o.filter if o.filter else ""), "+variableViscosity" if o.rans else "",
                   geom, velocity, 1 / case["re"]))
        if o.rans:
            for name in ("K", "TAU"):
                f.write("\n[SCALAR %s]\n%sresidualTol = 1e-8\n" % (name, scalar_map))
    with open(os.path.join(d, "case.udf"), "w") as f:
        f.write(UDF % {"freestream": ids.get("FREESTREAM", 0), "omega": o.omega,
                       "spinning": ids["WALL"] if spinning else 0, **rans, "ic": {"tgv": TGV_IC, "cylinder": CYLINDER_IC + (CYLINDER_PERTURBATION % o.perturb if o.perturb else "")}.get(case["name"], ""),
                       "step": FORCES % ids["WALL"] if "WALL" in ids else ""})
    with open(os.path.join(d, "input.nekrs"), "w") as f:
        f.write("casename: case\nbackend: %s\ndevice_id: %s\nwake3d_dt: %.16g\nmach: %g\n"
                "gamma: %.16g\ndensity: %.16g\npressure: %.16g\n"
                % (o.backend, o.device_id, o.dt, case["mach"], GAMMA, RHO, P))
        if o.nekrs == "both" and role == "off":
            f.write("pressure_level: fixed\n")  # only the near-body solver follows the other one
        if o.rans:
            f.write("scalars: k tau\n")
        if spinning:
            f.write("wall_boundaries: %d\n" % ids["WALL"])  # (its type does not tell)


def write_dg4est(d, o, case, mesh, role):
    os.makedirs(d, exist_ok=True)
    ic = 3 if case["name"] == "tgv" else 0
    keys = {"log_display": 5, "checkpoint_interval": 100000, "regrid_interval": 100000,
            "visualization_interval": 100000, "flowstatistics_interval": o.plot,
            "es_adiabatic_wall0": "'none'", "es_isothermal_wall0": "'none'",
            "min_amr_level": 0, "max_amr_level": 0, "pdegree_min": o.p, "pdegree_max": o.p,
            "mach": case["mach"], "gamma": GAMMA, "density": RHO, "pressure": "%.16g" % P,
            "initial_condition": ic, "bc_initial_condition": 0, "wake3d_dt": "%.16g" % o.dt,
            "iturb": 1, "reynolds_num": case["re"], "slip_wall0": "'none'", "no_slip_wall0": "'none'",
            "no_slip_wall1": "'none'", "characteristic0": "'none'"}
    per = " ".join("1" if mesh.sides[2 * k] == "periodic" else "0" for k in range(3))
    if role == "off":
        lo, hi = mesh.xyz(0, 0, 0), mesh.xyz(*mesh.n)
        keys.update({"nelem": "%d %d %d" % mesh.n, "domain_lo": "%.16g %.16g %.16g" % tuple(lo),
                     "domain_hi": "%.16g %.16g %.16g" % tuple(hi), "periodic_flag": per, "unstructured_flag": 0})
        keys.update({k: 4 for k in ("bc_xlo", "bc_xhi", "bc_ylo", "bc_yhi", "bc_zlo", "bc_zhi")})
    else:
        mesh.write_msh(os.path.join(d, "case.msh"))
        keys.update({"periodic_flag": "0 0 0", "unstructured_flag": 1, "unstructured_file": "case.msh",
                     "wake3d_wbc": "'WALL'", "wake3d_obc": "'OVERSET'",
                     "no_slip_wall0": "'WALL'", "characteristic0": "'OVERSET'"})
        if "periodic" in mesh.sides:
            keys["slip_wall0"] = "'KLO,KHI'"  # the flow is two-dimensional
    template = os.path.join(o.dg4est, "example", "input.dg4est.v3")
    out, done = [], set()
    for line in open(template):
        m = re.match(r"^([A-Za-z_0-9]+):", line)
        if m and m.group(1) in keys:
            out.append("%s: %s\n" % (m.group(1), keys[m.group(1)]))
            done.add(m.group(1))
        else:
            out.append(line)
    if set(keys) - done:
        sys.exit("keys not in the dg4est template: %s" % ", ".join(sorted(set(keys) - done)))
    open(os.path.join(d, "input.dg4est.v3"), "w").writelines(out)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=["uniform", "tgv", "cylinder"])
    ap.add_argument("dir")
    ap.add_argument("--nekrs", choices=["near", "off", "both", "alone"], required=True,
                    help="nekRS' role; both: nekRS in both groups, alone: one nekRS mesh without overset (cylinder: body-fitted)")
    ap.add_argument("--libs", required=True)
    ap.add_argument("--dg4est", default=os.path.join(here, "..", "..", "..", "dg4est"), help="dg4est's source")
    ap.add_argument("--backend", default="CUDA", help="nekRS' OCCA backend: CUDA or CPU")
    ap.add_argument("--device-id", default="LOCAL-RANK")
    ap.add_argument("--order", type=int, default=5, help="nekRS' polynomial order")
    ap.add_argument("-p", type=int, default=3, help="dg4est's polynomial order")
    ap.add_argument("--np", type=int, nargs=2, default=[8, 2], help="ranks of the groups")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--plot", type=int, default=1000000, help="steps between outputs")
    ap.add_argument("--dt", type=float, help="time between exchanges, in dg4est's units")
    ap.add_argument("--nek-dt", type=float, help="nekRS' time step (an upper limit), in nekRS' units")
    ap.add_argument("--refine", type=int, default=1, help="multiplies the number of elements per direction")
    ap.add_argument("--omega", type=float, default=0.0,
                    help="cylinder with nekRS near-body: turns around z, radians per (diameter / free-stream velocity)")
    ap.add_argument("--background", type=int, nargs=3, default=[-8, 16, 8], metavar=("X0", "X1", "Y"),
                    help="cylinder: background box [X0,X1] x [-Y,Y]")
    ap.add_argument("--perturb", type=float, default=0.0, help="cylinder: size of a disturbance that starts the vortex shedding")
    ap.add_argument("--fixed-mesh", action="store_true", help="--omega turns the wall only, not the mesh (same flow)")
    ap.add_argument("--rans", choices=["ktau", "ktausst", "ktausst+ddes", "ktausst+iddes"],
                    help="turbulence model; k and tau are exchanged (nekRS in both groups, or alone)")
    ap.add_argument("--filter", type=float, help="strength of nekRS' high-pass filter, 0: none (default: 10 with --rans, else 0)")
    ap.add_argument("--re", type=float, help="Reynolds number")
    ap.add_argument("--layers", type=int, nargs=2, default=[32, 10], metavar=("AROUND", "RADIAL"),
                    help="cylinder: elements of the O-grid")
    ap.add_argument("--growth", type=float, default=1.15, help="cylinder: growth of the radial layers")
    o = ap.parse_args()
    if o.filter is None:
        o.filter = 10 if o.rans else 0
    if o.rans and o.nekrs not in ("both", "alone"):
        ap.error("--rans needs --nekrs both or alone: dg4est does not have k and tau")
    if o.omega and (o.case != "cylinder" or o.nekrs not in ("near", "both")):
        ap.error("--omega needs the cylinder with nekRS near-body")
    r = o.refine

    case = {"name": o.case, "mach": 0.1, "re": 1600.0}
    if o.case == "uniform":
        off = box((-3,) * 3, (3,) * 3, (12 * r,) * 3, ("FREESTREAM", "OUTFLOW") + ("FREESTREAM",) * 4)
        near = box((-1.47,) * 3, (1.47,) * 3, (7 * r,) * 3, ("OVERSET",) * 6)
        dt, nek_dt = 0.1, 0.01
    elif o.case == "tgv":
        off = box((-PI,) * 3, (PI,) * 3, (12 * r,) * 3, ("periodic",) * 6)
        near = box((-PI / 2,) * 3, (PI / 2,) * 3, (7 * r,) * 3, ("OVERSET",) * 6)
        dt, nek_dt = 0.1, 0.01
    else:
        case.update(mach=0.2, re=100.0)
        x0, x1, y1 = o.background
        off = box((x0, -y1, 0), (x1, y1, 1), (2 * (x1 - x0) * r, 4 * y1 * r, 3 * r),
                  ("FREESTREAM", "OUTFLOW", "FREESTREAM", "FREESTREAM", "periodic", "periodic"))
        near = ogrid(0.5, 2.5, 1.0, (o.layers[0] * r, o.layers[1] * r, 3 * r), o.growth)
        dt, nek_dt = 0.05, 0.005
        if o.nekrs == "alone":
            off = cylinder_in_box(near, off, r)
    case["re"] = o.re or case["re"]
    # free stream: turbulence intensity 1%, eddy viscosity = viscosity. The vortex: values that matter
    case["k"] = 0.01 if o.case == "tgv" else 1.5e-4
    case["tau"] = 0.5 if o.case == "tgv" else 1 / (case["re"] * case["k"])
    o.nek_dt = o.nek_dt or nek_dt
    if o.case == "cylinder" and o.nekrs == "both":
        dt = o.nek_dt / case["mach"]  # exchange every step: with two the lift is 19% too large
    o.dt = o.dt or dt

    os.makedirs(o.dir, exist_ok=True)
    nek, dg = write_nekrs, write_dg4est
    near_w, off_w = {"near": (nek, dg), "off": (dg, nek), "both": (nek, nek), "alone": (None, nek)}[o.nekrs]
    off_w(os.path.join(o.dir, "group0"), o, case, off, "off")
    if near_w:
        near_w(os.path.join(o.dir, "group1"), o, case, near, "near")

    lib = lambda n: os.path.join(os.path.abspath(o.libs), n)
    libs = [lib("libnekrs-wake3d-offbody.so" if off_w is nek else "libdg4est3d.so")]
    if near_w:
        libs.append(lib("libnekrs-wake3d.so" if near_w is nek else "libdg4est3d.so"))
    lines = ["dimension: 3", "number_fields: %d" % (7 if o.rans else 5), "regrid_interval: -1", "plot_interval: %d" % o.plot,
             "restart_counter: 0", "ncyc: 1", "atm_group: -1", "off_body_group: 0",
             "number_time_steps: %d" % o.steps, "overset_stat_output: 1",
             "tioga_so_file: %s" % lib("libtioga.so"), "number_solver_so_files: %d" % len(libs)]
    lines += ["so%d: %s" % (i, l) for i, l in enumerate(libs)]
    lines += ["number_groups: %d" % len(libs)]
    lines += ["mesh_motion: %d" % (1 if o.omega and not o.fixed_mesh else 0)]
    for g in range(len(libs)):
        lines += ["group%d: %d %d" % (g, g, o.np[g]), "receptor_only%d: 0" % g]
    open(os.path.join(o.dir, "input.wake3d"), "w").write("\n".join(lines) + "\n")
    print("%s: run with %d ranks" % (o.dir, sum(o.np[:len(libs)])))


if __name__ == "__main__":
    main()
