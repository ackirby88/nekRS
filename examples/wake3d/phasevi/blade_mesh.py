#!/usr/bin/env python3
"""All-hex blade mesh with straight edges for nekRS, from the fine hex mesh of the NREL Phase VI rotor.

    read_layers.py <dir>                 -> <dir>/phasevi_layers.npz (80 node layers over the wall's quads)
    blade_mesh.py <dir>                  -> <dir>/phasevi.re2, phasevi_coarse.npz, pictures

A coarse point is a position on the fine wall (4 nodes and weights); its column of 80 nodes is the same
combination of the fine columns. Around the blade, coarse lines j:
  0,1,2 leading edge | 2..2+M one side | M+2..M+4 (blunt) trailing edge | back to 0 on the other side
for the blade at z > 0 (A). For the other one (B, turned by 180 degrees) the edges swap roles.
Boundary ids: 1 blade A (z > 0), 2 blade B, 3 connecting cylinder, 4 overset.
"""
import argparse, os, struct, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from setup_case import write_re2

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--side", type=int, default=42, help="elements on each side of the blade, between the edges")
ap.add_argument("--span", type=int, default=70, help="elements along each blade")
ap.add_argument("--hub", type=int, default=8, help="elements along the connecting cylinder")
ap.add_argument("--edge", type=float, default=0.005, help="size of the two leading-edge elements over the chord")
ap.add_argument("--first", type=int, default=6, help="fine layers in the first element")
ap.add_argument("--layers", type=int, default=16)
ap.add_argument("--last", type=int, default=73, help="outermost fine layer used, at most 79")
ap.add_argument("--round", type=float, default=0, help="thickness of a rounded trailing edge (0: keep the thin, blunt one)")
ap.add_argument("--edge-first", type=float, default=2, help="with --round: how much thicker the first layers are there")
ap.add_argument("--tip-first", type=float, default=0, help="with --round: --edge-first at the tips (0: the same)")
ap.add_argument("--improve", type=float, default=0, help="move points near the tips until the corners of their elements reach this scaled Jacobian (0: off)")
o = ap.parse_args()
M, NJ = o.side, 2 * o.side + 4
z = np.load(os.path.join(o.dir, "phasevi_layers.npz")); P, Q = z["P"], z["Q"]
X = P[0]; Ql = Q.tolist(); val = np.bincount(Q.ravel())
he = {(r[j], r[(j + 1) % 4]): (i, j) for i, r in enumerate(Ql) for j in range(4)}

def straight(a, b):
    i, j = he[(a, b)]; c = Ql[i][(j + 2) % 4]; g, m = he[(c, b)]; return Ql[g][(m + 2) % 4]

# --- structured fine grid S[ring, i] between the two tips
def line(a, b, n=3000):
    L = [a, b]
    while val[L[-1]] == 4 and len(L) < n: L.append(straight(L[-2], L[-1]))
    return L

def tip(sign):
    """the irregular nodes at the leading edge, and the ring of 496 nodes through them"""
    irr = [int(i) for i in np.where((val == 3) & (sign * X[:, 2] > 0))[0]]
    le = sorted(irr, key=lambda i: -sign * X[i, 1])[:2]
    for a in le:
        short = [L for L in (line(a, b, 600) for (s, b) in he if s == a) if L[-1] in le and L[-1] != a]
        short.sort(key=len)
        if len(short) == 2: return le, irr, short[0] + short[1][-2:0:-1]
    raise SystemExit("no ring at the tip")

leA, irrA, ring = tip(1); leB, irrB, ringB = tip(-1)
n = len(ring); endB = set(ringB)
def away(ring, flip):
    new = []
    for k in range(n):
        a, b = ring[k], ring[(k + 1) % n]
        i, j = he[(b, a)] if flip else he[(a, b)]
        new.append(Ql[i][(j + 2) % 4] if flip else Ql[i][(j + 3) % 4])
    return new
flip = X[away(ring, True)][:, 2].mean() < X[away(ring, False)][:, 2].mean()
S = [ring]
while not (set(S[-1]) & set(leB)): S.append(away(S[-1], flip))
if set(S[-1]) != endB: raise SystemExit("the rings do not end at the other tip's ring")
S = np.array(S); R = len(S) - 1
print("fine rings", R + 1, "nodes around", n, "quads in the rings", R * n, "and in the tips", len(Q) - R * n)

# --- feature lines: fine indices of the leading edge's middle and of the trailing edge's two corners
def arc(r):  # cumulative length along ring r, periodic
    p = X[S[r]]; return np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(p, -1, 0) - p, axis=1))])
def ordered(c):  # the short way from c[0] to c[1]
    c = sorted(c); return (c[0], (c[1] - c[0]) % n) if (c[1] - c[0]) % n < n // 2 else (c[1], (c[0] - c[1]) % n)
def trailing(r, irr, le):  # the lines from the irregular nodes at the trailing edge cross ring r
    idx = []; up = set()  # up: steps from the ring to the corner of the tip cap
    for a in [i for i in irr if i not in le]:
        for b in [b for (s, b) in he if s == a]:
            L = [a, b]
            while val[L[-1]] == 4 and len(L) < 15: L.append(straight(L[-2], L[-1]))
            hit = [int(np.where(S[r] == q)[0][0]) for q in L if q in set(S[r].tolist())]
            if len(hit) == 1: idx.append(hit[0]); up |= {k for k, q in enumerate(L) if q in set(S[r].tolist())}
    if len(idx) != 2 or len(up) != 1: raise SystemExit('trailing edge not found')
    return ordered(idx) + (up.pop(),)
cA, cB = [ordered([int(np.where(S[r] == t)[0][0]) for t in le]) for r, le in ((0, leA), (R, leB))]
lA, lB = cA[0] + cA[1] / 2, cB[0] + cB[1] / 2
tA, tB = trailing(0, irrA, leA), trailing(R, irrB, leB)
print("leading edge A %.1f B %.1f, trailing edge from A %d B %d over %d, %d cells" % (lA, lB, tA[0], tB[0], tA[1], tB[1]))

def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def spaced(L, h0, h1, m):
    """m+1 positions in [0,L], sizes near h0 and h1 at the ends and growing at the same rate from both"""
    h0, h1 = min(h0, L / m), min(h1, L / m); g0, g1 = 1e-6, 10.0
    f = lambda g, s: (np.log1p(g * s / h0) + np.log((h1 + g * L) / (h1 + g * (L - s)))) / g
    for _ in range(80):
        g = np.sqrt(g0 * g1); g0, g1 = (g, g1) if f(g, L) > m else (g0, g)
    s = np.linspace(0, L, 4001); c = f(g0, s); return np.interp(np.linspace(0, c[-1], m + 1), c, s)

zr = np.abs(X[S][:, :, 2]).mean(1); side = np.sign(X[S][:, :, 2].mean(1))
def rounded(z): return smooth((z - 0.85) / 0.17) if o.round else 0 * z  # 0 at the root, which is round

def around(r, l, t, leFirst):
    """fine index (real, increasing) of the coarse lines 0..NJ-1 on ring r. l: fine index of the leading
    edge, t: first corner of the trailing edge and its number of cells"""
    s = arc(r); per = s[-1]; blade = smooth((zr[r] - 0.8) / 0.2); uni = per / NJ
    S_of = lambda i: np.interp(i % n, np.arange(n + 1), s) + per * np.floor(i / n)
    I_of = lambda q: np.interp(q % per, s, np.arange(n + 1)) + n * np.floor(q / per)
    c0, c1 = S_of(t[0]), S_of(t[0] + t[1]); tm = S_of(t[0] + t[1] / 2); Lm = S_of(l)
    p = X[S[r]]; chord = np.linalg.norm(p[int(l) % n] - p[int(t[0] + t[1] / 2) % n])
    near = 1 - smooth(min(r, R - r) / 20)  # at the tip the leading edge has corners too, around the cap
    hl = near * (S_of(l + cA[1] / 2) - S_of(l - cA[1] / 2)) / 2 + (1 - near) * o.edge * chord
    hl = blade * hl + (1 - blade) * uni; ht = (c1 - c0) / 2
    te = [blade * c0 + (1 - blade) * (tm - uni), tm, blade * c1 + (1 - blade) * (tm + uni)]; le = [Lm - hl, Lm, Lm + hl]
    ht = blade * ht + (1 - blade) * uni
    a, b, ha, hb = (le, te, hl, ht) if leFirst else (te, le, ht, hl)
    b = [q + per * np.ceil((a[2] - b[0]) / per) for q in b]
    one = a[2] + spaced(b[0] - a[2], ha, hb, M); two = b[2] + spaced(a[0] + per - b[2], hb, ha, M)
    w, rad = rounded(zr[r]), max(o.round, c1 - c0) / 2  # near the root the edge is thicker than o.round
    if w > 0:  # the last element of each side turns into the rounded edge: 4 elements around it
        size, A, B = np.pi / 4 * rad, a[2] + 0, a[0] + per
        if leFirst:
            one_ = np.append(A + spaced(b[0] - rad - A, ha, size, M - 1), b[0])
            two_ = np.append(b[2], b[2] + rad + spaced(B - b[2] - rad, size, ha, M - 1))
        else:
            one_ = np.append(A, A + rad + spaced(b[0] - A - rad, size, hb, M - 1)); two_ = np.append(b[2] + spaced(B - rad - b[2], hb, size, M - 1), B)
        one, two = (1 - w) * one + w * one_, (1 - w) * two + w * two_
    return I_of(np.concatenate([a[:2], one, b[1:2], two[:-1]]))

G = np.zeros((R + 1, NJ)); zs = zr * side; Z0 = 0.7  # |z| < Z0: round, the lines go straight from one blade to the other
for r in range(R + 1):
    if zs[r] > Z0: G[r] = around(r, lA, tA, True)
    elif zs[r] < -Z0: G[r] = around(r, lB, tB, False)
def angles(r):
    a = np.unwrap(np.arctan2(X[S[r]][:, 0], X[S[r]][:, 1])); d = np.sign(a[-1] - a[0]); return a * d, d  # increasing with i
def angle_at(r):
    a, d = angles(r); a = np.append(a, a[0] + 2 * np.pi); return np.interp(G[r] % n, np.arange(n + 1), a) % (2 * np.pi)
ra, rb = int(np.where(zs > Z0)[0][-1]), int(np.where(zs < -Z0)[0][0]); ta, tb = angle_at(ra), angle_at(rb)
turn = (tb - ta + np.pi) % (2 * np.pi) - np.pi; print("turn of the lines across the cylinder: %.0f .. %.0f degrees" % tuple(np.degrees([turn.min(), turn.max()])))
for r in range(ra + 1, rb):
    a, d = angles(r); a = np.append(a, a[0] + 2 * np.pi); f = smooth((zs[ra] - zs[r]) / (zs[ra] - zs[rb]))
    q = ta + f * turn; G[r] = np.interp((q - a[0]) % (2 * np.pi) + a[0], a, np.arange(n + 1))
# --- coarse rings: sizes grow from the tips, and stay moderate where the root changes shape
zc = np.interp(np.arange(R + 1), np.arange(R + 1), zs); ds = np.abs(np.diff(zc)); mid = 0.5 * (np.abs(zc[1:]) + np.abs(zc[:-1])); zt = np.abs(zc).max()
h = np.minimum(np.minimum(0.005 + 0.22 * (zt - mid), 0.09), 0.045 + 0.1 * np.maximum(mid - 1.3, 0)); pos = np.concatenate([[0], np.cumsum(ds / h)])
# element edges at the kinks of the planform: ends of the connecting cylinder and of the root's two transitions
KINKS = (1.257, 0.883, 0.572)
at = lambda z: int(np.argmin(np.abs(zs - z)))
kA = [0] + [at(z) for z in KINKS]; kB = [at(-z) for z in KINKS[::-1]] + [R]
print("rings at the kinks: z =", [round(float(zs[k]), 3) for k in kA[1:] + kB[:-1]])
def blade(ks):
    """o.span elements, shared out between the kinks by the wanted sizes"""
    want = np.abs(np.diff(pos[ks])); want *= o.span / want.sum(); m = np.maximum(np.floor(want).astype(int), 1)
    while m.sum() < o.span: m[np.argmax(want - m)] += 1
    return [np.interp(np.linspace(pos[a], pos[b], c + 1), pos, np.arange(R + 1))[:-1] for a, b, c in zip(ks[:-1], ks[1:], m)]
cyl = np.interp(np.linspace(zs[kA[-1]], zs[kB[0]], o.hub + 1), zs[::-1], np.arange(R + 1)[::-1])[:-1]
rr = np.concatenate(blade(kA) + [cyl] + blade(kB) + [[R]]); NR = len(rr) - 1
for k in kA + kB:  # exactly on the fine rings
    rr[np.argmin(np.abs(rr - k))] = k

ids, wts = [], []
def add(i, v): ids.append(i); wts.append(v); return len(ids) - 1
C = np.zeros((NR + 1, NJ), int)
def cap_ring(m, r, r1, lc, depth):
    """The edge of a tip cap: the fine ring r at the leading edge, and depth cells beyond it at the trailing
    edge, where the cap has its corners. r1: the neighbor ring, lc: leading-edge corners"""
    def beyond(i, d):
        a, b = int(S[r1, i % n]), int(S[r, i % n])
        for _ in range(d): a, b = b, straight(a, b)
        return b
    g = G[r]
    for j in range(NJ):
        i = int(np.floor(g[j] + 1e-9)); e = max(g[j] - i, 0)
        x = (g[j] - lc[0]) % n; off = 0 if x <= lc[1] + 1e-6 else min(x - lc[1], n - x)
        d = depth * smooth((off - 11) / 120); k = min(int(d), depth - 1); f = d - k
        C[m, j] = add([beyond(i, k), beyond(i + 1, k) if e > 0 else beyond(i, k), beyond(i, k + 1) if f > 0 else beyond(i, k), beyond(i + 1, k + 1) if e * f > 0 else beyond(i, k)],
                      [(1 - f) * (1 - e), (1 - f) * e, f * (1 - e), f * e])
cap_ring(0, 0, 1, cA, tA[2]); cap_ring(NR, R, R - 1, cB, tB[2])
for m, r in enumerate(rr):
    if m in (0, NR): continue
    a = min(int(r), R - 1); f = r - a; g0 = G[a]; g1 = G[a + 1] + n * np.round((G[a] - G[a + 1]) / n); g = (1 - f) * g0 + f * g1
    for j in range(NJ):
        i = int(np.floor(g[j] + 1e-9)); e = max(g[j] - i, 0)
        C[m, j] = add([S[a, i % n], S[a, (i + 1) % n], S[a + 1, i % n], S[a + 1, (i + 1) % n]], [(1 - f) * (1 - e), (1 - f) * e, f * (1 - e), f * e])
quads = [(C[m, j], C[m, (j + 1) % NJ], C[m + 1, (j + 1) % NJ], C[m + 1, j]) for m in range(NR) for j in range(NJ)]
patch = [1 if m < o.span else 3 if m < o.span + o.hub else 2 for m in range(NR) for j in range(NJ)]

# --- tip caps: 2 x M quads. Middle line: the point of the fine cap half way between the sides
used = np.zeros(len(Q), bool)
for r in range(R):
    for k in range(n): used[he[(S[r, k], S[r, (k + 1) % n])][0] if not flip else he[(S[r, (k + 1) % n], S[r, k])][0]] = True
capq = np.where(~used)[0]; print("quads of the caps", len(capq))
tri = np.concatenate([Q[capq][:, [0, 1, 2]], Q[capq][:, [0, 2, 3]]])
def pierce(p, sgn):
    """fine point above p in direction z"""
    t = tri[sgn * X[tri[:, 0], 2] > 0]; a, b, c = X[t[:, 0], :2], X[t[:, 1], :2], X[t[:, 2], :2]
    d = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]; d = np.where(d == 0, 1e-300, d); q = p[:2] - a
    v = (q[:, 0] * (c - a)[:, 1] - q[:, 1] * (c - a)[:, 0]) / d; u = ((b - a)[:, 0] * q[:, 1] - (b - a)[:, 1] * q[:, 0]) / d
    bad = np.maximum(np.maximum(-v, -u), u + v - 1); k = int(np.argmin(bad))
    if bad[k] > 1e-6: print("  cap point outside by", bad[k])
    v, u = max(v[k], 0), max(u[k], 0); return [*t[k], t[k][0]], [1 - u - v, v, u, 0.0]
capnodes = []
col = lambda: np.einsum("kc,kcd->kd", np.array(wts), X[np.array(ids)])
for m, sgn in ((0, 1), (NR, -1)):
    c = col()[C[m]]; left = [C[m, 2 + k] for k in range(M + 1)]; right = [C[m, (NJ - k) % NJ] for k in range(M + 1)]
    middle = [C[m, 1]] + [add(*pierce(0.5 * (c[2 + k] + c[(NJ - k) % NJ]), sgn)) for k in range(1, M)] + [C[m, M + 3]]
    capnodes += [((m, middle[k]), 2 + k, (NJ - k) % NJ) for k in range(1, M)]
    for k in range(M):
        for s, t in ((left, middle), (middle, right)):
            q = (s[k], s[k + 1], t[k + 1], t[k]); quads.append(q if sgn > 0 else q[::-1]); patch.append(1 if sgn > 0 else 2)
ids, wts, quads, patch = np.array(ids), np.array(wts), np.array(quads), np.array(patch)

# --- layers
kk = np.concatenate([[0], np.linspace(o.first, o.last, o.layers)])
V = np.empty((len(kk), len(ids), 3))
for m, k in enumerate(kk):
    a = min(int(k), len(P) - 2); V[m] = np.einsum("kc,kcd->kd", wts, (1 - (k - a)) * P[a][ids] + (k - a) * P[a + 1][ids])

def unit(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)
def round_edge():
    """The wall at the trailing edge becomes a half circle of diameter o.round that ends where the blade ended, and
    the sides next to it move out to meet it. The columns there leave the wall along its normal and go over to the
    old ones; their first layers are o.edge_first times as high."""
    H, NEAR, REACH = 0.025, 0.007, 0.15; W = V.copy(); caps = {}
    cum = np.concatenate([np.zeros((1, len(ids))), np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=2), 0)])
    ztip = np.abs(W[0, :, 2]).max(); tipw = lambda z: float(smooth(1.2 - (ztip - z) / 0.1)); done = np.zeros(len(ids), bool)
    def column(i, wall, normal, f):
        """new column of point i: wall point, normal (None: only moved) and strength f of the thicker layers"""
        thick = max(f * (o.edge_first - 1), tipw(abs(W[0, i, 2])) * (o.tip_first - 1)); done[i] = True
        c = cum[:, i]; h = c + thick * c / (1 + c / 0.003); h = np.minimum(h, c[-1]); h[-1] = c[-1]
        old = np.stack([np.interp(h, c, W[:, i, d]) for d in range(3)], 1)
        new = old + (1 - smooth(c / H)[:, None]) * (wall - W[0, i]); t = smooth(c / NEAR)[:, None]
        V[:, i] = new if normal is None else (1 - t) * (wall + h[:, None] * normal) + t * new
    for m in range(NR + 1):
        ring = C[m]; z = np.abs(W[0, ring, 2]).mean(); w = float(rounded(z))
        if w == 0: continue
        jt = M + 3 if W[0, ring, 2].mean() > 0 else 1; p = W[0, ring]; at_ = lambda k: (jt + k) % NJ
        rad = max(o.round, np.linalg.norm(p[at_(1)] - p[at_(-1)])) / 2
        # directions in the plane of the section: normals of the two sides there, aft between them
        flat = lambda x: unit(x * np.array([1, 1, 0.0]))
        tip_ = p[jt]; nrm = [flat(sum(flat(W[2, ring[at_(g * k)]] - W[0, ring[at_(g * k)]]) for k in (4, 5, 6, 7, 8))) for g in (-1, 1)]
        aft = flat(nrm[0] + nrm[1]); aft = aft * np.sign(aft @ (tip_ - p.mean(0))); up = flat(p[at_(1)] - p[at_(-1)]); up = flat(up - aft * (up @ aft))
        tangent = [np.arctan2(v @ up, v @ aft) for v in nrm]  # angles where the arc meets the sides
        chord = np.linalg.norm(p - tip_, axis=1).max(); center = tip_ - rad * aft; move = np.zeros((NJ, 3)); strength = np.zeros(NJ)
        for k in range(-(M + 1), M + 2):
            j = at_(k); s_ = np.linalg.norm(p[j] - tip_); fade = float(1 - smooth((s_ - rad) / (REACH * chord))) * w
            strength[j] = fade; out = W[1, ring[j]] - W[0, ring[j]]; nz = unit(out)[2]
            if abs(k) <= 2:
                a = abs(k) / 2 * tangent[k > 0]; n_ = np.cos(a) * aft + np.sin(a) * up; wall = center + rad * n_; wall[2] = p[j][2]
                move[j] = w * (wall - p[j]); old = unit(out) * 1.0
                n_ = np.sqrt(max(1 - nz * nz, 0)) * n_ + np.array([0, 0, nz]); n_ = unit(w * n_ + (1 - w) * old)
                column(ring[j], p[j] + move[j], n_, fade)
            elif fade > 0:
                e = at_(2 if k > 0 else -2); v_ = nrm[k > 0]; lack = rad - (p[e] - center) @ v_
                move[j] = lack * fade * flat(out)
                column(ring[j], p[j] + move[j], None, fade)
        caps[m] = (move, strength)
    for k, (i, l, r) in enumerate(capnodes):  # between the two sides
        m, jl, jr = i[0], l, r; move, strength = caps[m]
        column(i[1], W[0, i[1]] + 0.5 * (move[jl] + move[jr]), None, 0.5 * (strength[jl] + strength[jr]))
    if o.tip_first > 1:  # the first layers thicker all over the last 0.1 m of the blade
        for i in np.where(~done & (ztip - np.abs(W[0, :, 2]) < 0.12))[0]: column(i, W[0, i], None, 0)
if o.round: round_edge()

def gll(N):
    L = np.polynomial.legendre.Legendre.basis(N); return np.concatenate([[-1], np.sort(L.deriv().roots().real), [1]])
def jac(q, N):
    """Jacobian (min over nodes, scaled by the edge lengths there) of the straight hexes of all layers"""
    x = gll(N); lo, hi = (1 - x) / 2, (1 + x) / 2; out = []
    f = lambda i, j: [(lo[i] * lo[j]), (hi[i] * lo[j]), (hi[i] * hi[j]), (lo[i] * hi[j])]
    for m in range(len(kk) - 1):
        B, T = V[m][q], V[m + 1][q]; worst = np.full(len(q), 9.0); least = np.full(len(q), 9e9)
        for i in range(N + 1):
            for j in range(N + 1):
                w = f(i, j)
                d = lambda F, e: (lo[j] * (F[:, 1] - F[:, 0]) + hi[j] * (F[:, 2] - F[:, 3])) if e == 0 else (lo[i] * (F[:, 3] - F[:, 0]) + hi[i] * (F[:, 2] - F[:, 1]))
                t = sum(w[c] * (T[:, c] - B[:, c]) for c in range(4))
                for k in range(N + 1):
                    r, s = lo[k] * d(B, 0) + hi[k] * d(T, 0), lo[k] * d(B, 1) + hi[k] * d(T, 1)
                    J = np.einsum("ab,ab->a", np.cross(r, s), t); le = np.linalg.norm(r, axis=1) * np.linalg.norm(s, axis=1) * np.linalg.norm(t, axis=1)
                    worst = np.minimum(worst, J / le); least = np.minimum(least, J)
        out.append(worst)
    return np.array(out)
v = np.median(jac(quads, 1), 0); turned = v < 0; quads[turned] = quads[turned][:, ::-1]
print("quads turned round: rings %d of %d, caps %d of %d" % (turned[:NR * NJ].sum(), NR * NJ, turned[NR * NJ:].sum(), 4 * M))
def improve(goal, reach=0.25):
    """Raise the scaled Jacobian at the corners of the elements within reach of the tips to goal. Only angles count,
    so thin layers stay thin. Wall points stay, and moving a point costs more where the layers are thin."""
    from scipy.optimize import minimize
    n_, L = len(ids), len(kk); zw = np.abs(V[0][:, 2]); near = zw.max() - zw < reach; qs = quads[near[quads].any(1)]
    hexes = np.concatenate([np.concatenate([qs + m * n_, qs + (m + 1) * n_], 1) for m in range(L - 1)])
    corner = [(0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6), (3, 0, 2, 7), (4, 7, 5, 0), (5, 4, 6, 1), (6, 5, 7, 2), (7, 6, 4, 3)]
    T4 = np.concatenate([hexes[:, c] for c in corner]); x0 = V.reshape(-1, 3).copy()
    free = np.zeros((L, n_), bool); free[1:, near] = True; free = np.where(free.ravel())[0]; num = np.full(len(x0), -1); num[free] = np.arange(len(free))
    gap = np.linalg.norm(np.diff(V, axis=0), axis=2); ell = np.concatenate([gap[:1], np.minimum(gap[:-1], gap[1:]), gap[-1:]]).ravel()[free][:, None]
    def f(u):
        x = x0.copy(); x[free] += u.reshape(-1, 3) * ell; p = x[T4]; a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
        la, lb, lc = (np.linalg.norm(w, axis=1) for w in (a, b, c)); s_ = 1 / (la * lb * lc); bc, ca, ab = np.cross(b, c), np.cross(c, a), np.cross(a, b)
        J = np.einsum("ab,ab->a", a, bc) * s_; lack = np.maximum(goal - J, 0); g = np.zeros_like(x); dE = (-2 * lack)[:, None]
        for k, (w, cr, l) in enumerate(((a, bc, la), (b, ca, lb), (c, ab, lc))):
            d = dE * (cr * s_[:, None] - (J / l ** 2)[:, None] * w)
            for e in range(3): g[:, e] += np.bincount(T4[:, k + 1], d[:, e], len(x)) - np.bincount(T4[:, 0], d[:, e], len(x))
        f.J = J; return (lack ** 2).sum() + 1e-3 * (u ** 2).sum(), (g[free] * ell).ravel() + 2e-3 * u
    u = np.zeros(3 * len(free)); f(u); print("improve: corners below %.2f: %d, worst %.3f" % (goal, (f.J < goal).sum(), f.J.min()), end="")
    u = minimize(f, u, jac=True, method="L-BFGS-B", options=dict(maxiter=600, maxfun=800, maxcor=20)).x; f(u); x0[free] += u.reshape(-1, 3) * ell; V[:] = x0.reshape(V.shape)
    d = np.linalg.norm(u.reshape(-1, 3), axis=1); print(" -> %d, worst %.3f; points moved by at most %.2f layer heights, %d of %d by more than 0.1" % ((f.J < goal).sum(), f.J.min(), d.max(), (d > 0.1).sum(), len(d)))
if o.improve: improve(o.improve)
v = jac(quads, 5)
E = v.size; print("surface quads", len(quads), "layers", len(kk) - 1, "elements", E)
print("scaled Jacobian at the points of order 5: min %.3f, 0.1%% %.3f, 1%% %.3f, median %.3f; inverted elements %d" % (v.min(), *np.percentile(v, [0.1, 1, 50]), (v <= 0).sum()))
for name, s in (("caps", slice(NR * NJ, None)), ("rings", slice(0, NR * NJ))):
    print("  %s: min %.3f, inverted %d" % (name, v[:, s].min(), (v[:, s] <= 0).sum()))
for m, k in np.argwhere(v < 0.1)[:15]: print("  bad: layer", m, "at", V[m][quads[k]].mean(0).round(4), "scaled Jacobian %.3f" % v[m, k])
h1 = np.linalg.norm(V[1] - V[0], axis=1); print("first element height %.1e .. %.1e (median %.1e); first point of order 5 at %.1e" % (h1.min(), h1.max(), np.median(h1), np.median(h1) * (gll(5)[1] + 1) / 2))
T = np.median(np.linalg.norm(np.diff(V, axis=0), axis=2), 1); print("layer heights", " ".join("%.1e" % t for t in T), " largest ratio %.2f" % (T[1:] / T[:-1]).max())
ed = np.linalg.norm(V[0][quads] - V[0][np.roll(quads, -1, 1)], axis=2); print("wall edges %.1e .. %.1e" % (ed.min(), ed.max()))

# --- distance of the straight faces from the fine wall: to the plane of the nearest fine quad (sampled 6 x 6)
u = (np.arange(6) + 0.5) / 6; F = X[Q]; pts = np.concatenate([(1 - a) * (1 - b) * F[:, 0] + a * (1 - b) * F[:, 1] + a * b * F[:, 2] + (1 - a) * b * F[:, 3] for a in u for b in u])
Nq = np.cross(F[:, 2] - F[:, 0], F[:, 3] - F[:, 1]); Nq /= np.linalg.norm(Nq, axis=1)[:, None]
tree = cKDTree(pts); gap = np.zeros(len(quads)); q = V[0][quads]
for a in np.linspace(0, 1, 7):
    for b in np.linspace(0, 1, 7):
        x = (1 - a) * (1 - b) * q[:, 0] + a * (1 - b) * q[:, 1] + a * b * q[:, 2] + (1 - a) * b * q[:, 3]
        k = tree.query(x)[1]; gap = np.maximum(gap, np.abs(np.einsum("ab,ab->a", x - pts[k], Nq[k % len(Q)])))
zq = np.abs(q[:, :, 2].mean(1)); jq = np.arange(len(quads)) % NJ
for a, b in ((0, 0.57), (0.57, 1.3), (1.3, 3), (3, 4.9), (4.9, 6)):
    t = (zq >= a) & (zq < b); print("  gap to the true surface, |z| %.1f-%.1f m: max %.2f mm, 99%% %.2f mm, median %.3f mm" % (a, b, 1e3 * gap[t].max(), 1e3 * np.percentile(gap[t], 99), 1e3 * np.median(gap[t])))
for k in np.argsort(-gap)[:400:25]: print("  large gap %.2f mm at" % (1e3 * gap[k]), q[k].mean(0).round(3), "ring %d line %d" % (k // NJ, k % NJ) if k < NR * NJ else "cap", "size %.1f x %.1f mm" % (1e3 * np.linalg.norm(q[k, 1] - q[k, 0]), 1e3 * np.linalg.norm(q[k, 3] - q[k, 0])))

# --- output
xyz, bcs = [], []
for m in range(len(kk) - 1):
    for k, qd in enumerate(quads):
        c = np.concatenate([V[m][qd], V[m + 1][qd]]); e = len(xyz) + 1
        xyz.append(struct.pack("<25d", 0.0, *c.T.ravel()))
        if m == 0: bcs.append(struct.pack("<7d8s", e, 5, 0, 0, 0, 0, patch[k], b"MSH     "))
        if m == len(kk) - 2: bcs.append(struct.pack("<7d8s", e, 6, 0, 0, 0, 0, 4, b"MSH     "))
write_re2(os.path.join(o.dir, "phasevi.re2"), xyz, [], bcs)
np.savez(os.path.join(o.dir, "phasevi_coarse.npz"), V=V, quads=quads, patch=patch, gap=gap, jac=v, C=C)
print("wrote phasevi.re2", os.path.getsize(os.path.join(o.dir, "phasevi.re2")) // 10**6, "MB")

# --- pictures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
fig, ax = plt.subplots(2, 2, figsize=(15, 11)); W0 = V[0]
front = np.einsum("ab,b->a", np.cross(q[:, 1] - q[:, 0], q[:, 3] - q[:, 0]), [1, 0, 0]); front = front * np.sign(np.median(np.einsum("ab,ab->a", np.cross(q[:, 1] - q[:, 0], q[:, 3] - q[:, 0]), V[3][quads].mean(1) - q.mean(1))))
def surf(a, sel, d, title):
    a.add_collection(PolyCollection(q[sel][:, :, d], facecolor="#dbe9fb", edgecolor="#1b4f91", lw=0.5)); a.autoscale(); a.set_aspect("equal"); a.set_title(title, loc="left")
surf(ax[0, 0], (front > 0) & (q[:, :, 2].mean(1) > 0), [2, 1], "One blade, seen along the rotor axis (span z, chord y; m)")
surf(ax[0, 1], (front > 0) & (q[:, :, 2].min(1) > 4.7), [2, 1], "Tip, same view")
surf(ax[1, 0], (np.arange(len(q)) >= NR * NJ) & (q[:, :, 2].mean(1) > 0), [1, 0], "Tip cap, seen along the span")
m = int(np.argmin(np.abs(V[0][C].mean(1)[:, 2] - 3.8))); sec = V[:, C[m]]; a = ax[1, 1]
for k in range(len(kk)): a.plot(*np.vstack([sec[k], sec[k][:1]])[:, [1, 0]].T, color="#1b4f91", lw=0.6)
for j in range(NJ): a.plot(*sec[:, j][:, [1, 0]].T, color="#1b4f91", lw=0.6)
le = sec[0][1]; a.set_xlim(le[1] - 0.06, le[1] + 0.03); a.set_ylim(le[0] - 0.035, le[0] + 0.035); a.set_aspect("equal"); a.set_title("Leading edge, section at z = 3.8 m", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(o.dir, "phasevi_mesh.png"), dpi=130)
hgt = np.linalg.norm(V[-1] - V[0], axis=1); print("outer boundary %.2f .. %.2f m from the wall, outer elements %.3f m high" % (hgt.min(), hgt.max(), T[-1]))
print("FINISHED")
