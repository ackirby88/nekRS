"""Phase VI hex mesh: the layers of nodes above the wall, and the block structure of the wall's quads"""
import numpy as np, time, sys
from collections import Counter
W = sys.argv[1]
f = open("/glade/work/akirby/grids/NREL-PhaseVI/hex/phasevi.nrel/NSU3D-unformatted-dp/nrelvi_nearbody.mcell.unf", "rb")
def rec(t):
    n = int(np.fromfile(f, ">i4", 1)[0]); a = np.fromfile(f, t, n // np.dtype(t).itemsize); f.seek(4, 1); return a
t0 = time.time(); say = lambda *a: print("%6.0fs" % (time.time() - t0), *a, flush=True)
rec(">i4"); rec(">i4")
H = np.stack([rec(">i4").astype(np.int32) - 1 for _ in range(8)], 1)
X = np.stack([rec(">f8").astype(float) for _ in range(3)], 1)
B = np.stack([rec(">i4").astype(np.int32) - 1 for _ in range(4)], 1); rec(">i4"); pat = rec(">i4").astype(int)
say("read", H.shape, X.shape, "patches", Counter(pat.tolist()))
for p in np.unique(pat): say("patch", p, "box", X[B[pat == p]].min((0, 1)).round(3), X[B[pat == p]].max((0, 1)).round(3))
q = B[pat < 4]; qp = pat[pat < 4]; wall = np.unique(q)
loc = -np.ones(len(X), np.int32); loc[wall] = np.arange(len(wall)); Q = loc[q]; nw = len(wall); nq = len(Q)
say("wall nodes", nw, "quads", nq)

# layers
layer = -np.ones(len(X), np.int16); layer[wall] = 0; L = [wall.copy()]
E = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
pos = -np.ones(len(X), np.int32); pos[wall] = np.arange(nw); left = np.arange(len(H))
while len(left):
    k = len(L) - 1; on = layer[H[left]] == k; sel = on.sum(1) == 4
    if not sel.any(): break
    h = H[left[sel]]; o = on[sel]; up = -np.ones(nw, np.int32)
    for a, b in E:
        for a, b in ((a, b), (b, a)):
            m = o[:, a] & ~o[:, b]; up[pos[h[m, a]]] = h[m, b]
    if (up < 0).any() or len(np.unique(up)) != nw or (layer[up] >= 0).any(): say("layer", k, "irregular", (up < 0).sum(), len(np.unique(up))); break
    layer[up] = k + 1; pos[up] = np.arange(nw); L.append(up); left = left[~sel]
say("layers of nodes", len(L), "hexes left", len(left), "nodes without layer", int((layer < 0).sum()))
P = X[np.array(L)]; np.savez(W + "/phasevi_layers.npz", P=P, Q=Q, patch=qp)
d = np.linalg.norm(np.diff(P, axis=0), axis=2); say("layer thickness (median) ", np.median(d, 1)[[0, 1, 5, 10, 20, 40, 60, -1]]); say("wall spacing min/median/max", d[0].min(), np.median(d[0]), d[0].max(), "height", np.percentile(d.sum(0), [0, 50, 100]))

# block structure
val = np.bincount(Q.ravel(), minlength=nw); say("valence", dict(Counter(val.tolist())))
he = {}
for i, r in enumerate(Q.tolist()):
    for j in range(4): he[(r[j], r[(j + 1) % 4])] = (i, j)
say("edges without a twin", sum((b, a) not in he for a, b in he))
Ql = Q.tolist(); vall = val.tolist(); mark = set(); nline = 0
def straight(a, b):
    i, j = he[(a, b)]; c = Ql[i][(j + 2) % 4]; g, m = he[(c, b)]; return Ql[g][(m + 2) % 4]
irr = [v for v in range(nw) if vall[v] != 4]; out = {v: [] for v in irr}
for a, b in he:
    if a in out: out[a].append(b)
for v in irr:
    for b in out[v]:
        a = v; nline += 1; k = 0
        while (a, b) not in mark:
            mark.add((a, b)); mark.add((b, a)); k += 1
            if vall[b] != 4: break
            a, b = b, straight(a, b)
say("irregular nodes", len(irr), "lines", nline, "marked edges", len(mark) // 2, "of", len(he) // 2)
pb = [(a, b) for (a, b), (i, j) in he.items() if qp[i] != qp[he[(b, a)][0]]]
say("patch boundary edges", len(pb) // 2, "on block lines", sum(e in mark for e in pb) // 2)
block = -np.ones(nq, int); ij = np.zeros((nq, 2), int); dims = []
for s in range(nq):
    if block[s] >= 0: continue
    nb = len(dims); block[s] = nb; st = [(s, 0)]; ij[s] = 0; rot = {s: 0}; mem = [s]
    while st:
        i, r = st.pop()
        for j in range(4):
            a, b = Ql[i][j], Ql[i][(j + 1) % 4]
            if (a, b) in mark: continue
            g, m = he[(b, a)]
            if block[g] >= 0: continue
            dr = (j + r) % 4; ij[g] = ij[i] + [(0, -1), (1, 0), (0, 1), (-1, 0)][dr]; rr = (dr + 2 - m) % 4
            block[g] = nb; mem.append(g); st.append((g, rr))
    e = ij[mem]; ij[mem] = e - e.min(0); n = e.max(0) - e.min(0) + 1; dims.append((int(n[0]), int(n[1]), len(mem)))
D = np.array(dims); say("blocks", len(D), "not rectangular", int((D[:, 0] * D[:, 1] != D[:, 2]).sum()))
for k in np.argsort(-D[:, 2])[:60]:
    c = P[0][Q[block == k]].reshape(-1, 3); say("  block", D[k], "patch", np.unique(qp[block == k]), "box", c.min(0).round(2), c.max(0).round(2))
say("short sides (1,2,3,4,5-8 quads):", [int(((D[:, :2] >= a) & (D[:, :2] <= b)).sum()) for a, b in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 8))], "of", 2 * len(D))
for c in (2, 3, 4, 5, 6, 8, 10):
    ns = int((np.ceil(D[:, 0] / c) * np.ceil(D[:, 1] / c)).sum()); say("merge", c, "surface elements", ns, "volume elements with layers merged alike", ns * -(-79 // c))
np.savez(W + "/phasevi_blocks.npz", block=block, ij=ij, dims=D)
say("DONE")
