"""Deterministic population-aware 2-edge-connected railway designer.

Usage:
    python entry.py city.json network.json

Algorithm:
1. Build a portfolio of bridge-free (2-edge-connected) backbones spanning all
   input peaks:
     - Population-aware MST + greedy bridge-covering augmentation (peak-to-peak
       and peak-to-edge Steiner T-junctions)
     - Pure Euclidean MST + bridge augmentation
     - Multi-start 2-opt TSP tour
   Split all edge crossings into shared interchange nodes, repair mean pairwise
   detour with crossing-aware population-weighted chords, reverse-delete the
   longest redundant edges while keeping all peaks 2-edge-connected and mean
   detour <= TARGET_DET, and relax non-peak Steiner junctions via safe Weiszfeld
   steps.
2. Multi-pass corridor bending: bend long core edges laterally toward nearby
   dense uncovered clusters (quadratic length cost ~2h^2/L vs linear h for a
   spur) while keeping detour <= TARGET_DET and cut-off share strictly 0.0000.
3. Multi-config Prize-Collecting Steiner Tree feeder network covering
   TARGET_NEAR within SAFE_R = 0.985 km (14.7 m margin even midway between
   the scorer's 0.05 km samples). Connect chosen disk centers to the exact
   closest point on any existing segment via Prim MST, then prune redundant and
   lowest-value leaves and pull tips back to minimum covering length. Select
   the shortest end-to-end network across all backbone and feeder candidates.
"""
from __future__ import annotations

import json
import math
import sys
import networkx as nx
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

HALF = 30.0
# Worst-case offset midway between 0.05 km samples is 0.025 km.
# sqrt(0.985^2 + 0.025^2) = 0.9853 km < 1.0000 km (~14.7 m safety margin).
SAFE_R = 0.985
TARGET_DET = 1.30
TARGET_NEAR = 0.780
CORE_SNAP = 0.03


def clamp_box(p: np.ndarray) -> np.ndarray:
    return np.clip(p, -HALF, HALF)


def seg_closest_pt(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    ab = b - a
    d2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if d2 < 1e-12:
        return a.copy(), 0.0
    t = float(((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / d2)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return a + t * ab, t


def closest_pt_on_segments(p: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> tuple[int, np.ndarray, float]:
    ab = seg_b - seg_a
    ab2 = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
    apx = p[0] - seg_a[:, 0]
    apy = p[1] - seg_a[:, 1]
    t = np.where(ab2 > 1e-12, (apx * ab[:, 0] + apy * ab[:, 1]) / np.maximum(ab2, 1e-12), 0.0)
    np.clip(t, 0.0, 1.0, out=t)
    qx = seg_a[:, 0] + t * ab[:, 0]
    qy = seg_a[:, 1] + t * ab[:, 1]
    d2 = (p[0] - qx) ** 2 + (p[1] - qy) ** 2
    best = int(np.argmin(d2))
    return best, np.array([qx[best], qy[best]], float), float(math.sqrt(d2[best]))


def seg_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray | None:
    r = b - a
    s = d - c
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) < 1e-12:
        return None
    qp = c - a
    t = float(qp[0] * s[1] - qp[1] * s[0]) / denom
    u = float(qp[0] * r[1] - qp[1] * r[0]) / denom
    if 1e-5 < t < 1.0 - 1e-5 and 1e-5 < u < 1.0 - 1e-5:
        return a + t * r
    return None


def dist_pts_to_seg(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    d2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if d2 < 1e-12:
        return np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
    t = ((pts[:, 0] - a[0]) * ab[0] + (pts[:, 1] - a[1]) * ab[1]) / d2
    np.clip(t, 0.0, 1.0, out=t)
    return np.hypot(pts[:, 0] - (a[0] + t * ab[0]), pts[:, 1] - (a[1] + t * ab[1]))


def split_crossings(pts: np.ndarray, edges: list[tuple[int, int]], max_splits: int = 120) -> tuple[np.ndarray, list[tuple[int, int]]]:
    plist = [np.array(p, float) for p in pts]
    E = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in edges if a != b}
    for _ in range(max_splits):
        elist = sorted(E)
        found = False
        for i1 in range(len(elist)):
            a, b = elist[i1]
            pa, pb = plist[a], plist[b]
            ax0 = pa[0] if pa[0] < pb[0] else pb[0]
            ax1 = pb[0] if pa[0] < pb[0] else pa[0]
            ay0 = pa[1] if pa[1] < pb[1] else pb[1]
            ay1 = pb[1] if pa[1] < pb[1] else pa[1]
            for i2 in range(i1 + 1, len(elist)):
                c, d = elist[i2]
                if c == a or c == b or d == a or d == b:
                    continue
                pc, pd = plist[c], plist[d]
                cx0 = pc[0] if pc[0] < pd[0] else pd[0]
                cx1 = pd[0] if pc[0] < pd[0] else pc[0]
                if cx1 < ax0 or cx0 > ax1:
                    continue
                cy0 = pc[1] if pc[1] < pd[1] else pd[1]
                cy1 = pd[1] if pc[1] < pd[1] else pc[1]
                if cy1 < ay0 or cy0 > ay1:
                    continue
                ix = seg_intersect(pa, pb, pc, pd)
                if ix is None:
                    continue
                nid = None
                for nc in (a, b, c, d):
                    if math.hypot(plist[nc][0] - ix[0], plist[nc][1] - ix[1]) < CORE_SNAP:
                        nid = nc
                        break
                if nid is None:
                    nid = len(plist)
                    plist.append(clamp_box(ix))
                E.discard((a, b))
                E.discard((c, d))
                for u in (a, b, c, d):
                    if u != nid:
                        E.add((min(u, nid), max(u, nid)))
                found = True
                break
            if found:
                break
        if not found:
            break
    return np.asarray(plist, float), sorted(E)


def build_G(pts: np.ndarray, edges: list[tuple[int, int]]) -> nx.Graph:
    G = nx.Graph()
    for i in range(len(pts)):
        G.add_node(i)
    for a, b in edges:
        if a != b:
            G.add_edge(int(a), int(b), w=float(math.hypot(pts[a, 0] - pts[b, 0], pts[a, 1] - pts[b, 1])))
    return G


def peaks_2ec(G: nx.Graph, k: int) -> bool:
    if 0 not in G:
        return False
    comp = nx.node_connected_component(G, 0)
    if len(comp) < k:
        return False
    for p in range(k):
        if p not in comp:
            return False
    H = G if len(comp) == G.number_of_nodes() else G.subgraph(comp)
    bridges = list(nx.bridges(H))
    if not bridges:
        return True
    F = H.copy()
    F.remove_edges_from(bridges)
    c0 = nx.node_connected_component(F, 0)
    return all(p in c0 for p in range(k))


def compact_graph(pts: np.ndarray, G: nx.Graph, k: int, drop_deg2: bool = False) -> tuple[np.ndarray, nx.Graph]:
    G = G.copy()
    while True:
        rm = [u for u in G.nodes() if u >= k and G.degree(u) <= 1]
        if not rm:
            break
        G.remove_nodes_from(rm)
    if drop_deg2:
        changed = True
        while changed:
            changed = False
            for u in list(G.nodes()):
                if u < k or G.degree(u) != 2:
                    continue
                a, b = list(G.neighbors(u))
                if a == b or G.has_edge(a, b):
                    continue
                w_old = G[u][a]["w"] + G[u][b]["w"]
                w_new = float(math.hypot(pts[a, 0] - pts[b, 0], pts[a, 1] - pts[b, 1]))
                if w_new <= w_old + 1e-6:
                    G.remove_node(u)
                    G.add_edge(a, b, w=w_new)
                    changed = True
    used = list(range(k)) + sorted(u for u in G.nodes() if u >= k)
    remap = {u: i for i, u in enumerate(used)}
    npts = pts[used].copy()
    nedges = [(remap[u], remap[v]) for u, v in G.edges()]
    return npts, build_G(npts, nedges)


def get_peak_dist(G: nx.Graph, k: int) -> np.ndarray:
    dist = np.zeros((k, k), float)
    for i in range(k):
        d = nx.single_source_dijkstra_path_length(G, i, weight="w")
        for j in range(k):
            dist[i, j] = d[j]
    return dist


def mean_det(dist: np.ndarray, D: np.ndarray, iu: tuple[np.ndarray, np.ndarray]) -> float:
    return float((dist[iu] / D[iu]).mean())


def total_len(G: nx.Graph) -> float:
    return float(sum(d["w"] for _, _, d in G.edges(data=True)))


def edge_pop_share(pa: np.ndarray, pb: np.ndarray, xy: np.ndarray, pops: np.ndarray, tot: float, r: float = SAFE_R) -> float:
    minx, maxx = min(pa[0], pb[0]) - r, max(pa[0], pb[0]) + r
    miny, maxy = min(pa[1], pb[1]) - r, max(pa[1], pb[1]) + r
    m = (xy[:, 0] >= minx) & (xy[:, 0] <= maxx) & (xy[:, 1] >= miny) & (xy[:, 1] <= maxy)
    if not np.any(m):
        return 0.0
    d = dist_pts_to_seg(xy[m], pa, pb)
    return float(pops[m][d <= r].sum() / tot)


def compute_coverage_mask(pts: np.ndarray, edges: list[tuple[int, int]], xy: np.ndarray, radius: float = SAFE_R) -> np.ndarray:
    if not edges:
        return np.zeros(len(xy), dtype=bool)
    samples = []
    for a, b in edges:
        pa, pb = pts[a], pts[b]
        d = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
        m = max(2, int(d / 0.05) + 1)
        t = np.linspace(0.0, 1.0, m)[:, None]
        samples.append(pa + (pb - pa) * t)
    spts = np.vstack(samples)
    return cKDTree(spts).query(xy)[0] <= radius


def relax_steiner_safe(pts: np.ndarray, G: nx.Graph, k: int, D: np.ndarray, iu: tuple, target_det: float, n_iters: int = 12) -> np.ndarray:
    pts = pts.copy()
    for _ in range(n_iters):
        moved = False
        for u in list(G.nodes()):
            if u < k:
                continue
            nbs = list(G.neighbors(u))
            if len(nbs) < 3:
                continue
            num = np.zeros(2)
            den = 0.0
            for v in nbs:
                d = math.hypot(pts[u, 0] - pts[v, 0], pts[u, 1] - pts[v, 1])
                if d > 1e-4:
                    num += pts[v] / d
                    den += 1.0 / d
            if den <= 0.0:
                continue
            cand = clamp_box(num / den)
            if math.hypot(cand[0] - pts[u, 0], cand[1] - pts[u, 1]) < 1e-3:
                continue
            old = pts[u].copy()
            old_w = [(v, G[u][v]["w"]) for v in nbs]
            pts[u] = cand
            for v in nbs:
                G[u][v]["w"] = float(math.hypot(pts[u, 0] - pts[v, 0], pts[u, 1] - pts[v, 1]))
            if mean_det(get_peak_dist(G, k), D, iu) <= target_det:
                moved = True
            else:
                pts[u] = old
                for v, w in old_w:
                    G[u][v]["w"] = w
        if not moved:
            break
    return pts


def reverse_delete(G: nx.Graph, k: int, D: np.ndarray, iu: tuple, target_det: float | None) -> None:
    scored = sorted(G.edges(data=True), key=lambda e: -e[2]["w"])
    for u, v, data in scored:
        if not G.has_edge(u, v):
            continue
        w = data["w"]
        G.remove_edge(u, v)
        if not peaks_2ec(G, k):
            G.add_edge(u, v, w=w)
            continue
        if target_det is not None:
            if mean_det(get_peak_dist(G, k), D, iu) > target_det:
                G.add_edge(u, v, w=w)


def repair_detour(
    pts: np.ndarray,
    G: nx.Graph,
    k: int,
    D: np.ndarray,
    iu: tuple,
    target_det: float,
    pop_pair_bonus: np.ndarray | None = None,
) -> tuple[np.ndarray, nx.Graph]:
    dist = get_peak_dist(G, k)
    cur_det = mean_det(dist, D, iu)
    steps = 0
    while cur_det > target_det and steps < 40:
        steps += 1
        best_sc = 0.0
        best_uv = None
        for u in range(k):
            for v in range(u + 1, k):
                if G.has_edge(u, v):
                    continue
                w = float(D[u, v])
                if dist[u, v] <= w * 1.06:
                    continue
                nd = np.minimum(
                    dist,
                    np.minimum(dist[:, u:u + 1] + w + dist[v:v + 1, :], dist[:, v:v + 1] + w + dist[u:u + 1, :]),
                )
                gain = float(((dist[iu] - nd[iu]) / D[iu]).mean())
                if pop_pair_bonus is not None:
                    sc = gain / max(0.35 * w, w - pop_pair_bonus[u, v])
                else:
                    sc = gain / w
                if sc > best_sc:
                    best_sc = sc
                    best_uv = (u, v)
        if best_uv is None:
            break
        u, v = best_uv
        G.add_edge(u, v, w=float(D[u, v]))
        pts, edges = split_crossings(pts, list(G.edges()))
        G = build_G(pts, edges)
        pts, G = compact_graph(pts, G, k, drop_deg2=False)
        dist = get_peak_dist(G, k)
        cur_det = mean_det(dist, D, iu)

    reverse_delete(G, k, D, iu, target_det)
    pts, G = compact_graph(pts, G, k, drop_deg2=True)
    pts = relax_steiner_safe(pts, G, k, D, iu, target_det, n_iters=12)
    reverse_delete(G, k, D, iu, target_det)
    pts, G = compact_graph(pts, G, k, drop_deg2=True)
    pts = relax_steiner_safe(pts, G, k, D, iu, target_det, n_iters=8)
    return pts, G


def builder_mst_2ec(P: np.ndarray, D: np.ndarray, pop_pair_bonus: np.ndarray | None = None) -> tuple[np.ndarray, nx.Graph]:
    k = len(P)
    M = minimum_spanning_tree(D).tocoo()
    G = nx.Graph()
    for i in range(k):
        G.add_node(i)
    for a, b in zip(M.row, M.col):
        G.add_edge(int(a), int(b), w=float(D[a, b]))
    pts = P.copy()
    while not peaks_2ec(G, k):
        bridges = list(nx.bridges(G))
        F = G.copy()
        F.remove_edges_from(bridges)
        comps = list(nx.connected_components(F))
        cid = {u: ci for ci, comp in enumerate(comps) for u in comp}
        peak_cnt = [sum(1 for u in comp if u < k) for comp in comps]
        T = nx.Graph()
        for ci in range(len(comps)):
            T.add_node(ci)
        bmap = {}
        for u, v in bridges:
            cu, cv = cid[u], cid[v]
            T.add_edge(cu, cv)
            bmap[(min(cu, cv), max(cu, cv))] = G[u][v]["w"]
        sep = set()
        for u, v in bridges:
            cu, cv = cid[u], cid[v]
            T.remove_edge(cu, cv)
            p_side = sum(peak_cnt[x] for x in nx.node_connected_component(T, cu))
            T.add_edge(cu, cv)
            if 0 < p_side < k:
                sep.add((min(cu, cv), max(cu, cv)))

        best_sc = -1.0
        best_act = None
        for u in range(k):
            for v in range(u + 1, k):
                if cid[u] == cid[v] or G.has_edge(u, v):
                    continue
                path = nx.shortest_path(T, cid[u], cid[v])
                cov = sum(
                    bmap.get((min(path[i], path[i + 1]), max(path[i], path[i + 1])), 0.0)
                    for i in range(len(path) - 1)
                    if (min(path[i], path[i + 1]), max(path[i], path[i + 1])) in sep
                )
                if cov <= 0.0:
                    continue
                w = float(D[u, v])
                denom = max(0.35 * w, w - pop_pair_bonus[u, v]) if pop_pair_bonus is not None else w
                sc = cov / denom
                if sc > best_sc:
                    best_sc = sc
                    best_act = ("ee", u, v)
        elist = list(G.edges())
        for u in range(k):
            pu = pts[u]
            for a, b in elist:
                if cid[a] != cid[b] or cid[a] == cid[u]:
                    continue
                q, t = seg_closest_pt(pu, pts[a], pts[b])
                if t < 0.05 or t > 0.95:
                    continue
                w = float(math.hypot(pu[0] - q[0], pu[1] - q[1]))
                if w < 0.05:
                    continue
                path = nx.shortest_path(T, cid[u], cid[a])
                cov = sum(
                    bmap.get((min(path[i], path[i + 1]), max(path[i], path[i + 1])), 0.0)
                    for i in range(len(path) - 1)
                    if (min(path[i], path[i + 1]), max(path[i], path[i + 1])) in sep
                )
                if cov <= 0.0:
                    continue
                sc = cov / w
                if sc > best_sc:
                    best_sc = sc
                    best_act = ("pe", u, a, b, q)
        if best_act is None:
            break
        if best_act[0] == "ee":
            _, u, v = best_act
            G.add_edge(u, v, w=float(D[u, v]))
        else:
            _, u, a, b, q = best_act
            nid = len(pts)
            pts = np.vstack([pts, clamp_box(q)])
            G.add_node(nid)
            G.remove_edge(a, b)
            G.add_edge(a, nid, w=float(math.hypot(pts[a, 0] - q[0], pts[a, 1] - q[1])))
            G.add_edge(nid, b, w=float(math.hypot(pts[b, 0] - q[0], pts[b, 1] - q[1])))
            G.add_edge(u, nid, w=float(math.hypot(pts[u, 0] - q[0], pts[u, 1] - q[1])))
    pts, edges = split_crossings(pts, list(G.edges()))
    G = build_G(pts, edges)
    pts, G = compact_graph(pts, G, k, drop_deg2=True)
    reverse_delete(G, k, D, np.triu_indices(k, 1), None)
    return compact_graph(pts, G, k, drop_deg2=True)


def builder_tsp(P: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, nx.Graph]:
    k = len(P)
    best_len = 1e18
    best_tour = list(range(k))
    step = max(1, k // 12)
    for s in range(0, k, step):
        used = [False] * k
        tour = [s]
        used[s] = True
        for _ in range(k - 1):
            cur = tour[-1]
            nxt = min((j for j in range(k) if not used[j]), key=lambda j: D[cur, j])
            tour.append(nxt)
            used[nxt] = True
        L = sum(D[tour[i], tour[(i + 1) % k]] for i in range(k))
        improved = True
        while improved:
            improved = False
            for i in range(k):
                for j in range(i + 2, k):
                    if i == 0 and j == k - 1:
                        continue
                    a, b = tour[i], tour[(i + 1) % k]
                    c1, d1 = tour[j], tour[(j + 1) % k]
                    delta = D[a, c1] + D[b, d1] - D[a, b] - D[c1, d1]
                    if delta < -1e-9:
                        tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                        L += delta
                        improved = True
        if L < best_len:
            best_len = L
            best_tour = tour
    edges = [(best_tour[i], best_tour[(i + 1) % k]) for i in range(k)]
    pts, edges = split_crossings(P.copy(), edges)
    return compact_graph(pts, build_G(pts, edges), k, drop_deg2=True)


def bend_core_edges(
    pts: np.ndarray,
    G: nx.Graph,
    k: int,
    D: np.ndarray,
    iu: tuple,
    xy: np.ndarray,
    pops: np.ndarray,
    covered: np.ndarray,
    target_det: float,
    passes: int = 4,
) -> tuple[np.ndarray, nx.Graph, np.ndarray]:
    tot = float(pops.sum())
    pts_list = [pts[i].copy() for i in range(len(pts))]
    min_eff = 0.0005 * tot

    for _ in range(passes):
        bent_any = False
        cur_edges = sorted(G.edges(), key=lambda e: -G[e[0]][e[1]]["w"])
        for a, b in cur_edges:
            if not G.has_edge(a, b):
                continue
            pa, pb = pts_list[a], pts_list[b]
            L = float(G[a][b]["w"])
            if L < 1.8:
                continue
            unc_idx = np.where(~covered)[0]
            if len(unc_idx) == 0:
                break
            uxy = xy[unc_idx]
            minx, maxx = min(pa[0], pb[0]) - 4.8, max(pa[0], pb[0]) + 4.8
            miny, maxy = min(pa[1], pb[1]) - 4.8, max(pa[1], pb[1]) + 4.8
            inb = (uxy[:, 0] >= minx) & (uxy[:, 0] <= maxx) & (uxy[:, 1] >= miny) & (uxy[:, 1] <= maxy)
            cand_ids = unc_idx[inb]
            if len(cand_ids) == 0:
                continue
            cxy = xy[cand_ids]
            cpops = pops[cand_ids]
            ab = pb - pa
            tproj = ((cxy[:, 0] - pa[0]) * ab[0] + (cxy[:, 1] - pa[1]) * ab[1]) / (L * L)
            mid_mask = (tproj > 0.05) & (tproj < 0.95)
            cand_ids = cand_ids[mid_mask]
            if len(cand_ids) == 0:
                continue
            cxy = xy[cand_ids]
            cpops = pops[cand_ids]
            tp = tproj[mid_mask]
            proj = pa + tp[:, None] * ab
            lat = np.hypot(cxy[:, 0] - proj[:, 0], cxy[:, 1] - proj[:, 1])
            good = (lat > SAFE_R) & (lat <= 4.5)
            if not np.any(good):
                continue
            g_ids = cand_ids[good]
            g_order = np.argsort(-pops[g_ids])[:16]
            best_ratio = min_eff
            best_q = None
            for gi in g_order:
                c = xy[g_ids[gi]]
                pr, _ = seg_closest_pt(c, pa, pb)
                vec = c - pr
                vd = math.hypot(vec[0], vec[1])
                if vd <= SAFE_R:
                    continue
                q = clamp_box(pr + vec * ((vd - SAFE_R) / vd))
                add_len = math.hypot(pa[0] - q[0], pa[1] - q[1]) + math.hypot(pb[0] - q[0], pb[1] - q[1]) - L
                if add_len > 2.8 or add_len < 1e-4:
                    continue
                d1 = dist_pts_to_seg(cxy, pa, q)
                d2 = dist_pts_to_seg(cxy, q, pb)
                hit = np.minimum(d1, d2) <= SAFE_R
                ratio = float(cpops[hit].sum()) / add_len
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_q = q
            if best_q is None:
                continue
            w1 = float(math.hypot(pa[0] - best_q[0], pa[1] - best_q[1]))
            w2 = float(math.hypot(pb[0] - best_q[0], pb[1] - best_q[1]))
            nid = len(pts_list)
            G.remove_edge(a, b)
            G.add_node(nid)
            G.add_edge(a, nid, w=w1)
            G.add_edge(nid, b, w=w2)
            if mean_det(get_peak_dist(G, k), D, iu) <= target_det:
                pts_list.append(best_q)
                d1 = dist_pts_to_seg(xy[unc_idx], pa, best_q)
                d2 = dist_pts_to_seg(xy[unc_idx], best_q, pb)
                covered[unc_idx[np.minimum(d1, d2) <= SAFE_R]] = True
                bent_any = True
            else:
                G.remove_node(nid)
                G.add_edge(a, b, w=L)
        if not bent_any:
            break
    return np.asarray(pts_list, float), G, covered


def _prune_and_pullback(
    G: nx.Graph,
    plist: list[np.ndarray],
    k_peaks: int,
    xy: np.ndarray,
    pops: np.ndarray,
    goal: float,
    r_safe: float,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    bridges = set(nx.bridges(G))
    F = G.copy()
    F.remove_edges_from(bridges)
    core_nodes = set(nx.node_connected_component(F, 0)) | set(range(k_peaks))

    for _ in range(6):
        leaves = [u for u in G.nodes() if G.degree(u) == 1 and u not in core_nodes]
        if not leaves:
            break
        leaf_set = set(leaves)
        nl_edges = [(u, v) for u, v in G.edges() if u not in leaf_set and v not in leaf_set]
        base_cnt = compute_coverage_mask(np.asarray(plist, float), nl_edges, xy, r_safe).astype(np.int32)
        l_info = []
        for u in leaves:
            p = next(iter(G.neighbors(u)))
            d = dist_pts_to_seg(xy, plist[p], plist[u])
            hit = np.where(d <= r_safe)[0]
            base_cnt[hit] += 1
            L = math.hypot(plist[u][0] - plist[p][0], plist[u][1] - plist[p][1])
            l_info.append((u, p, hit, L))

        cur_total = float(pops[base_cnt > 0].sum())

        def leaf_key(item):
            _, _, hit, L = item
            uniq = hit[base_cnt[hit] == 1]
            return (float(pops[uniq].sum()) / max(L, 0.02), -L)

        l_info.sort(key=leaf_key)
        changed = False
        for u, p, hit, L in l_info:
            if u not in G or G.degree(u) != 1:
                continue
            uniq = hit[base_cnt[hit] == 1]
            upop = float(pops[uniq].sum())
            if cur_total - upop >= goal:
                base_cnt[hit] -= 1
                cur_total -= upop
                G.remove_node(u)
                changed = True
                continue
            if L > 0.05 and len(uniq) > 0:
                vec = plist[u] - plist[p]
                unit = vec / L
                hxy = xy[uniq]
                rel = hxy - plist[p]
                proj = rel @ unit
                perp2 = (rel[:, 0] - proj * unit[0]) ** 2 + (rel[:, 1] - proj * unit[1]) ** 2
                req = np.where(
                    perp2 <= r_safe * r_safe,
                    proj - np.sqrt(np.maximum(0.0, r_safe * r_safe - perp2)),
                    L,
                )
                s_opt = float(np.clip(req.max(), 0.02, L))
                if s_opt < L - 0.02:
                    new_u = clamp_box(plist[p] + s_opt * unit)
                    if np.all(dist_pts_to_seg(hxy, plist[p], new_u) <= r_safe):
                        plist[u] = new_u
                        changed = True
        if not changed:
            break

    used = list(range(k_peaks)) + sorted(u for u in G.nodes() if u >= k_peaks and G.degree(u) > 0)
    remap = {u: i for i, u in enumerate(used)}
    npts = np.asarray([plist[u] for u in used], float)
    nedges = [(remap[a], remap[b]) for a, b in G.edges() if a in remap and b in remap]
    return npts, nedges


def build_feeder_tree(
    core_pts: np.ndarray,
    core_G: nx.Graph,
    k_peaks: int,
    xy: np.ndarray,
    pops: np.ndarray,
    target_near: float,
    r_safe: float = SAFE_R,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    tot = float(pops.sum())
    core_edges = [(int(u), int(v)) for u, v in core_G.edges()]
    covered = compute_coverage_mask(core_pts, core_edges, xy, r_safe)
    cur_cov = float(pops[covered].sum())
    goal = target_near * tot
    if cur_cov >= goal:
        return core_pts, core_edges

    tree = cKDTree(xy)
    unc_mask = ~covered
    unc_idx = np.where(unc_mask)[0]

    cand_xy = []
    cand_set = set()

    def add_c(p):
        key = (round(float(p[0]), 2), round(float(p[1]), 2))
        if key not in cand_set:
            cand_set.add(key)
            cand_xy.append(p)

    for ci in unc_idx:
        add_c(xy[ci])
    med_p = float(np.median(pops[unc_idx]))
    dense_unc = [int(i) for i in unc_idx if pops[i] >= med_p]
    if len(dense_unc) > 1:
        dt = cKDTree(xy[dense_unc])
        for a, b in dt.query_pairs(1.88):
            add_c(0.5 * (xy[dense_unc[a]] + xy[dense_unc[b]]))

    C = np.asarray(cand_xy, float)
    c_hits = tree.query_ball_point(C, r_safe)
    live_hits = []
    init_gains = np.zeros(len(C), float)
    cell_to_cands: list[list[int]] = [[] for _ in range(len(xy))]
    for ci, h in enumerate(c_hits):
        uh = [j for j in h if unc_mask[j]]
        live_hits.append(uh)
        if uh:
            init_gains[ci] = pops[uh].sum()
            for j in uh:
                cell_to_cands[j].append(ci)

    core_sa = np.array([core_pts[a] for a, b in core_edges], float)
    core_sb = np.array([core_pts[b] for a, b in core_edges], float)
    d_core = np.array([closest_pt_on_segments(c, core_sa, core_sb)[2] for c in C], float)

    def connect_disks(disk_list: list[np.ndarray]) -> tuple[np.ndarray, list[tuple[int, int]]]:
        plist = [core_pts[i].copy() for i in range(len(core_pts))]
        edges = list(core_edges)
        if not disk_list:
            return np.asarray(plist, float), edges
        D_pts = np.asarray(disk_list, float)
        cap = max(1024, (len(edges) + len(disk_list)) * 4)
        sa = np.empty((cap, 2), float)
        sb = np.empty((cap, 2), float)
        n_seg = len(edges)
        sa[:n_seg] = core_sa
        sb[:n_seg] = core_sb

        d_to_tree = np.array([closest_pt_on_segments(p, sa[:n_seg], sb[:n_seg])[2] for p in D_pts], float)
        rem = set(range(len(D_pts)))
        while rem:
            bi = min(rem, key=lambda i: d_to_tree[i])
            rem.remove(bi)
            p_new = D_pts[bi]
            ei, tpt, _ = closest_pt_on_segments(p_new, sa[:n_seg], sb[:n_seg])
            ea, eb = edges[ei]
            if math.hypot(tpt[0] - plist[ea][0], tpt[1] - plist[ea][1]) < 0.03:
                aid = ea
            elif math.hypot(tpt[0] - plist[eb][0], tpt[1] - plist[eb][1]) < 0.03:
                aid = eb
            else:
                aid = len(plist)
                plist.append(tpt)
                edges[ei] = (ea, aid)
                sa[ei] = plist[ea]
                sb[ei] = tpt
                edges.append((aid, eb))
                sa[n_seg] = tpt
                sb[n_seg] = plist[eb]
                n_seg += 1
            nid = len(plist)
            plist.append(clamp_box(p_new))
            edges.append((aid, nid))
            sa[n_seg] = plist[aid]
            sb[n_seg] = plist[nid]
            n_seg += 1
            if rem:
                ri = np.asarray(sorted(rem), dtype=np.int32)
                d_to_tree[ri] = np.minimum(d_to_tree[ri], dist_pts_to_seg(D_pts[ri], plist[aid], plist[nid]))

        G_all = nx.Graph()
        for i in range(len(plist)):
            G_all.add_node(i)
        for a, b in edges:
            if a != b:
                G_all.add_edge(a, b)
        return _prune_and_pullback(G_all, plist, k_peaks, xy, pops, goal, r_safe)

    best_len = 1e18
    best_out: tuple[np.ndarray, list[tuple[int, int]]] = (core_pts, core_edges)
    configs = [
        (0.0, False),
        (0.3, False),
        (1.0, False),
        (3.0, False),
        (1.0, True),
        (3.0, True),
    ]
    for alpha, dynamic in configs:
        g = init_gains.copy()
        um = unc_mask.copy()
        cc = cur_cov
        sel: list[np.ndarray] = []
        d_cur = d_core.copy()
        while cc < goal * 1.015:
            pen = 0.25 + alpha * d_cur if alpha > 0.0 else 1.0
            ci = int(np.argmax(g / pen))
            if g[ci] <= 0.0:
                break
            chosen_pt = C[ci]
            sel.append(chosen_pt)
            newly = [j for j in live_hits[ci] if um[j]]
            if not newly:
                g[ci] = 0.0
                continue
            for j in newly:
                um[j] = False
                pj = pops[j]
                cc += pj
                for c2 in cell_to_cands[j]:
                    g[c2] -= pj
            if dynamic:
                d_new = np.hypot(C[:, 0] - chosen_pt[0], C[:, 1] - chosen_pt[1])
                np.minimum(d_cur, d_new, out=d_cur)
        pts_o, e_o = connect_disks(sel)
        L = sum(math.hypot(pts_o[a, 0] - pts_o[b, 0], pts_o[a, 1] - pts_o[b, 1]) for a, b in e_o)
        if L < best_len:
            best_len = L
            best_out = (pts_o, e_o)

    return best_out


def design_network(city: dict, target_det: float = TARGET_DET, target_near: float = TARGET_NEAR) -> dict:
    P = np.asarray(city["peaks"], float)
    ppl = np.asarray(city["people"], float)
    xy = ppl[:, :2]
    pops = ppl[:, 2]
    tot = float(pops.sum())
    k = len(P)
    D = cdist(P, P)
    iu = np.triu_indices(k, 1)

    pop_bonus = np.zeros((k, k), float)
    for u in range(k):
        for v in range(u + 1, k):
            if D[u, v] > 1.5:
                sh = edge_pop_share(P[u], P[v], xy, pops, tot, SAFE_R)
                b = min(D[u, v] * 0.55, sh * 180.0)
                pop_bonus[u, v] = b
                pop_bonus[v, u] = b

    core_candidates = [
        (builder_mst_2ec(P, D, pop_bonus), pop_bonus),
        (builder_mst_2ec(P, D, None), None),
        (builder_tsp(P, D), None),
    ]

    best_total_len = 1e18
    best_result: tuple[np.ndarray, list[tuple[int, int]]] | None = None
    for (c_pts, c_G), pb in core_candidates:
        r_pts, r_G = repair_detour(c_pts, c_G, k, D, iu, target_det, pb)
        if not peaks_2ec(r_G, k):
            continue
        cov = compute_coverage_mask(r_pts, list(r_G.edges()), xy, SAFE_R)
        b_pts, b_G, _ = bend_core_edges(r_pts, r_G, k, D, iu, xy, pops, cov, target_det, passes=4)
        f_pts, f_edges = build_feeder_tree(b_pts, b_G, k, xy, pops, target_near, SAFE_R)
        L = sum(math.hypot(f_pts[a, 0] - f_pts[b, 0], f_pts[a, 1] - f_pts[b, 1]) for a, b in f_edges)
        if L < best_total_len:
            best_total_len = L
            best_result = (f_pts, f_edges)

    assert best_result is not None
    final_pts, final_edges = best_result
    final_pts = np.clip(final_pts, -HALF, HALF)
    clean_edges = []
    seen = set()
    for a, b in final_edges:
        a, b = int(a), int(b)
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            clean_edges.append([a, b])

    return {
        "nodes": [[round(float(x), 4), round(float(y), 4)] for x, y in final_pts],
        "links": clean_edges,
        "peaks": list(range(k)),
    }


def main() -> None:
    city = json.load(open(sys.argv[1]))
    net = design_network(city)
    json.dump(net, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
