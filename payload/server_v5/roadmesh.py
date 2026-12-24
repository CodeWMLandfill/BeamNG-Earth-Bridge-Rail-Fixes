"""Road surfaces and markings as one render-only mesh per road tile (docs/ARCHITECTURE.md "Roads").

Why not DecalRoads (2026-10-11, the user's drive at speed): a DecalRoad re-clips itself to the
terrain whenever the TerrainBlock changes, and ours moves every few seconds at speed. With 3,740
DecalRoads one block move cost a 140-148 ms frame (9 ms without them; ~37 us per decal), so the
game stuttered on every block commit. The official maps never move their terrain.

Here every chunk of roads.build_tile (asphalt, cobble strips, lines, gutters, drains) becomes a
ribbon (the DecalRoad's own layout: u 0..1 across, v = distance / texture length along) draped on the
graded ground: the ribbon is cut every DRAPE_STEP m and both edges sampled from the same elevation
function as the physics block (raised ROAD_LIFT under roads over the visible ground tiles, so the
mesh lies on what the tyres touch and above what is drawn), in one call per tile, plus its layer's
LIFT (markings over the asphalt). The stock decal
materials render on a mesh (probe 2026-10-11: they are translucent with zwrite, so overlapping
ribbons in one mesh draw in a fixed order and do not flicker). No collision: the tyres stay on the
terrain, whose surface masks carry the asphalt / dirt ground models. Pure given elev.
"""
from collections import OrderedDict
from runtimeprofiler import step as profile_step
import math
import os
import threading

import numpy as np
import dmath
import dnp

import cdae
import heightmap
import portals
import shells
import cdae_invariants as _cdae_inv
import roadshape as _roadshape

DRAPE_STEP = 2.0        # m between ribbon cross-sections (the physics block's lattice)
# Metres above the physics ground, which grading.ROAD_LIFT raises under roads.
LIFT = {"base": 0.0, "edge": 0.001, "gutter": 0.0015, "mark": 0.002, "frontage": 0.03,
        # road wear (roadwear.py): its materials write no depth (roadwear.materials.json), so their order in the mesh,
        # not their height, decides what lies on top: the strips (fade materials) first, the paint over them
        # (2026-11-11, the user: "can we make the road decals even closer to the ground?": 3-3.2 cm -> 1.2-1.4 cm, the
        # crack lines on the paint's own tight ground following)
        # then (the user: "make both a pixel or 2 above the ground so they dont z fight"): the paint 1 cm -> 5 mm, the wear
        # 6-7 mm, the spots 4 mm (each wear layer's lift its own: the strips are told apart by it)
        # then (the user: "they still float. i want to make them virtualy the same height of the road"): paint 2 mm, the
        # wear 2.2-2.6 mm, spots 1.8 mm (FOLLOW_TOL stays 2 cm: the ground steps by 1/32 m)
        "wear": 0.0022, "wear2": 0.0024, "spot": 0.0018, "wline": 0.0026,
        # puddles (roadwear.puddle_chunks): a mesh of their own over everything here, the water over the paint
        "puddle": 0.006}
# The wear strips may depart further from the drawn ground than the paint before follow_ground cuts them, lifted about
# as far (a soft decal shows no parallax): a motorway tile's lanes of tyre polish (I-95, Baltimore) were +21k triangles
# at FOLLOW_TOL, +9k at 4 cm. The spots (small quads) keep FOLLOW_TOL.
WEAR_STRIPS = ("wear", "wear2")
WEAR_TOL = float(os.environ.get("BNE_WEAR_TOL", "0.02"))
# The road revamp v2's surface overlays (P1c, BNE_SURFACE_V2; .claude/work/road-revamp-v2-road-shape-first-2026-11-19.md
# section 2.7 and its addendum): the stock maps' markings float ~5 mm over their road (Italy's mesh lines 4.9 mm p50),
# so the overlays here sit a few mm up, markings 5 mm, tyre wear 4 mm, edge blends 2.5 mm, the surface variation
# (roadwear.surface_chunks) 3 mm; the mesh's draw order does the layering (their materials write no depth: v2_rank).
# An overlay triangle the ground follow leaves whole is raised where the drawn ground bulges inside it, so the ground
# stays MARK_MIN_M under every overlay (follow_ground's clear: with fewer rows than the terrain the paint sagged into it,
# 6.9 mm deep at Fells Point with the 2 mm lift, markprobe.py); cutting those triangles along the terrain's instead was
# 7x the triangles (the 1/512 m height steps bulge nearly every square). Off: today's lifts and tolerances.
SURFACE_V2 = os.environ.get("BNE_SURFACE_V2", "off").strip().lower() in ("on", "1", "yes", "true")
MARK_MIN_M = 0.0021     # m an overlay keeps over the drawn ground (markprobe's 2 mm and a margin)
LIFT_V2 = {"var": 0.0030, "patch": 0.0034, "spot": 0.0036, "edge": 0.0025, "gutter": 0.0028, "wear": 0.0040,
           "wear2": 0.0042, "wline": 0.0044, "mark": 0.0050}
if SURFACE_V2:
    LIFT.update(LIFT_V2)
# the v2 draw order (build: one primitive per material, the list's order), by material: the dirt strips and the
# frontage first, then the variation, the patches and spots, the wear, crack lines and edge blends, the markings last
V2_ORDER_VAR = ("bne_wear_var_",)
V2_ORDER_PATCH = ("bne_wear_patch", "bne_spot_")
V2_ORDER_WEAR = ("bne_wear_", "bne_crack_line", "bne_edge_", "ECA_road_edge_", "m_road_edge_")
FRONTAGE_ASPHALT = "bne_eu_frontage_asphalt"
FRONTAGE_REPEAT_M = 5.
FRONTAGE_TERRAIN_REPEAT_M = 4.
FRONTAGE_TEXEL_M = .2

# Dirt and gravel strips (from PR #455 by AnthonyGraceffa; roads.DIRT_STRIPS): BeamNG's continuous rutted road strips
# (roads.DIRT_LOOK, our copies in dirtroad.materials.json) over the ground photo's tint, fading into the ground.
# A strip follows the mapped vertices, so a bend was one mitre and the ruts kinked: round_dirt_centerline replaces a
# bend sharper than DIRT_BEND_DEG with an arc of radius DIRT_BEND_R (less on short arms), cut into DIRT_BEND_STEP_DEG
# pieces, on the mapped segments (not the 12 m densify, which left a corner a truck cannot take). Its two corners may
# use DIRT_BEND_SEG of a segment between them, the inner edge may sit DIRT_EDGE_SLACK m past the graded half width,
# and a bend whose arms cannot hold an arc with DIRT_INNER_MIN m inside it keeps its point.
DIRT_BEND_DEG = 10.0
DIRT_BEND_STEP_DEG = 5.0
DIRT_BEND_R = 28.0          # m, a bend a vehicle follows instead of a polygon joint
DIRT_BEND_SEG = 0.85
DIRT_INNER_MIN = 0.4
DIRT_EDGE_SLACK = 12.0
# The fade: the materials' opacity map (dirt_fade_o.data.png) on the second uv (the fade uv: vertex alpha only tints
# the colour). Its u is 0 / 1 on the strip's edges and 0.5 over the solid middle, EDGE_FADE_M in from each edge (at most
# EDGE_FADE_SHARE of the width: a narrow track keeps a middle); its v is 0 at an open start, 1 at an open end and 0.5
# from END_FADE_M in (at most END_FADE_SHARE of a short road), the map's own ramps in FADE_V_BAND of each end. An end
# where the road joins another strip or goes on over a bridge does not fade (roads._strip_open_ends). Anything else in
# a mesh that has a strip samples the solid middle.
FADE_PREFIX = ("bne_dirt_", "bne_wear_")   # the materials that fade (dirtroad.materials.json, roadwear.materials.json)
EDGE_FADE_M = 1.2
EDGE_FADE_SHARE = 0.38
END_FADE_M = 14.0
END_FADE_SHARE = 0.3
FADE_V_BAND = 0.25


def round_dirt_centerline(pts, half):
    """pts (k, 3) with each bend sharper than DIRT_BEND_DEG replaced by an arc of about DIRT_BEND_R (less on a short
    arm, or where a wider arc would put the inner edge more than DIRT_EDGE_SLACK past the half width `half`); the ends
    stay. Vectorized (PR #455's per-corner loops, in numpy). Pure."""
    P = np.asarray(pts, np.float64)
    n = len(P)
    half = float(half)
    if n < 3 or half <= 0.05:
        return P
    d = np.diff(P[:, :2], axis=0)
    seg = dnp.hypot(d[:, 0], d[:, 1])
    lab, lbc = seg[:-1], seg[1:]                         # the arms of the corners 1 .. n-2
    ok = (lab >= 0.5) & (lbc >= 0.5)
    t0 = d[:-1] / np.maximum(lab, 1e-9)[:, None]
    t1 = d[1:] / np.maximum(lbc, 1e-9)[:, None]
    delta = dnp.arctan2(t0[:, 0] * t1[:, 1] - t0[:, 1] * t1[:, 0], (t0 * t1).sum(1))
    alpha = np.abs(delta) / 2.0
    cos_a = dnp.cos(alpha)
    bend = 1.0 - cos_a
    ok &= (np.abs(delta) > math.radians(DIRT_BEND_DEG)) & (cos_a >= 1e-3) & (bend >= 1e-8)
    if not ok.any():
        return P
    radius = np.minimum(DIRT_BEND_R, half + DIRT_EDGE_SLACK / np.where(ok, bend, 1.0))
    want = np.where(ok, radius * dnp.tan(np.where(ok, alpha, 0.0)), 0.0)
    back = np.r_[0.0, want, 0.0]                         # per vertex: m of arm used before it ...
    fwd = back.copy()                                    # ... and after it
    budget = DIRT_BEND_SEG * seg                         # per segment: what its two corners may use between them
    need = fwd[:-1] + back[1:]
    scale = np.where(budget <= 1e-6, 0.0, np.where(need > budget, budget / np.maximum(need, 1e-12), 1.0))
    fwd[:-1] *= scale
    back[1:] *= scale
    dd = np.minimum(back, fwd)[1:-1]
    ok &= dd >= 0.3
    r = np.where(ok, dd / dnp.tan(np.where(ok, alpha, 1.0)), 0.0)
    ok &= r >= half + DIRT_INNER_MIN
    if not ok.any():
        return P
    c = np.nonzero(ok)[0]                                # corners kept (vertex c + 1)
    a, b, e = P[c], P[c + 1], P[c + 2]
    dc, rc, dl, la, lb = dd[c], r[c], delta[c], lab[c], lbc[c]
    tc0, tc1 = t0[c], t1[c]
    T0 = b[:, :2] - tc0 * dc[:, None]
    z0 = a[:, 2] + (b[:, 2] - a[:, 2]) * ((la - dc) / la)
    z1 = b[:, 2] + (e[:, 2] - b[:, 2]) * (dc / lb)
    side = np.where(dl > 0.0, 1.0, -1.0)
    centre = T0 + (side * rc)[:, None] * np.stack([-tc0[:, 1], tc0[:, 0]], 1)
    a0 = dnp.arctan2(T0[:, 1] - centre[:, 1], T0[:, 0] - centre[:, 0])
    steps = np.maximum(1, np.ceil(np.abs(dl) / math.radians(DIRT_BEND_STEP_DEG))).astype(np.int64)
    cnt = steps + 1
    which = np.repeat(np.arange(len(c)), cnt)
    kth = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)     # 0 .. steps along each arc
    f = kth / np.repeat(steps, cnt)
    ang = a0[which] + dl[which] * f
    arcs = np.c_[centre[which, 0] + rc[which] * dnp.cos(ang), centre[which, 1] + rc[which] * dnp.sin(ang),
                 z0[which] + (z1[which] - z0[which]) * f]
    if P.shape[1] > 3:                                   # (extra columns: the corner's own)
        arcs = np.c_[arcs, P[c + 1][which, 3:]]
    per = np.ones(n, np.int64)                           # points each vertex becomes, in order
    per[c + 1] = cnt
    out = np.repeat(P, per, axis=0)
    start = np.cumsum(per) - per
    out[np.repeat(start[c + 1], cnt) + kth] = arcs
    keep = np.r_[True, dnp.hypot(*np.diff(out[:, :2], axis=0).T) >= 1e-3]
    out = out[keep]
    return out if len(out) >= 2 else P


LAYERS_OF_MAT = {}      # material -> the layers it was drawn in (ribbons): one only ever drawn over another surface
                        # (markings, gutters, edge blends: layer != "base") is an overlay, left single-faced (write)


def overlay_material(name):
    """Whether the road mesh's material name is only ever an overlay (drawn over the closed road surface or the
    ground: no hole to see through, so not closed itself; shells.close open_tris)."""
    s = LAYERS_OF_MAT.get(name)
    return bool(s) and "base" not in s


def layer_of(chunk):
    if chunk.get("layer") in LIFT:             # a chunk naming its own (rails.py: sleepers over ballast, rails over both)
        return chunk["layer"]
    m = chunk["m"]
    if m.startswith("line_") or m.startswith("crossing") or m == "m_metal_grid_drain":
        return "mark"
    if m == "gutter1":
        return "gutter"
    return "base"


def v2_rank(m):
    """The v2 draw rank of material m (0 first: SURFACE_V2's order)."""
    if m.startswith("bne_dirt_") or m == FRONTAGE_ASPHALT:
        return 0
    if m.startswith(V2_ORDER_VAR):
        return 1
    if m.startswith(V2_ORDER_PATCH):
        return 2
    if m.startswith(V2_ORDER_WEAR):
        return 3
    return 4


def _resample(pts, step, keep_vertices=False, corner_half=0.0):
    """Points every `step` m along a polyline (k, 3), ends kept: (xy (m, 2), distance (m,), z (m,))."""
    seg = dnp.hypot(*np.diff(pts[:, :2], axis=0).T)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    if s[-1] <= 1e-6:
        return pts[:1, :2], s[:1], pts[:1, 2]
    n = max(1, int(np.ceil(s[-1] / step)))
    t = np.linspace(0.0, s[-1], n + 1)
    if keep_vertices:
        # Prefer the original profile knots over almost coincident lattice
        # samples: tiny segments destabilize the ribbon's miter normals.
        j = np.searchsorted(s, t)
        distance = np.minimum(np.abs(t - s[np.maximum(j - 1, 0)]),
                              np.abs(t - s[np.minimum(j, len(s) - 1)]))
        t = np.unique(np.r_[t[distance > 1e-8], s])
        if corner_half > 0 and len(pts) > 2:
            # A fixed deck keeps its mapped height knots. Additional lattice rows closer
            # to a corner than its offset intersection fold the inner edge backwards.
            # Remove only those inserted rows, including the parapet's width in the reach.
            d = np.diff(pts[:, :2], axis=0)
            unit = d / np.maximum(seg[:, None], 1e-9)
            cos = np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1., 1.)
            original = np.isin(t, s)
            keep = np.ones(len(t), bool)
            for j in np.flatnonzero((cos < 1 - 1e-10) & (cos > -1 + 1e-8)):
                reach = corner_half * np.sqrt((1 - cos[j]) / (1 + cos[j]))
                keep &= original | (np.abs(t - s[j + 1]) >= reach + 1e-8)
            t = t[keep]
    return (np.stack([dnp.interp(t, s, pts[:, 0]), dnp.interp(t, s, pts[:, 1])], axis=1), t,
            dnp.interp(t, s, pts[:, 2]))


def _normals(xy):
    d = np.diff(xy, axis=0)
    L = dnp.hypot(d[:, 0], d[:, 1])
    L[L < 1e-9] = 1e-9
    t = d / L[:, None]
    ns = np.stack([-t[:, 1], t[:, 0]], axis=1)
    n = np.empty((len(xy), 2))
    n[0], n[-1] = ns[0], ns[-1]
    if len(xy) > 2:
        m = ns[:-1] + ns[1:]
        ml = dnp.hypot(m[:, 0], m[:, 1])
        ml[ml < 1e-9] = 1.0
        m = m / ml[:, None]
        cos = np.clip((m * ns[1:]).sum(1), 0.5, 1.0)
        n[1:-1] = m / cos[:, None]
    return n


def _unfold_edge_xy(edge, mid):
    """Unfold contiguous inner-edge segments that reverse against the centerline tangent on tight curves.
    Endpoints are never moved; non-reversing edges are returned untouched."""
    e = np.asarray(edge, np.float64)
    k = len(e)
    if k < 3:
        return e
    m = np.asarray(mid, np.float64)
    dm = np.diff(m, axis=0)
    out = None
    for _ in range(3):
        cur = out if out is not None else e
        dots = (np.diff(cur, axis=0) * dm).sum(axis=1)
        rev = np.flatnonzero(dots < 0.0)
        if not len(rev):
            break
        nxt = cur.copy()
        i = 0
        changed = False
        while i < len(rev):
            s = int(rev[i])
            t = s + 1
            while i + 1 < len(rev) and rev[i + 1] == t:
                i += 1
                t += 1
            a = max(0, s - 1)
            b = min(k - 1, t + 1)
            while b - a >= 2 and float(np.dot(cur[b] - cur[a], m[b] - m[a])) <= 0.0:
                if a == 0 and b == k - 1:
                    break
                if a > 0:
                    a -= 1
                if b < k - 1:
                    b += 1
            if b - a >= 2:
                ch = cur[b] - cur[a]
                if float(np.dot(ch, m[b] - m[a])) > 0.0:
                    sm = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(m[a:b + 1], axis=0).T))]
                    tot = float(sm[-1])
                    if tot > 1e-6:
                        ok_side = True
                        cands = []
                        for idx in range(a + 1, b):
                            cand = cur[a] + (sm[idx - a] / tot) * ch
                            if float(np.dot(cand - m[idx], e[idx] - m[idx])) <= 0.0:
                                ok_side = False
                                break
                            cands.append((idx, cand))
                        if ok_side:
                            for idx, cand in cands:
                                nxt[idx] = cand
                            changed = True
            i += 1
        if not changed:
            break
        out = nxt
    return out if out is not None else e


def _unfold_reversed_deck_edges(left, right):
    """Apply _unfold_edge_xy symmetrically to both edges of a fixed deck ribbon relative to its centerline."""
    l_a = np.asarray(left, np.float64)
    r_a = np.asarray(right, np.float64)
    if len(l_a) < 3 or len(r_a) != len(l_a):
        return l_a, r_a
    mid = 0.5 * (l_a + r_a)
    return _unfold_edge_xy(l_a, mid), _unfold_edge_xy(r_a, mid)


def ribbon_pairs(chunks):
    """[(ribbon, its chunk)]: ribbons() of each chunk with it (ribbons() leaves out a chunk too short); one batched
    ribbons() call (per chunk it was the cost the batch removed)."""
    return [(r, c) for r, c in zip(ribbons(chunks, keep_none=True), chunks) if r is not None]


def ribbons(chunks, keep_none=False):
    """Per chunk: (left (k, 2), right (k, 2), v (k,), material, layer, z (k,) or None) in the anchor
    frame; z: the chunk's own heights where it is "fixed" (bridge decks), else None (draped). Pure. The draped and
    plain chunks' resampling and normals in one Rust call (earthfast.ribbon_edges: numpy per chunk was ~0.9 s of 8
    city road tiles, 2026-10-28); a fixed deck's (its profile's knots kept) here."""
    import fast
    out = [None] * len(chunks)
    batch, pts, half = [], [], []
    for k, c in enumerate(chunks):
        p = np.asarray(c["n"], np.float64)
        if len(p) < 2:
            continue
        if c.get("deck") and c.get("fixed"):
            corner_half = float(np.max(c.get("ws", c["w"]))) / 2 + PARAPET_W
            # (a shaped deck's rows are its own knots, already by the chord rule: roadshape, "kr")
            xy, s, z = _resample(p, math.inf if c.get("kr") else DRAPE_STEP, keep_vertices=True,
                                 corner_half=corner_half)
            if len(xy) < 2:
                continue
            hw = float(c["w"]) / 2 + float(c.get("slab_pad") or 0.0)     # (roads.BOX_FLOOR_PAD_M)
            if c.get("ws") is not None and len(c["ws"]) == len(p):     # (tapering: roads.deck_width_fn)
                s0 = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(p[:, :2], axis=0).T))]
                hw = (dnp.interp(s - s[0], s0, np.asarray(c["ws"], np.float64)) / 2)[:, None]
            n = _normals(xy) * hw
            lay = layer_of(c)
            if any(c.get(k) is not None for k in ("sk0", "sk1", "ct0", "ct1")):
                # (roadshape: a shaped deck's skewed ends; a cut on the tile's edge: roads._cut_ends)
                left, right = skew_ends(xy, n, c.get("sk0"), c.get("sk1"), c.get("ct0"), c.get("ct1"))
                if lay == "base":
                    left, right = _unfold_reversed_deck_edges(left, right)
                out[k] = (left, right, s / float(c.get("tl") or 10.0), c["m"], lay, z)
                LAYERS_OF_MAT.setdefault(c["m"], set()).add(out[k][4])
                continue
            left, right = xy + n, xy - n
            if lay == "base":
                left, right = _unfold_reversed_deck_edges(left, right)
            out[k] = (left, right, s / float(c.get("tl") or 10.0), c["m"], lay, z)
            LAYERS_OF_MAT.setdefault(c["m"], set()).add(out[k][4])
            continue
        batch.append(k)
        pts.append(p[:, :3])
        half.append(float(c["w"]) / 2)
    if batch:
        fast.require(155, "ribbon_edges")
        off = np.r_[0, np.cumsum([len(p) for p in pts])].astype(np.int64)
        L, R, S, Z, o = fast._ef.ribbon_edges(np.ascontiguousarray(np.concatenate(pts)), off,
                                             np.asarray(half, np.float64), float(DRAPE_STEP))
        for n, k in enumerate(batch):
            a, b = int(o[n]), int(o[n + 1])
            if b - a < 2:
                continue
            c = chunks[k]
            le, ri = L[a:b], R[a:b]
            ws = c.get("ws")
            if ws is not None and len(ws) == len(chunks[k]["n"]) and float(c["w"]) > 1e-6:
                p_k = np.asarray(chunks[k]["n"], np.float64)[:, :2]
                s_orig = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(p_k, axis=0).T))]
                w_row = dnp.interp(S[a:b] - S[a], s_orig, np.asarray(ws, np.float64))
                mid_lr = 0.5 * (le + ri)
                sc_w = (w_row / float(c["w"]))[:, None]
                le, ri = mid_lr + (le - mid_lr) * sc_w, mid_lr + (ri - mid_lr) * sc_w
            if c.get("rs_sk0") is not None or c.get("rs_sk1") is not None:
                # (BNE_ROADSYS=surface, 627: a ground road's end at a skewed deck end cut along its end line)
                le, ri = skew_ends((le + ri) * 0.5, (le - ri) * 0.5, c.get("rs_sk0"), c.get("rs_sk1"))
            out[k] = (le, ri, _ribbon_v(S[a:b], c), c["m"], layer_of(c),
                      Z[a:b] if c.get("fixed") else None)
            LAYERS_OF_MAT.setdefault(c["m"], set()).add(out[k][4])
    return out if keep_none else [r for r in out if r is not None]


def _bank_rows(c, k):
    """A shaped deck chunk's cross slope per ribbon row (roadshape "bk": one per node, its rows its nodes, "kr"), or
    None."""
    bk = c.get("bk")
    if bk is None or len(bk) != k:
        return None
    return np.asarray(bk, np.float64)


def tilted(left, right, z, bk, pts):
    """Heights at points pts (k, 2) beside a fixed deck ribbon's rows (edges left / right (k, 2), centre heights z):
    z + bk x each point's offset to the left of the row's centre line (bk: the cross slope, m per m toward the left;
    grading.bank's sign: + raises the left). Pure."""
    mid = (left + right) * 0.5
    d = np.empty_like(mid)
    if len(mid) > 2:
        d[1:-1] = mid[2:] - mid[:-2]
    d[0] = mid[1] - mid[0]
    d[-1] = mid[-1] - mid[-2]
    d = d / np.maximum(dnp.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    off = d[:, 0] * (pts[:, 1] - mid[:, 1]) - d[:, 1] * (pts[:, 0] - mid[:, 0])
    return z + bk * off


SKEW_MIN_COS = 0.2      # an end line nearer than this (cos) to the ribbon's own direction is left square


def clamp_to_end(mid, left, right, e, p, d):
    """A ribbon's rows (centres mid, edges left / right (k, 2)) whose edge points lie past the end line through p
    along d (unit), beyond the row at end e (0 or -1), moved along the ribbon onto it: a skewed end row pulled in past
    them folded the ribbon there (roadshape, BNE_ROADSHAPE=decks). In place; stops at the first row inside."""
    k = len(mid)
    if k < 2:
        return
    inner = mid[1] if e == 0 else mid[-2]
    side = d[0] * (inner[1] - p[1]) - d[1] * (inner[0] - p[0])
    if abs(side) < 1e-9:
        return
    rows = range(1, k) if e == 0 else range(k - 2, -1, -1)
    for i in rows:
        moved = False
        for edge in (left, right):
            q = edge[i]
            sq = d[0] * (q[1] - p[1]) - d[1] * (q[0] - p[0])
            if sq * side >= 0:
                continue
            j0, j1 = max(0, i - 1), min(k - 1, i + 1)
            t = mid[j1] - mid[j0]                       # (along the ribbon there)
            den = d[0] * t[1] - d[1] * t[0]
            if abs(den) > 1e-12:
                edge[i] = q - t * (sq / den)
            moved = True
        if not moved:
            return


def skew_ends(xy, nrm, sk0, sk1, ct0=None, ct1=None):
    """A fixed deck ribbon's edges (centres xy, miter normals nrm scaled to the half width) with each skewed end row
    along its end line (sk0 / sk1: unit, toward the deck's left; None: square), the rows it passes clamped to it
    (clamp_to_end). ct0 / ct1 (a cut on the tile's edge, roads._cut_ends): the end row along that line, the half width
    either side of the centre (the deck's own cross-section there, the same in both tiles: not widened by the angle to
    the piece's end segment as a skewed end is). (left, right)."""
    left, right = xy + nrm, xy - nrm
    for e, d, cut in ((0, sk0, None), (-1, sk1, None), (0, ct0, True), (-1, ct1, True)):
        if d is None:
            continue
        d = np.asarray(d, np.float64)
        hw = float(dnp.hypot(nrm[e, 0], nrm[e, 1]))
        if hw <= 1e-9:
            continue
        c = 1.0 if cut else float(d[0] * nrm[e, 0] + d[1] * nrm[e, 1]) / hw
        if c < SKEW_MIN_COS:
            continue
        left[e] = xy[e] + d * (hw / c)
        right[e] = xy[e] - d * (hw / c)
        clamp_to_end(xy, left, right, e, xy[e], d)
    return left, right


def _ribbon_v(s, c):
    """v along a ribbon: s (m along the chunk) over its texture length. A dirt or gravel strip's chunk carries s0 / s1,
    m along its whole road to its ends (roads._surface_pieces): v is that distance, so the ruts run on across a tile's
    edge instead of restarting there (PR #455)."""
    tl = float(c.get("tl") or 10.0)
    s0, s1 = c.get("s0"), c.get("s1")
    if s0 is not None and s1 is not None and len(s) and float(s[-1] - s[0]) > 1e-9:
        return (float(s0) + (float(s1) - float(s0)) * ((s - s[0]) / float(s[-1] - s[0]))) / tl
    return s / tl


TRIM_DZ = (0.3, 4.5)                # m: another deck overlapping a deck in plan this far above or below it (two
                                    # surfaces, too near to pass over it: a ramp leaving its mainline) ...
TRIM_GAP_M = 0.05                   # ... each slab ends this short of halfway between their centre lines
# ... and runs along it: within TRIM_ALONG_DEG of the deck's own way (a ramp leaving or joining it). A deck crossing it
# passes over or under: a farm track's bridge 4.1 m under the B 254's at Trutzhain (<lat,lon>) had both edges of
# the B 254 cut to a tenth of its half width round the crossing point, a 4 m deep hole across both lanes; the autodrive
# fell into it at 80 km/h on two survey drives (2026-11-15/16).
TRIM_ALONG_DEG = 30.0
TRIM_ALONG_COS = dmath.cos(math.radians(TRIM_ALONG_DEG))
# (BNE_ROADSHAPE=profile, P3e) two decks' surfaces meeting at their coplanar seam (trim_overlaps' coplanar cut: each
# one's centre height and cross slope there) at most this far apart: one surface, butted; further, both kept (a step
# made by the cut would stand in the carriageway: Codex P3d)
COP_TOL_M = 0.03


def _coplanar_decks():
    """trim_overlaps' coplanar cut on: the decks' heights from one joint profile (BNE_ROADSHAPE=profile, or
    BNE_ROADSYS=heights, M3: a ramp's deck merging beside the main deck now at its height, both slabs' colliders
    coplanar, two owners of one lane)."""
    import roadsys
    return _roadshape.PROFILE_BUILT or roadsys.HEIGHTS

# Short, connected bridge forks need a common two-dimensional surface. Three independently sloped, flat-width
# ribbons can start at one height and still overlap by tens of centimetres a few metres later. Keep the longitudinal
# solver's profiles; reconcile their shared footprint here, using one triangulated grid for skin and collision.
JUNCTION_MAX_PART_M = 60.0
JUNCTION_MAX_BRANCHES = 8
JUNCTION_CELL_M = 2.0
JUNCTION_JOIN_M = 0.75
JUNCTION_JOIN_Z_M = 0.75
# A junction of several joints a few metres apart (a lid's or a viaduct's: dual carriageways, turn lanes), each short part
# between two of them, is one field (earthfast junction_groups' clusters; GitHub #1083: Rautenweg over the S1 was 16
# overlapping slabs at their own heights and tilts); its ends going on alone are pinned to their approaches, centre and
# edges (JUNCTION_PIN_R_M: the correction's reach). BNE_JUNCTION_CLUSTER=off: per joint only, as before.
JUNCTION_CLUSTER_ON = os.environ.get("BNE_JUNCTION_CLUSTER", "on") != "off"
JUNCTION_CLUSTER_MAX_PARTS = 40
JUNCTION_CLUSTER_MAX_M = 120.0      # m: its parts' box at most this either way (every tile round it has all its parts)
JUNCTION_PIN_R_M = 8.0
CLUSTER_SKIN_TILE_M = 11.0              # m: a cluster's deck skins' texture square in the world (roads.DECK's "tl")
JUNCTION_CLUSTER_PIN_TOL_M = 0.05   # m: a pin may miss by this much (two arms' ends nearer than a lattice cell apart at
                                    # different heights: Rautenweg's west banks, 4 cm), never more


class _JunctionSurface:
    def __init__(self, entries, joint, pins=None):
        self.fids = frozenset(c['fid'] for c, _p in entries)
        self.joint = np.asarray(joint, np.float64)
        # A road-relative basis, rather than an anchor's terrain grid: kept geometry and a new anchor's skin must
        # choose the same triangulation. Entry order is canonical (fid), independent of tile/context ordering.
        first = entries[0][1]
        d = first[1, :2] - first[0, :2]
        u = d / dnp.norm(d)
        self.basis = np.array([u, [-u[1], u[0]]])
        self.lines = [(np.c_[dnp.matmul(p[:, :2] - self.joint[:2], self.basis.T), p[:, 2]], float(c['w']) / 2)
                      for c, p in entries]
        allxy = np.concatenate([p[:, :2] for p, _w in self.lines])
        margin = max(w for _p, w in self.lines) + 4.0
        self.i0, self.j0 = np.floor((allxy.min(0) - margin) / JUNCTION_CELL_M).astype(int)
        i1, j1 = np.ceil((allxy.max(0) + margin) / JUNCTION_CELL_M).astype(int)
        x, y = np.meshgrid(np.arange(self.i0, i1 + 1) * JUNCTION_CELL_M,
                           np.arange(self.j0, j1 + 1) * JUNCTION_CELL_M)
        self.pin_xy, self.pin_w = None, None
        nodes = np.c_[x.ravel(), y.ravel()]
        base = self._height(nodes)
        self.grid = np.ascontiguousarray(base.reshape(x.shape))
        if pins is not None and len(pins):
            import fast
            self.pin_xy = np.ascontiguousarray(self.local(np.asarray(pins, np.float64)[:, :2]))
            self.pin_w = np.zeros(len(pins))
            target = np.asarray(pins, np.float64)[:, 2]
            for _ in range(4):
                r = target - self.at(np.asarray(pins, np.float64)[:, :2])
                if np.max(np.abs(r)) < 1e-4:
                    break
                self.pin_w = self.pin_w + np.asarray(fast._ef.field_pins(self.pin_xy, np.ascontiguousarray(r),
                                                                         np.zeros((0, 2)), JUNCTION_PIN_R_M, 0))
                self.grid = np.ascontiguousarray((base + self._pin(nodes)).reshape(self.grid.shape))

    def _pin(self, xy):
        """The pins' correction at local xy (0 without pins)."""
        if self.pin_w is None:
            return np.zeros(len(xy))
        import fast
        return np.asarray(fast._ef.field_pins(self.pin_xy, np.ascontiguousarray(self.pin_w, np.float64),
                                              np.ascontiguousarray(xy, np.float64), JUNCTION_PIN_R_M, 1))

    def local(self, xy):
        return dnp.matmul(np.asarray(xy, np.float64)[:, :2] - self.joint[:2], self.basis.T)

    def _grid_height(self, xy):
        return self._height(xy) + self._pin(xy)

    def _ensure_grid(self, local):
        """Extend the same lattice when a pad/miter goes beyond the initial profile bounds. Clamping the cell
        index while retaining an outside point's fractional coordinate would repeat boundary heights."""
        if not len(local):
            return
        low = np.floor(local.min(0) / JUNCTION_CELL_M).astype(int) - 1
        high = np.ceil(local.max(0) / JUNCTION_CELL_M).astype(int) + 1
        lo = np.minimum(low, [self.i0, self.j0])
        hi = np.maximum(high, [self.i0 + self.grid.shape[1] - 1, self.j0 + self.grid.shape[0] - 1])
        if (lo == [self.i0, self.j0]).all() and (hi == [self.i0 + self.grid.shape[1] - 1,
                                                       self.j0 + self.grid.shape[0] - 1]).all():
            return
        x, y = np.meshgrid(np.arange(lo[0], hi[0] + 1) * JUNCTION_CELL_M,
                           np.arange(lo[1], hi[1] + 1) * JUNCTION_CELL_M)
        self.grid = np.ascontiguousarray(self._grid_height(np.c_[x.ravel(), y.ravel()]).reshape(x.shape))
        self.i0, self.j0 = int(lo[0]), int(lo[1])

    def _height(self, xy):
        weights, heights, distances = [], [], []
        for p, half in self.lines:
            a, d = p[:-1, :2], np.diff(p[:, :2], axis=0)
            raw_t = ((xy[:, None] - a) * d).sum(2) / np.maximum((d * d).sum(1), 1e-12)
            t = np.clip(raw_t, 0, 1)
            dist2 = (dnp.sq(xy[:, None] - a - t[:, :, None] * d)).sum(2)
            j = np.argmin(dist2, axis=1)
            at = np.arange(len(xy))
            ds = dist2[at, j]
            # The approach immediately past an abutment continues its tangent, rather than becoming a flat cap.
            f = np.where(((j == 0) & (raw_t[at, j] < 0)) |
                         ((j == len(d) - 1) & (raw_t[at, j] > 1)), raw_t[at, j], t[at, j])
            heights.append(p[j, 2] + f * (p[j + 1, 2] - p[j, 2]))
            # Compact support: another branch cannot pull a free abutment up once its carriageway has parted.
            weights.append(dnp.sq(np.maximum(0.0, 1.0 - ds / dnp.sq(half + PARAPET_W))))
            distances.append(ds)
        w, h, d = np.array(weights), np.array(heights), np.array(distances)
        total = w.sum(0)
        # The corner pad can extend beyond all carriageways; continue their nearby surfaces there smoothly.
        fallback = 1.0 / dnp.sq(np.maximum(d, 0.25))
        w = np.where((total > 1e-12)[None], w, fallback)
        return (w * h).sum(0) / w.sum(0)

    def at(self, xy):
        local = self.local(xy)
        self._ensure_grid(local)
        p = local / JUNCTION_CELL_M
        i, j = np.floor(p[:, 0]).astype(int), np.floor(p[:, 1]).astype(int)
        fx, fy = p[:, 0] - i, p[:, 1] - j
        li, lj = i - self.i0, j - self.j0
        a, b, c, d = self.grid[lj, li], self.grid[lj, li + 1], self.grid[lj + 1, li], self.grid[lj + 1, li + 1]
        return np.where(fy > fx, a + fy * (c - a) + fx * (d - c), a + fx * (b - a) + fy * (d - b))

    def top(self, p, uv, t, lift=0.0):
        import fast
        fast.require(52, 'follow_tris')
        q = np.ascontiguousarray(self.local(p))
        self._ensure_grid(q)
        # No terrain-step suppression on a bridge. All intersecting surfaces use these exact grid triangles.
        v, uv, tris, src = fast._ef.follow_tris(q, np.ascontiguousarray(uv, np.float64),
                                               np.ascontiguousarray(t, np.int64), JUNCTION_CELL_M,
                                               self.grid, int(self.i0), int(self.j0), 0.001, 1e9, 0.0)
        v = np.asarray(v)
        v[:, :2] = dnp.matmul(v[:, :2], self.basis) + self.joint[:2]
        v[:, 2] += lift
        return v, np.asarray(uv), np.asarray(tris), np.asarray(src)

    def edge(self, xy):
        """Split a boundary at the same grid edges/diagonals as top(), including vertical collision skirts."""
        xy = np.asarray(xy, np.float64)
        local = self.local(xy) / JUNCTION_CELL_M
        indices, fractions = [], []
        for j, (a, b) in enumerate(zip(local[:-1], local[1:])):
            cuts = [0.0]
            for u, v in zip((a[0], a[1], a[0] - a[1]), (b[0], b[1], b[0] - b[1])):
                if abs(v - u) < 1e-10:
                    continue
                k = np.arange(math.floor(min(u, v)) + 1, math.ceil(max(u, v)))
                f = (k - u) / (v - u)
                cuts.extend(f[(f > 1e-9) & (f < 1 - 1e-9)])
            cuts = np.unique(cuts)
            indices.extend([j] * len(cuts)); fractions.extend(cuts)
        indices.append(len(xy) - 2); fractions.append(1.0)
        j, f = np.asarray(indices, np.int64), np.asarray(fractions)
        return xy[j] + f[:, None] * (xy[j + 1] - xy[j]), j, f


def _collect_cluster_ground_approaches(sources):
    """Deduplicated (pts, arc_s, width) of non-deck ground/frontage carriageways for cluster overhang rim pinning."""
    out = []
    seen = set()
    for c in sources:
        if c.get("deck") or c.get("tunnel") or c.get("fixed") or c.get("h") is not None or c.get("drive"):
            continue
        w = float(c.get("w") or 0.0)
        if w < GROUND_COVER_MIN_W or layer_of(c) not in ("base", "frontage") or c.get("n") is None:
            continue
        p = np.asarray(c["n"], np.float64)
        if p.ndim != 2 or p.shape[1] < 3 or len(p) < 2 or not np.isfinite(p[:, :3]).all():
            continue
        p = p[:, :3]
        p = p[np.r_[True, dnp.norm(np.diff(p[:, :2], axis=0), axis=1) > 1e-6]]
        if len(p) < 2:
            continue
        s = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(p[:, :2], axis=0).T))]
        if float(s[-1]) < 1.5:
            continue
        sig = (round(w, 2), round(float(p[0, 0]), 2), round(float(p[0, 1]), 2),
               round(float(p[-1, 0]), 2), round(float(p[-1, 1]), 2))
        if sig in seen:
            continue
        seen.add(sig)
        out.append((p, s, w))
    return out


def _apply_cluster_overhang_pins(ent, joint_xyz, pp, field, g_roads):
    """Greedily anchor overhanging cluster rims to rising ground approaches while preserving JUNCTION_CLUSTER_PIN_TOL_M."""
    if not ent or not g_roads:
        return field
    short_stubs = []
    for br_c, br_p in ent:
        blen = float(dnp.hypot(*np.diff(br_p[:, :2], axis=0).T).sum())
        if blen <= 2.5:
            short_stubs.append((br_c.get("fid"), br_p[0], br_p[-1]))
    if not short_stubs:
        return field
    cur_field = field
    cur_pp = np.asarray(pp, np.float64)
    for gp0, gs0, gw in g_roads:
        matched_fid = None
        gp, gs = None, None
        for sfid, sp0, sp1 in short_stubs:
            if (float(dnp.hypot(sp0[0] - gp0[0, 0], sp0[1] - gp0[0, 1])) <= 0.75 and abs(float(sp0[2]) - float(gp0[0, 2])) <= 0.20) or \
               (float(dnp.hypot(sp1[0] - gp0[0, 0], sp1[1] - gp0[0, 1])) <= 0.75 and abs(float(sp1[2]) - float(gp0[0, 2])) <= 0.20):
                matched_fid, gp, gs = sfid, gp0, gs0
                break
            if (float(dnp.hypot(sp0[0] - gp0[-1, 0], sp0[1] - gp0[-1, 1])) <= 0.75 and abs(float(sp0[2]) - float(gp0[-1, 2])) <= 0.20) or \
               (float(dnp.hypot(sp1[0] - gp0[-1, 0], sp1[1] - gp0[-1, 1])) <= 0.75 and abs(float(sp1[2]) - float(gp0[-1, 2])) <= 0.20):
                matched_fid = sfid
                gp = gp0[::-1]
                gs = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(gp[:, :2], axis=0).T))]
                break
        if gp is None:
            continue
        s_tot = float(gs[-1])
        s_rim = 0.0
        for sq in np.arange(0.5, min(8.0, s_tot) + 1e-6, 0.25):
            qx = float(dnp.interp(sq, gs, gp[:, 0]))
            qy = float(dnp.interp(sq, gs, gp[:, 1]))
            q_xy = np.array([[qx, qy]], np.float64)
            if any(
                br_c.get("fid") != matched_fid
                and float(_seg_nearest_z(q_xy, br_p[:, :2], np.zeros(len(br_p)))[0][0]) <= 0.5 * float(br_c["w"]) + PARAPET_W + 0.45
                for br_c, br_p in ent
            ):
                s_rim = float(sq)
        if s_rim < 1.5:
            continue
        gx = float(dnp.interp(s_rim, gs, gp[:, 0]))
        gy = float(dnp.interp(s_rim, gs, gp[:, 1]))
        gz = float(dnp.interp(s_rim, gs, gp[:, 2]))
        dz_over = gz - float(cur_field.at(np.array([[gx, gy]], np.float64))[0])
        if not (0.06 <= dz_over <= 0.50):
            continue
        si = min(max(int(np.searchsorted(gs[1:], s_rim, side="right")), 0), len(gp) - 2)
        du = gp[si + 1, :2] - gp[si, :2]
        dn = max(float(dnp.hypot(du[0], du[1])), 1e-9)
        ux, uy = float(du[0]) / dn, float(du[1]) / dn
        lat_r = min(3.6, 0.40 * gw)
        lx, ly = -uy * lat_r, ux * lat_r
        rim_pins = []
        for s_p in (max(0.75, s_rim - 1.25), s_rim):
            px_r = float(dnp.interp(s_p, gs, gp[:, 0]))
            py_r = float(dnp.interp(s_p, gs, gp[:, 1]))
            rim_pins.extend([[px_r, py_r, gz], [px_r + lx, py_r + ly, gz], [px_r - lx, py_r - ly, gz]])
        kept_pp = []
        for pi in range(len(cur_pp)):
            px, py, pz = float(cur_pp[pi, 0]), float(cur_pp[pi, 1]), float(cur_pp[pi, 2])
            d_g, s_g = _seg_nearest_z(np.array([[px, py]], np.float64), gp[:, :2], gs)
            if pz < gz - 0.04 and float(d_g[0]) <= 0.5 * gw + 0.75 and float(s_g[0]) <= s_rim + 1.5:
                continue
            kept_pp.append([px, py, pz])
        kept_pp.extend(rim_pins)
        try_pp = np.asarray(kept_pp, np.float64)
        field_try = _JunctionSurface(ent, joint_xyz, pins=try_pp)
        if np.max(np.abs(field_try.at(try_pp[:, :2]) - try_pp[:, 2])) <= JUNCTION_CLUSTER_PIN_TOL_M:
            cur_field = field_try
            cur_pp = try_pp
    return cur_field


def _junction_field_too_steep(field, ent, max_grade=0.22):
    """True if a solved _JunctionSurface lattice introduces an unphysical cliff (> max(max_grade, max_branch_grade + 0.06))
    inside the footprint of its constituent branches."""
    if not ent:
        return False
    max_bg = 0.0
    pts_all = []
    for c, p in ent:
        p_a = np.asarray(p, np.float64)
        if len(p_a) >= 2:
            dxy = dnp.hypot(*np.diff(p_a[:, :2], axis=0).T)
            dz = np.abs(np.diff(p_a[:, 2]))
            ok = dxy > 0.25
            if ok.any():
                max_bg = max(max_bg, float((dz[ok] / dxy[ok]).max()))
            pts_all.append(p_a[:, :2])
            hw = 0.5 * float(c.get("w") or 0.0)
            if hw > 0.1:
                seg = np.diff(p_a[:, :2], axis=0)
                sl = np.maximum(dnp.hypot(seg[:, 0], seg[:, 1]), 1e-9)
                tx = np.r_[seg[:, 0] / sl, seg[-1, 0] / sl[-1]]
                ty = np.r_[seg[:, 1] / sl, seg[-1, 1] / sl[-1]]
                u = np.c_[-ty, tx] * hw
                pts_all.append(p_a[:, :2] + u)
                pts_all.append(p_a[:, :2] - u)
    if not pts_all:
        return False
    q = field.local(np.vstack(pts_all))
    field._ensure_grid(q)
    g = field.grid
    if g.shape[0] < 2 or g.shape[1] < 2:
        return False
    gx = np.abs(np.diff(g, axis=1)) / JUNCTION_CELL_M
    gy = np.abs(np.diff(g, axis=0)) / JUNCTION_CELL_M
    lim = max(float(max_grade), max_bg + 0.06)
    li = np.clip(np.floor(q[:, 0] / JUNCTION_CELL_M).astype(int) - field.i0, 0, g.shape[1] - 2)
    lj = np.clip(np.floor(q[:, 1] / JUNCTION_CELL_M).astype(int) - field.j0, 0, g.shape[0] - 2)
    cell_g = np.maximum(
        np.maximum(gx[lj, li], gx[lj + 1, li]),
        np.maximum(gy[lj, li], gy[lj, li + 1]),
    )
    return bool(float(cell_g.max()) > lim)


def _junction_surfaces(chunks, context=(), ground=()):
    """By fid: complete, short 3+-branch junctions only. Crossing/stacked decks and incomplete clipped parts stay
    with the existing profile. Context supplies the same complete profiles to each neighbouring tile."""
    by_fid = {}
    for c in list(context) + list(chunks):
        if not c.get('deck') or not c.get('fixed') or c.get('tunnel') or not c.get('fid'):
            continue
        if c.get('jn') is None or not len(c['jn']):
            continue
        p = np.asarray(c['jn'], np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
            continue
        if not (0 < float(c['w']) <= 60.0):
            continue
        p = p[np.r_[True, dnp.norm(np.diff(p[:, :2], axis=0), axis=1) > 1e-6]]
        if len(p) < 2:
            continue
        length = float(dnp.norm(np.diff(p[:, :2], axis=0), axis=1).sum())
        key = (length, tuple(p.ravel()))
        old = by_fid.get(c['fid'])
        if old is None or key > old[0]:
            by_fid[c['fid']] = (key, c, p)
    import fast
    fast.require(241, "junction_groups")
    kept = [(c, p) for _fid, (key, c, p) in sorted(by_fid.items()) if key[0] <= JUNCTION_MAX_PART_M]
    if not kept:
        return {}
    ends, plen, half, skip, bbox = [], [], [], [], []
    for c, p in kept:
        for q, r in ((p[0], p[1]), (p[-1], p[-2])):
            d = r[:2] - q[:2]
            d = d / max(float(dnp.hypot(*d)), 1e-9)
            ends.append([q[0], q[1], q[2], d[0], d[1]])
        plen.append(float(dnp.norm(np.diff(p[:, :2], axis=0), axis=1).sum()))
        half.append(float(c['w']) / 2)
        skip.append(1 if c.get('jskip') else 0)
        bbox.append([*p[:, :2].min(0), *p[:, :2].max(0)])
    prm = np.array([JUNCTION_JOIN_M, JUNCTION_JOIN_Z_M, JUNCTION_MAX_PART_M, JUNCTION_MAX_BRANCHES,
                    1.0 if JUNCTION_CLUSTER_ON else 0.0, JUNCTION_CLUSTER_MAX_PARTS, JUNCTION_CLUSTER_MAX_M], np.float64)
    _grp, _field, fields, members, pins = fast._ef.junction_groups(
        np.ascontiguousarray(ends, np.float64), np.asarray(plen, np.float64), np.asarray(half, np.float64),
        np.asarray(skip, np.int64), np.ascontiguousarray(bbox, np.float64), prm)
    fields_arr = np.asarray(fields)
    if len(fields_arr) and np.any(fields_arr[:, 0] != 0):
        has_g_in_chunks = any(
            not c.get("deck") and not c.get("fixed") and not c.get("tunnel") and c.get("n") is not None
            and float(c.get("w") or 0.0) >= GROUND_COVER_MIN_W
            for c in chunks
        )
        g_src = (list(context) + list(chunks)) if has_g_in_chunks else (list(context) + list(chunks) + list(ground))
        g_roads = _collect_cluster_ground_approaches(g_src)
    else:
        g_roads = ()
    out = {}
    for f, (kind, jx, jy, jz) in enumerate(fields_arr):
        ent = [(kept[k][0], kept[k][1][::-1] if rev else kept[k][1]) for ff, k, rev in members if ff == f]
        pp = pins[pins[:, 0] == f][:, 1:]
        if kind == 0:
            field = _JunctionSurface(ent, np.array([jx, jy, jz]))
            # Each far endpoint is pinned to its ground approach. Nearby outgoing arms
            # can pull it up or down; the 2 m lattice can also move an off-grid grade knot.
            # Reject the whole shared field if any transition would gain a visible step.
            if np.max(np.abs(field.at(pp[:, :2]) - pp[:, 2])) > 0.01:
                continue
        else:
            # a cluster of joints (a junction over a lid): one field, its lone ends pinned to their approaches
            joint_xyz = np.array([jx, jy, jz])
            field = _JunctionSurface(ent, joint_xyz, pins=pp)
            if len(pp) and np.max(np.abs(field.at(pp[:, :2]) - pp[:, 2])) > JUNCTION_CLUSTER_PIN_TOL_M:
                continue
            field = _apply_cluster_overhang_pins(ent, joint_xyz, pp, field, g_roads)
            field.cluster = True
        if _junction_field_too_steep(field, ent):
            continue
        out.update({c['fid']: field for c, _p in ent})
    return out


class _PadSurface(_JunctionSurface):
    """A pad follows its adjoining deck surface; away from it the existing approach heights stay. The overlap
    includes a grid-cell margin so the pad's triangles cannot interpolate an old approach height through a deck."""
    def __init__(self, ring, centre, ribbons_, junctions):
        self.ring = np.asarray(ring, np.float64)
        self.centre = np.asarray(centre, np.float64)
        self.ribbons = []
        for (left, right, _v, _m, _layer, z), c in ribbons_:
            if c.get('fid') not in junctions:
                continue
            mid = (left + right) / 2
            profile = np.asarray(c['jn'], np.float64)
            if not any(dnp.norm(profile[at, :2] - self.centre[:2]) <= JUNCTION_JOIN_M and
                       abs(profile[at, 2] - centre[2]) <= JUNCTION_JOIN_Z_M for at in (0, -1)):
                continue
            j = np.argmin(dnp.norm(mid - self.centre[:2], axis=1))
            if abs(z[j] - centre[2]) > JUNCTION_JOIN_Z_M:
                continue
            self.ribbons.append((left, right, z, junctions.get(c.get('fid'))))
        field = next((f for _l, _r, _z, f in self.ribbons if f is not None), None)
        self.joint = field.joint if field is not None else self.centre
        self.basis = field.basis if field is not None else np.eye(2)
        xy = self.local(self.ring)
        self.i0, self.j0 = np.floor((xy.min(0) - 2) / JUNCTION_CELL_M).astype(int)
        i1, j1 = np.ceil((xy.max(0) + 2) / JUNCTION_CELL_M).astype(int)
        x, y = np.meshgrid(np.arange(self.i0, i1 + 1) * JUNCTION_CELL_M,
                           np.arange(self.j0, j1 + 1) * JUNCTION_CELL_M)
        world = dnp.matmul(np.c_[x.ravel(), y.ravel()], self.basis) + self.joint[:2]
        self.grid = np.ascontiguousarray(self._pad_height(world).reshape(x.shape))

    def _grid_height(self, xy):
        return self._pad_height(dnp.matmul(xy, self.basis) + self.joint[:2])

    def _pad_height(self, xy):
        ring, c = self.ring, self.centre
        # Extend the original centre/rim fan to the surrounding grid's boundary.
        original = np.full(len(xy), c[2] - PAD_DROP)
        closest = np.full(len(xy), np.inf)
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            d, e = a[:2] - c[:2], b[:2] - c[:2]
            det = d[0] * e[1] - d[1] * e[0]
            if abs(det) < 1e-9:
                continue
            q = xy - c[:2]
            u, v = (q[:, 0] * e[1] - q[:, 1] * e[0]) / det, (d[0] * q[:, 1] - d[1] * q[:, 0]) / det
            outside = np.maximum(-u, 0) + np.maximum(-v, 0) + np.maximum(u + v - 1, 0)
            hit = outside < closest
            original[hit] = c[2] + u[hit] * (a[2] - c[2]) + v[hit] * (b[2] - c[2]) - PAD_DROP
            closest[hit] = outside[hit]
        distance, target = np.full(len(xy), np.inf), original.copy()
        for left, right, z, field in self.ribbons:
            mid = (left + right) / 2
            a, d = mid[:-1], np.diff(mid, axis=0)
            t = np.clip(((xy[:, None] - a) * d).sum(2) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
            ds = dnp.norm(xy[:, None] - a - t[:, :, None] * d, axis=2)
            j = np.argmin(ds, axis=1)
            idx = np.arange(len(xy))
            f = t[idx, j]
            # Distance to the flat-ended slab, not a capsule around its centreline. Capsule end caps had pulled
            # the elevated surface several metres too far along a ground approach.
            gap = np.full(len(xy), np.inf)
            for la, ra, lb, rb in zip(left[:-1], right[:-1], left[1:], right[1:]):
                poly = np.array([la, ra, rb, lb])
                e = np.roll(poly, -1, axis=0) - poly
                delta = xy[:, None] - poly
                cross = e[:, 0] * delta[:, :, 1] - e[:, 1] * delta[:, :, 0]
                inside = (cross >= -1e-8).all(1) | (cross <= 1e-8).all(1)
                u = np.clip((delta * e).sum(2) / np.maximum((e * e).sum(1), 1e-12), 0, 1)
                edge_dist = dnp.norm(delta - u[:, :, None] * e, axis=2).min(1)
                gap = np.minimum(gap, np.where(inside, 0, edge_dist))
            hit = gap < distance
            hh = field.at(xy) if field is not None else z[j] + f * (z[j + 1] - z[j])
            target[hit], distance[hit] = hh[hit], gap[hit]
        weight = np.clip((2 * JUNCTION_CELL_M + 2.5 - distance) / 2.5, 0, 1)
        weight = weight * weight * (3 - 2 * weight)
        return weight * target + (1 - weight) * original


def _pad_without_ground(p, t, uv, material, origin, ground, centre):
    """Cut a filler pad out of its adjoining ground carriageways. Those already have terrain collision; a pad fan
    superimposed on a curved approach ended in a 63 cm lip in the captured Swiss junction. Clip sides/railings too,
    without adding artificial closing faces at the opening. Bridge slabs themselves are never removed here."""
    for c in ground:
        line = np.asarray(c.get('n', ()), np.float64)
        if (c.get('fixed') or c.get('deck') or c.get('tunnel') or c.get('apron') or c.get('h') is not None or
                c.get('drive') or layer_of(c) != 'base' or float(c.get('w', 0)) < GROUND_COVER_MIN_W or
                line.ndim != 2 or len(line) < 2 or line.shape[1] < 3):
            continue
        if not any(dnp.norm(line[at, :2] - centre[:2]) < 1.0 and
                   abs(line[at, 2] - centre[2]) < JUNCTION_JOIN_Z_M for at in (0, -1)):
            continue
        xy = line[:, :2] - np.asarray(origin)[:2]
        normals = _normals(xy) * (float(c['w']) / 2 + 0.05)
        left, right = xy + normals, xy - normals
        for la, ra, lb, rb in zip(left[:-1], right[:-1], left[1:], right[1:]):
            quad = np.array([la, ra, rb, lb])
            qlo, qhi = quad.min(0), quad.max(0)
            tri = p[t, :2]
            hit = (tri.max(1) >= qlo).all(1) & (tri.min(1) <= qhi).all(1)
            if not hit.any():
                continue
            # Partition a triangle into the portions outside each successive half-plane. The remainder after
            # all four edges is inside the road and discarded. Interpolation retains the original 3D surface/UV.
            edge = np.roll(quad, -1, axis=0) - quad
            sign = np.sign(np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) -
                                  np.roll(quad[:, 0], -1) * quad[:, 1]))
            if not sign:
                continue
            pieces, labels = [], []
            for indices, mat in zip(t[hit], material[hit]):
                inside = np.c_[p[indices], uv[indices]]
                for a, d in zip(quad, edge):
                    if len(inside) < 3:
                        break
                    distance = sign * (d[0] * (inside[:, 1] - a[1]) - d[1] * (inside[:, 0] - a[0]))
                    if (distance >= -1e-9).all():
                        continue
                    if (distance <= 1e-9).all():
                        pieces.append(inside); labels.append(mat); inside = np.zeros((0, 5)); break
                    inn, out = [], []
                    for j in range(len(inside)):
                        k = (j + 1) % len(inside)
                        point, nxt, da, db = inside[j], inside[k], distance[j], distance[k]
                        (inn if da >= 0 else out).append(point)
                        if (da >= 0) != (db >= 0):
                            cut = point + (nxt - point) * (da / (da - db))
                            inn.append(cut); out.append(cut)
                    if len(out) >= 3:
                        pieces.append(np.array(out)); labels.append(mat)
                    inside = np.array(inn)
            tt, mm, pp, uu = [t[~hit]], [material[~hit]], [p], [uv]
            at = len(p)
            for poly, mat in zip(pieces, labels):
                pp.append(poly[:, :3]); uu.append(poly[:, 3:])
                fan = np.array([(at, at + i, at + i + 1) for i in range(1, len(poly) - 1)], np.int64)
                tt.append(fan); mm.append(np.full(len(fan), mat)); at += len(poly)
            p, t, uv, material = np.concatenate(pp), np.concatenate(tt), np.concatenate(uu), np.concatenate(mm)
    used, inverse = np.unique(t, return_inverse=True)
    return p[used], inverse.reshape(-1, 3), uv[used], material


def trim_overlaps(rb, context=(), shared=None, coplanar=False, min_dz=None):
    """The deck ribbons rb ([(ribbon, chunk)]: ribbons()' (left, right, v, m, layer, z) of "fixed" decks) with each
    edge pulled in where another deck (rb's or the context's, the decks around the tile: the same trim in every tile)
    overlaps it in plan at a height TRIM_DZ apart: both end halfway between their centre lines (a gore; a parapet on the
    higher one from PARAPET_COVER_DZ apart), each road on its own surface, instead of the higher one's side standing in
    the lower one's lanes, and a car on the lower one's line riding the higher one's slab until it ends: a
    US-101 exit ramp diverging downhill under its mainline's 18.8 m deck put that deck's edge 0.9 m from the ramp's
    centre, and an AI car drove into it at 29 mph (Los Angeles, 2026-10-27). Only a deck running along it (within
    TRIM_ALONG_DEG) trims it: one crossing it at another height is an overpass, not a gore. Pure."""
    if not rb:
        return rb
    import fast
    use_cop = bool(coplanar or (shared and getattr(fast._ef, "VERSION", 0) >= 536))
    fast.require(536 if use_cop else 373, "deck_trim_coplanar" if use_cop else "deck_trim_overlaps")
    # (the cuts are native: earthfast deck_trim_overlaps, meshtrim.rs; each deck against every other deck near it was
    # a numpy round of a few rows, hundreds a tile)
    owners, groups, lefts, rights, zs, lens, own_in, targets = {}, {}, [], [], [], [], [], []
    oid, gid, sh, bks, pes = [], [], [], [], []
    for n, ((left, right, v, m, layer, z), c) in enumerate(list(rb) + list(context)):
        # Paint on the higher carriageway of a divided road can run above the neighbouring
        # carriageway. Only physical surfaces own an edge that can trim another surface.
        if z is None or layer not in (None, "base"):
            continue
        if use_cop:         # (P3e: each row's cross slope, and whether its first / last row is its part's own end)
            bk = _bank_rows(c, len(left))
            bks.append(np.zeros(len(left)) if bk is None else bk)
            pe = c.get("pe")
            pes.extend([True, True] if pe is None else [bool(pe[0]), bool(pe[1])])
        if n < len(rb):
            targets.append(len(oid))
        owner = c.get("fid", ("n", n))
        oid.append(owners.setdefault(owner, len(owners)))
        if shared:
            g = shared.get(owner)
            gid.append(groups.setdefault(id(g), len(groups)))
            sh.append(owner in shared)
        else:
            gid.append(-1)
            sh.append(False)
        lefts.append(np.asarray(left, np.float64)[:, :2])
        rights.append(np.asarray(right, np.float64)[:, :2])
        zs.append(np.asarray(z, np.float64).reshape(-1))
        lens.append(len(lefts[-1]))
    if not targets:
        return list(rb)
    args = (np.ascontiguousarray(np.concatenate(lefts)), np.ascontiguousarray(np.concatenate(rights)),
            np.ascontiguousarray(np.concatenate(zs)), np.r_[0, np.cumsum(lens)].astype(np.int64),
            np.array(oid, np.int64), np.array(gid, np.int64), np.array(sh, bool), np.array(targets, np.int64))
    dz_lo = float(TRIM_DZ[0]) if min_dz is None else float(min_dz)
    tl_all, tr_all = fast._ef.deck_trim_overlaps(*args, np.array(
        [dz_lo, TRIM_DZ[1], TRIM_GAP_M, 1.0 if shared else 0.0, TRIM_ALONG_COS], np.float64))
    # (keep_edges: a tunnel's floor inside its own tube, roads._tunnel_chunks, is not pulled in under another deck
    # over it: its tube is built at the floor's whole width, and the pulled-in edge stood 0.25-0.5 m off its own tube's
    # shoulder under a floor 3.3 m over it at Bergen's Lovstakk junctions, a crack along the lanes; t1k)
    at = 0
    for (r, c) in rb:
        if r[5] is None:
            continue
        k = len(r[0])
        if c.get("keep_edges"):
            tl_all[at:at + k] = 0.0
            tr_all[at:at + k] = 0.0
        at += k
    cop = None
    if use_cop:
        # (BNE_ROADSHAPE=profile, road revamp v2 P3d / P3e: two decks running along each other in plan whose surfaces
        # meet at one height at their seam (COP_TOL_M), which the joint profile holds (its sheet and twin couplings),
        # each end on one seam line between their centre lines (earthfast deck_trim_coplanar) with no gap: one surface, where both slabs' full tops overlapped (two
        # faces at one height, z-fighting: Ottawa t4's merge, the Nordschleife's overlapping raceway decks), a
        # junction's (shared) too: its field lays each half on its one surface. Not an exit's union (P2b: "sx" /
        # "noslab", drawn as one already) against anything)
        # (deck ribbons alone: never a marking's or a sidewalk's ribbon, which a tile draws in its window only;
        # Codex review of P3d)
        # (a legacy tunnel floor stays out; BNE_ROADSYS=surface: but an underwater tunnel's floor whose bores subsea holds at one floor ("twin_floor",
        # roads._tunnel_chunks): Fort McHenry's 14 m bores 11-15 m apart overlap, two slabs at one height)
        ok = np.array([
            bool(c.get("deck"))
            and (bool(coplanar) or (bool(shared) and c.get("fid") in shared)
                 or (bool(c.get("tunnel")) and bool(c.get("rec") or c.get("twin_floor"))))
            and not (c.get("noslab") or c.get("sx") or c.get("surface_ref")
                     or (c.get("tunnel") and not (c.get("rec") or c.get("twin_floor"))))
            for (r, c) in list(rb) + list(context) if r[5] is not None and r[4] in (None, "base")
        ], bool)
        if ok.any():
            pick = np.flatnonzero(ok)
            remap = np.full(len(ok), -1, np.int64)
            remap[pick] = np.arange(len(pick))
            sub_t = [int(remap[t]) for t in targets if ok[t]]
            if sub_t:
                lens_a = np.asarray(lens, np.int64)
                off_a = np.r_[0, np.cumsum(lens_a)]
                rows = np.concatenate([np.arange(off_a[i], off_a[i + 1]) for i in pick])
                pe_a = np.asarray(pes, bool).reshape(-1, 2)
                cl, cr = fast._ef.deck_trim_coplanar(
                    np.ascontiguousarray(args[0][rows]), np.ascontiguousarray(args[1][rows]),
                    np.ascontiguousarray(args[2][rows]), np.ascontiguousarray(np.concatenate(bks)[rows], np.float64),
                    np.r_[0, np.cumsum(lens_a[pick])].astype(np.int64), args[4][pick], args[5][pick],
                    args[6][pick], np.ascontiguousarray(pe_a[pick].reshape(-1)), np.array(sub_t, np.int64),
                    np.array([COP_TOL_M, TRIM_ALONG_COS, 0.0, TRIM_DZ[0]], np.float64))
                # (back onto the targets' rows, in targets' order: each target's run of points)
                tpos = np.r_[0, np.cumsum(lens_a[np.asarray(targets, np.int64)])]
                spos = np.r_[0, np.cumsum(lens_a[pick[sub_t]])]
                cop = np.zeros((len(tl_all), 2), bool)      # (the rows whose edge a coplanar deck cut: _cop_reach)
                j = 0
                for n, t in enumerate(targets):
                    if not ok[t]:
                        continue
                    a, b = tpos[n], tpos[n + 1]
                    xl, xr = cl[spos[j]:spos[j + 1]], cr[spos[j]:spos[j + 1]]
                    cop[a:b, 0], cop[a:b, 1] = xl > 0.0, xr > 0.0
                    tl_all[a:b] = np.maximum(tl_all[a:b], xl)
                    tr_all[a:b] = np.maximum(tr_all[a:b], xr)
                    j += 1
    out = []
    at = 0
    for n, ((left, right, v, m, layer, z), c) in enumerate(rb):
        if z is None or layer not in (None, "base"):
            out.append(((left, right, v, m, layer, z), c))
            continue
        k = len(left)
        tl, tr = tl_all[at:at + k], tr_all[at:at + k]
        at += k
        if not (tl.any() or tr.any()):
            out.append(((left, right, v, m, layer, z), c))
            continue
        hw = dnp.hypot(*(left - right).T) / 2
        u = (left - right) / np.maximum(2 * hw, 1e-9)[:, None]       # unit left
        cp = cop[at - k:at] if cop is not None else None
        # (never past the centre line: at least a tenth of the deck stays; P3d: a coplanar cut to the centre line at
        # most, the other deck's slab going on from it (two merging decks' ends one surface, not a 10 % strip twice))
        tl = np.minimum(tl, np.where(cp[:, 0], hw, 0.9 * hw) if cp is not None else 0.9 * hw)
        tr = np.minimum(tr, np.where(cp[:, 1], hw, 0.9 * hw) if cp is not None else 0.9 * hw)
        if cp is not None and cp.any():
            c = dict(c, cop=cp.copy())
        out.append(((left - u * tl[:, None], right + u * tr[:, None], v, m, layer, z), c))
    return out


def _slab_ribbons(chunks, ctx, junctions):
    """Original and trimmed ribbons of the slabs drawn by deck(), with fixed ribbon pairs as context."""
    raw = [(r, c) for r, c in ribbon_pairs([c for c in chunks if c.get("deck")]) if r[5] is not None]
    return raw, trim_overlaps(raw, ctx, junctions, coplanar=_coplanar_decks())


def _slab_medians(rb, context, owners=None):
    skip = {n for n, (_, c) in enumerate(rb)
            if c.get("rch") or (owners is not None and c.get("fid") not in owners)}
    if len(skip) == len(rb):
        return [None] * len(rb)
    neighbours = [(r, c) for r, c in zip(ribbons(context), context) if r[5] is not None]
    return _median_gaps(rb, neighbours, skip=skip)


def _deck_walk_runs(rbc, walks, chunks, context, ctx):
    """Surviving runs by skin ribbon index. A walk can enter a tile without its deck centreline."""
    import fast
    chunks, context = _slab_chunks(chunks), _slab_chunks(context)
    ctx = [(r, c) for r, c in ctx if not c.get("noslab")]
    junctions = _junction_surfaces(chunks, context)
    raw, trimmed = _slab_ribbons(chunks, ctx, junctions)
    slabs = {}

    def collect(original, cut, neighbours, owners):
        medians = _slab_medians(cut, neighbours, owners)
        for (r, _), (trim, c), med in zip(original, cut, medians):
            if c.get("fid") in owners and trim[4] == "base" and not c.get("surface_ref"):
                _, el, er, _, _ = _slab_edges(trim, c, med)
                slabs.setdefault(c["fid"], []).append(((r[0] + r[1]) * 0.5, el, er))

    collect(raw, trimmed, context, walks)
    missing = walks.keys() - slabs.keys()
    if missing and any(c.get("ctx") and c.get("deck") and c.get("fid") in missing for _, c in ctx):
        # Use the wide decks as one set: median reach sees their trimmed edges too.
        # Prefer these full neighbours to tile-clipped copies of the same feature.
        wide = [(r, c) for r, c in ctx if c.get("ctx") and c.get("deck")]
        wide_owners = {c.get("fid") for _, c in wide}
        neighbours = [(r, c) for r, c in raw if c.get("fid") not in wide_owners]
        neighbours.extend((r, c) for r, c in ctx if not (c.get("ctx") and c.get("deck")))
        cut = trim_overlaps(wide, neighbours, junctions, coplanar=_coplanar_decks())
        collect(wide, cut, [c for _, c in neighbours], missing)
    runs = {}
    for fid in sorted(slabs, key=lambda fid: walks[fid][0]):
        ids = walks[fid]
        pieces = slabs[fid]
        fast.require(676, "deck_overlay_clamp")
        mid, sl, sr = (np.concatenate(rows) for rows in zip(*pieces))
        off = np.cumsum([0] + [len(piece[0]) for piece in pieces], dtype=np.int64)
        left, right, keep = fast._ef.deck_overlay_clamp(
            np.concatenate([rbc[i][0][0] for i in ids]), np.concatenate([rbc[i][0][1] for i in ids]),
            mid, sl, sr, off)
        start = 0
        for i in ids:
            (_, _, v, m, layer, z), c = rbc[i]
            end = start + len(v)
            l, r = left[start:end], right[start:end]
            cuts = np.flatnonzero(np.diff(np.r_[False, keep[start:end], False])).reshape(-1, 2)
            runs[i] = [((l[a:b], r[a:b], v[a:b], m, layer, z[a:b]), c)
                       for a, b in cuts if b - a >= 2]
            start = end
    return runs


def _trim_skin_ribbons(rbc, chunks, context, junctions, min_dz=0.0):
    """Keep owned legacy sidewalks out of the skin overlap trim, both as targets and neighbours."""
    import roadsys
    ctx = [(r, c) for r, c in ribbon_pairs(context) if r[5] is not None]
    if roadsys.STRUCTURES:
        return trim_overlaps(rbc, ctx, junctions, coplanar=_coplanar_decks(), min_dz=min_dz)

    from roads import DECK_WALK

    def is_walk(c):
        return c.get("fixed") and not c.get("deck") and c["m"] == DECK_WALK["m"] and c.get("fid") is not None

    walks = {}
    for i, (_, c) in enumerate(rbc):
        if is_walk(c):
            walks.setdefault(c["fid"], []).append(i)
    runs = _deck_walk_runs(rbc, walks, chunks, context, ctx) if walks else {}
    if any(is_walk(c) for _, c in ctx):
        owners = {c.get("fid") for r, c in rbc + ctx if r[5] is not None and r[4] == "base"
                  and c.get("deck") and not (c.get("noslab") or c.get("surface_ref"))}
        ctx = [(r, c) for r, c in ctx if not (is_walk(c) and c["fid"] in owners)]
    other = [pair for i, pair in enumerate(rbc) if i not in runs] if runs else rbc
    trimmed = trim_overlaps(other, ctx, junctions, coplanar=_coplanar_decks(), min_dz=min_dz)
    if not runs:
        return trimmed
    # Reinsert every kept run at its original chunk's position.
    rest = iter(trimmed)
    out = []
    for i in range(len(rbc)):
        if i in runs:
            out.extend(runs[i])
        else:
            out.append(next(rest))
    return out


def _cop_reach(c, rl, rr, cl, cr):
    """The slab's reach and cover flags of a deck ribbon with the rows whose edge a coplanar deck cut (trim_overlaps'
    "cop", BNE_ROADSHAPE=profile P3d) at no reach and covered there: the other deck's slab goes on from that edge (the
    reach past it, a parapet's footing or a median's fill, was the other slab's top twice over)."""
    cop = c.get("cop")
    if cop is None:
        return rl, rr, cl, cr
    cop_a = np.asarray(cop, bool)
    if cop_a.ndim != 2 or cop_a.shape != (len(rl), 2):
        return rl, rr, cl, cr
    return (np.where(cop_a[:, 0], 0.0, rl), np.where(cop_a[:, 1], 0.0, rr), np.asarray(cl) | cop_a[:, 0],
            np.asarray(cr) | cop_a[:, 1])


def _clip_tris(P, T, UV, M, box):
    """The triangles (positions P (n, 3), T (m, 3), UV (n, 2), material per triangle M) cut to the box (x0, y0, x1, y1):
    those inside kept, those outside dropped, those across its edges clipped (Sutherland-Hodgman, position and uv
    interpolated) and fanned again. Pure."""
    x0, y0, x1, y1 = box
    xy = P[T][:, :, :2]
    inside = ((xy[..., 0] >= x0) & (xy[..., 0] <= x1) & (xy[..., 1] >= y0) & (xy[..., 1] <= y1)).all(1)
    out_ = ((xy[..., 0] < x0).all(1) | (xy[..., 0] > x1).all(1) | (xy[..., 1] < y0).all(1) | (xy[..., 1] > y1).all(1))
    cut = ~inside & ~out_
    if not cut.any():
        return P, T[inside], UV, M[inside]
    planes = ((0, x0, 1.0), (0, x1, -1.0), (1, y0, 1.0), (1, y1, -1.0))     # keep sign * (coord - value) >= 0
    newP, newUV, newT, newM = [], [], [], []
    n = len(P)
    for t, m in zip(T[cut], M[cut]):
        poly = [(P[i], UV[i]) for i in t]
        for ax, val, sg in planes:
            if not poly:
                break
            res = []
            for j in range(len(poly)):
                (pa, ua), (pb, ub) = poly[j], poly[(j + 1) % len(poly)]
                da, db = sg * (pa[ax] - val), sg * (pb[ax] - val)
                if da >= 0:
                    res.append((pa, ua))
                if (da >= 0) != (db >= 0):
                    f = da / (da - db)
                    res.append((pa + (pb - pa) * f, ua + (ub - ua) * f))
            poly = res
        if len(poly) < 3:
            continue
        base = n + sum(len(q) for q in newP)
        newP.append(np.array([q[0] for q in poly]))
        newUV.append(np.array([q[1] for q in poly]))
        k = len(poly)
        newT.append(np.array([(base, base + a, base + a + 1) for a in range(1, k - 1)], np.int64))
        newM.append(np.full(k - 2, m))
    if not newP:
        return P, T[inside], UV, M[inside]
    return (np.concatenate([P] + newP), np.concatenate([T[inside]] + newT), np.concatenate([UV] + newUV),
            np.concatenate([M[inside]] + newM))


def _reach_past(c, box=None, poly=None):
    """Chunk c with each end outside the box or near/outside poly (cut at roads.OVERLAP past the tile's edge) carried on
    straight by 1.5 x its width: a ribbon's square end on a road crossing the seam at a slant left a triangle of the road
    uncovered on each side once both tiles were cut exactly at the edge (the E6 in Norway, 50 degrees). Pure."""
    if c.get("apron"):
        return c
    pts = np.asarray(c["n"] if c.get("n") is not None else (), np.float64)
    if len(pts) < 2:
        return c
    if box is not None:
        x0, y0, x1, y1 = box
        cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        def out_(p, nb_p, idx):
            if not (p[0] < x0 or p[0] > x1 or p[1] < y0 or p[1] > y1):
                return False
            # Extend only away from the tile box, never back into the tile/valley across an off-tile abutment.
            t = p[:2] - nb_p[:2]
            out_dir = np.array([
                (p[0] - x1) if p[0] > x1 else ((p[0] - x0) if p[0] < x0 else 0.0),
                (p[1] - y1) if p[1] > y1 else ((p[1] - y0) if p[1] < y0 else 0.0),
            ], dtype=np.float64)
            return float(t[0] * out_dir[0] + t[1] * out_dir[1]) > 0.0 or (p[0] - cx_b) * t[0] + (p[1] - cy_b) * t[1] > 0.0
    elif poly is not None:
        q_poly = np.asarray(poly, np.float64)[:, :2]
        e_poly = np.roll(q_poly, -1, axis=0) - q_poly
        sgn_p = 1.0 if float(np.sum(q_poly[:, 0] * np.roll(q_poly[:, 1], -1) - np.roll(q_poly[:, 0], -1) * q_poly[:, 1])) >= 0.0 else -1.0
        en_p = np.maximum(dnp.hypot(e_poly[:, 0], e_poly[:, 1]), 1e-9)

        def out_(p, nb_p, idx):
            sd = sgn_p * (e_poly[:, 0] * (p[1] - q_poly[:, 1]) - e_poly[:, 1] * (p[0] - q_poly[:, 0])) / en_p
            min_in = float(sd.min())
            if min_in < -1e-4:
                t = p[:2] - nb_p[:2]
                pc = q_poly.mean(axis=0)
                return float((p[0] - pc[0]) * t[0] + (p[1] - pc[1]) * t[1]) > 0.0
            ct_key = "ct0" if idx == 0 else "ct1"
            return min_in <= 0.35 and (c.get(ct_key) is not None or bool(c.get("deck")))
    else:
        return c
    reach = 1.5 * float(c["w"])
    ends = []
    for at, nb in ((0, 1), (-1, -2)):
        if not out_(pts[at], pts[nb], at):
            ends.append(None)
            continue
        t = pts[at, :2] - pts[nb, :2]
        L = float(dnp.hypot(*t))
        if L < 1e-6:
            ends.append(None)
            continue
        q = pts[at].copy()
        q[:2] += t / L * reach
        if c.get("fixed") and len(q) >= 3:
            q[2] += ((float(pts[at, 2]) - float(pts[nb, 2])) / L) * reach
        ends.append(q)
    if ends[0] is None and ends[1] is None:
        return c
    n = [pts]
    if ends[0] is not None:
        n.insert(0, ends[0][None])
    if ends[1] is not None:
        n.append(ends[1][None])
    out = {**c, "n": np.concatenate(n).tolist()}
    if c.get("deck") and c.get("fixed") and not c.get("tunnel"):
        out["_rp_orig"] = c
        out["_rp_reach0"] = reach if ends[0] is not None else 0.0
    if c.get("bk") is not None:     # (roadshape: a banked deck's slope per node, the new nodes the ends')
        bk = list(c["bk"])
        out["bk"] = ([bk[0]] if ends[0] is not None else []) + bk + ([bk[-1]] if ends[1] is not None else [])
    for e, got in ((0, ends[0]), (1, ends[1])):
        if got is not None:         # (an end carried past the tile's edge is a cut, never the deck's skewed / buried end)
            out.pop(f"sk{e}", None)
            out.pop(f"ov{e}", None)
    if c.get("rch") is not None:
        rc = c["rch"]
        st = list(rc.get("st") or ())
        if st:
            if ends[0] is not None:
                st = [float(st[0]) - reach] + st
            if ends[1] is not None:
                st = st + [float(st[-1]) + reach]
            out["rch"] = {**rc, "st": st}
    if c.get("s0") is not None and c.get("s1") is not None:    # (a strip's distance along its road: the same reach)
        out["s0"] = float(c["s0"]) - (reach if ends[0] is not None else 0.0)
        out["s1"] = float(c["s1"]) + (reach if ends[1] is not None else 0.0)
    return out


GRID_M = heightmap.SQUARE  # the terrain block's square (1 m; 2 m on the lighter ground): its samples on multiples of it, each square cut
                        # from its south-west corner to its north-east one (probed in-game 2026-10-20)


FOLLOW_TOL_MIN = 0.008   # m: road_tol's finest
FOLLOW_TOL = 0.02       # m a road triangle may depart from the drawn ground inside it before it is cut along the
                        # ground's own triangles (follow): flat graded roads stay whole, bends and junctions are cut.
                        # The ground's heights step by its quantum (1/32 m): at 5 mm nearly every triangle was cut (7-15x
                        # the triangles); at 2 cm 1.7x in Baltimore, 5.7x on the E6 in Norway, 7.5x in San Francisco


def _height_grid(frame, elev, xy, q=None, cell=GRID_M, tris=None):
    """(grid [j, i], i0, j0): the terrain block's samples (elev on the cell lattice, rounded to the height quantum q
    as heightmap.write_png does) over the points xy (n, 2) and a sample around. One elev call. tris (m, 3) into xy:
    only the samples round those triangles (their boxes and a sample more: all follow_ground reads), the rest nan,
    the same grid: a strip across a tile (a dirt road, roads.DIRT_LOOK) covers a few % of its box, whose every
    sample was most of the mesh's time (elev is pointwise, so the same heights)."""
    if tris is not None:
        tris = np.asarray(tris, np.int64)
        xy = xy[np.unique(tris)]
    i0 = int(np.floor(xy[:, 0].min() / cell)) - 2
    j0 = int(np.floor(xy[:, 1].min() / cell)) - 2
    i1 = int(np.ceil(xy[:, 0].max() / cell)) + 2
    j1 = int(np.ceil(xy[:, 1].max() / cell)) + 2
    nx, ny = i1 - i0 + 1, j1 - j0 + 1
    if tris is None or not len(tris):
        gx, gy = np.meshgrid(np.arange(i0, i1 + 1) * cell, np.arange(j0, j1 + 1) * cell)
        la, lo, _ = frame.enu_to_geodetic(gx.ravel(), gy.ravel(), 0.0)
        h = np.asarray(elev(la, lo), np.float64)
        u = np.asarray(frame.geodetic_to_enu(la, lo, h)[2], np.float64).reshape(gx.shape)
        if q:
            u = np.rint(u / q) * q
        return np.ascontiguousarray(u), i0, j0
    pt = xy[np.searchsorted(np.unique(tris), tris)]     # (m, 3, 2) the triangles' corners
    lo_i = np.clip(np.floor(pt[..., 0].min(1) / cell).astype(np.int64) - 2 - i0, 0, nx - 1)
    hi_i = np.clip(np.ceil(pt[..., 0].max(1) / cell).astype(np.int64) + 2 - i0, 0, nx - 1)
    lo_j = np.clip(np.floor(pt[..., 1].min(1) / cell).astype(np.int64) - 2 - j0, 0, nx - 1)
    hi_j = np.clip(np.ceil(pt[..., 1].max(1) / cell).astype(np.int64) + 2 - j0, 0, ny - 1)
    w = hi_i - lo_i + 1
    cnt = w * (hi_j - lo_j + 1)
    if int(cnt.sum()) > 8 * nx * ny:                    # (big triangles over most of the box: all of it)
        return _height_grid(frame, elev, xy, q, cell)
    k = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    rw = np.repeat(w, cnt)
    nodes = np.unique((np.repeat(lo_j, cnt) + k // rw) * nx + np.repeat(lo_i, cnt) + k % rw)
    if len(nodes) > 0.6 * nx * ny:                      # (most of the box anyway)
        return _height_grid(frame, elev, xy, q, cell)
    ex, ey = (nodes % nx + i0) * cell, (nodes // nx + j0) * cell
    la, lo, _ = frame.enu_to_geodetic(ex.astype(np.float64), ey.astype(np.float64), 0.0)
    h = np.asarray(elev(la, lo), np.float64)
    u = np.asarray(frame.geodetic_to_enu(la, lo, h)[2], np.float64)
    grid = np.full(ny * nx, np.nan)
    grid[nodes] = np.rint(u / q) * q if q else u
    return np.ascontiguousarray(grid.reshape(ny, nx)), i0, j0


def drawn_ground(frame, drawn, xy, q=None, cell=GRID_M):
    """The drawn ground (n,) at the points xy (n, 2) over one _height_grid of drawn (lat, lon) -> metres: the block's
    squares, each cut from its south-west corner to its north-east one, a point on the grid's last line in the square
    before it - the ground follow_ground (earthfast.follow_tris) puts the road surfaces on. The sidewalks' curbs on
    the ground the road surfaces lie on (the user, 2026-10-21: sidewalks on the drawn ground with upstream's road
    surfaces): elev and the block differ by its height quantum q alone, more between its samples on hills. One drawn
    call."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0)
    # (_height_grid's lattice, drawn only at the corners of the squares the points are in: sidewalks cover a fraction
    # of a tile's bounds, and drawn (the DEM, grading, arch raise) is pointwise, so the same heights)
    i0 = int(np.floor(xy[:, 0].min() / cell)) - 1
    j0 = int(np.floor(xy[:, 1].min() / cell)) - 1
    nx = int(np.ceil(xy[:, 0].max() / cell)) + 1 - i0 + 1
    ny = int(np.ceil(xy[:, 1].max() / cell)) + 1 - j0 + 1
    gx, gy = xy[:, 0] / cell, xy[:, 1] / cell
    i, j = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
    i -= (i - i0 == nx - 1) & (gx == i)         # a point on the grid's last line belongs to the square before it
    j -= (j - j0 == ny - 1) & (gy == j)
    li, lj = i - i0, j - j0
    ok = (li >= 0) & (lj >= 0) & (li + 1 < nx) & (lj + 1 < ny)
    li, lj = np.clip(li, 0, nx - 2), np.clip(lj, 0, ny - 2)
    base = (lj * nx + li)[ok]
    nodes = np.unique(np.concatenate([base, base + 1, base + nx, base + nx + 1]))
    grid = np.full(ny * nx, np.nan)
    if len(nodes):
        ex, ny_ = (nodes % nx + i0) * cell, (nodes // nx + j0) * cell
        la, lo, _ = frame.enu_to_geodetic(ex.astype(np.float64), ny_.astype(np.float64), 0.0)
        h = np.asarray(drawn(la, lo), np.float64)
        u = np.asarray(frame.geodetic_to_enu(la, lo, h)[2], np.float64)
        grid[nodes] = np.rint(u / q) * q if q else u
    grid = grid.reshape(ny, nx)
    fx, fy = gx - i, gy - j
    a, b, c, d = grid[lj, li], grid[lj, li + 1], grid[lj + 1, li], grid[lj + 1, li + 1]
    z = np.where(fy > fx, a + fy * (c - a) + fx * (d - c), a + fx * (b - a) + fy * (d - b))
    return np.where(ok, z, np.nan)


FOLLOW_STEP_M = 0.45 * GRID_M  # a terrain cell whose corners are further apart holds a step (a cutting's wall, the lattice's
FOLLOW_MAX_UP = 0.1     # teeth): a draped surface goes at most this over its lowest corner there (the McGraw-Graben's
                        # edge lines climbed the teeth as white tents up to 1.3 m, 2026-10-22). A road would need a
                        # ~32 % grade along a cell's diagonal (GRID_M 1 m) to count as a step.


def road_tol(q):
    """The road's follow tolerance for the anchor's height quantum q: 2.5 quanta, FOLLOW_TOL_MIN .. FOLLOW_TOL (the user,
    2026-11-11: "they still float. i want to make them virtualy the same height of the road": a 2 cm tolerance let the
    paint hang up to 2 cm over a 4 mm-quantum ground; a coarse ground keeps 2 cm, its steps would cut every triangle)."""
    if not q:
        return FOLLOW_TOL
    return min(FOLLOW_TOL, max(FOLLOW_TOL_MIN, 2.5 * float(q)))


# The v2 overlays but the markings (SURFACE_V2: follow_ground's clear) halve a triangle the tolerance would cut, up to
# FOLLOW_REFINE times, before cutting what is left along the terrain (earthfast.follow_tris refine): the cut made ~20
# pieces of a 2 x 5 m overlay triangle on a crowned road or a bumpy verge (the edge blends 2.8-5.2x their triangles,
# the surface variation 2.3x), where a few halves keep the same tolerance and clearance. The markings (crisp, opaque:
# where a neighbour did not halve their shared side the two meet up to the tolerance apart) keep the cut.
FOLLOW_REFINE = 10


def follow_ground(P, UV, T, grid, i0, j0, tol=None, cell=GRID_M, step_m=None, clear=None, refine=0):
    """(points (m, 3), uvs, triangles, source triangle) of the triangles T over P (n, 2) on the drawn ground (grid:
    _height_grid), held down in the cells holding a step (FOLLOW_STEP_M, or step_m): earthfast.follow_tris. clear: a
    triangle left whole is raised (per input point) so that the ground stands at most this over it (None: not);
    refine (with clear): halve a triangle the tolerance would cut up to this many times first (FOLLOW_REFINE)."""
    import fast
    tol = FOLLOW_TOL if tol is None else tol
    P = np.ascontiguousarray(np.asarray(P, np.float64)[:, :2])
    UV = np.ascontiguousarray(UV, np.float64)
    T = np.ascontiguousarray(T, np.int64)
    step = FOLLOW_STEP_M if step_m is None else float(step_m)
    if clear is None:
        fast.require(52, "follow_tris")
        a, b, c, d = fast._ef.follow_tris(P, UV, T, float(cell), np.ascontiguousarray(grid, np.float64), int(i0),
                                          int(j0), float(tol), step, FOLLOW_MAX_UP)
    elif not refine:
        fast.require(499, "follow_tris clear")
        a, b, c, d = fast._ef.follow_tris(P, UV, T, float(cell), np.ascontiguousarray(grid, np.float64), int(i0),
                                          int(j0), float(tol), step, FOLLOW_MAX_UP, float(clear))
    else:
        fast.require(511, "follow_tris refine")
        a, b, c, d = fast._ef.follow_tris(P, UV, T, float(cell), np.ascontiguousarray(grid, np.float64), int(i0),
                                          int(j0), float(tol), step, FOLLOW_MAX_UP, float(clear), int(refine))
    return np.asarray(a), np.asarray(b), np.asarray(c), np.asarray(d)


def _src_plane_z(xy, s_idx, P, T_sub, tl_sub):
    """Interpolate each point's road-ribbon base height from its source triangle P[T_sub[s_idx]] - tl_sub[s_idx]."""
    t = T_sub[s_idx]
    a = P[t[:, 0]]
    b = P[t[:, 1]]
    c = P[t[:, 2]]
    tl = tl_sub[s_idx]
    az, bz, cz = a[:, 2] - tl, b[:, 2] - tl, c[:, 2] - tl
    v0x, v0y = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    v1x, v1y = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    v2x, v2y = xy[:, 0] - a[:, 0], xy[:, 1] - a[:, 1]
    den = v0x * v1y - v1x * v0y
    ok = np.abs(den) > 1e-8
    s_den = np.where(ok, den, 1.0)
    u = np.clip((v2x * v1y - v1x * v2y) / s_den, -0.25, 1.25)
    v = np.clip((v0x * v2y - v2x * v0y) / s_den, -0.25, 1.25)
    z_int = az + u * (bz - az) + v * (cz - az)
    z_avg = (az + bz + cz) / 3.0
    return np.where(ok, z_int, z_avg)


def _hold_upper_steps(fP, fT, src, P, T_sub, tl_sub, grid, i0, j0, cell=GRID_M):
    """Where a lattice cell holds a step (FOLLOW_STEP_M) because the ground drops off a retaining wall or abutment
    below an upper road, or slopes along a banked highway, keep draped points on their roadbed instead of cell bottom."""
    if not len(fP) or not len(fT):
        return
    ny, nx = grid.shape
    if nx < 2 or ny < 2:
        return
    tri_z0 = P[T_sub, 2].min(axis=1) - tl_sub
    ctr = fP[fT, :2].mean(axis=1)
    ti = np.clip(np.floor(ctr[:, 0] / cell).astype(np.int64) - i0, 0, nx - 2)
    tj = np.clip(np.floor(ctr[:, 1] / cell).astype(np.int64) - j0, 0, ny - 2)
    ta, tb, tc, td = grid[tj, ti], grid[tj, ti + 1], grid[tj + 1, ti], grid[tj + 1, ti + 1]
    t_min = np.minimum(np.minimum(ta, tb), np.minimum(tc, td))
    t_max = np.maximum(np.maximum(ta, tb), np.maximum(tc, td))
    z0_src = tri_z0[src]
    z_rib_ctr = _src_plane_z(ctr, src, P, T_sub, tl_sub)
    fx_c = np.clip(ctr[:, 0] / cell - i0 - ti, 0.0, 1.0)
    fy_c = np.clip(ctr[:, 1] / cell - j0 - tj, 0.0, 1.0)
    z_lat_ctr = np.where(fy_c > fx_c, ta + fy_c * (tc - ta) + fx_c * (td - tc),
                         ta + fx_c * (tb - ta) + fy_c * (td - tb))
    has_step = np.isfinite(t_min) & np.isfinite(t_max) & ((t_max - t_min) > FOLLOW_STEP_M)
    if not has_step.any():
        return
    z_up_src = np.where(np.isfinite(z_rib_ctr) & np.isfinite(z_lat_ctr),
                        np.maximum(z0_src, np.minimum(z_rib_ctr, z_lat_ctr)), z0_src)
    upper_shelf = has_step & np.isfinite(z_up_src) & (z_up_src > t_min + FOLLOW_STEP_M)
    banked_road = has_step & ~upper_shelf & np.isfinite(z_rib_ctr) & np.isfinite(z_lat_ctr) & (
        ((t_max - t_min) <= max(1.25, 2.5 * FOLLOW_STEP_M)) & (z_lat_ctr <= z_rib_ctr + 0.25)
    )
    step_tri = upper_shelf | banked_road
    if not step_tri.any():
        return
    v_floor = np.full(len(fP), -np.inf)
    v_ceil = np.full(len(fP), np.inf)
    v_rib_cap = np.full(len(fP), -np.inf)
    if upper_shelf.any():
        t_floor = np.minimum(t_max[upper_shelf], z_up_src[upper_shelf]) - FOLLOW_MAX_UP
        t_ceil = t_max[upper_shelf]
        u_verts = fT[upper_shelf]
        np.maximum.at(v_floor, u_verts, t_floor[:, None])
        np.minimum.at(v_ceil, u_verts, t_ceil[:, None])
    if banked_road.any():
        b_tris = fT[banked_road]
        b_src = src[banked_road]
        for kk in range(3):
            vk = b_tris[:, kk]
            zk = _src_plane_z(fP[vk, :2], b_src, P, T_sub, tl_sub)
            np.maximum.at(v_rib_cap, vk, zk + 0.25)
    hit = np.flatnonzero(np.isfinite(v_floor) | np.isfinite(v_rib_cap))
    gx, gy = fP[hit, 0] / cell, fP[hit, 1] / cell
    vi, vj = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
    vi -= (vi - i0 == nx - 1) & (gx == vi)
    vj -= (vj - j0 == ny - 1) & (gy == vj)
    li = np.clip(vi - i0, 0, nx - 2)
    lj = np.clip(vj - j0, 0, ny - 2)
    au, bu, cu, du = grid[lj, li], grid[lj, li + 1], grid[lj + 1, li], grid[lj + 1, li + 1]
    fx, fy = gx - vi, gy - vj
    z_tri = np.where(fy > fx, au + fy * (cu - au) + fx * (du - cu), au + fx * (bu - au) + fy * (du - bu))
    z_bil = (1.0 - fy) * ((1.0 - fx) * au + fx * bu) + fy * ((1.0 - fx) * cu + fx * du)
    z_lat = np.where(np.isfinite(z_tri), np.where(np.isfinite(z_bil), np.maximum(z_tri, z_bil), z_tri), fP[hit, 2])
    up_mask = np.isfinite(v_floor[hit])
    if up_mask.any():
        uh = hit[up_mask]
        fP[uh, 2] = np.minimum(v_ceil[uh], np.maximum(z_lat[up_mask], v_floor[uh]))
    bk_mask = ~up_mask & np.isfinite(v_rib_cap[hit])
    if bk_mask.any():
        bh = hit[bk_mask]
        z_bk = np.minimum(z_lat[bk_mask], v_rib_cap[bh])
        fP[bh, 2] = np.maximum(fP[bh, 2], z_bk)


BURIED_STEP_M = 0.50  # m: draped sub-triangles deeper under 1 m / 2 m terrain are behind an overhanging step wall
CLIP_STEP_MIN_M = 1.25  # m: minimum lattice cell drop before buried-step sub-triangle clipping activates


def _terrain_step_env(xy, grid, i0, j0, cell=GRID_M):
    """Upper envelope of 1 m (and steep >0.90 m 2 m cliff) terrain block interpolations at xy (n, 2)."""
    ny, nx = grid.shape
    gx, gy = xy[:, 0] / cell - i0, xy[:, 1] / cell - j0
    li = np.clip(np.floor(gx).astype(np.int64), 0, nx - 2)
    lj = np.clip(np.floor(gy).astype(np.int64), 0, ny - 2)
    fx, fy = np.clip(gx - li, 0.0, 1.0), np.clip(gy - lj, 0.0, 1.0)
    a1, b1, c1, d1 = grid[lj, li], grid[lj, li + 1], grid[lj + 1, li], grid[lj + 1, li + 1]
    z_env = np.where(fy > fx, a1 + fy * (c1 - a1) + fx * (d1 - c1), a1 + fx * (b1 - a1) + fy * (d1 - b1))
    if cell < 1.5 and nx >= 3 and ny >= 3:
        for px0 in (0, 1):
            i2 = np.clip(((li - px0) // 2) * 2 + px0, 0, nx - 3)
            tx2 = np.clip((gx - i2) * 0.5, 0.0, 1.0)
            for py0 in (0, 1):
                j2 = np.clip(((lj - py0) // 2) * 2 + py0, 0, ny - 3)
                ty2 = np.clip((gy - j2) * 0.5, 0.0, 1.0)
                z00 = np.where(np.isfinite(grid[j2, i2]), grid[j2, i2], z_env)
                z10 = np.where(np.isfinite(grid[j2, i2 + 2]), grid[j2, i2 + 2], z_env)
                z01 = np.where(np.isfinite(grid[j2 + 2, i2]), grid[j2 + 2, i2], z_env)
                z11 = np.where(np.isfinite(grid[j2 + 2, i2 + 2]), grid[j2 + 2, i2 + 2], z_env)
                z2_lo = np.minimum(np.minimum(z00, z10), np.minimum(z01, z11))
                z2_hi = np.maximum(np.maximum(z00, z10), np.maximum(z01, z11))
                z2 = (1.0 - ty2) * ((1.0 - tx2) * z00 + tx2 * z10) + ty2 * ((1.0 - tx2) * z01 + tx2 * z11)
                steep2 = np.isfinite(z2) & ((z2_hi - z2_lo) > 0.90)
                z_env = np.where(steep2, np.maximum(z_env, z2), z_env)
    return z_env


def _bisect_step_edge(fP, fUV, u_pos, u_neg, grid, i0, j0, cell=GRID_M, lim=BURIED_STEP_M):
    """Interpolate vertices along edges u_pos -> u_neg right on the unburied side of the -lim contour."""
    p0, p1 = fP[u_pos], fP[u_neg]
    uv0, uv1 = fUV[u_pos], fUV[u_neg]
    t_lo = np.zeros(len(u_pos), dtype=np.float64)
    t_hi = np.ones(len(u_pos), dtype=np.float64)
    for _ in range(5):
        tm = 0.5 * (t_lo + t_hi)
        pm = p0 + tm[:, None] * (p1 - p0)
        zm = _terrain_step_env(pm[:, :2], grid, i0, j0, cell)
        ok = ~np.isfinite(zm) | ((pm[:, 2] - zm) >= -lim)
        t_lo = np.where(ok, tm, t_lo)
        t_hi = np.where(ok, t_hi, tm)
    return p0 + t_lo[:, None] * (p1 - p0), uv0 + t_lo[:, None] * (uv1 - uv0)


def _grid_local_lat_z(xy, grid, i0, j0, fallback_z, cell=GRID_M):
    """Exact local 1 m cell surface (max of 1 m triangle and 1 m bilinear, without 2 m step-envelope inflation)."""
    if not len(xy):
        return np.asarray(fallback_z, np.float64).copy()
    ny, nx = grid.shape
    if nx < 2 or ny < 2:
        return np.asarray(fallback_z, np.float64).copy()
    gx, gy = xy[:, 0] / cell, xy[:, 1] / cell
    vi, vj = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
    vi -= (vi - i0 == nx - 1) & (gx == vi)
    vj -= (vj - j0 == ny - 1) & (gy == vj)
    li = np.clip(vi - i0, 0, nx - 2)
    lj = np.clip(vj - j0, 0, ny - 2)
    au, bu, cu, du = grid[lj, li], grid[lj, li + 1], grid[lj + 1, li], grid[lj + 1, li + 1]
    fx, fy = np.clip(gx - vi, 0.0, 1.0), np.clip(gy - vj, 0.0, 1.0)
    z_tri = np.where(fy > fx, au + fy * (cu - au) + fx * (du - cu), au + fx * (bu - au) + fy * (du - bu))
    z_bil = (1.0 - fy) * ((1.0 - fx) * au + fx * bu) + fy * ((1.0 - fx) * cu + fx * du)
    return np.where(np.isfinite(z_tri), np.where(np.isfinite(z_bil), np.maximum(z_tri, z_bil), z_tri), fallback_z)


def _grid_surface_floor(xy, grid, i0, j0, fallback_z, cell=GRID_M):
    """Exact non-burial terrain floor at xy (n, 2): max of 1 m triangle, 1 m bilinear, and 2 m step envelope."""
    z_lat = _grid_local_lat_z(xy, grid, i0, j0, fallback_z, cell=cell)
    if not len(xy) or grid.shape[0] < 2 or grid.shape[1] < 2:
        return z_lat
    z_env = _terrain_step_env(xy, grid, i0, j0, cell)
    return np.where(np.isfinite(z_env), np.maximum(z_lat, z_env), z_lat)


def _phase_step_floor(xy, grid, i0, j0, fallback_z, cell=GRID_M):
    """Non-burial terrain floor including +-0.5 cell phase-shifted 2 m steep (>0.90 m) step envelopes."""
    z_fl = _grid_surface_floor(xy, grid, i0, j0, fallback_z, cell=cell)
    if not len(xy) or cell >= 1.5 or grid.shape[0] < 3 or grid.shape[1] < 3:
        return z_fl
    half_c = 0.5 * float(cell)
    for dx in (-half_c, 0.0, half_c):
        for dy in (-half_c, 0.0, half_c):
            if dx == 0.0 and dy == 0.0:
                continue
            z_s = _terrain_step_env(np.c_[xy[:, 0] + dx, xy[:, 1] + dy], grid, i0, j0, cell)
            z_fl = np.where(np.isfinite(z_s), np.maximum(z_fl, z_s), z_fl)
    return z_fl


def _grid_bilinear(xy, grid, i0, j0, cell=GRID_M):
    """Exact bilinear elevation lookup from the local terrain grid, returning NaN where outside or non-finite."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    out = np.full(len(xy), np.nan, np.float64)
    if not len(xy):
        return out
    ny, nx = grid.shape
    if nx < 2 or ny < 2:
        return out
    fx = xy[:, 0] / float(cell) - float(i0)
    fy = xy[:, 1] / float(cell) - float(j0)
    ok = (fx >= 0.0) & (fx <= float(nx - 1)) & (fy >= 0.0) & (fy <= float(ny - 1))
    if not ok.any():
        return out
    fx_o = fx[ok]
    fy_o = fy[ok]
    ix = np.minimum(np.floor(fx_o).astype(np.int64), nx - 2)
    iy = np.minimum(np.floor(fy_o).astype(np.int64), ny - 2)
    tx = fx_o - ix
    ty = fy_o - iy
    z00 = grid[iy, ix]
    z10 = grid[iy, ix + 1]
    z01 = grid[iy + 1, ix]
    z11 = grid[iy + 1, ix + 1]
    fin = np.isfinite(z00) & np.isfinite(z10) & np.isfinite(z01) & np.isfinite(z11)
    if fin.any():
        val = (
            z00[fin] * (1.0 - tx[fin]) * (1.0 - ty[fin])
            + z10[fin] * tx[fin] * (1.0 - ty[fin])
            + z01[fin] * (1.0 - tx[fin]) * ty[fin]
            + z11[fin] * tx[fin] * ty[fin]
        )
        idx_ok = np.flatnonzero(ok)
        out[idx_ok[fin]] = val
    return out


def _trim_buried_fixed_tris(P, UV, T_fx, M_fx, RI_fx, grid, i0, j0, cell=GRID_M, bury_lim=0.52, abut_pts=None, protect_mis=(), abut_z=None):
    """Clip non-tunnel fixed road/deck-skin triangles buried deeper than -bury_lim under opaque graded terrain."""
    if not len(P) or not len(T_fx):
        return P, UV, T_fx, M_fx, RI_fx
    ny, nx = grid.shape
    if nx < 2 or ny < 2:
        return P, UV, T_fx, M_fx, RI_fx
    tv = P[T_fx]
    x0 = np.clip(np.floor(tv[:, :, 0].min(axis=1) / cell).astype(np.int64) - i0 - 1, 0, nx - 1)
    x1 = np.clip(np.floor(tv[:, :, 0].max(axis=1) / cell).astype(np.int64) - i0 + 2, 1, nx)
    y0 = np.clip(np.floor(tv[:, :, 1].min(axis=1) / cell).astype(np.int64) - j0 - 1, 0, ny - 1)
    y1 = np.clip(np.floor(tv[:, :, 1].max(axis=1) / cell).astype(np.int64) - j0 + 2, 1, ny)
    z_min_t = tv[:, :, 2].min(axis=1)
    hit = np.zeros(len(T_fx), dtype=bool)
    has_ab = abut_pts is not None and len(abut_pts) > 0 and len(protect_mis) > 0
    ab_z = (
        np.asarray(abut_z, np.float64).reshape(-1)
        if (has_ab and abut_z is not None and len(abut_z) == len(abut_pts))
        else None
    )
    prot_set = set(int(m) for m in protect_mis)
    deep_bury_lim = float(bury_lim)
    z_loc_p = _grid_local_lat_z(P[:, :2], grid, i0, j0, P[:, 2], cell=cell) if has_ab else None
    z_loc_c = (
        _grid_local_lat_z(tv.mean(axis=1)[:, :2], grid, i0, j0, tv[:, :, 2].mean(axis=1), cell=cell)
        if has_ab else None
    )
    if has_ab:
        e01_0 = ((tv[:, 0, :2] - tv[:, 1, :2]) ** 2).sum(axis=1)
        e12_0 = ((tv[:, 1, :2] - tv[:, 2, :2]) ** 2).sum(axis=1)
        e20_0 = ((tv[:, 2, :2] - tv[:, 0, :2]) ** 2).sum(axis=1)
        max_e2_0 = np.maximum(e01_0, np.maximum(e12_0, e20_0))
    else:
        max_e2_0 = None
    for ti in range(len(T_fx)):
        sub_g = grid[y0[ti]:y1[ti], x0[ti]:x1[ti]]
        fin = np.isfinite(sub_g)
        if not fin.any():
            continue
        dz_min = float(z_min_t[ti]) - float(sub_g[fin].max())
        if dz_min >= -bury_lim:
            continue
        if has_ab and int(M_fx[ti]) in prot_set:
            # Never skip large triangles before subdivision when their footprint crosses deep burial (> deep_bury_lim).
            need_sub = dz_min < -deep_bury_lim and float(max_e2_0[ti]) > 4.0
            if not need_sub:
                # Never shield fixed deck skins that are genuinely buried beneath exact local graded ground.
                v_buried = float(np.min(P[T_fx[ti], 2] - z_loc_p[T_fx[ti]])) < -deep_bury_lim
                c_buried = float(tv[ti, :, 2].mean() - z_loc_c[ti]) < -deep_bury_lim
                if not (v_buried or c_buried):
                    d_ab_m = dnp.hypot(
                        tv[ti, :, 0][:, None] - abut_pts[:, 0][None, :],
                        tv[ti, :, 1][:, None] - abut_pts[:, 1][None, :],
                    )
                    if ab_z is not None:
                        near_ab = (d_ab_m <= 6.5) & (np.abs(tv[ti, :, 2][:, None] - ab_z[None, :]) <= 2.0)
                        if near_ab.any():
                            continue
                    elif float(d_ab_m.min()) <= 6.5:
                        continue
        hit[ti] = True
    if not hit.any():
        return P, UV, T_fx, M_fx, RI_fx
    src = np.arange(len(T_fx), dtype=np.int64)
    safe_T, safe_src = [T_fx[~hit]], [src[~hit]]
    cand_T, cand_src = T_fx[hit], src[hit]
    fP, fUV = P, UV
    for _ in range(7):
        if not len(cand_T):
            break
        d01 = fP[cand_T[:, 0], :2] - fP[cand_T[:, 1], :2]
        d12 = fP[cand_T[:, 1], :2] - fP[cand_T[:, 2], :2]
        d20 = fP[cand_T[:, 2], :2] - fP[cand_T[:, 0], :2]
        e01 = (d01 * d01).sum(axis=1)
        e12 = (d12 * d12).sum(axis=1)
        e20 = (d20 * d20).sum(axis=1)
        need = np.maximum(e01, np.maximum(e12, e20)) > 4.0
        if not need.any():
            break
        sub, s_need = cand_T[need], cand_src[need]
        which = np.argmax(np.c_[e01[need], e12[need], e20[need]], axis=1)
        rr = np.arange(len(sub))
        a = sub[rr, which]
        b = sub[rr, (which + 1) % 3]
        c = sub[rr, (which + 2) % 3]
        m_idx = len(fP) + rr
        fP = np.vstack([fP, 0.5 * (fP[a] + fP[b])])
        fUV = np.vstack([fUV, 0.5 * (fUV[a] + fUV[b])])
        cand_T = np.vstack([cand_T[~need], np.c_[a, m_idx, c], np.c_[m_idx, b, c]])
        cand_src = np.concatenate([cand_src[~need], s_need, s_need])
    if len(cand_T):
        v_env = _terrain_step_env(fP[:, :2], grid, i0, j0, cell)
        v_ok = ~np.isfinite(v_env) | ((fP[:, 2] - v_env) >= -bury_lim)
        tok = v_ok[cand_T]
        if has_ab:
            is_prot_c = np.array([int(M_fx[s_i]) in prot_set for s_i in cand_src.tolist()], dtype=bool)
            if is_prot_c.any():
                tv_c = fP[cand_T, :2]
                d_ab_all = dnp.hypot(
                    tv_c[:, :, 0][:, :, None] - abut_pts[:, 0][None, None, :],
                    tv_c[:, :, 1][:, :, None] - abut_pts[:, 1][None, None, :],
                )
                if ab_z is not None:
                    tz_c = fP[cand_T, 2]
                    near_ab_v = ((d_ab_all <= 6.5) & (np.abs(tz_c[:, :, None] - ab_z[None, None, :]) <= 2.0)).any(axis=2)
                else:
                    near_ab_v = d_ab_all.min(axis=2) <= 6.5
                z_loc_fp = _grid_local_lat_z(fP[:, :2], grid, i0, j0, fP[:, 2], cell=cell)
                not_deep_v = (fP[:, 2] - z_loc_fp)[cand_T] >= -deep_bury_lim
                tok = np.where(is_prot_c[:, None] & near_ab_v & not_deep_v, True, tok)
        npos = tok.sum(axis=1)
        m3 = npos == 3
        clipped_srcs = set(int(v) for v in cand_src[~m3].tolist())
        t3_keep = None
        s3_keep = None
        if m3.any():
            t3, s3 = cand_T[m3], cand_src[m3]
            ctr3 = fP[t3].mean(axis=1)
            c_env3 = _terrain_step_env(ctr3[:, :2], grid, i0, j0, cell)
            ok3 = ~np.isfinite(c_env3) | ((ctr3[:, 2] - c_env3) >= -bury_lim)
            if has_ab:
                d_c3_all = dnp.hypot(
                    ctr3[:, 0][:, None] - abut_pts[:, 0][None, :],
                    ctr3[:, 1][:, None] - abut_pts[:, 1][None, :],
                )
                if ab_z is not None:
                    near_ab_c3 = ((d_c3_all <= 6.5) & (np.abs(ctr3[:, 2][:, None] - ab_z[None, :]) <= 2.0)).any(axis=1)
                else:
                    near_ab_c3 = d_c3_all.min(axis=1) <= 6.5
                is_prot_3 = np.array([int(M_fx[s_i]) in prot_set for s_i in s3.tolist()], dtype=bool)
                z_loc_3 = _grid_local_lat_z(ctr3[:, :2], grid, i0, j0, ctr3[:, 2], cell=cell)
                m01_3 = 0.5 * (fP[t3[:, 0]] + fP[t3[:, 1]])
                m12_3 = 0.5 * (fP[t3[:, 1]] + fP[t3[:, 2]])
                m20_3 = 0.5 * (fP[t3[:, 2]] + fP[t3[:, 0]])
                loc_m01 = _grid_local_lat_z(m01_3[:, :2], grid, i0, j0, m01_3[:, 2], cell=cell)
                loc_m12 = _grid_local_lat_z(m12_3[:, :2], grid, i0, j0, m12_3[:, 2], cell=cell)
                loc_m20 = _grid_local_lat_z(m20_3[:, :2], grid, i0, j0, m20_3[:, 2], cell=cell)
                m_ok3 = (
                    ((m01_3[:, 2] - loc_m01) >= -deep_bury_lim)
                    & ((m12_3[:, 2] - loc_m12) >= -deep_bury_lim)
                    & ((m20_3[:, 2] - loc_m20) >= -deep_bury_lim)
                )
                ok3 = np.where(is_prot_3 & near_ab_c3 & ((ctr3[:, 2] - z_loc_3) >= -deep_bury_lim) & m_ok3, True, ok3)
            if (~ok3).any():
                clipped_srcs.update(int(v) for v in s3[~ok3].tolist())
            t3_keep, s3_keep = t3[ok3], s3[ok3]
        if not clipped_srcs:
            return P, UV, T_fx, M_fx, RI_fx
        unclipped_hit = hit & np.array([int(i) not in clipped_srcs for i in range(len(T_fx))], dtype=bool)
        if unclipped_hit.any():
            safe_T.append(T_fx[unclipped_hit])
            safe_src.append(src[unclipped_hit])
        if t3_keep is not None and len(t3_keep):
            in_cl = np.array([int(v) in clipped_srcs for v in s3_keep.tolist()], dtype=bool)
            if in_cl.any():
                safe_T.append(t3_keep[in_cl])
                safe_src.append(s3_keep[in_cl])
        m1 = npos == 1
        if m1.any():
            t1, s1 = cand_T[m1], cand_src[m1]
            sh1 = np.argmax(tok[m1], axis=1)
            r1 = np.arange(len(t1))
            p0 = t1[r1, sh1]
            n1 = t1[r1, (sh1 + 1) % 3]
            n2 = t1[r1, (sh1 + 2) % 3]
            pe1, uve1 = _bisect_step_edge(fP, fUV, p0, n1, grid, i0, j0, cell, lim=bury_lim)
            pe2, uve2 = _bisect_step_edge(fP, fUV, p0, n2, grid, i0, j0, cell, lim=bury_lim)
            ie1 = len(fP) + r1
            ie2 = len(fP) + len(t1) + r1
            fP = np.vstack([fP, pe1, pe2])
            fUV = np.vstack([fUV, uve1, uve2])
            nt1 = np.c_[p0, ie1, ie2]
            ar1 = dnp.norm(np.cross(fP[nt1[:, 1]] - fP[nt1[:, 0]], fP[nt1[:, 2]] - fP[nt1[:, 0]]), axis=1)
            c1 = fP[nt1].mean(axis=1)
            z_loc1 = _grid_local_lat_z(c1[:, :2], grid, i0, j0, c1[:, 2], cell=cell)
            v1 = (ar1 > 1e-5) & ((c1[:, 2] - z_loc1) >= -deep_bury_lim)
            safe_T.append(nt1[v1])
            safe_src.append(s1[v1])
        m2 = npos == 2
        if m2.any():
            t2, s2 = cand_T[m2], cand_src[m2]
            neg_pos = np.argmin(tok[m2], axis=1)
            sh2 = (neg_pos + 1) % 3
            r2 = np.arange(len(t2))
            p0 = t2[r2, sh2]
            p1 = t2[r2, (sh2 + 1) % 3]
            n2 = t2[r2, (sh2 + 2) % 3]
            pe1, uve1 = _bisect_step_edge(fP, fUV, p1, n2, grid, i0, j0, cell, lim=bury_lim)
            pe0, uve0 = _bisect_step_edge(fP, fUV, p0, n2, grid, i0, j0, cell, lim=bury_lim)
            ie1 = len(fP) + r2
            ie0 = len(fP) + len(t2) + r2
            fP = np.vstack([fP, pe1, pe0])
            fUV = np.vstack([fUV, uve1, uve0])
            nt2 = np.vstack([np.c_[p0, p1, ie1], np.c_[p0, ie1, ie0]])
            ns2 = np.concatenate([s2, s2])
            ar2 = dnp.norm(np.cross(fP[nt2[:, 1]] - fP[nt2[:, 0]], fP[nt2[:, 2]] - fP[nt2[:, 0]]), axis=1)
            c2 = fP[nt2].mean(axis=1)
            z_loc2 = _grid_local_lat_z(c2[:, :2], grid, i0, j0, c2[:, 2], cell=cell)
            v2 = (ar2 > 1e-5) & ((c2[:, 2] - z_loc2) >= -deep_bury_lim)
            safe_T.append(nt2[v2])
            safe_src.append(ns2[v2])
    out_T = np.vstack([t for t in safe_T if len(t)]) if any(len(t) for t in safe_T) else np.empty((0, 3), np.int64)
    out_src = np.concatenate([s for s in safe_src if len(s)]) if any(len(s) for s in safe_src) else np.empty(0, np.int64)
    return fP, fUV, out_T, M_fx[out_src], RI_fx[out_src]


def _abut_collar_z(xy, z_cur, open_abuts):
    """Preview upward abutment ramp height within 3.5 m of open_abuts so _trim_buried_step_tris keeps approach collars."""
    z_eff = z_cur.copy()
    if not len(xy) or not open_abuts:
        return z_eff
    for pa, ua, za, wa in open_abuts:
        dx = xy[:, 0] - float(pa[0])
        dy = xy[:, 1] - float(pa[1])
        s_out = dx * float(ua[0]) + dy * float(ua[1])
        lat_d = np.abs(-dx * float(ua[1]) + dy * float(ua[0]))
        dz = float(za) - z_cur
        ok = (s_out >= -1.5) & (s_out <= 3.5) & (lat_d <= 0.5 * float(wa) + 2.5) & (dz > 0.0) & (dz <= 1.45)
        if ok.any():
            t0 = np.clip(1.0 - np.maximum(s_out[ok], 0.0) / 12.0, 0.0, 1.0)
            z_eff[ok] = np.maximum(z_eff[ok], z_cur[ok] + dz[ok] * t0 * t0 * (3.0 - 2.0 * t0))
    return z_eff


def _abut_embt_wing_mask(xy, z_cur, v_env_raw, open_abuts, grid, i0, j0, cell=GRID_M, return_cmin=False):
    """Identify vertices resting cleanly on a convex embankment slope beside an open abutment."""
    if not len(xy) or not open_abuts:
        z0 = np.zeros(len(xy), dtype=bool)
        return (z0, np.full(len(xy), np.nan, dtype=np.float64)) if return_cmin else z0
    in_wing = np.zeros(len(xy), dtype=bool)
    for pa, ua, za, wa in open_abuts:
        dx = xy[:, 0] - float(pa[0])
        dy = xy[:, 1] - float(pa[1])
        s_out = dx * float(ua[0]) + dy * float(ua[1])
        lat_d = np.abs(-dx * float(ua[1]) + dy * float(ua[0]))
        ok_env = ~np.isfinite(v_env_raw) | (v_env_raw <= float(za) + 0.45)
        in_wing |= (
            ok_env
            & (s_out >= -0.6)
            & (s_out <= 9.0)
            & (lat_d <= 0.5 * float(wa) + 1.5)
            & (z_cur <= float(za) + 0.35)
            & (z_cur >= float(za) - 3.6)
        )
    if not in_wing.any():
        return (in_wing, np.full(len(xy), np.nan, dtype=np.float64)) if return_cmin else in_wing
    ny, nx = grid.shape
    gx, gy = xy[:, 0] / cell - i0, xy[:, 1] / cell - j0
    li = np.clip(np.floor(gx).astype(np.int64), 0, nx - 2)
    lj = np.clip(np.floor(gy).astype(np.int64), 0, ny - 2)
    z_cmin = np.minimum(
        np.minimum(grid[lj, li], grid[lj, li + 1]),
        np.minimum(grid[lj + 1, li], grid[lj + 1, li + 1]),
    )
    z_loc = _grid_local_lat_z(xy, grid, i0, j0, np.full(len(xy), np.nan, dtype=np.float64), cell=cell)
    ok_loc = ~np.isfinite(z_loc) | ((z_loc - z_cur) <= 0.48)
    ok = in_wing & ok_loc & np.isfinite(z_cmin) & (z_cur >= z_cmin - BURIED_STEP_M)
    return (ok, z_cmin) if return_cmin else ok


def _abut_collar_env(xy, z_cur, v_env, open_abuts, grid, i0, j0, cell=GRID_M):
    """Use local 1 m terrain (not 2 m neighbor step envelope) inside flush open-abutment roadway collars
    and along embankment-side abutment apron slopes where the road stays above local cell minimum."""
    if not len(xy) or not open_abuts:
        return v_env
    in_col = np.zeros(len(xy), dtype=bool)
    for pa, ua, za, wa in open_abuts:
        dx = xy[:, 0] - float(pa[0])
        dy = xy[:, 1] - float(pa[1])
        s_out = dx * float(ua[0]) + dy * float(ua[1])
        lat_d = np.abs(-dx * float(ua[1]) + dy * float(ua[0]))
        in_col |= (s_out >= -0.6) & (s_out <= 2.6) & (lat_d <= 0.5 * float(wa) + 1.2) & (np.abs(z_cur - float(za)) <= 0.55)
    use_min, z_cmin = _abut_embt_wing_mask(xy, z_cur, v_env, open_abuts, grid, i0, j0, cell, return_cmin=True)
    if not (in_col.any() or use_min.any()):
        return v_env
    z_loc = _grid_local_lat_z(xy, grid, i0, j0, np.full(len(xy), np.nan, dtype=np.float64), cell=cell)
    env_out = np.where(in_col & np.isfinite(z_loc), z_loc, v_env)
    return np.where(use_min, z_cmin, env_out)


def _trim_buried_step_tris(fP, fUV, fT, src, grid, i0, j0, cell=GRID_M, open_abuts=()):
    """Clip or drop draped sub-triangles clamped behind an overhanging terrain step or embankment (> BURIED_STEP_M
    below the 1 m or 2 m terrain block envelope) while keeping the unburied adjacent lane intact."""
    if not len(fP) or not len(fT):
        return fP, fUV, fT, src
    ny, nx = grid.shape
    if nx < 2 or ny < 2:
        return fP, fUV, fT, src
    ga, gb, gc, gd = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    c_min = np.minimum(np.minimum(ga, gb), np.minimum(gc, gd))
    c_max = np.maximum(np.maximum(ga, gb), np.maximum(gc, gd))
    step_cells = np.isfinite(c_min) & np.isfinite(c_max) & ((c_max - c_min) > max(CLIP_STEP_MIN_M, FOLLOW_STEP_M))
    if not step_cells.any():
        return fP, fUV, fT, src
    near = np.zeros((ny, nx), dtype=np.int32)
    for dj in range(-2, 3):
        j_src0, j_src1 = max(0, -dj), min(ny - 1, ny - 1 - dj)
        for di in range(-2, 3):
            i_src0, i_src1 = max(0, -di), min(nx - 1, nx - 1 - di)
            if j_src1 > j_src0 and i_src1 > i_src0:
                near[j_src0 + dj:j_src1 + dj, i_src0 + di:i_src1 + di] |= step_cells[j_src0:j_src1, i_src0:i_src1]
    sat = np.zeros((ny + 1, nx + 1), dtype=np.int32)
    sat[1:, 1:] = np.cumsum(np.cumsum(near > 0, axis=0), axis=1)

    def _touches_near(tris):
        pts = fP[tris, :2]
        x0 = np.clip(np.floor(pts[:, :, 0].min(axis=1) / cell).astype(np.int64) - i0, 0, nx - 1)
        x1 = np.clip(np.floor(pts[:, :, 0].max(axis=1) / cell).astype(np.int64) - i0 + 1, 1, nx)
        y0 = np.clip(np.floor(pts[:, :, 1].min(axis=1) / cell).astype(np.int64) - j0, 0, ny - 1)
        y1 = np.clip(np.floor(pts[:, :, 1].max(axis=1) / cell).astype(np.int64) - j0 + 1, 1, ny)
        return (sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]) > 0

    hit = _touches_near(fT)
    if not hit.any():
        return fP, fUV, fT, src
    safe_T, safe_src = [fT[~hit]], [src[~hit]]
    cand_T, cand_src = fT[hit], src[hit]
    if open_abuts and len(cand_T):
        v_raw0 = _terrain_step_env(fP[:, :2], grid, i0, j0, cell)
        v_w0 = _abut_embt_wing_mask(fP[:, :2], fP[:, 2], v_raw0, open_abuts, grid, i0, j0, cell)
        embt_keep = np.all(v_w0[cand_T], axis=1)
        if embt_keep.any():
            safe_T.append(cand_T[embt_keep])
            safe_src.append(cand_src[embt_keep])
            cand_T, cand_src = cand_T[~embt_keep], cand_src[~embt_keep]
    for _ in range(6):
        if not len(cand_T):
            break
        in_near = _touches_near(cand_T)
        if (~in_near).any():
            safe_T.append(cand_T[~in_near])
            safe_src.append(cand_src[~in_near])
            cand_T, cand_src = cand_T[in_near], cand_src[in_near]
            if not len(cand_T):
                break
        d01 = fP[cand_T[:, 0], :2] - fP[cand_T[:, 1], :2]
        d12 = fP[cand_T[:, 1], :2] - fP[cand_T[:, 2], :2]
        d20 = fP[cand_T[:, 2], :2] - fP[cand_T[:, 0], :2]
        e01 = (d01 * d01).sum(axis=1)
        e12 = (d12 * d12).sum(axis=1)
        e20 = (d20 * d20).sum(axis=1)
        need = np.maximum(e01, np.maximum(e12, e20)) > 4.0
        if not need.any():
            break
        sub, s_need = cand_T[need], cand_src[need]
        which = np.argmax(np.c_[e01[need], e12[need], e20[need]], axis=1)
        rr = np.arange(len(sub))
        a = sub[rr, which]
        b = sub[rr, (which + 1) % 3]
        c = sub[rr, (which + 2) % 3]
        m_idx = len(fP) + rr
        fP = np.vstack([fP, 0.5 * (fP[a] + fP[b])])
        fUV = np.vstack([fUV, 0.5 * (fUV[a] + fUV[b])])
        cand_T = np.vstack([cand_T[~need], np.c_[a, m_idx, c], np.c_[m_idx, b, c]])
        cand_src = np.concatenate([cand_src[~need], s_need, s_need])

    if len(cand_T):
        v_env = _terrain_step_env(fP[:, :2], grid, i0, j0, cell)
        v_z_chk = _abut_collar_z(fP[:, :2], fP[:, 2], open_abuts) if open_abuts else fP[:, 2]
        if open_abuts:
            v_env = _abut_collar_env(fP[:, :2], v_z_chk, v_env, open_abuts, grid, i0, j0, cell)
        v_ok = ~np.isfinite(v_env) | ((v_z_chk - v_env) >= -BURIED_STEP_M)
        tok = v_ok[cand_T]
        npos = tok.sum(axis=1)
        m3 = npos == 3
        if m3.any():
            t3, s3 = cand_T[m3], cand_src[m3]
            ctr3 = fP[t3].mean(axis=1)
            c_env3 = _terrain_step_env(ctr3[:, :2], grid, i0, j0, cell)
            c_z3 = _abut_collar_z(ctr3[:, :2], ctr3[:, 2], open_abuts) if open_abuts else ctr3[:, 2]
            if open_abuts:
                c_env3 = _abut_collar_env(ctr3[:, :2], c_z3, c_env3, open_abuts, grid, i0, j0, cell)
            ok3 = ~np.isfinite(c_env3) | ((c_z3 - c_env3) >= -BURIED_STEP_M)
            safe_T.append(t3[ok3])
            safe_src.append(s3[ok3])
        m1 = npos == 1
        if m1.any():
            t1, s1 = cand_T[m1], cand_src[m1]
            sh1 = np.argmax(tok[m1], axis=1)
            r1 = np.arange(len(t1))
            p0 = t1[r1, sh1]
            n1 = t1[r1, (sh1 + 1) % 3]
            n2 = t1[r1, (sh1 + 2) % 3]
            pe1, uve1 = _bisect_step_edge(fP, fUV, p0, n1, grid, i0, j0, cell)
            pe2, uve2 = _bisect_step_edge(fP, fUV, p0, n2, grid, i0, j0, cell)
            ie1 = len(fP) + r1
            ie2 = len(fP) + len(t1) + r1
            fP = np.vstack([fP, pe1, pe2])
            fUV = np.vstack([fUV, uve1, uve2])
            nt1 = np.c_[p0, ie1, ie2]
            ar1 = dnp.norm(np.cross(fP[nt1[:, 1]] - fP[nt1[:, 0]], fP[nt1[:, 2]] - fP[nt1[:, 0]]), axis=1)
            v1 = ar1 > 1e-5
            safe_T.append(nt1[v1])
            safe_src.append(s1[v1])
        m2 = npos == 2
        if m2.any():
            t2, s2 = cand_T[m2], cand_src[m2]
            neg_pos = np.argmin(tok[m2], axis=1)
            sh2 = (neg_pos + 1) % 3
            r2 = np.arange(len(t2))
            p0 = t2[r2, sh2]
            p1 = t2[r2, (sh2 + 1) % 3]
            n2 = t2[r2, (sh2 + 2) % 3]
            pe1, uve1 = _bisect_step_edge(fP, fUV, p1, n2, grid, i0, j0, cell)
            pe0, uve0 = _bisect_step_edge(fP, fUV, p0, n2, grid, i0, j0, cell)
            ie1 = len(fP) + r2
            ie0 = len(fP) + len(t2) + r2
            fP = np.vstack([fP, pe1, pe0])
            fUV = np.vstack([fUV, uve1, uve0])
            nt2 = np.vstack([np.c_[p0, p1, ie1], np.c_[p0, ie1, ie0]])
            ns2 = np.concatenate([s2, s2])
            ar2 = dnp.norm(np.cross(fP[nt2[:, 1]] - fP[nt2[:, 0]], fP[nt2[:, 2]] - fP[nt2[:, 0]]), axis=1)
            v2 = ar2 > 1e-5
            safe_T.append(nt2[v2])
            safe_src.append(ns2[v2])

    out_T = np.vstack([t for t in safe_T if len(t)]) if any(len(t) for t in safe_T) else np.empty((0, 3), np.int64)
    out_src = np.concatenate([s for s in safe_src if len(s)]) if any(len(s) for s in safe_src) else np.empty(0, np.int64)
    return fP, fUV, out_T, out_src


def _sheer_cliff_phase_env(xy, grid, i0, j0, cell=GRID_M):
    """Phase-invariant 2 m terrain cliff envelope + crest height covering sub-meter anchor/tile frame offsets."""
    z_env = _terrain_step_env(xy, grid, i0, j0, cell)
    ny, nx = grid.shape
    if not len(xy) or cell >= 1.5 or nx < 4 or ny < 4:
        return z_env, z_env.copy()
    z_hi_max = z_env.copy()
    half_c = 0.5 * float(cell)
    for dx in (-half_c, 0.0, half_c):
        for dy in (-half_c, 0.0, half_c):
            xy_s = xy if (dx == 0.0 and dy == 0.0) else np.c_[xy[:, 0] + dx, xy[:, 1] + dy]
            z_s = _terrain_step_env(xy_s, grid, i0, j0, cell)
            gx, gy = xy_s[:, 0] / cell - i0, xy_s[:, 1] / cell - j0
            li = np.clip(np.floor(gx).astype(np.int64), 0, nx - 2)
            lj = np.clip(np.floor(gy).astype(np.int64), 0, ny - 2)
            for px0 in (0, 1):
                i2 = np.clip(((li - px0) // 2) * 2 + px0, 0, nx - 3)
                for py0 in (0, 1):
                    j2 = np.clip(((lj - py0) // 2) * 2 + py0, 0, ny - 3)
                    z00, z10 = grid[j2, i2], grid[j2, i2 + 2]
                    z01, z11 = grid[j2 + 2, i2], grid[j2 + 2, i2 + 2]
                    c_hi = np.maximum(np.maximum(z00, z10), np.maximum(z01, z11))
                    c_lo = np.minimum(np.minimum(z00, z10), np.minimum(z01, z11))
                    steep_cliff = np.isfinite(c_hi) & np.isfinite(c_lo) & ((c_hi - c_lo) > 1.35)
                    if steep_cliff.any():
                        z_env = np.where(steep_cliff & np.isfinite(z_s), np.maximum(z_env, z_s), z_env)
                        z_hi_max = np.where(steep_cliff, np.maximum(z_hi_max, c_hi), z_hi_max)
    return z_env, z_hi_max


def _in_portal_zones(xy, portal_zones):
    """True for XY points within -1.5..6.5 m longitudinally and hw+0.5 m laterally of an active tunnel portal."""
    if not len(xy) or not portal_zones:
        return np.zeros(len(xy), dtype=bool)
    inside = np.zeros(len(xy), dtype=bool)
    for p_m, u_out, hw_m in portal_zones:
        dx = xy[:, 0] - float(p_m[0])
        dy = xy[:, 1] - float(p_m[1])
        s_o = dx * float(u_out[0]) + dy * float(u_out[1])
        lat = np.abs(-dx * float(u_out[1]) + dy * float(u_out[0]))
        inside |= (s_o >= -1.5) & (s_o <= 6.5) & (lat <= float(hw_m) + 0.5)
    return inside


def _in_abut_collar_zones(xy, z, open_abuts):
    """True for points inside flush bridge-abutment roadway collars spared from phase-cliff trimming."""
    if not len(xy) or not open_abuts:
        return np.zeros(len(xy), dtype=bool)
    inside = np.zeros(len(xy), dtype=bool)
    z_arr = np.asarray(z, np.float64)
    for pa, ua, za, wa in open_abuts:
        dx = xy[:, 0] - float(pa[0])
        dy = xy[:, 1] - float(pa[1])
        s_out = dx * float(ua[0]) + dy * float(ua[1])
        lat_d = np.abs(-dx * float(ua[1]) + dy * float(ua[0]))
        inside |= (s_out >= -0.6) & (s_out <= 3.0) & (lat_d <= 0.5 * float(wa) + 1.2) & (np.abs(z_arr - float(za)) <= 0.60)
    return inside


def _bisect_cliff_edge(fP, fUV, u_pos, u_neg, grid, i0, j0, cell=GRID_M, lim=0.48):
    """Interpolate vertices along unburied->buried edge on the phase-invariant sheer-cliff -lim contour."""
    p0, p1 = fP[u_pos], fP[u_neg]
    uv0, uv1 = fUV[u_pos], fUV[u_neg]
    t_lo = np.zeros(len(u_pos), dtype=np.float64)
    t_hi = np.ones(len(u_pos), dtype=np.float64)
    for _ in range(5):
        tm = 0.5 * (t_lo + t_hi)
        pm = p0 + tm[:, None] * (p1 - p0)
        z_cenv, z_chi = _sheer_cliff_phase_env(pm[:, :2], grid, i0, j0, cell)
        ok = ~np.isfinite(z_cenv) | ((pm[:, 2] - z_cenv) >= -lim) | ((z_chi - pm[:, 2]) <= 0.85)
        t_lo = np.where(ok, tm, t_lo)
        t_hi = np.where(ok, t_hi, tm)
    return p0 + t_lo[:, None] * (p1 - p0), uv0 + t_lo[:, None] * (uv1 - uv0)


def _trim_sheer_cliff_toe_tris(fP, fUV, fT, src, grid, i0, j0, cell=GRID_M, portal_zones=(), open_abuts=()):
    """Trim outer shoulder slivers of a lower road tucked behind a sheer (>1.35 m) retaining cliff phase offset."""
    if not len(fP) or not len(fT) or cell >= 1.5:
        return fP, fUV, fT, src
    ny, nx = grid.shape
    if nx < 4 or ny < 4:
        return fP, fUV, fT, src
    ga, gb, gc, gd = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    c_min = np.minimum(np.minimum(ga, gb), np.minimum(gc, gd))
    c_max = np.maximum(np.maximum(ga, gb), np.maximum(gc, gd))
    cliff_cells = np.isfinite(c_min) & np.isfinite(c_max) & ((c_max - c_min) > 1.35)
    if not cliff_cells.any():
        return fP, fUV, fT, src
    near = np.zeros((ny, nx), dtype=np.int32)
    for dj in range(-3, 4):
        j_src0, j_src1 = max(0, -dj), min(ny - 1, ny - 1 - dj)
        for di in range(-3, 4):
            i_src0, i_src1 = max(0, -di), min(nx - 1, nx - 1 - di)
            if j_src1 > j_src0 and i_src1 > i_src0:
                near[j_src0 + dj:j_src1 + dj, i_src0 + di:i_src1 + di] |= cliff_cells[j_src0:j_src1, i_src0:i_src1]
    sat = np.zeros((ny + 1, nx + 1), dtype=np.int32)
    sat[1:, 1:] = np.cumsum(np.cumsum(near > 0, axis=0), axis=1)

    def _touches_cliff(tris):
        pts = fP[tris, :2]
        x0 = np.clip(np.floor(pts[:, :, 0].min(axis=1) / cell).astype(np.int64) - i0, 0, nx - 1)
        x1 = np.clip(np.floor(pts[:, :, 0].max(axis=1) / cell).astype(np.int64) - i0 + 1, 1, nx)
        y0 = np.clip(np.floor(pts[:, :, 1].min(axis=1) / cell).astype(np.int64) - j0, 0, ny - 1)
        y1 = np.clip(np.floor(pts[:, :, 1].max(axis=1) / cell).astype(np.int64) - j0 + 1, 1, ny)
        return (sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]) > 0

    hit = _touches_cliff(fT)
    if not hit.any():
        return fP, fUV, fT, src
    safe_T, safe_src = [fT[~hit]], [src[~hit]]
    cand_T, cand_src = fT[hit], src[hit]
    for _ in range(6):
        if not len(cand_T):
            break
        in_near = _touches_cliff(cand_T)
        if (~in_near).any():
            safe_T.append(cand_T[~in_near])
            safe_src.append(cand_src[~in_near])
            cand_T, cand_src = cand_T[in_near], cand_src[in_near]
            if not len(cand_T):
                break
        d01 = fP[cand_T[:, 0], :2] - fP[cand_T[:, 1], :2]
        d12 = fP[cand_T[:, 1], :2] - fP[cand_T[:, 2], :2]
        d20 = fP[cand_T[:, 2], :2] - fP[cand_T[:, 0], :2]
        e01, e12, e20 = (d01 * d01).sum(axis=1), (d12 * d12).sum(axis=1), (d20 * d20).sum(axis=1)
        need = np.maximum(e01, np.maximum(e12, e20)) > 0.36
        if not need.any():
            break
        sub, s_need = cand_T[need], cand_src[need]
        which = np.argmax(np.c_[e01[need], e12[need], e20[need]], axis=1)
        rr = np.arange(len(sub))
        a, b, c = sub[rr, which], sub[rr, (which + 1) % 3], sub[rr, (which + 2) % 3]
        m_idx = len(fP) + rr
        fP = np.vstack([fP, 0.5 * (fP[a] + fP[b])])
        fUV = np.vstack([fUV, 0.5 * (fUV[a] + fUV[b])])
        cand_T = np.vstack([cand_T[~need], np.c_[a, m_idx, c], np.c_[m_idx, b, c]])
        cand_src = np.concatenate([cand_src[~need], s_need, s_need])

    if len(cand_T):
        v_cenv, v_chi = _sheer_cliff_phase_env(fP[:, :2], grid, i0, j0, cell)
        in_exempt = _in_portal_zones(fP[:, :2], portal_zones) | _in_abut_collar_zones(fP[:, :2], fP[:, 2], open_abuts)
        v_buried = (
            np.isfinite(v_cenv)
            & ((fP[:, 2] - v_cenv) < -0.48)
            & ((v_chi - fP[:, 2]) > 0.85)
            & (~in_exempt)
        )
        v_ok = ~v_buried
        tok = v_ok[cand_T]
        npos = tok.sum(axis=1)
        m3 = npos == 3
        if m3.any():
            t3, s3 = cand_T[m3], cand_src[m3]
            ctr3 = fP[t3].mean(axis=1)
            c_env3, c_hi3 = _sheer_cliff_phase_env(ctr3[:, :2], grid, i0, j0, cell)
            in_exempt3 = _in_portal_zones(ctr3[:, :2], portal_zones) | _in_abut_collar_zones(ctr3[:, :2], ctr3[:, 2], open_abuts)
            buried3 = (
                np.isfinite(c_env3)
                & ((ctr3[:, 2] - c_env3) < -0.48)
                & ((c_hi3 - ctr3[:, 2]) > 0.85)
                & (~in_exempt3)
            )
            safe_T.append(t3[~buried3])
            safe_src.append(s3[~buried3])
        m1 = npos == 1
        if m1.any():
            t1, s1 = cand_T[m1], cand_src[m1]
            sh1 = np.argmax(tok[m1], axis=1)
            r1 = np.arange(len(t1))
            p0, n1, n2 = t1[r1, sh1], t1[r1, (sh1 + 1) % 3], t1[r1, (sh1 + 2) % 3]
            pe1, uve1 = _bisect_cliff_edge(fP, fUV, p0, n1, grid, i0, j0, cell)
            pe2, uve2 = _bisect_cliff_edge(fP, fUV, p0, n2, grid, i0, j0, cell)
            ie1, ie2 = len(fP) + r1, len(fP) + len(t1) + r1
            fP, fUV = np.vstack([fP, pe1, pe2]), np.vstack([fUV, uve1, uve2])
            nt1 = np.c_[p0, ie1, ie2]
            v1 = dnp.norm(np.cross(fP[nt1[:, 1]] - fP[nt1[:, 0]], fP[nt1[:, 2]] - fP[nt1[:, 0]]), axis=1) > 1e-5
            safe_T.append(nt1[v1])
            safe_src.append(s1[v1])
        m2 = npos == 2
        if m2.any():
            t2, s2 = cand_T[m2], cand_src[m2]
            neg_pos = np.argmin(tok[m2], axis=1)
            sh2 = (neg_pos + 1) % 3
            r2 = np.arange(len(t2))
            p0, p1, n2 = t2[r2, sh2], t2[r2, (sh2 + 1) % 3], t2[r2, (sh2 + 2) % 3]
            pe1, uve1 = _bisect_cliff_edge(fP, fUV, p1, n2, grid, i0, j0, cell)
            pe0, uve0 = _bisect_cliff_edge(fP, fUV, p0, n2, grid, i0, j0, cell)
            ie1, ie0 = len(fP) + r2, len(fP) + len(t2) + r2
            fP, fUV = np.vstack([fP, pe1, pe0]), np.vstack([fUV, uve1, uve0])
            nt2 = np.vstack([np.c_[p0, p1, ie1], np.c_[p0, ie1, ie0]])
            ns2 = np.concatenate([s2, s2])
            v2 = dnp.norm(np.cross(fP[nt2[:, 1]] - fP[nt2[:, 0]], fP[nt2[:, 2]] - fP[nt2[:, 0]]), axis=1) > 1e-5
            safe_T.append(nt2[v2])
            safe_src.append(ns2[v2])

    out_T = np.vstack([t for t in safe_T if len(t)]) if any(len(t) for t in safe_T) else np.empty((0, 3), np.int64)
    out_src = np.concatenate([s for s in safe_src if len(s)]) if any(len(s) for s in safe_src) else np.empty(0, np.int64)
    return fP, fUV, out_T, out_src


def _shared(P, UV, T):
    import fast
    fast.require(235, "shared_points")
    key = np.round(np.c_[P, UV] * 1e4).astype(np.int64)
    first, inv = fast._ef.shared_points(np.ascontiguousarray(key))       # (np.unique(axis=0)'s, natively)
    return P[first], UV[first], inv[T]


def _frontage_mask(polys, box):
    """Rasterize the union so the apron feathers only at its exposed edges."""
    from PIL import Image, ImageFilter
    import fast

    texel = FRONTAGE_TEXEL_M
    bounds = np.asarray(box).reshape(2, 2)
    lo = np.floor((bounds[0] - 1.5) / texel) * texel
    hi = bounds[1] + 1.5
    cols, rows = np.ceil((hi - lo) / texel).astype(int)
    rings = []
    for poly in polys:
        p = (np.asarray(poly)[:, :2] - lo) / texel
        if np.all(p.max(axis=0) > 0) and np.all(p.min(axis=0) < [cols, rows]):
            rings.append(tuple(np.ascontiguousarray(v) for v in p.T))
    fast.require(140, "pad coverage")
    cover = fast._ef.pad_cover(int(rows), int(cols), rings)
    if cover is None:
        return None
    mask = Image.fromarray(np.asarray(cover, np.uint8) * 63).filter(ImageFilter.GaussianBlur(1.15))
    return lo, np.asarray(mask, dtype=np.float32) / 252.


def _frontage_weight(xy, mask):
    if mask is None:
        return np.ones(len(xy))
    lo, val = mask
    texel = FRONTAGE_TEXEL_M
    p = (xy - lo) / texel - .5
    i, j = np.floor(p).astype(int).T
    h, w = val.shape
    inside = (i >= 0) & (j >= 0) & (i < w - 1) & (j < h - 1)
    i, j = i.clip(0, w - 2), j.clip(0, h - 2)
    x, y = (p - np.c_[i, j]).T
    a = (1 - x) * val[j, i] + x * val[j, i + 1]
    b = (1 - x) * val[j + 1, i] + x * val[j + 1, i + 1]
    return np.where(inside, np.clip(((1 - y) * a + y * b - .50) / .40, 0., 1.), 1.)


def _frontage_mesh(poly, fan, mask):
    """Insert an inner row only at a pavement boundary. Keep the broad interior light."""
    from buildings import _area2

    step = np.roll(poly, -1, axis=0) - poly
    distance = dnp.hypot(*step.T)
    good = distance > 1e-6
    if not good.all():
        return poly, fan
    samples = [np.arange(n) / n for n in np.maximum(1, np.ceil(distance / 1.4).astype(int))]
    full_edge = np.concatenate([a + t[:, None] * d for a, d, t in zip(poly, step, samples)])
    weight = _frontage_weight(full_edge, mask)
    if np.all(weight >= .99):
        return poly, fan
    # Pull both ends of each edge inwards far enough to put a vertex behind the fade.
    centre = poly.mean(axis=0)
    normal = np.c_[-step[:, 1], step[:, 0]] * (1 if _area2(poly) > 0 else -1) / distance[:, None]
    clearance = np.sum((centre - poly) * normal, axis=1)
    share = np.minimum(.8, .45 / np.maximum(clearance, .02))
    inner = poly + (centre - poly) * np.maximum(share, np.roll(share, 1))[:, None]
    ends = np.r_[0, np.cumsum([len(t) for t in samples])]
    outer, inset = [], []
    for i, t in enumerate(samples):
        j = (i + 1) % len(poly)
        if np.all(weight[ends[i]:ends[i + 1]] >= .99) and weight[ends[j]] >= .99:
            t = t[:1]
        outer.extend(poly[i] + t[:, None] * step[i])
        inset.extend(inner[i] + t[:, None] * (inner[j] - inner[i]))
    k = len(outer)
    i = np.arange(k)
    j = (i + 1) % k
    tri = np.concatenate((np.c_[i, j, j + k], np.c_[i, j + k, i + k], np.c_[i + k, j + k, np.full(k, 2 * k)]))
    return np.vstack((outer, inset, centre)), tri


def _refine_frontage(P, T, UV, M, RI, material, mask, repeat):
    """Refine the fade only after draping, interpolating on the existing terrain triangles."""
    indexes = np.flatnonzero(M == material)
    xy = P[T[indexes], :2]
    side = np.roll(xy, -1, axis=1) - xy
    span = dnp.hypot(side[:, :, 0], side[:, :, 1]).max(axis=1)
    weights = _frontage_weight(xy.reshape(-1, 2), mask).reshape(-1, 3)
    large = span > 1.6
    mids = xy[large] + .5 * side[large]
    on_edge = _frontage_weight(mids.reshape(-1, 2), mask).reshape(-1, 3).min(axis=1) < .995
    large[large] = on_edge | (weights[large].min(axis=1) < .995)
    # Tiny triangles already follow the border. A broad flat polygon with
    # boundary-only vertices needs an inner row to keep its centre solid.
    thin = (span > .65) & (weights.max(axis=1) <= .02)
    candidates = indexes[large | thin]
    if not len(candidates):
        return P, T, UV, M, RI
    keep = np.ones(len(T), bool)
    xyz, tris, uvs = [P], [], [UV]
    n = len(P)
    fan = np.array([[0, 1, 2]])
    for j in candidates:
        pts = P[T[j]]
        edge = pts[1:] - pts[0]
        determinant = edge[0, 0] * edge[1, 1] - edge[0, 1] * edge[1, 0]
        if abs(determinant) < 1e-7:
            continue
        vertices, tri = _frontage_mesh(pts[:, :2], fan, mask)
        if len(vertices) == 3:
            continue
        gradient = dnp.solve(edge[:, :2], edge[:, 2])
        xyz.append(np.c_[vertices, pts[0, 2] + dnp.matmul(vertices - pts[0, :2], gradient)])
        uvs.append(vertices / repeat)
        tris.append(tri + n)
        n += len(vertices)
        keep[j] = False
    if not tris:
        return P, T, UV, M, RI
    added = np.concatenate(tris)
    return (np.concatenate(xyz), np.concatenate((T[keep], added)), np.concatenate(uvs),
            np.r_[M[keep], np.full(len(added), material)], np.r_[RI[keep], np.full(len(added), -1)])
_BRF_BRIDGE = None
_BRF_BRIDGE_LOADED = False


def _get_brf_bridge():
    global _BRF_BRIDGE, _BRF_BRIDGE_LOADED
    if not _BRF_BRIDGE_LOADED:
        _BRF_BRIDGE_LOADED = True
        try:
            import brf_bridge as _bb
            _BRF_BRIDGE = _bb
        except Exception:
            _BRF_BRIDGE = None
    return _BRF_BRIDGE


def _subdivide_marks_on_deck_kinks_py(P, UV, T, M, RI, fixed, A, Bv, C, ot, cell=2.0):
    """Pure-Python/NumPy reference for _subdivide_marks_on_deck_kinks."""
    lo = np.floor((np.minimum(np.minimum(A, Bv), C)[:, :2] - 0.5) / cell).astype(np.int64)
    hi = np.floor((np.maximum(np.maximum(A, Bv), C)[:, :2] + 0.5) / cell).astype(np.int64)
    grid = {}
    for t in range(len(A)):
        for gx in range(lo[t, 0], hi[t, 0] + 1):
            for gy in range(lo[t, 1], hi[t, 1] + 1):
                grid.setdefault((gx, gy), []).append(t)

    def _bt_z(x, y, z_ref):
        cand = grid.get((int(dmath.floor(x / cell)), int(dmath.floor(y / cell))))
        if not cand:
            return None
        c = np.asarray(cand, np.int64)
        a, b, cc = A[c], Bv[c], C[c]
        d = (b[:, 1] - cc[:, 1]) * (a[:, 0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (a[:, 1] - cc[:, 1])
        ok = np.abs(d) > 1e-12
        dd = np.where(ok, d, 1.0)
        l1 = ((b[:, 1] - cc[:, 1]) * (x - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (y - cc[:, 1])) / dd
        l2 = ((cc[:, 1] - a[:, 1]) * (x - cc[:, 0]) + (a[:, 0] - cc[:, 0]) * (y - cc[:, 1])) / dd
        l3 = 1.0 - l1 - l2
        inside = ok & (l1 >= -1e-5) & (l2 >= -1e-5) & (l3 >= -1e-5)
        if not inside.any():
            return None
        z = (l1 * a[:, 2] + l2 * b[:, 2] + l3 * cc[:, 2])[inside]
        return float(z[int(np.argmin(np.abs(z - z_ref)))])

    P_list = [P]
    UV_list = [UV]
    n_cur = len(P)
    T = T.copy()
    M = np.asarray(M).copy()
    RI = np.asarray(RI).copy()
    fixed = fixed.copy()
    ot = ot.copy()
    for _ in range(10):
        ot_idx = np.flatnonzero(ot)
        if not len(ot_idx):
            break
        P_all = np.vstack(P_list) if len(P_list) > 1 else P_list[0]
        UV_all = np.vstack(UV_list) if len(UV_list) > 1 else UV_list[0]
        P_list = [P_all]
        UV_list = [UV_all]
        new_P = []
        new_UV = []
        new_T = []
        new_M = []
        new_RI = []
        for ti in ot_idx.tolist():
            i0, i1, i2 = int(T[ti, 0]), int(T[ti, 1]), int(T[ti, 2])
            p0, p1, p2 = P_all[i0], P_all[i1], P_all[i2]
            e01 = float(dnp.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            e12 = float(dnp.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            e20 = float(dnp.hypot(p0[0] - p2[0], p0[1] - p2[1]))
            max_e = max(e01, e12, e20)
            if max_e <= 0.22:
                continue
            z0 = _bt_z(float(p0[0]), float(p0[1]), float(p0[2]))
            z1 = _bt_z(float(p1[0]), float(p1[1]), float(p1[2]))
            z2 = _bt_z(float(p2[0]), float(p2[1]), float(p2[2]))
            need = False
            if z0 is None or z1 is None or z2 is None:
                if max_e > 1.35:
                    if (z0 is not None) or (z1 is not None) or (z2 is not None):
                        need = True
                    else:
                        for qx, qy, qz in (
                            (0.5 * float(p0[0] + p1[0]), 0.5 * float(p0[1] + p1[1]), 0.5 * float(p0[2] + p1[2])),
                            (0.5 * float(p1[0] + p2[0]), 0.5 * float(p1[1] + p2[1]), 0.5 * float(p1[2] + p2[2])),
                            (0.5 * float(p2[0] + p0[0]), 0.5 * float(p2[1] + p0[1]), 0.5 * float(p2[2] + p0[2])),
                        ):
                            if _bt_z(qx, qy, qz) is not None:
                                need = True
                                break
                if not need:
                    continue
            else:
                if max_e > 8.5:
                    need = True
                else:
                    probes = (
                        ((float(p0[0] + p1[0] + p2[0]) / 3.0, float(p0[1] + p1[1] + p2[1]) / 3.0), (z0 + z1 + z2) / 3.0),
                        ((0.5 * float(p0[0] + p1[0]), 0.5 * float(p0[1] + p1[1])), 0.5 * (z0 + z1)),
                        ((0.5 * float(p1[0] + p2[0]), 0.5 * float(p1[1] + p2[1])), 0.5 * (z1 + z2)),
                        ((0.5 * float(p2[0] + p0[0]), 0.5 * float(p2[1] + p0[1])), 0.5 * (z2 + z0)),
                    )
                    for (qx, qy), z_ch in probes:
                        zq = _bt_z(qx, qy, z_ch)
                        if zq is not None and abs(z_ch - zq) > 0.008:
                            need = True
                            break
                if not need:
                    continue
            if e01 >= e12 and e01 >= e20:
                va, vb, vc = i0, i1, i2
            elif e12 >= e20:
                va, vb, vc = i1, i2, i0
            else:
                va, vb, vc = i2, i0, i1
            mi_v = n_cur + len(new_P)
            new_P.append(0.5 * (P_all[va] + P_all[vb]))
            new_UV.append(0.5 * (UV_all[va] + UV_all[vb]))
            T[ti] = [va, mi_v, vc]
            new_T.append([mi_v, vb, vc])
            new_M.append(M[ti])
            new_RI.append(RI[ti])
        if not new_T:
            break
        P_list.append(np.asarray(new_P, np.float64))
        UV_list.append(np.asarray(new_UV, np.float64))
        n_cur += len(new_P)
        T = np.vstack([T, np.asarray(new_T, np.int64)])
        M = np.concatenate([M, np.asarray(new_M, M.dtype)])
        RI = np.concatenate([RI, np.asarray(new_RI, RI.dtype)])
        fixed = np.concatenate([fixed, np.ones(len(new_T), bool)])
        ot = np.concatenate([ot, np.ones(len(new_T), bool)])
    P_out = np.vstack(P_list) if len(P_list) > 1 else P_list[0]
    UV_out = np.vstack(UV_list) if len(UV_list) > 1 else UV_list[0]
    return P_out, UV_out, T, M, RI, fixed


def _subdivide_marks_on_deck_kinks(P, UV, T, M, RI, fixed, mats, cell=2.0):
    """Bisect fixed deck marking triangles whose chords sag or arch > 8 mm across grade breaks in fixed base triangles."""
    if not len(T) or not fixed.any():
        return P, UV, T, M, RI, fixed
    m_arr = np.asarray(M, np.int64)
    mark = np.array([LAYERS_OF_MAT.get(m) == {"mark"} or layer_of({"m": m}) == "mark" for m in mats], bool)[m_arr]
    ot = mark & fixed
    no_bt = np.array([overlay_material(m) or ("sidewalk" in str(m).lower()) for m in mats], bool)[m_arr]
    bt = ~mark & ~no_bt & fixed
    if not ot.any() or not bt.any():
        return P, UV, T, M, RI, fixed
    B, _ = _dedup_coplanar_upward_tris(P, T[bt], np.zeros(int(bt.sum()), np.int64), 0)
    if not len(B):
        return P, UV, T, M, RI, fixed
    A, Bv, C = P[B[:, 0]], P[B[:, 1]], P[B[:, 2]]
    _bb = _get_brf_bridge()
    _rust = _bb.brf_fast if (_bb is not None and _bb.HAS_RUST and _bb.MODE != "off") else None
    if _rust is not None and hasattr(_rust, "subdivide_marks_on_deck_kinks"):
        P_r, UV_r, T_r, added_src = _rust.subdivide_marks_on_deck_kinks(
            np.ascontiguousarray(P, np.float64),
            np.ascontiguousarray(UV, np.float64),
            np.ascontiguousarray(T, np.int64),
            np.ascontiguousarray(ot, bool),
            np.ascontiguousarray(A, np.float64),
            np.ascontiguousarray(Bv, np.float64),
            np.ascontiguousarray(C, np.float64),
            float(cell),
        )
        M_arr = np.asarray(M)
        RI_arr = np.asarray(RI)
        if len(added_src):
            M_r = np.concatenate([M_arr, M_arr[added_src]])
            RI_r = np.concatenate([RI_arr, RI_arr[added_src]])
            fixed_r = np.concatenate([fixed, np.ones(len(added_src), bool)])
        else:
            M_r = M_arr.copy()
            RI_r = RI_arr.copy()
            fixed_r = fixed.copy()
        if _bb.MODE == "verify":
            P_p, UV_p, T_p, M_p, RI_p, fixed_p = _subdivide_marks_on_deck_kinks_py(
                P, UV, T, M, RI, fixed, A, Bv, C, ot, cell=cell,
            )
            if not (np.array_equal(T_p, T_r) and np.array_equal(M_p, M_r)
                    and np.array_equal(RI_p, RI_r) and np.array_equal(fixed_p, fixed_r)):
                raise AssertionError("brf_fast subdivide_marks_on_deck_kinks topology diverged from Python")
            if not (np.allclose(P_p, P_r, rtol=0.0, atol=1e-11)
                    and np.allclose(UV_p, UV_r, rtol=0.0, atol=1e-11)):
                raise AssertionError("brf_fast subdivide_marks_on_deck_kinks geometry diverged from Python")
            return P_p, UV_p, T_p, M_p, RI_p, fixed_p
        return P_r, UV_r, T_r.astype(T.dtype, copy=False), M_r, RI_r, fixed_r
    return _subdivide_marks_on_deck_kinks_py(P, UV, T, M, RI, fixed, A, Bv, C, ot, cell=cell)


def _align_rp_orig_arc_shift(mid0, mid_c, s0, s_cur_raw):
    """Return rigid arc-length shift (s_cur = s0 + shift) when mid0 aligns to mid_c across at least two anchors
    without stretching (e.g. one end laterally trimmed or _reach_past extended); else None."""
    if len(mid0) < 3 or len(mid_c) < 2 or float(s0[-1]) <= 1e-6:
        return None
    seg_c = np.diff(mid_c, axis=0)
    seg_l = dnp.hypot(seg_c[:, 0], seg_c[:, 1])
    seg_l2 = np.maximum((seg_c * seg_c).sum(1), 1e-12)

    def _proj_s(pt2):
        ts = np.clip(((pt2 - mid_c[:-1]) * seg_c).sum(1) / seg_l2, 0.0, 1.0)
        pr = mid_c[:-1] + ts[:, None] * seg_c
        ds_p = dnp.hypot(pr[:, 0] - pt2[0], pr[:, 1] - pt2[1])
        jj = int(np.argmin(ds_p))
        return float(s_cur_raw[jj]) + float(ts[jj]) * float(seg_l[jj]), float(ds_p[jj])

    m_idx = len(mid0) // 2
    sa_p, da_p = _proj_s(mid0[0])
    sm_p, dm_p = _proj_s(mid0[m_idx])
    sb_p, db_p = _proj_s(mid0[-1])
    s_m = float(s0[m_idx])
    s_end = float(s0[-1])
    if dm_p < 0.25 and db_p < 0.25 and abs((sb_p - sm_p) - (s_end - s_m)) < 0.15:
        return 0.5 * ((sm_p - s_m) + (sb_p - s_end))
    if dm_p < 0.25 and da_p < 0.25 and abs((sm_p - sa_p) - s_m) < 0.15:
        return 0.5 * ((sm_p - s_m) + sa_p)
    if da_p < 0.25 and db_p < 0.25 and abs((sb_p - sa_p) - s_end) < 0.15:
        return 0.5 * (sa_p + (sb_p - s_end))
    return None


def _relaxed_deck_skin_edges(c, left, right, v, fz, bk=None, already_trimmed=False, median=None, other_decks=(),
                             stepped_median=None, hard_stepped=None, gr_corrs=None):
    """Apply the same _relax_pinched_edge_z as deck() to a non-tunnel base deck ribbon, returning (zl, zr, relaxed)."""
    k = len(left)
    z_d = np.asarray(fz, np.float64)
    if bk is not None:
        zl_r = tilted(left, right, z_d, bk, left)
        zr_r = tilted(left, right, z_d, bk, right)
    else:
        zl_r = z_d
        zr_r = z_d
    if k < 3 or c.get("tunnel"):
        return zl_r, zr_r, False
    # If build() extended (_reach_past) or densified (_densify_base_ends) this deck ribbon near a tile border,
    # evaluate relaxation on the original deck ribbon (matching deck() rg_* exactly) and interpolate the z-delta.
    rp_orig = c.get("_rp_orig")
    ds_orig = c.get("_ds_orig")
    if rp_orig is not None or ds_orig is not None:
        if rp_orig is not None:
            r0 = c.get("_rp_r0")
            if r0 is None:
                r0s = ribbons([rp_orig])
                r0 = r0s[0] if r0s else None
            if r0 is not None and r0[5] is not None and len(r0[0]) >= 3:
                l0, r0_xy, v0, _m0, _ly0, fz0 = r0
                bk0 = _bank_rows(rp_orig, len(l0))
                k0 = len(l0)
                i0 = 1 if float(c.get("_rp_reach0", 0.0)) > 0.0 else 0
                mid0 = 0.5 * (l0 + r0_xy)
                mid_c = 0.5 * (left + right)
                m_idx = k0 // 2
                n_raw = c.get("n")
                exact_rows = (
                    c.get("_rp_r0") is None
                    and n_raw is not None
                    and len(left) == len(n_raw)
                    and len(left) >= i0 + k0
                    and float(dnp.hypot(*(mid_c[i0] - mid0[0]))) < 0.5
                    and float(dnp.hypot(*(mid_c[i0 + m_idx] - mid0[m_idx]))) < 0.5
                    and float(dnp.hypot(*(mid_c[i0 + k0 - 1] - mid0[-1]))) < 0.5
                )
                if exact_rows:
                    l0_use = left[i0 : i0 + k0]
                    r0_use = right[i0 : i0 + k0]
                else:
                    s0 = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid0, axis=0).T))]
                    seg_c = np.diff(mid_c, axis=0)
                    seg_l = dnp.hypot(seg_c[:, 0], seg_c[:, 1])
                    s_cur_raw = np.r_[0.0, np.cumsum(seg_l)]
                    s0_map = s0
                    if len(seg_c) >= 1 and float(s0[-1]) > 1e-6:
                        s_shift = _align_rp_orig_arc_shift(mid0, mid_c, s0, s_cur_raw)
                        if s_shift is not None:
                            s_cur = s_cur_raw
                            s0_map = s0 + s_shift
                            l0_use, r0_use = l0, r0_xy
                        else:
                            seg_l2 = np.maximum((seg_c * seg_c).sum(1), 1e-12)
                            def _proj_s(pt2):
                                ts = np.clip(((pt2 - mid_c[:-1]) * seg_c).sum(1) / seg_l2, 0.0, 1.0)
                                pr = mid_c[:-1] + ts[:, None] * seg_c
                                ds_p = dnp.hypot(pr[:, 0] - pt2[0], pr[:, 1] - pt2[1])
                                jj = int(np.argmin(ds_p))
                                return float(s_cur_raw[jj]) + float(ts[jj]) * float(seg_l[jj]), float(ds_p[jj])
                            sa_p, da_p = _proj_s(mid0[0])
                            sb_p, db_p = _proj_s(mid0[-1])
                            if da_p < 2.5 and db_p < 2.5 and sb_p > sa_p + 1e-3:
                                s_cur = s_cur_raw
                                s0_map = sa_p + (s0 / float(s0[-1])) * (sb_p - sa_p)
                                l0_use = np.column_stack((dnp.interp(s0_map, s_cur, left[:, 0]), dnp.interp(s0_map, s_cur, left[:, 1])))
                                r0_use = np.column_stack((dnp.interp(s0_map, s_cur, right[:, 0]), dnp.interp(s0_map, s_cur, right[:, 1])))
                            else:
                                sm_p, dm_p = _proj_s(mid0[m_idx])
                                if dm_p < 0.5:
                                    s_cur = s_cur_raw - (sm_p - float(s0[m_idx]))
                                    l0_use = np.column_stack((dnp.interp(s0, s_cur, left[:, 0]), dnp.interp(s0, s_cur, left[:, 1])))
                                    r0_use = np.column_stack((dnp.interp(s0, s_cur, right[:, 0]), dnp.interp(s0, s_cur, right[:, 1])))
                                else:
                                    s_cur = s_cur_raw - float(c.get("_rp_reach0", 0.0))
                                    l0_use, r0_use = l0, r0_xy
                    else:
                        s_cur = s_cur_raw - float(c.get("_rp_reach0", 0.0))
                        l0_use, r0_use = l0, r0_xy
                st0_s, hd0_s = [], []
                med0 = (
                    _median_gaps(
                        [((l0_use, r0_use, v0, c.get("m", DECK_TOP), "base", fz0), rp_orig)],
                        other_decks,
                        skip=({0} if rp_orig.get("rch") else ()),
                        stepped_out=st0_s,
                        hard_stepped_out=hd0_s,
                    )[0]
                    if other_decks
                    else None
                )
                zl0, zr0, rel0 = _relaxed_deck_skin_edges(
                    rp_orig, l0_use, r0_use, v0, fz0, bk=bk0, already_trimmed=already_trimmed,
                    median=med0, other_decks=other_decks,
                    stepped_median=(st0_s[0] if st0_s else None),
                    hard_stepped=(hd0_s[0] if hd0_s else None),
                    gr_corrs=gr_corrs,
                )
                if not rel0:
                    return zl_r, zr_r, False
                zl0_raw = tilted(l0_use, r0_use, np.asarray(fz0, np.float64), bk0, l0_use) if bk0 is not None else np.asarray(fz0, np.float64)
                zr0_raw = tilted(l0_use, r0_use, np.asarray(fz0, np.float64), bk0, r0_use) if bk0 is not None else np.asarray(fz0, np.float64)
                if exact_rows:
                    dzl = np.zeros(k, np.float64)
                    dzr = np.zeros(k, np.float64)
                    dzl[i0 : i0 + k0] = zl0 - zl0_raw
                    dzr[i0 : i0 + k0] = zr0 - zr0_raw
                else:
                    dzl = dnp.interp(s_cur, s0_map, zl0 - zl0_raw, left=0.0, right=0.0)
                    dzr = dnp.interp(s_cur, s0_map, zr0 - zr0_raw, left=0.0, right=0.0)
                return zl_r + dzl, zr_r + dzr, True
        elif ds_orig is not None:
            l0, r0_xy, v0, fz0, c0 = ds_orig
            if len(l0) >= 3:
                bk0 = _bank_rows(c0, len(l0))
                st0_d, hd0_d = [], []
                med0 = (
                    _median_gaps(
                        [((l0, r0_xy, v0, c0.get("m", DECK_TOP), "base", fz0), c0)],
                        other_decks,
                        skip=({0} if c0.get("rch") else ()),
                        stepped_out=st0_d,
                        hard_stepped_out=hd0_d,
                    )[0]
                    if other_decks
                    else None
                )
                zl0, zr0, rel0 = _relaxed_deck_skin_edges(
                    c0, l0, r0_xy, v0, fz0, bk=bk0, already_trimmed=already_trimmed,
                    median=med0, other_decks=other_decks,
                    stepped_median=(st0_d[0] if st0_d else None),
                    hard_stepped=(hd0_d[0] if hd0_d else None),
                    gr_corrs=gr_corrs,
                )
                if not rel0:
                    return zl_r, zr_r, False
                zl0_raw = tilted(l0, r0_xy, np.asarray(fz0, np.float64), bk0, l0) if bk0 is not None else np.asarray(fz0, np.float64)
                zr0_raw = tilted(l0, r0_xy, np.asarray(fz0, np.float64), bk0, r0_xy) if bk0 is not None else np.asarray(fz0, np.float64)
                s0 = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(0.5 * (l0 + r0_xy), axis=0).T))]
                s_cur = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(0.5 * (left + right), axis=0).T))]
                dzl = dnp.interp(s_cur, s0, zl0 - zl0_raw, left=0.0, right=0.0)
                dzr = dnp.interp(s_cur, s0, zr0 - zr0_raw, left=0.0, right=0.0)
                return zl_r + dzl, zr_r + dzr, True
    lat_d = left - right
    u_d = lat_d / np.maximum(dnp.hypot(lat_d[:, 0], lat_d[:, 1]), 1e-9)[:, None]
    sl_d, sr_d = _sheet_reach(c, left, right)
    rl_d, rr_d, cl_d, cr_d, _nl_d, _nr_d = _slab_reach(c, v, median, sl_d, sr_d, PARAPET_W, left, right)
    rl_d, rr_d, _cl_d, _cr_d = _cop_reach(c, rl_d, rr_d, cl_d, cr_d)
    if stepped_median is not None:
        rl_d, rr_d, sl_d, sr_d = _apply_stepped_median_reach(
            c, left, right, u_d, z_d, rl_d, rr_d, sl_d, sr_d, PARAPET_W, stepped_median,
            hard_stepped, gr_corrs,
        )
    if already_trimmed:
        if c.get("n") is not None and c.get("w"):
            cn_raw = np.asarray(c["n"], np.float64)[:, :2]
            seg_c = np.diff(cn_raw, axis=0) if len(cn_raw) >= 2 else np.zeros((0, 2))
            kc = np.r_[True, dnp.hypot(seg_c[:, 0], seg_c[:, 1]) > 1e-6] if len(cn_raw) >= 2 else np.zeros(0, bool)
            cn_xy = cn_raw[kc] if len(cn_raw) >= 2 else cn_raw
            if len(cn_xy) >= 2:
                a_c, b_c = cn_xy[:-1], cn_xy[1:]
                ab_c = b_c - a_c
                l2_c = np.maximum((ab_c * ab_c).sum(1), 1e-12)
                t_l = np.clip(((left[:, None, :] - a_c[None, :, :]) * ab_c[None, :, :]).sum(2) / l2_c[None, :], 0.0, 1.0)
                t_r = np.clip(((right[:, None, :] - a_c[None, :, :]) * ab_c[None, :, :]).sum(2) / l2_c[None, :], 0.0, 1.0)
                dl_raw = dnp.hypot(*(left[:, None, :] - (a_c[None, :, :] + t_l[..., None] * ab_c[None, :, :])).transpose(2, 0, 1)).min(1)
                dr_raw = dnp.hypot(*(right[:, None, :] - (a_c[None, :, :] + t_r[..., None] * ab_c[None, :, :])).transpose(2, 0, 1)).min(1)
                ws_c = c.get("ws")
                if ws_c is not None and len(ws_c) == len(cn_raw):
                    hw_raw = 0.5 * np.median(np.asarray(ws_c, np.float64))
                else:
                    hw_raw = 0.5 * float(c["w"])
                narrow_e = dnp.hypot(*(left - right).T) < (2.0 * hw_raw - 0.08)
                trim_l_e = narrow_e & (dl_raw < (hw_raw - 0.08))
                trim_r_e = narrow_e & (dr_raw < (hw_raw - 0.08))
                if trim_l_e.any():
                    rl_d = np.where(trim_l_e, np.minimum(rl_d, 0.0), rl_d)
                    sl_d = np.where(trim_l_e, np.minimum(sl_d, 0.0), sl_d)
                if trim_r_e.any():
                    rr_d = np.where(trim_r_e, np.minimum(rr_d, 0.0), rr_d)
                    sr_d = np.where(trim_r_e, np.minimum(sr_d, 0.0), sr_d)
        rl_d = np.maximum(0.0, rl_d)
        rr_d = np.maximum(0.0, rr_d)
    el_d = left + u_d * _sheet_max(rl_d, sl_d)[:, None]
    er_d = right - u_d * _sheet_max(rr_d, sr_d)[:, None]
    if other_decks:
        el_d, er_d = _clamp_deck_reach_over_lower_decks(
            left, right, el_d, er_d, z_d, other_decks, dd=c.get("dd"), self_fid=c.get("fid")
        )
    el_d, er_d = _smooth_trimmed_abut_notch(el_d, er_d)
    zl_e0 = tilted(left, right, z_d, bk, el_d) if bk is not None else z_d
    zr_e0 = tilted(left, right, z_d, bk, er_d) if bk is not None else z_d
    zl_e, zl_rel = _relax_pinched_edge_z(el_d, zl_e0, other_xy=er_d)
    zr_e, zr_rel = _relax_pinched_edge_z(er_d, zr_e0, other_xy=el_d)
    zl_e, zr_e, cr_rel = _relax_deck_crest_dihedral(
        el_d, er_d, zl_e, zr_e, max_cross_slope=(None if bk is not None else 0.03)
    )
    if not (zl_rel or zr_rel or cr_rel):
        return zl_r, zr_r, False
    span_e = er_d - el_d
    l2_e = np.maximum((span_e * span_e).sum(1), 1e-12)
    tl_d = np.clip(((left - el_d) * span_e).sum(1) / l2_e, 0.0, 1.0)
    tr_d = np.clip(((right - el_d) * span_e).sum(1) / l2_e, 0.0, 1.0)
    return (1.0 - tl_d) * zl_e + tl_d * zr_e, (1.0 - tr_d) * zl_e + tr_d * zr_e, True


def _ctx_deck_tris(ctx, junctions=None, gr_corrs=None, other_decks=None):
    """Extract upward fixed base-deck triangles (A, B, C) from roadmesh context ribbons."""
    if not ctx:
        return None
    jfs = junctions or {}
    ctx_dk = [
        (r_c, c_c) for r_c, c_c in ctx
        if r_c[5] is not None and r_c[4] == "base" and not c_c.get("tunnel")
        and not c_c.get("surface_ref") and len(r_c[0]) >= 2
    ]
    ctx_all = other_decks if other_decks is not None else ctx_dk
    stepped_c, hard_c = [], []
    meds_c = (
        _median_gaps(
            ctx_dk, ctx_all, skip={n for n, (_r, c_c) in enumerate(ctx_dk) if c_c.get("rch")},
            stepped_out=stepped_c, hard_stepped_out=hard_c,
        )
        if ctx_dk else []
    )
    ctx_dk_map = {id(r_c): i_c for i_c, (r_c, _c_c) in enumerate(ctx_dk)}
    As, Bs, Cs = [], [], []
    for r_c, c_c in ctx:
        l_d, r_d, v_d, m_d, ly_d, fz_d = r_c
        if fz_d is None or ly_d != "base" or c_c.get("tunnel") or len(l_d) < 2:
            continue
        if overlay_material(m_d) or ("sidewalk" in str(m_d).lower()):
            continue
        skin_c = DECK_SKIN + (NOSLAB_LIFT if c_c.get("noslab") else 0.0)
        af = jfs.get(c_c.get("fid"))
        has_at = af is not None and callable(getattr(af, "at", None))
        bk = _bank_rows(c_c, len(l_d)) if not has_at else None
        rel_c = False
        if has_at:
            zl = af.at(l_d) + LIFT["base"] + skin_c
            zr = af.at(r_d) + LIFT["base"] + skin_c
        else:
            ci_d = ctx_dk_map.get(id(r_c))
            zl0, zr0, rel_c = _relaxed_deck_skin_edges(
                c_c, l_d, r_d, v_d, fz_d, bk=bk, already_trimmed=True,
                median=(meds_c[ci_d] if ci_d is not None else None),
                other_decks=(ctx_all if ctx_all else None),
                stepped_median=(stepped_c[ci_d] if ci_d is not None else None),
                hard_stepped=(hard_c[ci_d] if ci_d is not None else None),
                gr_corrs=gr_corrs,
            )
            zl = zl0 + LIFT["base"] + skin_c
            zr = zr0 + LIFT["base"] + skin_c
        l_xy = np.asarray(l_d, np.float64)[:, :2]
        r_xy = np.asarray(r_d, np.float64)[:, :2]
        w_med_c = float(np.median(dnp.hypot(*(l_xy - r_xy).T)))
        n_w = max(1, int(math.ceil(w_med_c / 4.5))) if rel_c else 1
        cols_c = [
            np.c_[l_xy + (j_w / n_w) * (r_xy - l_xy), (1.0 - j_w / n_w) * zl + (j_w / n_w) * zr]
            for j_w in range(n_w + 1)
        ]
        for j_w in range(n_w):
            p_l, p_r = cols_c[j_w], cols_c[j_w + 1]
            for a0, b0, c0 in ((p_l[:-1], p_l[1:], p_r[1:]), (p_l[:-1], p_r[1:], p_r[:-1])):
                nrm = np.cross(b0 - a0, c0 - a0)
                flip = nrm[:, 2] < 0.0
                a_u, b_u, c_u = a0.copy(), b0.copy(), c0.copy()
                if flip.any():
                    b_u[flip], c_u[flip] = c0[flip], b0[flip]
                As.append(a_u)
                Bs.append(b_u)
                Cs.append(c_u)
    if not As:
        return None
    return np.concatenate(As), np.concatenate(Bs), np.concatenate(Cs)


class _DeckGridDict(dict):
    """Dict subclass carrying an optional native Rust DeckTriGrid handle."""
    __slots__ = ("_rust_grid",)

    def __init__(self, rust_grid=None):
        super().__init__()
        self._rust_grid = rust_grid


def _build_deck_grid(A, Bv, C, cell=2.0, pad=1.45):
    """Build spatial hash grid mapping 2D cells to padded upward deck triangles."""
    lo = np.floor((np.minimum(np.minimum(A, Bv), C)[:, :2] - pad) / cell).astype(np.int64)
    hi = np.floor((np.maximum(np.maximum(A, Bv), C)[:, :2] + pad) / cell).astype(np.int64)
    _bb = _get_brf_bridge()
    _rust = _bb.brf_fast if (_bb is not None and _bb.HAS_RUST and _bb.MODE != "off") else None
    rust_grid = None
    if _rust is not None and hasattr(_rust, "DeckTriGrid"):
        rust_grid = _rust.DeckTriGrid(
            np.ascontiguousarray(A, np.float64),
            np.ascontiguousarray(Bv, np.float64),
            np.ascontiguousarray(C, np.float64),
            float(cell),
            float(pad),
        )
    grid = _DeckGridDict(rust_grid)
    for t in range(len(A)):
        for gx in range(lo[t, 0], hi[t, 0] + 1):
            for gy in range(lo[t, 1], hi[t, 1] + 1):
                grid.setdefault((gx, gy), []).append(t)
    return grid


def _pts_conflict_with_decks_py(pts, A, Bv, C, grid, cell=2.0, strict_v=True, fascia_edge=False, hi_dz_edge=0.17):
    """Pure-Python/NumPy reference for _pts_conflict_with_decks."""
    for qpt in pts:
        vx, vy, vz = float(qpt[0]), float(qpt[1]), float(qpt[2])
        qcand = grid.get((int(np.floor(vx / cell)), int(np.floor(vy / cell))))
        if not qcand:
            continue
        qc = np.asarray(qcand)
        qa, qb, qcc = A[qc], Bv[qc], C[qc]
        vd = (qb[:, 1] - qcc[:, 1]) * (qa[:, 0] - qcc[:, 0]) + (qcc[:, 0] - qb[:, 0]) * (qa[:, 1] - qcc[:, 1])
        vok = np.abs(vd) > 1e-12
        vdd = np.where(vok, vd, 1.0)
        vl1 = ((qb[:, 1] - qcc[:, 1]) * (vx - qcc[:, 0]) + (qcc[:, 0] - qb[:, 0]) * (vy - qcc[:, 1])) / vdd
        vl2 = ((qcc[:, 1] - qa[:, 1]) * (vx - qcc[:, 0]) + (qa[:, 0] - qcc[:, 0]) * (vy - qcc[:, 1])) / vdd
        vl3 = 1.0 - vl1 - vl2
        vin = vok & (vl1 >= -0.01) & (vl2 >= -0.01) & (vl3 >= -0.01)
        if vin.any():
            vdz = vz - (vl1 * qa[:, 2] + vl2 * qb[:, 2] + vl3 * qcc[:, 2])[vin]
            hit_v = ((vdz >= -2.20) & (vdz <= 0.55)) if strict_v else ((vdz >= -2.20) & (vdz <= 0.55) & ((vdz < -0.015) | (vdz > 0.045)))
            if hit_v.any():
                return True
        e0 = np.stack([qa, qb, qcc], axis=1)
        e1 = np.stack([qb, qcc, qa], axis=1)
        eab = e1[:, :, :2] - e0[:, :, :2]
        el2 = np.maximum((eab * eab).sum(axis=2), 1e-12)
        et = np.clip(((qpt[:2] - e0[:, :, :2]) * eab).sum(axis=2) / el2, 0.0, 1.0)
        ep = e0[:, :, :2] + et[:, :, None] * eab
        d_seg = dnp.hypot(ep[:, :, 0] - vx, ep[:, :, 1] - vy)
        ez = e0[:, :, 2] + et * (e1[:, :, 2] - e0[:, :, 2])
        near_e = d_seg <= 1.45
        if near_e.any():
            dz_e = vz - ez[near_e]
            d_hit = d_seg[near_e]
            if (((dz_e > hi_dz_edge) & (dz_e <= 0.55) & (d_hit <= 1.15)).any()
                    or (strict_v and ((dz_e > 0.010) & (dz_e <= 0.55) & (d_hit <= 0.35)).any())
                    or ((strict_v or fascia_edge) and ((dz_e < -0.015) & (dz_e >= -0.95) & (d_hit <= 1.05)).any())
                    or ((dz_e < -0.015) & (dz_e >= -0.35)).any()):
                return True
    return False


def _pts_conflict_with_decks(pts, A, Bv, C, grid, cell=2.0, strict_v=True, fascia_edge=False, hi_dz_edge=0.17):
    """True if any 3D query point lies inside a deck slab with conflicting z or stepped within 1.45 m of a deck edge."""
    _bb = _get_brf_bridge()
    _rust_grid = getattr(grid, "_rust_grid", None)
    if _rust_grid is not None and _bb is not None and _bb.HAS_RUST and _bb.MODE != "off":
        res_r = bool(_rust_grid.pts_conflict(pts, bool(strict_v), bool(fascia_edge), float(hi_dz_edge)))
        if _bb.MODE == "verify":
            res_p = _pts_conflict_with_decks_py(
                pts, A, Bv, C, grid, cell=cell, strict_v=strict_v,
                fascia_edge=fascia_edge, hi_dz_edge=hi_dz_edge,
            )
            if res_r != res_p:
                raise AssertionError(f"brf_fast DeckTriGrid.pts_conflict diverged: rust={res_r} py={res_p}")
            return res_p
        return res_r
    return _pts_conflict_with_decks_py(
        pts, A, Bv, C, grid, cell=cell, strict_v=strict_v,
        fascia_edge=fascia_edge, hi_dz_edge=hi_dz_edge,
    )


def _relax_deck_edges_for_skin(c_d, l_d, r_d, el, er, z_d, bk=None):
    """Match deck()'s _relax_pinched_edge_z on outer slab edges (el, er) and linearly
    interpolate the corresponding carriageway edge heights (z_lc, z_rc) at (l_d, r_d)."""
    if bk is not None:
        zl = tilted(l_d, r_d, z_d, bk, el)
        zr = tilted(l_d, r_d, z_d, bk, er)
        z_lc = tilted(l_d, r_d, z_d, bk, l_d)
        z_rc = tilted(l_d, r_d, z_d, bk, r_d)
    else:
        zl = zr = z_lc = z_rc = np.asarray(z_d, np.float64)
    if c_d.get("tunnel"):
        return zl, zr, z_lc, z_rc, False
    # If build() extended (_reach_past) or densified (_densify_base_ends) this deck ribbon near a tile border,
    # evaluate relaxation on the original deck ribbon (matching deck() rg_* exactly) and interpolate the z-delta.
    rp_orig = c_d.get("_rp_orig")
    ds_orig = c_d.get("_ds_orig")
    if rp_orig is not None or ds_orig is not None:
        l0 = r0_xy = v0 = fz0 = c0 = None
        reach0 = 0.0
        if rp_orig is not None:
            r0 = c_d.get("_rp_r0")
            if r0 is None:
                r0s = ribbons([rp_orig])
                r0 = r0s[0] if r0s else None
            if r0 is not None and r0[5] is not None and len(r0[0]) >= 3:
                l0, r0_xy, v0, _m0, _ly0, fz0 = r0
                c0 = rp_orig
                reach0 = float(c_d.get("_rp_reach0", 0.0))
        elif ds_orig is not None:
            l0, r0_xy, v0, fz0, c0 = ds_orig
        if l0 is not None and len(l0) >= 3:
            lat0 = l0 - r0_xy
            u0 = lat0 / np.maximum(dnp.hypot(lat0[:, 0], lat0[:, 1]), 1e-9)[:, None]
            sl0, sr0 = _sheet_reach(c0, l0, r0_xy)
            rl0, rr0, cl0, cr0, _nl0, _nr0 = _slab_reach(c0, v0, None, sl0, sr0, PARAPET_W, l0, r0_xy)
            rl0, rr0, _cl0, _cr0 = _cop_reach(c0, rl0, rr0, cl0, cr0)
            el0 = l0 + u0 * np.maximum(0.0, _sheet_max(rl0, sl0))[:, None]
            er0 = r0_xy - u0 * np.maximum(0.0, _sheet_max(rr0, sr0))[:, None]
            bk0 = _bank_rows(c0, len(l0))
            z0 = np.asarray(fz0, np.float64)
            zl0, zr0, zlc0, zrc0, rel0 = _relax_deck_edges_for_skin(c0, l0, r0_xy, el0, er0, z0, bk=bk0)
            if not rel0:
                return zl, zr, z_lc, z_rc, False
            if bk0 is not None:
                zl0_raw = tilted(l0, r0_xy, z0, bk0, el0)
                zr0_raw = tilted(l0, r0_xy, z0, bk0, er0)
                zlc0_raw = tilted(l0, r0_xy, z0, bk0, l0)
                zrc0_raw = tilted(l0, r0_xy, z0, bk0, r0_xy)
            else:
                zl0_raw = zr0_raw = zlc0_raw = zrc0_raw = z0
            mid0_r = 0.5 * (l0 + r0_xy)
            mid_cr = 0.5 * (l_d + r_d)
            s0 = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid0_r, axis=0).T))]
            s_cur_raw = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid_cr, axis=0).T))]
            s_shift = _align_rp_orig_arc_shift(mid0_r, mid_cr, s0, s_cur_raw)
            s_cur = s_cur_raw - (s_shift if s_shift is not None else reach0)
            dzl = dnp.interp(s_cur, s0, zl0 - zl0_raw, left=0.0, right=0.0)
            dzr = dnp.interp(s_cur, s0, zr0 - zr0_raw, left=0.0, right=0.0)
            dzlc = dnp.interp(s_cur, s0, zlc0 - zlc0_raw, left=0.0, right=0.0)
            dzrc = dnp.interp(s_cur, s0, zrc0 - zrc0_raw, left=0.0, right=0.0)
            return zl + dzl, zr + dzr, z_lc + dzlc, z_rc + dzrc, True
    zl_r, rel_l = _relax_pinched_edge_z(el, zl, other_xy=er)
    zr_r, rel_r = _relax_pinched_edge_z(er, zr, other_xy=el)
    zl_r, zr_r, rel_cr = _relax_deck_crest_dihedral(
        el, er, zl_r, zr_r, max_cross_slope=(None if bk is not None else 0.03)
    )
    if not (rel_l or rel_r or rel_cr):
        return zl, zr, z_lc, z_rc, False
    span = el - er
    s2 = np.maximum((span * span).sum(1), 1e-12)
    tl = np.clip(((l_d - er) * span).sum(1) / s2, 0.0, 1.0)
    tr = np.clip(((r_d - er) * span).sum(1) / s2, 0.0, 1.0)
    z_lc_r = zr_r + tl * (zl_r - zr_r)
    z_rc_r = zr_r + tr * (zl_r - zr_r)
    return zl_r, zr_r, z_lc_r, z_rc_r, True


def _relaxed_deck_top_tris(rbc, ctx, junctions):
    """Collect upward deck top triangles (carriageway + parapet wings, lifted by DECK_SKIN + LIFT['base'])
    ONLY for non-tunnel fixed decks where deck()'s _relax_pinched_edge_z shifts the surface.
    Returns (A, B, C) or None when no deck in the tile is relaxed."""
    rb_dk = [
        (r, c) for r, c in rbc
        if r[5] is not None and c.get("deck") and r[4] == "base"
        and not c.get("tunnel") and not c.get("surface_ref") and len(r[0]) >= 3
    ]
    if not rb_dk:
        return None
    ctx_dk = [
        (r, c) for r, c in (ctx or ())
        if r[5] is not None and r[4] == "base" and not c.get("tunnel") and not c.get("surface_ref") and len(r[0]) >= 2
    ]
    dk_all = rb_dk + ctx_dk
    rb_meds = _median_gaps(rb_dk, dk_all, skip={n for n, (_r, c) in enumerate(rb_dk) if c.get("rch")})
    jfs = junctions or {}
    parts_a, parts_b, parts_c = [], [], []
    for n, ((l_d, r_d, v_d, _m_d, _ly_d, fz_d), c_d) in enumerate(rb_dk):
        af = jfs.get(c_d.get("fid"))
        if af is not None and callable(getattr(af, "at", None)):
            continue
        k = len(l_d)
        lat = l_d - r_d
        u = lat / np.maximum(dnp.hypot(lat[:, 0], lat[:, 1]), 1e-9)[:, None]
        sl, sr = _sheet_reach(c_d, l_d, r_d)
        rl, rr, _cl, _cr, _nl, _nr = _slab_reach(c_d, v_d, rb_meds[n], sl, sr, PARAPET_W, l_d, r_d)
        rl, rr, _cl, _cr = _cop_reach(c_d, rl, rr, _cl, _cr)
        el = l_d + u * np.maximum(0.0, _sheet_max(rl, sl))[:, None]
        er = r_d - u * np.maximum(0.0, _sheet_max(rr, sr))[:, None]
        z_d = np.asarray(fz_d, np.float64)
        el, er = _clamp_deck_reach_over_lower_decks(
            l_d, r_d, el, er, z_d, dk_all, dd=c_d.get("dd"), self_fid=c_d.get("fid")
        )
        bk = _bank_rows(c_d, k)
        zl_raw = tilted(l_d, r_d, z_d, bk, el) if bk is not None else z_d
        zr_raw = tilted(l_d, r_d, z_d, bk, er) if bk is not None else z_d
        zl, zr, z_lc, z_rc, changed = _relax_deck_edges_for_skin(c_d, l_d, r_d, el, er, z_d, bk=bk)
        if not changed:
            continue
        row_rel = (np.abs(zl - zl_raw) > 1e-4) | (np.abs(zr - zr_raw) > 1e-4)
        seg_rel = row_rel[:-1] | row_rel[1:]
        if not seg_rel.any():
            continue
        w_off = LIFT["base"] + DECK_SKIN + (NOSLAB_LIFT if c_d.get("noslab") else 0.0)
        El3 = np.c_[el, zl + w_off]
        Er3 = np.c_[er, zr + w_off]
        w_med = float(np.median(dnp.hypot(*(el[:, :2] - er[:, :2]).T)))
        n_w = max(1, int(math.ceil(w_med / 4.5)))
        cols = [El3]
        for j_w in range(1, n_w):
            t_w = j_w / n_w
            cols.append(El3 + t_w * (Er3 - El3))
        cols.append(Er3)
        for outer, inner in zip(cols[:-1], cols[1:]):
            parts_a.extend((outer[:-1][seg_rel], outer[:-1][seg_rel]))
            parts_b.extend((inner[:-1][seg_rel], inner[1:][seg_rel]))
            parts_c.extend((inner[1:][seg_rel], outer[1:][seg_rel]))
    if not parts_a:
        return None
    return np.concatenate(parts_a), np.concatenate(parts_b), np.concatenate(parts_c)


def _deck_slab_tris(P, T, M, FX, mats, rbc, ctx=(), junctions=None, wing_skin=False, include_wings=True,
                    gr_corrs=None, other_decks=None):
    """Collect upward deck slab top triangles (including MEDIAN_JOIN_M and PARAPET_W shelves) in frame ENU."""
    m_arr = np.asarray(M, np.int64)
    mark = np.array([LAYERS_OF_MAT.get(m) == {"mark"} or layer_of({"m": m}) == "mark" for m in mats], bool)[m_arr]
    no_bt = np.array([overlay_material(m) or ("sidewalk" in str(m).lower()) for m in mats], bool)[m_arr]
    bt = ~mark & ~no_bt & FX
    parts_a, parts_b, parts_c = [], [], []
    if bt.any():
        B, _ = _dedup_coplanar_upward_tris(P, T[bt], np.zeros(int(bt.sum()), np.int64), 0)
        if len(B):
            parts_a.append(P[B[:, 0]])
            parts_b.append(P[B[:, 1]])
            parts_c.append(P[B[:, 2]])
    ctx_abc = _ctx_deck_tris(ctx, junctions=junctions, gr_corrs=gr_corrs, other_decks=other_decks) if ctx else None
    if ctx_abc is not None:
        parts_a.append(ctx_abc[0])
        parts_b.append(ctx_abc[1])
        parts_c.append(ctx_abc[2])
    rb_dk = [
        (r, c) for r, c in rbc
        if r[5] is not None and r[4] == "base" and not c.get("tunnel") and not c.get("surface_ref") and len(r[0]) >= 2
    ]
    ctx_dk = [
        (r, c) for r, c in ctx
        if r[5] is not None and r[4] == "base" and not c.get("tunnel") and not c.get("surface_ref") and len(r[0]) >= 2
    ]
    dk_rb = (rb_dk + ctx_dk) if include_wings else []
    if dk_rb:
        rb_meds = (
            _median_gaps(rb_dk, dk_rb, skip={n for n, (_r, c) in enumerate(rb_dk) if c.get("rch")})
            if rb_dk
            else []
        )
        meds = list(rb_meds) + [None] * len(ctx_dk)
        jfs = junctions or {}
        for n, ((l_d, r_d, v_d, _m_d, _ly_d, fz_d), c_d) in enumerate(dk_rb):
            l_d, r_d = _smooth_trimmed_abut_notch(l_d, r_d)
            k = len(l_d)
            lat = l_d - r_d
            u = lat / np.maximum(dnp.hypot(lat[:, 0], lat[:, 1]), 1e-9)[:, None]
            sl, sr = _sheet_reach(c_d, l_d, r_d)
            rl, rr, _cl, _cr, _nl, _nr = _slab_reach(c_d, v_d, meds[n], sl, sr, PARAPET_W, l_d, r_d)
            rl, rr, _cl, _cr = _cop_reach(c_d, rl, rr, _cl, _cr)
            if c_d.get("n") is not None and c_d.get("w"):
                cn_raw = np.asarray(c_d["n"], np.float64)[:, :2]
                seg_c = np.diff(cn_raw, axis=0) if len(cn_raw) >= 2 else np.zeros((0, 2))
                kc = np.r_[True, dnp.hypot(seg_c[:, 0], seg_c[:, 1]) > 1e-6] if len(cn_raw) >= 2 else np.zeros(0, bool)
                cn_xy = cn_raw[kc] if len(cn_raw) >= 2 else cn_raw
                if len(cn_xy) >= 2:
                    a_c, b_c = cn_xy[:-1], cn_xy[1:]
                    ab_c = b_c - a_c
                    l2_c = np.maximum((ab_c * ab_c).sum(1), 1e-12)
                    t_l = np.clip(((l_d[:, None, :] - a_c[None, :, :]) * ab_c[None, :, :]).sum(2) / l2_c[None, :], 0.0, 1.0)
                    t_r = np.clip(((r_d[:, None, :] - a_c[None, :, :]) * ab_c[None, :, :]).sum(2) / l2_c[None, :], 0.0, 1.0)
                    dl_raw = dnp.hypot(*(l_d[:, None, :] - (a_c[None, :, :] + t_l[..., None] * ab_c[None, :, :])).transpose(2, 0, 1)).min(1)
                    dr_raw = dnp.hypot(*(r_d[:, None, :] - (a_c[None, :, :] + t_r[..., None] * ab_c[None, :, :])).transpose(2, 0, 1)).min(1)
                    ws_c = c_d.get("ws")
                    if ws_c is not None and len(ws_c) == len(cn_raw):
                        s_raw = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(cn_xy, axis=0).T))]
                        hw_raw = 0.5 * np.median(np.asarray(ws_c, np.float64))
                    else:
                        hw_raw = 0.5 * float(c_d["w"])
                    narrow_e = dnp.hypot(*(l_d - r_d).T) < (2.0 * hw_raw - 0.08)
                    trim_l_e = narrow_e & (dl_raw < (hw_raw - 0.08))
                    trim_r_e = narrow_e & (dr_raw < (hw_raw - 0.08))
                    if trim_l_e.any():
                        rl = np.where(trim_l_e, np.minimum(rl, 0.0), rl)
                        sl = np.where(trim_l_e, np.minimum(sl, 0.0), sl)
                    if trim_r_e.any():
                        rr = np.where(trim_r_e, np.minimum(rr, 0.0), rr)
                        sr = np.where(trim_r_e, np.minimum(sr, 0.0), sr)
            el = l_d + u * np.maximum(0.0, _sheet_max(rl, sl))[:, None]
            er = r_d - u * np.maximum(0.0, _sheet_max(rr, sr))[:, None]
            z_d = np.asarray(fz_d, np.float64)
            el, er = _clamp_deck_reach_over_lower_decks(
                l_d, r_d, el, er, z_d, dk_rb, dd=c_d.get("dd"), self_fid=c_d.get("fid")
            )
            el, er = _smooth_trimmed_abut_notch(el, er)
            af = jfs.get(c_d.get("fid"))
            has_at = af is not None and callable(getattr(af, "at", None))
            bk = _bank_rows(c_d, k) if not has_at else None
            if has_at:
                zl, zr, z_lc, z_rc = af.at(el), af.at(er), af.at(l_d), af.at(r_d)
            else:
                zl, zr, z_lc, z_rc, _ = _relax_deck_edges_for_skin(c_d, l_d, r_d, el, er, z_d, bk=bk)
            if wing_skin:
                w_off = LIFT["base"] + DECK_SKIN + (NOSLAB_LIFT if c_d.get("noslab") else 0.0)
                zl, zr, z_lc, z_rc = zl + w_off, zr + w_off, z_lc + w_off, z_rc + w_off
            El3, Er3, L3, R3 = np.c_[el, zl], np.c_[er, zr], np.c_[l_d, z_lc], np.c_[r_d, z_rc]
            for outer, inner in ((El3, L3), (R3, Er3)):
                parts_a.extend((outer[:-1], outer[:-1]))
                parts_b.extend((inner[:-1], inner[1:]))
                parts_c.extend((inner[1:], outer[1:]))
    if not parts_a:
        return None
    return np.concatenate(parts_a), np.concatenate(parts_b), np.concatenate(parts_c)


def _clip_tris_under_slabs(P, UV, T, M, cand_mask, A_sl, B_sl, C_sl, aux_tri=(), uvs2=None,
                           min_dz=0.018, max_dz=0.35, passes=2, min_e2=0.40, drop_any_v=False):
    """Subdivide and drop candidate triangles whose centroid lies min_dz..max_dz below any upward deck slab."""
    if not len(T) or not np.any(cand_mask):
        return P, UV, T, M, aux_tri, uvs2
    grid_sl = _build_deck_grid(A_sl, B_sl, C_sl, cell=2.0, pad=0.05)

    def _buried_mask_py(pts3):
        hit = np.zeros(len(pts3), dtype=bool)
        for pi in range(len(pts3)):
            vx, vy, vz = float(pts3[pi, 0]), float(pts3[pi, 1]), float(pts3[pi, 2])
            cand = grid_sl.get((int(math.floor(vx / 2.0)), int(math.floor(vy / 2.0))))
            if not cand:
                continue
            c = np.asarray(cand, np.int64)
            a, b, cc = A_sl[c], B_sl[c], C_sl[c]
            d = (b[:, 1] - cc[:, 1]) * (a[:, 0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (a[:, 1] - cc[:, 1])
            ok = np.abs(d) > 1e-12
            dd = np.where(ok, d, 1.0)
            l1 = ((b[:, 1] - cc[:, 1]) * (vx - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (vy - cc[:, 1])) / dd
            l2 = ((cc[:, 1] - a[:, 1]) * (vx - cc[:, 0]) + (a[:, 0] - cc[:, 0]) * (vy - cc[:, 1])) / dd
            l3 = 1.0 - l1 - l2
            inside = ok & (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
            if not inside.any():
                continue
            dz = (l1 * a[:, 2] + l2 * b[:, 2] + l3 * cc[:, 2])[inside] - vz
            if ((dz > min_dz) & (dz <= max_dz)).any():
                hit[pi] = True
        return hit

    def _buried_mask(pts3):
        _bb = _get_brf_bridge()
        _rg = getattr(grid_sl, "_rust_grid", None)
        if _rg is not None and _bb is not None and _bb.HAS_RUST and _bb.MODE != "off" and hasattr(_rg, "buried_mask"):
            hit_r = _rg.buried_mask(np.ascontiguousarray(pts3, np.float64), float(min_dz), float(max_dz))
            if _bb.MODE == "verify":
                hit_p = _buried_mask_py(pts3)
                if not np.array_equal(hit_r, hit_p):
                    raise AssertionError("brf_fast DeckTriGrid.buried_mask diverged from Python")
                return hit_p
            return hit_r
        return _buried_mask_py(pts3)

    tv0 = P[T]
    x_lo = np.floor(tv0[:, :, 0].min(axis=1) / 2.0).astype(np.int64)
    x_hi = np.floor(tv0[:, :, 0].max(axis=1) / 2.0).astype(np.int64)
    y_lo = np.floor(tv0[:, :, 1].min(axis=1) / 2.0).astype(np.int64)
    y_hi = np.floor(tv0[:, :, 1].max(axis=1) / 2.0).astype(np.int64)
    touch = np.zeros(len(T), dtype=bool)
    for ti in np.flatnonzero(cand_mask).tolist():
        if (x_hi[ti] - x_lo[ti]) > 32 or (y_hi[ti] - y_lo[ti]) > 32:
            touch[ti] = True
            continue
        for gx in range(int(x_lo[ti]), int(x_hi[ti]) + 1):
            for gy in range(int(y_lo[ti]), int(y_hi[ti]) + 1):
                if (gx, gy) in grid_sl:
                    touch[ti] = True
                    break
            if touch[ti]:
                break
    if not touch.any():
        return P, UV, T, M, aux_tri, uvs2
    safe_idx = np.flatnonzero(~touch)
    cand_T, cand_M = T[touch], M[touch]
    cand_aux = [arr[touch] for arr in aux_tri]
    fP, fUV = P.copy(), UV.copy()
    fUV2 = uvs2.copy() if uvs2 is not None else None
    for _pass in range(passes):
        if not len(cand_T):
            break
        uverts = np.unique(cand_T.ravel())
        vhit = np.zeros(len(fP), dtype=bool)
        vhit[uverts] = _buried_mask(fP[uverts])
        tv_c = fP[cand_T]
        chit = _buried_mask(tv_c.mean(axis=1))
        nh = vhit[cand_T].sum(axis=1) + chit.astype(np.int64)
        straddle = (nh > 0) & (nh < 4)
        if not straddle.any():
            break
        d01 = tv_c[:, 0, :2] - tv_c[:, 1, :2]
        d12 = tv_c[:, 1, :2] - tv_c[:, 2, :2]
        d20 = tv_c[:, 2, :2] - tv_c[:, 0, :2]
        e01, e12, e20 = (d01 * d01).sum(1), (d12 * d12).sum(1), (d20 * d20).sum(1)
        need = straddle & (np.maximum(e01, np.maximum(e12, e20)) > min_e2)
        if not need.any():
            break
        sub, m_sub = cand_T[need], cand_M[need]
        which = np.argmax(np.c_[e01[need], e12[need], e20[need]], axis=1)
        rr = np.arange(len(sub))
        a, b, c_v = sub[rr, which], sub[rr, (which + 1) % 3], sub[rr, (which + 2) % 3]
        m_idx = len(fP) + rr
        fP = np.vstack([fP, 0.5 * (fP[a] + fP[b])])
        fUV = np.vstack([fUV, 0.5 * (fUV[a] + fUV[b])])
        if fUV2 is not None:
            fUV2 = np.vstack([fUV2, 0.5 * (fUV2[a] + fUV2[b])])
        cand_T = np.vstack([cand_T[~need], np.c_[a, m_idx, c_v], np.c_[m_idx, b, c_v]])
        cand_M = np.concatenate([cand_M[~need], m_sub, m_sub])
        cand_aux = [np.concatenate([arr[~need], arr[need], arr[need]]) for arr in cand_aux]
    if len(cand_T):
        keep_c = ~_buried_mask(fP[cand_T].mean(axis=1))
        if drop_any_v:
            uv_f = np.unique(cand_T.ravel())
            vf = np.zeros(len(fP), dtype=bool)
            vf[uv_f] = _buried_mask(fP[uv_f])
            keep_c &= (vf[cand_T].sum(axis=1) == 0)
        cand_T, cand_M = cand_T[keep_c], cand_M[keep_c]
        cand_aux = [arr[keep_c] for arr in cand_aux]
    T_out = np.vstack([T[safe_idx], cand_T]) if len(cand_T) else T[safe_idx]
    M_out = np.concatenate([M[safe_idx], cand_M]) if len(cand_T) else M[safe_idx]
    aux_out = [
        (np.concatenate([arr[safe_idx], carr]) if len(cand_T) else arr[safe_idx])
        for arr, carr in zip(aux_tri, cand_aux)
    ]
    return fP, fUV, T_out, M_out, aux_out, fUV2


def _drop_post_asphalt_under_deck_band(P, T, M, cand_mask, A_sl, B_sl, C_sl,
                                       xy_pad=1.20, min_dz=0.65, max_dz=6.20):
    """Drop post-build plaza asphalt triangles within xy_pad of an upward deck slab and min_dz..max_dz below it."""
    if not len(T) or not np.any(cand_mask) or not len(A_sl):
        return T, M
    cell = 2.0
    grid_sl = _build_deck_grid(A_sl, B_sl, C_sl, cell=cell, pad=xy_pad + 0.05)
    if not grid_sl:
        return T, M
    pad2 = float(xy_pad) * float(xy_pad)
    ab_xy = (B_sl[:, :2] - A_sl[:, :2])
    bc_xy = (C_sl[:, :2] - B_sl[:, :2])
    ca_xy = (A_sl[:, :2] - C_sl[:, :2])
    ab_l2 = np.maximum((ab_xy * ab_xy).sum(1), 1e-12)
    bc_l2 = np.maximum((bc_xy * bc_xy).sum(1), 1e-12)
    ca_l2 = np.maximum((ca_xy * ca_xy).sum(1), 1e-12)

    def _hit_pts(pts3):
        hit = np.zeros(len(pts3), dtype=bool)
        for pi in range(len(pts3)):
            vx, vy, vz = float(pts3[pi, 0]), float(pts3[pi, 1]), float(pts3[pi, 2])
            cand = grid_sl.get((int(math.floor(vx / cell)), int(math.floor(vy / cell))))
            if not cand:
                continue
            c = np.asarray(cand, np.int64)
            a, b, cc = A_sl[c], B_sl[c], C_sl[c]
            d = (b[:, 1] - cc[:, 1]) * (a[:, 0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (a[:, 1] - cc[:, 1])
            ok = np.abs(d) > 1e-12
            dd = np.where(ok, d, 1.0)
            l1 = ((b[:, 1] - cc[:, 1]) * (vx - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (vy - cc[:, 1])) / dd
            l2 = ((cc[:, 1] - a[:, 1]) * (vx - cc[:, 0]) + (a[:, 0] - cc[:, 0]) * (vy - cc[:, 1])) / dd
            l3 = 1.0 - l1 - l2
            inside = ok & (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
            if inside.any():
                dz_in = (l1 * a[:, 2] + l2 * b[:, 2] + l3 * cc[:, 2])[inside] - vz
                if ((dz_in > min_dz) & (dz_in <= max_dz)).any():
                    hit[pi] = True
                    continue
            for p0, q0, pq, l2_e in ((a, b, ab_xy[c], ab_l2[c]),
                                     (b, cc, bc_xy[c], bc_l2[c]),
                                     (cc, a, ca_xy[c], ca_l2[c])):
                t_e = np.clip(((vx - p0[:, 0]) * pq[:, 0] + (vy - p0[:, 1]) * pq[:, 1]) / l2_e, 0.0, 1.0)
                ex = p0[:, 0] + t_e * pq[:, 0]
                ey = p0[:, 1] + t_e * pq[:, 1]
                d2 = (vx - ex) * (vx - ex) + (vy - ey) * (vy - ey)
                near = d2 <= pad2
                if near.any():
                    dz_e = (p0[:, 2] + t_e * (q0[:, 2] - p0[:, 2]))[near] - vz
                    if ((dz_e > min_dz) & (dz_e <= max_dz)).any():
                        hit[pi] = True
                        break
        return hit

    c_idx = np.flatnonzero(cand_mask)
    sub_T = T[c_idx]
    uverts = np.unique(sub_T.ravel())
    vhit = np.zeros(len(P), dtype=bool)
    vhit[uverts] = _hit_pts(P[uverts])
    chit = _hit_pts(P[sub_T].mean(axis=1))
    drop = chit | vhit[sub_T].any(axis=1)
    if not drop.any():
        return T, M
    keep = np.ones(len(T), dtype=bool)
    keep[c_idx[drop]] = False
    return T[keep], M[keep]


def _trim_ground_under_deck_slabs(P, UV, T, M, RI, FX, mats, rbc, ctx=(), junctions=None, slab_tris=None,
                                  gr_corrs=None, other_decks=None):
    """Clip and drop road/mark sub-triangles buried 0.018..0.35 m below any higher non-tunnel deck slab."""
    if not len(T):
        return P, UV, T, M, RI, FX
    if slab_tris is None:
        slab_tris = _deck_slab_tris(P, T, M, FX, mats, rbc, ctx=ctx, junctions=junctions,
                                    gr_corrs=gr_corrs, other_decks=other_decks)
    if slab_tris is None:
        return P, UV, T, M, RI, FX
    m_arr = np.asarray(M, np.int64)
    no_bt = np.array([overlay_material(m) or ("sidewalk" in str(m).lower()) for m in mats], bool)[m_arr]
    gnd_mask = (~no_bt) & (~FX)
    if gnd_mask.any():
        P, UV, T, M, (RI, FX), _uv2 = _clip_tris_under_slabs(
            P, UV, T, M, gnd_mask, slab_tris[0], slab_tris[1], slab_tris[2], aux_tri=(RI, FX)
        )
    # Fixed non-DECK_TOP skins (e.g. crossing road skins): clip only against main deck surfaces (not wings or sibling DECK_TOP).
    main_slabs = None
    fx_mask = (~np.array([overlay_material(m) or (m == DECK_TOP) or ("sidewalk" in str(m).lower()) for m in mats], bool)[np.asarray(M, np.int64)]) & FX
    if fx_mask.any():
        main_slabs = _deck_slab_tris(P, T, M, FX, mats, rbc, ctx=ctx, junctions=junctions, include_wings=False,
                                     gr_corrs=gr_corrs, other_decks=other_decks)
        if main_slabs is not None:
            P, UV, T, M, (RI, FX), _uv2 = _clip_tris_under_slabs(
                P, UV, T, M, fx_mask, main_slabs[0], main_slabs[1], main_slabs[2], aux_tri=(RI, FX)
            )
    # Also clip lower overlapping DECK_TOP skins genuinely buried 0.045..0.35 m under a higher merging deck slab.
    if DECK_TOP in mats and len(T):
        dt_mask = (np.asarray(M, np.int64) == mats.index(DECK_TOP)) & FX
        if dt_mask.any():
            if main_slabs is None:
                main_slabs = _deck_slab_tris(P, T, M, FX, mats, rbc, ctx=ctx, junctions=junctions, include_wings=False,
                                             gr_corrs=gr_corrs, other_decks=other_decks)
            if main_slabs is not None:
                P, UV, T, M, (RI, FX), _uv2 = _clip_tris_under_slabs(
                    P, UV, T, M, dt_mask, main_slabs[0], main_slabs[1], main_slabs[2], aux_tri=(RI, FX), min_dz=0.045
                )
    return P, UV, T, M, RI, FX


def _marks_on_decks(P, T, M, mats, fixed, cell=2.0, ctx=(), junctions=None, ot_abc=None, relaxed_abc=None,
                    gr_corrs=None, other_decks=None):
    """The markings on decks (triangles on fixed heights in a material only ever drawn in the "mark" layer) put on the
    deck surface drawn under them (fixed base triangles: the deck asphalt, retriangulated over a junction by
    _junction_surfaces), its height there + LIFT["mark"]; a marking triangle with a point off the deck surface (a line
    past a deck's end) left out, and draped ground markings conflicting within [-0.35, +0.55] m of a deck edge suppressed.
    (P, T, M, the triangles kept or None)."""
    ctx_abc = _ctx_deck_tris(ctx, junctions=junctions, gr_corrs=gr_corrs, other_decks=other_decks) if ctx else None
    if not len(T) or (not fixed.any() and ctx_abc is None and ot_abc is None):
        return P, T, M, None
    mark = np.array([LAYERS_OF_MAT.get(m) == {"mark"} or layer_of({"m": m}) == "mark" for m in mats], bool)[np.asarray(M, np.int64)]
    ot = mark & fixed
    dr_m = mark & ~fixed
    no_bt = np.array([overlay_material(m) or ("sidewalk" in str(m).lower()) for m in mats], bool)[np.asarray(M, np.int64)]
    bt = ~mark & ~no_bt & fixed
    if not (ot.any() or dr_m.any()) or (not bt.any() and ctx_abc is None and ot_abc is None):
        return P, T, M, None
    parts_a, parts_b, parts_c = [], [], []
    n_bt_tris = 0
    if bt.any():
        B, _ = _dedup_coplanar_upward_tris(P, T[bt], np.zeros(int(bt.sum()), np.int64), 0)
        if len(B):
            n_bt_tris = len(B)
            parts_a.append(P[B[:, 0]])
            parts_b.append(P[B[:, 1]])
            parts_c.append(P[B[:, 2]])
    if ctx_abc is not None:
        parts_a.append(ctx_abc[0])
        parts_b.append(ctx_abc[1])
        parts_c.append(ctx_abc[2])
    if not parts_a and ot_abc is None:
        return P, T, M, None
    A = Bv = C = grid = None
    if parts_a:
        A, Bv, C = np.concatenate(parts_a), np.concatenate(parts_b), np.concatenate(parts_c)
        grid = _build_deck_grid(A, Bv, C, cell=cell, pad=1.45)
    P = P.copy()
    keep = np.ones(len(T), bool)
    if ot_abc is not None:
        A_ot, B_ot, C_ot = ot_abc
        ot_grid = _build_deck_grid(A_ot, B_ot, C_ot, cell=cell, pad=1.45)
    elif A is not None:
        A_ot, B_ot, C_ot, ot_grid = A, Bv, C, grid
    else:
        A_ot = B_ot = C_ot = ot_grid = None
    if relaxed_abc is not None:
        A_rel, B_rel, C_rel = relaxed_abc
        rel_grid = _build_deck_grid(A_rel, B_rel, C_rel, cell=cell, pad=1.45)
    else:
        A_rel = B_rel = C_rel = rel_grid = None
    if ot.any():
        if ot_grid is None and rel_grid is None:
            keep &= ~ot
        else:
            hit = np.zeros(len(P), bool)
            snapped_rel = np.zeros(len(P), bool)
            for v in np.unique(T[ot].ravel()).tolist():
                x, y = float(P[v, 0]), float(P[v, 1])
                v_cell = (int(np.floor(x / cell)), int(np.floor(y / cell)))
                if rel_grid is not None:
                    rcand = rel_grid.get(v_cell)
                    if rcand:
                        rc = np.asarray(rcand)
                        ra, rb_, rcc = A_rel[rc], B_rel[rc], C_rel[rc]
                        rd = (rb_[:, 1] - rcc[:, 1]) * (ra[:, 0] - rcc[:, 0]) + (rcc[:, 0] - rb_[:, 0]) * (ra[:, 1] - rcc[:, 1])
                        rok = np.abs(rd) > 1e-12
                        rdd = np.where(rok, rd, 1.0)
                        rl1 = ((rb_[:, 1] - rcc[:, 1]) * (x - rcc[:, 0]) + (rcc[:, 0] - rb_[:, 0]) * (y - rcc[:, 1])) / rdd
                        rl2 = ((rcc[:, 1] - ra[:, 1]) * (x - rcc[:, 0]) + (ra[:, 0] - rcc[:, 0]) * (y - rcc[:, 1])) / rdd
                        rl3 = 1.0 - rl1 - rl2
                        r_in = rok & (rl1 >= -1e-6) & (rl2 >= -1e-6) & (rl3 >= -1e-6)
                        if r_in.any():
                            rz = (rl1 * ra[:, 2] + rl2 * rb_[:, 2] + rl3 * rcc[:, 2])[r_in]
                            best_r = int(np.argmin(np.abs(rz - P[v, 2])))
                            if abs(float(rz[best_r]) - float(P[v, 2])) <= 0.60:
                                P[v, 2] = float(rz[best_r]) + LIFT["mark"]
                                hit[v] = True
                                snapped_rel[v] = True
                                continue
                if grid is not None:
                    cand = grid.get(v_cell)
                    if not cand:
                        continue
                    c = np.asarray(cand, np.int64)
                    if n_bt_tris > 0:
                        c = c[c < n_bt_tris]
                        if not len(c):
                            continue
                    a, b, cc = A[c], Bv[c], C[c]
                elif ot_grid is not None:
                    cand = ot_grid.get(v_cell)
                    if not cand:
                        continue
                    c = np.asarray(cand, np.int64)
                    a, b, cc = A_ot[c], B_ot[c], C_ot[c]
                else:
                    continue
                d = (b[:, 1] - cc[:, 1]) * (a[:, 0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (a[:, 1] - cc[:, 1])
                ok = np.abs(d) > 1e-12
                dd = np.where(ok, d, 1.0)
                l1 = ((b[:, 1] - cc[:, 1]) * (x - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (y - cc[:, 1])) / dd
                l2 = ((cc[:, 1] - a[:, 1]) * (x - cc[:, 0]) + (a[:, 0] - cc[:, 0]) * (y - cc[:, 1])) / dd
                l3 = 1.0 - l1 - l2
                inside = ok & (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
                if not inside.any():
                    continue
                z = (l1 * a[:, 2] + l2 * b[:, 2] + l3 * cc[:, 2])[inside]
                near_z = z[np.abs(z - float(P[v, 2])) <= 0.20]
                if not len(near_z):
                    continue
                P[v, 2] = float(np.max(near_z)) + LIFT["mark"]     # (uppermost same-level deck surface)
                hit[v] = True
            keep &= ~ot | hit[T].all(1)     # (a triangle reaching past the deck's edge or end left out whole)
            for ti in np.flatnonzero(ot & keep).tolist():
                tv_ot = P[T[ti]]
                mc = tv_ot.mean(axis=0)
                use_rel = (rel_grid is not None) and bool(snapped_rel[T[ti]].any())
                chk_A, chk_B, chk_C, chk_grid = (A_rel, B_rel, C_rel, rel_grid) if use_rel else (A_ot, B_ot, C_ot, ot_grid)
                if chk_grid is None:
                    keep[ti] = False
                    continue
                drop_ti = False
                for pt_idx, pt in enumerate((mc, tv_ot[0], tv_ot[1], tv_ot[2])):
                    cand = chk_grid.get((int(np.floor(pt[0] / cell)), int(np.floor(pt[1] / cell))))
                    if not cand:
                        if pt_idx == 0:
                            drop_ti = True
                            break
                        continue
                    c = np.asarray(cand)
                    a, b, cc = chk_A[c], chk_B[c], chk_C[c]
                    d = (b[:, 1] - cc[:, 1]) * (a[:, 0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (a[:, 1] - cc[:, 1])
                    ok = np.abs(d) > 1e-12
                    dd = np.where(ok, d, 1.0)
                    l1 = ((b[:, 1] - cc[:, 1]) * (pt[0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (pt[1] - cc[:, 1])) / dd
                    l2 = ((cc[:, 1] - a[:, 1]) * (pt[0] - cc[:, 0]) + (a[:, 0] - cc[:, 0]) * (pt[1] - cc[:, 1])) / dd
                    l3 = 1.0 - l1 - l2
                    inside = ok & (l1 >= -1e-5) & (l2 >= -1e-5) & (l3 >= -1e-5)
                    if not inside.any():
                        if pt_idx == 0:
                            drop_ti = True
                            break
                        continue
                    zc_bt = (l1 * a[:, 2] + l2 * b[:, 2] + l3 * cc[:, 2])[inside]
                    over_dz = zc_bt - float(pt[2])
                    if pt_idx == 0:
                        dz_c = float(pt[2]) - float(zc_bt[np.argmin(np.abs(zc_bt - pt[2]))])
                        if dz_c < -0.012 or dz_c > 0.048 or ((over_dz > 0.015) & (over_dz <= 2.20)).any():
                            drop_ti = True
                            break
                    elif ((over_dz > 0.025) & (over_dz <= 2.20)).any():
                        drop_ti = True
                        break
                if drop_ti:
                    keep[ti] = False
    if dr_m.any() and (grid is not None or ot_grid is not None):
        dr_base_cache = [None]

        def _has_draped_road_under(px, py, pz):
            if dr_base_cache[0] is None:
                dr_base = (~mark) & (~no_bt) & (~fixed)
                if dr_base.any():
                    bt_dr = T[dr_base]
                    dA, dB, dC = P[bt_dr[:, 0]], P[bt_dr[:, 1]], P[bt_dr[:, 2]]
                    dr_base_cache[0] = (dA, dB, dC, _build_deck_grid(dA, dB, dC, cell=cell, pad=0.25))
                else:
                    dr_base_cache[0] = ()
            pack = dr_base_cache[0]
            if not pack:
                return False
            rA, rB, rC, rgrid = pack
            rcand = rgrid.get((int(np.floor(px / cell)), int(np.floor(py / cell))))
            if not rcand:
                return False
            rc = np.asarray(rcand, np.int64)
            ra, rb_, rcc = rA[rc], rB[rc], rC[rc]
            rd = (rb_[:, 1] - rcc[:, 1]) * (ra[:, 0] - rcc[:, 0]) + (rcc[:, 0] - rb_[:, 0]) * (ra[:, 1] - rcc[:, 1])
            rok = np.abs(rd) > 1e-12
            rdd = np.where(rok, rd, 1.0)
            rl1 = ((rb_[:, 1] - rcc[:, 1]) * (px - rcc[:, 0]) + (rcc[:, 0] - rb_[:, 0]) * (py - rcc[:, 1])) / rdd
            rl2 = ((rcc[:, 1] - ra[:, 1]) * (px - rcc[:, 0]) + (ra[:, 0] - rcc[:, 0]) * (py - rcc[:, 1])) / rdd
            rl3 = 1.0 - rl1 - rl2
            r_in = rok & (rl1 >= -0.05) & (rl2 >= -0.05) & (rl3 >= -0.05)
            if not r_in.any():
                return False
            rz = (rl1 * ra[:, 2] + rl2 * rb_[:, 2] + rl3 * rcc[:, 2])[r_in]
            return bool((np.abs(rz - pz) <= 0.30).any())

        deck_checks = []
        if grid is not None:
            deck_checks.append((A, Bv, C, grid))
        if ot_grid is not None and ot_grid is not grid:
            deck_checks.append((A_ot, B_ot, C_ot, ot_grid))
        for ti in np.flatnonzero(dr_m).tolist():
            tv_m = P[T[ti]]
            mc = tv_m.mean(axis=0)
            conflict = False
            cr_m = np.cross(tv_m[1] - tv_m[0], tv_m[2] - tv_m[0])
            ln_m = float(dnp.norm(cr_m))
            nz_m = abs(float(cr_m[2]) / ln_m) if ln_m > 1e-12 else 1.0
            max_ev = max(
                float(dnp.hypot(*(tv_m[1, :2] - tv_m[0, :2]))),
                float(dnp.hypot(*(tv_m[2, :2] - tv_m[1, :2]))),
                float(dnp.hypot(*(tv_m[0, :2] - tv_m[2, :2]))),
            )
            m_pts = (
                tv_m[0],
                tv_m[1],
                tv_m[2],
                0.5 * (tv_m[0] + tv_m[1]),
                0.5 * (tv_m[1] + tv_m[2]),
                0.5 * (tv_m[2] + tv_m[0]),
                0.25 * tv_m[0] + 0.75 * tv_m[1],
                0.75 * tv_m[0] + 0.25 * tv_m[1],
                0.25 * tv_m[1] + 0.75 * tv_m[2],
                0.75 * tv_m[1] + 0.25 * tv_m[2],
                0.25 * tv_m[2] + 0.75 * tv_m[0],
                0.75 * tv_m[2] + 0.25 * tv_m[0],
            )
            mc_cell = (int(np.floor(mc[0] / cell)), int(np.floor(mc[1] / cell)))
            for d_A, d_B, d_C, d_grid in deck_checks:
                is_ot_only = (d_grid is ot_grid and d_grid is not grid)
                # For widened ot_abc deck-wing slabs, require a genuine vertical collision rather than
                # flush-coplanar strict_v suppression so ground markings across low abutments stay intact.
                dz_lo = -0.025 if is_ot_only else -0.008
                cand = d_grid.get(mc_cell)
                if cand:
                    c = np.asarray(cand)
                    a, b, cc = d_A[c], d_B[c], d_C[c]
                    d = (b[:, 1] - cc[:, 1]) * (a[:, 0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (a[:, 1] - cc[:, 1])
                    ok = np.abs(d) > 1e-12
                    dd = np.where(ok, d, 1.0)
                    l1 = ((b[:, 1] - cc[:, 1]) * (mc[0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (mc[1] - cc[:, 1])) / dd
                    l2 = ((cc[:, 1] - a[:, 1]) * (mc[0] - cc[:, 0]) + (a[:, 0] - cc[:, 0]) * (mc[1] - cc[:, 1])) / dd
                    l3 = 1.0 - l1 - l2
                    inside = ok & (l1 >= -0.05) & (l2 >= -0.05) & (l3 >= -0.05)
                    if inside.any():
                        z_in = (l1 * a[:, 2] + l2 * b[:, 2] + l3 * cc[:, 2])[inside]
                        dz_in = mc[2] - z_in
                        # Drop draped marks conflicting near the deck top, trapped inside slab/girder depth (-2.20 m),
                        # climbing steep abutment slopes (nz < 0.88) inside < 2.84 m clearance, or hanging as orphan
                        # markings on bare under-deck terrain (< 6.95 m below deck with no draped road beneath,
                        # covering the full 6.00 m underpass clearance plus girder depth).
                        if (((dz_in >= -2.20) & (dz_in <= 0.55) & ((dz_in < dz_lo) | (dz_in > 0.045))).any()
                                or ((nz_m < 0.88) & (dz_in >= -2.84) & (dz_in < dz_lo)).any()
                                or (((dz_in >= -6.95) & (dz_in < -2.20)).any()
                                    and not _has_draped_road_under(float(mc[0]), float(mc[1]), float(mc[2])))):
                            conflict = True
                            break
                if is_ot_only and max_ev <= 1.55:
                    v_in_ot = 0
                    for qv in (tv_m[0], tv_m[1], tv_m[2]):
                        cand_v = d_grid.get((int(np.floor(qv[0] / cell)), int(np.floor(qv[1] / cell))))
                        if not cand_v:
                            continue
                        cv = np.asarray(cand_v, np.int64)
                        av, bv, ccv = d_A[cv], d_B[cv], d_C[cv]
                        dv = (bv[:, 1] - ccv[:, 1]) * (av[:, 0] - ccv[:, 0]) + (ccv[:, 0] - bv[:, 0]) * (av[:, 1] - ccv[:, 1])
                        okv = np.abs(dv) > 1e-12
                        ddv = np.where(okv, dv, 1.0)
                        l1v = ((bv[:, 1] - ccv[:, 1]) * (qv[0] - ccv[:, 0]) + (ccv[:, 0] - bv[:, 0]) * (qv[1] - ccv[:, 1])) / ddv
                        l2v = ((ccv[:, 1] - av[:, 1]) * (qv[0] - ccv[:, 0]) + (av[:, 0] - ccv[:, 0]) * (qv[1] - ccv[:, 1])) / ddv
                        l3v = 1.0 - l1v - l2v
                        inv = okv & (l1v >= -1e-4) & (l2v >= -1e-4) & (l3v >= -1e-4)
                        if inv.any():
                            vdz = qv[2] - (l1v * av[:, 2] + l2v * bv[:, 2] + l3v * ccv[:, 2])[inv]
                            if ((vdz >= -2.20) & (vdz <= 0.55)).any():
                                v_in_ot += 1
                    if 1 <= v_in_ot <= 2:
                        conflict = True
                        break
                if _pts_conflict_with_decks(
                    (*m_pts, mc), d_A, d_B, d_C, d_grid, cell=cell,
                    strict_v=(False if is_ot_only else (max_ev <= 1.55)),
                    fascia_edge=(nz_m < 0.90),
                ):
                    conflict = True
                    break
                if (not _has_draped_road_under(float(mc[0]), float(mc[1]), float(mc[2]))
                        and _pts_conflict_with_decks(
                            (*m_pts, mc), d_A, d_B, d_C, d_grid, cell=cell,
                            strict_v=False, fascia_edge=(nz_m < 0.90), hi_dz_edge=0.045,
                        )):
                    conflict = True
                    break
            if conflict:
                keep[ti] = False
    if keep.all():
        return P, T, M, None
    return P, T[keep], np.asarray(M)[keep], keep


OVERLAY_DECK_END_M = 0.05  # m an overlay on a deck may reach past the end of the deck surface it is painted on


def _overlays_on_decks(rbc):
    """The overlays (markings, layer != "base") on a deck follow the deck surface they are painted on and stop at
    its end (the user, 2026-11-07: a lane line's own fixed heights, knotted elsewhere than its deck's, rode up to
    4 cm over the asphalt and on past the deck's end 0.3 m over the ground, Pittsburgh 40.443,-79.9928): each of
    their cross sections takes the height of the nearest point of its fid's base deck ribbons' centre line, and the
    sections whose nearest point is past an end of that line are left out (the ribbon cut to its longest run on the
    deck). Ribbons on the ground and decks' own surfaces as they were."""
    base = {}
    for r, c in rbc:
        if r[5] is not None and r[4] == "base" and c.get("deck"):
            mid = (np.asarray(r[0]) + np.asarray(r[1])) * 0.5
            hw = dnp.hypot(*(np.asarray(r[0]) - np.asarray(r[1])).T) * 0.5
            entry = (np.c_[mid, np.asarray(r[5], np.float64)], hw)
            bk = _bank_rows(c, len(mid))
            if bk is not None:              # (roadshape: a banked deck's tilt, for the markings on it)
                entry = entry + (bk,)
            base.setdefault(c.get("fid"), []).append(entry)
    if not base:
        return rbc
    out = []
    for r, c in rbc:
        left, right, v, m, layer, z = r
        # (its own road's deck; a line of another way painted over a deck: any deck under it)
        lines = base.get(c.get("fid")) or [x for v_ in base.values() for x in v_]
        if z is None or layer == "base" or not lines or len(left) < 2:
            out.append((r, c))
            continue
        mid = (np.asarray(left) + np.asarray(right)) * 0.5
        bz = np.full(len(mid), np.nan)
        bd = np.full(len(mid), np.inf)
        own = c.get("fid") in base
        for ln, hw, *bkl in lines:
            if len(ln) < 2:
                continue
            a, b = ln[:-1, :2], ln[1:, :2]
            ab = b - a
            L2 = np.maximum((ab * ab).sum(1), 1e-12)
            t = ((mid[:, None, :] - a[None]) * ab[None]).sum(2) / L2[None]
            tc = np.clip(t, 0.0, 1.0)
            q = a[None] + tc[..., None] * ab[None]
            d = dnp.hypot(*(mid[:, None, :] - q).transpose(2, 0, 1))
            j = np.argmin(d, 1)
            k = np.arange(len(mid))
            # past an end: beyond the line's first or last segment by more than OVERLAY_DECK_END_M
            seg_len = np.sqrt(L2[j])
            past = ((j == 0) & (t[k, j] * seg_len < -OVERLAY_DECK_END_M)) |                    ((j == len(ab) - 1) & ((t[k, j] - 1.0) * seg_len > OVERLAY_DECK_END_M))
            zz = ln[j, 2] + tc[k, j] * (ln[j + 1, 2] - ln[j, 2])
            if bkl:                             # (on a banked deck: its tilt at the section's offset)
                bk = bkl[0]
                off = (ab[j, 0] * (mid[:, 1] - a[j, 1]) - ab[j, 1] * (mid[:, 0] - a[j, 0])) / seg_len
                zz = zz + (bk[j] + tc[k, j] * (bk[j + 1] - bk[j])) * off
            wide = np.maximum(hw[j], hw[np.minimum(j + 1, len(hw) - 1)]) + OVERLAY_DECK_END_M
            better = (d[k, j] < bd) & ~past & (d[k, j] <= wide)      # (on the deck surface as drawn: within its half width)
            bz[better], bd[better] = zz[better], d[k, j][better]
        on = np.isfinite(bz)
        if on.all():
            out.append(((left, right, v, m, layer, bz), c))
            continue
        # the longest run of sections on the deck
        best, run, s0 = (0, 0), 0, 0
        for i, f in enumerate(np.r_[on, False]):
            if f:
                if run == 0:
                    s0 = i
                run += 1
            else:
                if run > best[1] - best[0]:
                    best = (s0, s0 + run)
                run = 0
        a_, b_ = best
        if b_ - a_ >= 2:
            out.append(((left[a_:b_], right[a_:b_], v[a_:b_], m, layer, bz[a_:b_]), c))
    return out


def _trim_decks_by_rch(rbc):
    """Pull base deck ribbons inward where negative c['rch'] narrows the deck slab so roadmesh.build() matches deck().
    Returns (updated rbc, set of fid strings whose deck edges were pulled inward)."""
    out = []
    trimmed = set()
    for r, c in rbc:
        left, right, v, m, layer, z = r
        rc = c.get("rch")
        if z is not None and layer == "base" and c.get("deck") and rc and len(left) >= 2:
            raw_n = c.get("n")
            raw_st = rc.get("st")
            nodes = np.asarray(raw_n if raw_n is not None else (), np.float64)
            st = np.asarray(raw_st if raw_st is not None else (), np.float64)
            if len(nodes) == len(st) and len(nodes) >= 2:
                rl, rr, *_ = _slab_reach(
                    c, v, None, np.zeros(len(left)), np.zeros(len(left)),
                    dnp.hypot(*(np.asarray(left) - np.asarray(right)).T), left, right)
            elif len(st) >= 2:
                s_v = np.asarray(v, np.float64) * float(c.get("tl") or 10.0)
                s = st[0] + (s_v - s_v[0]) * ((st[-1] - st[0]) / max(float(s_v[-1] - s_v[0]), 1e-6))
                S = np.asarray(rc["s"], np.float64)
                rl = dnp.interp(s, S, np.asarray(rc["l"], np.float64))
                rr = dnp.interp(s, S, np.asarray(rc["r"], np.float64))
            else:
                out.append((r, c))
                continue
            in_l = np.maximum(0.0, -np.asarray(rl, np.float64))
            in_r = np.maximum(0.0, -np.asarray(rr, np.float64))
            if float(in_l.max()) > 1e-4 or float(in_r.max()) > 1e-4:
                span = np.asarray(right, np.float64) - np.asarray(left, np.float64)
                w = np.maximum(dnp.hypot(span[:, 0], span[:, 1]), 1e-6)
                u = span / w[:, None]
                cap = np.maximum(w - 0.2, 0.0)
                tot = in_l + in_r
                sc = np.where(tot > cap, cap / np.maximum(tot, 1e-9), 1.0)
                left = np.asarray(left, np.float64) + u * (in_l * sc)[:, None]
                right = np.asarray(right, np.float64) - u * (in_r * sc)[:, None]
                r = (left, right, v, m, layer, z)
                if c.get("fid") is not None:
                    trimmed.add(c.get("fid"))
        out.append((r, c))
    return out, trimmed


def _trimmed_deck_fids(pre_rbc, post_rbc, tol=1e-4):
    """Return deck fid values whose base ribbon edges moved by more than tol or changed shape across trimming."""
    def _sig(rbc):
        by_fid = {}
        for r, c in rbc:
            if r[5] is not None and r[4] == "base" and c.get("deck") and c.get("fid") is not None:
                by_fid.setdefault(c.get("fid"), []).append((np.asarray(r[0], np.float64), np.asarray(r[1], np.float64)))
        return by_fid

    before = _sig(pre_rbc)
    after = _sig(post_rbc)
    trimmed = set()
    for fid, la in before.items():
        lb = after.get(fid)
        if lb is None or len(la) != len(lb):
            trimmed.add(fid)
            continue
        for (l0, r0), (l1, r1) in zip(la, lb):
            if l0.shape != l1.shape or r0.shape != r1.shape:
                trimmed.add(fid)
                break
            if len(l0) and (
                float(dnp.hypot(*(l1 - l0).T).max()) > tol
                or float(dnp.hypot(*(r1 - r0).T).max()) > tol
            ):
                trimmed.add(fid)
                break
    return trimmed


def _clip_marks_to_decks(rbc, fids):
    """Trim longitudinal line markings on decks whose edges were pulled inward by rch or overlap trimming so
    markings do not overhang the narrowed deck asphalt."""
    if not fids:
        return rbc
    base_geom = {}
    for r, c in rbc:
        if r[5] is not None and r[4] == "base" and c.get("deck") and c.get("fid") in fids and len(r[0]) >= 2:
            mid = (np.asarray(r[0], np.float64) + np.asarray(r[1], np.float64)) * 0.5
            hw = dnp.hypot(*(np.asarray(r[0], np.float64) - np.asarray(r[1], np.float64)).T) * 0.5
            base_geom.setdefault(c.get("fid"), []).append((mid, hw))
    if not base_geom:
        return rbc
    out = []
    for r, c in rbc:
        left, right, v, m, layer, z = r
        lines = base_geom.get(c.get("fid"))
        if z is None or layer != "mark" or not str(m).startswith("line_") or not lines or len(left) < 2:
            out.append((r, c))
            continue
        L = np.asarray(left, np.float64)
        R = np.asarray(right, np.float64)
        mid = 0.5 * (L + R)
        keep = np.ones(len(mid), bool)
        for idx_k in range(len(mid)):
            best_d = float("inf")
            best_ok = True
            for bmid, bhw in lines:
                a, b_ = bmid[:-1], bmid[1:]
                ab = b_ - a
                l2 = np.maximum((ab * ab).sum(1), 1e-12)
                t = np.clip(((mid[idx_k] - a) * ab).sum(1) / l2, 0.0, 1.0)
                q = a + t[:, None] * ab
                dd = dnp.hypot(*(mid[idx_k] - q).T)
                j = int(np.argmin(dd))
                if dd[j] < best_d:
                    best_d = float(dd[j])
                    sl = float(np.sqrt(l2[j]))
                    tx, ty = ab[j, 0] / sl, ab[j, 1] / sl
                    bw_j = bhw[j] + t[j] * (bhw[j + 1] - bhw[j])
                    dl = abs((L[idx_k, 0] - q[j, 0]) * (-ty) + (L[idx_k, 1] - q[j, 1]) * tx)
                    dr = abs((R[idx_k, 0] - q[j, 0]) * (-ty) + (R[idx_k, 1] - q[j, 1]) * tx)
                    best_ok = (max(dl, dr) <= bw_j + 0.02)
            keep[idx_k] = best_ok
        if keep.all():
            out.append((r, c))
            continue
        run_s = None
        for i_k, fl in enumerate(np.r_[keep, False]):
            if fl and run_s is None:
                run_s = i_k
            elif not fl and run_s is not None:
                if i_k - run_s >= 2:
                    out.append(((left[run_s:i_k], right[run_s:i_k], v[run_s:i_k], m, layer, z[run_s:i_k]), c))
                run_s = None
    return out


def _weld_clamp(left, right, e):
    """A ground ribbon's end row welded to a deck end (build): its other rows clamped to that end line
    (clamp_to_end). In place."""
    d = left[e] - right[e]
    ln = float(dnp.hypot(d[0], d[1]))
    if ln <= 1e-9:
        return
    clamp_to_end((left + right) * 0.5, left, right, e, (left[e] + right[e]) * 0.5, d / ln)


def _f64_pairs(rs):
    """Every ribbon of rs (left, right, ...) a float64 (k, 2) pair (its rows batched as one array: the same numbers)."""
    return all(type(a) is np.ndarray and a.dtype == np.float64 and a.ndim == 2 and a.shape[1] == 2
               for r in rs for a in (r[0], r[1]))


def _to_points(ab, m):
    """The distances (len(m), len(ab)) from each point of m to each of ab, a row each, in one call."""
    return dnp.hypot(ab[None, :, 0] - m[:, None, 0], ab[None, :, 1] - m[:, None, 1])


_TO_POINTS_MAX = 1 << 16                        # (distances a _to_points call takes at most: a bounded buffer)


def _chunks(n, ab):
    step = max(1, _TO_POINTS_MAX // max(len(ab), 1))
    return ((a, min(a + step, n)) for a in range(0, n, step))


def _end_rows(rs, ab):
    """build's ground ribbons rs, one (first point's mid distances to the deck ends ab, last point's, first point's
    width, last's) after another, in rs's order (a call per quantity for a chunk of ribbons); None without them or
    with a pair not float64 (k, 2) (a call each)."""
    if not rs or not _f64_pairs(rs):
        return None

    def rows():
        for a, b in _chunks(len(rs), ab):
            l0, r0 = np.array([r[0][0] for r in rs[a:b]]), np.array([r[1][0] for r in rs[a:b]])
            l1, r1 = np.array([r[0][-1] for r in rs[a:b]]), np.array([r[1][-1] for r in rs[a:b]])
            yield from zip(_to_points(ab, (l0 + r0) * 0.5), _to_points(ab, (l1 + r1) * 0.5),
                           dnp.hypot(*(l0 - r0).T).tolist(), dnp.hypot(*(l1 - r1).T).tolist())
    return rows()


def _ground_runs(rs, ab):
    """build's ground ribbons rs, one (lengths along the mid line from its start, its start's distance to the nearest
    deck end of ab, its end's) after another in rs's order (a call per quantity for a chunk of ribbons); None as
    _end_rows."""
    if not rs or not _f64_pairs(rs):
        return None

    def runs():
        for a, b in _chunks(len(rs), ab):
            part = rs[a:b]
            lens = [len(r[0]) for r in part]
            mid = (np.concatenate([r[0] for r in part]) + np.concatenate([r[1] for r in part])) * 0.5
            ends = np.cumsum(lens)
            starts = ends - lens
            inner = np.ones(len(mid), bool)     # (each ribbon's own legs only: none from one ribbon to the next)
            inner[starts] = False
            legs = np.flatnonzero(inner)
            d = mid[legs] - mid[legs - 1]
            seg = dnp.hypot(d[:, 0], d[:, 1])
            d0, d1 = _to_points(ab, mid[starts]).min(1), _to_points(ab, mid[ends - 1]).min(1)
            for i, (s0, s1, x0, x1) in enumerate(zip(starts.tolist(), ends.tolist(), d0, d1)):
                yield np.r_[0.0, np.cumsum(seg[s0 - i:s1 - i - 1])], x0, x1
    return runs()


def _slice_ribbon_arc(left, right, v, fz, s, a, b):
    """Interpolate a sub-ribbon over arc-length interval [a, b] (0 <= a < b <= s[-1])."""
    a = max(0.0, float(a))
    b = min(float(s[-1]), float(b))
    if b - a <= 1e-4:
        return None
    inner = s[(s > a + 1e-4) & (s < b - 1e-4)]
    at = np.r_[a, inner, b]
    nl = np.c_[dnp.interp(at, s, left[:, 0]), dnp.interp(at, s, left[:, 1])]
    nr = np.c_[dnp.interp(at, s, right[:, 0]), dnp.interp(at, s, right[:, 1])]
    nv = dnp.interp(at, s, v)
    nfz = dnp.interp(at, s, fz) if fz is not None else None
    return nl, nr, nv, nfz


def _weld_collinear_deck_ribbons(rbc, junctions=()):
    """Weld collinear non-tunnel deck base ribbons meeting within 2.2 m XY and 1.25 m Z by feathering the lower end UP."""
    if len(rbc) < 2:
        return list(rbc)
    out = []
    for r, c in rbc:
        l, rr, v, m, ly, fz = r
        out.append(((l.copy(), rr.copy(), v.copy(), m, ly, fz.copy() if fz is not None else None), c))
    ends = []
    for idx, (r, c) in enumerate(out):
        l, rr, _v, _m, ly, fz = r
        if fz is None or ly != "base" or c.get("tunnel") or c.get("fid") in junctions or len(l) < 2:
            continue
        mid = 0.5 * (l + rr)
        for e in (0, -1):
            if (e == 0 and c.get("ct0") is not None) or (e == -1 and c.get("ct1") is not None):
                continue
            nb = min(3, len(mid) - 1) if e == 0 else max(-4, -len(mid))
            du = mid[e] - mid[nb]
            dn = float(dnp.hypot(du[0], du[1]))
            if dn <= 1e-6:
                continue
            w_e = float(dnp.hypot(*(l[e] - rr[e])))
            ends.append((idx, e, mid[e].copy(), du / dn, float(fz[e]), w_e))
    if len(ends) < 2:
        return out
    cands = []
    for ia in range(len(ends)):
        idx_a, ea, pa, ua, za, wa = ends[ia]
        for ib in range(ia + 1, len(ends)):
            idx_b, eb, pb, ub, zb, wb = ends[ib]
            if idx_a == idx_b:
                continue
            dp = pb - pa
            d_xy = float(dnp.hypot(dp[0], dp[1]))
            if d_xy > 1.50 or abs(za - zb) > 1.25:
                continue
            dot_u = float(ua[0] * ub[0] + ua[1] * ub[1])
            if dot_u > -0.90:
                continue
            lat_off = abs(-float(dp[0]) * float(ua[1]) + float(dp[1]) * float(ua[0]))
            if lat_off > 0.28:
                continue
            w_rat = wb / max(wa, 1e-6)
            if w_rat < 0.82 or w_rat > 1.22:
                continue
            cands.append((d_xy, abs(za - zb), ia, ib))
    cands.sort(key=lambda x: (x[0], x[1]))
    used = set()
    lifts = []
    for _d, _dz, ia, ib in cands:
        idx_a, ea, pa, ua, za, _wa = ends[ia]
        idx_b, eb, pb, _ub, zb, _wb = ends[ib]
        if (idx_a, ea) in used or (idx_b, eb) in used:
            continue
        used.add((idx_a, ea))
        used.add((idx_b, eb))
        (la, ra, va, ma, lya, fza), ca = out[idx_a]
        (lb, rb_, vb, mb, lyb, fzb), cb = out[idx_b]
        d_same = float(dnp.hypot(*(la[ea] - lb[eb])) + dnp.hypot(*(ra[ea] - rb_[eb])))
        d_flip = float(dnp.hypot(*(la[ea] - rb_[eb])) + dnp.hypot(*(ra[ea] - lb[eb])))
        if d_same <= d_flip:
            l_sh, r_sh = 0.5 * (la[ea] + lb[eb]), 0.5 * (ra[ea] + rb_[eb])
            la[ea], ra[ea] = l_sh, r_sh
            lb[eb], rb_[eb] = l_sh.copy(), r_sh.copy()
        else:
            l_sh, r_sh = 0.5 * (la[ea] + rb_[eb]), 0.5 * (ra[ea] + lb[eb])
            la[ea], ra[ea] = l_sh, r_sh
            lb[eb], rb_[eb] = r_sh.copy(), l_sh.copy()
        z_sh = max(float(fza[ea]), float(fzb[eb]))
        for idx_x, ex, lx, rx, fzx, cx in ((idx_a, ea, la, ra, fza, ca), (idx_b, eb, lb, rb_, fzb, cb)):
            dz_up = z_sh - float(fzx[ex])
            if dz_up > 1e-6:
                mid_x = 0.5 * (lx + rx)
                seg_x = dnp.hypot(*np.diff(mid_x, axis=0).T)
                s_x = np.r_[0.0, np.cumsum(seg_x)]
                dist_e = s_x if ex == 0 else (s_x[-1] - s_x)
                r_len = max(3.5, min(14.0, 0.65 * max(float(s_x[-1]), 1e-3)))
                t0 = np.clip(1.0 - dist_e / r_len, 0.0, 1.0)
                fzx += dz_up * t0 * t0 * (3.0 - 2.0 * t0)
                fzx[ex] = z_sh
                lifts.append((cx.get("fid"), mid_x[ex].copy(), dz_up, r_len))
            else:
                fzx[ex] = z_sh
        out[idx_a] = ((la, ra, va, ma, lya, fza), ca)
        out[idx_b] = ((lb, rb_, vb, mb, lyb, fzb), cb)
    if lifts:
        for idx, (r, c) in enumerate(out):
            l, rr, v, m, ly, fz = r
            if fz is None or ly == "base" or len(l) < 2:
                continue
            mid_m = 0.5 * (l + rr)
            fid_m = c.get("fid")
            for fid_l, p_end, dz_up, r_len in lifts:
                if fid_l is not None and fid_m == fid_l:
                    d_end = dnp.hypot(mid_m[:, 0] - p_end[0], mid_m[:, 1] - p_end[1])
                    if float(d_end.min()) <= 3.5:
                        t0 = np.clip(1.0 - d_end / r_len, 0.0, 1.0)
                        fz = fz + dz_up * t0 * t0 * (3.0 - 2.0 * t0)
            out[idx] = ((l, rr, v, m, ly, fz), c)
    return out


def _inner_edge_ratio(p_clean, w_cand):
    """Minimum inner-edge arc-length ratio on a curved deck polyline (1.0 when straight or narrow)."""
    if w_cand <= 0.5 or len(p_clean) < 3:
        return 1.0
    dxy_c = np.diff(p_clean[:, :2], axis=0)
    dl_c = dnp.hypot(dxy_c[:, 0], dxy_c[:, 1])
    if float(dl_c.min()) <= 1e-4:
        return 1.0
    u_c = dxy_c / dl_c[:, None]
    dots = np.clip((u_c[:-1] * u_c[1:]).sum(axis=1), -1.0, 1.0)
    thetas = np.arccos(dots)
    m_dl = 0.5 * (dl_c[:-1] + dl_c[1:])
    kappa = 2.0 * np.sin(0.5 * thetas) / np.maximum(m_dl, 0.5)
    ratios = np.maximum(0.72, 1.0 - (0.5 * w_cand) * kappa)
    return float(np.min(ratios))


def _relax_sparse_kinks_local(s_k, z_k, max_kink_deg, z_floor=None, iters=48):
    """Locally ease interior vertical grade breaks exceeding max_kink_deg keeping endpoints pinned and
    respecting per-knot lower elevation floor z_floor (never collapsing a bridge arch toward its chord)."""
    n = len(s_k)
    if n < 3:
        return z_k
    ds = np.diff(s_k)
    if float(ds.min()) <= 1e-5:
        return z_k
    z_out = np.asarray(z_k, np.float64).copy()
    z0, z1 = float(z_out[0]), float(z_out[-1])
    fl = np.asarray(z_floor, np.float64) if z_floor is not None else None
    kink_rad = math.radians(max_kink_deg)
    for _ in range(iters):
        ang = dnp.arctan2(np.diff(z_out), ds)
        if float(np.max(np.abs(np.diff(ang)))) <= kink_rad:
            break
        z_next = z_out.copy()
        changed = False
        for i in range(1, n - 1):
            d0, d1 = float(ds[i - 1]), float(ds[i])
            g0 = (float(z_out[i]) - float(z_out[i - 1])) / d0
            g1 = (float(z_out[i + 1]) - float(z_out[i])) / d1
            if abs(dmath.atan(g1) - dmath.atan(g0)) <= kink_rad:
                continue
            z_lin = float(z_out[i - 1]) + (d0 / (d0 + d1)) * (float(z_out[i + 1]) - float(z_out[i - 1]))
            cand = 0.50 * float(z_out[i]) + 0.50 * z_lin
            if fl is not None and np.isfinite(fl[i]) and cand < float(fl[i]):
                # Crest is floor-pinned: ease kink by lifting unpinned interior flanks upward instead of dropping crest.
                cand = float(fl[i])
                if cand > float(z_out[i]) + 1e-6 or cand < float(z_out[i]) - 1e-6:
                    z_next[i] = max(float(z_next[i]), cand)
                    changed = True
                if i - 1 > 0 and z_lin < float(z_out[i]):
                    g_mid = 0.5 * (g0 + g1)
                    z_prev_want = float(z_out[i]) - g_mid * d0
                    if z_prev_want > float(z_out[i - 1]) + 1e-5:
                        z_next[i - 1] = max(float(z_next[i - 1]), 0.5 * float(z_out[i - 1]) + 0.5 * z_prev_want)
                        changed = True
                if i + 1 < n - 1 and z_lin < float(z_out[i]):
                    g_mid = 0.5 * (g0 + g1)
                    z_nxt_want = float(z_out[i]) + g_mid * d1
                    if z_nxt_want > float(z_out[i + 1]) + 1e-5:
                        z_next[i + 1] = max(float(z_next[i + 1]), 0.5 * float(z_out[i + 1]) + 0.5 * z_nxt_want)
                        changed = True
            else:
                if abs(cand - float(z_out[i])) > 1e-6:
                    z_next[i] = cand
                    changed = True
        if fl is not None:
            fin = np.isfinite(fl)
            if fin.any():
                z_next[fin] = np.maximum(z_next[fin], fl[fin])
        z_next[0], z_next[-1] = z0, z1
        z_out = z_next
        if not changed:
            break
    return z_out


def _collect_smooth_lower_refs(chunks, context, ground):
    """Collect (fid, xy, z, hw, min_clear, lo_xy, hi_xy) for lower decks and ground carriageways."""
    refs = []
    for c in list(context) + list(chunks):
        n_c = c.get("n")
        if n_c is None or len(n_c) < 2 or c.get("tunnel") or c.get("surface_ref"):
            continue
        p = np.asarray(n_c, np.float64)
        if p.ndim != 2 or p.shape[1] < 3:
            continue
        is_dk = bool(c.get("deck") and c.get("fixed"))
        is_gr = bool(not c.get("deck") and layer_of(c) == "base")
        if not (is_dk or is_gr):
            continue
        hw = 0.5 * float(c.get("w") or 6.0)
        mc = 5.5 if is_dk else 6.0
        fid = c.get("fid") if is_dk else None
        xy = p[:, :2]
        refs.append((fid, xy, p[:, 2], hw, mc, xy.min(0), xy.max(0)))
    for g in (ground or ()):
        if not isinstance(g, dict):
            continue
        n_g = g.get("n")
        if n_g is None or len(n_g) < 2:
            continue
        p = np.asarray(n_g, np.float64)
        if p.ndim != 2 or p.shape[1] < 3:
            continue
        hw = 0.5 * float(g.get("w") or 6.0)
        xy = p[:, :2]
        refs.append((None, xy, p[:, 2], hw, 6.0, xy.min(0), xy.max(0)))
    return refs


def _deck_soffit_floor(p_xy, z_orig, w_deck, dd_deck, self_fid, lower_refs):
    """Compute per-knot minimum elevation floor protecting clearance over lower decks and ground carriageways."""
    z_orig = np.asarray(z_orig, np.float64)
    fl = np.full(len(z_orig), -np.inf, np.float64)
    if not lower_refs or not len(p_xy):
        return fl
    hw_d = 0.5 * float(w_deck or 6.0)
    dd = float(dd_deck or (DECK_DEPTH + GIRDER_D))
    p_lo = p_xy.min(0)
    p_hi = p_xy.max(0)
    p_ends = (p_xy[0], p_xy[-1])
    z_ends = (float(z_orig[0]), float(z_orig[-1]))
    for ofid, o_xy, o_z, o_hw, min_clear, o_lo, o_hi in lower_refs:
        if ofid is not None and ofid == self_fid:
            continue
        reach = hw_d + o_hw + 1.5
        if p_hi[0] < o_lo[0] - reach or p_lo[0] > o_hi[0] + reach or p_hi[1] < o_lo[1] - reach or p_lo[1] > o_hi[1] + reach:
            continue
        # Skip end-connected continuation decks (meeting at a shared joint) so V-valley easing is not self-blocked.
        if ofid is not None and len(o_xy) >= 2:
            connected = False
            for pe, ze in zip(p_ends, z_ends):
                for oe, oze in ((o_xy[0], float(o_z[0])), (o_xy[-1], float(o_z[-1]))):
                    if float(dnp.hypot(pe[0] - oe[0], pe[1] - oe[1])) <= 1.0 and abs(ze - oze) <= 1.0:
                        connected = True
                        break
                if connected:
                    break
            if connected:
                continue
        d_xy, z_lo = _seg_nearest_z(p_xy, o_xy, o_z)
        over = (d_xy <= reach) & (z_lo < z_orig - 2.0)
        if over.any():
            # Never allow smoothing to push the bridge below required headroom or below its solved z_orig.
            need = np.minimum(z_orig[over], z_lo[over] + dd + min_clear)
            fl[over] = np.maximum(fl[over], need)
    return fl


def _smooth_profile_1d(s_orig, z_orig, max_slope=0.278, max_kink_deg=9.6, allow_raise_low_end=False, target_slope=0.292, z_floor=None):
    """Smooth longitudinal steep spikes (> max_slope) and sharp grade breaks (> max_kink_deg) on dense stations,
    returning (s_eval, z_eval) or None when the profile already satisfies both bounds."""
    if len(s_orig) < 2:
        return None
    tot = float(s_orig[-1])
    if tot <= 0.40:
        return None
    n_uni = max(2, int(math.ceil(tot / 0.95)) + 1)
    s_uni = np.linspace(0.0, tot, n_uni)
    j = np.searchsorted(s_orig, s_uni)
    d_near = np.minimum(np.abs(s_uni - s_orig[np.maximum(j - 1, 0)]),
                        np.abs(s_uni - s_orig[np.minimum(j, len(s_orig) - 1)]))
    s_eval = np.unique(np.r_[s_orig, s_uni[d_near > 0.12]])
    if len(s_eval) < 2:
        return None
    z_eval = dnp.interp(s_eval, s_orig, z_orig)
    ds = np.diff(s_eval)
    keep_s = np.r_[True, ds > 1e-5]
    if int(keep_s.sum()) < 2:
        return None
    s_eval = s_eval[keep_s]
    z_eval = z_eval[keep_s]
    ds = np.diff(s_eval)
    dz = np.diff(z_eval)
    g = dz / ds
    ang = dnp.arctan2(dz, ds)
    cur_slope = float(np.max(np.abs(g)))
    cur_kink = math.degrees(float(np.max(np.abs(np.diff(ang))))) if len(ang) >= 2 else 0.0
    slope_lim = min(float(max_slope), float(target_slope) + 0.006)
    if cur_slope <= slope_lim and cur_kink <= max_kink_deg:
        return None
    z_w = z_eval.copy()
    n = len(z_w)
    z0, z1 = float(z_eval[0]), float(z_eval[-1])
    avg_slope = abs(z1 - z0) / max(tot, 1e-6)
    cap_lim = min(0.296, float(target_slope) + 0.004)
    if avg_slope > cap_lim - 1e-4:
        dz_need = abs(z1 - z0) - float(target_slope) * tot
        if allow_raise_low_end and tot >= 8.0 and 0.0 < dz_need <= 1.0:
            if z0 < z1:
                z0 += dz_need
            else:
                z1 += dz_need
            z_w = z0 + (z1 - z0) * (s_eval / tot)
            avg_slope = abs(z1 - z0) / max(tot, 1e-6)
            eff_slope = cap_lim
        else:
            if cur_kink <= max_kink_deg and cur_slope <= avg_slope + 0.015:
                return None
            eff_slope = avg_slope + 0.008
    else:
        eff_slope = max(min(0.252, cap_lim), min(cap_lim, avg_slope + 0.008))
    lo_cone = np.maximum(z0 - eff_slope * s_eval, z1 - eff_slope * (tot - s_eval))
    hi_cone = np.minimum(z0 + eff_slope * s_eval, z1 + eff_slope * (tot - s_eval))
    fl_ev = None
    if z_floor is not None and len(z_floor) == len(s_orig):
        fl_arr = np.asarray(z_floor, np.float64)
        if np.isfinite(fl_arr).any():
            # Interpolate finite floor envelope conservatively across dense stations.
            fl_s = np.where(np.isfinite(fl_arr), fl_arr, -1e9)
            fl_ev = dnp.interp(s_eval, s_orig, fl_s)
            fl_ev = np.where(fl_ev > -1e8, np.minimum(fl_ev, hi_cone), -np.inf)
    if cur_slope <= slope_lim:
        # Kink-only smoothing (no over-steep cliff): never lower interior deck elevations below z_eval,
        # preserving terrain soffit and underpass clearance solved upstream.
        arch_fl = np.minimum(z_eval, hi_cone)
        fl_ev = arch_fl if fl_ev is None else np.maximum(fl_ev, arch_fl)
    if fl_ev is not None:
        lo_eff = np.maximum(lo_cone, np.where(np.isfinite(fl_ev), fl_ev, lo_cone))
    else:
        lo_eff = lo_cone
    z_w = np.clip(z_w, lo_eff, hi_cone)
    z_w[0], z_w[-1] = z0, z1
    for _ in range(48):
        zf = z_w.copy()
        for i in range(1, n - 1):
            lim = eff_slope * float(ds[i - 1])
            zf[i] = min(max(float(zf[i]), float(zf[i - 1]) - lim), float(zf[i - 1]) + lim)
        zb = z_w.copy()
        for i in range(n - 2, 0, -1):
            lim = eff_slope * float(ds[i])
            zb[i] = min(max(float(zb[i]), float(zb[i + 1]) - lim), float(zb[i + 1]) + lim)
        z_w = np.clip(0.5 * (zf + zb), lo_eff, hi_cone)
        z_w[0], z_w[-1] = z0, z1
    kink_rad = math.radians(min(2.6, max_kink_deg - 2.0))
    if n >= 3:
        for _ in range(180):
            changed = False
            z_next = z_w.copy()
            for i in range(1, n - 1):
                d0, d1 = float(ds[i - 1]), float(ds[i])
                g0 = (float(z_w[i]) - float(z_w[i - 1])) / d0
                g1 = (float(z_w[i + 1]) - float(z_w[i])) / d1
                if abs(dmath.atan(g1) - dmath.atan(g0)) > kink_rad or abs(g0) > eff_slope + 1e-3 or abs(g1) > eff_slope + 1e-3:
                    z_lin = float(z_w[i - 1]) + (d0 / (d0 + d1)) * (float(z_w[i + 1]) - float(z_w[i - 1]))
                    cand = 0.50 * float(z_w[i]) + 0.50 * z_lin
                    cand = min(max(cand, float(lo_eff[i])), float(hi_cone[i]))
                    z_next[i] = cand
                    changed = True
            z_w = z_next
            z_w[0], z_w[-1] = z0, z1
            if not changed:
                break
        for _ in range(20):
            zf = z_w.copy()
            for i in range(1, n - 1):
                lim = (eff_slope + 0.003) * float(ds[i - 1])
                zf[i] = min(max(float(zf[i]), float(zf[i - 1]) - lim), float(zf[i - 1]) + lim)
            zb = z_w.copy()
            for i in range(n - 2, 0, -1):
                lim = (eff_slope + 0.003) * float(ds[i])
                zb[i] = min(max(float(zb[i]), float(zb[i + 1]) - lim), float(zb[i + 1]) + lim)
            z_w = np.clip(0.5 * (zf + zb), lo_eff, hi_cone)
            z_w[0], z_w[-1] = z0, z1
    # Ensure original sparse knots also satisfy max_kink_deg via local floor-respecting kink relaxation
    # rather than global chord blending (which collapses bridge arches over terrain/underpasses).
    if len(s_orig) >= 3:
        ds_orig = np.diff(s_orig)
        if float(ds_orig.min()) > 1e-5:
            zk0 = dnp.interp(s_orig, s_eval, z_w)
            ak0 = dnp.arctan2(np.diff(zk0), ds_orig)
            if math.degrees(float(np.max(np.abs(np.diff(ak0))))) > max_kink_deg - 1.0:
                fl_k = dnp.interp(s_orig, s_eval, lo_eff)
                zk1 = _relax_sparse_kinks_local(s_orig, zk0, max_kink_deg - 1.0, z_floor=fl_k)
                z_w = np.clip(z_w + dnp.interp(s_eval, s_orig, zk1 - zk0), lo_eff, hi_cone)
                z_w[0], z_w[-1] = z0, z1
    return s_eval, z_w


def _smooth_steep_kinked_deck_chunks(chunks, context=(), junction_fids=(), ground=()):
    """Smooth steep (>0.278 slope) or kinked (>9.6 deg) fixed deck polylines at existing XY knots across chunks/context."""
    jfids = set(junction_fids or ())
    lower_refs = _collect_smooth_lower_refs(chunks, context, ground)
    all_in = list(context) + list(chunks)
    deck_pts_by_fid = {}
    cands_by_fid = {}
    seen_part = set()
    for c in all_in:
        if not (c.get("deck") and c.get("fixed") and not c.get("tunnel") and c.get("n") is not None):
            continue
        fid = c.get("fid")
        p_raw = np.asarray(c["n"], np.float64)
        if fid is not None and p_raw.ndim == 2 and p_raw.shape[1] >= 3 and len(p_raw) >= 2:
            deck_pts_by_fid.setdefault(fid, []).append(p_raw)
        if fid is None or fid in jfids:
            continue
        has_jn = c.get("jn") is not None and len(c.get("jn", ())) >= 2
        p = np.asarray(c["jn"] if has_jn else c["n"], np.float64)
        if p.ndim != 2 or p.shape[1] < 3 or len(p) < 2:
            continue
        seg = dnp.hypot(*np.diff(p[:, :2], axis=0).T)
        keep_p = np.r_[True, seg > 1e-6]
        p_clean = p[keep_p]
        if len(p_clean) < 2:
            continue
        s = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(p_clean[:, :2], axis=0).T))]
        tot = float(s[-1])
        w_cand = float(c.get("w") or 0.0)
        if has_jn and tot < 18.0:
            if tot < 4.0 or len(p_clean) < 3:
                continue
            ds_c = np.diff(s)
            dz_c = np.diff(p_clean[:, 2])
            ang_c = dnp.arctan2(dz_c, np.maximum(ds_c, 1e-9))
            kink_c = math.degrees(float(np.max(np.abs(np.diff(ang_c)))))
            max_g_c = float(np.max(np.abs(dz_c) / np.maximum(ds_c, 1e-9)))
            pn_c = np.asarray(c["n"], np.float64)
            if pn_c.ndim == 2 and pn_c.shape[1] >= 3 and len(pn_c) >= 3:
                ds_n = dnp.hypot(*np.diff(pn_c[:, :2], axis=0).T)
                if float(ds_n.min()) > 1e-5:
                    ang_n = dnp.arctan2(np.diff(pn_c[:, 2]), ds_n)
                    kink_c = max(kink_c, math.degrees(float(np.max(np.abs(np.diff(ang_n))))))
            er_c = _inner_edge_ratio(p_clean, w_cand)
            if kink_c <= 8.0 and (max_g_c / max(er_c, 0.5)) <= 0.278:
                continue
        pkey = (fid, round(tot, 3), round(float(p_clean[0, 0]), 3), round(float(p_clean[0, 1]), 3),
                round(float(p_clean[-1, 0]), 3), round(float(p_clean[-1, 1]), 3))
        if pkey in seen_part:
            continue
        seen_part.add(pkey)
        cands_by_fid.setdefault(fid, []).append((tot, pkey, p_clean, s, w_cand, c.get("dd")))
    smooth_by_fid = {}
    for fid, items in cands_by_fid.items():
        items.sort(key=lambda it: (-it[0], it[1]))
        kept_refs = []
        for tot, _pkey, p_clean, s, w_cand, dd_cand in items:
            if any(
                float(_seg_nearest_z(np.vstack([p_clean[0, :2], p_clean[-1, :2]]), r_xy, r_s)[0].max()) <= 0.08
                for _rtot, r_xy, r_s, _rz in kept_refs
            ):
                continue
            er_c = _inner_edge_ratio(p_clean, w_cand)
            has_nearby_deck = False
            if er_c < 0.99:
                for ofid, olist in deck_pts_by_fid.items():
                    if ofid == fid:
                        continue
                    for op in olist:
                        d_all = dnp.hypot(
                            p_clean[:, 0][:, None] - op[:, 0][None, :],
                            p_clean[:, 1][:, None] - op[:, 1][None, :],
                        )
                        if float(d_all.min()) <= 6.0:
                            has_nearby_deck = True
                            break
                    if has_nearby_deck:
                        break
            target_slope = max(0.22, 0.292 * er_c) if (er_c < 0.99 and not has_nearby_deck) else 0.292
            avg_s = abs(float(p_clean[-1, 2]) - float(p_clean[0, 2])) / max(tot, 1e-6)
            allow_raise = False
            if avg_s > min(0.296, target_slope + 0.004) - 1e-4 and tot >= 8.0:
                low_pt = p_clean[0] if float(p_clean[0, 2]) < float(p_clean[-1, 2]) else p_clean[-1]
                touches_other = False
                for ofid, olist in deck_pts_by_fid.items():
                    if ofid == fid:
                        continue
                    for op in olist:
                        dxy = dnp.hypot(op[:, 0] - float(low_pt[0]), op[:, 1] - float(low_pt[1]))
                        near_m = dxy <= 2.5
                        if near_m.any() and float(np.min(np.abs(op[near_m, 2] - float(low_pt[2])))) <= 1.5:
                            touches_other = True
                            break
                    if touches_other:
                        break
                allow_raise = not touches_other
            z_fl = _deck_soffit_floor(p_clean[:, :2], p_clean[:, 2], w_cand, dd_cand, fid, lower_refs)
            got = _smooth_profile_1d(
                s, p_clean[:, 2], allow_raise_low_end=allow_raise, target_slope=target_slope, z_floor=z_fl,
            )
            if got is not None:
                s_ev, z_ev = got
                xy_ev = np.c_[dnp.interp(s_ev, s, p_clean[:, 0]), dnp.interp(s_ev, s, p_clean[:, 1])]
                kept_refs.append((tot, xy_ev, s_ev, z_ev))
            else:
                kept_refs.append((tot, p_clean[:, :2], s, None))
        if any(r[3] is not None for r in kept_refs):
            smooth_by_fid[fid] = kept_refs

    def _apply_list(clist):
        out = []
        for c in clist:
            if not (c.get("deck") and c.get("fixed") and not c.get("tunnel") and c.get("n") is not None):
                out.append(c)
                continue
            fid = c.get("fid")
            refs = smooth_by_fid.get(fid) if fid is not None else None
            if not refs or fid in jfids:
                out.append(c)
                continue
            p = np.asarray(c["n"], np.float64)
            if p.ndim != 2 or p.shape[1] < 3 or len(p) < 2:
                out.append(c)
                continue
            matched = None
            p_jn = np.asarray(c["jn"], np.float64) if (c.get("jn") is not None and len(c.get("jn", ())) >= 2) else None
            if p_jn is not None and p_jn.ndim == 2 and p_jn.shape[1] >= 3:
                jn_ends = np.vstack([p_jn[0, :2], p_jn[-1, :2]])
                for _rtot, r_xy, r_s, r_z in refs:
                    d_jn, _ = _seg_nearest_z(jn_ends, r_xy, r_s)
                    if float(d_jn.max()) <= 0.15:
                        matched = (r_xy, r_s, r_z)
                        break
            if matched is None:
                ends_xy = np.vstack([p[0, :2], p[-1, :2]])
                for _rtot, r_xy, r_s, r_z in refs:
                    d_ends, _ = _seg_nearest_z(ends_xy, r_xy, r_s)
                    if float(d_ends.max()) <= 0.15:
                        matched = (r_xy, r_s, r_z)
                        break
            if matched is None:
                lat_lim = max(0.15, 0.5 * float(c.get("w") or 0.0) + 1.5)
                ends_xy = np.vstack([p[0, :2], p[-1, :2]])
                for _rtot, r_xy, r_s, r_z in refs:
                    if r_z is None:
                        continue
                    d_ends, s_ends = _seg_nearest_z(ends_xy, r_xy, r_s)
                    if float(d_ends.max()) <= lat_lim and abs(float(s_ends[1]) - float(s_ends[0])) > 0.5:
                        matched = (r_xy, r_s, r_z)
                        break
            if matched is None or matched[2] is None:
                out.append(c)
                continue
            r_xy, r_s, r_z = matched
            _dq, s_on_ref = _seg_nearest_z(p[:, :2], r_xy, r_s)
            z_new = dnp.interp(s_on_ref, r_s, r_z)
            p_out = p.copy()
            p_out[:, 2] = z_new
            # If sparse chunk knots still fold > 8.0 deg (e.g. n has fewer knots than jn), apply local
            # floor-respecting kink relaxation keeping exact endpoints and vertex count (never collapsing arches).
            if len(p_out) >= 3:
                ds_o = dnp.hypot(*np.diff(p_out[:, :2], axis=0).T)
                if float(ds_o.min()) > 1e-5:
                    s_o = np.r_[0.0, np.cumsum(ds_o)]
                    if float(s_o[-1]) > 0.5:
                        fl_o = _deck_soffit_floor(p_out[:, :2], p[:, 2], c.get("w"), c.get("dd"), fid, lower_refs)
                        fl_o = np.maximum(fl_o, np.minimum(p[:, 2], p_out[:, 2]))
                        p_out[:, 2] = _relax_sparse_kinks_local(s_o, p_out[:, 2], 8.0, z_floor=fl_o)
            nc = dict(c)
            nc["n"] = p_out.tolist()
            if p_jn is not None and p_jn.ndim == 2 and p_jn.shape[1] >= 3:
                _dqj, s_jn = _seg_nearest_z(p_jn[:, :2], r_xy, r_s)
                p_jn_out = p_jn.copy()
                p_jn_out[:, 2] = dnp.interp(s_jn, r_s, r_z)
                nc["jn"] = p_jn_out.tolist()
            out.append(nc)
        return out

    out_ch, out_ctx = _apply_list(chunks), _apply_list(context)
    return _smooth_cross_fid_deck_joints(out_ch, out_ctx, jfids, lower_refs=lower_refs)


def _ease_joint_side_z(s_side, z_side, g_target, max_shift=0.75, max_int_kink_deg=8.0, z_floor=None):
    """Ease interior knots near s_side[0]=0 toward tangent slope g_target keeping both endpoints pinned
    and respecting optional per-knot lower elevation floor z_floor."""
    n = len(s_side)
    if n < 3:
        return None
    ds = np.diff(s_side)
    if float(ds.min()) <= 1e-5:
        return None
    z0 = float(z_side[0])
    z_out = z_side.copy()
    fl = np.asarray(z_floor, np.float64) if (z_floor is not None and len(z_floor) == n) else None
    L_ease = min(28.0, max(float(s_side[1]) * 2.2, 0.55 * float(s_side[-1])))
    # Target shift at knot 1 to meet g_target, propagated smoothly with falloff to interior knots within L_ease.
    z1_want = z0 + float(g_target) * float(ds[0])
    dz1 = z1_want - float(z_side[1])
    if abs(dz1) > max_shift:
        dz1 = math.copysign(max_shift, dz1)
    if abs(dz1) < 1e-4:
        return None
    z_out[1] = float(z_side[1]) + dz1
    for i in range(2, n - 1):
        if float(s_side[i]) < L_ease:
            t = max(0.0, 1.0 - (float(s_side[i]) - float(s_side[1])) / max(L_ease - float(s_side[1]), 1e-6))
            z_out[i] = float(z_side[i]) + dz1 * (t ** 1.6)
    if fl is not None:
        fin = np.isfinite(fl)
        if fin.any():
            z_out[fin] = np.maximum(z_out[fin], fl[fin])
        z_out[0], z_out[-1] = float(z_side[0]), float(z_side[-1])
    # Relax interior knots >= 1 so easing does not introduce a sharp secondary kink.
    kink_rad = math.radians(max_int_kink_deg)
    for _ in range(32):
        changed = False
        z_next = z_out.copy()
        for i in range(1, n - 1):
            d0, d1 = float(ds[i - 1]), float(ds[i])
            g0 = (float(z_out[i]) - float(z_out[i - 1])) / d0
            g1 = (float(z_out[i + 1]) - float(z_out[i])) / d1
            if abs(dmath.atan(g1) - dmath.atan(g0)) > kink_rad:
                z_lin = float(z_out[i - 1]) + (d0 / (d0 + d1)) * (float(z_out[i + 1]) - float(z_out[i - 1]))
                cand = 0.60 * float(z_out[i]) + 0.40 * z_lin
                if fl is not None and np.isfinite(fl[i]):
                    cand = max(cand, float(fl[i]))
                if abs(cand - float(z_side[i])) <= max_shift and abs(cand - float(z_out[i])) > 1e-7:
                    z_next[i] = cand
                    changed = True
        z_out = z_next
        z_out[0], z_out[-1] = float(z_side[0]), float(z_side[-1])
        if not changed:
            break
    dz_res = z_out - z_side
    if float(np.max(np.abs(dz_res))) < 1e-5:
        return None
    return dz_res


def _smooth_cross_fid_deck_joints(chunks, context, jfids, lower_refs=()):
    """Ease sharp (>9.6 deg) degree-2 collinear vertical sag/crest joints between distinct fixed bridge deck fids,
    pinning the shared joint elevation and propagating the exact vertical shift to sibling markings/sidewalks."""
    all_in = list(context) + list(chunks)
    rep_by_fid = {}
    all_deck_pts = {}
    for c in all_in:
        if not (c.get("deck") and c.get("fixed") and not c.get("tunnel") and c.get("n") is not None):
            continue
        fid = c.get("fid")
        if fid is None:
            continue
        p = np.asarray(c["n"], np.float64)
        if p.ndim != 2 or p.shape[1] < 3 or len(p) < 2:
            continue
        all_deck_pts.setdefault(fid, []).append(p)
        if fid in jfids or len(p) < 3:
            continue
        seg = dnp.hypot(*np.diff(p[:, :2], axis=0).T)
        if float(seg.min()) <= 1e-5:
            continue
        tot = float(seg.sum())
        prev = rep_by_fid.get(fid)
        if prev is None or tot > prev[0]:
            rep_by_fid[fid] = (tot, p, float(c.get("w") or 0.0), c.get("dd"))
    if len(rep_by_fid) < 2:
        return chunks, context
    fids = sorted(rep_by_fid.keys())
    dz_by_fid = {}
    for ia in range(len(fids)):
        fa = fids[ia]
        _ta, pa, wa, dda = rep_by_fid[fa]
        for ib in range(ia + 1, len(fids)):
            fb = fids[ib]
            _tb, pb, wb, ddb = rep_by_fid[fb]
            for ea in (0, -1):
                qa = pa[ea]
                for eb in (0, -1):
                    qb = pb[eb]
                    if float(dnp.hypot(qa[0] - qb[0], qa[1] - qb[1])) > 0.20:
                        continue
                    if abs(float(qa[2] - qb[2])) > 0.20:
                        continue
                    # Strict degree-2 check: no third bridge deck fid may approach within 1.5 m XY of the joint.
                    deg3 = False
                    for fc, plist in all_deck_pts.items():
                        if fc == fa or fc == fb:
                            continue
                        for pc in plist:
                            if float(dnp.hypot(pc[:, 0] - qa[0], pc[:, 1] - qa[1]).min()) <= 1.5:
                                deg3 = True
                                break
                        if deg3:
                            break
                    if deg3:
                        continue
                    # Orient pa_in ending at joint (index -1) and pb_out starting at joint (index 0).
                    pa_in = pa if ea == -1 else pa[::-1]
                    pb_out = pb if eb == 0 else pb[::-1]
                    va = pa_in[-1, :2] - pa_in[-2, :2]
                    vb = pb_out[1, :2] - pb_out[0, :2]
                    la = float(dnp.hypot(va[0], va[1]))
                    lb = float(dnp.hypot(vb[0], vb[1]))
                    if la <= 1e-4 or lb <= 1e-4:
                        continue
                    ua = va / la
                    ub = vb / lb
                    dot_h = float(ua[0] * ub[0] + ua[1] * ub[1])
                    if dot_h < 0.70:
                        continue
                    g_in = float(pa_in[-1, 2] - pa_in[-2, 2]) / la
                    g_out = float(pb_out[1, 2] - pb_out[0, 2]) / lb
                    a_in = math.atan(g_in)
                    a_out = math.atan(g_out)
                    v_kink_deg = math.degrees(abs(a_out - a_in))
                    ht = math.acos(max(-1.0, min(1.0, dot_h)))
                    w_j = max(wa, wb)
                    er_j = max(0.75, 1.0 - 0.5 * w_j * math.sin(0.5 * ht) / 5.0)
                    eff_kink_deg = v_kink_deg / er_j
                    if eff_kink_deg <= 9.6 or v_kink_deg <= 7.5:
                        continue
                    target_v = math.radians(min(8.2 * er_j, 8.2))
                    a_mid = 0.5 * (a_in + a_out)
                    sgn = 1.0 if a_out >= a_in else -1.0
                    # For side A reversed (starting at joint moving backwards along A), outward slope is -g_in_tgt.
                    g_a_back_tgt = -math.tan(a_mid - 0.5 * sgn * target_v)
                    g_b_fwd_tgt = math.tan(a_mid + 0.5 * sgn * target_v)
                    pa_rev = pa_in[::-1]
                    sa = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(pa_rev[:, :2], axis=0).T))]
                    sb = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(pb_out[:, :2], axis=0).T))]
                    fla = _deck_soffit_floor(pa_rev[:, :2], pa_rev[:, 2], wa, dda, fa, lower_refs)
                    flb = _deck_soffit_floor(pb_out[:, :2], pb_out[:, 2], wb, ddb, fb, lower_refs)
                    dza = _ease_joint_side_z(sa, pa_rev[:, 2], g_a_back_tgt, z_floor=fla)
                    dzb = _ease_joint_side_z(sb, pb_out[:, 2], g_b_fwd_tgt, z_floor=flb)
                    if dza is not None:
                        dz_by_fid.setdefault(fa, []).append((pa_rev[:, :2], sa, dza))
                    if dzb is not None:
                        dz_by_fid.setdefault(fb, []).append((pb_out[:, :2], sb, dzb))
    if not dz_by_fid:
        return chunks, context

    def _apply_joint_shifts(clist):
        out = []
        for c in clist:
            fid = c.get("fid")
            shifts = dz_by_fid.get(fid) if (fid is not None and c.get("fixed") and not c.get("tunnel") and c.get("n") is not None) else None
            if not shifts:
                out.append(c)
                continue
            p = np.asarray(c["n"], np.float64)
            if p.ndim != 2 or p.shape[1] < 3 or len(p) < 2:
                out.append(c)
                continue
            p_out = p.copy()
            for r_xy, r_s, r_dz in shifts:
                _dq, s_on = _seg_nearest_z(p_out[:, :2], r_xy, r_s)
                p_out[:, 2] += dnp.interp(s_on, r_s, r_dz)
            nc = dict(c)
            nc["n"] = p_out.tolist()
            if c.get("jn") is not None and len(c.get("jn", ())) >= 2:
                p_jn = np.asarray(c["jn"], np.float64)
                if p_jn.ndim == 2 and p_jn.shape[1] >= 3:
                    p_jn_out = p_jn.copy()
                    for r_xy, r_s, r_dz in shifts:
                        _dqj, sj = _seg_nearest_z(p_jn_out[:, :2], r_xy, r_s)
                        p_jn_out[:, 2] += dnp.interp(sj, r_s, r_dz)
                    nc["jn"] = p_jn_out.tolist()
            out.append(nc)
        return out

    return _apply_joint_shifts(chunks), _apply_joint_shifts(context)


def _trim_parallel_ground_past_decks(rbc, context=()):
    """Pull back outer apron edges of adjacent parallel ground/frontage ribbons that spill sideways into a stepped
    neighbour bridge deck's abutment corridor."""
    deck_corrs = []
    for (l_d, r_d, _vd, _md, ly_d, fz_d), c_d in list(rbc) + list(context):
        if fz_d is None or ly_d != "base" or c_d.get("tunnel") or _md == "sidewalk_concrete" or len(l_d) < 2:
            continue
        mid_d = 0.5 * (l_d + r_d)
        seg = np.diff(mid_d, axis=0)
        slen = dnp.hypot(seg[:, 0], seg[:, 1])
        s_d = np.r_[0.0, np.cumsum(slen)]
        tot_d = float(s_d[-1])
        if tot_d < 4.0:
            continue
        hw_d = float(np.median(dnp.hypot(*(l_d - r_d).T))) * 0.5
        tang_d = seg / np.maximum(slen[:, None], 1e-9)
        lo_d = mid_d.min(0) - (hw_d + 16.0)
        hi_d = mid_d.max(0) + (hw_d + 16.0)
        dd_d = float(c_d.get("dd") or (DECK_DEPTH + GIRDER_D))
        deck_corrs.append((mid_d, s_d, tot_d, hw_d, np.asarray(fz_d, np.float64), tang_d, lo_d, hi_d, dd_d))
    if not deck_corrs:
        return rbc
    out = []
    for (l_g, r_g, v_g, m_g, ly_g, fz_g), c_g in rbc:
        is_mark = (ly_g == "mark" and str(m_g).startswith("line_"))
        is_strip_trim = is_mark or (ly_g in ("edge", "gutter"))
        if fz_g is not None or (ly_g not in ("base", "frontage") and not is_strip_trim) or len(l_g) < 2:
            out.append(((l_g, r_g, v_g, m_g, ly_g, fz_g), c_g))
            continue
        cn = c_g.get("n")
        if cn is None or not len(cn) or len(cn[0]) < 3:
            out.append(((l_g, r_g, v_g, m_g, ly_g, fz_g), c_g))
            continue
        cn_arr = np.asarray(cn, np.float64)
        sc = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(cn_arr[:, :2], axis=0).T))]
        mid_g = 0.5 * (l_g + r_g)
        sg = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid_g, axis=0).T))]
        sq = sg * (float(sc[-1]) / max(float(sg[-1]), 1e-9)) if float(sc[-1]) > 1e-9 else sg
        z_g = dnp.interp(sq, sc, cn_arr[:, 2])
        lo_g, hi_g = mid_g.min(0), mid_g.max(0)
        l_cur, r_cur = l_g.copy(), r_g.copy()
        seg_g = np.diff(mid_g, axis=0)
        lg = np.maximum(dnp.hypot(seg_g[:, 0], seg_g[:, 1]), 1e-9)
        tg = seg_g / lg[:, None]
        tg_row = np.vstack([tg, tg[-1:]])
        changed = False
        keep_mark = np.ones(len(mid_g), bool) if is_strip_trim else None
        for mid_d, s_d, tot_d, hw_d, z_d, tang_d, lo_d, hi_d, dd_d in deck_corrs:
            if hi_g[0] < lo_d[0] or lo_g[0] > hi_d[0] or hi_g[1] < lo_d[1] or lo_g[1] > hi_d[1]:
                continue
            a, b = mid_d[:-1], mid_d[1:]
            ab = b - a
            l2 = np.maximum((ab * ab).sum(1), 1e-12)
            t_raw = ((mid_g[:, None, :] - a[None, :, :]) * ab[None, :, :]).sum(2) / l2[None, :]
            tc = np.clip(t_raw, 0.0, 1.0)
            proj = a[None, :, :] + tc[..., None] * ab[None, :, :]
            dd = dnp.hypot(*(mid_g[:, None, :] - proj).transpose(2, 0, 1))
            si = np.argmin(dd, axis=1)
            rr = np.arange(len(mid_g))
            s_at = s_d[si] + tc[rr, si] * np.sqrt(l2[si])
            s_ext = np.where((si == 0) & (t_raw[rr, 0] < 0.0), t_raw[rr, 0] * np.sqrt(l2[0]),
                             np.where((si == len(ab) - 1) & (t_raw[rr, -1] > 1.0),
                                      tot_d + (t_raw[rr, -1] - 1.0) * np.sqrt(l2[-1]), s_at))
            z_at = z_d[si] + tc[rr, si] * (z_d[si + 1] - z_d[si])
            td_at = tang_d[si]
            u_lat_d = np.c_[-td_at[:, 1], td_at[:, 0]]
            lat_mid = ((mid_g - proj[rr, si]) * u_lat_d).sum(1)
            par_dot = np.abs((tg_row * td_at).sum(1))
            dz_abs = np.abs(z_g - z_at)
            # Only parallel neighbour carriageways, never collinear approach roads.
            # Pull back coplanar ribbons (dz <= 1.45) and low-clearance under-edge ribbons (< 6 m below soffit).
            is_mapped = c_g.get("fid") is not None and ly_g == "base"
            same_lvl = (np.abs(lat_mid) > max(2.2, 1.05 * hw_d)) & (dz_abs > 0.015) & (dz_abs <= 1.45)
            lat_ok_low = np.abs(lat_mid) > max(1.6, 0.95 * hw_d)
            if is_strip_trim:
                lat_ok_low = lat_ok_low | ((s_ext >= 0.0) & (s_ext <= tot_d))
            low_under = lat_ok_low & (z_at > z_g + 0.35) & (z_at < z_g + 6.0 + dd_d)
            par_min = 0.70 if ly_g in ("edge", "gutter") else 0.75
            par_ok = par_dot >= par_min
            if is_strip_trim:
                par_ok = par_ok | (low_under & (s_ext >= 0.0) & (s_ext <= tot_d) & (par_dot >= 0.45))
            s_lo, s_hi = (0.0, tot_d) if c_g.get("apron") else (-2.4, tot_d + 2.4)
            active = (s_ext >= s_lo) & (s_ext <= s_hi) & par_ok & (same_lvl | low_under)
            if c_g.get("apron") and int(((s_ext > 0.25) & (s_ext < tot_d - 0.25) & active).sum()) == 0:
                continue
            if not active.any():
                continue
            deck_outer = hw_d + PARAPET_W + TRIM_GAP_M
            req_clear = (hw_d + PARAPET_W + 0.55) * 1.18
            low_clear = hw_d + PARAPET_W + 0.72
            for i in np.flatnonzero(active).tolist():
                p_ref = proj[i, si[i]]
                ul = u_lat_d[i]
                sgn = 1.0 if float(lat_mid[i]) >= 0.0 else -1.0
                lat_l = float((l_cur[i] - p_ref)[0] * ul[0] + (l_cur[i] - p_ref)[1] * ul[1]) * sgn
                lat_r = float((r_cur[i] - p_ref)[0] * ul[0] + (r_cur[i] - p_ref)[1] * ul[1]) * sgn
                w_row = float(dnp.hypot(*(l_cur[i] - r_cur[i])))
                lat_mid_i = abs(float(lat_mid[i]))
                if c_g.get("apron") and float(dz_abs[i]) <= 0.35 and min(lat_l, lat_r) >= deck_outer - 0.05:
                    continue
                if is_strip_trim and bool(low_under[i]):
                    lim_hit = low_clear
                elif (is_mapped and float(dz_abs[i]) <= 0.35) or bool(low_under[i]):
                    lim_hit = deck_outer
                elif c_g.get("apron") and float(dz_abs[i]) <= 0.35 and lat_mid_i < hw_d + PARAPET_W + 2.0:
                    lim_hit = deck_outer
                else:
                    lim_hit = req_clear if float(dz_abs[i]) > 0.12 else low_clear
                if is_strip_trim:
                    if min(lat_l, lat_r) < lim_hit - 0.05:
                        keep_mark[i] = False
                    continue
                if lat_l < lim_hit and lat_r > lat_l + 0.5:
                    push = min(lim_hit - lat_l, 0.72 * w_row)
                    if push > 1e-4:
                        l_cur[i] = l_cur[i] + ul * (sgn * push)
                        changed = True
                elif lat_r < lim_hit and lat_l > lat_r + 0.5:
                    push = min(lim_hit - lat_r, 0.72 * w_row)
                    if push > 1e-4:
                        r_cur[i] = r_cur[i] + ul * (sgn * push)
                        changed = True
        if is_strip_trim:
            if keep_mark.all():
                out.append(((l_g, r_g, v_g, m_g, ly_g, fz_g), c_g))
            else:
                run_s = None
                for i_k, fl in enumerate(np.r_[keep_mark, False]):
                    if fl and run_s is None:
                        run_s = i_k
                    elif not fl and run_s is not None:
                        if i_k - run_s >= 2:
                            out.append(((l_g[run_s:i_k], r_g[run_s:i_k], v_g[run_s:i_k], m_g, ly_g, fz_g), c_g))
                        run_s = None
            continue
        out.append(((l_cur, r_cur, v_g, m_g, ly_g, fz_g) if changed else (l_g, r_g, v_g, m_g, ly_g, fz_g), c_g))
    return out


def _ground_corridors(ground=()):
    """Extract (xy, s_g, tot_g, hw_g, z_g, tang_g, lo_g, hi_g) tuples for base/frontage ground carriageways."""
    gr_corrs = []
    for c_g in ground or ():
        if (c_g.get("deck") or c_g.get("tunnel") or c_g.get("fixed") or c_g.get("h") is not None
                or c_g.get("drive") or layer_of(c_g) not in ("base", "frontage")
                or float(c_g.get("w") or 0.0) < GROUND_COVER_MIN_W):
            continue
        pts = np.asarray(c_g.get("n") if c_g.get("n") is not None else (), np.float64)
        if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] < 3:
            continue
        xy, z_g = pts[:, :2], pts[:, 2]
        seg = np.diff(xy, axis=0)
        slen = dnp.hypot(seg[:, 0], seg[:, 1])
        keep = np.r_[True, slen > 1e-6]
        if int(keep.sum()) < 2:
            continue
        xy, z_g = xy[keep], z_g[keep]
        seg = np.diff(xy, axis=0)
        slen = dnp.hypot(seg[:, 0], seg[:, 1])
        s_g = np.r_[0.0, np.cumsum(slen)]
        tot_g = float(s_g[-1])
        if tot_g < 2.0:
            continue
        hw_g = float(c_g["w"]) * 0.5
        tang_g = seg / np.maximum(slen[:, None], 1e-9)
        pad = hw_g + 16.0
        gr_corrs.append((xy, s_g, tot_g, hw_g, z_g, tang_g, xy.min(0) - pad, xy.max(0) + pad))
    return gr_corrs


def _clamp_deck_reach_over_ground(left, right, el, er, z, gr_corrs, dd=None):
    """Clamp outward _slab_reach extensions el/er back toward left/right where they would intrude onto a nearby
    parallel ground carriageway (same-level gores or low clearances < 6.0 m below soffit)."""
    if not gr_corrs or len(left) < 2:
        return el, er
    el_out = np.asarray(el, np.float64).copy()
    er_out = np.asarray(er, np.float64).copy()
    mid_d = 0.5 * (left + right)
    seg_d = np.diff(mid_d, axis=0)
    ld = np.maximum(dnp.hypot(seg_d[:, 0], seg_d[:, 1]), 1e-9)
    td = seg_d / ld[:, None]
    td_row = np.vstack([td, td[-1:]])
    z_arr = np.asarray(z, np.float64)
    dd_use = float(dd) if dd is not None else float(DECK_DEPTH + GIRDER_D)
    lo_d, hi_d = mid_d.min(0), mid_d.max(0)
    for mid_g, s_g, tot_g, hw_g, z_g, tang_g, lo_g, hi_g in gr_corrs:
        if hi_d[0] < lo_g[0] or lo_d[0] > hi_g[0] or hi_d[1] < lo_g[1] or lo_d[1] > hi_g[1]:
            continue
        a, b = mid_g[:-1], mid_g[1:]
        ab = b - a
        l2 = np.maximum((ab * ab).sum(1), 1e-12)
        t_raw = ((mid_d[:, None, :] - a[None, :, :]) * ab[None, :, :]).sum(2) / l2[None, :]
        tc = np.clip(t_raw, 0.0, 1.0)
        proj = a[None, :, :] + tc[..., None] * ab[None, :, :]
        dd = dnp.hypot(*(mid_d[:, None, :] - proj).transpose(2, 0, 1))
        si = np.argmin(dd, axis=1)
        rr = np.arange(len(mid_d))
        s_at = s_g[si] + tc[rr, si] * np.sqrt(l2[si])
        s_ext = np.where((si == 0) & (t_raw[rr, 0] < 0.0), t_raw[rr, 0] * np.sqrt(l2[0]),
                         np.where((si == len(ab) - 1) & (t_raw[rr, -1] > 1.0),
                                  tot_g + (t_raw[rr, -1] - 1.0) * np.sqrt(l2[-1]), s_at))
        z_at = z_g[si] + tc[rr, si] * (z_g[si + 1] - z_g[si])
        tg_at = tang_g[si]
        u_lat_g = np.c_[-tg_at[:, 1], tg_at[:, 0]]
        lat_mid = ((mid_d - proj[rr, si]) * u_lat_g).sum(1)
        par_dot = np.abs((td_row * tg_at).sum(1))
        low_clear = (z_arr >= z_at - (TRIM_DZ[0] + 0.15)) & (z_arr < z_at + 6.0 + dd_use)
        active = ((s_ext >= -0.5) & (s_ext <= tot_g + 0.5) & (par_dot >= TRIM_ALONG_COS)
                  & (np.abs(lat_mid) > max(1.75, hw_g)) & low_clear)
        if not active.any():
            continue
        req_clear = hw_g + TRIM_GAP_M
        for i in np.flatnonzero(active).tolist():
            p_ref = proj[i, si[i]]
            ul = u_lat_g[i]
            sgn = 1.0 if float(lat_mid[i]) >= 0.0 else -1.0
            for e_arr, base_pt in ((el_out, left[i]), (er_out, right[i])):
                lat_e = float((e_arr[i] - p_ref)[0] * ul[0] + (e_arr[i] - p_ref)[1] * ul[1]) * sgn
                lat_b = float((base_pt - p_ref)[0] * ul[0] + (base_pt - p_ref)[1] * ul[1]) * sgn
                if lat_e < req_clear and lat_b > lat_e + 1e-4:
                    target_lat = min(lat_b, req_clear)
                    step_in = target_lat - lat_e
                    if step_in > 1e-4:
                        alpha = step_in / (lat_b - lat_e)
                        e_arr[i] = e_arr[i] + alpha * (base_pt - e_arr[i])
    return el_out, er_out


def _clamp_deck_reach_over_lower_decks(left, right, el, er, z, all_rb, dd=None, self_fid=None):
    """Clamp outward _slab_reach extensions el/er back so an upper deck never overhangs a lower parallel deck with < 6 m clearance."""
    if not all_rb or len(left) < 2:
        return el, er
    el_out = np.asarray(el, np.float64).copy()
    er_out = np.asarray(er, np.float64).copy()
    mid_d = 0.5 * (left + right)
    seg_d = np.diff(mid_d, axis=0)
    ld = np.maximum(dnp.hypot(seg_d[:, 0], seg_d[:, 1]), 1e-9)
    td = seg_d / ld[:, None]
    td_row = np.vstack([td, td[-1:]])
    z_arr = np.asarray(z, np.float64)
    dd_use = float(dd) if dd is not None else float(DECK_DEPTH + GIRDER_D)
    lo_d, hi_d = mid_d.min(0), mid_d.max(0)
    for (ol, or_, _ov, _om, oly, oz), oc in all_rb:
        if oz is None or oly != "base" or oc.get("tunnel") or len(ol) < 2:
            continue
        if self_fid is not None and oc.get("fid") is not None and oc.get("fid") == self_fid:
            continue
        mid_g = 0.5 * (ol + or_)
        seg_g = np.diff(mid_g, axis=0)
        sl_g = dnp.hypot(seg_g[:, 0], seg_g[:, 1])
        keep_g = np.r_[True, sl_g > 1e-6]
        if int(keep_g.sum()) < 2:
            continue
        mid_g = mid_g[keep_g]
        z_g = np.asarray(oz, np.float64)[keep_g]
        seg_g = np.diff(mid_g, axis=0)
        sl_g = dnp.hypot(seg_g[:, 0], seg_g[:, 1])
        s_g = np.r_[0.0, np.cumsum(sl_g)]
        tot_g = float(s_g[-1])
        if tot_g < 2.0:
            continue
        hw_lo_arr = 0.5 * dnp.hypot(*(ol - or_).T)[keep_g]
        hw_g = float(np.median(hw_lo_arr))
        tang_g = seg_g / np.maximum(sl_g[:, None], 1e-9)
        pad = hw_g + 16.0
        lo_g, hi_g = mid_g.min(0) - pad, mid_g.max(0) + pad
        if hi_d[0] < lo_g[0] or lo_d[0] > hi_g[0] or hi_d[1] < lo_g[1] or lo_d[1] > hi_g[1]:
            continue
        a, b = mid_g[:-1], mid_g[1:]
        ab = b - a
        l2 = np.maximum((ab * ab).sum(1), 1e-12)
        t_raw = ((mid_d[:, None, :] - a[None, :, :]) * ab[None, :, :]).sum(2) / l2[None, :]
        tc = np.clip(t_raw, 0.0, 1.0)
        proj = a[None, :, :] + tc[..., None] * ab[None, :, :]
        dd_xy = dnp.hypot(*(mid_d[:, None, :] - proj).transpose(2, 0, 1))
        si = np.argmin(dd_xy, axis=1)
        rr = np.arange(len(mid_d))
        s_at = s_g[si] + tc[rr, si] * np.sqrt(l2[si])
        s_ext = np.where((si == 0) & (t_raw[rr, 0] < 0.0), t_raw[rr, 0] * np.sqrt(l2[0]),
                         np.where((si == len(ab) - 1) & (t_raw[rr, -1] > 1.0),
                                  tot_g + (t_raw[rr, -1] - 1.0) * np.sqrt(l2[-1]), s_at))
        z_at = z_g[si] + tc[rr, si] * (z_g[si + 1] - z_g[si])
        hw_at = hw_lo_arr[si] + tc[rr, si] * (hw_lo_arr[si + 1] - hw_lo_arr[si])
        tg_at = tang_g[si]
        u_lat_g = np.c_[-tg_at[:, 1], tg_at[:, 0]]
        lat_mid = ((mid_d - proj[rr, si]) * u_lat_g).sum(1)
        par_dot = np.abs((td_row * tg_at).sum(1))
        low_clear = (z_arr > z_at + TRIM_DZ[0]) & (z_arr < z_at + 6.0 + dd_use)
        active = ((s_ext >= -0.5) & (s_ext <= tot_g + 0.5) & (par_dot >= TRIM_ALONG_COS)
                  & (np.abs(lat_mid) > max(1.75, hw_g)) & low_clear)
        if not active.any():
            continue
        for i in np.flatnonzero(active).tolist():
            soffit_clr = (float(z_arr[i]) - dd_use) - float(z_at[i])
            req_clear = float(hw_at[i]) + (1.15 if soffit_clr < 4.50 else float(TRIM_GAP_M))
            p_ref = proj[i, si[i]]
            ul = u_lat_g[i]
            sgn = 1.0 if float(lat_mid[i]) >= 0.0 else -1.0
            for e_arr, base_pt in ((el_out, left[i]), (er_out, right[i])):
                lat_e = float((e_arr[i] - p_ref)[0] * ul[0] + (e_arr[i] - p_ref)[1] * ul[1]) * sgn
                lat_b = float((base_pt - p_ref)[0] * ul[0] + (base_pt - p_ref)[1] * ul[1]) * sgn
                if lat_e < req_clear and lat_b > lat_e + 1e-4:
                    target_lat = min(lat_b, req_clear)
                    step_in = target_lat - lat_e
                    if step_in > 1e-4:
                        alpha = step_in / (lat_b - lat_e)
                        e_arr[i] = e_arr[i] + alpha * (base_pt - e_arr[i])
    return el_out, er_out


def _trim_upper_deck_over_lower_decks(rb, context=()):
    """Pull back outer facing edges of an upper deck hovering within < 4.5 m soffit clearance beside a parallel lower deck."""
    if not rb:
        return list(rb), set()
    corrs = []
    for (ol, or_, _ov, _om, oly, oz), oc in list(rb) + list(context or ()):
        if oz is None or oly != "base" or not oc.get("deck") or oc.get("tunnel") or len(ol) < 2:
            continue
        mid_g = 0.5 * (np.asarray(ol, np.float64) + np.asarray(or_, np.float64))
        seg_g = np.diff(mid_g, axis=0)
        sl_g = dnp.hypot(seg_g[:, 0], seg_g[:, 1])
        keep_g = np.r_[True, sl_g > 1e-6]
        if int(keep_g.sum()) < 2:
            continue
        mid_g = mid_g[keep_g]
        z_g = np.asarray(oz, np.float64)[keep_g]
        hw_arr = (0.5 * dnp.hypot(*(np.asarray(ol, np.float64) - np.asarray(or_, np.float64)).T))[keep_g]
        seg_g = np.diff(mid_g, axis=0)
        sl_g = dnp.hypot(seg_g[:, 0], seg_g[:, 1])
        s_g = np.r_[0.0, np.cumsum(sl_g)]
        tot_g = float(s_g[-1])
        if tot_g < 2.0:
            continue
        hw_med = float(np.median(hw_arr))
        tang_g = seg_g / np.maximum(sl_g[:, None], 1e-9)
        pad = hw_med + 16.0
        corrs.append((oc.get("fid"), mid_g, s_g, tot_g, hw_arr, hw_med, z_g, tang_g, mid_g.min(0) - pad, mid_g.max(0) + pad))
    if not corrs:
        return list(rb), set()
    out = []
    trimmed = set()
    for (left, right, v, m, layer, fz), c in rb:
        if fz is None or layer != "base" or not c.get("deck") or c.get("tunnel") or c.get("keep_edges") or len(left) < 2:
            out.append(((left, right, v, m, layer, fz), c))
            continue
        l_cur = np.asarray(left, np.float64).copy()
        r_cur = np.asarray(right, np.float64).copy()
        z_arr = np.asarray(fz, np.float64)
        dd_use = float(c.get("dd") or (DECK_DEPTH + GIRDER_D))
        mid_d = 0.5 * (l_cur + r_cur)
        seg_d = np.diff(mid_d, axis=0)
        ld = np.maximum(dnp.hypot(seg_d[:, 0], seg_d[:, 1]), 1e-9)
        td = seg_d / ld[:, None]
        td_row = np.vstack([td, td[-1:]])
        lo_d, hi_d = mid_d.min(0), mid_d.max(0)
        s_d = np.r_[0.0, np.cumsum(ld)]
        changed = False
        self_fid = c.get("fid")
        for fid_lo, mid_g, s_g, tot_g, hw_arr, hw_med, z_g, tang_g, lo_g, hi_g in corrs:
            if self_fid is not None and fid_lo is not None and fid_lo == self_fid:
                continue
            if hi_d[0] < lo_g[0] or lo_d[0] > hi_g[0] or hi_d[1] < lo_g[1] or lo_d[1] > hi_g[1]:
                continue
            a, b = mid_g[:-1], mid_g[1:]
            ab = b - a
            l2 = np.maximum((ab * ab).sum(1), 1e-12)
            t_raw = ((mid_d[:, None, :] - a[None, :, :]) * ab[None, :, :]).sum(2) / l2[None, :]
            tc = np.clip(t_raw, 0.0, 1.0)
            proj = a[None, :, :] + tc[..., None] * ab[None, :, :]
            dd_xy = dnp.hypot(*(mid_d[:, None, :] - proj).transpose(2, 0, 1))
            si = np.argmin(dd_xy, axis=1)
            rr = np.arange(len(mid_d))
            s_at = s_g[si] + tc[rr, si] * np.sqrt(l2[si])
            s_ext = np.where((si == 0) & (t_raw[rr, 0] < 0.0), t_raw[rr, 0] * np.sqrt(l2[0]),
                             np.where((si == len(ab) - 1) & (t_raw[rr, -1] > 1.0),
                                      tot_g + (t_raw[rr, -1] - 1.0) * np.sqrt(l2[-1]), s_at))
            z_at = z_g[si] + tc[rr, si] * (z_g[si + 1] - z_g[si])
            hw_at = hw_arr[si] + tc[rr, si] * (hw_arr[si + 1] - hw_arr[si])
            tg_at = tang_g[si]
            u_lat_g = np.c_[-tg_at[:, 1], tg_at[:, 0]]
            lat_mid = ((mid_d - proj[rr, si]) * u_lat_g).sum(1)
            par_dot = np.abs((td_row * tg_at).sum(1))
            soffit_clr = (z_arr - dd_use) - z_at
            active = ((s_ext >= -0.5) & (s_ext <= tot_g + 0.5) & (par_dot >= TRIM_ALONG_COS)
                      & (np.abs(lat_mid) > max(1.75, hw_med))
                      & (z_arr > z_at + TRIM_DZ[0]) & (soffit_clr > 0.35) & (soffit_clr < 4.50))
            if not active.any():
                continue
            push_l = np.zeros(len(mid_d), np.float64)
            push_r = np.zeros(len(mid_d), np.float64)
            dir_u = np.zeros((len(mid_d), 2), np.float64)
            max_p_arr = np.zeros(len(mid_d), np.float64)
            edge_v = l_cur - r_cur
            w_arr = np.maximum(dnp.hypot(edge_v[:, 0], edge_v[:, 1]), 1e-9)
            u_r_in = edge_v / w_arr[:, None]
            u_l_in = -u_r_in
            for i in range(len(mid_d)):
                p_ref = proj[i, si[i]]
                ul = u_lat_g[i]
                sgn = 1.0 if float(lat_mid[i]) >= 0.0 else -1.0
                dir_u[i] = ul * sgn
                w_row = float(w_arr[i])
                max_p_arr[i] = min(0.45 * w_row, max(0.0, w_row - 2.6))
                if not active[i] or max_p_arr[i] <= 1e-4:
                    continue
                req_clear = float(hw_at[i]) + 1.15
                lat_l = float((l_cur[i] - p_ref)[0] * ul[0] + (l_cur[i] - p_ref)[1] * ul[1]) * sgn
                lat_r = float((r_cur[i] - p_ref)[0] * ul[0] + (r_cur[i] - p_ref)[1] * ul[1]) * sgn
                if lat_l < req_clear and lat_r > lat_l + 0.5:
                    dot_l = float(u_l_in[i, 0] * dir_u[i, 0] + u_l_in[i, 1] * dir_u[i, 1])
                    if dot_l > 0.35:
                        push = min((req_clear - lat_l) / dot_l, max_p_arr[i])
                        if push > 1e-4:
                            push_l[i] = push
                elif lat_r < req_clear and lat_l > lat_r + 0.5:
                    dot_r = float(u_r_in[i, 0] * dir_u[i, 0] + u_r_in[i, 1] * dir_u[i, 1])
                    if dot_r > 0.35:
                        push = min((req_clear - lat_r) / dot_r, max_p_arr[i])
                        if push > 1e-4:
                            push_r[i] = push
            for p_arr in (push_l, push_r):
                nz = np.flatnonzero(p_arr > 0.0).tolist()
                k_pr = 0
                while k_pr < len(nz):
                    k_end = k_pr
                    while k_end + 1 < len(nz) and nz[k_end + 1] == nz[k_end] + 1:
                        k_end += 1
                    i0_r, i1_r = nz[k_pr], nz[k_end]
                    if i0_r > 0 and i1_r < len(mid_d) - 1 and (i1_r - i0_r + 1) <= 2 and float(s_d[i1_r + 1] - s_d[max(0, i0_r - 1)]) < 10.0:
                        p_arr[i0_r:i1_r + 1] = 0.0
                    k_pr = k_end + 1
                nz2 = np.flatnonzero(p_arr > 0.0).tolist()
                if nz2:
                    ramp_m = 10.0
                    feather = p_arr.copy()
                    for idx_p in nz2:
                        val_p = float(p_arr[idx_p])
                        for step_dir in (-1, 1):
                            j_p = idx_p + step_dir
                            while 0 <= j_p < len(mid_d) and p_arr[j_p] <= 0.0:
                                ds_p = abs(float(s_d[j_p] - s_d[idx_p]))
                                if ds_p >= ramp_m or float(par_dot[j_p]) < TRIM_ALONG_COS or float(z_arr[j_p] - z_at[j_p]) <= 0.25:
                                    break
                                cand_p = min(val_p * (1.0 - ds_p / ramp_m), max_p_arr[j_p])
                                if cand_p > feather[j_p]:
                                    feather[j_p] = cand_p
                                j_p += step_dir
                    # Max-envelope slope limit (<= 0.45 m/m) preserves clearance while preventing sharp
                    # width jumps or backward-folded dihedral slivers across closely spaced rows.
                    max_taper = 0.45
                    for k_f in range(1, len(mid_d)):
                        if float(par_dot[k_f]) < TRIM_ALONG_COS or float(z_arr[k_f] - z_at[k_f]) <= 0.25:
                            continue
                        ds_f = max(0.0, float(s_d[k_f] - s_d[k_f - 1]))
                        cand_f = min(float(feather[k_f - 1]) - max_taper * ds_f, float(max_p_arr[k_f]))
                        if cand_f > feather[k_f]:
                            feather[k_f] = cand_f
                    for k_b in range(len(mid_d) - 2, -1, -1):
                        if float(par_dot[k_b]) < TRIM_ALONG_COS or float(z_arr[k_b] - z_at[k_b]) <= 0.25:
                            continue
                        ds_b = max(0.0, float(s_d[k_b + 1] - s_d[k_b]))
                        cand_b = min(float(feather[k_b + 1]) - max_taper * ds_b, float(max_p_arr[k_b]))
                        if cand_b > feather[k_b]:
                            feather[k_b] = cand_b
                    p_arr[:] = feather
            if (push_l > 1e-4).any():
                l_cur = l_cur + u_l_in * push_l[:, None]
                changed = True
            if (push_r > 1e-4).any():
                r_cur = r_cur + u_r_in * push_r[:, None]
                changed = True
        if changed and self_fid is not None:
            trimmed.add(self_fid)
        out.append(((l_cur, r_cur, v, m, layer, fz) if changed else (left, right, v, m, layer, fz), c))
    return out, trimmed


def _gore_seal_parapet_clearance(c, mid_d):
    """Parapet exclusion radius for _seal_deck_gore_to_ground: short (<= 6.5 m) tile-border
    abutment stubs use a tight 0.65 m margin so un-barriered abutment rows can seal to an
    adjoining same-level parallel ground carriageway instead of being masked by a tile-border parapet."""
    if ((c.get("ct0") is not None or c.get("ct1") is not None)
            and c.get("abut") and len(mid_d) >= 2
            and float(dnp.hypot(*(mid_d[-1] - mid_d[0]))) <= 6.5):
        return 0.65
    return 5.0


def _seal_deck_gore_to_ground(left, right, el, er, z, gr_corrs, allow_l=None, allow_r=None):
    """Extend facing un-barriered deck slab edge el/er up to an adjoining same-level ground carriageway
    (hw_g + max(TRIM_GAP_M, 0.35)) when a small gore/median pocket <= MEDIAN_NOSE_M separates them."""
    if not gr_corrs or len(left) < 2:
        return el, er
    el_out = np.asarray(el, np.float64).copy()
    er_out = np.asarray(er, np.float64).copy()
    mid_d = 0.5 * (left + right)
    seg_d = np.diff(mid_d, axis=0)
    ld = np.maximum(dnp.hypot(seg_d[:, 0], seg_d[:, 1]), 1e-9)
    td = seg_d / ld[:, None]
    td_row = np.vstack([td, td[-1:]])
    z_arr = np.asarray(z, np.float64)
    lo_d, hi_d = mid_d.min(0), mid_d.max(0)
    for mid_g, s_g, tot_g, hw_g, z_g, tang_g, lo_g, hi_g in gr_corrs:
        if hi_d[0] < lo_g[0] or lo_d[0] > hi_g[0] or hi_d[1] < lo_g[1] or lo_d[1] > hi_g[1]:
            continue
        a, b = mid_g[:-1], mid_g[1:]
        ab = b - a
        l2 = np.maximum((ab * ab).sum(1), 1e-12)
        t_raw = ((mid_d[:, None, :] - a[None, :, :]) * ab[None, :, :]).sum(2) / l2[None, :]
        tc = np.clip(t_raw, 0.0, 1.0)
        proj = a[None, :, :] + tc[..., None] * ab[None, :, :]
        dd = dnp.hypot(*(mid_d[:, None, :] - proj).transpose(2, 0, 1))
        si = np.argmin(dd, axis=1)
        rr = np.arange(len(mid_d))
        s_at = s_g[si] + tc[rr, si] * np.sqrt(l2[si])
        s_ext = np.where((si == 0) & (t_raw[rr, 0] < 0.0), t_raw[rr, 0] * np.sqrt(l2[0]),
                         np.where((si == len(ab) - 1) & (t_raw[rr, -1] > 1.0),
                                  tot_g + (t_raw[rr, -1] - 1.0) * np.sqrt(l2[-1]), s_at))
        z_at = z_g[si] + tc[rr, si] * (z_g[si + 1] - z_g[si])
        tg_at = tang_g[si]
        u_lat_g = np.c_[-tg_at[:, 1], tg_at[:, 0]]
        lat_mid = ((mid_d - proj[rr, si]) * u_lat_g).sum(1)
        par_dot = np.abs((td_row * tg_at).sum(1))
        dz_abs = np.abs(z_arr - z_at)
        active = ((s_ext >= -0.5) & (s_ext <= tot_g + 0.5) & (par_dot >= TRIM_ALONG_COS)
                  & (np.abs(lat_mid) > max(2.0, hw_g)) & (dz_abs <= 0.35))
        if not active.any():
            continue
        # Leave clearance past hw_g for ground outer edge markings (up to 0.30 m wide) at ROAD_LIFT.
        req_clear = hw_g + max(TRIM_GAP_M, 0.33)
        for i in np.flatnonzero(active).tolist():
            p_ref = proj[i, si[i]]
            ul = u_lat_g[i]
            sgn = 1.0 if float(lat_mid[i]) >= 0.0 else -1.0
            lat_bl = float((left[i] - p_ref)[0] * ul[0] + (left[i] - p_ref)[1] * ul[1]) * sgn
            lat_br = float((right[i] - p_ref)[0] * ul[0] + (right[i] - p_ref)[1] * ul[1]) * sgn
            if lat_bl <= lat_br:
                if allow_l is not None and not allow_l[i]:
                    continue
                e_arr, lat_b, side_sgn = el_out, lat_bl, 1.0
            else:
                if allow_r is not None and not allow_r[i]:
                    continue
                e_arr, lat_b, side_sgn = er_out, lat_br, -1.0
            lat_e = float((e_arr[i] - p_ref)[0] * ul[0] + (e_arr[i] - p_ref)[1] * ul[1]) * sgn
            gap = lat_e - req_clear
            if lat_b > req_clear and 1e-4 < gap <= MEDIAN_NOSE_M:
                lat_v = left[i] - right[i]
                l_norm = float(dnp.hypot(lat_v[0], lat_v[1]))
                if l_norm > 1e-6:
                    u_out = (lat_v / l_norm) * side_sgn
                    denom = -(float(u_out[0] * ul[0] + u_out[1] * ul[1]) * sgn)
                    if denom >= 0.70:
                        e_arr[i] = e_arr[i] + u_out * (gap / denom)
                    else:
                        e_arr[i] = e_arr[i] - ul * (sgn * gap)
                else:
                    e_arr[i] = e_arr[i] - ul * (sgn * gap)
    return el_out, er_out


def _trim_parallel_deck_over_ground(rb, ground=()):
    """Pull back edges of bridge deck ribbons that overlap a nearby parallel ground carriageway stepped in Z
    below TRIM_DZ[0], keeping both the deck slab and road skin off the adjoining ground road."""
    if not rb or not ground:
        return list(rb), set()
    gr_corrs = _ground_corridors([c_g for c_g in ground if not c_g.get("apron")])
    if not gr_corrs:
        return list(rb), set()
    out = []
    trimmed = set()
    for (left, right, v, m, layer, fz), c in rb:
        if fz is None or layer != "base" or not c.get("deck") or c.get("tunnel") or c.get("keep_edges") or len(left) < 2:
            out.append(((left, right, v, m, layer, fz), c))
            continue
        l_cur = np.asarray(left, np.float64).copy()
        r_cur = np.asarray(right, np.float64).copy()
        z_arr = np.asarray(fz, np.float64)
        mid_d = 0.5 * (l_cur + r_cur)
        seg_d = np.diff(mid_d, axis=0)
        ld = np.maximum(dnp.hypot(seg_d[:, 0], seg_d[:, 1]), 1e-9)
        td = seg_d / ld[:, None]
        td_row = np.vstack([td, td[-1:]])
        lo_d, hi_d = mid_d.min(0), mid_d.max(0)
        changed = False
        for mid_g, s_g, tot_g, hw_g, z_g, tang_g, lo_g, hi_g in gr_corrs:
            if hi_d[0] < lo_g[0] or lo_d[0] > hi_g[0] or hi_d[1] < lo_g[1] or lo_d[1] > hi_g[1]:
                continue
            a, b = mid_g[:-1], mid_g[1:]
            ab = b - a
            l2 = np.maximum((ab * ab).sum(1), 1e-12)
            t_raw = ((mid_d[:, None, :] - a[None, :, :]) * ab[None, :, :]).sum(2) / l2[None, :]
            tc = np.clip(t_raw, 0.0, 1.0)
            proj = a[None, :, :] + tc[..., None] * ab[None, :, :]
            dd = dnp.hypot(*(mid_d[:, None, :] - proj).transpose(2, 0, 1))
            si = np.argmin(dd, axis=1)
            rr = np.arange(len(mid_d))
            s_at = s_g[si] + tc[rr, si] * np.sqrt(l2[si])
            s_ext = np.where((si == 0) & (t_raw[rr, 0] < 0.0), t_raw[rr, 0] * np.sqrt(l2[0]),
                             np.where((si == len(ab) - 1) & (t_raw[rr, -1] > 1.0),
                                      tot_g + (t_raw[rr, -1] - 1.0) * np.sqrt(l2[-1]), s_at))
            z_at = z_g[si] + tc[rr, si] * (z_g[si + 1] - z_g[si])
            tg_at = tang_g[si]
            u_lat_g = np.c_[-tg_at[:, 1], tg_at[:, 0]]
            lat_mid = ((mid_d - proj[rr, si]) * u_lat_g).sum(1)
            par_dot = np.abs((td_row * tg_at).sum(1))
            dz_rel = z_arr - z_at
            dz_abs = np.abs(dz_rel)
            active = ((s_ext >= -0.5) & (s_ext <= tot_g + 0.5) & (par_dot >= TRIM_ALONG_COS)
                      & (np.abs(lat_mid) > max(2.0, hw_g))
                      & (((dz_rel >= 0.08) & (dz_rel <= 3.25)) | ((dz_abs >= 0.08) & (dz_abs <= TRIM_DZ[0] + 0.15))))
            if not active.any():
                continue
            req_clear = hw_g + PARAPET_W + max(TRIM_GAP_M, 0.35)
            s_d = np.r_[0.0, np.cumsum(ld)]
            pushed_rows = []
            saved_rows = {}
            for i in np.flatnonzero(active).tolist():
                p_ref = proj[i, si[i]]
                ul = u_lat_g[i]
                sgn = 1.0 if float(lat_mid[i]) >= 0.0 else -1.0
                lat_l = float((l_cur[i] - p_ref)[0] * ul[0] + (l_cur[i] - p_ref)[1] * ul[1]) * sgn
                lat_r = float((r_cur[i] - p_ref)[0] * ul[0] + (r_cur[i] - p_ref)[1] * ul[1]) * sgn
                w_row = float(dnp.hypot(*(l_cur[i] - r_cur[i])))
                if lat_l < req_clear and lat_r > lat_l + 0.5:
                    push = min(req_clear - lat_l, 0.85 * w_row, lat_r - lat_l - 0.5)
                    if push > 1e-4:
                        saved_rows[i] = (l_cur[i].copy(), r_cur[i].copy(), changed)
                        l_cur[i] = l_cur[i] + ul * (sgn * push)
                        pushed_rows.append(i)
                        changed = True
                elif lat_r < req_clear and lat_l > lat_r + 0.5:
                    push = min(req_clear - lat_r, 0.85 * w_row, lat_l - lat_r - 0.5)
                    if push > 1e-4:
                        saved_rows[i] = (l_cur[i].copy(), r_cur[i].copy(), changed)
                        r_cur[i] = r_cur[i] + ul * (sgn * push)
                        pushed_rows.append(i)
                        changed = True
            # Revert isolated 1-2 row interior deck bites bounded by untrimmed rows on both sides.
            k_pr = 0
            while k_pr < len(pushed_rows):
                k_end = k_pr
                while k_end + 1 < len(pushed_rows) and pushed_rows[k_end + 1] == pushed_rows[k_end] + 1:
                    k_end += 1
                i0, i1 = pushed_rows[k_pr], pushed_rows[k_end]
                if i0 > 0 and i1 < len(mid_d) - 1 and (i1 - i0 + 1) <= 2 and float(s_d[i1 + 1] - s_d[max(0, i0 - 1)]) < 10.0:
                    for i_rev in range(i0, i1 + 1):
                        l_cur[i_rev], r_cur[i_rev] = saved_rows[i_rev][0], saved_rows[i_rev][1]
                    if not saved_rows[i0][2] and len(pushed_rows) == (i1 - i0 + 1):
                        changed = False
                k_pr = k_end + 1
        if changed and c.get("fid") is not None:
            trimmed.add(c.get("fid"))
        out.append(((l_cur, r_cur, v, m, layer, fz) if changed else (left, right, v, m, layer, fz), c))
    return out, trimmed


def _densify_base_ends(rbc, open_abuts=(), clip=None, clip_poly=None):
    """Subdivide draped base/frontage segments near open_abuts and deck tile-cut ends to <= 0.28 m spacing."""
    out = []
    STEP = 0.28
    ZONE = 6.0
    ab_xy = np.array([a[0] for a in open_abuts], np.float64) if open_abuts else np.zeros((0, 2), np.float64)
    q_poly = np.asarray(clip_poly, np.float64)[:, :2] if clip_poly is not None else None
    if q_poly is not None and len(q_poly) >= 3:
        ep_seg = np.roll(q_poly, -1, axis=0) - q_poly
        ep_l2 = np.maximum((ep_seg * ep_seg).sum(1), 1e-12)
    else:
        q_poly = None
    for (left, right, v, m, layer, fz), c in rbc:
        if len(left) < 2 or layer not in ("base", "frontage"):
            out.append(((left, right, v, m, layer, fz), c))
            continue
        is_cut_deck = (fz is not None and layer == "base" and (clip is not None or q_poly is not None) and bool(c.get("deck")))
        if fz is not None and not is_cut_deck:
            out.append(((left, right, v, m, layer, fz), c))
            continue
        if fz is None and not len(ab_xy):
            out.append(((left, right, v, m, layer, fz), c))
            continue
        mid = 0.5 * (left + right)
        seg = dnp.hypot(*np.diff(mid, axis=0).T)
        s = np.r_[0.0, np.cumsum(seg)]
        tot = float(s[-1])
        if tot <= STEP:
            out.append(((left, right, v, m, layer, fz), c))
            continue
        extra = []
        if is_cut_deck:
            for i in range(len(seg)):
                sa, sb = float(s[i]), float(s[i + 1])
                if (sb - sa) <= 0.30:
                    continue
                smid = 0.5 * (mid[i] + mid[i + 1])
                if clip is not None:
                    x0, y0, x1, y1 = clip
                    d_box = min(abs(float(smid[0]) - x0), abs(float(smid[0]) - x1),
                                abs(float(smid[1]) - y0), abs(float(smid[1]) - y1))
                else:
                    tf = np.clip(((smid[None, :] - q_poly) * ep_seg).sum(1) / ep_l2, 0.0, 1.0)
                    prj = q_poly + tf[:, None] * ep_seg
                    d_box = float(dnp.hypot(prj[:, 0] - smid[0], prj[:, 1] - smid[1]).min())
                if d_box <= 6.5:
                    n_sub = int(math.ceil((sb - sa) / STEP))
                    if n_sub >= 2:
                        extra.append(np.linspace(sa, sb, n_sub + 1)[1:-1])
        else:
            for i in range(len(seg)):
                sa, sb = float(s[i]), float(s[i + 1])
                if (sb - sa) > 0.30 and (sa < ZONE or sb > tot - ZONE):
                    smid = 0.5 * (mid[i] + mid[i + 1])
                    if float(dnp.hypot(ab_xy[:, 0] - smid[0], ab_xy[:, 1] - smid[1]).min()) <= ZONE:
                        n_sub = int(math.ceil((sb - sa) / STEP))
                        if n_sub >= 2:
                            extra.append(np.linspace(sa, sb, n_sub + 1)[1:-1])
        if not extra:
            out.append(((left, right, v, m, layer, fz), c))
            continue
        at = np.unique(np.concatenate([s] + extra))
        nl = np.c_[dnp.interp(at, s, left[:, 0]), dnp.interp(at, s, left[:, 1])]
        nr = np.c_[dnp.interp(at, s, right[:, 0]), dnp.interp(at, s, right[:, 1])]
        nv = dnp.interp(at, s, v)
        nfz = dnp.interp(at, s, fz) if fz is not None else None
        nc = c
        bk = c.get("bk")
        if bk is not None and len(bk) == len(s):
            nc = dict(nc, bk=dnp.interp(at, s, np.asarray(bk, np.float64)))
        cop = c.get("cop")
        if cop is not None:
            cop_a = np.asarray(cop, bool)
            if cop_a.ndim == 2 and cop_a.shape == (len(s), 2):
                nc = dict(nc, cop=np.column_stack((
                    dnp.interp(at, s, cop_a[:, 0].astype(np.float64)) >= 0.5,
                    dnp.interp(at, s, cop_a[:, 1].astype(np.float64)) >= 0.5,
                )))
            else:
                nc = {k_c: v_c for k_c, v_c in nc.items() if k_c != "cop"}
        if is_cut_deck and nc.get("_rp_orig") is None and nc.get("_ds_orig") is None:
            nc = dict(nc, _ds_orig=(left, right, v, fz, c))
        out.append(((nl, nr, nv, m, layer, nfz), nc))
    return out


def _is_audit_line_mat(m):
    ml = str(m).lower()
    return ("line_" in ml or "marking" in ml) and "crossing" not in ml and "zebra" not in ml and "arrow" not in ml


def _sanitize_mark_ribbons(rbc):
    """Split kinked (>26 deg) or long-curved (>29 deg) line markings with 0.56 m relief gaps and set back T/V touches."""
    SETBACK = 0.28
    PAIR_CLEAR = 0.38
    passthrough = []
    marks = []
    for r, c in rbc:
        left, right, v, m, layer, fz = r
        if layer != "mark" or not _is_audit_line_mat(m) or len(left) < 2:
            passthrough.append((r, c))
            continue
        mid = 0.5 * (left + right)
        seg = np.diff(mid, axis=0)
        slen = dnp.hypot(seg[:, 0], seg[:, 1])
        keep_v = np.r_[True, slen > 1e-4]
        if int(keep_v.sum()) < 2:
            continue
        if not bool(keep_v.all()):
            left, right, v = left[keep_v], right[keep_v], v[keep_v]
            fz = fz[keep_v] if fz is not None else None
            mid = 0.5 * (left + right)
            seg = np.diff(mid, axis=0)
            slen = dnp.hypot(seg[:, 0], seg[:, 1])
        s = np.r_[0.0, np.cumsum(slen)]
        tang = seg / np.maximum(slen[:, None], 1e-9)
        cuts = []
        seg_start = 0
        for i in range(1, len(tang)):
            adj_dot = float(tang[i - 1, 0] * tang[i, 0] + tang[i - 1, 1] * tang[i, 1])
            if adj_dot < 0.90:
                cuts.append((i, True))
                seg_start = i
                continue
            prev_t = tang[seg_start:i]
            min_cum = float(np.min(np.abs(prev_t[:, 0] * tang[i, 0] + prev_t[:, 1] * tang[i, 1])))
            if min_cum < 0.875:
                cuts.append((i, False))
                seg_start = i
        if not cuts:
            marks.append(((left, right, v, m, layer, fz), c))
            continue
        bounds = [(0, False)] + cuts + [(len(tang), False)]
        for bi in range(len(bounds) - 1):
            i0, kink_l = bounds[bi]
            i1, kink_r = bounds[bi + 1]
            sa = float(s[i0]) + (SETBACK if bi > 0 else 0.0)
            sb = float(s[i1]) - (SETBACK if bi + 1 < len(bounds) - 1 else 0.0)
            if (kink_l or kink_r) and (sb - sa) < 1.05:
                continue
            sub = _slice_ribbon_arc(left, right, v, fz, s, sa, sb)
            if sub is not None:
                nl, nr, nv, nfz = sub
                marks.append(((nl, nr, nv, m, layer, nfz), c))
    if len(marks) <= 1:
        return passthrough + marks

    # Rank longer / deck-fixed markings ahead of short stop-bars, gore stubs, and cross-street ends.
    meta = []
    for idx, ((l, r, _v, _m, _ly, fz), _c) in enumerate(marks):
        mid = 0.5 * (l + r)
        slen = dnp.hypot(*np.diff(mid, axis=0).T)
        tot = float(slen.sum())
        w_med = float(np.median(dnp.hypot(*(l - r).T)))
        lo = np.minimum(l.min(0), r.min(0))
        hi = np.maximum(l.max(0), r.max(0))
        z_est = float(np.median(fz)) if fz is not None else None
        meta.append((1 if fz is not None else 0, tot, idx, mid, slen, w_med, lo, hi, z_est))
    order = sorted(range(len(marks)), key=lambda k: (-meta[k][0], -meta[k][1], k))
    kept_segs = []
    trimmed_marks = []
    for ord_i in order:
        _is_dk, tot, idx, mid, slen, w_b, lo_b, hi_b, z_b = meta[ord_i]
        (l, r, v, m, ly, fz), c = marks[idx]
        s = np.r_[0.0, np.cumsum(slen)]
        seg_b = np.diff(mid, axis=0)
        tb = seg_b / np.maximum(slen[:, None], 1e-9)
        near_prior = []
        for lo_a, hi_a, a0, a1, ta, w_a, z_a in kept_segs:
            if hi_b[0] + PAIR_CLEAR + w_b < lo_a[0] - w_a or lo_b[0] - PAIR_CLEAR - w_b > hi_a[0] + w_a:
                continue
            if hi_b[1] + PAIR_CLEAR + w_b < lo_a[1] - w_a or lo_b[1] - PAIR_CLEAR - w_b > hi_a[1] + w_a:
                continue
            if z_a is not None and z_b is not None and abs(z_a - z_b) > 2.2:
                continue
            near_prior.append((a0, a1, ta, w_a))
        if not near_prior or tot <= 0.15:
            trimmed_marks.append((idx, (l, r, v, m, ly, fz), c))
            a0, a1 = mid[:-1], mid[1:]
            kept_segs.append((lo_b, hi_b, a0, a1, tb, w_b, z_b))
            continue
        step_s = 0.18
        ns = max(2, int(math.ceil(tot / step_s)) + 1)
        s_q = np.linspace(0.0, tot, ns)
        qx = dnp.interp(s_q, s, mid[:, 0])
        qy = dnp.interp(s_q, s, mid[:, 1])
        q_pts = np.c_[qx, qy]
        seg_idx = np.clip(np.searchsorted(s[1:], s_q, side="right"), 0, len(tb) - 1)
        q_t = tb[seg_idx]
        bad = np.zeros(ns, dtype=bool)
        for a0, a1, ta, w_a in near_prior:
            dots = np.abs(dnp.matmul(q_t, ta.T))
            angled = dots < 0.906
            if not angled.any():
                continue
            ab = a1 - a0
            l2 = np.maximum((ab * ab).sum(1), 1e-12)
            f = np.clip(((q_pts[:, None, :] - a0[None, :, :]) * ab[None, :, :]).sum(2) / l2[None, :], 0.0, 1.0)
            proj = a0[None, :, :] + f[..., None] * ab[None, :, :]
            dd = dnp.hypot(*(q_pts[:, None, :] - proj).transpose(2, 0, 1))
            thresh = 0.5 * (w_a + w_b) + PAIR_CLEAR
            hit_pair = angled & (dd <= thresh)
            bad |= hit_pair.any(axis=1)
        if not bad.any():
            trimmed_marks.append((idx, (l, r, v, m, ly, fz), c))
            kept_segs.append((lo_b, hi_b, mid[:-1], mid[1:], tb, w_b, z_b))
            continue
        good = ~bad
        runs = np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2)
        for ra, rb_i in runs:
            sa = float(s_q[ra])
            sb = float(s_q[rb_i - 1])
            if (sb - sa) < min(0.95, 0.85 * tot):
                continue
            sub = _slice_ribbon_arc(l, r, v, fz, s, sa, sb)
            if sub is not None:
                nl, nr, nv, nfz = sub
                nmid = 0.5 * (nl + nr)
                nslen = dnp.hypot(*np.diff(nmid, axis=0).T)
                ntb = np.diff(nmid, axis=0) / np.maximum(nslen[:, None], 1e-9)
                nlo = np.minimum(nl.min(0), nr.min(0))
                nhi = np.maximum(nl.max(0), nr.max(0))
                trimmed_marks.append((idx, (nl, nr, nv, m, ly, nfz), c))
                kept_segs.append((nlo, nhi, nmid[:-1], nmid[1:], ntb, w_b, z_b))
    trimmed_marks.sort(key=lambda x: x[0])
    return passthrough + [(r, c) for _i, r, c in trimmed_marks]


def _pt_inside_clip(pt, clip=None, clip_poly=None, margin=0.20):
    x, y = float(pt[0]), float(pt[1])
    if clip_poly is not None:
        q = np.asarray(clip_poly, np.float64)[:, :2]
        if len(q) >= 3:
            e = np.roll(q, -1, axis=0) - q
            el = np.maximum(dnp.hypot(e[:, 0], e[:, 1]), 1e-9)
            cr = (e[:, 0] * (y - q[:, 1]) - e[:, 1] * (x - q[:, 0])) / el
            return bool(np.all(cr >= margin) or np.all(cr <= -margin))
    if clip is not None:
        x0, y0, x1, y1 = clip
        return (x0 + margin) <= x <= (x1 - margin) and (y0 + margin) <= y <= (y1 - margin)
    return True


def _add_abutment_index_dashes(rbc, open_abuts, clip=None, clip_poly=None):
    """Bridge >15.2 m dashed/junction lane-line voids across open bridge abutments with a clean 2.0 m continuation dash."""
    if not open_abuts or not rbc:
        return rbc
    m_pts = []
    m_meta = []
    m_segs = []
    deck_spans = []
    for (l, r, _v, m, layer, fz), c in rbc:
        if len(l) < 2:
            continue
        mid = 0.5 * (l + r)
        if layer == "base" and fz is not None and not c.get("tunnel"):
            deck_spans.append((mid, float(np.median(dnp.hypot(*(l - r).T)))))
        if layer != "mark" or not _is_audit_line_mat(m):
            continue
        seg = np.diff(mid, axis=0)
        slen = dnp.hypot(seg[:, 0], seg[:, 1])
        s = np.r_[0.0, np.cumsum(slen)]
        tot = float(s[-1])
        if tot <= 1e-4:
            continue
        tang = seg / np.maximum(slen[:, None], 1e-9)
        w_m = float(np.median(dnp.hypot(*(l - r).T)))
        m_segs.append((mid[:-1], mid[1:], tang, w_m))
        ns = max(2, int(math.ceil(tot / 0.5)) + 1)
        sq = np.linspace(0.0, tot, ns)
        px = dnp.interp(sq, s, mid[:, 0])
        py = dnp.interp(sq, s, mid[:, 1])
        pz = dnp.interp(sq, s, fz) if fz is not None else np.full(ns, np.nan)
        for k in range(ns):
            if _pt_inside_clip((px[k], py[k]), clip=clip, clip_poly=clip_poly, margin=0.02):
                m_pts.append((float(px[k]), float(py[k]), float(pz[k])))
                m_meta.append((m, w_m))
    if not m_pts:
        return rbc
    pts_arr = np.asarray(m_pts, np.float64)

    def _clear_of_angled_marks(p0, p1, u_dir, w_d):
        q = np.linspace(0.0, 1.0, 6)[:, None] * (p1 - p0)[None, :] + p0[None, :]
        for a0, a1, ta, w_a in m_segs:
            dots = np.abs(ta[:, 0] * float(u_dir[0]) + ta[:, 1] * float(u_dir[1]))
            ang = dots < 0.906
            if not ang.any():
                continue
            ab = a1[ang] - a0[ang]
            l2 = np.maximum((ab * ab).sum(1), 1e-12)
            f = np.clip(((q[:, None, :] - a0[ang][None, :, :]) * ab[None, :, :]).sum(2) / l2[None, :], 0.0, 1.0)
            proj = a0[ang][None, :, :] + f[..., None] * ab[None, :, :]
            dd = dnp.hypot(*(q[:, None, :] - proj).transpose(2, 0, 1))
            if float(dd.min()) <= 0.5 * (w_a + w_d) + 0.40:
                return False
        return True

    added = []
    for pa, ua, za, wa in open_abuts:
        u_ax = np.asarray(ua, np.float64)
        u_lat = np.array([-u_ax[1], u_ax[0]], np.float64)
        rel = pts_arr[:, :2] - pa[None, :]
        s_out = rel[:, 0] * u_ax[0] + rel[:, 1] * u_ax[1]
        lat = rel[:, 0] * u_lat[0] + rel[:, 1] * u_lat[1]
        z_ok = ~np.isfinite(pts_arr[:, 2]) | (np.abs(pts_arr[:, 2] - (float(za) - DECK_SKIN)) <= 2.50)
        corr = (np.abs(lat) <= max(1.60, 0.52 * float(wa) + 0.65)) & z_ok
        out_m = corr & (s_out > 0.25) & (s_out <= 35.0)
        in_m = corr & (s_out <= 0.25) & (s_out >= -35.0)
        if not (out_m.any() and in_m.any()):
            continue
        out_idx = np.flatnonzero(out_m)
        in_idx = np.flatnonzero(in_m)
        best_gap = None
        best_pair = None
        for oi in out_idx:
            lm = np.abs(lat[in_idx] - lat[oi]) <= 0.55
            if not lm.any():
                continue
            cand_in = in_idx[lm]
            gaps = s_out[oi] - s_out[cand_in]
            gi = int(np.argmin(gaps))
            g = float(gaps[gi])
            if best_gap is None or g < best_gap:
                best_gap = g
                best_pair = (int(cand_in[gi]), int(oi))
        if best_gap is None or not (15.2 < best_gap <= 45.0):
            continue
        ii, oi = best_pair
        lat_c = 0.5 * (float(lat[ii]) + float(lat[oi]))
        mat_d, w_d = m_meta[ii]
        w_d = float(np.clip(w_d, 0.12, 0.25))
        s_out_near = float(s_out[oi])
        s_in_near = float(-s_out[ii])
        placed_out = False
        if s_out_near >= 4.2:
            p0 = pa + u_ax * 1.0 + u_lat * lat_c
            p1 = pa + u_ax * 3.0 + u_lat * lat_c
            if (_pt_inside_clip(p0, clip=clip, clip_poly=clip_poly)
                    and _pt_inside_clip(p1, clip=clip, clip_poly=clip_poly)
                    and _clear_of_angled_marks(p0, p1, u_ax, w_d)):
                hw_v = u_lat * (0.5 * w_d)
                nl = np.vstack([p0 + hw_v, p1 + hw_v])
                nr = np.vstack([p0 - hw_v, p1 - hw_v])
                nv = np.array([0.0, 0.2], np.float64)
                added.append(((nl, nr, nv, mat_d, "mark", None),
                              {"m": mat_d, "w": w_d, "fends": (0, 0), "abut_idx_dash": True,
                               "abut_idx_z": float(za) - DECK_SKIN}))
                placed_out = True
        rem_out = 1.2 if placed_out else s_out_near
        if (s_in_near + rem_out) > 15.2 and s_in_near >= 4.2:
            for d_in0, d_in1 in ((1.2, 3.2), (10.5, 12.5)):
                if s_in_near < d_in1 + 1.0:
                    continue
                p0 = pa - u_ax * d_in1 + u_lat * lat_c
                p1 = pa - u_ax * d_in0 + u_lat * lat_c
                on_dk = any(float(_seg_nearest_z(np.vstack([p0, p1]), dm, np.zeros(len(dm)))[0].max()) <= 0.5 * dw
                            for dm, dw in deck_spans)
                if (on_dk and _pt_inside_clip(p0, clip=clip, clip_poly=clip_poly)
                        and _pt_inside_clip(p1, clip=clip, clip_poly=clip_poly)
                        and _clear_of_angled_marks(p0, p1, u_ax, w_d)):
                    hw_v = u_lat * (0.5 * w_d)
                    nl = np.vstack([p0 + hw_v, p1 + hw_v])
                    nr = np.vstack([p0 - hw_v, p1 - hw_v])
                    nv = np.array([0.0, 0.2], np.float64)
                    nfz = np.full(2, float(za) - DECK_SKIN, np.float64)
                    added.append(((nl, nr, nv, mat_d, "mark", nfz), {"m": mat_d, "w": w_d, "deck": True, "fixed": True, "fends": (0, 0)}))
                    if (d_in0 + rem_out) <= 15.2:
                        break
    return list(rbc) + added


def _post_clean_mark_tris(P, T, M, RI, mats):
    """Decouple any residual 0.32 m XY hooked marking contacts left after terrain/boundary triangle clipping."""
    if not len(T):
        return T, M, RI
    line_mis = {i for i, m in enumerate(mats) if _is_audit_line_mat(m)}
    if not line_mis:
        return T, M, RI
    # Drop zero-area degenerate line-marking slivers before component hook cleanup.
    m_all = np.array([i for i in range(len(T)) if int(M[i]) in line_mis], dtype=np.int64)
    if len(m_all):
        tv_a = P[T[m_all]]
        ln_a = dnp.norm(np.cross(tv_a[:, 1] - tv_a[:, 0], tv_a[:, 2] - tv_a[:, 0]), axis=1)
        deg_m = ln_a <= 1e-9
        if deg_m.any():
            keep_deg = np.ones(len(T), dtype=bool)
            keep_deg[m_all[deg_m]] = False
            T = T[keep_deg]
            M = np.asarray(M)[keep_deg]
            RI = RI[keep_deg]
            if not len(T):
                return T, M, RI
    for _pass in range(3):
        m_idxs = np.array([i for i in range(len(T)) if int(M[i]) in line_mis], dtype=np.int64)
        if len(m_idxs) < 3:
            break
        mtv = P[T[m_idxs]]
        cr = np.cross(mtv[:, 1] - mtv[:, 0], mtv[:, 2] - mtv[:, 0])
        ln = dnp.norm(cr, axis=1)
        up_ok = np.abs(cr[:, 2] / np.maximum(ln, 1e-12)) > 0.5
        m_idxs = m_idxs[up_ok]
        if len(m_idxs) < 3:
            break
        mtv = P[T[m_idxs]]
        areas = 0.5 * dnp.norm(np.cross(mtv[:, 1] - mtv[:, 0], mtv[:, 2] - mtv[:, 0]), axis=1)
        n_m = len(m_idxs)
        par = list(range(n_m))

        def _find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        cell_sz = 0.33
        cells = {}
        for li in range(n_m):
            for vi in range(3):
                vx, vy = float(mtv[li, vi, 0]), float(mtv[li, vi, 1])
                gx, gy = int(math.floor(vx / cell_sz)), int(math.floor(vy / cell_sz))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for other in cells.get((gx + dx, gy + dy), ()):
                            if other != li and _find(other) != _find(li):
                                d_v = dnp.hypot(mtv[other, :, 0] - vx, mtv[other, :, 1] - vy)
                                if float(d_v.min()) <= 0.325:
                                    par[_find(other)] = _find(li)
                cells.setdefault((gx, gy), []).append(li)

        by_c = {}
        for li in range(n_m):
            by_c.setdefault(_find(li), []).append(li)

        drop_global = set()
        for loc in by_c.values():
            if len(loc) < 3 or float(areas[loc].sum()) < 0.25:
                continue
            pts2 = mtv[loc].reshape(-1, 3)[:, :2]
            u_pts2 = np.unique(np.round(pts2, 3), axis=0)
            p_pca = u_pts2 if len(u_pts2) >= 3 else pts2
            cen = p_pca.mean(axis=0)
            rel_p = p_pca - cen
            _vals, vecs = dnp.eigh(dnp.matmul(rel_p.T, rel_p))
            u = vecs[:, -1]
            nu = float(dnp.hypot(u[0], u[1]))
            u = np.array([1.0, 0.0]) if nu < 1e-9 else (u / nu)
            v_ax = np.array([-u[1], u[0]])
            rel = pts2 - cen
            pu = dnp.matmul(rel, u)
            pv = dnp.matmul(rel, v_ax)
            if float(pu.max() - pu.min()) < 1.5 or float(pv.max() - pv.min()) <= 0.85:
                continue
            dirs = []
            dir_locs = []
            for li in loc:
                tri2 = mtv[li, :, :2]
                best_l = 0.0
                best_e = None
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    d = tri2[b] - tri2[a]
                    el = float(dnp.hypot(d[0], d[1]))
                    if el > best_l:
                        best_l = el
                        best_e = d / max(el, 1e-9)
                if best_e is not None and best_l >= 0.90:
                    dirs.append(best_e)
                    dir_locs.append(li)
            if len(dirs) < 2:
                continue
            d_arr = np.asarray(dirs, np.float64)
            dots = np.abs(dnp.matmul(d_arr, d_arr.T))
            if float(dots.min()) >= 0.755:
                continue
            w_dir = np.array([float(areas[li]) for li in dir_locs], np.float64)
            scores = dnp.matmul(dots > 0.82, w_dir)
            u_dom = d_arr[int(np.argmax(scores))]
            min_locs = [dir_locs[k] for k in range(len(dir_locs)) if abs(float(d_arr[k, 0] * u_dom[0] + d_arr[k, 1] * u_dom[1])) < 0.76]
            if not min_locs:
                pi, pj = np.unravel_index(int(np.argmin(dots)), dots.shape)
                u_dom = d_arr[pi] if float(scores[pi]) >= float(scores[pj]) else d_arr[pj]
                min_locs = [dir_locs[k] for k in range(len(dir_locs)) if abs(float(d_arr[k, 0] * u_dom[0] + d_arr[k, 1] * u_dom[1])) < 0.82]
            maj_locs = [li for li in loc if li not in min_locs]
            if not maj_locs or not min_locs:
                continue
            maj_pts = mtv[maj_locs].reshape(-1, 3)[:, :2]
            dropped_any = False
            for li in min_locs:
                t_pts = mtv[li, :, :2]
                dx = t_pts[:, 0][:, None] - maj_pts[:, 0][None, :]
                dy = t_pts[:, 1][:, None] - maj_pts[:, 1][None, :]
                if float(dnp.hypot(dx, dy).min()) <= 3.00 or float(areas[loc].sum()) < 6.0:
                    drop_global.add(int(m_idxs[li]))
                    dropped_any = True
            if not dropped_any:
                # Long continuous curve exceeding 41 deg: create a clean relief break at the boundary pair
                best_d_seam = float("inf")
                seam_li = min_locs[0]
                for li in min_locs:
                    t_pts = mtv[li, :, :2]
                    d_m = float(dnp.hypot(t_pts[:, 0][:, None] - maj_pts[:, 0][None, :],
                                          t_pts[:, 1][:, None] - maj_pts[:, 1][None, :]).min())
                    if d_m < best_d_seam:
                        best_d_seam = d_m
                        seam_li = li
                seam_cen = mtv[seam_li, :, :2].mean(axis=0)
                for li in loc:
                    if float(dnp.hypot(*(mtv[li, :, :2].mean(axis=0) - seam_cen))) <= 1.25:
                        drop_global.add(int(m_idxs[li]))
            min_pts = mtv[min_locs].reshape(-1, 3)[:, :2]
            for li in loc:
                if int(m_idxs[li]) in drop_global or li in dir_locs:
                    continue
                t_pts = mtv[li, :, :2]
                d_maj = float(dnp.hypot(t_pts[:, 0][:, None] - maj_pts[:, 0][None, :], t_pts[:, 1][:, None] - maj_pts[:, 1][None, :]).min())
                d_min = float(dnp.hypot(t_pts[:, 0][:, None] - min_pts[:, 0][None, :], t_pts[:, 1][:, None] - min_pts[:, 1][None, :]).min())
                if d_maj <= 0.36 and d_min <= 0.36:
                    drop_global.add(int(m_idxs[li]))
        if not drop_global:
            break
        keep = np.array([i not in drop_global for i in range(len(T))], dtype=bool)
        T, M, RI = T[keep], M[keep], RI[keep]
    return T, M, RI


def _fill_post_clean_abutment_mark_voids(P, UV, T, M, RI, mats, grid_pack, lift=0.0, clip=None, clip_poly=None, ctx=(), ot_abc=None,
                                         gr_corrs=None, other_decks=None):
    """Bridge residual >15.4 m unmarked lane-line voids across bridge abutments on the final post-clean road mesh."""
    has_ot = ot_abc is not None and len(ot_abc[0]) > 0
    if not len(T) or (DECK_TOP not in mats and not has_ot):
        return P, UV, T, M, RI
    line_mis = [i for i, m in enumerate(mats) if _is_audit_line_mat(m)]
    if not line_mis:
        return P, UV, T, M, RI
    line_set = set(line_mis)
    top_mi = mats.index(DECK_TOP) if DECK_TOP in mats else -1
    tv = P[T]
    cr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    ln = dnp.norm(cr, axis=1)
    nz = cr[:, 2] / np.maximum(ln, 1e-12)
    asph_t = np.flatnonzero((M == top_mi) & (nz > 0.5)) if top_mi >= 0 else np.zeros(0, dtype=np.int64)
    mark_t = np.array([i for i in range(len(T)) if int(M[i]) in line_set and abs(float(nz[i])) > 0.5], dtype=np.int64)
    if not len(mark_t):
        return P, UV, T, M, RI

    def _weld_comps(tri_arr, offset=0):
        nt = len(tri_arr)
        par_l = list(range(nt))

        def _find_l(x):
            while par_l[x] != x:
                par_l[x] = par_l[par_l[x]]
                x = par_l[x]
            return x

        ql = np.round(tri_arr * 200.0).astype(np.int64)
        vm = {}
        for li_l in range(nt):
            for vi_l in range(3):
                key_l = (int(ql[li_l, vi_l, 0]), int(ql[li_l, vi_l, 1]), int(ql[li_l, vi_l, 2]))
                prev_l = vm.get(key_l)
                if prev_l is None:
                    vm[key_l] = li_l
                else:
                    ra_l, rb_l = _find_l(li_l), _find_l(prev_l)
                    if ra_l != rb_l:
                        par_l[rb_l] = ra_l
        groups = {}
        for li_l in range(nt):
            groups.setdefault(_find_l(li_l), []).append(li_l + offset)
        return groups

    # Group upward road DECK_TOP triangles separately so ot_abc wing strips can never merge or alter
    # an existing DECK_TOP component's PCA axis; only completely disjoint ot_abc components are added.
    tv_base = tv[asph_t] if len(asph_t) else np.zeros((0, 3, 3), dtype=np.float64)
    asph_comps = _weld_comps(tv_base, offset=0) if len(tv_base) else {}
    tv_parts = [tv_base] if len(tv_base) else []
    cur_off = len(tv_base)
    if has_ot:
        ot_tv = np.stack([ot_abc[0], ot_abc[1], ot_abc[2]], axis=1)
        ot_cr = np.cross(ot_tv[:, 1] - ot_tv[:, 0], ot_tv[:, 2] - ot_tv[:, 0])
        ot_ln = dnp.norm(ot_cr, axis=1)
        ot_up = (ot_cr[:, 2] / np.maximum(ot_ln, 1e-12)) > 0.5
        ot_up &= np.isfinite(ot_tv).all(axis=(1, 2))
        if ot_up.any():
            ot_tv_u = ot_tv[ot_up]
            ot_comps = _weld_comps(ot_tv_u, offset=0)
            if len(tv_base):
                bt_c_xy = tv_base.mean(axis=1)
                bt_cov = {}
                for bi in range(len(bt_c_xy)):
                    bx = int(dmath.floor(float(bt_c_xy[bi, 0]) / 2.0))
                    by = int(dmath.floor(float(bt_c_xy[bi, 1]) / 2.0))
                    bt_cov.setdefault((bx, by), []).append(float(bt_c_xy[bi, 2]))
                ot_c = ot_tv_u.mean(axis=1)
                keep_groups = []
                for g_idxs in ot_comps.values():
                    covered = False
                    for oi in g_idxs:
                        ox, oy, oz = float(ot_c[oi, 0]), float(ot_c[oi, 1]), float(ot_c[oi, 2])
                        gx = int(dmath.floor(ox / 2.0))
                        gy = int(dmath.floor(oy / 2.0))
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                for bz in bt_cov.get((gx + dx, gy + dy), ()):
                                    if abs(bz - oz) <= 1.0:
                                        covered = True
                                        break
                                if covered:
                                    break
                            if covered:
                                break
                        if covered:
                            break
                    if not covered:
                        keep_groups.append(g_idxs)
            else:
                keep_groups = list(ot_comps.values())
            for g_idxs in keep_groups:
                sub = ot_tv_u[g_idxs]
                tv_parts.append(sub)
                asph_comps[cur_off] = list(range(cur_off, cur_off + len(sub)))
                cur_off += len(sub)
    if not tv_parts:
        return P, UV, T, M, RI
    tv_deck = np.concatenate(tv_parts, axis=0) if len(tv_parts) > 1 else tv_parts[0]
    na = len(tv_deck)

    # Spatial index for exact deck surface Z lookup on upward deck triangles
    A_bt, B_bt, C_bt = tv_deck[:, 0], tv_deck[:, 1], tv_deck[:, 2]
    bt_grid = {}
    lo_bt = np.floor((np.minimum(np.minimum(A_bt, B_bt), C_bt)[:, :2] - 0.25) / 2.0).astype(np.int64)
    hi_bt = np.floor((np.maximum(np.maximum(A_bt, B_bt), C_bt)[:, :2] + 0.25) / 2.0).astype(np.int64)
    for bi in range(na):
        for gx in range(int(lo_bt[bi, 0]), int(hi_bt[bi, 0]) + 1):
            for gy in range(int(lo_bt[bi, 1]), int(hi_bt[bi, 1]) + 1):
                bt_grid.setdefault((gx, gy), []).append(bi)

    def _deck_z_at(px, py, z_ref):
        cand = bt_grid.get((int(dmath.floor(px / 2.0)), int(dmath.floor(py / 2.0))))
        if not cand:
            return None
        c = np.asarray(cand, np.int64)
        a, b, cc = A_bt[c], B_bt[c], C_bt[c]
        d = (b[:, 1] - cc[:, 1]) * (a[:, 0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (a[:, 1] - cc[:, 1])
        ok = np.abs(d) > 1e-12
        dd = np.where(ok, d, 1.0)
        l1 = ((b[:, 1] - cc[:, 1]) * (px - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (py - cc[:, 1])) / dd
        l2 = ((cc[:, 1] - a[:, 1]) * (px - cc[:, 0]) + (a[:, 0] - cc[:, 0]) * (py - cc[:, 1])) / dd
        l3 = 1.0 - l1 - l2
        inside = ok & (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
        if not inside.any():
            return None
        zv = (l1 * a[:, 2] + l2 * b[:, 2] + l3 * cc[:, 2])[inside]
        return float(zv[int(np.argmin(np.abs(zv - z_ref)))])

    ctx_abc = _ctx_deck_tris(ctx, gr_corrs=gr_corrs, other_decks=other_decks) if ctx else None
    chk_a, chk_b, chk_c = [A_bt], [B_bt], [C_bt]
    if ctx_abc is not None:
        chk_a.append(ctx_abc[0]); chk_b.append(ctx_abc[1]); chk_c.append(ctx_abc[2])
    if ot_abc is not None and len(ot_abc[0]):
        chk_a.append(ot_abc[0]); chk_b.append(ot_abc[1]); chk_c.append(ot_abc[2])
    A_chk = np.concatenate(chk_a) if len(chk_a) > 1 else A_bt
    B_chk = np.concatenate(chk_b) if len(chk_b) > 1 else B_bt
    C_chk = np.concatenate(chk_c) if len(chk_c) > 1 else C_bt
    chk_grid = _build_deck_grid(A_chk, B_chk, C_chk, cell=2.0, pad=1.45)

    m_tv = tv[mark_t]
    m_v_pts = m_tv.reshape(-1, 3)
    m_v_mi = np.repeat(M[mark_t], 3)

    # Precompute longest marking edge unit vectors and transverse widths per mark triangle.
    ang_edges = []
    m_dirs = np.zeros((len(m_tv), 2), dtype=np.float64)
    m_tri_pw = np.zeros(len(m_tv), dtype=np.float64)
    m_segs = []
    for li in range(len(m_tv)):
        tri2 = m_tv[li, :, :2]
        best_l = 0.0
        best_ab = None
        for ia, ib in ((0, 1), (1, 2), (2, 0)):
            d = tri2[ib] - tri2[ia]
            el = float(dnp.hypot(d[0], d[1]))
            if el > best_l:
                best_l = el
                best_ab = (tri2[ia], tri2[ib], d / max(el, 1e-9))
        if best_ab is not None:
            e01 = tri2[1] - tri2[0]
            e02 = tri2[2] - tri2[0]
            area2 = abs(float(e01[0] * e02[1] - e01[1] * e02[0]))
            m_tri_pw[li] = area2 / best_l if best_l >= 0.45 else 0.0
            m_dirs[li] = best_ab[2]
            m_segs.append((best_ab[0], best_ab[1], best_ab[2], float(m_tv[li, :, 2].mean()), int(M[mark_t[li]])))
            if best_l >= 0.60:
                ang_edges.append((best_ab[0], best_ab[1], best_ab[2], m_tv[li, :, :2]))
    m_v_u = np.repeat(m_dirs, 3, axis=0)
    m_v_pw = np.repeat(m_tri_pw, 3)
    m_seg_a = np.asarray([s[0] for s in m_segs], np.float64) if m_segs else np.zeros((0, 2), np.float64)
    m_seg_b = np.asarray([s[1] for s in m_segs], np.float64) if m_segs else np.zeros((0, 2), np.float64)
    m_seg_u = np.asarray([s[2] for s in m_segs], np.float64) if m_segs else np.zeros((0, 2), np.float64)
    m_seg_z = np.asarray([s[3] for s in m_segs], np.float64) if m_segs else np.zeros(0, np.float64)
    m_seg_mi = np.asarray([s[4] for s in m_segs], np.int64) if m_segs else np.zeros(0, np.int64)

    def _dash_clear_of_hooks(corners_xy, u_dir):
        lo_c = corners_xy.min(axis=0) - 0.42
        hi_c = corners_xy.max(axis=0) + 0.42
        ux, uy = float(u_dir[0]), float(u_dir[1])
        for _ea, _eb, eu, tri_xy in ang_edges:
            if (float(tri_xy[:, 0].max()) < float(lo_c[0]) or float(tri_xy[:, 0].min()) > float(hi_c[0])
                    or float(tri_xy[:, 1].max()) < float(lo_c[1]) or float(tri_xy[:, 1].min()) > float(hi_c[1])):
                continue
            dot = abs(float(eu[0]) * ux + float(eu[1]) * uy)
            if dot >= 0.855:
                continue
            dx = corners_xy[:, 0][:, None] - tri_xy[:, 0][None, :]
            dy = corners_xy[:, 1][:, None] - tri_xy[:, 1][None, :]
            if float(dnp.hypot(dx, dy).min()) <= 0.38:
                return False
        return True

    new_P, new_UV, new_T, new_M, new_RI = [], [], [], [], []
    n_cur = len(P)

    comp_groups = list(asph_comps.values())
    if len(comp_groups) >= 2:
        ncg = len(comp_groups)
        cg_pts = [tv_deck[g].reshape(-1, 3) for g in comp_groups]
        cg_lo = [pts[:, :2].min(0) for pts in cg_pts]
        cg_hi = [pts[:, :2].max(0) for pts in cg_pts]
        cg_u = []
        for pts_g in cg_pts:
            uxy = np.unique(np.round(pts_g[:, :2], 3), axis=0)
            p_g = uxy if len(uxy) >= 3 else pts_g[:, :2]
            rel_g = p_g - p_g.mean(axis=0)
            _vg, vecs_g = dnp.eigh(dnp.matmul(rel_g.T, rel_g))
            ug = vecs_g[:, -1]
            nug = float(dnp.hypot(ug[0], ug[1]))
            cg_u.append(np.array([1.0, 0.0], np.float64) if nug < 1e-9 else (ug / nug))
        cg_par = list(range(ncg))

        def _fcg(x):
            while cg_par[x] != x:
                cg_par[x] = cg_par[cg_par[x]]
                x = cg_par[x]
            return x

        for gi in range(ncg):
            for gj in range(gi + 1, ncg):
                if _fcg(gi) == _fcg(gj):
                    continue
                if abs(float(cg_u[gi][0] * cg_u[gj][0] + cg_u[gi][1] * cg_u[gj][1])) < 0.975:
                    continue
                if (cg_hi[gi][0] + 2.6 < cg_lo[gj][0] or cg_lo[gi][0] - 2.6 > cg_hi[gj][0]
                        or cg_hi[gi][1] + 2.6 < cg_lo[gj][1] or cg_lo[gi][1] - 2.6 > cg_hi[gj][1]):
                    continue
                # Merge only end-to-end longitudinal continuations along the same carriageway, never side-by-side
                # twin or staggered decks whose union tilts PCA u_ax diagonally across separate roads.
                u_ij = cg_u[gi]
                l_ij = np.array([-u_ij[1], u_ij[0]], np.float64)
                pa2, pb2 = cg_pts[gi][:, :2], cg_pts[gj][:, :2]
                p_a = dnp.matmul(pa2, u_ij)
                p_b = dnp.matmul(pb2, u_ij)
                long_ov = min(float(p_a.max()), float(p_b.max())) - max(float(p_a.min()), float(p_b.min()))
                lat_a_m = float(dnp.matmul(pa2, l_ij).mean())
                lat_b_m = float(dnp.matmul(pb2, l_ij).mean())
                if long_ov > 2.5 or abs(lat_a_m - lat_b_m) > 2.5:
                    continue
                pa_g, pb_g = cg_pts[gi], cg_pts[gj]
                dx_g = pa_g[:, 0][:, None] - pb_g[:, 0][None, :]
                dy_g = pa_g[:, 1][:, None] - pb_g[:, 1][None, :]
                dz_g = np.abs(pa_g[:, 2][:, None] - pb_g[:, 2][None, :])
                if np.any((dnp.hypot(dx_g, dy_g) <= 2.55) & (dz_g <= 1.50)):
                    cg_par[_fcg(gj)] = _fcg(gi)
        merged_map = {}
        for gi in range(ncg):
            merged_map.setdefault(_fcg(gi), []).append(gi)
        replaced_groups = []
        raw_fallbacks = []
        for g_list in merged_map.values():
            if len(g_list) >= 2:
                comb = []
                for gi in g_list:
                    comb.extend(comp_groups[gi])
                    raw_fallbacks.append((comp_groups[gi], "wide_fallback"))
                replaced_groups.append((comb, "narrow_only"))
            else:
                replaced_groups.append((comp_groups[g_list[0]], "both"))
        comp_groups = replaced_groups + raw_fallbacks
    else:
        comp_groups = [(g, "both") for g in comp_groups]

    comp_queue = [(g, m, False) for g, m in comp_groups]
    emitted_comp_ids = set()
    for a_idxs, grp_mode, force_raw_pca in comp_queue:
        if force_raw_pca and id(a_idxs) in emitted_comp_ids:
            continue
        dpts = tv_deck[a_idxs].reshape(-1, 3)
        uniq_xy = np.unique(np.round(dpts[:, :2], 3), axis=0)
        pts_pca = uniq_xy if len(uniq_xy) >= 3 else dpts[:, :2]
        cen = pts_pca.mean(axis=0)
        rel_d = pts_pca - cen
        _vals, vecs = dnp.eigh(dnp.matmul(rel_d.T, rel_d))
        u_ax = vecs[:, -1]
        nu = float(dnp.hypot(u_ax[0], u_ax[1]))
        u_ax = np.array([1.0, 0.0], np.float64) if nu < 1e-9 else (u_ax / nu)
        u_lat = np.array([-u_ax[1], u_ax[0]], np.float64)
        d_proj = dnp.matmul(dpts[:, :2] - cen, u_ax)
        d_lat = dnp.matmul(dpts[:, :2] - cen, u_lat)
        p_lo, p_hi = float(d_proj.min()), float(d_proj.max())
        lmaj = p_hi - p_lo
        lmin = float(d_lat.max() - d_lat.min())
        if lmaj < 8.0 or (lmaj < 16.0 and lmaj < 1.6 * max(lmin, 1e-6)) or lmaj < 1.05 * max(lmin, 1e-6):
            continue
        dz_med = float(np.median(dpts[:, 2]))

        def _make_deck_z_prof(dp_arr):
            bins_d = np.floor(dp_arr * 4.0).astype(np.int64)
            ub_d = np.unique(bins_d)
            if len(ub_d) >= 2:
                ps_d = np.array([float(np.median(dp_arr[bins_d == b])) for b in ub_d], dtype=np.float64)
                pz_d = np.array([float(np.median(dpts[bins_d == b, 2])) for b in ub_d], dtype=np.float64)
                return ps_d, pz_d
            return None

        z_prof = _make_deck_z_prof(d_proj)
        if (not force_raw_pca) and lmaj < 2.2 * max(lmin, 1e-6):
            # Obliquely clipped wide deck skins can rotate PCA slightly off the carriageway tangent;
            # align u_ax to the local lane-marking tangent when markings clearly agree with the deck axis.
            raw_u_ax = u_ax
            mp_pre = dnp.matmul(m_v_pts[:, :2] - cen, u_ax)
            z_ref_pre = np.interp(mp_pre, z_prof[0], z_prof[1]) if z_prof is not None else dz_med
            m_near_mask = (
                (dnp.hypot(m_v_pts[:, 0] - cen[0], m_v_pts[:, 1] - cen[1]) <= max(lmaj, lmin) * 0.75 + 15.0)
                & (np.abs(m_v_pts[:, 2] - z_ref_pre) <= 1.25)
                & (m_v_pw < 0.22)
                & (np.abs(dnp.matmul(m_v_u, u_ax)) >= 0.78)
            )
            if m_near_mask.any():
                u_cand = m_v_u[m_near_mask]
                sgn_u = np.where(dnp.matmul(u_cand, u_ax) >= 0.0, 1.0, -1.0)[:, None]
                u_med = np.median(u_cand * sgn_u, axis=0)
                nm = float(dnp.hypot(u_med[0], u_med[1]))
                if nm > 1e-6:
                    u_ax = u_med / nm
                    u_lat = np.array([-u_ax[1], u_ax[0]], np.float64)
                    d_proj = dnp.matmul(dpts[:, :2] - cen, u_ax)
                    d_lat = dnp.matmul(dpts[:, :2] - cen, u_lat)
                    p_lo, p_hi = float(d_proj.min()), float(d_proj.max())
                    lmaj = p_hi - p_lo
                    lmin = float(d_lat.max() - d_lat.min())
                    z_prof = _make_deck_z_prof(d_proj)
                    if abs(float(u_ax[0] * raw_u_ax[0] + u_ax[1] * raw_u_ax[1])) < 0.9994:
                        # Queue raw PCA fallback in case rotated markings mask a real abutment void.
                        comp_queue.append((a_idxs, grp_mode, True))
        half_w = max(1.5, 0.5 * lmin)
        # Match deck-width corridor parity: road_data asphalt excludes concrete deck parapets
        # (PARAPET_W per side), so include PARAPET_W inside the 0.90 deck half-width corridor;
        # on-deck ribbon emission still nudges segments strictly onto paved asphalt.
        half_w_corr = 0.90 * (half_w + PARAPET_W)
        ax_cos = 0.85 if lmaj < 2.0 * max(lmin, 1e-6) else 0.90

        rel_m = m_v_pts[:, :2] - cen
        mp = dnp.matmul(rel_m, u_ax)
        mlat = dnp.matmul(rel_m, u_lat)
        mz = m_v_pts[:, 2]
        # Interpolate local deck elevation along the span (endpoint-clamped outside [p_lo, p_hi])
        # matching world_audit.detect_lane_marking_discontinuity so steeply graded spans heal real
        # low/high abutment voids while rejecting floating paint and lower-level crossing roads.
        z_ref_m = np.interp(mp, z_prof[0], z_prof[1]) if z_prof is not None else np.full(len(mp), dz_med, dtype=np.float64)
        on_span_m = (mp >= p_lo - 0.25) & (mp <= p_hi + 0.25)
        z_tol_m = np.where(on_span_m, 0.85, 1.25)
        # Only on the inner median side facing a parallel twin DECK_TOP component (never outer edges or single decks),
        # allow off-span continuations within the 0.55 m collinear match band so shared median lines merging past
        # a twin abutment are bridged without relaxing single-deck parapet corridors.
        twin_pos = twin_neg = False
        if len(comp_groups) >= 2:
            for o_idxs, o_mode in comp_groups:
                if o_mode == "narrow_only" or o_idxs is a_idxs:
                    continue
                opts = tv_deck[o_idxs].reshape(-1, 3)
                o_dp = dnp.matmul(opts[:, :2] - cen, u_ax)
                o_lo, o_hi = float(o_dp.min()), float(o_dp.max())
                ov_l = min(p_hi, o_hi) - max(p_lo, o_lo)
                min_l = min(lmaj, o_hi - o_lo)
                if min_l < 8.0 or ov_l < 0.5 * min_l:
                    continue
                if abs(float(np.median(opts[:, 2])) - dz_med) > 1.50:
                    continue
                o_dl = dnp.matmul(opts[:, :2] - cen, u_lat)
                o_lmin, o_lmax = float(o_dl.min()), float(o_dl.max())
                if o_lmin >= float(d_lat.max()) - 1.0 and o_lmin <= float(d_lat.max()) + 4.0:
                    twin_pos = True
                elif o_lmax <= float(d_lat.min()) + 1.0 and o_lmax >= float(d_lat.min()) - 4.0:
                    twin_neg = True
        off_lat_lim = np.where(
            mlat >= 0.0,
            half_w_corr + (0.55 if twin_pos else 0.0),
            half_w_corr + (0.55 if twin_neg else 0.0),
        )
        corr_lat_lim = np.where(on_span_m, half_w_corr, off_lat_lim)
        corr_base = (
            (np.abs(mlat) <= corr_lat_lim)
            & (np.abs(mz - z_ref_m) <= z_tol_m)
            & (np.abs(dnp.matmul(m_v_u, u_ax)) >= ax_cos)
        )
        if grp_mode == "narrow_only":
            if not (corr_base & (m_v_pw < 0.22)).any():
                continue
        elif not (corr_base & (m_v_pw < 0.42)).any():
            continue

        seg_cos = min(0.90, ax_cos)
        if len(m_seg_a):
            m_seg_s = dnp.matmul(0.5 * (m_seg_a + m_seg_b) - cen, u_ax)
            seg_z_ref = np.interp(m_seg_s, z_prof[0], z_prof[1]) if z_prof is not None else np.full(len(m_seg_s), dz_med, dtype=np.float64)
            seg_z_tol = np.where((m_seg_s >= p_lo - 0.25) & (m_seg_s <= p_hi + 0.25), 0.85, 1.25)
            seg_ok = (np.abs(m_seg_z - seg_z_ref) <= seg_z_tol) & (np.abs(dnp.matmul(m_seg_u, u_ax)) >= seg_cos)
        else:
            seg_ok = np.zeros(0, bool)
        if seg_ok.any():
            sa_p = dnp.matmul(m_seg_a[seg_ok] - cen, u_ax)
            sb_p = dnp.matmul(m_seg_b[seg_ok] - cen, u_ax)
            sa_l = dnp.matmul(m_seg_a[seg_ok] - cen, u_lat)
            sb_l = dnp.matmul(m_seg_b[seg_ok] - cen, u_lat)
            seg_s0 = np.minimum(sa_p, sb_p)
            seg_s1 = np.maximum(sa_p, sb_p)
            seg_l_lo = np.minimum(sa_l, sb_l)
            seg_l_hi = np.maximum(sa_l, sb_l)
            seg_mi = m_seg_mi[seg_ok]
            seg_z = m_seg_z[seg_ok]
        else:
            seg_s0 = seg_s1 = seg_l_lo = seg_l_hi = seg_z = np.zeros(0, np.float64)
            seg_mi = np.zeros(0, np.int64)

        for _end_s, p_end, sgn in (("lo", p_lo, -1.0), ("hi", p_hi, 1.0)):
            covered_narrow = False
            pw_passes = ((0.22, 65.0),) if grp_mode == "narrow_only" else ((0.22, 65.0), (0.42, 45.0))
            for pw_lim, gap_cap in pw_passes:
                # Only widen beyond narrow (<0.22 m) lane lines when no narrow collinear pair
                # covers this abutment end within <=15 m, so wide solid edge lines on multi-lane
                # decks never spawn spurious ticks while single-lane 0.35 m edge-only decks heal.
                if pw_lim > 0.22 and covered_narrow:
                    break
                check_only = (grp_mode == "wide_fallback" and pw_lim <= 0.22)
                corr = corr_base & (m_v_pw < pw_lim)
                if not corr.any():
                    continue
                mp_c, mlat_c, mi_c = mp[corr], mlat[corr], m_v_mi[corr]
                mxy_c, mu_c, mpw_c = m_v_pts[corr, :2], m_v_u[corr], m_v_pw[corr]
                out_side = ((mp_c - p_end) * sgn > 0.25) & ((mp_c - p_end) * sgn <= 55.0)
                in_side = ((p_end - mp_c) * sgn >= -0.25) & ((p_end - mp_c) * sgn <= min(55.0, lmaj))
                if not (out_side.any() and in_side.any()):
                    continue
                out_p, out_l = mp_c[out_side], mlat_c[out_side]
                in_p, in_l, in_mi = mp_c[in_side], mlat_c[in_side], mi_c[in_side]
                out_xy, out_uv, out_pw_c = mxy_c[out_side], mu_c[out_side], mpw_c[out_side]
                in_xy, in_uv, in_pw_c = mxy_c[in_side], mu_c[in_side], mpw_c[in_side]
                # Evaluate each lateral lane offset independently so an unbroken edge/sibling line
                # never masks a multi-dash marking void in another lane on the same carriageway.
                lane_used = []
                emitted_lanes = []
                order_oi = np.argsort(out_l)
                for oi in order_oi:
                    ol = float(out_l[oi])
                    if any(abs(ol - ul) <= 0.85 for ul in lane_used):
                        continue
                    lm_i = np.abs(in_l - ol) <= 0.55
                    if not lm_i.any():
                        continue
                    cand_in = np.flatnonzero(lm_i)
                    i_near = int(cand_in[int(np.argmin((p_end - in_p[cand_in]) * sgn))])
                    il_ref = float(in_l[i_near])
                    # Match outward markings strictly within <= 0.55 m of the deck marking's true lateral offset
                    # so a curved approach marking drifting laterally never masks a real collinear abutment void.
                    lm_o = np.abs(out_l - il_ref) <= 0.55
                    if not lm_o.any():
                        continue
                    lane_used.append(il_ref)
                    cand_out = np.flatnonzero(lm_o)
                    o_near = int(cand_out[int(np.argmin((out_p[cand_out] - p_end) * sgn))])
                    s_out_near = max(0.0, float((out_p[o_near] - p_end) * sgn))
                    s_in_near = max(0.0, float((p_end - in_p[i_near]) * sgn))
                    gap_lane = s_out_near + s_in_near
                    if pw_lim <= 0.22 and gap_lane <= 15.0:
                        covered_narrow = True
                    if check_only:
                        continue
                    if not (15.0 < gap_lane <= gap_cap):
                        continue
                    if any(abs(il_ref - ul) <= 0.85 for ul in emitted_lanes):
                        continue
                    in_u, out_u = in_uv[i_near], out_uv[o_near]
                    if abs(float(in_u[0] * out_u[0] + in_u[1] * out_u[1])) < 0.85:
                        continue
                    lat_c = 0.5 * (float(in_l[i_near]) + float(out_l[o_near]))
                    if len(seg_s0):
                        in_lane_seg = (seg_l_lo >= il_ref - 0.52) & (seg_l_hi <= il_ref + 0.52)
                        lane_ivals = sorted(
                            (float(a), float(b)) for a, b in zip(seg_s0[in_lane_seg].tolist(), seg_s1[in_lane_seg].tolist())
                        )
                        lane_iv_meta = [
                            (float(a), float(b), 0.5 * (float(la) + float(lb)))
                            for a, b, la, lb in zip(
                                seg_s0[in_lane_seg].tolist(),
                                seg_s1[in_lane_seg].tolist(),
                                seg_l_lo[in_lane_seg].tolist(),
                                seg_l_hi[in_lane_seg].tolist(),
                            )
                        ]
                    else:
                        lane_ivals = []
                        lane_iv_meta = []
                    w_lo = float(min(p_end - sgn * s_in_near, p_end + sgn * s_out_near))
                    w_hi = float(max(p_end - sgn * s_in_near, p_end + sgn * s_out_near))
                    lat_a_override = None
                    if lane_ivals:
                        cur_s, max_uncov = w_lo, 0.0
                        for iv0, iv1 in lane_ivals:
                            if iv1 <= cur_s:
                                continue
                            if iv0 >= w_hi:
                                break
                            if iv0 > cur_s:
                                max_uncov = max(max_uncov, iv0 - cur_s)
                            cur_s = max(cur_s, min(iv1, w_hi))
                        max_uncov = max(max_uncov, w_hi - cur_s)
                        if max_uncov <= 15.0:
                            # If an interior marking sits inside il_ref +/- 0.52 yet stops >= 1.5 m short of
                            # the abutment (leaving a real >= 7.5 m unpainted abutment gap while a far-side
                            # mark creates a > 15 m void), bridge only that actual abutment-straddling gap.
                            abut_cov = any(iv0 <= p_end + 1.5 and iv1 >= p_end - 1.5 for iv0, iv1 in lane_ivals)
                            if abut_cov or s_out_near < 1.5:
                                continue
                            best_in = None
                            for iv0, iv1, ivl in lane_iv_meta:
                                if iv1 <= w_lo or iv0 >= w_hi:
                                    continue
                                near_s = iv1 if sgn > 0.0 else iv0
                                d_in = float((p_end - near_s) * sgn)
                                if 1.5 <= d_in < s_in_near:
                                    if best_in is None or d_in < best_in[0]:
                                        best_in = (d_in, ivl)
                            if best_in is None or (best_in[0] + s_out_near) < 7.5:
                                continue
                            s_in_near = best_in[0]
                            lat_a_override = best_in[1]
                    mat_i = int(in_mi[i_near])
                    u_out_v = u_ax * float(sgn)
                    ep_xy = cen + u_ax * p_end
                    # Match deck/approach stripe width on wide edge-line fallbacks while keeping narrow lines 0.15 m.
                    if pw_lim > 0.22:
                        w_match = max(float(in_pw_c[i_near]), float(out_pw_c[o_near]))
                        hw_rib = 0.5 * min(0.35, max(0.15, w_match))
                    else:
                        hw_rib = 0.075
                    end_m_z = np.abs(d_proj - p_end) <= 1.2
                    ez = float(np.median(dpts[end_m_z, 2])) if end_m_z.any() else dz_med

                    s_a_rib = -min(s_in_near, lmaj - 0.5)
                    s_b_rib = s_out_near
                    # Use the transverse centerline of the anchor marking end (not a single corner vertex).
                    if lat_a_override is not None:
                        lat_a_rib = float(lat_a_override)
                    else:
                        in_s_all = (p_end - in_p) * sgn
                        in_end_m = lm_i & (np.abs(in_s_all - s_in_near) <= 0.35)
                        lat_a_rib = float(np.mean(in_l[in_end_m])) if in_end_m.any() else float(in_l[i_near])
                    out_s_all = (out_p - p_end) * sgn
                    out_end_m = lm_o & (np.abs(out_s_all - s_out_near) <= 0.35)
                    lat_b_rib = float(np.mean(out_l[out_end_m])) if out_end_m.any() else float(out_l[o_near])
                    span_ab = max(s_b_rib - s_a_rib, 1e-6)
                    # Anchor C1 lateral slopes d(lat)/ds from deck/approach marking tangents; zero out tiny
                    # diagonal-edge wobble (< 0.025) and enforce Fritsch-Carlson monotone clamp so the ribbon
                    # never bows outside [min(lat_a, lat_b), max(lat_a, lat_b)].
                    dlat_ab = lat_b_rib - lat_a_rib
                    m_lim = min(0.12, 3.0 * abs(dlat_ab) / span_ab)
                    u_in_s = float(in_u[0] * u_out_v[0] + in_u[1] * u_out_v[1])
                    u_in_l = float(in_u[0] * u_lat[0] + in_u[1] * u_lat[1])
                    if u_in_s < 0.0:
                        u_in_s, u_in_l = -u_in_s, -u_in_l
                    raw_m0 = u_in_l / max(u_in_s, 0.5)
                    m0_rib = 0.0 if abs(raw_m0) < 0.025 or raw_m0 * dlat_ab <= 0.0 else max(-m_lim, min(m_lim, raw_m0))
                    u_out_s = float(out_u[0] * u_out_v[0] + out_u[1] * u_out_v[1])
                    u_out_l = float(out_u[0] * u_lat[0] + out_u[1] * u_lat[1])
                    if u_out_s < 0.0:
                        u_out_s, u_out_l = -u_out_s, -u_out_l
                    raw_m1 = u_out_l / max(u_out_s, 0.5)
                    m1_rib = 0.0 if abs(raw_m1) < 0.025 or raw_m1 * dlat_ab <= 0.0 else max(-m_lim, min(m_lim, raw_m1))

                    def _lat_at(sv):
                        t = max(0.0, min(1.0, (sv - s_a_rib) / span_ab))
                        t2 = t * t
                        t3 = t2 * t
                        return (
                            (2.0 * t3 - 3.0 * t2 + 1.0) * lat_a_rib
                            + (t3 - 2.0 * t2 + t) * (m0_rib * span_ab)
                            + (-2.0 * t3 + 3.0 * t2) * lat_b_rib
                            + (t3 - t2) * (m1_rib * span_ab)
                        )

                    def _hw_vec_at(sv):
                        d_s = 0.25
                        cm_pt = ep_xy + u_out_v * (sv - d_s) + u_lat * _lat_at(sv - d_s)
                        cp_pt = ep_xy + u_out_v * (sv + d_s) + u_lat * _lat_at(sv + d_s)
                        dv = cp_pt - cm_pt
                        nl = float(dnp.hypot(dv[0], dv[1]))
                        tv_s = dv / nl if nl > 1e-9 else u_out_v
                        nv_s = np.array([-tv_s[1], tv_s[0]], dtype=np.float64)
                        if float(nv_s[0] * u_lat[0] + nv_s[1] * u_lat[1]) < 0.0:
                            nv_s = -nv_s
                        return nv_s * hw_rib

                    # Exclude interior existing lane-line intervals while allowing flush connection at both anchors.
                    s_lo_void = min(p_end + sgn * s_a_rib, p_end + sgn * s_b_rib) + 0.35
                    s_hi_void = max(p_end + sgn * s_a_rib, p_end + sgn * s_b_rib) - 0.35
                    int_ivals = [
                        (iv0, iv1) for iv0, iv1 in lane_ivals
                        if iv1 > s_lo_void and iv0 < s_hi_void
                    ]

                    def _eval_station_z(xy_pair, is_out):
                        s_xy = dnp.matmul(xy_pair - cen, u_ax)
                        z_ref_q = (
                            np.interp(s_xy, z_prof[0], z_prof[1])
                            if z_prof is not None
                            else np.full(len(s_xy), dz_med, dtype=np.float64)
                        )
                        zs_d = [_deck_z_at(float(pt[0]), float(pt[1]), float(zr_pt)) for pt, zr_pt in zip(xy_pair, z_ref_q)]
                        if not is_out:
                            if not all(zv is not None for zv in zs_d):
                                return None
                            zq = np.asarray(zs_d, np.float64) + LIFT["mark"]
                            if float(np.max(np.abs(zq - z_ref_q))) > 0.85:
                                return None
                            return zq
                        if grid_pack is None:
                            return None
                        g_arr, gi0, gj0 = grid_pack
                        zf_q = _grid_surface_floor(xy_pair, g_arr, gi0, gj0, np.full(len(xy_pair), np.nan))
                        if not np.all(np.isfinite(zf_q)):
                            return None
                        zq = zf_q + LIFT["mark"] + float(lift) + (0.002 if not lift else 0.0)
                        if float(np.max(np.abs(zq - z_ref_q))) > 1.25:
                            return None
                        return zq

                    def _emit_ribbon_seg(sa, sb, is_out, v0_uv, v1_uv):
                        nonlocal n_cur
                        c0 = ep_xy + u_out_v * sa + u_lat * _lat_at(sa)
                        c1 = ep_xy + u_out_v * sb + u_lat * _lat_at(sb)
                        s_c0 = float(dnp.matmul(c0 - cen, u_ax))
                        s_c1 = float(dnp.matmul(c1 - cen, u_ax))
                        d_lo, d_hi = min(s_c0, s_c1) - 0.15, max(s_c0, s_c1) + 0.15
                        if any(iv1 >= d_lo and iv0 <= d_hi for iv0, iv1 in int_ivals):
                            return False
                        if len(seg_s0):
                            sm_lo = max(d_lo, s_lo_void)
                            sm_hi = min(d_hi, s_hi_void)
                            if sm_hi > sm_lo:
                                lat_mid_c = 0.5 * (_lat_at(sa) + _lat_at(sb))
                                s_mid_c = 0.5 * (s_c0 + s_c1)
                                zr_c = float(np.interp(s_mid_c, z_prof[0], z_prof[1])) if z_prof is not None else dz_med
                                sm_hit = (
                                    (seg_mi == mat_i)
                                    & (seg_s1 >= sm_lo)
                                    & (seg_s0 <= sm_hi)
                                    & (np.maximum(seg_l_lo - lat_mid_c, lat_mid_c - seg_l_hi) <= 1.25)
                                    & (np.abs(seg_z - zr_c) <= 0.45)
                                )
                                if sm_hit.any():
                                    return False
                        hw0 = _hw_vec_at(sa)
                        hw1 = _hw_vec_at(sb)
                        q4_base = np.vstack([c0 - hw0, c0 + hw0, c1 + hw1, c1 - hw1])
                        if not is_out:
                            # If an on-deck ribbon segment clips slightly past the paved asphalt edge or conflicts
                            # with an adjacent concrete curb lip, nudge it gently inward (<= 0.50 m) onto clear
                            # deck asphalt rather than skipping the segment or dropping below the deck.
                            lat_m = 0.5 * (_lat_at(sa) + _lat_at(sb))
                            in_sgn = -1.0 if lat_m > 0.0 else 1.0
                            nudges = (0.0, 0.15, 0.30, 0.45, 0.50)
                        else:
                            in_sgn = 0.0
                            nudges = (0.0,)
                        chosen = None
                        for nudge_in in nudges:
                            shift_v = u_lat * (in_sgn * nudge_in)
                            q4_n = q4_base + shift_v[None, :]
                            zq_n = _eval_station_z(q4_n, is_out)
                            if zq_n is None:
                                continue
                            if not all(_pt_inside_clip(pt, clip=clip, clip_poly=clip_poly, margin=0.05) for pt in q4_n):
                                continue
                            if not _dash_clear_of_hooks(q4_n, u_out_v):
                                continue
                            c0_n, c1_n = c0 + shift_v, c1 + shift_v
                            q_pts_n = [
                                np.array([float(q4_n[0, 0]), float(q4_n[0, 1]), float(zq_n[0])]),
                                np.array([float(q4_n[1, 0]), float(q4_n[1, 1]), float(zq_n[1])]),
                                np.array([float(q4_n[2, 0]), float(q4_n[2, 1]), float(zq_n[2])]),
                                np.array([float(q4_n[3, 0]), float(q4_n[3, 1]), float(zq_n[3])]),
                                np.array([float(q4_n[:, 0].mean()), float(q4_n[:, 1].mean()), float(zq_n.mean())]),
                            ]
                            if is_out:
                                if _pts_conflict_with_decks(
                                    q_pts_n, A_chk, B_chk, C_chk, chk_grid, cell=2.0,
                                    strict_v=False, fascia_edge=True,
                                ):
                                    continue
                            else:
                                # On-deck points already sit flush on bne_bridge_asphalt (+LIFT["mark"]); check only
                                # vertical interior collisions against decks (so a sloped deck's own uphill triangle
                                # edge 0.9 m away cannot falsely reject a flush on-deck marking).
                                hit_dk = False
                                for qpt in q_pts_n:
                                    vx, vy, vz = float(qpt[0]), float(qpt[1]), float(qpt[2])
                                    qcand = chk_grid.get((int(dmath.floor(vx / 2.0)), int(dmath.floor(vy / 2.0))))
                                    if not qcand:
                                        continue
                                    qc = np.asarray(qcand, np.int64)
                                    qa, qb, qcc = A_chk[qc], B_chk[qc], C_chk[qc]
                                    vd = ((qb[:, 1] - qcc[:, 1]) * (qa[:, 0] - qcc[:, 0])
                                          + (qcc[:, 0] - qb[:, 0]) * (qa[:, 1] - qcc[:, 1]))
                                    vok = np.abs(vd) > 1e-12
                                    vdd = np.where(vok, vd, 1.0)
                                    vl1 = ((qb[:, 1] - qcc[:, 1]) * (vx - qcc[:, 0])
                                           + (qcc[:, 0] - qb[:, 0]) * (vy - qcc[:, 1])) / vdd
                                    vl2 = ((qcc[:, 1] - qa[:, 1]) * (vx - qcc[:, 0])
                                           + (qa[:, 0] - qcc[:, 0]) * (vy - qcc[:, 1])) / vdd
                                    vl3 = 1.0 - vl1 - vl2
                                    vin = vok & (vl1 >= -0.01) & (vl2 >= -0.01) & (vl3 >= -0.01)
                                    if vin.any():
                                        vdz = vz - (vl1 * qa[:, 2] + vl2 * qb[:, 2] + vl3 * qcc[:, 2])[vin]
                                        if ((vdz >= -2.20) & (vdz <= 0.55) & ((vdz < -0.015) | (vdz > 0.045))).any():
                                            hit_dk = True
                                            break
                                if hit_dk:
                                    continue
                            chosen = (q4_n, zq_n, c0_n, c1_n, q_pts_n)
                            break
                        if chosen is None:
                            return False
                        q4, zq, c0, c1, q_pts_chk = chosen
                        if is_out:
                            if _cdae_inv.is_enabled():
                                if not _cdae_inv.check_abutment_fill_dash(q4, zq, ez, ep_xy, c0, c1):
                                    return False
                            else:
                                # Never drape a synthetic ribbon segment down a steep embankment slope or cut wall.
                                if float(np.max(zq) - np.min(zq)) > 0.35:
                                    return False
                                d_ab_m = float(dnp.hypot(*(0.5 * (c0 + c1) - ep_xy)))
                                if d_ab_m <= 5.0 and (ez - float(np.min(zq))) > 0.55:
                                    return False
                            for pt_k, zk in zip(q4, zq):
                                z_dk = _deck_z_at(float(pt_k[0]), float(pt_k[1]), float(zk))
                                if z_dk is not None and z_dk - float(zk) > 0.25:
                                    return False
                            z_dk_c = _deck_z_at(float(q4[:, 0].mean()), float(q4[:, 1].mean()), float(zq.mean()))
                            if z_dk_c is not None and z_dk_c - float(zq.mean()) > 0.25:
                                return False
                            # Also reject ground-side ribbon sub-quads running directly beneath or alongside
                            # an adjacent deck edge (within 1.05 m XY and [-2.48, -0.25] m Z) so synthetic
                            # ribbons never trigger deck-sinking-into-road near concrete curbs or narrowings.
                            for qpt in q_pts_chk:
                                vx, vy, vz = float(qpt[0]), float(qpt[1]), float(qpt[2])
                                qcand = chk_grid.get((int(dmath.floor(vx / 2.0)), int(dmath.floor(vy / 2.0))))
                                if not qcand:
                                    continue
                                qc = np.asarray(qcand, np.int64)
                                qa, qb, qcc = A_chk[qc], B_chk[qc], C_chk[qc]
                                e0 = np.stack([qa, qb, qcc], axis=1)
                                e1 = np.stack([qb, qcc, qa], axis=1)
                                eab = e1[:, :, :2] - e0[:, :, :2]
                                el2 = np.maximum((eab * eab).sum(axis=2), 1e-12)
                                et = np.clip(((qpt[:2] - e0[:, :, :2]) * eab).sum(axis=2) / el2, 0.0, 1.0)
                                ep = e0[:, :, :2] + et[:, :, None] * eab
                                d_seg = dnp.hypot(ep[:, :, 0] - vx, ep[:, :, 1] - vy)
                                ez_d = e0[:, :, 2] + et * (e1[:, :, 2] - e0[:, :, 2])
                                dz_d = vz - ez_d
                                if ((d_seg <= 1.05) & (dz_d >= -2.48) & (dz_d <= -0.25)).any():
                                    return False
                        v3d = np.c_[q4, zq]
                        nrm_chk = np.cross(v3d[1] - v3d[0], v3d[2] - v3d[0])
                        t_pair = (np.array([[0, 1, 2], [0, 2, 3]], np.int64)
                                  if float(nrm_chk[2]) >= 0.0 else np.array([[0, 2, 1], [0, 3, 2]], np.int64))
                        new_P.append(v3d)
                        new_UV.append(np.array([[0.0, v0_uv], [1.0, v0_uv], [1.0, v1_uv], [0.0, v1_uv]], np.float64))
                        new_T.append(t_pair + n_cur)
                        new_M.append(np.array([mat_i], M.dtype))
                        new_RI.append(np.array([-1, -1], RI.dtype))
                        n_cur += 4
                        return True

                    placed_pts = [-s_in_near, s_out_near]

                    def _max_span_gap(pts_sorted):
                        s_arr = sorted(pts_sorted)
                        return max((b - a for a, b in zip(s_arr[:-1], s_arr[1:])), default=0.0)

                    # Partition [s_a_rib + 0.02, s_b_rib - 0.02] into <= 1.8 m segments, splitting cleanly at s = 0
                    # so no quad bridges diagonally across the deck-to-approach seam.
                    sub_ranges = []
                    s_start_emit = s_a_rib + 0.02
                    s_end_emit = s_b_rib - 0.02
                    if s_start_emit < -0.05 and s_end_emit > 0.05:
                        sub_ranges.append((s_start_emit, 0.0, False))
                        sub_ranges.append((0.0, s_end_emit, True))
                    elif s_end_emit > s_start_emit + 0.25:
                        sub_ranges.append((s_start_emit, s_end_emit, 0.5 * (s_start_emit + s_end_emit) > 0.0))

                    v_uv = 0.0
                    for r0, r1, is_out_seg in sub_ranges:
                        rlen = r1 - r0
                        if rlen <= 0.05:
                            continue
                        n_seg = max(1, int(dmath.ceil(rlen / 1.8)))
                        knots = np.linspace(r0, r1, n_seg + 1)
                        for ki in range(n_seg):
                            sa_k = float(knots[ki])
                            sb_k = float(knots[ki + 1])
                            v_next = v_uv + (sb_k - sa_k) * 0.10
                            if _emit_ribbon_seg(sa_k, sb_k, is_out_seg, v_uv, v_next):
                                placed_pts.extend([sa_k, sb_k])
                            elif (not is_out_seg) and ki == n_seg - 1 and sb_k == 0.0 and sa_k <= -0.95:
                                # On skewed or flared abutments where p_end leads the paved slab edge by
                                # ~0.15-0.25 m, try a short inset on-deck segment seated cleanly on deck asphalt.
                                for sb_in in (-0.25, -0.35):
                                    for span_in in (1.00, 0.70):
                                        sa_in = max(sa_k, sb_in - span_in)
                                        if sb_in - sa_in >= 0.45 and _emit_ribbon_seg(
                                            sa_in, sb_in, False, v_uv, v_uv + (sb_in - sa_in) * 0.10
                                        ):
                                            placed_pts.extend([sa_in, sb_in])
                                            break
                                    else:
                                        continue
                                    break
                            v_uv = v_next
                    if len(placed_pts) > 2:
                        emitted_lanes.append(il_ref)
                        emitted_comp_ids.add(id(a_idxs))
                    if pw_lim <= 0.22 and _max_span_gap(placed_pts) <= 14.5:
                        covered_narrow = True

    if not new_T:
        return P, UV, T, M, RI
    M_ext = np.concatenate([np.repeat(m_arr, 2) for m_arr in new_M])
    return (
        np.vstack([P] + new_P),
        np.vstack([UV] + new_UV),
        np.vstack([T] + new_T),
        np.concatenate([M, M_ext]),
        np.concatenate([RI] + new_RI),
    )


def _order_seam_tris_first(P, T, M, RI, mats, open_abuts):
    """Place flush abutment-collar road/asphalt triangles ahead of distant parallel roads within each material."""
    if not len(T) or not open_abuts:
        return T, M, RI
    paved_mis = {i for i, m in enumerate(mats) if str(m).startswith("road_") or "asphalt" in str(m)}
    if not paved_mis:
        return T, M, RI
    is_paved = np.array([int(m) in paved_mis for m in M], dtype=bool)
    if not is_paved.any():
        return T, M, RI
    tv = P[T]
    prio = np.ones(len(T), dtype=np.int32)
    for pa, ua, za, wa in open_abuts:
        ux, uy = float(ua[0]), float(ua[1])
        dx = tv[:, :, 0] - float(pa[0])
        dy = tv[:, :, 1] - float(pa[1])
        s_out = dx * ux + dy * uy
        lat = np.abs(-dx * uy + dy * ux)
        dz = np.abs(tv[:, :, 2] - float(za))
        collar_v = (s_out >= -0.80) & (s_out <= 3.20) & (lat <= 0.55 * float(wa) + 1.20) & (dz <= 0.12)
        hit_t = is_paved & collar_v.any(axis=1) & (dz.max(axis=1) <= 0.22)
        prio[hit_t] = 0
    if not (prio == 0).any() or (prio == 0).all():
        return T, M, RI
    perm = np.argsort(prio, kind="mergesort")
    return T[perm], M[perm], RI[perm]


def _trim_abut_shoulder_steps(fP, fUV, fT, src, lifts_src, open_abuts, grid, i0, j0, lift=0.0, cell=GRID_M):
    """Trim outer-shoulder draped sub-triangles right at open bridge abutments where an adjacent embankment/hillside
    forces z_floor > 0.12 m away from the bridge deck while the roadway centreline itself meets the deck cleanly."""
    if not len(fP) or not len(fT) or not open_abuts:
        return fP, fUV, fT, src
    ny, nx = grid.shape
    if nx < 2 or ny < 2:
        return fP, fUV, fT, src
    active_abuts = []
    for pa, ua, za, wa in open_abuts:
        px = float(pa[0]) + 0.6 * float(ua[0])
        py = float(pa[1]) + 0.6 * float(ua[1])
        gx, gy = px / cell, py / cell
        li = max(0, min(nx - 2, int(dmath.floor(gx)) - int(i0)))
        lj = max(0, min(ny - 2, int(dmath.floor(gy)) - int(j0)))
        fx = min(max(gx - (li + i0), 0.0), 1.0)
        fy = min(max(gy - (lj + j0), 0.0), 1.0)
        au, bu = float(grid[lj, li]), float(grid[lj, li + 1])
        cu, du = float(grid[lj + 1, li]), float(grid[lj + 1, li + 1])
        z_c = (1.0 - fy) * ((1.0 - fx) * au + fx * bu) + fy * ((1.0 - fx) * cu + fx * du)
        if not math.isfinite(z_c) or abs((z_c + float(lift)) - float(za)) <= 0.95:
            active_abuts.append((pa, ua, float(za), float(wa)))
    if not active_abuts:
        return fP, fUV, fT, src

    for pa, ua, za, wa in active_abuts:
        ux, uy = float(ua[0]), float(ua[1])
        half_lat = 0.60 * wa + 3.5
        for _ in range(4):
            if not len(fT):
                break
            tv = fP[fT]
            dx = tv[:, :, 0] - float(pa[0])
            dy = tv[:, :, 1] - float(pa[1])
            s_out = dx * ux + dy * uy
            lat = np.abs(-dx * uy + dy * ux)
            in_zone = ((s_out.max(axis=1) >= -0.25) & (s_out.min(axis=1) <= 1.35)
                       & (lat.min(axis=1) <= half_lat))
            if not in_zone.any():
                break
            tl_tri = lifts_src[src][:, None]
            z_fin = tv[:, :, 2] + tl_tri
            step_hi = (s_out >= -0.20) & (s_out <= 1.35) & ((z_fin - za) > 0.12) & (lat > 0.18 * wa)
            span_mix = in_zone & step_hi.any(axis=1) & (lat.min(axis=1) <= 0.22 * wa)
            if not span_mix.any():
                break
            sub = fT[span_mix]
            s_sub = src[span_mix]
            d01 = fP[sub[:, 0], :2] - fP[sub[:, 1], :2]
            d12 = fP[sub[:, 1], :2] - fP[sub[:, 2], :2]
            d20 = fP[sub[:, 2], :2] - fP[sub[:, 0], :2]
            e01 = (d01 * d01).sum(axis=1)
            e12 = (d12 * d12).sum(axis=1)
            e20 = (d20 * d20).sum(axis=1)
            if float(np.maximum(e01, np.maximum(e12, e20)).max()) <= 0.16:
                break
            which = np.argmax(np.c_[e01, e12, e20], axis=1)
            rr = np.arange(len(sub))
            a = sub[rr, which]
            b = sub[rr, (which + 1) % 3]
            c = sub[rr, (which + 2) % 3]
            pm = 0.5 * (fP[a] + fP[b])
            zf_m = _grid_surface_floor(pm[:, :2], grid, i0, j0, pm[:, 2], cell=cell)
            pm[:, 2] = np.maximum(pm[:, 2], zf_m)
            m_idx = len(fP) + rr
            fP = np.vstack([fP, pm])
            fUV = np.vstack([fUV, 0.5 * (fUV[a] + fUV[b])])
            fT = np.vstack([fT[~span_mix], np.c_[a, m_idx, c], np.c_[m_idx, b, c]])
            src = np.concatenate([src[~span_mix], s_sub, s_sub])
        if len(fT):
            tv = fP[fT]
            dx = tv[:, :, 0] - float(pa[0])
            dy = tv[:, :, 1] - float(pa[1])
            s_out = dx * ux + dy * uy
            lat = np.abs(-dx * uy + dy * ux)
            tl_tri = lifts_src[src][:, None]
            z_fin = tv[:, :, 2] + tl_tri
            bad_v = (s_out >= -0.20) & (s_out <= 1.25) & (lat <= half_lat) & ((z_fin - za) > 0.12)
            drop_t = bad_v.any(axis=1) & (lat.mean(axis=1) > 0.18 * wa)
            if drop_t.any():
                fT = fT[~drop_t]
                src = src[~drop_t]
    return fP, fUV, fT, src


def _pre_subdivide_abut_step_collar(fP, fUV, fT, src, open_abuts, grid, i0, j0, cell=GRID_M, max_e2=0.068, lift=0.0):
    """Pre-subdivide abutment-terminating approach collars facing a steep (>0.45 m) terrain step within 3.6 m."""
    if not len(fP) or not len(fT) or not open_abuts:
        return fP, fUV, fT, src
    z_fl0 = _grid_surface_floor(fP[:, :2], grid, i0, j0, fP[:, 2], cell=cell)
    z_lat0 = _grid_local_lat_z(fP[:, :2], grid, i0, j0, fP[:, 2], cell=cell)
    step_abuts = []
    tv0 = fP[fT]
    for pa, ua, za, wa in open_abuts:
        if float(wa) < 8.5:
            continue
        ux, uy = float(ua[0]), float(ua[1])
        dxv = fP[:, 0] - float(pa[0])
        dyv = fP[:, 1] - float(pa[1])
        sv = dxv * ux + dyv * uy
        lv = np.abs(-dxv * uy + dyv * ux)
        end_m = (sv >= -0.25) & (sv <= 0.22) & (lv <= 0.52 * float(wa)) & (np.abs((fP[:, 2] + float(lift)) - float(za)) <= 0.30)
        if not np.any(end_m):
            continue
        if not np.any(((z_lat0[end_m] + float(lift)) - float(za)) <= 0.13):
            continue
        z_chk = np.maximum(fP[:, 2], z_fl0) + float(lift)
        has_step = np.any((sv >= 0.35) & (sv <= 3.4) & (lv <= 0.60 * float(wa) + 2.0) & ((z_chk - float(za)) > 0.45))
        if not has_step:
            continue
        dxt = tv0[:, :, 0] - float(pa[0])
        dyt = tv0[:, :, 1] - float(pa[1])
        st = dxt * ux + dyt * uy
        lt = np.abs(-dxt * uy + dyt * ux)
        if np.any((st.min(axis=1) < -0.60) & (st.max(axis=1) > -0.10) & (lt.min(axis=1) <= 0.50 * float(wa))):
            continue
        step_abuts.append((pa, ua, float(za), float(wa)))
    if not step_abuts:
        return fP, fUV, fT, src
    for _ in range(5):
        if not len(fT):
            break
        tv = fP[fT, :2]
        near = np.zeros(len(fT), dtype=bool)
        for pa, ua, za, wa in step_abuts:
            ux, uy = float(ua[0]), float(ua[1])
            dx = tv[:, :, 0] - float(pa[0])
            dy = tv[:, :, 1] - float(pa[1])
            s_out = dx * ux + dy * uy
            lat = np.abs(-dx * uy + dy * ux)
            near |= (
                (s_out.min(axis=1) >= -0.35)
                & (s_out.min(axis=1) <= 1.50)
                & (s_out.max(axis=1) <= 3.20)
                & (lat.min(axis=1) <= 0.55 * wa + 0.8)
            )
        if not near.any():
            break
        idx_n = np.flatnonzero(near)
        sub = fT[idx_n]
        d01 = fP[sub[:, 0], :2] - fP[sub[:, 1], :2]
        d12 = fP[sub[:, 1], :2] - fP[sub[:, 2], :2]
        d20 = fP[sub[:, 2], :2] - fP[sub[:, 0], :2]
        e01 = (d01 * d01).sum(axis=1)
        e12 = (d12 * d12).sum(axis=1)
        e20 = (d20 * d20).sum(axis=1)
        need = np.maximum(e01, np.maximum(e12, e20)) > max_e2
        if not need.any():
            break
        sub_c = sub[need]
        which_c = np.argmax(np.c_[e01[need], e12[need], e20[need]], axis=1)
        rr_c = np.arange(len(sub_c))
        ac = sub_c[rr_c, which_c]
        bc_v = sub_c[rr_c, (which_c + 1) % 3]
        pm_c = 0.5 * (fP[ac] + fP[bc_v])
        zl_c = _grid_local_lat_z(pm_c[:, :2], grid, i0, j0, pm_c[:, 2], cell=cell)
        zf_c = _grid_surface_floor(pm_c[:, :2], grid, i0, j0, pm_c[:, 2], cell=cell)
        ok_step = np.ones(len(pm_c), dtype=bool)
        for pa, ua, za, wa in step_abuts:
            dxp = pm_c[:, 0] - float(pa[0])
            dyp = pm_c[:, 1] - float(pa[1])
            da = dnp.hypot(dxp, dyp)
            s_m = dxp * float(ua[0]) + dyp * float(ua[1])
            l_m = np.abs(-dxp * float(ua[1]) + dyp * float(ua[0]))
            in_ab = (da <= 6.0) & (l_m <= 0.60 * wa + 1.5)
            post_fl = np.where((np.maximum(pm_c[:, 2], zl_c) + float(lift)) > za + 0.006, zl_c, zf_c)
            lim_z = np.where(s_m <= 0.25, 0.13, 0.95)
            ok_step &= ~in_ab | (((post_fl + float(lift)) - za) <= lim_z)
        if not ok_step.any():
            break
        need_idx = np.flatnonzero(need)[ok_step]
        idx_hit = idx_n[need_idx]
        keep_m = np.ones(len(fT), dtype=bool)
        keep_m[idx_hit] = False
        sub_h = sub[need_idx]
        src_h = src[idx_hit]
        rr = np.arange(len(sub_h))
        a = ac[ok_step]
        b = bc_v[ok_step]
        c = sub_h[rr, (which_c[ok_step] + 2) % 3]
        pm = pm_c[ok_step].copy()
        pm[:, 2] = np.maximum(pm[:, 2], zl_c[ok_step])
        m_idx = len(fP) + rr
        fP = np.vstack([fP, pm])
        fUV = np.vstack([fUV, 0.5 * (fUV[a] + fUV[b])])
        fT = np.vstack([fT[keep_m], np.c_[a, m_idx, c], np.c_[m_idx, b, c]])
        src = np.concatenate([src[keep_m], src_h, src_h])
    return fP, fUV, fT, src


def _snap_tri_chunks_to_open_abuts(pv, polys, open_abuts):
    """Snap V3 tri approach boundary vertices flush onto open bridge abutments so no XY gap remains."""
    if not open_abuts:
        return
    for c, pq in zip(polys, pv):
        if not c.get("tri") or "deck_z" in c or len(pq) < 3:
            continue
        for pa, ua, _za, wa in open_abuts:
            ux, uy = float(ua[0]), float(ua[1])
            dx = pq[:, 0] - float(pa[0])
            dy = pq[:, 1] - float(pa[1])
            s_out = dx * ux + dy * uy
            lat = np.abs(-dx * uy + dy * ux)
            band = (lat <= 0.55 * float(wa) + 0.50) & (s_out >= -0.35) & (s_out <= 2.00)
            if not band.any():
                continue
            s_min = float(s_out[band].min())
            if s_min <= 0.02 or s_min > 1.75:
                continue
            end_v = band & (s_out <= s_min + 0.15)
            pq[end_v, 0] -= s_out[end_v] * ux
            pq[end_v, 1] -= s_out[end_v] * uy


def _clear_abut_collar_humps(fP, fUV, fT, src, open_abuts, grid, i0, j0, cell=GRID_M, max_e2=0.16,
                             zero_lift_clear=False, frame=None, elev=None):
    """Subdivide draped approach triangles in the 0..8 m abutment collar wherever a terrain hump pokes the interior."""
    if not len(fP) or not len(fT) or not open_abuts:
        return fP, fUV, fT, src
    clr_eps = 0.002 if zero_lift_clear else 0.0
    for _ in range(5):
        if not len(fT):
            break
        tv3 = fP[fT]
        near = np.zeros(len(fT), dtype=bool)
        for pa, ua, _za, wa in open_abuts:
            ux, uy = float(ua[0]), float(ua[1])
            dx = tv3[:, :, 0] - float(pa[0])
            dy = tv3[:, :, 1] - float(pa[1])
            s_out = dx * ux + dy * uy
            lat = np.abs(-dx * uy + dy * ux)
            near |= (
                (s_out.max(axis=1) >= -0.25)
                & (s_out.min(axis=1) <= 8.0)
                & (lat.min(axis=1) <= 0.55 * float(wa) + 0.80)
            )
        if not near.any():
            break
        idx_n = np.flatnonzero(near)
        sub = fT[idx_n]
        d01 = fP[sub[:, 0], :2] - fP[sub[:, 1], :2]
        d12 = fP[sub[:, 1], :2] - fP[sub[:, 2], :2]
        d20 = fP[sub[:, 2], :2] - fP[sub[:, 0], :2]
        e01 = (d01 * d01).sum(axis=1)
        e12 = (d12 * d12).sum(axis=1)
        e20 = (d20 * d20).sum(axis=1)
        need = np.maximum(e01, np.maximum(e12, e20)) > max_e2
        if not need.any():
            break
        which_c = np.argmax(np.c_[e01[need], e12[need], e20[need]], axis=1)
        sub_c = sub[need]
        rr_c = np.arange(len(sub_c))
        ac = sub_c[rr_c, which_c]
        bc_v = sub_c[rr_c, (which_c + 1) % 3]
        pm_c = 0.5 * (fP[ac] + fP[bc_v])
        cen_c = fP[sub_c].mean(axis=1)
        zf_m = _grid_surface_floor(pm_c[:, :2], grid, i0, j0, pm_c[:, 2], cell=cell) + clr_eps
        zf_cen = _grid_surface_floor(cen_c[:, :2], grid, i0, j0, cen_c[:, 2], cell=cell) + clr_eps
        if frame is not None and elev is not None:
            la_m, lo_m, _ = frame.enu_to_geodetic(pm_c[:, 0], pm_c[:, 1], 0.0)
            ez_m = np.asarray(elev(la_m, lo_m), np.float64) + clr_eps
            _, _, ez_m_u = frame.geodetic_to_enu(la_m, lo_m, ez_m)
            zf_m = np.where(np.isfinite(ez_m_u), np.maximum(zf_m, ez_m_u), zf_m)
            la_c, lo_c, _ = frame.enu_to_geodetic(cen_c[:, 0], cen_c[:, 1], 0.0)
            ez_c = np.asarray(elev(la_c, lo_c), np.float64) + clr_eps
            _, _, ez_c_u = frame.geodetic_to_enu(la_c, lo_c, ez_c)
            zf_cen = np.where(np.isfinite(ez_c_u), np.maximum(zf_cen, ez_c_u), zf_cen)
        zl_m = _grid_local_lat_z(pm_c[:, :2], grid, i0, j0, pm_c[:, 2], cell=cell) + clr_eps
        zf_c = np.maximum(zf_m, zf_cen)
        # Use local grid floor when within a realistic hump (<= 0.45 m) away from the welded abutment edge;
        # keep zl_m near steep 2 m step edges so we never raise the seam itself.
        tgt_z = np.where((zf_c - pm_c[:, 2]) <= 0.45, zf_c, zl_m)
        for pa, ua, _za, _wa in open_abuts:
            s_m = (pm_c[:, 0] - float(pa[0])) * float(ua[0]) + (pm_c[:, 1] - float(pa[1])) * float(ua[1])
            tgt_z = np.where((s_m >= -0.25) & (s_m <= 0.30), np.minimum(tgt_z, zl_m), tgt_z)
        poke = (tgt_z > pm_c[:, 2] + 0.005) | (zf_cen > cen_c[:, 2] + 0.005)
        if not poke.any():
            break
        need_idx = np.flatnonzero(need)[poke]
        idx_hit = idx_n[need_idx]
        keep_m = np.ones(len(fT), dtype=bool)
        keep_m[idx_hit] = False
        sub_h = sub[need_idx]
        src_h = src[idx_hit]
        rr = np.arange(len(sub_h))
        a = ac[poke]
        b = bc_v[poke]
        c = sub_h[rr, (which_c[poke] + 2) % 3]
        pm = pm_c[poke].copy()
        pm[:, 2] = np.maximum(pm[:, 2], tgt_z[poke])
        m_idx = len(fP) + rr
        fP = np.vstack([fP, pm])
        fUV = np.vstack([fUV, 0.5 * (fUV[a] + fUV[b])])
        fT = np.vstack([fT[keep_m], np.c_[a, m_idx, c], np.c_[m_idx, b, c]])
        src = np.concatenate([src[keep_m], src_h, src_h])
    return fP, fUV, fT, src


def _subdivide_draped_abut_collar(fP, fUV, fT, src, open_abuts, grid, i0, j0, cell=GRID_M, max_e2=0.16, lift=0.0, zero_lift_clear=False):
    """Subdivide flush approach triangles terminating right at open_abuts after _ramp_to_open_abuts and shoulder trim."""
    if not len(fP) or not len(fT) or not open_abuts:
        return fP, fUV, fT, src
    clr_eps = 0.002 if zero_lift_clear else 0.0
    for _ in range(4):
        if not len(fT):
            break
        tv3 = fP[fT]
        near = np.zeros(len(fT), dtype=bool)
        for pa, ua, za, wa in open_abuts:
            ux, uy = float(ua[0]), float(ua[1])
            dx = tv3[:, :, 0] - float(pa[0])
            dy = tv3[:, :, 1] - float(pa[1])
            s_out = dx * ux + dy * uy
            lat = np.abs(-dx * uy + dy * ux)
            dz = np.abs((tv3[:, :, 2] + float(lift)) - float(za))
            near |= (
                (s_out.min(axis=1) >= -0.35)
                & (s_out.min(axis=1) <= 0.35)
                & (s_out.max(axis=1) <= 2.50)
                & (lat.max(axis=1) <= 0.52 * float(wa) + 0.60)
                & (dz.max(axis=1) <= 0.12)
            )
        if not near.any():
            break
        idx_n = np.flatnonzero(near)
        sub = fT[idx_n]
        d01 = fP[sub[:, 0], :2] - fP[sub[:, 1], :2]
        d12 = fP[sub[:, 1], :2] - fP[sub[:, 2], :2]
        d20 = fP[sub[:, 2], :2] - fP[sub[:, 0], :2]
        e01 = (d01 * d01).sum(axis=1)
        e12 = (d12 * d12).sum(axis=1)
        e20 = (d20 * d20).sum(axis=1)
        need = np.maximum(e01, np.maximum(e12, e20)) > max_e2
        if not need.any():
            break
        which_c = np.argmax(np.c_[e01[need], e12[need], e20[need]], axis=1)
        sub_c = sub[need]
        rr_c = np.arange(len(sub_c))
        ac = sub_c[rr_c, which_c]
        bc_v = sub_c[rr_c, (which_c + 1) % 3]
        pm_c = 0.5 * (fP[ac] + fP[bc_v])
        zl_c = _grid_local_lat_z(pm_c[:, :2], grid, i0, j0, pm_c[:, 2], cell=cell) + clr_eps
        ok_flat = (zl_c - pm_c[:, 2]) <= 0.03
        if not ok_flat.any():
            break
        need_idx = np.flatnonzero(need)[ok_flat]
        idx_hit = idx_n[need_idx]
        keep_m = np.ones(len(fT), dtype=bool)
        keep_m[idx_hit] = False
        sub_h = sub[need_idx]
        src_h = src[idx_hit]
        rr = np.arange(len(sub_h))
        a = ac[ok_flat]
        b = bc_v[ok_flat]
        c = sub_h[rr, (which_c[ok_flat] + 2) % 3]
        pm = pm_c[ok_flat].copy()
        pm[:, 2] = np.maximum(pm[:, 2], zl_c[ok_flat])
        m_idx = len(fP) + rr
        fP = np.vstack([fP, pm])
        fUV = np.vstack([fUV, 0.5 * (fUV[a] + fUV[b])])
        fT = np.vstack([fT[keep_m], np.c_[a, m_idx, c], np.c_[m_idx, b, c]])
        src = np.concatenate([src[keep_m], src_h, src_h])
    return fP, fUV, fT, src


def _ramp_to_open_abuts(fP, open_abuts, z_floor=None, lift=0.0, z_lat=None, tapered_lift=False, za_has_skin=False):
    """Feather draped ground-road surfaces smoothly to open bridge deck ends while clamping >= z_floor outside the
    4.5 m abutment downward-taper collar (and >= z_lat inside it so 2 m step envelopes do not lift seams while never
    burying vertices below graded_z)."""
    if not len(fP) or not open_abuts:
        if z_floor is not None and len(fP):
            fP[:, 2] = np.maximum(fP[:, 2], z_floor)
        return
    ABUT_RAMP_M = 12.0
    ABUT_DOWN_M = 6.5
    ABUT_MAX_UP = 1.45
    ABUT_MAX_DN = 1.15
    xy = fP[:, :2]
    z_base = fP[:, 2].copy()
    best_up = np.zeros(len(fP), np.float64)
    best_dn = np.zeros(len(fP), np.float64)
    in_dn_collar = np.zeros(len(fP), dtype=bool)
    in_seam_lip = np.zeros(len(fP), dtype=bool)
    own_owner = np.full(len(fP), -1, dtype=np.int64)
    own_score = np.full(len(fP), np.inf, dtype=np.float64)
    for ab_i, (pa, ua, _za, wa) in enumerate(open_abuts):
        dx = xy[:, 0] - float(pa[0])
        dy = xy[:, 1] - float(pa[1])
        half_w = 0.5 * float(wa)
        half_own = half_w + 0.35
        near = (np.abs(dx) <= ABUT_RAMP_M + half_own) & (np.abs(dy) <= ABUT_RAMP_M + half_own)
        if not near.any():
            continue
        idx = np.flatnonzero(near)
        s_o = dx[idx] * float(ua[0]) + dy[idx] * float(ua[1])
        l_d = np.abs(-dx[idx] * float(ua[1]) + dy[idx] * float(ua[0]))
        own_hit = (s_o >= -2.0) & (s_o <= ABUT_RAMP_M) & (l_d <= half_own)
        if own_hit.any():
            hi = idx[own_hit]
            ld_h = l_d[own_hit]
            so_h = s_o[own_hit]
            edge_d = ld_h - half_w
            sc = np.where(edge_d <= 0.0, edge_d, edge_d * 4.0) + 0.1 * np.maximum(0.0, so_h)
            better = sc < own_score[hi]
            if better.any():
                upd = hi[better]
                own_score[upd] = sc[better]
                own_owner[upd] = ab_i
    eff_lift = min(float(lift), DECK_SKIN) if (tapered_lift and float(lift) > DECK_SKIN) else float(lift)
    skin_add = 0.0 if za_has_skin else DECK_SKIN
    for ab_i, (pa, ua, za, wa) in enumerate(open_abuts):
        z_tgt_scalar = float(za) + skin_add - eff_lift
        half_own = 0.5 * float(wa) + 0.35
        half_lat = 0.5 * float(wa) + 2.0
        reach = max(ABUT_RAMP_M, half_lat) + 2.0
        dx = xy[:, 0] - float(pa[0])
        dy = xy[:, 1] - float(pa[1])
        near = (np.abs(dx) <= reach) & (np.abs(dy) <= reach)
        if not near.any():
            continue
        idx = np.flatnonzero(near)
        dx_n, dy_n = dx[idx], dy[idx]
        s_out = dx_n * float(ua[0]) + dy_n * float(ua[1])
        lat_d = np.abs(-dx_n * float(ua[1]) + dy_n * float(ua[0]))
        dz = z_tgt_scalar - z_base[idx]
        s_min = np.where(lat_d <= half_own, -2.0, -0.25)
        other_owned = (own_owner[idx] >= 0) & (own_owner[idx] != ab_i)
        max_up_here = np.where((lat_d <= half_own) & (s_out >= -2.0) & (s_out <= 3.0), 2.35, ABUT_MAX_UP)
        ok_up = (s_out >= s_min) & (s_out <= ABUT_RAMP_M) & (lat_d <= half_lat) & (~other_owned) & (dz > 0.005) & (dz <= max_up_here)
        if ok_up.any():
            hit = idx[ok_up]
            t0 = np.clip(1.0 - np.maximum(s_out[ok_up], 0.0) / ABUT_RAMP_M, 0.0, 1.0)
            t_s = t0 * t0 * (3.0 - 2.0 * t0)
            lat_t = np.clip(1.0 - np.maximum(lat_d[ok_up] - (0.5 * float(wa) + 0.5), 0.0) / 1.5, 0.0, 1.0)
            best_up[hit] = np.maximum(best_up[hit], dz[ok_up] * t_s * lat_t)
        if z_floor is not None:
            tight_cand = (s_out <= 4.5) & (lat_d <= 0.5 * float(wa) + 1.5)
            up_tight = (s_out >= s_min) & tight_cand & (~other_owned) & (dz >= -0.005) & (dz <= max_up_here)
            if up_tight.any():
                in_dn_collar[idx[up_tight]] = True
            dz_dn_chk = (z_tgt_scalar - z_lat[idx]) if z_lat is not None else dz
            ok_dn = (
                (s_out >= s_min) & (s_out <= ABUT_DOWN_M) & (lat_d <= half_lat) & (~other_owned) & (dz < -0.005)
                & ((dz >= -ABUT_MAX_DN) | (tight_cand & (dz_dn_chk >= -ABUT_MAX_DN)))
            )
            if ok_dn.any():
                hit_d = idx[ok_dn]
                tight = tight_cand[ok_dn]
                if z_lat is not None:
                    z_ref = np.where(tight, z_lat[hit_d], z_floor[hit_d])
                else:
                    z_ref = z_floor[hit_d]
                seam_lip = (
                    (s_out[ok_dn] <= 1.8)
                    & (lat_d[ok_dn] <= half_own)
                    & ((z_ref - z_tgt_scalar) > 0.005)
                    & ((z_ref - z_tgt_scalar) <= 0.28)
                )
                z_safe = np.where(seam_lip, z_tgt_scalar, np.maximum(z_tgt_scalar, z_ref))
                avail_dn = np.maximum(0.0, z_base[hit_d] - z_safe)
                t_span = np.where(seam_lip, 1.8, ABUT_DOWN_M)
                t0 = np.clip(1.0 - np.maximum(s_out[ok_dn], 0.0) / t_span, 0.0, 1.0)
                t_s = t0 * t0 * (3.0 - 2.0 * t0)
                lat_t = np.clip(1.0 - np.maximum(lat_d[ok_dn] - (0.5 * float(wa) + 0.5), 0.0) / 1.5, 0.0, 1.0)
                step_dn = avail_dn * t_s * lat_t
                best_dn[hit_d] = np.maximum(best_dn[hit_d], step_dn)
                in_dn_collar[hit_d[tight & (step_dn > 0.0)]] = True
                in_seam_lip[hit_d[seam_lip & (step_dn > 0.0)]] = True
    up_m = best_up > 0.0
    if up_m.any():
        fP[up_m, 2] = z_base[up_m] + best_up[up_m]
    dn_m = (~up_m) & (best_dn > 0.0)
    if dn_m.any():
        fP[dn_m, 2] = z_base[dn_m] - best_dn[dn_m]
    if z_floor is not None:
        if z_lat is not None and in_dn_collar.any():
            eff_fl = np.where(in_dn_collar & ((z_floor - z_lat) > 0.25), z_lat, z_floor)
        else:
            eff_fl = z_floor
        if in_seam_lip.any():
            eff_fl = np.where(in_seam_lip, np.minimum(eff_fl, fP[:, 2]), eff_fl)
        fP[:, 2] = np.maximum(fP[:, 2], eff_fl)


def _collect_overpass_decks(rbc, ctx):
    """Collect (mid_xy, arc_s, z_deck, hw_reach, bbox_lo, bbox_hi) of non-tunnel base decks for underpass sliver trim."""
    out = []
    for (l_d, r_d, _vd, _md, ly_d, fz_d), c_d in list(rbc) + list(ctx):
        if fz_d is None or ly_d != "base" or c_d.get("tunnel") or len(l_d) < 2:
            continue
        mid_d = 0.5 * (l_d + r_d)
        seg = dnp.hypot(*np.diff(mid_d, axis=0).T)
        keep = np.r_[True, seg > 1e-6]
        if int(keep.sum()) < 2:
            continue
        mid_c = mid_d[keep]
        z_c = np.asarray(fz_d, np.float64)[keep]
        s_c = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid_c, axis=0).T))]
        hw_r = 0.5 * float(np.median(dnp.hypot(*(l_d - r_d).T))) + PARAPET_W + 1.5
        out.append((mid_c, s_c, z_c, hw_r, mid_c.min(axis=0) - hw_r, mid_c.max(axis=0) + hw_r))
    return out


def _trim_overpass_embankment_slivers(fP, fUV, fT, src, z_src_base, lifts_src, over_decks, grid, i0, j0, cell=GRID_M):
    """Trim outer embankment/camber shoulder sub-triangles climbing > 0.18 m above an underpass lane into the
    < 2.84 m vertical clearance band beneath an overpass deck, preserving fverts >= z_floor."""
    if not len(fP) or not len(fT) or not over_decks:
        return fP, fUV, fT, src
    for mid_d, s_d, z_d, hw_r, lo_d, hi_d in over_decks:
        for _ in range(2):
            if not len(fT):
                break
            tv = fP[fT]
            in_box = ((tv[:, :, 0].max(axis=1) >= lo_d[0]) & (tv[:, :, 0].min(axis=1) <= hi_d[0])
                      & (tv[:, :, 1].max(axis=1) >= lo_d[1]) & (tv[:, :, 1].min(axis=1) <= hi_d[1]))
            if not in_box.any():
                break
            zb = z_src_base[src][:, None]
            rise = tv[:, :, 2] - zb
            mix = in_box & (rise.min(axis=1) <= 0.22) & (rise.max(axis=1) > 0.18)
            if not mix.any():
                break
            sub = fT[mix]
            s_sub = src[mix]
            d01 = fP[sub[:, 0], :2] - fP[sub[:, 1], :2]
            d12 = fP[sub[:, 1], :2] - fP[sub[:, 2], :2]
            d20 = fP[sub[:, 2], :2] - fP[sub[:, 0], :2]
            e01 = (d01 * d01).sum(axis=1)
            e12 = (d12 * d12).sum(axis=1)
            e20 = (d20 * d20).sum(axis=1)
            need = np.maximum(e01, np.maximum(e12, e20)) > 0.20
            if not need.any():
                break
            idx_mix = np.flatnonzero(mix)[need]
            keep_mask = np.ones(len(fT), dtype=bool)
            keep_mask[idx_mix] = False
            sub_n = fT[idx_mix]
            s_n = src[idx_mix]
            which = np.argmax(np.c_[e01[need], e12[need], e20[need]], axis=1)
            rr = np.arange(len(sub_n))
            a = sub_n[rr, which]
            b = sub_n[rr, (which + 1) % 3]
            c = sub_n[rr, (which + 2) % 3]
            pm = 0.5 * (fP[a] + fP[b])
            zf_m = _grid_surface_floor(pm[:, :2], grid, i0, j0, pm[:, 2], cell=cell)
            pm[:, 2] = np.maximum(pm[:, 2], zf_m)
            m_idx = len(fP) + rr
            fP = np.vstack([fP, pm])
            fUV = np.vstack([fUV, 0.5 * (fUV[a] + fUV[b])])
            fT = np.vstack([fT[keep_mask], np.c_[a, m_idx, c], np.c_[m_idx, b, c]])
            src = np.concatenate([src[keep_mask], s_n, s_n])

        if not len(fT):
            break
        tv = fP[fT]
        ctr = tv.mean(axis=1)
        near = ((ctr[:, 0] >= lo_d[0]) & (ctr[:, 0] <= hi_d[0])
                & (ctr[:, 1] >= lo_d[1]) & (ctr[:, 1] <= hi_d[1]))
        if not near.any():
            continue
        idx_n = np.flatnonzero(near)
        tn = tv[idx_n]
        cr = np.cross(tn[:, 1] - tn[:, 0], tn[:, 2] - tn[:, 0])
        ln = np.maximum(dnp.norm(cr, axis=1), 1e-12)
        nz = np.abs(cr[:, 2] / ln)
        rise_c = ctr[idx_n, 2] - z_src_base[src[idx_n]]
        cand_m = rise_c > 0.18
        if not cand_m.any():
            continue
        idx_st = idx_n[cand_m]
        nz_st = nz[cand_m]
        rise_st = rise_c[cand_m]
        d_xy, s_at = _seg_nearest_z(ctr[idx_st, :2], mid_d, s_d)
        in_foot = d_xy <= hw_r
        if not in_foot.any():
            continue
        idx_hit = idx_st[in_foot]
        nz_hit = nz_st[in_foot]
        rise_hit = rise_st[in_foot]
        z_dk = dnp.interp(s_at[in_foot], s_d, z_d)
        s_hit = src[idx_hit]
        z_fin = ctr[idx_hit, 2] + lifts_src[s_hit]
        dz_ov = z_dk - z_fin
        clear_lane = z_dk - (z_src_base[s_hit] + lifts_src[s_hit])
        bad = (((nz_hit < 0.945) & (rise_hit > 0.22) & (dz_ov >= 0.30) & (dz_ov <= 3.15))
               | ((clear_lane > 2.84) & (rise_hit > 0.18) & (dz_ov >= 0.30) & (dz_ov <= 2.84))
               | ((nz_hit < 0.75) & (rise_hit > 1.20) & (clear_lane > 6.5) & (dz_ov >= 0.30) & (dz_ov <= 7.20)))
        if bad.any():
            drop_mask = np.zeros(len(fT), dtype=bool)
            drop_mask[idx_hit[bad]] = True
            fT = fT[~drop_mask]
            src = src[~drop_mask]
    return fP, fUV, fT, src


def _taper_abut_lifts(fP_xy, vl, open_abuts, deck_abuts, lift):
    """Taper follow-mode vertex lifts down to DECK_SKIN at deck abutments to match non-follow ribbons."""
    if not (lift > DECK_SKIN and len(fP_xy)):
        return vl
    segs = []
    for _mid, l_e, r_e, ly_e, _w_e in (deck_abuts or ()):
        if ly_e == "base":
            segs.append((np.asarray(l_e, np.float64)[:2], np.asarray(r_e, np.float64)[:2]))
    for pa, ua, _za, wa in (open_abuts or ()):
        pa2 = np.asarray(pa, np.float64)[:2]
        ua2 = np.asarray(ua, np.float64)[:2]
        perp = np.array([-ua2[1], ua2[0]], np.float64) * (0.5 * float(wa))
        segs.append((pa2 - perp, pa2 + perp))
    if not segs:
        return vl
    a_arr = np.asarray([s[0] for s in segs], np.float64)
    b_arr = np.asarray([s[1] for s in segs], np.float64)
    ab = b_arr - a_arr
    l2 = np.maximum((ab * ab).sum(1), 1e-12)
    rel = fP_xy[:, None, :] - a_arr[None, :, :]
    t = np.clip((rel * ab[None, :, :]).sum(2) / l2[None, :], 0.0, 1.0)
    proj = a_arr[None, :, :] + t[..., None] * ab[None, :, :]
    d_ab = dnp.hypot(*(fP_xy[:, None, :] - proj).transpose(2, 0, 1)).min(1)
    near = d_ab < 4.0
    if not near.any():
        return vl
    base_l = vl - lift
    w_ab = np.clip(d_ab / 4.0, 0.0, 1.0)
    cap_vl = base_l + DECK_SKIN + (lift - DECK_SKIN) * w_ab
    return np.where(near & (vl >= lift - 1e-6), np.minimum(vl, cap_vl), vl)


@profile_step('Road mesh generation')
def _sync_rp_orig_ground_trim(rbc, gr_fids, gr_ground):
    """Apply _trim_parallel_deck_over_ground to each _rp_orig deck ribbon in gr_fids so
    skin and marking relaxation match deck()'s ground-trimmed geometry."""
    if not gr_fids or not gr_ground:
        return rbc
    out = []
    for r_b, c_b in rbc:
        rp = c_b.get("_rp_orig")
        if (
            rp is not None
            and c_b.get("fid") in gr_fids
            and r_b[4] == "base"
            and r_b[5] is not None
        ):
            r0s = ribbons([rp])
            if r0s and r0s[0][5] is not None and len(r0s[0][0]) >= 3:
                r_tr, tf = _trim_parallel_deck_over_ground([(r0s[0], rp)], gr_ground)
                if tf:
                    c_b = {**c_b, "_rp_r0": r_tr[0][0]}
        out.append((r_b, c_b))
    return out


def build(frame, chunks, elev, origin, lift=0.0, clip=None, follow=False, q=None, drawn=None, context=(),
          clip_poly=None, puddles=False, ground=()):
    """The road mesh of a tile (render only; on bridges it lies DECK_SKIN over deck()'s slab): (positions
    relative to origin, tris, uvs, materials, tri material index), or None; with a dirt or gravel strip in it (a
    FADE_PREFIX material) a sixth element, the fade uv (n, 2) (_fade_uv; write, plazas.merge), and those materials
    first. A chunk with "slen" (roads._surface_pieces) is drawn in four rows, its sides feathered.
    elev(lat, lon) -> m (graded,
    as the physics block). One elev call. lift: m more for the draped surfaces (detail mode: the physics
    block is drawn, so the asphalt must sit over it, not in it; earthd DETAIL_ROAD_LIFT). clip: the tile's box
    (x0, y0, x1, y1): the ribbons (built roads.OVERLAP past it, no gap at the seam) cut exactly at its edges; two
    tiles' meshes overlapping there at one height flickered in a 4 m band along every tile seam (the user,
    2026-10-20: z-fighting on the road texture). follow: the draped surfaces given the terrain block's own heights
    and cut along its triangles where it bends under them (follow_ground; q its height quantum), so they lie `lift`
    over the drawn ground (within FOLLOW_TOL; drawn(lat, lon): the block's heights where they are not elev's, its
    ground raised over low arches): a ribbon straight across the road stood under the ground's bumps (up to 30 cm on hills), so it was drawn
    5 cm over it and the tyres sank into it (the user, 2026-10-20). clip_poly (k, 2): a convex polygon the mesh is cut
    to instead of the box (a geotile's quad in the anchor's world: earthfast.clip_tris_convex, the neighbours' cuts
    along the very same lines); clip then only says where the ribbons reach past the tile (_reach_past). puddles: the
    mesh of the chunks marked "puddle" alone (roadwear.puddle_chunks: the skin's puddle part), else the road mesh
    without them."""
    if puddles:
        chunks, context = [c for c in chunks if c.get("puddle")], ()
    else:
        chunks = [c for c in chunks if not c.get("puddle")]
        context = [c for c in context if not c.get("puddle")]
    chunks = [c for c in chunks if not c.get("tube_only")]  # (twin tunnels' tube: no road surface, roads._tunnel_chunks)
    if any(c.get("rs_hide") or c.get("rs_slab") for c in chunks):
        # (BNE_ROADSYS=surface: today's deck chunks the road system's faces stand in for, the parapets' base strips)
        chunks = [c for c in chunks if not c.get("rs_hide") and not c.get("rs_slab")]
    context = _shown(context)
    slab_chunks = chunks      # deck() uses these ends, before the skin extends past the tile for clipping
    junctions = _junction_surfaces(chunks, context, ground=ground)
    chunks, context = _smooth_steep_kinked_deck_chunks(chunks, context, junction_fids=junctions, ground=ground)
    if clip is not None or clip_poly is not None:
        chunks = [_reach_past(c, clip, clip_poly) for c in chunks]
    rbc = ribbon_pairs([c for c in chunks if not c.get("surface_ref")])                  # deck surfaces too: their asphalt over deck()'s concrete
    ctx_raw = [(r, c) for r, c in ribbon_pairs(list(context)) if r[5] is not None] if context else []
    ctx = ctx_raw
    if ctx:
        rbc_pre = _weld_collinear_deck_ribbons(rbc, junctions) if any(r[5] is not None for r, _c in rbc) else list(rbc)
        ctx_w = _weld_collinear_deck_ribbons(ctx_raw, junctions)
        ctx = list(trim_overlaps(ctx_w, rbc_pre, junctions, coplanar=_coplanar_decks()))
        ctx, _ = _trim_upper_deck_over_lower_decks(ctx, rbc_pre)
        ctx, _ = _trim_parallel_deck_over_ground(
            ctx, [c for _r, c in rbc if not c.get("deck") and not c.get("fixed")] + list(context) + list(ground or ()))
        ctx = _weld_collinear_deck_ribbons(ctx, junctions)
        ctx, _ = _trim_decks_by_rch(ctx)
        ctx = _smooth_skin_deck_abut_notches(ctx)
    if any(r[5] is not None for r, _c in rbc):  # (trimmed as deck() trims their slabs: context, the decks around)
        rbc = _weld_collinear_deck_ribbons(rbc, junctions)
        rbc_pre_trim = rbc
        rbc = list(_trim_skin_ribbons(rbc, slab_chunks, context, junctions, min_dz=TRIM_DZ[0]))
        ov_fids = _trimmed_deck_fids(rbc_pre_trim, rbc)
        rbc, up_fids = _trim_upper_deck_over_lower_decks(rbc, ctx)
        gr_ground = [c for _r, c in rbc if not c.get("deck") and not c.get("fixed")] + list(context) + list(ground or ())
        rbc, gr_fids = _trim_parallel_deck_over_ground(rbc, gr_ground)
        if gr_fids:
            rbc = _sync_rp_orig_ground_trim(rbc, gr_fids, gr_ground)
        rbc = _weld_collinear_deck_ribbons(rbc, junctions)
        rbc, rch_fids = _trim_decks_by_rch(rbc)
        rbc = _smooth_skin_deck_abut_notches(rbc)
        if ctx:
            rbc_boxes = {}
            for r_b, c_b in rbc:
                if r_b[5] is not None and r_b[4] == "base" and not c_b.get("surface_ref") and len(r_b[0]) >= 2:
                    fid_b = c_b.get("fid")
                    if fid_b is None:
                        continue
                    xy_b = np.vstack([r_b[0], r_b[1]])
                    bx = (float(xy_b[:, 0].min()), float(xy_b[:, 1].min()), float(xy_b[:, 0].max()), float(xy_b[:, 1].max()))
                    prev = rbc_boxes.get(fid_b)
                    rbc_boxes[fid_b] = bx if prev is None else (
                        min(prev[0], bx[0]), min(prev[1], bx[1]), max(prev[2], bx[2]), max(prev[3], bx[3])
                    )
            kept_ctx = []
            for r_c, c_c in ctx:
                fid_c = c_c.get("fid")
                if fid_c is not None and fid_c in rch_fids and not c_c.get("rch"):
                    continue
                if fid_c is not None and fid_c in rbc_boxes and r_c[4] == "base" and len(r_c[0]) >= 2:
                    xy_c = np.vstack([r_c[0], r_c[1]])
                    rx0, ry0, rx1, ry1 = rbc_boxes[fid_c]
                    if (float(xy_c[:, 0].min()) >= rx0 - 1.0 and float(xy_c[:, 1].min()) >= ry0 - 1.0
                            and float(xy_c[:, 0].max()) <= rx1 + 1.0 and float(xy_c[:, 1].max()) <= ry1 + 1.0):
                        continue
                kept_ctx.append((r_c, c_c))
            ctx = kept_ctx
        rbc = _overlays_on_decks(rbc)
        rbc = _clip_marks_to_decks(rbc, rch_fids | up_fids | gr_fids | ov_fids)
    if any(r[5] is not None for r, _c in rbc) or ctx:
        rbc = _trim_parallel_ground_past_decks(rbc, ctx)
    over_decks = _collect_overpass_decks(rbc, ctx) if follow else ()
    # (each deck end with its layer and width: a ground ribbon's end takes the edges of a deck end of its own layer and
    # a like width only; the nearest of any kind gave a ground centre line (0.12 m) the deck asphalt's 7.1 m edges at
    # a Pittsburgh bridge's end, GitHub #739)
    deck_abuts = []
    ab_out_u = []
    ab_end_z = []
    open_abuts_raw = []
    for rb_id, (r, _c) in enumerate(rbc + ctx):
        if r[5] is not None:
            l_d, r_d = r[0], r[1]
            if len(l_d) >= 2:
                mid_d = (l_d + r_d) * 0.5
                ch_d = mid_d[-1] - mid_d[0]
                ch_n = float(dnp.hypot(ch_d[0], ch_d[1]))
                u_ch = (ch_d / ch_n) if ch_n > 1e-6 else None
                for e in (0, -1):
                    w_e = float(dnp.hypot(*(l_d[e] - r_d[e])))
                    nb = 1 if e == 0 else -2
                    du = mid_d[e] - mid_d[nb]
                    dn = float(dnp.hypot(du[0], du[1]))
                    u_e = (du / dn) if dn > 1e-6 else np.array([1.0, 0.0], np.float64)
                    jf_ab = junctions.get(_c.get("fid"))
                    e_idx = 0 if e == 0 else len(mid_d) - 1
                    z_ab_e = (float(jf_ab.at(mid_d[e_idx:e_idx + 1])[0])
                              if jf_ab is not None and callable(getattr(jf_ab, "at", None))
                              else float(r[5][e]))
                    deck_abuts.append((mid_d[e], l_d[e].copy(), r_d[e].copy(), r[4], w_e))
                    ab_out_u.append(u_e)
                    ab_end_z.append(z_ab_e)
                    if r[4] == "base" and r[3] != "sidewalk_concrete" and not _c.get("tunnel") and dn > 1e-6:
                        is_curv_ab = (
                            u_ch is not None
                            and ch_n >= 16.0
                            and abs(float(u_ch[0]) * float(u_e[0]) + float(u_ch[1]) * float(u_e[1])) < 0.965
                        )
                        open_abuts_raw.append((rb_id, mid_d[e].copy(), u_e.copy(), z_ab_e + DECK_SKIN, w_e, is_curv_ab))
    open_abuts = []
    curved_abuts = []
    seen_abuts = set()
    for idx_a, (rba, pa, ua, za, wa, is_ca) in enumerate(open_abuts_raw):
        if any(idx_b != idx_a and rbb != rba and float(dnp.hypot(*(pb - pa))) <= 1.8 and abs(zb - za) <= 0.12
               and (float(ua[0]) * float(ub[0]) + float(ua[1]) * float(ub[1])) < -0.25
               and ((float(pb[0]) - float(pa[0])) * float(ua[0]) + (float(pb[1]) - float(pa[1])) * float(ua[1])) >= -0.25
               for idx_b, (rbb, pb, ub, zb, _wb, _icb) in enumerate(open_abuts_raw)):
            continue
        ab_sig = (int(round(float(pa[0]) * 2.0)), int(round(float(pa[1]) * 2.0)), int(round(float(za) * 5.0)))
        if ab_sig in seen_abuts:
            continue
        seen_abuts.add(ab_sig)
        open_abuts.append((pa, ua, za, wa))
        if is_ca:
            curved_abuts.append((pa, ua, za, wa))

    portal_zones = []
    for (r_p, c_p) in rbc + ctx:
        if c_p.get("tunnel") and c_p.get("portal") and r_p[5] is not None and len(r_p[0]) >= 2:
            l_p, r_p_e = r_p[0], r_p[1]
            mid_p = 0.5 * (l_p + r_p_e)
            for end_fl, at_p, nb_p in zip(c_p.get("portal"), (0, -1), (1, -2)):
                if end_fl:
                    du_p = mid_p[at_p] - mid_p[nb_p]
                    dn_p = float(dnp.hypot(du_p[0], du_p[1]))
                    if dn_p > 1e-6:
                        hw_p = 0.5 * float(dnp.hypot(*(l_p[at_p] - r_p_e[at_p])))
                        portal_zones.append((mid_p[at_p].copy(), du_p / dn_p, hw_p))

    ab_pts = np.array([a[0] for a in deck_abuts], np.float64) if deck_abuts else np.zeros((0, 2), np.float64)
    ab_layer = [a[3] for a in deck_abuts]
    ab_w = np.array([a[4] for a in deck_abuts], np.float64) if deck_abuts else np.zeros(0)
    ab_u_arr = np.asarray(ab_out_u, np.float64) if ab_out_u else np.zeros((0, 2), np.float64)
    ab_z_arr = np.asarray(ab_end_z, np.float64) if ab_end_z else np.zeros(0, np.float64)

    def _abut(d, layer, w, p_end=None, u_out=None, z_est=None):
        """The deck end a ground ribbon's end takes: aligned within 0.22 m for markings, up to 2.15 m for collinear base/frontage."""
        eff_ly = "base" if layer == "frontage" else layer
        same_ly = np.array([ly == eff_ly for ly in ab_layer])
        if layer == "mark":
            ok = (d <= 0.22) & same_ly & (ab_w <= 2.0 * max(w, 0.05)) & (ab_w >= 0.5 * w)
            if ok.any() and u_out is not None:
                dots = ab_u_arr[:, 0] * float(u_out[0]) + ab_u_arr[:, 1] * float(u_out[1])
                ok = ok & (dots <= -0.94)
        else:
            w_ok = same_ly & (ab_w <= 2.6 * max(w, 0.05)) & (ab_w >= 0.42 * w)
            ok = (d <= 0.75) & w_ok
            if layer in ("base", "frontage") and p_end is not None and u_out is not None:
                ext = (d > 0.75) & (d <= 2.35) & w_ok
                if ext.any():
                    dots = ab_u_arr[:, 0] * float(u_out[0]) + ab_u_arr[:, 1] * float(u_out[1])
                    rel = p_end[None, :] - ab_pts
                    s_o = rel[:, 0] * ab_u_arr[:, 0] + rel[:, 1] * ab_u_arr[:, 1]
                    lat_o = np.abs(-rel[:, 0] * ab_u_arr[:, 1] + rel[:, 1] * ab_u_arr[:, 0])
                    lat_lim = np.maximum(0.85, 0.42 * ab_w)
                    z_ok = True if z_est is None else (np.abs(ab_z_arr - float(z_est)) <= 1.45)
                    ok = ok | (ext & (dots <= -0.80) & (s_o >= -0.25) & (lat_o <= lat_lim) & z_ok)
        if not ok.any():
            return None
        return int(np.where(ok, d, np.inf).argmin())
    rb_hits = {}
    if len(deck_abuts):
        # (every ground ribbon's end distances and widths in one call each where all are float64 pairs, the rows the
        # ribbons' own numbers: a few calls per ribbon were 26k hypot calls in a cold Manhattan visit, 2026-11-19)
        ends_of = _end_rows([r for r, _c in rbc if r[5] is None and len(r[0]) >= 2], ab_pts)
        new_rbc = []
        for rb_idx, (r, c) in enumerate(rbc):
            if r[5] is None and len(r[0]) >= 2:
                left, right, v, m, layer, fz = r
                left, right = left.copy(), right.copy()
                mid0 = (left[0] + right[0]) * 0.5
                mid1 = (left[-1] + right[-1]) * 0.5
                du0 = mid0 - (left[1] + right[1]) * 0.5
                du1 = mid1 - (left[-2] + right[-2]) * 0.5
                n0_u = float(dnp.hypot(du0[0], du0[1]))
                n1_u = float(dnp.hypot(du1[0], du1[1]))
                u0 = (du0 / n0_u) if n0_u > 1e-6 else None
                u1 = (du1 / n1_u) if n1_u > 1e-6 else None
                cn = c.get("n")
                z0_e = float(cn[0][2]) if cn is not None and len(cn) and len(cn[0]) >= 3 else None
                z1_e = float(cn[-1][2]) if cn is not None and len(cn) and len(cn[-1]) >= 3 else None
                if ends_of is not None:
                    d0, d1, w0, w1 = next(ends_of)
                else:
                    d0 = dnp.hypot(ab_pts[:, 0] - mid0[0], ab_pts[:, 1] - mid0[1])
                    d1 = dnp.hypot(ab_pts[:, 0] - mid1[0], ab_pts[:, 1] - mid1[1])
                    w0, w1 = float(dnp.hypot(*(left[0] - right[0]))), float(dnp.hypot(*(left[-1] - right[-1])))
                hit0 = _abut(d0, layer, w0, mid0, u0, z0_e)
                hit1 = _abut(d1, layer, w1, mid1, u1, z1_e)
                if hit0 is not None or hit1 is not None:
                    rb_hits[rb_idx] = (hit0, hit1)
                if hit0 is not None:
                    _, l_ab, r_ab = deck_abuts[hit0][:3]
                    if (dnp.hypot(*(left[0] - l_ab)) + dnp.hypot(*(right[0] - r_ab))) <= (dnp.hypot(*(left[0] - r_ab)) + dnp.hypot(*(right[0] - l_ab))):
                        left[0], right[0] = l_ab, r_ab
                    else:
                        left[0], right[0] = r_ab, l_ab
                    if _roadshape.DECKS:            # (a skewed deck end: the ground's rows it passes clamped to it)
                        _weld_clamp(left, right, 0)
                if hit1 is not None:
                    _, l_ab, r_ab = deck_abuts[hit1][:3]
                    if (dnp.hypot(*(left[-1] - l_ab)) + dnp.hypot(*(right[-1] - r_ab))) <= (dnp.hypot(*(left[-1] - r_ab)) + dnp.hypot(*(right[-1] - l_ab))):
                        left[-1], right[-1] = l_ab, r_ab
                    else:
                        left[-1], right[-1] = r_ab, l_ab
                    if _roadshape.DECKS:
                        _weld_clamp(left, right, -1)
                new_rbc.append(((left, right, v, m, layer, fz), c))
            else:
                new_rbc.append((r, c))
        rbc = new_rbc
    rbc = _sanitize_mark_ribbons(rbc)
    if open_abuts:
        rbc = _add_abutment_index_dashes(rbc, open_abuts, clip=clip, clip_poly=clip_poly)
    if (open_abuts or clip is not None or clip_poly is not None) and (follow or clip is not None or clip_poly is not None):
        rbc = _densify_base_ends(rbc, open_abuts, clip=clip, clip_poly=clip_poly)
    rb = [r for r, _c in rbc]
    # (filled polygons; road surface v3's "tri" chunks, roadsurf3.py: draped triangles of their own, their uv given)
    polys = [c for c in chunks if c.get("poly") or (c.get("tri") and len(c.get("T", ())))]
    if not rb and not polys:
        return None
    draped = [r for r in rb if r[5] is None]
    pv, fans = [], []
    for c in polys:
        if c.get("tri"):
            pv.append(np.asarray(c["xy"], np.float64)[:, :2])
            fans.append(np.asarray(c["T"], np.int64).reshape(-1, 3))
            continue
        p = np.asarray(c["poly"], np.float64)[:, :2]
        if c.get("quads"):                      # (many quads, 4 corners each: roadwear's spots, one chunk a material)
            fan = (np.array([[0, 1, 2], [0, 2, 3]], np.int64)[None]
                   + 4 * np.arange(len(p) // 4, dtype=np.int64)[:, None, None]).reshape(-1, 3)
        else:
            fan = np.array([(0, j, j + 1) for j in range(1, len(p) - 1)], dtype=np.int64).reshape(-1, 3)
        pv.append(p)
        fans.append(fan)
    _snap_tri_chunks_to_open_abuts(pv, polys, open_abuts)
    ground_polys = [points for points, c in zip(pv, polys) if "deck_z" not in c]
    if draped or ground_polys:
        edges = np.concatenate([np.concatenate([l, r]) for l, r, _, _, _, _ in draped] + ground_polys)
        la, lo, _ = frame.enu_to_geodetic(edges[:, 0], edges[:, 1], 0.0)
        h = np.asarray(elev(la, lo), np.float64)
        _, _, u = frame.geodetic_to_enu(la, lo, h)
    mats = []
    P, UV, T, M = [], [], [], []
    TL = []                                     # per triangle: its layer's lift over the ground (None: on a deck)
    RI = []                                     # per triangle: its ribbon (-1: a filled polygon), for the fade uv
    RW = []                                     # per triangle: a raceway's (no step cap: follow_ground, below)
    TUN = []                                    # per triangle: inside a tunnel bore (never terrain-clipped)
    rpar = []                                   # per ribbon: _fade_uv's (feather share, tl, tu, slen, open ends, end fade)
    k0 = nverts = 0
    # (the ground ribbons' lengths along and end distances to the deck ends, one call each as above)
    runs = _ground_runs([r for r, _c in rbc if r[5] is None and len(r[0]) >= 2], ab_pts) if len(deck_abuts) else None
    follow_active = bool(follow and frame is not None and (drawn is not None or elev is not None))
    skin_dk_idxs = [
        i for i, (r_b, c_b) in enumerate(rbc)
        if r_b[5] is not None and r_b[4] == "base" and c_b.get("deck") and not c_b.get("tunnel") and not c_b.get("surface_ref") and len(r_b[0]) >= 2
    ]
    skin_dk_meds = {}
    skin_dk_stepped = {}
    skin_dk_hard = {}
    skin_gr_corrs = _ground_corridors(ground) if ground else ()
    skin_dk_all = []
    if skin_dk_idxs:
        rb_dk_s = [rbc[i] for i in skin_dk_idxs]
        rb_all_s = [
            (r_b, c_b) for r_b, c_b in rbc
            if r_b[5] is not None and r_b[4] == "base" and not c_b.get("surface_ref") and len(r_b[0]) >= 2
        ]
        ctx_dk_s = [
            (r_c, c_c) for r_c, c_c in ctx_raw
            if r_c[5] is not None and r_c[4] == "base" and not c_c.get("surface_ref") and len(r_c[0]) >= 2
        ]
        skin_dk_all = rb_all_s + ctx_dk_s
        stepped_s, hard_s = [], []
        meds_s = _median_gaps(
            rb_dk_s, skin_dk_all, skip={n for n, (_r, c_b) in enumerate(rb_dk_s) if c_b.get("rch")},
            stepped_out=stepped_s, hard_stepped_out=hard_s,
        )
        for n_s, i_s in enumerate(skin_dk_idxs):
            skin_dk_meds[i_s] = meds_s[n_s]
            skin_dk_stepped[i_s] = stepped_s[n_s]
            skin_dk_hard[i_s] = hard_s[n_s]
    for rb_idx, ((left, right, v, m, layer, fz), c) in enumerate(rbc):
        k = len(left)
        if fz is None:
            cur_lift = np.full(k, lift)
            hit0, hit1 = rb_hits.get(rb_idx, (None, None))
            s_from_start = None
            if len(deck_abuts) and k >= 2:
                if runs is not None:
                    s_from_start, d0, d1 = next(runs)
                else:
                    mid = (left + right) * 0.5
                    s_from_start = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid, axis=0).T))]
                    d0 = dnp.hypot(ab_pts[:, 0] - mid[0, 0], ab_pts[:, 1] - mid[0, 1]).min()
                    d1 = dnp.hypot(ab_pts[:, 0] - mid[-1, 0], ab_pts[:, 1] - mid[-1, 1]).min()
                if d0 <= 0.75 or hit0 is not None:
                    w0 = np.clip(s_from_start / 4.0, 0.0, 1.0)
                    cur_lift = np.minimum(cur_lift, DECK_SKIN + (lift - DECK_SKIN) * w0)
                if d1 <= 0.75 or hit1 is not None:
                    s_from_end = s_from_start[-1] - s_from_start
                    w1 = np.clip(s_from_end / 4.0, 0.0, 1.0)
                    cur_lift = np.minimum(cur_lift, DECK_SKIN + (lift - DECK_SKIN) * w1)
            lift_2k = np.concatenate((cur_lift, cur_lift))
            u_seg = u[k0:k0 + 2 * k]
            z = u_seg + LIFT[layer] + lift_2k
            if (not follow_active) and k >= 2 and s_from_start is not None:
                if hit0 is not None:
                    t0 = np.clip(1.0 - s_from_start / 6.0, 0.0, 1.0)
                    w0 = t0 * t0 * (3.0 - 2.0 * t0)
                    zt0 = float(ab_z_arr[hit0]) + LIFT[layer] + DECK_SKIN
                    z[:k] = z[:k] + (zt0 - float(z[0])) * w0
                    z[k:] = z[k:] + (zt0 - float(z[k])) * w0
                if hit1 is not None:
                    t1 = np.clip(1.0 - (s_from_start[-1] - s_from_start) / 6.0, 0.0, 1.0)
                    w1 = t1 * t1 * (3.0 - 2.0 * t1)
                    zt1 = float(ab_z_arr[hit1]) + LIFT[layer] + DECK_SKIN
                    z[:k] = z[:k] + (zt1 - float(z[k - 1])) * w1
                    z[k:] = z[k:] + (zt1 - float(z[2 * k - 1])) * w1
            k0 += 2 * k
            if c.get("abut_idx_dash") and c.get("abut_idx_z") is not None:
                if float(np.max(np.abs(u_seg - float(c["abut_idx_z"])))) > 1.8:
                    continue
        else:                                   # on a deck: over its opaque concrete top
            bk = _bank_rows(c, k)
            skin = DECK_SKIN + (NOSLAB_LIFT if c.get("noslab") else 0.0)
            fz_use = fz
            jf = junctions.get(c.get('fid'))
            if (not c.get("deck")) and m == "sidewalk_concrete" and len(open_abuts) and k >= 2:
                # Taper DECK_WALK_LIFT_M flush to deck_z + DECK_SKIN at open abutments so ends never leave an open lip.
                fz_use = np.asarray(fz, np.float64).copy()
                mid_sw = (left + right) * 0.5
                s_sw = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid_sw, axis=0).T))]
                tot_sw = float(s_sw[-1])
                if tot_sw > 1e-3:
                    for pa, ua, za, wa in open_abuts:
                        half_w = 0.5 * float(wa) + 0.85
                        for end_idx, s_ref in ((0, s_sw), (-1, tot_sw - s_sw)):
                            rel_e = mid_sw[end_idx] - np.asarray(pa, np.float64)[:2]
                            s_ab = float(rel_e[0] * ua[0] + rel_e[1] * ua[1])
                            lat_ab = abs(float(-rel_e[0] * ua[1] + rel_e[1] * ua[0]))
                            if abs(s_ab) <= 0.65 and lat_ab <= half_w:
                                end_drop = float(fz_use[end_idx]) - (float(za) - DECK_SKIN)
                                if 0.004 < end_drop <= 0.10:
                                    t_w = np.clip(1.0 - s_ref / 2.0, 0.0, 1.0)
                                    fz_use -= end_drop * (t_w * t_w * (3.0 - 2.0 * t_w))
            skin_relaxed = False
            if jf is None and c.get("deck") and not c.get("tunnel") and layer == "base" and k >= 3:
                zl_r, zr_r, skin_relaxed = _relaxed_deck_skin_edges(
                    c, left, right, v, fz_use, bk=bk, already_trimmed=True,
                    median=skin_dk_meds.get(rb_idx), other_decks=skin_dk_all,
                    stepped_median=skin_dk_stepped.get(rb_idx),
                    hard_stepped=skin_dk_hard.get(rb_idx),
                    gr_corrs=skin_gr_corrs,
                )
            elif bk is not None:                # (roadshape: a banked shaped deck, tilted across)
                zl_r = tilted(left, right, fz_use, bk, left)
                zr_r = tilted(left, right, fz_use, bk, right)
            else:
                zl_r = fz_use
                zr_r = fz_use
            z = np.concatenate((zl_r, zr_r)) + LIFT[layer] + skin
            # (a cluster's decks overlap all over its junction at one height: their skins, and the wear (patches, cracks:
            # roadwear) of one over another's skin, flickered as noise, Rautenweg in game 2026-11-12. Its plain asphalt
            # skins take the world's texture coordinates (below: where two lie on each other, one texture), its wear is
            # left out; the markings stay. Left to the deck tops instead, the slabs' tops and the pad shaded apart)
            if jf is not None and getattr(jf, 'cluster', False) and not c.get('deck') and layer != "mark":
                continue
        if m not in mats:
            mats.append(m)
        mi = mats.index(m)
        tu = float(c.get("tu") or 1.0)          # ("tu": the texture's repeats across, else once)
        fu = 0.0                                # a strip's feather: this share of its width each side (EDGE_FADE_M)
        slen = c.get("slen")
        if slen and fz is None and c.get("feather", 1):      # ("feather": 0, a wear strip whose texture is soft)
            w = float(c.get("w") or 0.0)
            feather = min(EDGE_FADE_M, EDGE_FADE_SHARE * w)
            if feather > 0.05 and w > 2.0 * feather:
                fu = feather / w
        if fu:                                  # four rows: the edges, and the solid middle's edges between them
            zl, zr = z[:k], z[k:]
            xy = np.concatenate((left, left + (right - left) * fu, right + (left - right) * fu, right))[:, :2]
            P.append(np.c_[xy, np.concatenate((zl, (1.0 - fu) * zl + fu * zr, fu * zl + (1.0 - fu) * zr, zr))])
            UV.append(np.column_stack((np.repeat(np.array([0.0, fu, 1.0 - fu, 1.0]) * tu, k), np.tile(v, 4))))
            tri = np.concatenate([_quads(nverts, k, row, row + 1) for row in range(3)])
            nrows = 4
        elif fz is not None and skin_relaxed:
            w_med_s = float(np.median(dnp.hypot(*(left[:, :2] - right[:, :2]).T)))
            n_w = max(1, int(math.ceil(w_med_s / 4.5)))
            if n_w > 1:
                zl_s, zr_s = z[:k], z[k:]
                fracs = [j_w / n_w for j_w in range(n_w + 1)]
                xy = np.concatenate([left + f_w * (right - left) for f_w in fracs])[:, :2]
                zz = np.concatenate([(1.0 - f_w) * zl_s + f_w * zr_s for f_w in fracs])
                P.append(np.c_[xy, zz])
                UV.append(np.column_stack((np.repeat(np.asarray(fracs, np.float64) * tu, k), np.tile(v, n_w + 1))))
                tri = np.concatenate([_quads(nverts, k, row, row + 1) for row in range(n_w)])
                nrows = n_w + 1
            else:
                xy = np.concatenate([left, right])[:, :2]
                P.append(np.c_[xy, z])
                UV.append(np.column_stack((np.concatenate((np.zeros(k), np.full(k, tu))), np.concatenate((v, v)))))
                tri = _quads(nverts, k, 0, 1)
                nrows = 2
        else:
            xy = np.concatenate([left, right])[:, :2]
            P.append(np.c_[xy, z])
            UV.append(np.column_stack((np.concatenate((np.zeros(k), np.full(k, tu))), np.concatenate((v, v)))))
            tri = _quads(nverts, k, 0, 1)
            nrows = 2
        # where a ribbon folds over itself (a mitred joint at a sharp merge pulls its edges across: the user saw
        # black triangles in President St, 2026-10-14) its triangles turn over: dropped, the neighbours cover it
        tri = _keep_up(tri, xy, nverts)
        field = junctions.get(c.get('fid')) if fz is not None else None
        if field is not None:
            pp, uu, tt, _src = field.top(P[-1], UV[-1], tri - nverts, LIFT[layer] + DECK_SKIN +
                                         (NOSLAB_LIFT if c.get("noslab") else 0.0))
            if getattr(field, 'cluster', False) and c.get('deck'):
                uu = pp[:, :2] / CLUSTER_SKIN_TILE_M
            P[-1], UV[-1], tri = pp, uu, tt + nverts
        T.append(tri)
        M.append(np.full(len(tri), mi))
        TL.append(np.full(len(tri), np.nan if fz is not None else LIFT[layer] + lift))
        RI.append(np.full(len(tri), len(rpar)))  # only emitted ribbons have a fade parameter row
        RW.append(np.full(len(tri), str(c.get("fid", "")).startswith("osm-raceway-") or bool(c.get("abut_idx_dash"))))
        TUN.append(np.full(len(tri), bool(c.get("tunnel")), bool))
        ends = c.get("fends") or (1, 1)
        rpar.append((fu, float(c.get("tl") or 10.0), tu, float(slen) if slen else np.nan,
                     float(bool(ends[0])), float(bool(ends[1])), float(c.get("fend_m") or END_FADE_M)))
        nverts += len(P[-1])
    # Match the asphalt tile scale of the visible terrain or of satmat's mesh layer.
    asphalt_repeat = FRONTAGE_TERRAIN_REPEAT_M if lift > 0 else FRONTAGE_REPEAT_M
    for c, pq, fan in zip(polys, pv, fans):     # filled polygons (corner asphalt): a fan from vertex 0
        k = len(pq)
        if "deck_z" in c:
            z = np.asarray(c["deck_z"]) + DECK_SKIN
        else:
            z = u[k0:k0 + k] + LIFT[layer_of(c)] + lift
            k0 += k
        if c["m"] not in mats:
            mats.append(c["m"])
        P.append(np.c_[pq[:, :2], z])
        if c.get("tri"):
            UV.append(np.asarray(c["uv"], np.float64))
        elif c["m"] == FRONTAGE_ASPHALT:
            UV.append(pq / asphalt_repeat)
        else:
            UV.append(np.asarray(c["uvq"], np.float64) if c.get("uvq") is not None else   # markings.arrow_quad
                      np.c_[pq[:, 0] / float(c.get("u_m") or 8.0), pq[:, 1] / float(c.get("tl") or 10.0)])
        fan = fan + nverts
        pts = np.c_[pq[:, :2], z]
        nrm = np.cross(pts[fan[:, 1] - nverts] - pts[fan[:, 0] - nverts], pts[fan[:, 2] - nverts] - pts[fan[:, 0] - nverts])
        flip = nrm[:, 2] < 0
        fan[flip] = fan[flip][:, ::-1]
        T.append(fan)
        M.append(np.full(len(fan), mats.index(c["m"])))
        TL.append(np.full(len(fan), np.nan if "deck_z" in c else LIFT[layer_of(c)] + lift))
        RI.append(np.full(len(fan), -1))
        RW.append(np.zeros(len(fan), bool))
        TUN.append(np.full(len(fan), bool(c.get("tunnel")), bool))
        nverts += k
    if not P:               # every ribbon was suppressed cluster wear
        return None
    P, T, UV, M = np.concatenate(P), np.concatenate(T), np.concatenate(UV), np.concatenate(M)
    TL, RI, RW, TUN = np.concatenate(TL), np.concatenate(RI), np.concatenate(RW), np.concatenate(TUN)
    tid = np.arange(len(T))
    v3_clip = any(c.get("tri") for c in polys)
    if v3_clip and clip_poly is None and clip is not None:
        x0, y0, x1, y1 = clip
        clip_poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if clip_poly is not None:
        import fast
        fast.require(550, "clip_tris_convex")
        P, UV, T, src = fast._ef.clip_tris_convex(np.ascontiguousarray(P[:, :3], np.float64),
                                                  np.ascontiguousarray(UV, np.float64),
                                                  np.ascontiguousarray(T, np.int64),
                                                  np.ascontiguousarray(np.asarray(clip_poly, np.float64)[:, :2]), v3_clip)
        tid = tid[src]
        if not len(T):
            return None
    elif clip is not None:
        P, T, UV, tid = _clip_tris(P, T, UV, tid, clip)
        if not len(T):
            return None
    M, TL, RI, RW, TUN = M[tid], TL[tid], RI[tid], RW[tid], TUN[tid]
    FX = ~np.isfinite(TL)                       # per triangle: on its own fixed heights (a deck's), not draped
    grid_pack = None
    if follow and frame is not None and (drawn is not None or elev is not None):
        dr = np.isfinite(TL)
        non_tun = ~TUN
        if dr.any() or ((~dr) & non_tun).any():
            grid, i0, j0 = _height_grid(frame, drawn or elev, P[:, :2], q, tris=T[non_tun] if non_tun.any() else T[dr])
            grid_pack = (grid, i0, j0)
            fx_tun = (~dr) & TUN
            fx_nt = (~dr) & non_tun
            if fx_nt.any():
                prot_mis = [mi_p for mi_p, mn_p in enumerate(mats) if not _is_audit_line_mat(mn_p)]
                P, UV, T_nt, M_nt, RI_nt = _trim_buried_fixed_tris(
                    P, UV, T[fx_nt], M[fx_nt], RI[fx_nt], grid, i0, j0,
                    abut_pts=ab_pts, protect_mis=prot_mis, abut_z=ab_z_arr,
                )
            else:
                T_nt = np.empty((0, 3), np.int64)
                M_nt = np.empty(0, M.dtype)
                RI_nt = np.empty(0, RI.dtype)
            if fx_tun.any() and len(T_nt):
                T_fx = np.vstack([T[fx_tun], T_nt])
                M_fx = np.concatenate([M[fx_tun], M_nt])
                RI_fx = np.concatenate([RI[fx_tun], RI_nt])
            elif fx_tun.any():
                T_fx, M_fx, RI_fx = T[fx_tun], M[fx_tun], RI[fx_tun]
            else:
                T_fx, M_fx, RI_fx = T_nt, M_nt, RI_nt
            n_fx_kept = len(T_fx)
            points, uvs, tris, materials, ribbons = [P], [UV], [T_fx], [M_fx], [RI_fx]
            n0 = len(P)
            if dr.any():
                # Keep paint on the road and the paved frontage over the road's gravel shoulder.
                # Tighten only the frontage where the road can use its usual tolerance.
                front = TL == LIFT["frontage"] + lift
                if "line_bne_fr_white" in mats:
                    asphalt = M == mats.index(FRONTAGE_ASPHALT) if FRONTAGE_ASPHALT in mats else np.zeros(len(M), bool)
                    batches = [(dr & ~asphalt, .002), (asphalt, .004)]
                else:
                    batches = [(dr & ~front, road_tol(q)), (front, .004)]
                wear = np.isin(TL, [LIFT[k] + lift for k in WEAR_STRIPS]) & dr
                if wear.any():                          # (the wear strips: their own looser batch, WEAR_TOL)
                    batches = [(m & ~wear, t) for m, t in batches] + [(wear, WEAR_TOL)]
                # (a raceway's surface: no step cap. Its banking (Daytona's 31 deg, 0.85 m along a 1 m square's diagonal)
                # passes FOLLOW_STEP_M in every square, and the cap sank the asphalt to each square's lowest corner +
                # FOLLOW_MAX_UP: a sawtooth across the banking with the ground showing through; from PR #992 by
                # jonathonbarton)
                if RW.any():
                    batches = [(m & ~RW, t, None) for m, t in batches] + [(m & RW, t, float("inf")) for m, t in batches]
                else:
                    batches = [(m, t, None) for m, t in batches]
                batches = [(m, t, st, None) for m, t, st in batches]
                if SURFACE_V2:          # (each overlay lift its own batch, raised where the ground bulges past MARK_MIN_M)
                    v2 = []
                    for m, t, st, _b in batches:
                        rest = m.copy()
                        for L in np.unique(TL[m]):
                            up = float(L) - lift
                            if not up > 0.0 or float(L) == LIFT["frontage"] + lift:
                                continue
                            sel = m & (TL == L)
                            rest &= ~sel
                            v2.append((sel, t, st, max(0.0, up - MARK_MIN_M),
                                       0 if float(L) == LIFT["mark"] + lift else FOLLOW_REFINE))
                        v2.append((rest, t, st, None, 0))
                    batches = v2
                else:
                    batches = [(m, t, st, None, 0) for m, t, st, _c in batches]
                zero_lift_clear = (not lift) and (q is None)
                for mask, tol, step, clear, refine in batches:
                    if not mask.any():
                        continue
                    eff_clear = 0.0 if (zero_lift_clear and clear is None) else clear
                    fP, fUV, fT, src = follow_ground(P[:, :2], UV, T[mask], grid, i0, j0, tol=tol, step_m=step,
                                                     clear=eff_clear, refine=refine)
                    if step is None or np.isfinite(step):
                        _hold_upper_steps(fP, fT, src, P, T[mask], TL[mask], grid, i0, j0)
                        fP, fUV, fT, src = _trim_buried_step_tris(fP, fUV, fT, src, grid, i0, j0, open_abuts=open_abuts)
                    if not len(fT):
                        continue
                    is_mark_batch = bool(np.all(np.abs(TL[mask] - (LIFT["mark"] + lift)) < 1e-6))
                    if open_abuts and (not is_mark_batch) and (step is None or np.isfinite(step)):
                        fP, fUV, fT, src = _pre_subdivide_abut_step_collar(
                            fP, fUV, fT, src, open_abuts, grid, i0, j0, lift=lift
                        )
                    z_floor = _grid_surface_floor(fP[:, :2], grid, i0, j0, fP[:, 2])
                    z_lat = _grid_local_lat_z(fP[:, :2], grid, i0, j0, fP[:, 2])
                    if zero_lift_clear:
                        fP[:, 2] += 0.002
                        z_floor = z_floor + 0.002
                        z_lat = z_lat + 0.002
                    if open_abuts:
                        _ramp_to_open_abuts(
                            fP, open_abuts, z_floor=z_floor, lift=lift, z_lat=z_lat,
                            tapered_lift=(not is_mark_batch) and bool(open_abuts or deck_abuts) and (lift > DECK_SKIN),
                            za_has_skin=True,
                        )
                        if (not is_mark_batch) and (step is None or np.isfinite(step)):
                            fP, fUV, fT, src = _trim_abut_shoulder_steps(
                                fP, fUV, fT, src, TL[mask], open_abuts, grid, i0, j0, lift=lift
                            )
                            if not len(fT):
                                continue
                            if curved_abuts:
                                fP, fUV, fT, src = _subdivide_draped_abut_collar(
                                    fP, fUV, fT, src, curved_abuts, grid, i0, j0, lift=lift, zero_lift_clear=zero_lift_clear
                                )
                            fP, fUV, fT, src = _clear_abut_collar_humps(
                                fP, fUV, fT, src, open_abuts, grid, i0, j0,
                                zero_lift_clear=zero_lift_clear, frame=frame, elev=drawn or elev,
                            )
                    elif zero_lift_clear and z_floor is not None and len(fP):
                        fP[:, 2] = np.maximum(fP[:, 2], z_floor)
                    if step is None or np.isfinite(step):
                        fP, fUV, fT, src = _trim_sheer_cliff_toe_tris(
                            fP, fUV, fT, src, grid, i0, j0, portal_zones=portal_zones, open_abuts=open_abuts
                        )
                        if not len(fT):
                            continue
                    if over_decks and (not is_mark_batch) and (step is None or np.isfinite(step)):
                        z_src_base = P[T[mask], 2].min(axis=1) - TL[mask]
                        fP, fUV, fT, src = _trim_overpass_embankment_slivers(
                            fP, fUV, fT, src, z_src_base, TL[mask], over_decks, grid, i0, j0
                        )
                        if not len(fT):
                            continue
                    if (FRONTAGE_ASPHALT in mats) and len(fT):
                        mi_fa = mats.index(FRONTAGE_ASPHALT)
                        is_fa = (M[mask][src] == mi_fa)
                        if is_fa.any():
                            fa_idx = np.flatnonzero(is_fa)
                            ctr_fa = fP[fT[fa_idx]].mean(axis=1)
                            z_fl_c = _phase_step_floor(ctr_fa[:, :2], grid, i0, j0, ctr_fa[:, 2])
                            buried_fa = (ctr_fa[:, 2] - z_fl_c) < -0.38
                            if buried_fa.any():
                                non_fa_v = np.zeros(len(fP), dtype=bool)
                                if (~is_fa).any():
                                    non_fa_v[fT[~is_fa]] = True
                                bv = np.unique(fT[fa_idx[buried_fa]])
                                bv = bv[~non_fa_v[bv]]
                                if len(bv):
                                    z_lv = _phase_step_floor(fP[bv, :2], grid, i0, j0, fP[bv, 2])
                                    up_bv = (z_lv > fP[bv, 2]) & ((z_lv - fP[bv, 2]) <= 0.55)
                                    if up_bv.any():
                                        fP[bv[up_bv], 2] = z_lv[up_bv]
                                        ctr_fa = fP[fT[fa_idx]].mean(axis=1)
                                        z_fl_c = _phase_step_floor(ctr_fa[:, :2], grid, i0, j0, ctr_fa[:, 2])
                                        buried_fa = (ctr_fa[:, 2] - z_fl_c) < -0.38
                                if buried_fa.any():
                                    keep_fa = np.ones(len(fT), dtype=bool)
                                    keep_fa[fa_idx[buried_fa]] = False
                                    fT = fT[keep_fa]
                                    src = src[keep_fa]
                                    if not len(fT):
                                        continue
                    lifts = TL[mask][src]
                    vl = np.zeros(len(fP))              # (a cut piece's points are its fan's: one lift each, set once)
                    for kk in range(3):
                        vl[fT[:, kk]] = lifts
                    if (not is_mark_batch) and (open_abuts or deck_abuts) and lift > DECK_SKIN:
                        vl = _taper_abut_lifts(fP[:, :2], vl, open_abuts, deck_abuts, lift)
                    fP[:, 2] += vl
                    points.append(fP)
                    uvs.append(fUV)
                    tris.append(fT + n0)
                    materials.append(M[mask][src])
                    ribbons.append(RI[mask][src])
                    n0 += len(fP)
            P, UV, T, M, RI = (np.concatenate(parts) for parts in (points, uvs, tris, materials, ribbons))
            FX = np.r_[np.ones(n_fx_kept, bool), np.zeros(len(T) - n_fx_kept, bool)]     # (the draped ones follow the fixed)
            if not len(T):
                return None
    P, UV, T, M, RI, FX = _subdivide_marks_on_deck_kinks(P, UV, T, M, RI, FX, mats)
    slab_tris = None
    ot_slab_tris = None
    relaxed_mark_tris = None
    ctx_other_decks = skin_dk_all if skin_dk_all else None
    if any(r[5] is not None for r, _c in rbc) or ctx:
        slab_tris = _deck_slab_tris(P, T, M, FX, mats, rbc, ctx=ctx, junctions=junctions,
                                    gr_corrs=skin_gr_corrs, other_decks=ctx_other_decks)
        if slab_tris is not None:
            P, UV, T, M, RI, FX = _trim_ground_under_deck_slabs(
                P, UV, T, M, RI, FX, mats, rbc, ctx=ctx, junctions=junctions, slab_tris=slab_tris,
                gr_corrs=skin_gr_corrs, other_decks=ctx_other_decks,
            )
            if not len(T):
                return None
        ot_slab_tris = _deck_slab_tris(P, T, M, FX, mats, rbc, ctx=ctx, junctions=junctions, wing_skin=True,
                                       gr_corrs=skin_gr_corrs, other_decks=ctx_other_decks)
        relaxed_mark_tris = _relaxed_deck_top_tris(rbc, ctx, junctions)
    P, T, M, keep = _marks_on_decks(P, T, M, mats, FX, ctx=ctx, junctions=junctions, ot_abc=ot_slab_tris,
                                    relaxed_abc=relaxed_mark_tris,
                                    gr_corrs=skin_gr_corrs, other_decks=ctx_other_decks)
    RI = RI[keep] if keep is not None else RI
    FX = FX[keep] if keep is not None else FX
    if not len(T):
        return None
    n_t_pre_clean = len(T)
    T, M, RI = _post_clean_mark_tris(P, T, M, RI, mats)
    if not len(T):
        return None
    if len(T) != n_t_pre_clean:
        FX = (M == mats.index(DECK_TOP)) if DECK_TOP in mats else np.zeros(len(T), dtype=bool)
    n_t_pre_fill = len(T)
    P, UV, T, M, RI = _fill_post_clean_abutment_mark_voids(
        P, UV, T, M, RI, mats, grid_pack, lift=lift, clip=clip, clip_poly=clip_poly, ctx=ctx, ot_abc=ot_slab_tris,
        gr_corrs=skin_gr_corrs, other_decks=ctx_other_decks,
    )
    if _cdae_inv.is_enabled() and ot_slab_tris is not None and len(T):
        fx_sweep = FX if len(T) == n_t_pre_fill else np.r_[FX, np.zeros(len(T) - n_t_pre_fill, dtype=bool)]
        P, T, M, RI = _cdae_inv.sweep_road_deck_overlaps(
            P, T, M, RI, fx_sweep, mats, deck_abc=ot_slab_tris,
        )
        if not len(T):
            return None
    asphalt_polys = [c["poly"] for c in polys if c.get("frontage")]
    asphalt = bool(asphalt_polys) and FRONTAGE_ASPHALT in mats and np.any((M == mats.index(FRONTAGE_ASPHALT)) & (RI < 0))
    dirt = any(m.startswith(FADE_PREFIX) or m == FRONTAGE_ASPHALT for m in mats)
    if asphalt:
        mi = mats.index(FRONTAGE_ASPHALT)
        bounds = clip
        if bounds is None:
            xy = P[T[(M == mi) & (RI < 0)], :2].reshape(-1, 2)
            bounds = np.r_[xy.min(axis=0), xy.max(axis=0)]
        frontage_mask = _frontage_mask(asphalt_polys, bounds)
        P, T, UV, M, RI = _refine_frontage(P, T, UV, M, RI, mi, frontage_mask, asphalt_repeat)
    if FRONTAGE_ASPHALT in mats and grid_pack is not None:
        mi_p = mats.index(FRONTAGE_ASPHALT)
        grid_g, i0_g, j0_g = grid_pack
        fa_p = (M == mi_p)
        if fa_p.any():
            fa_idx_p = np.flatnonzero(fa_p)
            ctr_p = P[T[fa_idx_p]].mean(axis=1)
            z_fl_p = _phase_step_floor(ctr_p[:, :2], grid_g, i0_g, j0_g, ctr_p[:, 2])
            bur_p = (ctr_p[:, 2] - z_fl_p) < -0.38
            if bur_p.any():
                non_fa_p = np.zeros(len(P), dtype=bool)
                if (~fa_p).any():
                    non_fa_p[T[~fa_p]] = True
                bvp = np.unique(T[fa_idx_p[bur_p]])
                bvp = bvp[~non_fa_p[bvp]]
                if len(bvp):
                    z_lvp = _phase_step_floor(P[bvp, :2], grid_g, i0_g, j0_g, P[bvp, 2]) + LIFT["frontage"] + lift
                    up_bvp = (z_lvp > P[bvp, 2]) & ((z_lvp - P[bvp, 2]) <= 0.55)
                    if up_bvp.any():
                        P[bvp[up_bvp], 2] = z_lvp[up_bvp]
                        ctr_p = P[T[fa_idx_p]].mean(axis=1)
                        z_fl_p = _phase_step_floor(ctr_p[:, :2], grid_g, i0_g, j0_g, ctr_p[:, 2])
                        bur_p = (ctr_p[:, 2] - z_fl_p) < -0.38
                if bur_p.any():
                    keep_p = np.ones(len(T), dtype=bool)
                    keep_p[fa_idx_p[bur_p]] = False
                    T, M, RI = T[keep_p], M[keep_p], RI[keep_p]
                    if not len(T):
                        return None
    if grid_pack is not None and len(T):
        guard_mis = [
            mi_m for mi_m, mn_m in enumerate(mats)
            if _is_audit_line_mat(mn_m) or mn_m in (DECK_TOP, "sidewalk_concrete") or str(mn_m).startswith("road_asphalt")
        ]
        if guard_mis:
            is_gd = np.isin(M, guard_mis)
            if is_gd.any():
                grid_g, i0_g, j0_g = grid_pack
                gd_idx = np.flatnonzero(is_gd)
                ctr_gd = P[T[gd_idx]].mean(axis=1)
                z_bi_gd = _grid_bilinear(ctr_gd[:, :2], grid_g, i0_g, j0_g)
                z_loc_gd = _grid_local_lat_z(ctr_gd[:, :2], grid_g, i0_g, j0_g, np.full(len(ctr_gd), np.nan), cell=GRID_M)
                z_ref_gd = np.where(np.isfinite(z_loc_gd), z_loc_gd, z_bi_gd)
                nan_gd = ~np.isfinite(z_ref_gd)
                if nan_gd.any() and frame is not None and (drawn is not None or elev is not None):
                    z_ref_gd[nan_gd] = drawn_ground(frame, drawn or elev, ctr_gd[nan_gd, :2], q)
                bur_gd = np.isfinite(z_ref_gd) & ((ctr_gd[:, 2] - z_ref_gd) < -0.58)
                if bur_gd.any() and TUN.any():
                    tun_cands = [c for c in chunks if c.get("tunnel") and c.get("n") is not None]
                    if tun_cands:
                        b_pts = ctr_gd[bur_gd, :2]
                        b_z = ctr_gd[bur_gd, 2]
                        in_tun = np.zeros(len(b_pts), dtype=bool)
                        for tc in tun_cands:
                            tp = np.asarray(tc["n"], np.float64)
                            if tp.ndim != 2 or tp.shape[1] < 3 or len(tp) < 2:
                                continue
                            rad = max(0.5 * float(tc.get("w") or 6.0) + 2.5, 6.0)
                            td, tz = _seg_nearest_z(b_pts, tp[:, :2], tp[:, 2])
                            in_tun |= (td <= rad) & (np.abs(b_z - tz) <= 1.5)
                            for ep in (tp[0], tp[-1]):
                                de = dnp.hypot(b_pts[:, 0] - float(ep[0]), b_pts[:, 1] - float(ep[1]))
                                in_tun |= (de <= 8.0) & (np.abs(b_z - float(ep[2])) <= 1.8)
                        if in_tun.any():
                            b_idx = np.flatnonzero(bur_gd)
                            bur_gd[b_idx[in_tun]] = False
                if bur_gd.any():
                    keep_gd = np.ones(len(T), dtype=bool)
                    keep_gd[gd_idx[bur_gd]] = False
                    T, M, RI = T[keep_gd], M[keep_gd], RI[keep_gd]
                    if not len(T):
                        return None
    if open_abuts:
        T, M, RI = _order_seam_tris_first(P, T, M, RI, mats, open_abuts)
    if follow or asphalt:
        P, UV, T = _shared(P, UV, T)
    import harmonic_seam
    if harmonic_seam.is_on():
        P = harmonic_seam.relax_road_mesh(P, T, mats, M, open_abuts=open_abuts, clip=clip)
    out =(P - np.asarray(origin, np.float64), T, UV, mats, M)
    if not asphalt and not dirt:
        if SURFACE_V2:      # (the v2 draw order: v2_rank)
            order = sorted(range(len(mats)), key=lambda j: (v2_rank(mats[j]), j))
            remap = np.empty(len(mats), np.int64)
            remap[order] = np.arange(len(mats))
            out_m = (out[0], T, UV, [mats[j] for j in order], remap[np.asarray(M, np.int64)])
        else:
            out_m = out
        if grid_pack is not None:
            _stash_plaza_grid(out_m[0], origin, grid_pack, lift, frame=frame, elev_fn=drawn or elev,
                              slab_tris=slab_tris, n_build_tris=len(T))
        return out_m
    # a strip in the mesh: the fade uv for every point (a sixth element: write, plazas.merge), and the strips' materials
    # first, so the markings and anything else translucent in the mesh draw over them (one primitive per material, in
    # the list's order)
    vr = np.full(len(P), -1, np.int64)
    vr[T.ravel()] = np.repeat(RI, 3)
    fade = _fade_uv(UV, vr, rpar)
    if asphalt:
        used = np.unique(T[(M == mats.index(FRONTAGE_ASPHALT)) & (RI < 0)])
        weight = _frontage_weight(P[used, :2], frontage_mask)
        blend = (weight * weight) * (3 - 2 * weight)
        out[0][used, 2] -= (LIFT["frontage"] + lift - .001) * (1 - blend)
        fade[used] = np.c_[.001 + .499 * weight, np.full(len(used), .5)]
    order = sorted(range(len(mats)), key=lambda j: (v2_rank(mats[j]), j) if SURFACE_V2 else
                   (not (mats[j].startswith(FADE_PREFIX) or mats[j] == FRONTAGE_ASPHALT), j))
    remap = np.empty(len(mats), np.int64)
    remap[order] = np.arange(len(mats))
    out_m = (out[0], T, UV, [mats[j] for j in order], remap[np.asarray(M, np.int64)], fade)
    if grid_pack is not None:
        _stash_plaza_grid(out_m[0], origin, grid_pack, lift, frame=frame, elev_fn=drawn or elev,
                          slab_tris=slab_tris, n_build_tris=len(T))
    return out_m


def _quads(base, k, row_a, row_b):
    """The triangles of one band of a ribbon whose rows of k points start at base + row * k: row_a to its right row_b,
    left to right then along ((A, B, B1) counter-clockwise seen from above)."""
    i = np.arange(k - 1)
    A, A1 = base + row_a * k + i, base + row_a * k + i + 1
    B, B1 = base + row_b * k + i, base + row_b * k + i + 1
    return np.concatenate([np.stack([A, B, B1], 1), np.stack([A, B1, A1], 1)])


def _keep_up(tri, xy, base):
    """tri with the triangles facing the ribbon's way kept (a mitre folding over itself turns some over)."""
    import fast
    fast.require(235, "keep_up_mask")
    return tri[fast._ef.keep_up_mask(np.ascontiguousarray(tri, np.int64).reshape(-1, 3),
                                     np.ascontiguousarray(xy, np.float64), int(base))]


def _fade_uv(UV, vr, par):
    """The fade uv (n, 2) of a mesh's points (the opacity map's: FADE_PREFIX) from their colour uv: vr (n,) each
    point's ribbon (-1: none), par per ribbon (feather share fu, texture length tl, repeats across tu, slen (nan: not a
    strip), start open, end open). Across: u / tu within fu of an edge ramps 0 -> 0.5 (1 -> 0.5), else 0.5: the strips'
    rows lie on those lines, so a point the clip or the ground cut put inside a band gets what the GPU interpolates
    there. Along: v x tl is m along the road (ribbons' _ribbon_v): 0 at an open start ramping to FADE_V_BAND
    END_FADE_M in, 1 at an open end, 0.5 between. Vectorized (PR #455 carried a colour per point through the cuts).
    Pure."""
    C = np.full((len(UV), 2), 0.5)
    has = vr >= 0
    if not has.any() or not len(par):
        return C
    cols = np.asarray(par, np.float64)[vr[has]].T
    fu, tl, tu, slen, o0, o1 = cols[:6]
    fend = cols[6] if len(cols) > 6 else np.full(len(fu), END_FADE_M)     # (a strip's own end fade: "fend_m")
    u = UV[has, 0] / tu
    f = np.maximum(fu, 1e-9)
    cu = np.where(u < fu, 0.5 * u / f, np.where(u > 1.0 - fu, 1.0 - 0.5 * (1.0 - u) / f, 0.5))
    C[has, 0] = np.where(fu > 0.0, np.clip(cu, 0.0, 1.0), 0.5)
    s = UV[has, 1] * tl
    strip = np.isfinite(slen)
    sl = np.where(strip, slen, 0.0)
    one_end = (o0 > 0.0) != (o1 > 0.0)
    fade = np.minimum(fend, np.where(one_end, 0.95, END_FADE_SHARE) * sl)
    strip &= fade > 1e-3
    fd = np.maximum(fade, 1e-9)
    cv = np.full(len(s), 0.5)
    at = strip & (o0 > 0.0) & (s <= fade)
    cv[at] = FADE_V_BAND * np.clip(s[at] / fd[at], 0.0, 1.0)
    at = strip & (o1 > 0.0) & (s >= sl - fade)
    cv[at] = (1.0 - FADE_V_BAND) + FADE_V_BAND * np.clip((s[at] - (sl[at] - fade[at])) / fd[at], 0.0, 1.0)
    C[has, 1] = cv
    return C


DECK_DEPTH = 1.2        # m of deck slab under the surface
# m more a branch's road surface on an exit union's slab (road revamp v2 P2b: roads._sheet_tag's "noslab", the chunks
# inside the union's branch intervals, from the fork's record alone: the same in every tile) lies over the through
# road's. Pinned to the through road's heights along its own line, flat across, the two opaque skins crossed within
# 1 mm in bands where the branch's ribbon overlaps the through carriageway (concrete and asphalt, 378 m2 at the I-95's
# Middle Branch exits, revampfix): the branch's skin on top by this much, everywhere in the union (cutting it out of
# the through road's footprint instead could not be made to agree with the through skin as drawn in every tile, Codex
# review of revampfix2). Under the branch's own markings (v2: 5 mm; they write no depth: a skin over them hid them);
# the through road's overlays under it (2.5-5 mm) are hidden where the branch's skin covers them.
NOSLAB_LIFT = 0.003 if SURFACE_V2 else 0.0015
DECK_SKIN = 0.01        # m the road mesh lies over a deck's top (the decal materials are translucent:
                        # 2026-10-11 a deck topped with road_asphalt_2lane was see-through)
DECK_TOP = "bne_bridge_asphalt"     # the slab's top: plain opaque asphalt (the stock terrain's), under the road's own
                                    # (concrete for a while, 2026-10-31: where trim_overlaps cut the road mesh between
                                    # two decks it showed as pale triangles in the lanes, Old Keene Mill Road)
DECK_TOP_TILE_M = 4.0               # m of asphalt a texture tile covers across ...
DECK_TOP_V = 10.0 / DECK_TOP_TILE_M  # ... and along (v: the road's, 10 m a tile)
DECK_SIDE = "bne_bridge_concrete"  # the slab, girders, parapets, piers and tunnel tubes: plain concrete (the stock
                        # concrete_plain textures; West Coast USA's "sidewalk1" had drain covers in it, round marks
                        # along every parapet next to Mapillary's Queensboro Bridge, 2026-10-17)
# A bridge as the official maps build theirs (Italy's road bridges on tapered wall piers, East Coast's): girders under
# the slab, a parapet along each free edge, piers (roads.pier_sites); ours was a bare floating slab (the user,
# 2026-10-17: "Bridges need a lot of work in general")
GIRDER_D = 1.0          # m of girders under the slab
GIRDER_W = 0.6          # m wide each
GIRDER_EVERY = 3.0      # m between girders across the deck
PARAPET_W = 0.45        # m: the slab reaches this far past the road's edge, a parapet on it ...
PARAPET_H = 0.84        # ... this high over the road (a jersey barrier's: JERSEY_H)
PARAPET_COVER_DZ = 2.0  # m: another deck's surface within this height at an edge point: no parapet there
BRIDGE_RAILS = True     # stock rail modules on decks with mapped support; unsupported decks keep full parapets
BRIDGE_CURB_H = 0.3     # m curb under generated guardrails, only on decks supported by mapped data
PARAPET_MIN_M = 8.0     # m: a parapet run shorter than this is left out (stubs stood in the Queensboro Bridge's lanes
                        # where its two directions' decks meet and the cover test missed a few points, 2026-10-17)
MEDIAN_JOIN_M = 6.0     # m: two decks' edges closer than this (a divided road's carriageways on one bridge) face a
                        # median: no parapets there, each slab widened to meet the other halfway (two parapets and a
                        # dark gap stood in a divided road's median over a canal, Port St. Lucie, 2026-10-23)
FOOTING_M = 2.0         # m a pier reaches into the ground
PIER_T = 1.8            # m: a wall pier's thickness along the deck (at its top; FOOTING tapers wider)
PIER_SHAFT_T = 1.3      # m: drawn pier wall thickness along the deck (slender inside PIER_T envelope)
PIER_TAPER = 0.012      # its width grows this much per m down (each side)
PIER_CAP_H = 1.2        # m of pier cap under the girders, as wide as the deck
PIER_BENT_W = 16.0      # a deck wider than this stands on columns (a bent) rather than one wall
PIER_COLUMN = 1.6       # m square columns of a bent (clearance envelope in roads.pier_sites)
PIER_COLUMN_DRAWN = 1.45  # m drawn column shaft inside PIER_COLUMN (45-deg diagonal 2.05 m <= 2.25 m)


# The parapet (2026-10-27): a closed New Jersey barrier, not three open faces (its ends and underside were missing: the
# far faces were culled where it ended, the top read as a lip floating over the water, the Sunshine Skyway's north
# end, the user's screenshots). A precast barrier's dimensions (the user's drawing): 610 mm base, 840 mm high; a 130 mm
# vertical toe, a lower slope to 380 mm (125 mm in), a steep upper face to the top (105 mm in), a 150 mm top. On a deck
# edge the half section: the outer face vertical, the road face the jersey's. (m in from the slab's outer edge, m up).
JERSEY_H = 0.84
JERSEY_TOE = 0.13
JERSEY_BREAK = 0.38
JERSEY_TOP_W = 0.15
JERSEY_UPPER_IN = 0.105
JERSEY_LOWER_IN = 0.125
JERSEY_HALF_W = JERSEY_TOP_W + JERSEY_UPPER_IN + JERSEY_LOWER_IN       # 0.38 m
JERSEY = ((0.0, 0.0), (0.0, JERSEY_H), (JERSEY_TOP_W, JERSEY_H), (JERSEY_TOP_W + JERSEY_UPPER_IN, JERSEY_BREAK),
          (JERSEY_HALF_W, JERSEY_TOE), (JERSEY_HALF_W, 0.0))
# Its ends (a precast sloped end section, Jensen Precast's; the user's photos): over END_M the top falls from full
# height to END_H, the section keeping its shape, and ends in a square low nose. At an abutment and wherever a run of
# parapet stops (a gap, a ramp's gore); not at a tile seam, where it goes on in the next tile.
END_M = 4.0
END_H = 0.18
PARAPET_TAPER_M, PARAPET_END_H = END_M, END_H       # (names of pass 2)


def jersey_section(h):
    """The half jersey section [(m in, m up)] of a barrier h high: full (JERSEY) at JERSEY_H; lower, the toe kept and
    the faces above it squeezed into what is left, so the shape narrows into a low plinth at an end. Pure."""
    toe = min(JERSEY_TOE, h)
    span = JERSEY_H - JERSEY_TOE
    k = (h - toe) / span if span > 1e-9 else 0.0
    p = 0.35 + 0.65 * max(0.0, min(1.0, k))
    return [(x, y if y <= JERSEY_TOE else toe + (h - toe) * (((y - JERSEY_TOE) / span) ** p))
            for x, y in JERSEY]


def parapet_heights(line, ends):
    """Per point of a parapet's line (k, 2): its height, JERSEY_H, falling to END_H within END_M of an end point
    (abutments, the ends of a run where it stops: [(x, y)]; none: full height everywhere). Pure."""
    h = np.full(len(line), JERSEY_H)
    if ends:
        a = np.asarray(ends, np.float64)
        d = dnp.hypot(line[:, None, 0] - a[None, :, 0], line[:, None, 1] - a[None, :, 1]).min(1)
        h = END_H + (JERSEY_H - END_H) * np.clip(d / END_M, 0.0, 1.0)
    return h


UV_M = 0.25             # uv per m on a barrier (the concrete's repeat: 4 m)


def barrier_solid(edge, inward, z, h, v=None, section=JERSEY):
    """A closed barrier along an outer edge (k, 2): its section (offset toward `inward` (k, 2) m, share of the height
    h (k,)) swept from the base heights z (k,), both ends capped: a watertight solid whose every face looks out (no
    culled face shows from any side). (positions (k n, 3), triangles, uv). Pure."""
    edge, inward = np.asarray(edge, np.float64), np.asarray(inward, np.float64)
    z, h = np.asarray(z, np.float64), np.asarray(h, np.float64)
    inward = inward / np.maximum(dnp.hypot(inward[:, 0], inward[:, 1]), 1e-9)[:, None]
    # Subdivide long segments whose barrier height tapers sharply (e.g., open Jersey end ramps > 1 m)
    # so warped upper-face quads do not fold flat and form false sidewall elevation steps.
    if len(edge) >= 2:
        ds_seg = dnp.hypot(*np.diff(edge, axis=0).T)
        dh_seg = np.abs(np.diff(h))
        if np.any((dh_seg > 0.10) & (ds_seg > 1.0)):
            v_arr = None if v is None else np.asarray(v, np.float64)
            e_l, in_l, z_l, h_l = [edge[0:1]], [inward[0:1]], [z[0:1]], [h[0:1]]
            v_l = [v_arr[0:1]] if v_arr is not None else None
            for si in range(len(ds_seg)):
                if dh_seg[si] > 0.10 and ds_seg[si] > 1.0:
                    ns = max(2, int(dmath.ceil(float(ds_seg[si]) / 1.0)))
                    t = np.arange(1, ns + 1, dtype=np.float64) / float(ns)
                    e_l.append(edge[si] + t[:, None] * (edge[si + 1] - edge[si]))
                    in_sub = inward[si] + t[:, None] * (inward[si + 1] - inward[si])
                    in_sub = in_sub / np.maximum(dnp.hypot(in_sub[:, 0], in_sub[:, 1]), 1e-9)[:, None]
                    in_l.append(in_sub)
                    z_l.append(z[si] + t * (z[si + 1] - z[si]))
                    h_l.append(h[si] + t * (h[si + 1] - h[si]))
                    if v_l is not None:
                        v_l.append(v_arr[si] + t * (v_arr[si + 1] - v_arr[si]))
                else:
                    e_l.append(edge[si + 1:si + 2])
                    in_l.append(inward[si + 1:si + 2])
                    z_l.append(z[si + 1:si + 2])
                    h_l.append(h[si + 1:si + 2])
                    if v_l is not None:
                        v_l.append(v_arr[si + 1:si + 2])
            edge = np.vstack(e_l)
            inward = np.vstack(in_l)
            z = np.concatenate(z_l)
            h = np.concatenate(h_l)
            if v_l is not None:
                v = np.concatenate(v_l)
    k, n = len(edge), len(section)
    if section is JERSEY:                           # (m up per station: the section narrowing toward an end)
        secs = np.array([jersey_section(float(hh)) for hh in h], np.float64)        # (k, n, 2)
        off2, up2 = secs[:, :, 0], secs[:, :, 1]
    else:                                           # (a share of h)
        off2 = np.tile([q[0] for q in section], (k, 1)).astype(np.float64)
        up2 = h[:, None] * np.array([q[1] for q in section], np.float64)[None, :]
    up = up2[0] / max(float(h[0]), 1e-9)
    xy = edge[:, None, :] + inward[:, None, :] * off2[:, :, None]
    zz = z[:, None] + up2
    R = np.concatenate([xy, zz[..., None]], axis=2)                # (k, n, 3): the section at each station
    s = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(edge, axis=0).T))] if v is None else np.asarray(v, np.float64)
    seg = dnp.norm(np.diff(np.concatenate([R, R[:, :1]], axis=1), axis=1), axis=2)    # (k, n) edge lengths
    per = np.concatenate([np.zeros((k, 1)), np.cumsum(seg, axis=1)], axis=1)               # (k, n + 1)
    # each face its own vertices (flat, not one normal smoothed over the barrier's corners: its top read as a soft
    # pillow) and world-scale uv: the sides along the barrier by the section's perimeter, the ends planar (their
    # uv was one column stretched across the face)
    Ps, UVs, Ts, outs, nv_ = [], [], [], [], 0
    i = np.arange(k - 1)
    for e in range(n):
        f = (e + 1) % n
        Ps.append(np.concatenate([R[:, e], R[:, f]]))
        UVs.append(np.c_[np.r_[s, s] * UV_M, np.r_[per[:, e], per[:, e + 1]] * UV_M])
        A, A1, B, B1 = nv_ + i, nv_ + i + 1, nv_ + k + i, nv_ + k + i + 1
        Ts.append(np.concatenate([np.stack([A, B, B1], 1), np.stack([A, B1, A1], 1)]))
        mid = (R[:-1, e] + R[1:, e] + R[:-1, f] + R[1:, f]) / 4
        cen = (R[:-1].mean(1) + R[1:].mean(1)) / 2
        outs.append(np.tile(mid - cen, (2, 1)))
        nv_ += 2 * k
    for st, away in ((0, (edge[0] - edge[1]) if k > 1 else np.zeros(2)),
                     (k - 1, (edge[-1] - edge[-2]) if k > 1 else np.zeros(2))):
        Ps.append(R[st])
        UVs.append(np.c_[off2[st] * UV_M, up2[st] * UV_M])
        fan = np.arange(1, n - 1)
        Ts.append(np.stack([np.zeros(n - 2, np.int64), fan, fan + 1], 1) + nv_)
        outs.append(np.tile(np.r_[away, 0.0], (n - 2, 1)))
        nv_ += n
    P = np.concatenate(Ps)
    UV = np.concatenate(UVs)
    T = np.concatenate(Ts).astype(np.int64)
    out = np.concatenate(outs)
    nrm = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    flip = (nrm * out).sum(1) < 0
    T[flip] = T[flip][:, ::-1]
    return P, T, UV


def _slabs_from_tops(P, T, UV, M, tops, side):
    """Close each slab at its design depth using the drawn top triangles for its underside.
    The welded outline has walls only at exposed edges. Taking each piece separately left 13 cm slivers
    where a junction field retriangulated the top (Pittsburgh <lat,lon>).
    Return P, T, UV and M with absolute triangle indices."""
    import fast
    fast.require(568, "deck_slab_solid")
    off = np.r_[0, np.cumsum([len(a) for a in P])]
    drop = set()
    add = []
    for key, idx in sorted(tops.items()):
        depth, s_mat = key if isinstance(key, tuple) else (key, side)
        pp = np.concatenate([P[i] for i in idx], dtype=np.float64)
        uu = np.concatenate([UV[i] for i in idx], dtype=np.float64)
        base = np.r_[0, np.cumsum([len(P[i]) for i in idx])]
        tt = np.concatenate([T[i] - off[i] + base[j] for j, i in enumerate(idx)], dtype=np.int64)
        mt = np.concatenate([M[i] for i in idx])
        xyz, tris, uv = fast._ef.deck_slab_solid(pp, tt, uu, shells.open_loops(pp, tt), depth)
        P2, T2, UV2 = xyz.reshape(-1, 3), tris.reshape(-1, 3), uv.reshape(-1, 2)
        M2 = np.full(len(T2), s_mat)
        M2[:len(tt)] = mt
        add.append((P2, T2, UV2, M2))
        drop.update(idx)
    keep = [i for i in range(len(P)) if i not in drop]
    P_, T_, UV_, M_, nv = [], [], [], [], 0
    for i in keep:
        P_.append(P[i]), UV_.append(UV[i]), M_.append(M[i]), T_.append(T[i] - off[i] + nv)
        nv += len(P[i])
    for P2, T2, UV2, M2 in add:
        P_.append(P2), UV_.append(UV2), M_.append(M2), T_.append(T2 + nv)
        nv += len(P2)
    return P_, T_, UV_, M_


def _pier_clearance_ribbons(chunks):
    """Build [(ribbon_with_z, chunk)] for all non-deck, non-tunnel base and mark chunks plus ground poly edges."""
    out = []
    ref_lines = []
    for c in chunks:
        if c.get("deck") or c.get("tunnel") or c.get("tube_only") or c.get("noslab"):
            continue
        ly = layer_of(c)
        if ly not in ("base", "mark"):
            continue
        if c.get("fixed") and (ly != "base" or str(c.get("m", "")).startswith("bne_bridge")):
            continue
        if "n" in c:
            pts = np.asarray(c["n"], np.float64)
            if len(pts) < 2 or pts.shape[1] < 3:
                continue
            xy, sv, z = _resample(pts, DRAPE_STEP)
            if len(xy) < 2:
                continue
            w = max(float(c.get("w") or 0.0), float(c.get("w1") or 0.0),
                    float(c.get("wl") or 0.0) + float(c.get("wr") or 0.0), 0.15)
            n = _normals(xy) * (0.5 * w)
            out.append(((xy + n, xy - n, sv, c.get("m", ""), ly, z), c))
            if ly == "base":
                ref_lines.append((xy, z))
    for c in chunks:
        if c.get("deck") or c.get("tunnel") or "deck_z" in c:
            continue
        poly_xy = None
        if c.get("tri") and len(c.get("xy", ())):
            poly_xy = np.asarray(c["xy"], np.float64)
        elif c.get("poly"):
            poly_xy = np.asarray(c["poly"], np.float64)
        if poly_xy is None or len(poly_xy) < 3:
            continue
        xy2 = poly_xy[:, :2]
        cen = xy2.mean(axis=0)
        rad = float(np.max(dnp.hypot(xy2[:, 0] - cen[0], xy2[:, 1] - cen[1])))
        if poly_xy.shape[1] >= 3:
            z_med = float(np.median(poly_xy[:, 2]))
        elif ref_lines:
            best_d, best_z = float("inf"), 0.0
            q = cen[None, :]
            for r_xy, r_z in ref_lines:
                dd, zz = _seg_nearest_z(q, r_xy, r_z)
                if float(dd[0]) < best_d:
                    best_d, best_z = float(dd[0]), float(zz[0])
            if best_d > 25.0:
                continue
            z_med = best_z
        else:
            continue
        p_seg = np.vstack([cen - [0.5, 0.0], cen + [0.5, 0.0]])
        n_seg = np.array([[0.0, rad], [0.0, rad]], np.float64)
        out.append(((p_seg + n_seg, p_seg - n_seg, np.array([0.0, 1.0]), c.get("m", ""), "base",
                     np.array([z_med, z_med], np.float64)), {"m": c.get("m", ""), "w": 2.0 * rad}))
    return out


def _weld_parapets_to_tops_py(pp, tt, uu, mm, top_mi, side_mi, pier_mask=None):
    """Pure-Python/NumPy reference for _weld_parapets_to_tops."""
    if not len(tt):
        return pp, tt, uu, mm
    top_mask = mm == top_mi
    if not top_mask.any():
        return pp, tt, uu, mm
    top_v_idxs = np.unique(tt[top_mask])
    if not len(top_v_idxs):
        return pp, tt, uu, mm
    nt = len(tt)
    par = list(range(nt))

    def _find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    q = np.round(pp[tt] * 500.0).astype(np.int64)
    vmap = {}
    for ti in range(nt):
        for vi in range(3):
            key = (int(q[ti, vi, 0]), int(q[ti, vi, 1]), int(q[ti, vi, 2]))
            prev = vmap.get(key)
            if prev is None:
                vmap[key] = ti
            else:
                ra, rb = _find(ti), _find(prev)
                if ra != rb:
                    par[rb] = ra
    has_top = {_find(ti) for ti in range(nt) if int(mm[ti]) == top_mi}
    has_pier = {_find(int(ti)) for ti in np.flatnonzero(pier_mask).tolist()} if pier_mask is not None else set()
    by_c = {}
    for ti in range(nt):
        cid = _find(ti)
        if cid not in has_top and cid not in has_pier and int(mm[ti]) == side_mi:
            by_c.setdefault(cid, []).append(ti)
    if not by_c:
        return pp, tt, uu, mm

    pp = pp.copy()
    tt_list = [tt]
    uu_list = [uu]
    mm_list = [mm]
    sup_t_idxs = [ti for ti in range(nt) if _find(ti) in has_top]
    sup_v_idxs = np.unique(tt[sup_t_idxs]) if sup_t_idxs else top_v_idxs

    for t_idxs in by_c.values():
        v_idxs = np.unique(tt[t_idxs])
        c_pts = pp[v_idxs]
        if pier_mask is None:
            z_lo, z_hi = float(c_pts[:, 2].min()), float(c_pts[:, 2].max())
            if (z_hi - z_lo) < 0.12 or (z_hi - z_lo) > 1.25:
                continue
        sup_pts = pp[sup_v_idxs]
        lo_xy = c_pts[:, :2].min(0) - 1.25
        hi_xy = c_pts[:, :2].max(0) + 1.25
        near_t = ((sup_pts[:, 0] >= lo_xy[0]) & (sup_pts[:, 0] <= hi_xy[0])
                  & (sup_pts[:, 1] >= lo_xy[1]) & (sup_pts[:, 1] <= hi_xy[1]))
        # 1) First prefer zero-distortion edge split where a component vertex lies right on a superstructure edge
        #    (e.g. girder top at z - slab on the transverse soffit edge, or mid-span parapet on a 2-knot deck edge).
        best_edge_sc = float("inf")
        best_edge_hit = None
        for ti_sup in sup_t_idxs:
            if int(mm_list[0][ti_sup]) != side_mi:
                continue
            tri_v = tt_list[0][ti_sup]
            tp = pp[tri_v]
            if (float(tp[:, 0].max()) < float(lo_xy[0]) or float(tp[:, 0].min()) > float(hi_xy[0])
                    or float(tp[:, 1].max()) < float(lo_xy[1]) or float(tp[:, 1].min()) > float(hi_xy[1])):
                continue
            for ea, eb, ec in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                pa_e, pb_e = tp[ea], tp[eb]
                ab2 = pb_e[:2] - pa_e[:2]
                l2_e = float(ab2[0] * ab2[0] + ab2[1] * ab2[1])
                if l2_e < 0.04:
                    continue
                t_raw = ((c_pts[:, 0] - float(pa_e[0])) * float(ab2[0])
                         + (c_pts[:, 1] - float(pa_e[1])) * float(ab2[1])) / l2_e
                tc_e = np.clip(t_raw, 0.04, 0.96)
                prj_xy = pa_e[:2][None, :] + tc_e[:, None] * ab2[None, :]
                prj_z = float(pa_e[2]) + tc_e * float(pb_e[2] - pa_e[2])
                dxy_e = dnp.hypot(c_pts[:, 0] - prj_xy[:, 0], c_pts[:, 1] - prj_xy[:, 1])
                dz_e = np.abs(c_pts[:, 2] - prj_z)
                ok_e = (dxy_e <= 0.90) & (dz_e <= 0.38)
                if not ok_e.any():
                    continue
                sc_e = np.where(ok_e, dxy_e + 1.5 * dz_e, np.inf)
                bi_e = int(np.argmin(sc_e))
                if float(sc_e[bi_e]) < best_edge_sc:
                    best_edge_sc = float(sc_e[bi_e])
                    tf_v = float(tc_e[bi_e])
                    p_new = (1.0 - tf_v) * pa_e + tf_v * pb_e
                    best_edge_hit = (
                        ti_sup, int(tri_v[ea]), int(tri_v[eb]), int(tri_v[ec]),
                        int(mm_list[0][ti_sup]), tf_v, p_new, c_pts[bi_e].copy(),
                    )
        # 2) Compare against direct vertex snap to an existing superstructure vertex
        best_v_sc = float("inf")
        best_v_pair = None
        if near_t.any():
            cand_sup = sup_pts[near_t]
            dx = c_pts[:, 0][:, None] - cand_sup[:, 0][None, :]
            dy = c_pts[:, 1][:, None] - cand_sup[:, 1][None, :]
            dxy = dnp.hypot(dx, dy)
            dz = np.abs(c_pts[:, 2][:, None] - cand_sup[:, 2][None, :])
            valid_v = (dxy <= 0.90) & (dz <= 0.38)
            if valid_v.any():
                score = np.where(valid_v, dxy + 1.5 * dz, np.inf)
                bi, tj = np.unravel_index(int(np.argmin(score)), score.shape)
                if np.isfinite(score[bi, tj]):
                    best_v_sc = float(score[bi, tj])
                    best_v_pair = (c_pts[bi].copy(), cand_sup[tj])
        if best_v_pair is not None and best_v_sc <= best_edge_sc + 0.05:
            old_p, new_p = best_v_pair
            same_v = dnp.norm(pp[v_idxs] - old_p[None, :], axis=1) < 1e-4
            pp[v_idxs[same_v]] = new_p
        elif best_edge_hit is not None:
            ti_sup, va_i, vb_i, vc_i, mi_sup, tf_v, p_new, old_p = best_edge_hit
            cur_uv_all = np.vstack(uu_list) if len(uu_list) > 1 else uu_list[0]
            uv_new = (1.0 - tf_v) * cur_uv_all[va_i] + tf_v * cur_uv_all[vb_i]
            new_vi = len(pp)
            pp = np.vstack([pp, p_new[None, :]])
            uu_list.append(uv_new[None, :])
            tt_list[0] = tt_list[0].copy()
            tt_list[0][ti_sup] = [va_i, new_vi, vc_i]
            tt_list.append(np.array([[new_vi, vb_i, vc_i]], np.int64))
            mm_list.append(np.array([mi_sup], mm.dtype))
            sup_v_idxs = np.append(sup_v_idxs, new_vi)
            sup_t_idxs.remove(ti_sup)
            same_v = dnp.norm(pp[v_idxs] - old_p[None, :], axis=1) < 1e-4
            pp[v_idxs[same_v]] = p_new

    if len(tt_list) == 1:
        return pp, tt_list[0], uu_list[0], mm_list[0]
    return pp, np.vstack(tt_list), np.vstack(uu_list), np.concatenate(mm_list)


def _weld_parapets_to_tops(pp, tt, uu, mm, top_mi, side_mi, pier_mask=None):
    """Weld non-pier DECK_SIDE barrier/parapet components (including sloping runs and mid-span trimmed runs)
    onto their parent DECK_TOP superstructure while keeping genuine support piers distinct."""
    if not len(tt):
        return pp, tt, uu, mm
    _bb = _get_brf_bridge()
    _rust = _bb.brf_fast if (_bb is not None and _bb.HAS_RUST and _bb.MODE != "off") else None
    if _rust is not None and hasattr(_rust, "weld_parapets_to_tops"):
        pm_arg = np.ascontiguousarray(pier_mask, dtype=bool) if pier_mask is not None else None
        pp_r, tt_r, uu_r, mm_r = _rust.weld_parapets_to_tops(
            np.ascontiguousarray(pp, np.float64),
            np.ascontiguousarray(tt, np.int64),
            np.ascontiguousarray(uu, np.float64),
            np.ascontiguousarray(mm, np.int64),
            int(top_mi),
            int(side_mi),
            pm_arg,
        )
        tt_r = tt_r.astype(tt.dtype, copy=False)
        mm_r = mm_r.astype(mm.dtype, copy=False)
        if _bb.MODE == "verify":
            pp_p, tt_p, uu_p, mm_p = _weld_parapets_to_tops_py(pp, tt, uu, mm, top_mi, side_mi, pier_mask=pier_mask)
            if not (np.array_equal(tt_p, tt_r) and np.array_equal(mm_p, mm_r)):
                raise AssertionError("brf_fast weld_parapets_to_tops topology diverged from Python")
            if not (np.allclose(pp_p, pp_r, rtol=0.0, atol=1e-11)
                    and np.allclose(uu_p, uu_r, rtol=0.0, atol=1e-11)):
                raise AssertionError("brf_fast weld_parapets_to_tops geometry diverged from Python")
            return pp_p, tt_p, uu_p, mm_p
        return pp_r, tt_r, uu_r, mm_r
    return _weld_parapets_to_tops_py(pp, tt, uu, mm, top_mi, side_mi, pier_mask=pier_mask)


def _reconcile_parapet_heights(specs):
    """Smooth cross-run height steps (>0.16 m within 0.55 m XY on the same deck level) across adjacent parapets."""
    out = {key: h for key, _e, _z, h in specs}
    n = len(specs)
    if n < 2:
        return out
    boxes = []
    for _key, edge, _pz, _h in specs:
        e2 = np.asarray(edge, np.float64)[:, :2]
        boxes.append((e2.min(0), e2.max(0)))
    adj = [[] for _ in range(n)]
    for i in range(n):
        loi, hii = boxes[i]
        for j in range(i + 1, n):
            loj, hij = boxes[j]
            if not (hii[0] + 0.55 < loj[0] or loi[0] - 0.55 > hij[0]
                    or hii[1] + 0.55 < loj[1] or loi[1] - 0.55 > hij[1]):
                adj[i].append(j)
                adj[j].append(i)
    if not any(adj):
        return out
    cur_h = [np.asarray(h, np.float64).copy() for _k, _e, _z, h in specs]
    s_lim = (JERSEY_H - END_H) / max(END_M, 1e-6)
    for _pass in range(2):
        samples = []
        for idx, (_key, edge, pz, _h0) in enumerate(specs):
            if not adj[idx]:
                samples.append(None)
                continue
            e2 = np.asarray(edge, np.float64)[:, :2]
            z_arr = np.asarray(pz, np.float64)
            h_arr = cur_h[idx]
            sx, sy, sz, st = [e2[:, 0]], [e2[:, 1]], [z_arr], [z_arr + h_arr]
            if len(e2) >= 2:
                seg = e2[1:] - e2[:-1]
                slen = dnp.hypot(seg[:, 0], seg[:, 1])
                for si in range(len(slen)):
                    ns = int(dmath.ceil(float(slen[si]) / 0.25))
                    if ns > 1:
                        f = np.arange(1, ns, dtype=np.float64) / float(ns)
                        sx.append(e2[si, 0] + f * seg[si, 0])
                        sy.append(e2[si, 1] + f * seg[si, 1])
                        z_s = z_arr[si] + f * (z_arr[si + 1] - z_arr[si])
                        h_s = h_arr[si] + f * (h_arr[si + 1] - h_arr[si])
                        sz.append(z_s)
                        st.append(z_s + h_s)
            samples.append((np.concatenate(sx), np.concatenate(sy), np.concatenate(sz), np.concatenate(st)))
        next_h = [h.copy() for h in cur_h]
        for i, (_key, edge, pz, h_orig) in enumerate(specs):
            if not adj[i]:
                continue
            e2 = np.asarray(edge, np.float64)[:, :2]
            z_arr = np.asarray(pz, np.float64)
            h_new = cur_h[i].copy()
            changed = False
            for m in range(len(e2)):
                px, py, zi = float(e2[m, 0]), float(e2[m, 1]), float(z_arr[m])
                ti = zi + float(h_new[m])
                best_top = ti
                for j in adj[i]:
                    sx, sy, sz, st = samples[j]
                    near = (np.abs(sx - px) <= 0.55) & (np.abs(sy - py) <= 0.55) & (np.abs(sz - zi) <= 0.55)
                    if not near.any():
                        continue
                    d = dnp.hypot(sx[near] - px, sy[near] - py)
                    ok = d <= 0.55
                    if ok.any():
                        cand = float(st[near][ok].min())
                        if cand < best_top:
                            best_top = cand
                if best_top + 0.16 < ti:
                    floor_h = min(END_H, float(h_orig[m]))
                    h_new[m] = max(floor_h, best_top + 0.16 - zi)
                    changed = True
            # Also bound coarse segments whose interior passes within 0.55 m of a lower adjacent run sample
            # (e.g., an adjacent pad wall ending mid-segment between two deck parapet stations).
            if len(e2) >= 2:
                seg_v = e2[1:] - e2[:-1]
                seg_l2 = (seg_v * seg_v).sum(axis=1)
                for m in range(len(e2) - 1):
                    l2 = float(seg_l2[m])
                    if l2 <= 0.25 * 0.25:
                        continue
                    ax, ay = float(e2[m, 0]), float(e2[m, 1])
                    vx, vy = float(seg_v[m, 0]), float(seg_v[m, 1])
                    x_lo, x_hi = min(ax, ax + vx) - 0.55, max(ax, ax + vx) + 0.55
                    y_lo, y_hi = min(ay, ay + vy) - 0.55, max(ay, ay + vy) + 0.55
                    za, zb = float(z_arr[m]), float(z_arr[m + 1])
                    z_lo, z_hi = min(za, zb) - 0.55, max(za, zb) + 0.55
                    for j in adj[i]:
                        sx, sy, sz, st = samples[j]
                        near = ((sx >= x_lo) & (sx <= x_hi) & (sy >= y_lo) & (sy <= y_hi)
                                & (sz >= z_lo) & (sz <= z_hi))
                        if not near.any():
                            continue
                        nx_s, ny_s, nz_s, nt_s = sx[near], sy[near], sz[near], st[near]
                        f_p = np.clip(((nx_s - ax) * vx + (ny_s - ay) * vy) / l2, 0.0, 1.0)
                        d_p = dnp.hypot(ax + f_p * vx - nx_s, ay + f_p * vy - ny_s)
                        z_p = za + f_p * (zb - za)
                        ok_p = (d_p <= 0.55) & (np.abs(z_p - nz_s) <= 0.55)
                        if not ok_p.any():
                            continue
                        f_ok = f_p[ok_p]
                        z_ok = z_p[ok_p]
                        t_ok = nt_s[ok_p]
                        h_ok = float(h_new[m]) + f_ok * (float(h_new[m + 1]) - float(h_new[m]))
                        excess = (z_ok + h_ok) - (t_ok + 0.16)
                        if float(excess.max()) > 1e-6:
                            worst_k = int(np.argmax(excess))
                            tgt_top = float(t_ok[worst_k]) + 0.16
                            for end_idx in (m, m + 1):
                                floor_e = min(END_H, float(h_orig[end_idx]))
                                cand_h = max(floor_e, tgt_top - float(z_arr[end_idx]))
                                if cand_h < float(h_new[end_idx]) - 1e-6:
                                    h_new[end_idx] = cand_h
                                    changed = True
            if changed and len(e2) >= 2:
                ds = dnp.hypot(*np.diff(e2, axis=0).T)
                for m in range(1, len(h_new)):
                    h_new[m] = min(float(h_new[m]), float(h_new[m - 1]) + s_lim * float(ds[m - 1]))
                for m in range(len(h_new) - 2, -1, -1):
                    h_new[m] = min(float(h_new[m]), float(h_new[m + 1]) + s_lim * float(ds[m]))
            next_h[i] = h_new
        cur_h = next_h
    for (key, _e, _z, _h), h_final in zip(specs, cur_h):
        out[key] = h_final
    return out


def _filter_beams_clear_of_roadway(beams, origin, P, T, M, top_mi, extra_ribbons=()):
    """Drop truss beams whose faces intrude into the (0.12, 4.78) m headroom envelope over interior 1 m road cells."""
    b_list = list(beams)
    if not b_list:
        return b_list
    o = np.asarray(origin, np.float64)
    road_bins = {}

    def _bin_tris(pts, tris):
        if not len(pts) or not len(tris):
            return
        tv = pts[tris]
        c = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        ln = dnp.norm(c, axis=1)
        up = (ln > 0.04) & ((c[:, 2] / np.maximum(ln, 1e-12)) > 0.70)
        for tri in tv[up]:
            cen = tri.mean(axis=0)
            m01 = (tri[0] + tri[1]) * 0.5
            m12 = (tri[1] + tri[2]) * 0.5
            m20 = (tri[2] + tri[0]) * 0.5
            for pt in (tri[0], tri[1], tri[2], cen, m01, m12, m20):
                road_bins.setdefault((int(dmath.floor(float(pt[0]))), int(dmath.floor(float(pt[1])))), []).append(
                    float(pt[2]))
            x0, x1 = float(tri[:, 0].min()), float(tri[:, 0].max())
            y0, y1 = float(tri[:, 1].min()), float(tri[:, 1].max())
            if max(x1 - x0, y1 - y0) > 1.4:
                ax, ay, az = float(tri[0, 0]), float(tri[0, 1]), float(tri[0, 2])
                bx, by, bz = float(tri[1, 0]), float(tri[1, 1]), float(tri[1, 2])
                cx_, cy_, cz_ = float(tri[2, 0]), float(tri[2, 1]), float(tri[2, 2])
                den = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
                if abs(den) > 1e-9:
                    for gx in range(int(dmath.floor(x0)), int(dmath.floor(x1)) + 1):
                        px = gx + 0.5
                        for gy in range(int(dmath.floor(y0)), int(dmath.floor(y1)) + 1):
                            py = gy + 0.5
                            w0 = ((by - cy_) * (px - cx_) + (cx_ - bx) * (py - cy_)) / den
                            w1 = ((cy_ - ay) * (px - cx_) + (ax - cx_) * (py - cy_)) / den
                            w2 = 1.0 - w0 - w1
                            if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                                road_bins.setdefault((gx, gy), []).append(w0 * az + w1 * bz + w2 * cz_)

    if P:
        off = 0
        for pi, ti, mi in zip(P, T, M):
            sel = mi == top_mi
            if sel.any():
                _bin_tris(pi, ti[sel] - off)
            off += len(pi)
    for r, c in extra_ribbons:
        if c.get("tunnel") or r[5] is None or r[4] not in ("base", "frontage"):
            continue
        left, right, z = np.asarray(r[0], np.float64), np.asarray(r[1], np.float64), np.asarray(r[5], np.float64)
        k = len(z)
        if k < 2:
            continue
        pts_r = np.vstack([np.c_[left, z] - o, np.c_[right, z] - o])
        ii = np.arange(k - 1, dtype=np.int64)
        tris_r = np.vstack([np.stack([ii, k + ii, k + ii + 1], 1), np.stack([ii, k + ii + 1, ii + 1], 1)])
        nrm_r = np.cross(pts_r[tris_r[:, 1]] - pts_r[tris_r[:, 0]], pts_r[tris_r[:, 2]] - pts_r[tris_r[:, 0]])
        flip_r = nrm_r[:, 2] < 0.0
        tris_r[flip_r] = tris_r[flip_r][:, ::-1]
        _bin_tris(pts_r, tris_r)
    if not road_bins:
        return b_list
    interior = {}
    for cell, vals in road_bins.items():
        if all((cell[0] + dx, cell[1] + dy) in road_bins for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))):
            sv = sorted(vals)
            lvls = [sv[0]]
            for v_z in sv[1:]:
                if v_z - lvls[-1] > 2.5:
                    lvls.append(v_z)
            interior[cell] = tuple(lvls)
    if not interior:
        return b_list
    p = np.array([x[0] for x in b_list], np.float64) - o
    q = np.array([x[1] for x in b_list], np.float64) - o
    w = np.array([x[2] for x in b_list], np.float64)[:, None] / 2.0
    h = np.array([x[3] for x in b_list], np.float64)[:, None] / 2.0
    d = q - p
    ln = np.maximum(dnp.norm(d, axis=1), 1e-9)
    d = d / ln[:, None]
    a = np.cross(d, [0.0, 0.0, 1.0])
    vert = dnp.norm(a, axis=1) < 1e-3
    a[vert] = [1.0, 0.0, 0.0]
    a /= dnp.norm(a, axis=1)[:, None]
    c_ax = np.cross(a, d)
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    V = np.stack([e + a * (sa * w) + c_ax * (sc * h) for e in (p, q) for sa, sc in corners], 1)
    side_t = np.array([(i, (i + 1) % 4, (i + 1) % 4 + 4) for i in range(4)]
                      + [(i, (i + 1) % 4 + 4, i + 4) for i in range(4)], np.int64)
    kept = []
    for bi, bm in enumerate(b_list):
        vb = V[bi][side_t]
        areas = 0.5 * dnp.norm(np.cross(vb[:, 1] - vb[:, 0], vb[:, 2] - vb[:, 0]), axis=1)
        cens = vb[areas > 0.01].mean(axis=1)
        t_samp = np.array([0.20, 0.35, 0.50, 0.65, 0.80], np.float64)[:, None]
        line_pts = p[bi][None, :] + t_samp * (q[bi] - p[bi])[None, :]
        probes = np.vstack([cens, line_pts]) if len(cens) else line_pts
        hit = False
        for pt in probes:
            lvls = interior.get((int(dmath.floor(float(pt[0]))), int(dmath.floor(float(pt[1])))))
            if lvls is not None and any(0.12 < (float(pt[2]) - zr) < 4.78 for zr in lvls):
                hit = True
                break
        if not hit:
            kept.append(bm)
    return kept


def _dedup_overlapping_beams(beams, origin):
    """Drop duplicate parallel box beams whose cross-sections interpenetrate over >=50% of the shorter span."""
    b_list = list(beams)
    if len(b_list) < 2:
        return b_list
    o = np.asarray(origin, np.float64)
    z_up = np.array([0.0, 0.0, 1.0], np.float64)
    items = []
    for i, b in enumerate(b_list):
        p = np.asarray(b[0], np.float64) - o
        q = np.asarray(b[1], np.float64) - o
        w = float(b[2])
        h = float(b[3])
        pt = b[4] if len(b) > 4 else "grey"
        dv = q - p
        ln = float(dnp.norm(dv))
        if ln <= 1e-6:
            continue
        du = dv / ln
        a_ax = np.cross(du, z_up)
        na = float(dnp.norm(a_ax))
        a_ax = np.array([1.0, 0.0, 0.0], np.float64) if na < 1e-3 else (a_ax / na)
        c_ax = np.cross(a_ax, du)
        pad = 0.5 * max(w, h)
        items.append((
            -round(ln, 5),
            round(float(0.5 * (p[0] + q[0])), 4),
            round(float(0.5 * (p[1] + q[1])), 4),
            round(float(0.5 * (p[2] + q[2])), 4),
            pt,
            i,
            ln, p, du, a_ax, c_ax, w, h,
            float(min(p[0], q[0])) - pad, float(max(p[0], q[0])) + pad,
            float(min(p[1], q[1])) - pad, float(max(p[1], q[1])) + pad,
            float(min(p[2], q[2])) - pad, float(max(p[2], q[2])) + pad,
            b,
        ))
    items.sort(key=lambda x: x[:6])
    kept = []
    out = []
    for it in items:
        (_nl, _mx, _my, _mz, _pt, _i, ln, p, du, a_ax, c_ax, w, h, x0, x1, y0, y1, z0, z1, b) = it
        dup = False
        q = p + ln * du
        for kln, kp, kdu, ka, kc, kw, kh, kx0, kx1, ky0, ky1, kz0, kz1 in kept:
            if x1 < kx0 or x0 > kx1 or y1 < ky0 or y0 > ky1 or z1 < kz0 or z0 > kz1:
                continue
            if abs(float(np.dot(du, kdu))) < 0.985:
                continue
            tp0 = float(np.dot(p - kp, kdu))
            tp1 = float(np.dot(q - kp, kdu))
            if tp0 > tp1:
                tp0, tp1 = tp1, tp0
            ov = min(kln, tp1) - max(0.0, tp0)
            if ov < 0.5 * min(ln, kln):
                continue
            s_mid = 0.5 * (max(0.0, tp0) + min(kln, tp1))
            m_k = kp + s_mid * kdu
            tb = max(0.0, min(ln, float(np.dot(m_k - p, du))))
            delta = (p + tb * du) - m_k
            lat = abs(float(np.dot(delta, ka)))
            vrt = abs(float(np.dot(delta, kc)))
            if lat < 0.5 * (w + kw) - 0.02 and vrt < 0.5 * (h + kh) - 0.02:
                dup = True
                break
        if not dup:
            kept.append((ln, p, du, a_ax, c_ax, w, h, x0, x1, y0, y1, z0, z1))
            out.append(b)
    return out


def _tri2d_overlap_interior(a2, b2):
    """True when 2D triangles a2 (3, 2) and b2 (3, 2) share interior area (shrunk 1% from edges)."""
    ca, cb = a2.mean(axis=0), b2.mean(axis=0)
    sa = ca + 0.99 * (a2 - ca)
    sb = cb + 0.99 * (b2 - cb)

    def _pt_in(pt, t):
        d0 = (pt[0] - t[1, 0]) * (t[0, 1] - t[1, 1]) - (t[0, 0] - t[1, 0]) * (pt[1] - t[1, 1])
        d1 = (pt[0] - t[2, 0]) * (t[1, 1] - t[2, 1]) - (t[1, 0] - t[2, 0]) * (pt[1] - t[2, 1])
        d2 = (pt[0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (pt[1] - t[0, 1])
        return not (((d0 < 0.0) or (d1 < 0.0) or (d2 < 0.0)) and ((d0 > 0.0) or (d1 > 0.0) or (d2 > 0.0)))

    def _seg_ccw(p1, p2, p3):
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])

    for p in sa:
        if _pt_in(p, sb):
            return True
    for p in sb:
        if _pt_in(p, sa):
            return True
    for i in range(3):
        p1, p2 = sa[i], sa[(i + 1) % 3]
        for j in range(3):
            q1, q2 = sb[j], sb[(j + 1) % 3]
            if (_seg_ccw(p1, q1, q2) != _seg_ccw(p2, q1, q2)) and (_seg_ccw(p1, p2, q1) != _seg_ccw(p1, p2, q2)):
                return True
    return False


def _dedup_coplanar_upward_tris(pp, tt, mm, top_mi):
    """Remove duplicate or overlapping coplanar upward DECK_TOP triangles (< 2.8 mm dz, <= 0.26 m centroid XY)."""
    cand = np.flatnonzero(mm == top_mi)
    if len(cand) < 2:
        return tt, mm
    tv = pp[tt[cand]]
    cr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    ln = dnp.norm(cr, axis=1)
    up = (ln >= 0.16) & ((cr[:, 2] / np.maximum(ln, 1e-12)) > 0.75)
    if int(up.sum()) < 2:
        return tt, mm
    keep = np.ones(len(tt), bool)
    seen_vkeys = set()
    grid = {}
    up_k = np.flatnonzero(up)
    order_k = sorted(
        up_k.tolist(),
        key=lambda k: (
            -round(float(ln[k]), 5),
            round(float(tv[k, :, 2].mean()), 5),
            round(float(tv[k, :, 0].mean()), 5),
            round(float(tv[k, :, 1].mean()), 5),
            int(cand[k]),
        ),
    )
    for k in order_k:
        ti = int(cand[k])
        v0, v1, v2 = int(tt[ti, 0]), int(tt[ti, 1]), int(tt[ti, 2])
        vkey = tuple(sorted((v0, v1, v2)))
        if vkey in seen_vkeys:
            keep[ti] = False
            continue
        tri_xyz = tv[k]
        cen = tri_xyz.mean(axis=0)
        cx, cy, cz = float(cen[0]), float(cen[1]), float(cen[2])
        nrm = cr[k] / float(ln[k])
        gx, gy = int(dmath.floor(cx / 0.5)), int(dmath.floor(cy / 0.5))
        vset = {v0, v1, v2}
        dup = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for prev_vset, px, py, pz, pnrm, pxy in grid.get((gx + dx, gy + dy), ()):
                    if not vset.isdisjoint(prev_vset):
                        continue
                    if abs(cz - pz) >= 0.0028:
                        continue
                    if float(dnp.hypot(cx - px, cy - py)) > 0.26:
                        continue
                    if float(dnp.matmul(nrm, pnrm)) < 0.98:
                        continue
                    if _tri2d_overlap_interior(tri_xyz[:, :2], pxy):
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if dup:
            keep[ti] = False
        else:
            seen_vkeys.add(vkey)
            grid.setdefault((gx, gy), []).append((vset, cx, cy, cz, nrm, tri_xyz[:, :2]))
    if keep.all():
        return tt, mm
    return tt[keep], mm[keep]


def _taper_unparapeted_abut_reach(rl, rr, sl, sr, cl, cr_, left, right, u, abuts, p_runs,
                                  other_deck_pts=None):
    """Taper the extra PARAPET_W slab ledge down to 0 at open abutment rows where no parapet stands."""
    if not abuts or len(left) == 0:
        return rl, rr
    ab_arr = np.asarray(abuts, np.float64)
    if ab_arr.ndim != 2 or len(ab_arr) == 0:
        return rl, rr
    par_parts = [np.asarray(pr["edge"], np.float64)[:, :2] for pr in (p_runs or ()) if len(pr.get("edge", ()))]
    par_pts = np.concatenate(par_parts, axis=0) if par_parts else np.zeros((0, 2), np.float64)
    mid = 0.5 * (left + right)
    d_ab = dnp.hypot(mid[:, None, 0] - ab_arr[None, :, 0], mid[:, None, 1] - ab_arr[None, :, 1]).min(1)
    near = d_ab <= 4.5
    if not near.any():
        return rl, rr
    rl_out = np.asarray(rl, np.float64).copy()
    rr_out = np.asarray(rr, np.float64).copy()
    for edge_pts, r_arr, s_arr, cov_arr, sign in (
        (left, rl_out, sl, cl, 1.0),
        (right, rr_out, sr, cr_, -1.0),
    ):
        for i in np.flatnonzero(near).tolist():
            if cov_arr[i] or s_arr[i] > 0.0 or not (0.0 < r_arr[i] <= PARAPET_W + 1e-3):
                continue
            ep = edge_pts[i] + u[i] * (sign * float(r_arr[i]))
            if other_deck_pts is not None and len(other_deck_pts):
                # Do not narrow a median/fork edge that faces an adjoining bridge deck.
                rel_d = other_deck_pts - ep[None, :]
                out_d = rel_d[:, 0] * (sign * float(u[i, 0])) + rel_d[:, 1] * (sign * float(u[i, 1]))
                lat_d = np.abs(-rel_d[:, 0] * float(u[i, 1]) + rel_d[:, 1] * float(u[i, 0]))
                if ((out_d >= -0.5) & (out_d <= MEDIAN_JOIN_M) & (lat_d <= 2.5)).any():
                    continue
            if len(par_pts):
                d_par = float(dnp.hypot(par_pts[:, 0] - ep[0], par_pts[:, 1] - ep[1]).min())
            else:
                d_par = 99.0
            if d_par > 0.40:
                scale = max(0.0, 1.0 - (d_par - 0.40) / 1.0)
                r_arr[i] *= scale
    return rl_out, rr_out


def _collapsed_hairpin_z(edge_xy, other_xy, z_edge, max_grade=0.14):
    """For a collapsed inner hairpin curve (inner arc < 35% of outer and chord grade > max_grade),
    distribute edge height smoothly along centerline arc length instead of the shrunk inner arc."""
    z_in = np.asarray(z_edge, np.float64)
    if len(z_in) < 3 or other_xy is None:
        return None
    xy = np.asarray(edge_xy, np.float64)[:, :2]
    oxy = np.asarray(other_xy, np.float64)[:, :2]
    if len(oxy) != len(xy):
        return None
    ds_self = float(np.sum(dnp.hypot(*np.diff(xy, axis=0).T)))
    ds_oth = float(np.sum(dnp.hypot(*np.diff(oxy, axis=0).T)))
    lo, hi = min(ds_self, ds_oth), max(ds_self, ds_oth)
    if hi <= 1e-4 or lo >= 0.35 * hi:
        return None
    if abs(float(z_in[-1] - z_in[0])) <= float(max_grade) * max(lo, 1e-4):
        return None
    sm = np.concatenate(([0.0], np.cumsum(dnp.hypot(*np.diff(0.5 * (xy + oxy), axis=0).T))))
    if sm[-1] <= 1e-4:
        return None
    return float(z_in[0]) + (float(z_in[-1]) - float(z_in[0])) * (sm / sm[-1])


def _relax_pinched_edge_z(edge_xy, z_edge, other_xy=None, max_grade=0.14):
    """Relax interior edge z where tight curvature or transverse skew pinches triangle altitude into a steep tilt."""
    z_in = np.asarray(z_edge, np.float64)
    k = len(z_in)
    if k < 3:
        return z_in, False
    zh = _collapsed_hairpin_z(edge_xy, other_xy, z_in, max_grade=max_grade)
    if zh is not None:
        return zh, not np.allclose(zh, z_in, atol=1e-6)
    xy = np.asarray(edge_xy, np.float64)[:, :2]
    seg = np.diff(xy, axis=0)
    ds = dnp.hypot(seg[:, 0], seg[:, 1])
    ds_eff = ds
    if other_xy is not None:
        oxy = np.asarray(other_xy, np.float64)[:, :2]
        if len(oxy) == k:
            la = oxy[:-1] - xy[:-1]
            lb = oxy[1:] - xy[1:]
            na = np.maximum(dnp.hypot(la[:, 0], la[:, 1]), 1e-6)
            nb = np.maximum(dnp.hypot(lb[:, 0], lb[:, 1]), 1e-6)
            ha = np.abs(seg[:, 0] * la[:, 1] - seg[:, 1] * la[:, 0]) / na
            hb = np.abs(seg[:, 0] * lb[:, 1] - seg[:, 1] * lb[:, 0]) / nb
            ds_eff = np.minimum(ds, np.maximum(np.minimum(ha, hb), 0.15 * ds))
    dz = np.abs(np.diff(z_in))
    if not (dz > max_grade * np.maximum(ds_eff, 1e-4) + 1e-6).any():
        return z_in, False
    tot_ds = float(np.sum(ds_eff))
    eff_g = max(float(max_grade), abs(float(z_in[-1] - z_in[0])) / max(tot_ds, 1e-4) + 1e-4)
    lim = eff_g * np.maximum(ds_eff, 1e-4)
    zf = z_in.copy()
    for i in range(1, k - 1):
        lo, hi = zf[i - 1] - lim[i - 1], zf[i - 1] + lim[i - 1]
        if zf[i] < lo:
            zf[i] = lo
        elif zf[i] > hi:
            zf[i] = hi
    for i in range(k - 2, 0, -1):
        lo, hi = zf[i + 1] - lim[i], zf[i + 1] + lim[i]
        if zf[i] < lo:
            zf[i] = lo
        elif zf[i] > hi:
            zf[i] = hi
    zb = z_in.copy()
    for i in range(k - 2, 0, -1):
        lo, hi = zb[i + 1] - lim[i], zb[i + 1] + lim[i]
        if zb[i] < lo:
            zb[i] = lo
        elif zb[i] > hi:
            zb[i] = hi
    for i in range(1, k - 1):
        lo, hi = zb[i - 1] - lim[i - 1], zb[i - 1] + lim[i - 1]
        if zb[i] < lo:
            zb[i] = lo
        elif zb[i] > hi:
            zb[i] = hi
    return 0.5 * (zf + zb), True


def _relax_deck_crest_dihedral(el, er, zl, zr, max_dihedral_deg=9.2, max_cross_slope=None):
    """Clamp excessive cross-slope on pinched narrow deck rows (and optionally unbanked interior rows
    diverged by independent edge relaxation) and fair interior crest/sag rib dihedrals > 9.2 deg
    while keeping endpoints 0 and k-1 strictly pinned."""
    el_a = np.asarray(el, np.float64)[:, :2]
    er_a = np.asarray(er, np.float64)[:, :2]
    zl_o = np.asarray(zl, np.float64)
    zr_o = np.asarray(zr, np.float64)
    k = len(zl_o)
    if k < 3:
        return zl_o, zr_o, False
    zm_h = _collapsed_hairpin_z(el_a, er_a, 0.5 * (zl_o + zr_o))
    if zm_h is not None:
        if max_cross_slope is None:
            return zl_o, zr_o, False
        chg_h = (not np.allclose(zm_h, zl_o, atol=1e-6)) or (not np.allclose(zm_h, zr_o, atol=1e-6))
        return zm_h, zm_h, chg_h
    changed = False
    zl_c = zl_o.copy()
    zr_c = zr_o.copy()

    # Pass A: clamp excessive cross-slope on sharply pinched narrow rows (e.g. gore noses widening rapidly).
    w = dnp.hypot(*(el_a - er_a).T)
    w_med = float(np.median(w))
    pinched = (w_med >= 3.0) & (w < 0.35 * w_med) & (np.abs(zl_c - zr_c) > 0.045 * np.maximum(w, 0.05))
    if pinched.any():
        mid_z = 0.5 * (zl_c[pinched] + zr_c[pinched])
        half_cap = 0.025 * w[pinched]
        sgn = np.where(zl_c[pinched] >= zr_c[pinched], 1.0, -1.0)
        zl_c[pinched] = mid_z + sgn * half_cap
        zr_c[pinched] = mid_z - sgn * half_cap
        changed = True

    if max_cross_slope is not None and k >= 3:
        # Cap artificial cross-slope divergence introduced when unbanked left/right edges
        # are relaxed independently around tight curves; alternate with _relax_pinched_edge_z
        # under the shared chord grade (max of left/right eff_g) so clamping never re-steepens
        # a short inner-corner edge and never oscillates, while keeping endpoints pinned.
        def _edge_eff_g(xy, zv, oxy):
            seg = np.diff(xy, axis=0)
            ds = dnp.hypot(seg[:, 0], seg[:, 1])
            la = oxy[:-1] - xy[:-1]
            lb = oxy[1:] - xy[1:]
            na = np.maximum(dnp.hypot(la[:, 0], la[:, 1]), 1e-6)
            nb = np.maximum(dnp.hypot(lb[:, 0], lb[:, 1]), 1e-6)
            ha = np.abs(seg[:, 0] * la[:, 1] - seg[:, 1] * la[:, 0]) / na
            hb = np.abs(seg[:, 0] * lb[:, 1] - seg[:, 1] * lb[:, 0]) / nb
            ds_eff = np.minimum(ds, np.maximum(np.minimum(ha, hb), 0.15 * ds))
            return max(0.14, abs(float(zv[-1] - zv[0])) / max(float(np.sum(ds_eff)), 1e-4) + 1e-4)

        eg_lr = max(_edge_eff_g(el_a, zl_c, er_a), _edge_eff_g(er_a, zr_c, el_a))
        for _it_lr in range(3):
            dz_lr = zl_c - zr_c
            lim_lr = float(max_cross_slope) * np.maximum(w, 0.05)
            over_lr = np.abs(dz_lr) > lim_lr
            over_lr[0] = False
            over_lr[-1] = False
            if not over_lr.any():
                break
            mid_z = 0.5 * (zl_c[over_lr] + zr_c[over_lr])
            half_cap = 0.5 * lim_lr[over_lr]
            sgn = np.where(dz_lr[over_lr] >= 0.0, 1.0, -1.0)
            zl_c[over_lr] = mid_z + sgn * half_cap
            zr_c[over_lr] = mid_z - sgn * half_cap
            zl_c, _ = _relax_pinched_edge_z(el_a, zl_c, other_xy=er_a, max_grade=eg_lr)
            zr_c, _ = _relax_pinched_edge_z(er_a, zr_c, other_xy=el_a, max_grade=eg_lr)
            changed = True

    # Pass B: fair sharp interior crest/sag transverse rib dihedrals (> max_dihedral_deg) with pinned endpoints.
    mid_xy = 0.5 * (el_a + er_a)
    ds_mid = dnp.hypot(*np.diff(mid_xy, axis=0).T)
    rib_v = er_a - el_a
    rib_l = np.maximum(dnp.hypot(rib_v[:, 0], rib_v[:, 1]), 1e-6)
    ru = rib_v / rib_l[:, None]
    h_eff = np.empty(k - 1, np.float64)
    for i in range(k - 1):
        # Perpendicular distances between consecutive transverse ribs i and i+1
        p0 = abs(float((el_a[i + 1, 0] - el_a[i, 0]) * (-ru[i, 1]) + (el_a[i + 1, 1] - el_a[i, 1]) * ru[i, 0]))
        p1 = abs(float((er_a[i + 1, 0] - el_a[i, 0]) * (-ru[i, 1]) + (er_a[i + 1, 1] - el_a[i, 1]) * ru[i, 0]))
        q0 = abs(float((el_a[i, 0] - el_a[i + 1, 0]) * (-ru[i + 1, 1]) + (el_a[i, 1] - el_a[i + 1, 1]) * ru[i + 1, 0]))
        q1 = abs(float((er_a[i, 0] - el_a[i + 1, 0]) * (-ru[i + 1, 1]) + (er_a[i, 1] - el_a[i + 1, 1]) * ru[i + 1, 0]))
        h_raw = min(p0, p1, q0, q1)
        ds_i = float(ds_mid[i])
        if 0.01 <= ds_i < 0.25 and h_raw >= 0.25 * ds_i:
            h_eff[i] = ds_i
        else:
            h_eff[i] = max(0.25, min(ds_i, h_raw))
    zm0 = 0.5 * (zl_c + zr_c)
    zm = zm0.copy()
    rad_lim = math.radians(float(max_dihedral_deg))
    ang = np.arctan(np.diff(zm) / h_eff)
    if len(ang) >= 2 and float(np.max(np.abs(np.diff(ang)))) > rad_lim:
        for _it in range(10):
            ang = np.arctan(np.diff(zm) / h_eff)
            da = np.abs(np.diff(ang))
            kink_i = np.flatnonzero(da > rad_lim) + 1
            if not len(kink_i):
                break
            zm_new = zm.copy()
            for ii in kink_i.tolist():
                h0 = float(h_eff[ii - 1])
                h1 = float(h_eff[ii])
                z_lin = (h1 * float(zm[ii - 1]) + h0 * float(zm[ii + 1])) / max(h0 + h1, 1e-6)
                z_cand = 0.5 * float(zm[ii]) + 0.5 * z_lin
                shift = max(-0.18, min(0.18, z_cand - float(zm0[ii])))
                zm_new[ii] = float(zm0[ii]) + shift
            if float(np.max(np.abs(zm_new - zm))) < 1e-5:
                break
            zm = zm_new
        dz_m = zm - zm0
        if float(np.max(np.abs(dz_m))) > 1e-5:
            zl_c = zl_c + dz_m
            zr_c = zr_c + dz_m
            if max_cross_slope is not None:
                zl_c, _ = _relax_pinched_edge_z(el_a, zl_c, other_xy=er_a, max_grade=eg_lr)
                zr_c, _ = _relax_pinched_edge_z(er_a, zr_c, other_xy=el_a, max_grade=eg_lr)
            changed = True
    return (zl_c, zr_c, True) if changed else (zl_o, zr_o, False)


def _flip_steep_deck_top_slivers(pp, tt, mm, top_mi, max_passes=4):
    """Flip shared interior diagonals of convex DECK_TOP quads containing a steep (>11.5 deg)
    thin sliver (XY altitude <= 0.75 m) when strictly reducing worst tilt by >= 2 deg and >= 10%
    and strictly increasing minimum XY altitude without moving vertices or boundary edges."""
    if not len(pp) or not len(tt):
        return tt
    is_top = (mm == top_mi)
    if int(is_top.sum()) < 2:
        return tt
    tt_out = None
    cos_min = 0.35
    for _pass in range(max_passes):
        cur_t = tt_out if tt_out is not None else tt
        top_idx = np.flatnonzero(is_top)
        tv = pp[cur_t[top_idx]]
        cr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        ln = np.maximum(dnp.norm(cr, axis=1), 1e-12)
        up = (cr[:, 2] / ln) > cos_min
        up &= np.isfinite(tv).all(axis=(1, 2))
        if int(up.sum()) < 2:
            break
        u_idx = top_idx[up]
        tv_u = tv[up]
        nrm_z = cr[up, 2] / ln[up]
        tilts = np.degrees(np.arccos(np.clip(nrm_z, -1.0, 1.0)))
        e01 = dnp.hypot(tv_u[:, 1, 0] - tv_u[:, 0, 0], tv_u[:, 1, 1] - tv_u[:, 0, 1])
        e12 = dnp.hypot(tv_u[:, 2, 0] - tv_u[:, 1, 0], tv_u[:, 2, 1] - tv_u[:, 1, 1])
        e20 = dnp.hypot(tv_u[:, 0, 0] - tv_u[:, 2, 0], tv_u[:, 0, 1] - tv_u[:, 2, 1])
        emax = np.maximum(e01, np.maximum(e12, e20))
        area2d = 0.5 * np.abs(
            (tv_u[:, 1, 0] - tv_u[:, 0, 0]) * (tv_u[:, 2, 1] - tv_u[:, 0, 1])
            - (tv_u[:, 1, 1] - tv_u[:, 0, 1]) * (tv_u[:, 2, 0] - tv_u[:, 0, 0])
        )
        alt_xy = 2.0 * area2d / np.maximum(emax, 1e-12)
        if not np.any((tilts > 11.5) & (alt_xy <= 0.75)):
            break
        q_all = np.round(pp * 500.0).astype(np.int64)
        q_tri = []
        edge_tris = {}
        for li, ti in enumerate(u_idx.tolist()):
            q3 = [
                (int(q_all[int(cur_t[ti, j]), 0]), int(q_all[int(cur_t[ti, j]), 1]), int(q_all[int(cur_t[ti, j]), 2]))
                for j in range(3)
            ]
            q_tri.append(q3)
            for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
                ek = (q3[a_i], q3[b_i]) if q3[a_i] < q3[b_i] else (q3[b_i], q3[a_i])
                edge_tris.setdefault(ek, []).append((li, a_i, b_i))
        cands = []
        for ek, ts in edge_tris.items():
            if len(ts) != 2:
                continue
            (la, a0, a1), (lb, b0, b1) = ts
            t_max = max(float(tilts[la]), float(tilts[lb]))
            if t_max <= 11.5:
                continue
            if min(float(alt_xy[la]), float(alt_xy[lb])) > 0.75:
                continue
            cands.append((t_max, ek, la, a0, a1, lb, b0, b1))
        if not cands:
            break
        cands.sort(key=lambda it: (-it[0], it[1]))
        used = set()
        flipped = False
        for t_max, ek, la, a0, a1, lb, b0, b1 in cands:
            if la in used or lb in used:
                continue
            ta = int(u_idx[la])
            tb = int(u_idx[lb])
            ac = 3 - a0 - a1
            bc = 3 - b0 - b1
            qa0, qa1, qac = q_tri[la][a0], q_tri[la][a1], q_tri[la][ac]
            qb0, qb1, qbc = q_tri[lb][b0], q_tri[lb][b1], q_tri[lb][bc]
            if qac == qbc or qac == qa0 or qac == qa1 or qbc == qa0 or qbc == qa1:
                continue
            new_ek = (qac, qbc) if qac < qbc else (qbc, qac)
            if new_ek in edge_tris:
                continue
            ia0, ia1, iac = int(cur_t[ta, a0]), int(cur_t[ta, a1]), int(cur_t[ta, ac])
            ib0, ib1, ibc = int(cur_t[tb, b0]), int(cur_t[tb, b1]), int(cur_t[tb, bc])
            # Match shared corner indices directly; require exact 3D coincidence <= 1e-4 m otherwise.
            if qa0 == qb0:
                p_sh0, p_sh1 = pp[ia0], pp[ib0]
                p_ot0, p_ot1 = pp[ia1], pp[ib1]
            else:
                p_sh0, p_sh1 = pp[ia0], pp[ib1]
                p_ot0, p_ot1 = pp[ia1], pp[ib0]
            if float(dnp.norm(p_sh0 - p_sh1)) > 1e-4 or float(dnp.norm(p_ot0 - p_ot1)) > 1e-4:
                continue
            p_a, p_b, p_c, p_d = pp[ia0], pp[ia1], pp[iac], pp[ibc]
            # Strictly convex quad test: both new triangles keep positive XY area summing to original area.
            a1_xy = 0.5 * abs(float((p_d[0] - p_c[0]) * (p_a[1] - p_c[1]) - (p_d[1] - p_c[1]) * (p_a[0] - p_c[0])))
            a2_xy = 0.5 * abs(float((p_d[0] - p_c[0]) * (p_b[1] - p_c[1]) - (p_d[1] - p_c[1]) * (p_b[0] - p_c[0])))
            orig_xy = float(area2d[la]) + float(area2d[lb])
            if a1_xy <= 1e-4 or a2_xy <= 1e-4 or abs((a1_xy + a2_xy) - orig_xy) > max(1e-5, 1e-4 * orig_xy):
                continue
            cr1 = np.cross(p_d - p_c, p_a - p_c)
            cr2 = np.cross(p_b - p_c, p_d - p_c)
            l1 = float(dnp.norm(cr1))
            l2 = float(dnp.norm(cr2))
            if l1 <= 1e-12 or l2 <= 1e-12:
                continue
            # Require strictly consistent upward signed winding for both new triangles.
            if float(cr1[2]) <= 0.0:
                t1_new = (iac, ia0, ibc)
                nz1 = -float(cr1[2]) / l1
            else:
                t1_new = (iac, ibc, ia0)
                nz1 = float(cr1[2]) / l1
            if float(cr2[2]) <= 0.0:
                t2_new = (iac, ibc, ia1)
                nz2 = -float(cr2[2]) / l2
            else:
                t2_new = (iac, ia1, ibc)
                nz2 = float(cr2[2]) / l2
            if nz1 <= 0.5 or nz2 <= 0.5:
                continue
            ang1 = math.degrees(math.acos(max(-1.0, min(1.0, nz1))))
            ang2 = math.degrees(math.acos(max(-1.0, min(1.0, nz2))))
            aft_max = max(ang1, ang2)
            em1 = max(dnp.hypot(*(p_d[:2] - p_c[:2])), dnp.hypot(*(p_a[:2] - p_d[:2])), dnp.hypot(*(p_c[:2] - p_a[:2])))
            em2 = max(dnp.hypot(*(p_d[:2] - p_c[:2])), dnp.hypot(*(p_b[:2] - p_d[:2])), dnp.hypot(*(p_c[:2] - p_b[:2])))
            alt_aft = min(2.0 * a1_xy / max(float(em1), 1e-12), 2.0 * a2_xy / max(float(em2), 1e-12))
            if alt_aft <= min(float(alt_xy[la]), float(alt_xy[lb])):
                continue
            if aft_max >= min(t_max - 2.0, 0.90 * t_max):
                continue
            if tt_out is None:
                tt_out = cur_t.copy()
            tt_out[ta] = t1_new
            tt_out[tb] = t2_new
            edge_tris[new_ek] = [(la, 0, 1), (lb, 0, 1)]
            used.add(la)
            used.add(lb)
            flipped = True
        if not flipped:
            break
    return tt if tt_out is None else tt_out


def _fair_deck_top_sliver_steps(pp, tt, mm, top_mi):
    """Weld vertical micro-steps across razor-thin DECK_TOP needle slivers (short edge <= 0.35 m, long >= 1.2 m,
    grade > 6%, dz <= 0.25 m) toward the larger-area neighbor, keeping sidewalls and soffits watertight."""
    if not len(pp) or not len(tt):
        return pp
    is_top = (mm == top_mi)
    if not is_top.any():
        return pp
    pp_out = None
    for _pass in range(3):
        cur_p = pp_out if pp_out is not None else pp
        top_idx = np.flatnonzero(is_top)
        tv = cur_p[tt[top_idx]]
        cr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        ln = np.maximum(dnp.norm(cr, axis=1), 1e-12)
        up = (cr[:, 2] / ln) > 0.5
        if not up.any():
            break
        u_idx = top_idx[up]
        tv_u = tv[up]
        e01 = dnp.hypot(tv_u[:, 1, 0] - tv_u[:, 0, 0], tv_u[:, 1, 1] - tv_u[:, 0, 1])
        e12 = dnp.hypot(tv_u[:, 2, 0] - tv_u[:, 1, 0], tv_u[:, 2, 1] - tv_u[:, 1, 1])
        e20 = dnp.hypot(tv_u[:, 0, 0] - tv_u[:, 2, 0], tv_u[:, 0, 1] - tv_u[:, 2, 1])
        emin = np.minimum(e01, np.minimum(e12, e20))
        emax = np.maximum(e01, np.maximum(e12, e20))
        sliv = (emin >= 0.005) & (emin <= 0.35) & (emax >= 1.20)
        if not sliv.any():
            break
        nrm_u = cr[up] / ln[up][:, None]
        area2d = 0.5 * np.abs(
            (tv_u[:, 1, 0] - tv_u[:, 0, 0]) * (tv_u[:, 2, 1] - tv_u[:, 0, 1])
            - (tv_u[:, 1, 1] - tv_u[:, 0, 1]) * (tv_u[:, 2, 0] - tv_u[:, 0, 0])
        )
        q_all = np.round(cur_p * 500.0).astype(np.int64)
        v_area = {}
        v_tris = {}
        edge_tris = {}
        q_tri = []
        for li, ti in enumerate(u_idx.tolist()):
            a2 = float(area2d[li])
            q3 = [
                (int(q_all[int(tt[ti, j]), 0]), int(q_all[int(tt[ti, j]), 1]), int(q_all[int(tt[ti, j]), 2]))
                for j in range(3)
            ]
            q_tri.append(q3)
            for qk in q3:
                v_area[qk] = v_area.get(qk, 0.0) + a2
                v_tris.setdefault(qk, []).append(li)
            for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
                ek = (q3[a_i], q3[b_i]) if q3[a_i] < q3[b_i] else (q3[b_i], q3[a_i])
                edge_tris.setdefault(ek, []).append(li)
        cos_102 = math.cos(math.radians(10.2))
        cos_105 = math.cos(math.radians(10.5))
        shifts = {}
        bad_cands = []
        for li in np.flatnonzero(sliv).tolist():
            ti = int(u_idx[li])
            q3 = q_tri[li]
            # Only act if this sliver itself is tilted > 10.2 deg or has a > 10.5 deg dihedral with a welded neighbor.
            bad_sliv = float(nrm_u[li, 2]) < cos_102
            if not bad_sliv:
                for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
                    ek = (q3[a_i], q3[b_i]) if q3[a_i] < q3[b_i] else (q3[b_i], q3[a_i])
                    for nb in edge_tris.get(ek, ()):
                        if nb != li and float(np.dot(nrm_u[li], nrm_u[nb])) < cos_105:
                            bad_sliv = True
                            break
                    if bad_sliv:
                        break
            if not bad_sliv:
                continue
            es = (float(e01[li]), float(e12[li]), float(e20[li]))
            which = 0 if es[0] <= es[1] and es[0] <= es[2] else (1 if es[1] <= es[2] else 2)
            va = int(tt[ti, which])
            vb = int(tt[ti, (which + 1) % 3])
            dxy = es[which]
            za, zb = float(cur_p[va, 2]), float(cur_p[vb, 2])
            dz_ab = abs(za - zb)
            if dz_ab <= 0.06 * dxy or dz_ab > 0.25:
                continue
            qa = q3[which]
            qb = q3[(which + 1) % 3]
            if qa == qb:
                continue
            cands = ([(qa, qb, za, zb, vb), (qb, qa, zb, za, va)]
                     if v_area.get(qa, 0.0) >= v_area.get(qb, 0.0)
                     else [(qb, qa, zb, za, va), (qa, qb, za, zb, vb)])
            bad_cands.append(cands)
            for q_anch, q_mov, z_anch, z_mov, v_mov in cands:
                dz_req = z_anch - z_mov
                inc = v_tris.get(q_mov, ())
                if not inc:
                    continue
                # Stage 1: exact monotone tilt guard (accept if worst incident tilt drops > 1.0 deg).
                worst_bef = 0.0
                worst_aft = 0.0
                worsened = False
                for lj in inc:
                    bef_j = math.degrees(math.acos(min(1.0, max(-1.0, float(nrm_u[lj, 2])))))
                    worst_bef = max(worst_bef, bef_j)
                    t3 = tv_u[lj].copy()
                    qj = q_tri[lj]
                    for vj in range(3):
                        if qj[vj] == q_mov:
                            t3[vj, 2] += dz_req
                    cr_j = np.cross(t3[1] - t3[0], t3[2] - t3[0])
                    ln_j = float(dnp.norm(cr_j))
                    if ln_j > 1e-12:
                        aft_j = math.degrees(math.acos(min(1.0, max(-1.0, float(cr_j[2]) / ln_j))))
                        worst_aft = max(worst_aft, aft_j)
                        if aft_j > max(10.5, bef_j + 0.25):
                            worsened = True
                            break
                if (not worsened) and worst_aft < worst_bef - 1.0:
                    prev = shifts.get(q_mov)
                    if prev is None or abs(dz_req) > abs(prev[0]):
                        shifts[q_mov] = (dz_req, float(cur_p[v_mov, 0]), float(cur_p[v_mov, 1]), z_mov)
                    break
        if not shifts and bad_cands:
            # Stage 2 (only after Stage 1 tilt moves have settled): dihedral-aware fallback for
            # opposite-sign V-creases (> 10.5 deg) whose individual triangles stay under 10.2 deg tilt.
            for cands in bad_cands:
                best_move = None
                for q_anch, q_mov, z_anch, z_mov, v_mov in cands:
                    inc = v_tris.get(q_mov, ())
                    if not inc:
                        continue
                    inc_set = set(inc)
                    inc_edges = []
                    seen_e = set()
                    for lj in inc:
                        qj = q_tri[lj]
                        for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
                            ek = (qj[a_i], qj[b_i]) if qj[a_i] < qj[b_i] else (qj[b_i], qj[a_i])
                            if ek in seen_e:
                                continue
                            seen_e.add(ek)
                            ts_e = edge_tris.get(ek, ())
                            if len(ts_e) >= 2:
                                for idx_a in range(len(ts_e)):
                                    for idx_b in range(idx_a + 1, len(ts_e)):
                                        inc_edges.append((ts_e[idx_a], ts_e[idx_b]))
                    dih_bef = 0.0
                    edge_bef = []
                    for ta, tb in inc_edges:
                        if area2d[ta] < 0.025 or area2d[tb] < 0.025:
                            continue
                        ang = math.degrees(math.acos(min(1.0, max(-1.0, float(np.dot(nrm_u[ta], nrm_u[tb]))))))
                        edge_bef.append((ta, tb, ang))
                        if ang > dih_bef:
                            dih_bef = ang
                    if dih_bef <= 10.5:
                        continue
                    for frac in (1.0, 0.5):
                        dz_req = frac * (z_anch - z_mov)
                        worst_aft = 0.0
                        worsened = False
                        aft_n = {}
                        for lj in inc:
                            bef_j = math.degrees(math.acos(min(1.0, max(-1.0, float(nrm_u[lj, 2])))))
                            t3 = tv_u[lj].copy()
                            qj = q_tri[lj]
                            for vj in range(3):
                                if qj[vj] == q_mov:
                                    t3[vj, 2] += dz_req
                            cr_j = np.cross(t3[1] - t3[0], t3[2] - t3[0])
                            ln_j = float(dnp.norm(cr_j))
                            if ln_j > 1e-12:
                                nj = cr_j / ln_j
                                aft_n[lj] = nj
                                aft_j = math.degrees(math.acos(min(1.0, max(-1.0, float(nj[2])))))
                                worst_aft = max(worst_aft, aft_j)
                                if aft_j > max(10.5, bef_j + 0.25):
                                    worsened = True
                                    break
                            else:
                                aft_n[lj] = nrm_u[lj]
                        if worsened:
                            continue
                        dih_aft = 0.0
                        for ta, tb, bef_e in edge_bef:
                            na = aft_n[ta] if ta in inc_set else nrm_u[ta]
                            nb = aft_n[tb] if tb in inc_set else nrm_u[tb]
                            ang = math.degrees(math.acos(min(1.0, max(-1.0, float(np.dot(na, nb))))))
                            if ang > max(10.5, bef_e + 0.25):
                                worsened = True
                                break
                            if ang > dih_aft:
                                dih_aft = ang
                        if worsened or dih_aft >= dih_bef - 1.0:
                            continue
                        score = (round(max(0.0, dih_aft - 10.5), 3), round(dih_aft, 3), round(worst_aft, 3))
                        if best_move is None or score < best_move[0]:
                            best_move = (score, q_mov, dz_req,
                                         float(cur_p[v_mov, 0]), float(cur_p[v_mov, 1]), z_mov)
                if best_move is not None:
                    _, q_mov, dz_req, xm, ym, z_mov = best_move
                    prev = shifts.get(q_mov)
                    if prev is None or abs(dz_req) > abs(prev[0]):
                        shifts[q_mov] = (dz_req, xm, ym, z_mov)
                    break  # Apply one settled dihedral move per pass to avoid opposing overshoot.
        if not shifts:
            break
        if pp_out is None:
            pp_out = cur_p.copy()
        xy_p = pp_out[:, :2]
        z_p = pp_out[:, 2]
        for q_mov, (dz_req, xm, ym, z_mov) in shifts.items():
            # Move exact welded vertex and any concrete sidewall/soffit column directly beneath it (<= 2.5 m)
            same_col = (
                (np.abs(xy_p[:, 0] - xm) <= 0.002)
                & (np.abs(xy_p[:, 1] - ym) <= 0.002)
                & (z_p <= z_mov + 0.003)
                & (z_p >= z_mov - 2.50)
            )
            if same_col.any():
                pp_out[same_col, 2] += dz_req
    return pp_out if pp_out is not None else pp


def _fair_deck_top_dihedral_dimples(pp, tt, mm, top_mi, max_dz=0.12, max_passes=4):
    """Smooth localized <= 0.12 m vertical dimples causing > 10.5 deg welded DECK_TOP dihedral creases
    under strict per-triangle and per-edge monotone guards (never worsens any tilt or dihedral)."""
    if not len(pp) or not len(tt):
        return pp
    is_top = (mm == top_mi)
    if not is_top.any():
        return pp
    top_idx = np.flatnonzero(is_top)
    cos_105 = math.cos(math.radians(10.5))
    cos_14 = math.cos(math.radians(14.0))
    cos_20 = math.cos(math.radians(20.0))
    pp_out = None
    dz_steps = (
        0.004, -0.004, 0.006, -0.006, 0.008, -0.008,
        0.010, -0.010, 0.012, -0.012, 0.016, -0.016,
        0.02, -0.02, 0.04, -0.04, 0.06, -0.06,
        0.08, -0.08, 0.10, -0.10, 0.12, -0.12,
    )
    for _pass in range(max_passes):
        cur_p = pp_out if pp_out is not None else pp
        tv = cur_p[tt[top_idx]]
        cr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        ln = dnp.norm(cr, axis=1)
        ar = 0.5 * ln
        nz = cr[:, 2] / np.maximum(ln, 1e-12)
        up = (nz > 0.5) & (ar >= 0.025) & np.isfinite(tv).all(axis=(1, 2))
        if not up.any():
            break
        u_idx = top_idx[up]
        tv_u = tv[up]
        nrm_u = cr[up] / np.maximum(ln[up][:, None], 1e-12)
        q_all = np.round(cur_p * 500.0).astype(np.int64)
        q_tri = []
        v_tris = {}
        v_sample = {}
        edge_tris = {}
        for li, ti in enumerate(u_idx.tolist()):
            q3 = []
            for j in range(3):
                vv = int(tt[ti, j])
                qk = (int(q_all[vv, 0]), int(q_all[vv, 1]), int(q_all[vv, 2]))
                q3.append(qk)
                v_tris.setdefault(qk, []).append(li)
                if qk not in v_sample:
                    v_sample[qk] = vv
            q_tri.append(q3)
            for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
                ek = (q3[a_i], q3[b_i]) if q3[a_i] < q3[b_i] else (q3[b_i], q3[a_i])
                edge_tris.setdefault(ek, []).append(li)
        bad_edges = []
        for ek, ts in edge_tris.items():
            if len(ts) == 2:
                ta, tb = ts
                if max(float(nrm_u[ta, 2]), float(nrm_u[tb, 2])) < cos_14:
                    continue
                if min(float(nrm_u[ta, 2]), float(nrm_u[tb, 2])) < cos_20:
                    continue
                dot_ab = float(np.dot(nrm_u[ta], nrm_u[tb]))
                if dot_ab < cos_105:
                    ang = math.degrees(math.acos(max(-1.0, min(1.0, dot_ab))))
                    bad_edges.append((ang, ek, ta, tb))
        if not bad_edges:
            break
        bad_edges.sort(reverse=True)
        moved = False
        for ang_t, ek, ta, tb in bad_edges:
            cand_q = list(dict.fromkeys(q_tri[ta] + q_tri[tb]))
            best = None
            for q_mov in cand_q:
                inc = v_tris.get(q_mov, ())
                if not inc:
                    continue
                inc_set = set(inc)
                edge_bef = []
                seen_e = set()
                for lj in inc:
                    qj = q_tri[lj]
                    for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
                        ek2 = (qj[a_i], qj[b_i]) if qj[a_i] < qj[b_i] else (qj[b_i], qj[a_i])
                        if ek2 in seen_e:
                            continue
                        seen_e.add(ek2)
                        ts2 = edge_tris.get(ek2, ())
                        if len(ts2) == 2:
                            ea, eb = ts2
                            ea_ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nrm_u[ea], nrm_u[eb]))))))
                            edge_bef.append((ea, eb, ea_ang, ek2 == ek))
                bef_tilts = {
                    lj: math.degrees(math.acos(max(-1.0, min(1.0, float(nrm_u[lj, 2])))))
                    for lj in inc
                }
                max_edge_bef = max((x[2] for x in edge_bef), default=0.0)
                for dz in dz_steps:
                    if abs(dz) > max_dz + 1e-9:
                        continue
                    aft_n = {}
                    bad = False
                    for lj in inc:
                        t3 = tv_u[lj].copy()
                        qj = q_tri[lj]
                        for vj in range(3):
                            if qj[vj] == q_mov:
                                t3[vj, 2] += dz
                        cr_j = np.cross(t3[1] - t3[0], t3[2] - t3[0])
                        ln_j = float(dnp.norm(cr_j))
                        if ln_j <= 1e-12:
                            bad = True
                            break
                        nj = cr_j / ln_j
                        if nj[2] <= 0.5:
                            bad = True
                            break
                        aft_j = math.degrees(math.acos(max(-1.0, min(1.0, float(nj[2])))))
                        if aft_j > max(10.2, bef_tilts[lj]):
                            bad = True
                            break
                        aft_n[lj] = nj
                    if bad:
                        continue
                    worst_e = 0.0
                    targ_e = ang_t
                    for ea, eb, bef_e, is_t in edge_bef:
                        na = aft_n[ea] if ea in inc_set else nrm_u[ea]
                        nb = aft_n[eb] if eb in inc_set else nrm_u[eb]
                        ang_e = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(na, nb))))))
                        if ang_e > max(10.2, bef_e):
                            bad = True
                            break
                        if ang_e > worst_e:
                            worst_e = ang_e
                        if is_t:
                            targ_e = ang_e
                    if bad:
                        continue
                    if targ_e <= ang_t - 1.5 and worst_e <= max_edge_bef - 0.5:
                        score = (0 if worst_e <= 10.2 else 1, round(worst_e, 3), round(abs(dz), 4))
                        if best is None or score < best[0]:
                            best = (score, q_mov, dz)
            if best is not None:
                _, q_mov, dz = best
                if pp_out is None:
                    pp_out = cur_p.copy()
                v_ref = v_sample[q_mov]
                xm, ym, zm = float(cur_p[v_ref, 0]), float(cur_p[v_ref, 1]), float(cur_p[v_ref, 2])
                same_col = (
                    (np.abs(pp_out[:, 0] - xm) <= 0.002)
                    & (np.abs(pp_out[:, 1] - ym) <= 0.002)
                    & (pp_out[:, 2] <= zm + 0.003)
                    & (pp_out[:, 2] >= zm - 2.50)
                )
                pp_out[same_col, 2] += dz
                moved = True
                break
        if not moved:
            break
    return pp_out if pp_out is not None else pp


def _smooth_trimmed_abut_notch(el, er):
    """Chamfer a single-row inward chop barb at a deck end (e.g. overlap trim) strictly inward onto the end chord."""
    el_o = np.asarray(el, np.float64)
    er_o = np.asarray(er, np.float64)
    k = len(el_o)
    if k < 4:
        return el_o, er_o
    w = dnp.hypot(*(el_o[:, :2] - er_o[:, :2]).T)
    el_out = er_out = None
    for e, e1, e2 in ((0, 1, 2), (k - 1, k - 2, k - 3)):
        if float(w[e1] - w[e]) < 0.80:
            continue
        for side_i in (0, 1):
            arr = (el_out if el_out is not None else el_o) if side_i == 0 else (er_out if er_out is not None else er_o)
            opp = (er_out if er_out is not None else er_o) if side_i == 0 else (el_out if el_out is not None else el_o)
            ch = arr[e, :2] - arr[e2, :2]
            ch_len = float(dnp.hypot(ch[0], ch[1]))
            if ch_len < 0.50:
                continue
            t = float(np.clip(np.dot(arr[e1, :2] - arr[e2, :2], ch) / (ch_len * ch_len), 0.15, 0.85))
            proj = arr[e2, :2] + t * ch
            dv = arr[e1, :2] - proj
            out_v = arr[e1, :2] - opp[e1, :2]
            out_n = float(dnp.hypot(out_v[0], out_v[1]))
            if out_n < 1e-6:
                continue
            barb_out = float(np.dot(dv, out_v)) / out_n
            if barb_out < 0.45:
                continue
            new_w = float(dnp.hypot(*(proj - opp[e1, :2])))
            if new_w < max(1.0, float(w[e]) - 0.15):
                continue
            if side_i == 0:
                if el_out is None:
                    el_out = el_o.copy()
                el_out[e1, :2] = proj
            else:
                if er_out is None:
                    er_out = er_o.copy()
                er_out[e1, :2] = proj
    return (el_out if el_out is not None else el_o), (er_out if er_out is not None else er_o)


def _smooth_skin_deck_abut_notches(rbc):
    """Apply _smooth_trimmed_abut_notch parity to base deck skin ribbons so rs_* asphalt and lane
    markings stay strictly inside deck()'s chamfered rg_* slab boundary."""
    out = []
    for r, c in rbc:
        if r[5] is not None and r[4] == "base" and not c.get("tunnel") and not c.get("surface_ref") and len(r[0]) >= 4:
            nl, nr = _smooth_trimmed_abut_notch(r[0], r[1])
            if nl is not r[0] or nr is not r[1]:
                out.append(((nl, nr, r[2], r[3], r[4], r[5]), c))
                continue
        out.append((r, c))
    return out


def _haunch_slab_depth(left, right, z, slab, under_lines, min_headroom=6.55, min_slab=0.65, max_slope=0.12):
    """Compute per-knot concrete slab depth (k,), smoothly haunching thick deck slabs over tight
    underpass roads while keeping slab thickness >= min_slab (0.65 m)."""
    k = len(z)
    s0 = float(slab)
    s_min = float(min_slab)
    s_arr = np.full(k, s0, np.float64)
    if k < 2 or s0 <= s_min + 0.05 or not under_lines:
        return s_arr
    l_xy = np.asarray(left, np.float64)[:, :2]
    r_xy = np.asarray(right, np.float64)[:, :2]
    d_mid = 0.5 * (l_xy + r_xy)
    z_a = np.asarray(z, np.float64)
    half_k = 0.5 * dnp.hypot(*(l_xy - r_xy).T)
    all_xy = np.vstack([l_xy, r_xy])
    d_lo, d_hi = all_xy.min(0), all_xy.max(0)
    touched = False
    for umid, uhw, uz, ulo, uhi in under_lines:
        pad_box = float(uhw) + 2.5
        if d_hi[0] + pad_box < ulo[0] or d_lo[0] - pad_box > uhi[0] or d_hi[1] + pad_box < ulo[1] or d_lo[1] - pad_box > uhi[1]:
            continue
        dd_m, zz_m = _seg_nearest_z(d_mid, umid, uz)
        dd_l, zz_l = _seg_nearest_z(l_xy, umid, uz)
        dd_r, zz_r = _seg_nearest_z(r_xy, umid, uz)
        use_l = dd_l < dd_m
        dd_u = np.where(use_l, dd_l, dd_m)
        zz_u = np.where(use_l, zz_l, zz_m)
        use_r = dd_r < dd_u
        dd_u = np.where(use_r, dd_r, dd_u)
        zz_u = np.where(use_r, zz_r, zz_u)
        over_u = (dd_m <= half_k + float(uhw) + 1.5) | (dd_u <= pad_box)
        clr_top = z_a - zz_u
        tight = over_u & ((clr_top - s_min) >= 5.60) & ((clr_top - s0) < min_headroom)
        if tight.any():
            s_need = np.clip(clr_top[tight] - min_headroom, s_min, s0)
            s_arr[tight] = np.minimum(s_arr[tight], s_need)
            touched = True
    if not touched:
        return s_arr
    ds = dnp.hypot(*np.diff(d_mid, axis=0).T)
    for i in range(1, k):
        cap = s_arr[i - 1] + max_slope * float(ds[i - 1])
        if s_arr[i] > cap:
            s_arr[i] = cap
    for i in range(k - 2, -1, -1):
        cap = s_arr[i + 1] + max_slope * float(ds[i])
        if s_arr[i] > cap:
            s_arr[i] = cap
    return s_arr


def _haunch_girder_depth(left, right, z, slab, gird, under_lines, min_headroom=6.10, min_gird=0.22, max_slope=0.12):
    """Compute per-knot girder depth (k,), haunching girders smoothly over tight-clearance underpass roads where the
    deck slab clears >= 5.10 m but full girder depth would dip below min_headroom."""
    k = len(z)
    g0 = float(gird)
    g_arr = np.full(k, g0, np.float64)
    min_g_tight = min(float(min_gird), 0.14)
    min_g_flush = min(min_g_tight, 0.08)
    if k < 2 or g0 <= min_g_flush + 1e-4 or not under_lines:
        return g_arr
    l_xy = np.asarray(left, np.float64)[:, :2]
    r_xy = np.asarray(right, np.float64)[:, :2]
    d_mid = 0.5 * (l_xy + r_xy)
    z_a = np.asarray(z, np.float64)
    slab_a = np.asarray(slab, np.float64)
    half_k = 0.5 * dnp.hypot(*(l_xy - r_xy).T)
    all_xy = np.vstack([l_xy, r_xy])
    d_lo, d_hi = all_xy.min(0), all_xy.max(0)
    touched = False
    for umid, uhw, uz, ulo, uhi in under_lines:
        pad_box = float(uhw) + 2.5
        if d_hi[0] + pad_box < ulo[0] or d_lo[0] - pad_box > uhi[0] or d_hi[1] + pad_box < ulo[1] or d_lo[1] - pad_box > uhi[1]:
            continue
        dd_m, zz_m = _seg_nearest_z(d_mid, umid, uz)
        dd_l, zz_l = _seg_nearest_z(l_xy, umid, uz)
        dd_r, zz_r = _seg_nearest_z(r_xy, umid, uz)
        use_l = dd_l < dd_m
        dd_u = np.where(use_l, dd_l, dd_m)
        zz_u = np.where(use_l, zz_l, zz_m)
        use_r = dd_r < dd_u
        dd_u = np.where(use_r, dd_r, dd_u)
        zz_u = np.where(use_r, zz_r, zz_u)
        over_u = (dd_m <= half_k + float(uhw) + 1.5) | (dd_u <= pad_box)
        slab_clr = (z_a - slab_a) - zz_u
        tight = over_u & (slab_clr >= 5.10) & ((slab_clr - g0) < min_headroom)
        if tight.any():
            min_g_arr = np.where(slab_clr[tight] >= 6.08, min_g_flush,
                                 np.where(slab_clr[tight] >= 6.05, min_g_tight, float(min_gird)))
            g_need = np.clip(slab_clr[tight] - min_headroom, min_g_arr, g0)
            g_arr[tight] = np.minimum(g_arr[tight], g_need)
            touched = True
        mid_haunch_g = max(0.36, g0 - 0.30)
        if g0 > mid_haunch_g + 1e-4 and float(uhw) >= 1.5:
            # Wide cross-sloped underpasses can rise > 1 m above centerline on the uphill edge;
            # apply a gentle structural mid-crossing haunch while keeping >= 0.36 m girder depth.
            sloped = over_u & (slab_clr >= 5.10) & ((slab_clr - g0) >= min_headroom) & ((slab_clr - g0) < 7.50)
            if sloped.any():
                g_arr[sloped] = np.minimum(g_arr[sloped], mid_haunch_g)
                touched = True
    if not touched:
        return g_arr
    ds = dnp.hypot(*np.diff(d_mid, axis=0).T)
    for i in range(1, k):
        cap = g_arr[i - 1] + max_slope * float(ds[i - 1])
        if g_arr[i] > cap:
            g_arr[i] = cap
    for i in range(k - 2, -1, -1):
        cap = g_arr[i + 1] + max_slope * float(ds[i])
        if g_arr[i] > cap:
            g_arr[i] = cap
    return g_arr


def _de_loop_parapet_run(run):
    """Excise local cuspidal swallowtail self-intersection loops from a parapet edge polyline."""
    edge = np.asarray(run.get("edge", ()), np.float64)
    if edge.ndim != 2 or len(edge) < 4:
        return run
    z = np.asarray(run["z"], np.float64).copy()
    out_v = np.asarray(run["out"], np.float64).copy()
    inner = np.asarray(run["inner"], np.float64).copy() if "inner" in run else None
    mid = np.asarray(run["mid"], np.float64).copy() if "mid" in run else None
    v_arr = np.asarray(run["v"], np.float64).copy() if "v" in run else None
    edge = edge[:, :2].copy()
    changed = False
    for _it in range(12):
        n = len(edge)
        if n < 4:
            break
        seg = edge[1:] - edge[:-1]
        slen = dnp.hypot(seg[:, 0], seg[:, 1])
        sdir = seg / np.maximum(slen, 1e-9)[:, None]
        found = None
        for i in range(n - 3):
            if slen[i] < 1e-6:
                continue
            a0, ab = edge[i], seg[i]
            j_hi = min(n - 1, i + 29)
            for j in range(i + 2, j_hi):
                if slen[j] < 1e-6:
                    continue
                # Require a genuine reversal inside the loop (cuspidal fold, never a smooth helical curve).
                loop_dirs = sdir[i:j + 1]
                dots_in = loop_dirs @ sdir[i]
                dots_out = loop_dirs @ sdir[j]
                if float(np.minimum(dots_in.min(), dots_out.min())) > -0.20:
                    continue
                c0, cd = edge[j], seg[j]
                # 2D segment intersection / near-kissing check
                den = float(ab[0] * cd[1] - ab[1] * cd[0])
                hit = False
                ta = tb = 0.5
                if abs(den) > 1e-10:
                    ac = c0 - a0
                    ta_c = float(ac[0] * cd[1] - ac[1] * cd[0]) / den
                    tb_c = float(ac[0] * ab[1] - ac[1] * ab[0]) / den
                    if -1e-4 <= ta_c <= 1.0 + 1e-4 and -1e-4 <= tb_c <= 1.0 + 1e-4:
                        ta = float(np.clip(ta_c, 0.0, 1.0))
                        tb = float(np.clip(tb_c, 0.0, 1.0))
                        hit = True
                if not hit and float(np.minimum(dots_in.min(), dots_out.min())) < -0.50:
                    # Near-kissing cuspidal hairpin (< 0.14 m XY clearance)
                    best_d = 1e9
                    for cand_ta in (0.0, 0.5, 1.0):
                        pa = a0 + cand_ta * ab
                        tb_p = float(np.clip(np.dot(pa - c0, cd) / max(float(cd[0] * cd[0] + cd[1] * cd[1]), 1e-12), 0.0, 1.0))
                        pb = c0 + tb_p * cd
                        d_p = float(dnp.hypot(pa[0] - pb[0], pa[1] - pb[1]))
                        if d_p < best_d:
                            best_d, ta, tb = d_p, cand_ta, tb_p
                    for cand_tb in (0.0, 0.5, 1.0):
                        pb = c0 + cand_tb * cd
                        ta_p = float(np.clip(np.dot(pb - a0, ab) / max(float(ab[0] * ab[0] + ab[1] * ab[1]), 1e-12), 0.0, 1.0))
                        pa = a0 + ta_p * ab
                        d_p = float(dnp.hypot(pa[0] - pb[0], pa[1] - pb[1]))
                        if d_p < best_d:
                            best_d, ta, tb = d_p, ta_p, cand_tb
                    if best_d <= 0.14:
                        hit = True
                if not hit:
                    continue
                za = float(z[i] + ta * (z[i + 1] - z[i]))
                zb = float(z[j] + tb * (z[j + 1] - z[j]))
                if abs(za - zb) > 1.40:
                    continue
                found = (i, j, ta, tb, za, zb)
                break
            if found is not None:
                break
        if found is None:
            break
        i, j, ta, tb, za, zb = found
        pa = edge[i] + ta * (edge[i + 1] - edge[i])
        pb = edge[j] + tb * (edge[j + 1] - edge[j])
        px = 0.5 * (pa + pb)
        zx = 0.5 * (za + zb)
        oa = out_v[i] + ta * (out_v[i + 1] - out_v[i])
        ob = out_v[j] + tb * (out_v[j + 1] - out_v[j])
        ox = oa + ob
        on = float(dnp.hypot(ox[0], ox[1]))
        if on > 1e-6:
            ox = ox / on
        else:
            on_a = float(dnp.hypot(oa[0], oa[1]))
            ox = (oa / on_a) if on_a > 1e-6 else out_v[i]
        edge = np.vstack([edge[:i + 1], px[None, :], edge[j + 1:]])
        z = np.concatenate([z[:i + 1], [zx], z[j + 1:]])
        out_v = np.vstack([out_v[:i + 1], ox[None, :], out_v[j + 1:]])
        if inner is not None:
            ia = inner[i] + ta * (inner[i + 1] - inner[i])
            ib = inner[j] + tb * (inner[j + 1] - inner[j])
            inner = np.vstack([inner[:i + 1], (0.5 * (ia + ib))[None, :], inner[j + 1:]])
        if mid is not None:
            ma = mid[i] + ta * (mid[i + 1] - mid[i])
            mb = mid[j] + tb * (mid[j + 1] - mid[j])
            mid = np.vstack([mid[:i + 1], (0.5 * (ma + mb))[None, :], mid[j + 1:]])
        if v_arr is not None:
            va = float(v_arr[i] + ta * (v_arr[i + 1] - v_arr[i]))
            vb = float(v_arr[j] + tb * (v_arr[j + 1] - v_arr[j]))
            v_arr = np.concatenate([v_arr[:i + 1], [0.5 * (va + vb)], v_arr[j + 1:]])
        changed = True
    if not changed:
        return run
    # Drop duplicate zero-length vertices left at the excision junction.
    if len(edge) >= 3:
        keep = np.ones(len(edge), dtype=bool)
        for k_i in range(1, len(edge) - 1):
            if float(dnp.hypot(*(edge[k_i] - edge[k_i - 1]))) < 1e-3:
                keep[k_i] = False
        if not keep.all() and int(keep.sum()) >= 2:
            edge = edge[keep]
            z = z[keep]
            out_v = out_v[keep]
            if inner is not None:
                inner = inner[keep]
            if mid is not None:
                mid = mid[keep]
            if v_arr is not None:
                v_arr = v_arr[keep]
    out_run = dict(run)
    out_run["edge"] = edge
    out_run["z"] = z
    out_run["out"] = out_v
    if inner is not None:
        out_run["inner"] = inner
        out_run["line"] = 0.5 * (edge + inner)
    if mid is not None:
        out_run["mid"] = mid
    if v_arr is not None:
        out_run["v"] = v_arr
    return out_run


def deck(chunks, origin, piers=(), context=(), beams=(), ground=(), parapets=None, parapet_h=PARAPET_H,
         low_parapet_decks=(), pads=()):
    """The bridge decks of a tile as one colliding mesh: per "deck" chunk a slab of opaque concrete
    (DECK_SIDE) whose top is at the chunk's fixed heights (the road surface, drawn DECK_SKIN above it
    by build()), with sides and underside DECK_DEPTH below; the piers, and the truss beams (p, q, width, height:
    bridgetypes.truss_members) in painted steel (TRUSS_STEEL). (positions, tris, uvs, materials, tri
    material index) or None. ground: the tile's ground carriageways (roads.build_tile cover_out) for the parapet
    test, drawn or not (with the roads painted into the ground the chunks have none). Pure."""
    raw_edges = [c for c in _shown(chunks) + _shown(context) if layer_of(c) == "edge"]
    chunks, context = _slab_chunks(_shown(chunks)), _slab_chunks(_shown(context))
    junctions = _junction_surfaces(chunks, context, ground=ground)
    chunks, context = _smooth_steep_kinked_deck_chunks(chunks, context, junction_fids=junctions, ground=ground)
    dch = [c for c in chunks if c.get("deck")]
    cr_all = [(r, c) for r, c in ribbon_pairs(list(context)) if r[5] is not None]
    rb_in = _weld_collinear_deck_ribbons([(r, c) for r, c in ribbon_pairs(dch) if r[5] is not None], junctions)
    rb = trim_overlaps(rb_in, cr_all, junctions, coplanar=_coplanar_decks(), min_dz=TRIM_DZ[0])
    rb, _ = _trim_upper_deck_over_lower_decks(rb, cr_all)
    rb, _ = _trim_parallel_deck_over_ground(rb, ground)
    rb = _weld_collinear_deck_ribbons(rb, junctions)
    faces = [c for c in chunks if "deck_z" in c and not c.get("rs_mark")]
    if not rb and not piers and not beams and not pads and not faces:
        return None
    low_parapet_decks = set(low_parapet_decks or ())
    if parapets is None:
        parapets = parapet_runs(chunks, context, _rb=rb, ground=ground, pads=pads, extra_edges=raw_edges)
    else:
        parapets = _trim_nose_parapet_runs(parapets, rb, cr_all, chunks, context, ground, extra_edges=raw_edges)
    parapets = [_de_loop_parapet_run(p) for p in parapets]
    parapets_by_deck = {}
    for parapet in parapets:
        parapets_by_deck.setdefault(parapet["deck"], []).append(parapet)
    pad_fields = []
    pad_walls = []
    pad_cover = _pad_wall_cover_strips(rb, cr_all, chunks, context, ground) if len(pads) else ()
    parapet_specs = []
    for n_dk, (_r_dk, c_dk) in enumerate(rb):
        af_dk = junctions.get(c_dk.get("fid"))
        for p_idx, parapet in enumerate(parapets_by_deck.get(n_dk, ())):
            h0 = parapet_heights(parapet["mid"], parapet["ends"])
            h0 = np.minimum(h0, BRIDGE_CURB_H if BRIDGE_RAILS and n_dk in low_parapet_decks and not parapet.get("nose")
                            else parapet_h)
            pz0 = af_dk.at(parapet["edge"]) if af_dk is not None else parapet["z"]
            parapet_specs.append((("deck", n_dk, p_idx), parapet["edge"], pz0, h0))
    for r_idx, run in enumerate(parapets):
        if run["deck"] < 0:
            h0 = np.minimum(parapet_heights(run["mid"], run["ends"]),
                            BRIDGE_CURB_H if BRIDGE_RAILS and run["deck"] in low_parapet_decks else parapet_h)
            parapet_specs.append((("face", r_idx), run["edge"], run["z"], h0))
    for pad_idx, pad in enumerate(pads):
        ring, centre = pad[0], pad[1]
        joints = np.asarray(pad[3], np.float64) if len(pad) > 3 else np.asarray([centre], np.float64)
        incident = [(r, c) for r, c in rb if c.get("fid") in junctions and any(
            dnp.norm(np.asarray(c["jn"])[at, :2] - q[:2]) <= JUNCTION_JOIN_M and
            abs(c["jn"][at][2] - q[2]) <= JUNCTION_JOIN_Z_M for at in (0, -1) for q in joints)]
        field = _PadSurface(ring, centre, incident, junctions) if incident else None
        cl = {id(junctions[c["fid"]]) for _r, c in incident}
        if not cl:
            cl_dch = [
                junctions[c["fid"]] for c in dch
                if c.get("fid") in junctions and getattr(junctions[c["fid"]], "cluster", False)
                and any(
                    dnp.norm(np.asarray(c["jn"])[at, :2] - q[:2]) <= JUNCTION_JOIN_M
                    and abs(c["jn"][at][2] - q[2]) <= JUNCTION_JOIN_Z_M
                    for at in (0, -1) for q in joints
                )
            ]
            if cl_dch and len({id(jf) for jf in cl_dch}) == 1:
                field = cl_dch[0]
        elif len(cl) == 1 and getattr(junctions[incident[0][1]["fid"]], "cluster", False):
            field = junctions[incident[0][1]["fid"]]
        pad_fields.append(field)
        opened_w = _open_pad_walls(pad[2] if len(pad) > 2 else (), pad_cover, field=field)
        pad_walls.append(opened_w)
        for pw_idx, (_pts_w, _out_w, edge_w, pz_w, ends_w) in enumerate(opened_w):
            h_w = parapet_heights(edge_w, ends_w)
            parapet_specs.append((("pad", pad_idx, pw_idx), edge_w, pz_w, h_w))
    reconciled_h = _reconcile_parapet_heights(parapet_specs)
    mats, P, UV, T, M = [], [], [], [], []
    nv = 0
    active_field = None

    def quads(a, b, ua, ub, va, vb, mi, up, cols=None):
        """A strip (or shared-vertex strip grid) between point rows a and b (k, 3); `up`: face normal hint."""
        nonlocal nv
        if cols is None and active_field is not None and mi != top and np.array_equal(a[:, :2], b[:, :2]):
            # A straight top edge between old profile samples can stick through the new top's triangles.
            # Cut vertical sides at every grid boundary and preserve their thickness below the common surface.
            xy, j, f = active_field.edge(a[:, :2] + origin[:2])
            old = active_field.at(a[:, :2] + origin[:2])
            delta = active_field.at(xy) - (old[j] + f * (old[j + 1] - old[j]))
            a = a[j] + f[:, None] * (a[j + 1] - a[j]); a[:, 2] += delta
            b = b[j] + f[:, None] * (b[j + 1] - b[j]); b[:, 2] += delta
            va = va[j] + f * (va[j + 1] - va[j])
            vb = vb[j] + f * (vb[j + 1] - vb[j])
            if np.ndim(up) == 2:
                up = up[j] + f[:, None] * (up[j + 1] - up[j])
        cols_p = [a, b] if cols is None else cols
        k = len(cols_p[0])
        n_s = len(cols_p) - 1
        P.append(np.concatenate(cols_p))
        u_col = np.concatenate([np.full(k, ua + (j_s / n_s) * (ub - ua)) for j_s in range(n_s + 1)])
        v_col = np.concatenate([va + (j_s / n_s) * (vb - va) for j_s in range(n_s + 1)])
        UV.append(np.column_stack((u_col, v_col)))
        i = np.arange(k - 1)
        tris_s = []
        for j_s in range(n_s):
            A = nv + j_s * k + i
            B = A + k
            tris_s.append(np.stack([A, B, B + 1], 1))
            tris_s.append(np.stack([A, B + 1, A + 1], 1))
        tri = np.concatenate(tris_s)
        pts = np.concatenate(P)
        nrm = np.cross(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]])
        want = np.broadcast_to(np.tile(up[:-1], (2 * n_s, 1)) if np.ndim(up) == 2 else up, nrm.shape)
        flip = (nrm * want).sum(1) < 0
        if (not shells.ON) and mi == top and active_field is None and np.ndim(up) == 1 and float(up[2]) > 0.9:
            n_pos = int((~flip).sum())
            n_neg = int(flip.sum())
            if n_pos > 0 and n_neg > 0 and n_pos != n_neg:
                if n_neg > n_pos:
                    tri = tri[flip][:, ::-1]
                else:
                    tri = tri[~flip]
                T.append(tri)
                M.append(np.full(len(tri), mi))
                nv += len(P[-1])
                return
        tri[flip] = tri[flip][:, ::-1]
        if active_field is not None and mi == top:
            pp, uu, tt, _src = active_field.top(P[-1] + origin, UV[-1], tri - nv)
            uu = pp[:, :2] / DECK_TOP_TILE_M
            P[-1], UV[-1], tri = pp - origin, uu, tt + nv
        T.append(tri)
        M.append(np.full(len(tri), mi))
        nv += len(P[-1])

    if DECK_SIDE not in mats:
        mats.append(DECK_SIDE)
    side = mats.index(DECK_SIDE)                # opaque concrete; the asphalt is the road mesh's
    if DECK_TOP not in mats:
        mats.append(DECK_TOP)
    top = mats.index(DECK_TOP)
    tun_side = None
    if any(c.get("tunnel") for _r, c in rb):
        if TUNNEL_INNER not in mats:
            mats.append(TUNNEL_INNER)
        tun_side = mats.index(TUNNEL_INNER)
    cr = [r for r in ribbons(list(context)) if r[5] is not None]
    cov_ctx = [(r, c) for r, c in zip(cr, context)] + _ground_carriageways(list(chunks) + list(ground))
    covered = _parapet_cover([(r, c) for r, c in rb], cov_ctx)
    stepped_medians = []
    hard_stepped = []
    medians = _median_gaps([(r, c) for r, c in rb],
                           [(r, c) for r, c in zip(ribbons(list(context)), context)
                            if r[5] is not None and not c.get("tunnel")],
                           skip={n for n, (_r, c) in enumerate(rb) if c.get("rch") or c.get("tunnel")},
                           stepped_out=stepped_medians,
                           hard_stepped_out=hard_stepped)
    gr_corrs = _ground_corridors(ground)
    seal_corrs = _ground_corridors(list(chunks) + list(context) + list(ground))
    under_lines = []
    for (ul, ur, _uv, _um, _uly, uz), _uc in _pier_clearance_ribbons(list(chunks) + list(ground)):
        umid = (ul + ur) * 0.5
        if len(umid) >= 2:
            uhw = float(np.max(dnp.hypot(*(ul - ur).T))) * 0.5
            under_lines.append((umid, uhw, np.asarray(uz, np.float64), umid[:, :2].min(0), umid[:, :2].max(0)))
    haunch_lines = list(under_lines)
    for (ul, ur, _uv, _um, _uly, uz), _uc in _pier_clearance_ribbons(list(context)):
        umid = (ul + ur) * 0.5
        if len(umid) >= 2:
            uhw = float(np.max(dnp.hypot(*(ul - ur).T))) * 0.5
            haunch_lines.append((umid, uhw, np.asarray(uz, np.float64), umid[:, :2].min(0), umid[:, :2].max(0)))
    ctx_rb = [(r, c) for r, c in zip(ribbons(list(context)), context) if r[5] is not None]
    for (ul, ur, _uv, _um, uly, uz), uc in list(rb) + ctx_rb:
        if uly != "base" or uz is None or uc.get("surface_ref") or len(ul) < 2:
            continue
        umid = (ul + ur) * 0.5
        uhw = float(np.max(dnp.hypot(*(ul - ur).T))) * 0.5
        haunch_lines.append((umid, uhw, np.asarray(uz, np.float64), umid[:, :2].min(0), umid[:, :2].max(0)))
    tops = {}               # slab depth -> the indices of its pieces' tops in P (_slabs_from_tops)
    for n, (r, c) in enumerate(rb):
        left, right, v, m, layer, z = r
        active_field = junctions.get(c.get('fid'))
        k = len(z)
        lat = left - right
        u = lat / np.maximum(dnp.hypot(lat[:, 0], lat[:, 1]), 1e-9)[:, None]     # unit left
        wide = 0.0 if c.get("tunnel") else PARAPET_W
        sl, sr = _sheet_reach(c, left, right)
        rl, rr, cl, cr_, _nl, _nr = _slab_reach(c, v, medians[n], sl, sr, wide, left, right)
        rl, rr, cl, cr_ = _cop_reach(c, rl, rr, cl, cr_)
        covered[n] = (covered[n][0] | cl, covered[n][1] | cr_)
        if active_field is None and stepped_medians and stepped_medians[n] is not None:
            rl, rr, sl, sr = _apply_stepped_median_reach(
                c, left, right, u, z, rl, rr, sl, sr, wide, stepped_medians[n],
                hard_stepped[n] if hard_stepped else None, gr_corrs,
            )
        if not c.get("tunnel") and c.get("abut"):
            other_pts = [
                np.concatenate([ol[:, :2], or_[:, :2]], axis=0)
                for m_idx, ((ol, or_, *_), _oc) in enumerate(rb)
                if m_idx != n and not _oc.get("tunnel")
            ]
            other_deck_pts = np.concatenate(other_pts, axis=0) if other_pts else None
            rl, rr = _taper_unparapeted_abut_reach(
                rl, rr, sl, sr, cl, cr_, left, right, u, c.get("abut"), parapets_by_deck.get(n, ()),
                other_deck_pts=other_deck_pts,
            )
        # the slab's edges, past the road's (to the middle of a median beside another deck; to a point at a gore nose),
        # changing no faster than REACH_SLOPE along it; over an exit's union (P2b) to its outer edge
        el = left + u * _sheet_max(rl, sl)[:, None]
        er = right - u * _sheet_max(rr, sr)[:, None]
        if seal_corrs and not c.get("tunnel"):
            p_runs = parapets_by_deck.get(n, ())
            mid_d = 0.5 * (left + right)
            pl_parts, pr_parts = [], []
            for pr in p_runs:
                pe = np.asarray(pr.get("edge", ()), np.float64)
                if len(pe):
                    pe2 = pe[:, :2]
                    d_to_l = dnp.hypot(pe2[:, None, 0] - el[None, :, 0], pe2[:, None, 1] - el[None, :, 1]).min()
                    d_to_r = dnp.hypot(pe2[:, None, 0] - er[None, :, 0], pe2[:, None, 1] - er[None, :, 1]).min()
                    (pl_parts if d_to_l <= d_to_r else pr_parts).append(pe2)
            par_clr = _gore_seal_parapet_clearance(c, mid_d)
            if pl_parts:
                pl_xy = np.concatenate(pl_parts, axis=0)
                d_pl = dnp.hypot(el[:, None, 0] - pl_xy[None, :, 0], el[:, None, 1] - pl_xy[None, :, 1]).min(1)
                allow_gl = (d_pl > par_clr) & ~_nl
            else:
                allow_gl = ~_nl
            if pr_parts:
                pr_xy = np.concatenate(pr_parts, axis=0)
                d_pr = dnp.hypot(er[:, None, 0] - pr_xy[None, :, 0], er[:, None, 1] - pr_xy[None, :, 1]).min(1)
                allow_gr = (d_pr > par_clr) & ~_nr
            else:
                allow_gr = ~_nr
            el, er = _seal_deck_gore_to_ground(left, right, el, er, z, seal_corrs,
                                               allow_l=allow_gl, allow_r=allow_gr)
        if gr_corrs and not c.get("tunnel"):
            el, er = _clamp_deck_reach_over_ground(left, right, el, er, z, gr_corrs, dd=c.get("dd"))
        if not c.get("tunnel"):
            el, er = _clamp_deck_reach_over_lower_decks(left, right, el, er, z, list(rb) + list(cr_all),
                                                         dd=c.get("dd"), self_fid=c.get("fid"))
            el, er = _smooth_trimmed_abut_notch(el, er)
        zl = active_field.at(el) if active_field is not None else z
        zr = active_field.at(er) if active_field is not None else z
        bk = _bank_rows(c, k) if active_field is None else None
        if bk is not None:                      # (roadshape: a banked shaped deck, tilted across)
            zl, zr = tilted(left, right, z, bk, el), tilted(left, right, z, bk, er)
        zl_rel = zr_rel = False
        if active_field is None and not c.get("tunnel"):
            if _cdae_inv.is_enabled():
                zl, zr, _skew_rel = _cdae_inv.relax_skewed_deck_edges(el, er, zl, zr, max_deg=10.0)
                zl_rel = zr_rel = _skew_rel
            else:
                zl, zl_rel = _relax_pinched_edge_z(el, zl, other_xy=er)
                zr, zr_rel = _relax_pinched_edge_z(er, zr, other_xy=el)
            zl, zr, cr_rel = _relax_deck_crest_dihedral(
                el, er, zl, zr, max_cross_slope=(None if bk is not None else 0.03)
            )
            zl_rel = zl_rel or cr_rel
            zr_rel = zr_rel or cr_rel
        elif active_field is not None and not c.get("tunnel"):
            # Even with a junction field, clamp excessive cross-slope on sharply pinched narrow gore rows.
            w_af = dnp.hypot(*(el[:, :2] - er[:, :2]).T)
            w_med_af = float(np.median(w_af)) if len(w_af) else 0.0
            pinch_af = (w_med_af >= 3.0) & (w_af < 0.35 * w_med_af) & (np.abs(zl - zr) > 0.045 * np.maximum(w_af, 0.05))
            if pinch_af.any():
                zl = np.asarray(zl, np.float64).copy()
                zr = np.asarray(zr, np.float64).copy()
                mz_af = 0.5 * (zl[pinch_af] + zr[pinch_af])
                hc_af = 0.025 * w_af[pinch_af]
                sg_af = np.where(zl[pinch_af] >= zr[pinch_af], 1.0, -1.0)
                zl[pinch_af] = mz_af + sg_af * hc_af
                zr[pinch_af] = mz_af - sg_af * hc_af
        L = np.c_[el, zl] - origin
        R = np.c_[er, zr] - origin
        # (a chunk's "dd": its bridge's slab and girders, roads.deck_depth of its span, split 1.2 : 1.0 as the full deck)
        dd = float(c.get("dd") or (DECK_DEPTH + GIRDER_D))
        slab = DECK_DEPTH * dd / (DECK_DEPTH + GIRDER_D)
        gird = dd - slab
        slab_k = _haunch_slab_depth(left, right, z, slab, haunch_lines) if not c.get("tunnel") else np.full(k, slab, np.float64)
        slab_sh = float(slab_k.min()) if shells.ON else slab
        slab_top_g = np.full(k, slab_sh, np.float64) if shells.ON else slab_k
        Lb, Rb = L.copy(), R.copy()
        Lb[:, 2] -= slab_top_g
        Rb[:, 2] -= slab_top_g
        out_l = np.c_[u, np.zeros(k)]
        # (the top plain asphalt, under the road's own surface: where that does not cover it, between decks side by
        # side, a median, a gore, the slab showed as pale concrete wedges, US-101 over the Los Angeles River)
        w_med = float(np.median(dnp.hypot(*(el[:, :2] - er[:, :2]).T)))
        across = float(np.median(dnp.hypot(*(el - er).T))) / DECK_TOP_TILE_M
        if not c.get("surface_ref"):
            i0, nv0 = len(P), nv
            # Subdivide wide bridge decks into narrow transverse strips so skewed abutments
            # do not inflate triangle AABBs outside the physical deck footprint.
            n_w = max(1, int(math.ceil(w_med / 4.5)))
            if n_w > 1:
                cols_top = [L]
                for j_w in range(1, n_w):
                    ej = el + (j_w / n_w) * (er - el)
                    if active_field is not None:
                        zj = active_field.at(ej)
                    elif zl_rel or zr_rel:
                        t_w = j_w / n_w
                        zj = (1.0 - t_w) * zl + t_w * zr
                    elif bk is not None:
                        zj = tilted(left, right, z, bk, ej)
                    else:
                        zj = z
                    cols_top.append(np.c_[ej, zj] - origin)
                cols_top.append(R)
            else:
                cols_top = None
            is_tun = bool(c.get("tunnel"))
            slab_top = tun_side if is_tun else top
            slab_side = tun_side if is_tun else side
            quads(L, R, 0.0, across, v * DECK_TOP_V, v * DECK_TOP_V, slab_top,
                  np.array([0.0, 0.0, 1.0]), cols=cols_top)
            # the slab a closed solid from its top's own outline (the user, 2026-11-07: watertight): sides straight down
            # `slab` from every edge of the top as drawn (a junction field retriangulates the top: sides built from the
            # chunk's edge rows left 13 cm slivers between them, Pittsburgh <lat,lon>), the underside under them
            if shells.ON:
                tops.setdefault((round(slab_sh, 3), slab_side), []).append(i0)
            else:               # (BNE_WATERTIGHT off: the slab's sides and underside from the chunk's edge rows, as before)
                quads(L, Lb, 0.0, 0.1, v, v, slab_side, out_l)
                quads(R, Rb, 0.0, 0.1, v, v, slab_side, -out_l)
                cols_bot = [np.c_[c_top[:, :2], c_top[:, 2] - slab_k] for c_top in cols_top] if cols_top is not None else None
                quads(Lb, Rb, 0.0, 1.0, v, v, slab_side, np.array([0.0, 0.0, -1.0]), cols=cols_bot)
        if c.get("tunnel"):                     # a tunnel's floor: the slab alone
            continue
        # girders under the slab
        half = float(np.median(dnp.hypot(lat[:, 0], lat[:, 1]))) / 2
        gird_k = _haunch_girder_depth(left, right, z, slab_k, gird, haunch_lines)
        ng = max(2, int(round(2 * half / GIRDER_EVERY)))
        g_ends_0 = []
        for off in np.linspace(-(half - 0.6), half - 0.6, ng):
            mid = (left + right) / 2 + u * off
            gl, gr = mid + u * GIRDER_W / 2, mid - u * GIRDER_W / 2
            glz = active_field.at(gl) if active_field is not None else z
            grz = active_field.at(gr) if active_field is not None else z
            if bk is not None:
                glz, grz = tilted(left, right, z, bk, gl), tilted(left, right, z, bk, gr)
            GL, GR = np.c_[gl, glz - slab_top_g] - origin, np.c_[gr, grz - slab_top_g] - origin
            GLb, GRb = np.c_[gl, glz - slab_k - gird_k] - origin, np.c_[gr, grz - slab_k - gird_k] - origin
            g_ends_0.append((GR[0], GL[0]))
            if shells.ON:
                # Close the girder along its rows so the shell writer only caps its two short ends.
                quads(GL, GR, 0.0, 0.05, v, v, side, np.array([0.0, 0.0, 1.0]))
            quads(GL, GLb, 0.0, 0.1, v, v, side, out_l)
            quads(GR, GRb, 0.0, 0.1, v, v, side, -out_l)
            quads(GLb, GRb, 0.0, 0.05, v, v, side, np.array([0.0, 0.0, -1.0]))
        if g_ends_0 and under_lines and not c.get("surface_ref") and k >= 2:
            d_mid = (left + right) * 0.5
            z_gbot = z - slab_k - gird_k
            d_lo, d_hi = d_mid[:, :2].min(0), d_mid[:, :2].max(0)
            tie_girder = False
            for umid, uhw, uz, ulo, uhi in under_lines:
                pad_u = half + uhw + 1.0
                if d_hi[0] + pad_u < ulo[0] or d_lo[0] - pad_u > uhi[0] or d_hi[1] + pad_u < ulo[1] or d_lo[1] - pad_u > uhi[1]:
                    continue
                dd_u, zz_u = _seg_nearest_z(d_mid[:, :2], umid, uz)
                hit_u = (dd_u <= half + uhw + 0.5) & ((z_gbot - zz_u) >= 1.25) & ((z_gbot - zz_u) <= 4.30)
                if hit_u.any():
                    tie_girder = True
                    break
            if tie_girder:
                dia_pts = [Rb[0]]
                for gr0, gl0 in g_ends_0:
                    dia_pts.append(gr0)
                    dia_pts.append(gl0)
                dia_pts.append(Lb[0])
                dia_bot = np.asarray(dia_pts, np.float64)
                dia_top = dia_bot + [0.0, 0.0, max(0.05, float(slab_top_g[0]) - 0.02)]
                dia_v = np.linspace(0.0, 0.25, len(dia_top))
                away0 = ((left[0] + right[0]) - (left[1] + right[1])) * 0.5
                an0 = float(dnp.hypot(away0[0], away0[1]))
                up_dia = np.array([away0[0] / an0, away0[1] / an0, 0.0]) if an0 > 1e-6 else np.array([1.0, 0.0, 0.0])
                quads(dia_top, dia_bot, 0.0, 0.05, dia_v, dia_v, side, up_dia)
        # (roadshape, BNE_ROADSHAPE=decks: a shaped deck's buried ends, a skirt over its approach)
        for e in (0, -1):
            ov = c.get("ov0" if e == 0 else "ov1")
            if ov is not None and k >= 2:
                for a, b, ua, ub, va, vb, up in skirt(el, er, z, dd, e, np.asarray(ov, np.float64),
                                                       0.0 if bk is None else float(bk[e])):
                    quads(a - origin, b - origin, ua, ub, va, vb, side, up)
        # a parapet on each free edge (parapet_runs: not where another deck goes on beside it, a ramp leaving, a
        # carriageway); a low curb under the rail where mapped guard rails put stock rail modules on it (guardrails)
        for p_idx, parapet in enumerate(parapets_by_deck.get(n, ())):
            h = reconciled_h[("deck", n, p_idx)]
            pz = active_field.at(parapet['edge']) if active_field is not None else parapet['z']
            if active_field is None and (zl_rel or zr_rel):
                pe2 = np.asarray(parapet["edge"], np.float64)[:, :2]
                pz = np.asarray(pz, np.float64).copy()
                for e_xy, e_z, rel_flag in ((el[:, :2], zl, zl_rel), (er[:, :2], zr, zr_rel)):
                    if not rel_flag or len(e_xy) < 2:
                        continue
                    d_pe = dnp.hypot(pe2[:, None, 0] - e_xy[None, :, 0], pe2[:, None, 1] - e_xy[None, :, 1])
                    near_j = np.argmin(d_pe, axis=1)
                    hit_p = d_pe[np.arange(len(pe2)), near_j] <= 0.15
                    if hit_p.any():
                        pz[hit_p] = e_z[near_j[hit_p]]
            bp, bt_, buv = barrier_solid(parapet["edge"], -parapet["out"], pz, h, parapet["v"])
            P.append(bp - origin)
            UV.append(buv)
            T.append(bt_ + nv)
            M.append(np.full(len(bt_), side))
            nv += len(bp)
    for c in faces:
        pp = np.column_stack((c["xy"], c["deck_z"]))
        # (BNE_ROADSYS=surface, M5: the structure's whole depth, its floors' (the user 2026-11-24: the underside where the
        # clearance assumed it, "some bridges are thicker than others"); the girder kits will split it into slab and
        # girders. M4 drew the slab's share alone: the underside 1 m over the depth the floors kept)
        slab = float(c["deck_depth"]) if c.get("rs_face") else DECK_DEPTH * c["deck_depth"] / (DECK_DEPTH + GIRDER_D)
        tops.setdefault((round(slab, 3), side), []).append(len(P))
        P.append(pp - origin)
        UV.append(pp[:, :2] / DECK_TOP_TILE_M)
        T.append(c["T"] + nv)
        M.append(np.full(len(c["T"]), top))
        nv += len(pp)
    for r_idx, run in enumerate(parapets):
        if run["deck"] < 0:
            h = reconciled_h[("face", r_idx)]
            bp, bt, buv = barrier_solid(run["edge"], -run["out"], run["z"], h, run["v"])
            P.append(bp - origin)
            UV.append(buv)
            T.append(bt + nv)
            M.append(np.full(len(bt), side))
            nv += len(bp)
    if _cdae_inv.is_enabled() and tops:
        P, T, M = _cdae_inv.project_deck_tops_under_10deg(P, T, M, top, max_deg=10.0)
    if tops:                # (the tops of a deck's pieces closed together: their shared end rows weld, no wall between)
        P, T, UV, M = _slabs_from_tops(P, T, UV, M, tops, side)
        nv = sum(len(a) for a in P)
    gc_lines = _ground_carriageways(list(chunks) + list(context) + list(ground)) if (piers or len(beams)) else ()
    portal_ctx = list(rb) + list(cr_all) + gc_lines if piers else ()
    pier_chk_ctx = list(portal_ctx) + _pier_clearance_ribbons(list(chunks) + list(context) + list(ground)) if piers else ()
    if piers:
        import roads as _roads
        piers = _roads.pier_portals(piers, portal_ctx)
    pier_t_start = sum(len(t_a) for t_a in T)
    for p in _piers_clear(piers, rb, pier_chk_ctx):
        _pier(p, origin, P, T, UV, M, side)
        nv = sum(len(a) for a in P)
    pier_t_end = sum(len(t_a) for t_a in T)
    for pad_idx, pad in enumerate(pads):        # (junction pads on bridges: roads.deck_pads; their rim's railings)
        start_p, start_t, start_uv, start_m, start_nv = len(P), len(T), len(UV), len(M), nv
        ring, centre = pad[0], pad[1]
        field = pad_fields[pad_idx]
        _pad(ring, centre, origin, P, T, UV, M, top, side, field)
        nv = sum(len(a) for a in P)
        for pw_idx, (_pts, out, edge, pz, _ends_w) in enumerate(pad_walls[pad_idx]):
            h = reconciled_h[("pad", pad_idx, pw_idx)]
            bp, bt_, buv = barrier_solid(edge, -out, pz, h)
            P.append(bp - origin)
            UV.append(buv)
            T.append(bt_ + nv)
            M.append(np.full(len(bt_), side))
            nv += len(bp)
        pp, tt, uu, mm = _pad_without_ground(np.concatenate(P[start_p:]), np.concatenate(T[start_t:]) - start_nv,
                                             np.concatenate(UV[start_uv:]), np.concatenate(M[start_m:]),
                                             origin, ground, centre)
        P[start_p:], T[start_t:], UV[start_uv:], M[start_m:] = [pp], [tt + start_nv], [uu], [mm]
        nv = start_nv + len(pp)
    if len(beams):
        beam_ctx = list(cr_all) + list(gc_lines) + _pier_clearance_ribbons(list(chunks) + list(context) + list(ground))
        clear_beams = _filter_beams_clear_of_roadway(beams, origin, P, T, M, top, beam_ctx)
        clear_beams = _dedup_overlapping_beams(clear_beams, origin)
        for pt in sorted({b[4] if len(b) > 4 else "grey" for b in clear_beams}):
            mats.append(steel(pt))
            _beams([b for b in clear_beams if (b[4] if len(b) > 4 else "grey") == pt], origin, P, T, UV, M,
                   len(mats) - 1)
    if not P:
        return None
    pp, tt, uu, mm = np.concatenate(P), np.concatenate(T), np.concatenate(UV), np.concatenate(M)
    pier_v_keys = set()
    if pier_t_end > pier_t_start:
        qp_v = np.round(pp[tt[pier_t_start:pier_t_end]].reshape(-1, 3) * 500.0).astype(np.int64)
        for r_qp in qp_v:
            pier_v_keys.add((int(r_qp[0]), int(r_qp[1]), int(r_qp[2])))
    if junctions or len(pads):
        pp, uu, tt = _shared(pp, uu, tt)
    pp, tt, uu, mm = _weld_parapets_to_tops(pp, tt, uu, mm, top, side, pier_mask=None)
    if not shells.ON:
        tt, mm = _dedup_coplanar_upward_tris(pp, tt, mm, top)
    tt = _flip_steep_deck_top_slivers(pp, tt, mm, top)
    pp = _fair_deck_top_sliver_steps(pp, tt, mm, top)
    pp = _fair_deck_top_dihedral_dimples(pp, tt, mm, top)
    pp, tt, uu, mm = _tie_parallel_stepped_decks(pp, tt, uu, mm, top, side)
    pier_mask = np.zeros(len(tt), dtype=bool)
    if pier_v_keys and len(tt):
        qt_all = np.round(pp[tt] * 500.0).astype(np.int64)
        for ti_p in range(len(tt)):
            if all((int(qt_all[ti_p, vi_p, 0]), int(qt_all[ti_p, vi_p, 1]), int(qt_all[ti_p, vi_p, 2])) in pier_v_keys for vi_p in range(3)):
                pier_mask[ti_p] = True
    pp, tt, uu, mm = _weld_parapets_to_tops(pp, tt, uu, mm, top, side, pier_mask=pier_mask)
    if not shells.ON:
        tt, mm = _dedup_coplanar_upward_tris(pp, tt, mm, top)
        tt, mm = _dedup_coplanar_upward_tris(pp, tt, mm, side)
    import harmonic_seam
    if harmonic_seam.is_on():
        pp, tt, uu, mats, mm = harmonic_seam.relax_deck_mesh(pp, tt, uu, mats, mm)
    return pp, tt, uu, mats, mm


def _tie_parallel_stepped_decks(pp, tt, uu, mm, top_mi, side_mi):
    """Seal narrow (<=2.4 m XY, <=1.35 m Z) median steps between short/wide side-by-side deck slabs with a vertical
    concrete web inside the slab thickness so adjacent stepped carriageways weld into one superstructure."""
    if not len(tt):
        return pp, tt, uu, mm
    nt = len(tt)
    par = list(range(nt))

    def _find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    q = np.round(pp[tt] * 500.0).astype(np.int64)
    vmap = {}
    for ti in range(nt):
        for vi in range(3):
            key = (int(q[ti, vi, 0]), int(q[ti, vi, 1]), int(q[ti, vi, 2]))
            prev = vmap.get(key)
            if prev is None:
                vmap[key] = ti
            else:
                ra, rb = _find(ti), _find(prev)
                if ra != rb:
                    par[rb] = ra
    asph_by_c = {}
    for ti in range(nt):
        if int(mm[ti]) == top_mi:
            tv_i = pp[tt[ti]]
            nrm = np.cross(tv_i[1] - tv_i[0], tv_i[2] - tv_i[0])
            ln = float(dnp.norm(nrm))
            if ln > 1e-12 and (float(nrm[2]) / ln) > 0.5:
                asph_by_c.setdefault(_find(ti), []).append(ti)
    if len(asph_by_c) < 2:
        return pp, tt, uu, mm
    comp_info = []
    for cid, t_idxs in asph_by_c.items():
        v_idxs = np.unique(tt[t_idxs])
        pts = pp[v_idxs]
        cen = pts[:, :2].mean(axis=0)
        rel = pts[:, :2] - cen
        _vals, vecs = dnp.eigh(dnp.matmul(rel.T, rel))
        u_ax = vecs[:, -1]
        nu = float(dnp.hypot(u_ax[0], u_ax[1]))
        u_ax = np.array([1.0, 0.0]) if nu < 1e-9 else (u_ax / nu)
        u_lat = np.array([-u_ax[1], u_ax[0]])
        pu = dnp.matmul(rel, u_ax)
        pv = dnp.matmul(rel, u_lat)
        lmaj = float(pu.max() - pu.min())
        lmin = float(pv.max() - pv.min())
        directed = {}
        for ti in t_idxs:
            a, b, c_v = int(tt[ti, 0]), int(tt[ti, 1]), int(tt[ti, 2])
            for u0, u1, u_in in ((a, b, c_v), (b, c_v, a), (c_v, a, b)):
                directed[(u0, u1)] = u_in
        bedges = []
        bverts = set()
        for (u0, u1), u_in in directed.items():
            if (u1, u0) not in directed:
                bedges.append((u0, u1, u_in))
                bverts.add(u0)
                bverts.add(u1)
        bv_arr = np.array(sorted(bverts), np.int64) if bverts else v_idxs
        comp_info.append((cid, v_idxs, pts, lmin >= 0.45 * max(lmaj, 1e-6), pts[:, :2].min(0), pts[:, :2].max(0),
                          (round(float(cen[0]), 4), round(float(cen[1]), 4), round(float(pts[:, 2].mean()), 4),
                           len(pts)), bedges, bv_arr))
    comp_info.sort(key=lambda it: it[6])
    extra_p, extra_uv, extra_t, extra_m = [], [], [], []
    nv_cur = len(pp)
    c_uf = {c[0]: c[0] for c in comp_info}

    def _cf(c):
        while c_uf[c] != c:
            c_uf[c] = c_uf[c_uf[c]]
            c = c_uf[c]
        return c

    def _tri_norm(va_i, vb_i, vc_i):
        tv = pp[np.array([va_i, vb_i, vc_i], np.int64)]
        cr = np.cross(tv[1] - tv[0], tv[2] - tv[0])
        if float(cr[2]) < 0.0:
            cr = -cr
        ln = float(dnp.norm(cr))
        return (cr / ln) if ln > 1e-12 else None

    def _emit_tri(va_i, vb_i, vc_i, mat_i):
        tv = pp[np.array([va_i, vb_i, vc_i], np.int64)]
        cr = np.cross(tv[1] - tv[0], tv[2] - tv[0])
        if float(cr[2]) < 0.0:
            vb_i, vc_i = vc_i, vb_i
        extra_t.append(np.array([[va_i, vb_i, vc_i]], np.int64))
        extra_m.append(np.array([mat_i], np.int64))

    cand_edges = []
    for i in range(len(comp_info)):
        ca, va, pa_pts, wide_a, loa, hia, _ka, bed_a, bv_a = comp_info[i]
        for j in range(i + 1, len(comp_info)):
            cb, vb, pb_pts, wide_b, lob, hib, _kb, bed_b, bv_b = comp_info[j]
            if not (wide_a or wide_b):
                continue
            if hia[0] + 2.5 < lob[0] or loa[0] - 2.5 > hib[0] or hia[1] + 2.5 < lob[1] or loa[1] - 2.5 > hib[1]:
                continue
            dx = pa_pts[:, 0][:, None] - pb_pts[:, 0][None, :]
            dy = pa_pts[:, 1][:, None] - pb_pts[:, 1][None, :]
            dxy = dnp.hypot(dx, dy)
            dz = np.abs(pa_pts[:, 2][:, None] - pb_pts[:, 2][None, :])
            valid = (dxy >= 0.04) & (dxy <= 2.40) & (dz <= 1.35)
            if not valid.any():
                continue
            score = np.where(valid, dxy + 0.5 * dz, np.inf)
            ai, bj = np.unravel_index(int(np.argmin(score)), score.shape)
            sc = float(score[ai, bj])
            if not np.isfinite(sc):
                continue
            idx_a, idx_b = int(va[ai]), int(vb[bj])
            p_a, p_b = pp[idx_a], pp[idx_b]
            ta = (round(float(p_a[0]), 6), round(float(p_a[1]), 6), round(float(p_a[2]), 6))
            tb = (round(float(p_b[0]), 6), round(float(p_b[1]), 6), round(float(p_b[2]), 6))
            if tb < ta:
                idx_a, idx_b = idx_b, idx_a
                p_a, p_b = p_b, p_a
                ta, tb = tb, ta
            if len(bed_a) >= len(bed_b):
                src_edges, dst_bv, alt_edges, alt_bv = bed_a, bv_b, bed_b, bv_a
            else:
                src_edges, dst_bv, alt_edges, alt_bv = bed_b, bv_a, bed_a, bv_b
            cand_edges.append(((round(sc, 6), ta, tb), ca, cb, idx_a, idx_b, p_a, p_b, src_edges, dst_bv, alt_edges, alt_bv))
    cand_edges.sort(key=lambda e: e[0])
    # Map each boundary vertex of dst to an adjacent inward triangle normal so can_top checks both sides cleanly.
    dst_vert_norm = {}
    for _cid_n, _vi_n, _p_n, _w_n, _lo_n, _hi_n, _k_n, bed_n, _bv_n in comp_info:
        for bu0, bu1, bu_in in bed_n:
            bn = _tri_norm(bu0, bu1, bu_in)
            if bn is not None:
                dst_vert_norm.setdefault(bu0, []).append(bn)
                dst_vert_norm.setdefault(bu1, []).append(bn)
    # Index existing upward top_mi triangles so seam caps never overlap an asphalt deck interior.
    _top_cell = 4.0
    top_grid = {}
    top_big = []
    if cand_edges:
        for t_idxs in asph_by_c.values():
            for ti in t_idxs:
                pts_t = pp[tt[ti]]
                tx0, ty0, tz0 = float(pts_t[:, 0].min()), float(pts_t[:, 1].min()), float(pts_t[:, 2].min())
                tx1, ty1, tz1 = float(pts_t[:, 0].max()), float(pts_t[:, 1].max()), float(pts_t[:, 2].max())
                entry = (ti, tx0, tx1, ty0, ty1, tz0, tz1, pts_t[:, :2])
                gx0, gx1 = int(dmath.floor(tx0 / _top_cell)), int(dmath.floor(tx1 / _top_cell))
                gy0, gy1 = int(dmath.floor(ty0 / _top_cell)), int(dmath.floor(ty1 / _top_cell))
                if (gx1 - gx0) > 8 or (gy1 - gy0) > 8:
                    top_big.append(entry)
                else:
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            top_grid.setdefault((gx, gy), []).append(entry)

    def _overlaps_top_deck(ta_i, tb_i, tc_i):
        tv = pp[np.array([ta_i, tb_i, tc_i], np.int64)]
        cr = np.cross(tv[1] - tv[0], tv[2] - tv[0])
        ln = float(dnp.norm(cr))
        if ln <= 1e-12 or abs(float(cr[2])) / ln <= 0.5:
            return False
        sx0, sy0, sz0 = float(tv[:, 0].min()), float(tv[:, 1].min()), float(tv[:, 2].min())
        sx1, sy1, sz1 = float(tv[:, 0].max()), float(tv[:, 1].max()), float(tv[:, 2].max())
        sxy = tv[:, :2]
        gx0, gx1 = int(dmath.floor(sx0 / _top_cell)), int(dmath.floor(sx1 / _top_cell))
        gy0, gy1 = int(dmath.floor(sy0 / _top_cell)), int(dmath.floor(sy1 / _top_cell))
        seen = set()
        cands = list(top_big)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                cands.extend(top_grid.get((gx, gy), ()))
        for ti, px0, px1, py0, py1, pz0, pz1, pxy in cands:
            if ti in seen:
                continue
            seen.add(ti)
            if sx1 < px0 or sx0 > px1 or sy1 < py0 or sy0 > py1:
                continue
            if sz1 < pz0 - 0.20 or sz0 > pz1 + 0.20:
                continue
            if _tri2d_overlap_interior(sxy, pxy):
                return True
        return False

    for _ekey, ca, cb, idx_a, idx_b, p_a, p_b, src_edges, dst_bv, alt_edges, alt_bv in cand_edges:
        if _cf(ca) == _cf(cb):
            continue
        emitted_seam = False
        for cur_edges, cur_dst in ((src_edges, dst_bv), (alt_edges, alt_bv)):
            if emitted_seam or not len(cur_edges) or not len(cur_dst):
                continue
            dst_pts = pp[cur_dst]
            dst_cen = dst_pts[:, :2].mean(axis=0)
            matched_seams = []
            pair_max_dz = 0.0
            for u0, u1, u_in in cur_edges:
                p0, p1, pin = pp[u0], pp[u1], pp[u_in]
                et = p1[:2] - p0[:2]
                el = float(dnp.hypot(et[0], et[1]))
                if el <= 1e-6:
                    continue
                out_n = np.array([-et[1] / el, et[0] / el])
                mid_e = 0.5 * (p0[:2] + p1[:2])
                if float(np.dot(pin[:2] - mid_e, out_n)) > 0.0:
                    out_n = -out_n
                if float(np.dot(dst_cen - mid_e, out_n)) <= 0.0:
                    continue
                d0_xy = dnp.hypot(dst_pts[:, 0] - p0[0], dst_pts[:, 1] - p0[1])
                d1_xy = dnp.hypot(dst_pts[:, 0] - p1[0], dst_pts[:, 1] - p1[1])
                d0_z = np.abs(dst_pts[:, 2] - p0[2])
                d1_z = np.abs(dst_pts[:, 2] - p1[2])
                o0 = (dst_pts[:, :2] - p0[:2]) @ out_n
                o1 = (dst_pts[:, :2] - p1[:2]) @ out_n
                ok0 = (d0_xy <= 2.40) & (d0_z <= 1.35) & (o0 > -0.35)
                ok1 = (d1_xy <= 2.40) & (d1_z <= 1.35) & (o1 > -0.35)
                if not (ok0.any() and ok1.any()):
                    continue
                v0 = int(cur_dst[int(np.argmin(np.where(ok0, d0_xy + 0.5 * d0_z, np.inf)))])
                v1 = int(cur_dst[int(np.argmin(np.where(ok1, d1_xy + 0.5 * d1_z, np.inf)))])
                edge_dz = max(abs(float(p0[2] - pp[v0, 2])), abs(float(p1[2] - pp[v1, 2])))
                pair_max_dz = max(pair_max_dz, edge_dz)
                matched_seams.append((u0, u1, u_in, v0, v1, edge_dz))
            pair_allow_top = pair_max_dz <= 0.10
            for u0, u1, u_in, v0, v1, edge_dz in matched_seams:
                n_src = _tri_norm(u0, u1, u_in)
                tris_pair = [(u0, u1, v0)] if v0 == v1 else [(u0, u1, v1), (u0, v1, v0)]
                tris_pair = [
                    t_s for t_s in tris_pair
                    if not _overlaps_top_deck(t_s[0], t_s[1], t_s[2])
                ]
                if not tris_pair:
                    continue
                can_top = pair_allow_top and (edge_dz <= 0.08) and (n_src is not None)
                if can_top:
                    pair_norms = []
                    dst_norms = dst_vert_norm.get(v0, []) + ([] if v1 == v0 else dst_vert_norm.get(v1, []))
                    for ta_i, tb_i, tc_i in tris_pair:
                        ns = _tri_norm(ta_i, tb_i, tc_i)
                        if ns is None or float(np.dot(ns, n_src)) < 0.986 or float(ns[2]) < 0.985:
                            can_top = False
                            break
                        if any(float(np.dot(ns, nd)) < 0.986 for nd in dst_norms):
                            can_top = False
                            break
                        pair_norms.append(ns)
                    if can_top and len(pair_norms) == 2 and float(np.dot(pair_norms[0], pair_norms[1])) < 0.986:
                        can_top = False
                mat_seam = top_mi if can_top else side_mi
                for ta_i, tb_i, tc_i in tris_pair:
                    _emit_tri(ta_i, tb_i, tc_i, mat_seam)
                    if not can_top:
                        ns = _tri_norm(ta_i, tb_i, tc_i)
                        if ns is not None and float(ns[2]) > 0.65:
                            # Close sloped concrete seam caps down below the lowest top vertex so no hollow overhang fails soffit closure.
                            pts_top = pp[np.array([ta_i, tb_i, tc_i], np.int64)]
                            z_bot = float(pts_top[:, 2].min()) - 0.45
                            pts_bot = np.column_stack([pts_top[:, :2], np.full(3, z_bot, np.float64)])
                            ib0, ib1, ib2 = nv_cur, nv_cur + 1, nv_cur + 2
                            nv_cur += 3
                            extra_p.append(pts_bot)
                            extra_uv.append(np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]], np.float64))
                            cr_b = np.cross(pts_bot[1] - pts_bot[0], pts_bot[2] - pts_bot[0])
                            if float(cr_b[2]) > 0.0:
                                extra_t.append(np.array([[ib0, ib2, ib1]], np.int64))
                            else:
                                extra_t.append(np.array([[ib0, ib1, ib2]], np.int64))
                            extra_m.append(np.array([side_mi], np.int64))
                            for (vt0, vt1), (vb0, vb1) in (((ta_i, tb_i), (ib0, ib1)),
                                                           ((tb_i, tc_i), (ib1, ib2)),
                                                           ((tc_i, ta_i), (ib2, ib0))):
                                extra_t.append(np.array([[vt0, vt1, vb1], [vt0, vb1, vb0]], np.int64))
                                extra_m.append(np.array([side_mi, side_mi], np.int64))
                emitted_seam = True
        if not emitted_seam:
            b_a = p_a - np.array([0.0, 0.0, 0.22])
            b_b = p_b - np.array([0.0, 0.0, 0.22])
            ia_bot, ib_bot = nv_cur, nv_cur + 1
            nv_cur += 2
            extra_p.append(np.vstack([b_a, b_b]))
            extra_uv.append(np.array([[0.0, 0.0], [0.1, 0.05]], np.float64))
            extra_t.append(np.array([[idx_a, idx_b, ib_bot], [idx_a, ib_bot, ia_bot]], np.int64))
            extra_m.append(np.array([side_mi, side_mi], np.int64))
        c_uf[_cf(cb)] = _cf(ca)
    if not extra_t:
        return pp, tt, uu, mm
    if extra_p:
        pp = np.vstack([pp] + extra_p)
        uu = np.vstack([uu] + extra_uv)
    return pp, np.vstack([tt] + extra_t), uu, np.concatenate([mm] + extra_m)


def skirt(el, er, z, dd, e, ov, bank=0.0):
    """A shaped deck's buried end (roadshape, BNE_ROADSHAPE=decks; the vanilla Italy bridge's deck overlapping its
    approach, Hero Road's deckSweep end skirt): a solid over its approach's line ov (j, 2, from the deck's end) under the
    slab's edges el / er (k, 2) at end e (0 or -1), its first row the slab's end row (skewed as it is), its top
    roadshape.SKIRT_TOP_M under the deck's top z there and SKIRT_DIP_M at the far end along the deck's end grade,
    its depth from the slab and girders' dd to a SKIRT_LIP_M lip, tilted across by the deck's end bank (m per m, left
    up). [(row a, row b, ua, ub, va, vb, up)]: deck()'s
    quads (absolute positions): top, sides, soffit and the far end. Pure."""
    k = len(z)
    o = np.asarray(ov, np.float64)[:, :2]
    if len(o) < 2:
        return []
    s_ = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(o, axis=0).T))]
    S = float(s_[-1])
    if S <= 0.5:
        return []
    i1 = 1 if e == 0 else k - 2
    run = float(dnp.hypot(*(((el[e] + er[e]) - (el[i1] + er[i1])) * 0.5)))
    g = (float(z[e]) - float(z[i1])) / run if run > 1e-6 else 0.0      # (rising outward: +)
    g = max(-_roadshape.SKIRT_GRADE_MAX, min(_roadshape.SKIRT_GRADE_MAX, g))
    half = float(np.median(dnp.hypot(*(el - er).T))) / 2      # (the perpendicular half width: the bank's lever)
    lat = el[e] - er[e]
    lat = lat / max(float(dnp.hypot(lat[0], lat[1])), 1e-9)
    # (its rows parallel to the slab's end row, skewed or square: square rows behind a skewed end ran back through
    # the skirt's first strip, Codex review)
    hl = float(dnp.hypot(*(el[e] - er[e]))) / 2
    L, R = [el[e].copy()], [er[e].copy()]
    for j in range(1, len(o)):
        L.append(o[j] + lat * hl)
        R.append(o[j] - lat * hl)
    L, R = np.asarray(L), np.asarray(R)
    f = s_ / S
    top = float(z[e]) + g * s_ - (_roadshape.SKIRT_TOP_M + (_roadshape.SKIRT_DIP_M - _roadshape.SKIRT_TOP_M) * f)
    depth = float(dd) + (_roadshape.SKIRT_LIP_M - float(dd)) * f
    Lt, Rt = np.c_[L, top + bank * half], np.c_[R, top - bank * half]
    Lb, Rb = np.c_[L, top + bank * half - depth], np.c_[R, top - bank * half - depth]
    v = s_ / 4.0
    out_l = np.c_[np.broadcast_to(lat, (len(o), 2)), np.zeros(len(o))]
    up, down = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])
    tdir = o[-1] - o[-2]
    tdir = np.r_[tdir / max(float(dnp.hypot(tdir[0], tdir[1])), 1e-9), 0.0]
    cap_a = np.stack([Lt[-1], Rt[-1]])
    cap_b = np.stack([Lb[-1], Rb[-1]])
    return [(Lt, Rt, 0.0, 1.0, v, v, up), (Lt, Lb, 0.0, 0.1, v, v, out_l), (Rt, Rb, 0.0, 0.1, v, v, -out_l),
            (Lb, Rb, 0.0, 1.0, v, v, down), (cap_a, cap_b, 0.0, 0.1, np.zeros(2), np.full(2, 0.1), tdir)]


TRUSS_STEEL = "bne_truss_steel"     # painted steel (the stock metal_paint, grey: tunnel.materials.json) ...


def steel(paint):
    """... and in the other paints (bridgetypes.PAINTS): bne_steel_<paint>."""
    return TRUSS_STEEL if paint in (None, "grey") else f"bne_steel_{paint}"


def _beams(beams, origin, P, T, UV, M, mat):
    """Box beams [(p (3,), q (3,), width, height)] appended to P, T, UV, M (all at once: a truss has hundreds)."""
    b = list(beams)
    p = np.array([x[0] for x in b], np.float64) - np.asarray(origin, np.float64)
    q = np.array([x[1] for x in b], np.float64) - np.asarray(origin, np.float64)
    w = np.array([x[2] for x in b], np.float64)[:, None] / 2
    h = np.array([x[3] for x in b], np.float64)[:, None] / 2
    d = q - p
    ln = np.maximum(dnp.norm(d, axis=1), 1e-9)
    d = d / ln[:, None]
    a = np.cross(d, [0.0, 0.0, 1.0])
    vert = dnp.norm(a, axis=1) < 1e-3                 # a vertical post: its width along x
    a[vert] = [1.0, 0.0, 0.0]
    a /= dnp.norm(a, axis=1)[:, None]
    c = np.cross(a, d)
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    V = np.stack([e + a * (sa * w) + c * (sc * h) for e in (p, q) for sa, sc in corners], 1)    # (n, 8, 3)
    nv0 = sum(len(x) for x in P)
    n = len(b)
    P.append(V.reshape(-1, 3))
    u = np.r_[0, 0.25, 0.5, 0.75, 0, 0.25, 0.5, 0.75]
    UV.append(np.stack([np.broadcast_to(u, (n, 8)), np.c_[np.zeros((n, 4)), np.repeat(ln[:, None] / 4.0, 4, 1)]],
                       -1).reshape(-1, 2))
    tri = []
    for i in range(4):                          # the four sides (ends left open: they meet other beams)
        j = (i + 1) % 4
        tri += [(i, j, j + 4), (i, j + 4, i + 4)]
    tri = np.array(tri, np.int64)
    Tn = (tri[None] + (np.arange(n) * 8)[:, None, None]).reshape(-1, 3)
    pts = np.concatenate([V.reshape(-1, 3)])
    cen = np.repeat(((p + q) / 2), len(tri), 0)
    nrm = np.cross(pts[Tn[:, 1]] - pts[Tn[:, 0]], pts[Tn[:, 2]] - pts[Tn[:, 0]])
    flip = (nrm * (pts[Tn].mean(1) - cen)).sum(1) < 0
    Tn[flip] = Tn[flip][:, ::-1]
    T.append(Tn + nv0)
    M.append(np.full(len(Tn), mat))


PAD_DROP = 0.04        # m a junction pad's top lies under the roads' surfaces at its edge points (they draw over it)
PAD_SKIRT = 0.5        # m of slab edge under its rim


def _pad(ring, centre, origin, P, T, UV, M, top, side, field=None):
    """A junction pad (roads.deck_pads: ring (k, 3) counter-clockwise, centre (3,)): its top a fan from the centre in
    the decks' top material, its rim a skirt PAD_SKIRT deep, appended to P, T, UV, M (part of the colliding deck
    mesh)."""
    ring = np.asarray(ring, np.float64)
    if len(ring) < 3:
        return
    c = np.asarray(centre, np.float64)
    o = np.asarray(origin, np.float64)
    nv = sum(len(a) for a in P)
    k = len(ring)
    top_v = np.vstack([c - [0, 0, PAD_DROP], ring - [0, 0, PAD_DROP]]) - o
    i = np.arange(k)
    tris = np.c_[np.zeros(k, np.int64), 1 + i, 1 + (i + 1) % k]
    uv = (top_v[:, :2] + o[:2]) / DECK_TOP_TILE_M      # (world: as a cluster's deck tops, deck()'s quads)
    if field is not None:
        top_v, uv, tris, _src = field.top(top_v + o, uv, tris)
        top_v -= o
    P.append(top_v)
    UV.append(uv)
    T.append(tris + nv)
    M.append(np.full(len(tris), top))
    nv += len(top_v)
    if field is not None:
        # Skirt top follows the shared surface too; it must not remain as an old fan's concrete lip through a lane.
        xy, _j, _f = field.edge(np.vstack([ring[:, :2], ring[:1, :2]]))
        ring = np.c_[xy[:-1], field.at(xy[:-1])]
        k = len(ring)
        i = np.arange(k)
    a = ring - [0, 0, PAD_DROP if field is None else 0.0]
    b = a - [0, 0, PAD_SKIRT]
    sk = np.vstack([a, b]) - o
    P.append(sk)
    UV.append(np.c_[np.r_[np.zeros(k), np.ones(k)] * 0.1, np.r_[i, i] * 0.25])
    j = (i + 1) % k
    # (outward: the ring runs counter-clockwise, so (a_i, b_j, a_j) and (a_i, b_i, b_j) face out)
    T.append(np.concatenate([np.c_[i, k + j, j], np.c_[i, k + i, k + j]]) + nv)
    M.append(np.full(2 * k, side))


def _portal_deck_off(p):
    """Return lateral offset from anchored portal pier point p[:2] to the supported bridge deck center."""
    portal = p[8] if len(p) > 8 and isinstance(p[8], tuple) and p[8] and p[8][0] == "portal" else None
    return float(portal[4]) if portal is not None and len(portal) > 4 else 0.0


def _portal_columns(p):
    """Return (z_road, left_c, right_c, cap_bot) for a valid portal-tagged pier, or False if it fails bounds."""
    portal = p[8] if len(p) > 8 and isinstance(p[8], tuple) and p[8] and p[8][0] == "portal" else None
    if portal is None:
        return None
    zt, width = float(p[4]), float(p[6])
    z_road, off, hw = float(portal[1]), float(portal[2]), float(portal[3])
    if zt < z_road + 4.85:
        return False
    cap_w = width / 2 + PARAPET_W
    gap = PIER_COLUMN / 2 + 1.15
    left_c = min(off - (hw + gap), -cap_w + PIER_COLUMN / 2)
    right_c = max(off + (hw + gap), cap_w - PIER_COLUMN / 2)
    if max(-left_c, right_c) > max(2.0 * cap_w, cap_w + 2.5):
        return False
    if (right_c - left_c) + PIER_COLUMN_DRAWN > 25.0:
        return False
    cap_bot = (min(max(zt - PIER_CAP_H, z_road + 6.05), zt - 0.10) if zt >= z_road + 6.10
               else min(max(zt - 0.55, z_road + 4.55), zt - 0.10))
    return z_road, left_c, right_c, cap_bot


def _seg_nearest_z(pts, mid, z):
    """Per query point in `pts` (m, 2): (min segment distance, interpolated polyline z) on `(mid, z)`."""
    a, b = mid[:-1, :2], mid[1:, :2]
    ab = b - a
    l2 = np.maximum((ab * ab).sum(1), 1e-12)
    f = np.clip(((pts[:, None] - a[None]) * ab[None]).sum(2) / l2[None], 0.0, 1.0)
    proj = a[None] + f[..., None] * ab[None]
    d = dnp.hypot(*(pts[:, None] - proj).transpose(2, 0, 1))
    best = d.argmin(1)
    idx = np.arange(len(pts))
    return d[idx, best], z[best] + f[idx, best] * (z[best + 1] - z[best])


def _pier_hits_poly(pts, reach_r, z_lo, z_hi, poly_lines, pad_deck=0.0):
    """True when any sample point in `pts` (m, 2) comes within `hw + pad + reach_r` and `[z_lo, z_hi]` of any polyline."""
    if not len(pts) or not poly_lines:
        return False
    p_lo, p_hi = pts.min(0) - (reach_r + pad_deck), pts.max(0) + (reach_r + pad_deck)
    for mid, hw, z, m_lo, m_hi, is_deck in poly_lines:
        ew = hw + (pad_deck if is_deck else 0.0)
        if p_hi[0] < m_lo[0] - ew or p_lo[0] > m_hi[0] + ew or p_hi[1] < m_lo[1] - ew or p_lo[1] > m_hi[1] + ew:
            continue
        d, z_at = _seg_nearest_z(pts, mid, z)
        if ((d < ew + reach_r) & (z_at >= z_lo) & (z_at <= z_hi)).any():
            return True
    return False


def _piers_clear(piers, rb, context=None):
    """The piers that cross no other deck or ground carriageway within their shaft or cap volume."""
    if not piers:
        return []
    src = context if context is not None else rb
    if not rb and not src:
        return list(piers)
    col_lines = []
    deck_dirs = []
    seen = set()
    for items in (rb, src):
        for (l, r, _v, _m, _layer, z), c in items:
            if c.get("tunnel"):
                continue
            mid = (l + r) / 2
            if len(mid) < 2:
                continue
            key = id(c) if isinstance(c, dict) else (len(mid), float(mid[0, 0]), float(mid[-1, 0]))
            if key in seen:
                continue
            seen.add(key)
            hw = float(np.max(dnp.hypot(*(l - r).T))) / 2
            z_arr = np.asarray(z, np.float64)
            is_dk = bool(c.get("deck"))
            col_lines.append((mid, hw, z_arr, mid[:, :2].min(0), mid[:, :2].max(0), is_dk))
            if is_dk and _layer == "base":
                seg = np.diff(mid[:, :2], axis=0)
                slen = np.maximum(dnp.hypot(seg[:, 0], seg[:, 1]), 1e-9)
                deck_dirs.append((mid, hw, z_arr, seg / slen[:, None]))
    out = []
    for p in piers:
        tag = p[8][0] if len(p) > 8 and isinstance(p[8], tuple) and p[8] else None
        x, y, ux, uy, zt, zb, width = p[:7]
        if (float(zt) - float(zb)) < 1.40:
            continue
        thick = p[7] if len(p) > 7 else None
        c_xy = np.array([x, y], np.float64)
        nrm = np.array([-uy, ux], np.float64)
        c_deck_xy = c_xy + nrm * _portal_deck_off(p)
        # Reject cap/portal piers skewed > 27.5 deg relative to the supported bridge deck tangent
        if deck_dirs and thick is None:
            best_d_dk = float("inf")
            best_dot_dk = 1.0
            q_pt = c_deck_xy[None, :]
            for d_mid, d_hw, d_z, d_tang in deck_dirs:
                dd, zz = _seg_nearest_z(q_pt, d_mid, d_z)
                if float(dd[0]) <= d_hw + 2.5 and abs(float(zz[0]) - float(zt)) <= 4.0 and float(dd[0]) < best_d_dk:
                    a, b = d_mid[:-1, :2], d_mid[1:, :2]
                    ab = b - a
                    l2 = np.maximum((ab * ab).sum(1), 1e-12)
                    f = np.clip(((c_deck_xy[None] - a) * ab).sum(1) / l2, 0.0, 1.0)
                    proj = a + f[:, None] * ab
                    si = int(np.argmin(dnp.hypot(proj[:, 0] - c_deck_xy[0], proj[:, 1] - c_deck_xy[1])))
                    best_d_dk = float(dd[0])
                    best_dot_dk = abs(float(ux) * float(d_tang[si, 0]) + float(uy) * float(d_tang[si, 1]))
            if best_dot_dk < 0.887:
                continue
        pinfo = _portal_columns(p)
        if pinfo is False:
            continue
        col_diag = float(dnp.hypot(PIER_COLUMN_DRAWN / 2, PIER_COLUMN_DRAWN / 2))
        if pinfo is not None:
            _zr, left_c, right_c, cap_bot = pinfo
            cols = np.vstack([c_deck_xy + nrm * left_c, c_deck_xy + nrm * right_c])
            if _pier_hits_poly(cols, col_diag + 0.85, zb - 0.5, cap_bot + 0.5, col_lines):
                continue
            ncap = max(3, int(math.ceil((right_c - left_c) / 2.0)) + 1)
            cap_pts = c_deck_xy[None] + nrm[None] * np.linspace(left_c, right_c, ncap)[:, None]
            if _pier_hits_poly(cap_pts, PIER_T / 2 + 0.5, cap_bot - 0.3, zt + 0.50, col_lines):
                continue
            out.append(p)
            continue
        if tag == "median":
            offs = p[8][3] if len(p[8]) > 3 else (0.0,)
            m_pts = c_xy[None] + nrm[None] * np.asarray(offs if offs else (0.0,), np.float64)[:, None]
            m_rad = float(dnp.hypot(float(p[8][1]), float(p[8][2]))) + 0.35
            if _pier_hits_poly(m_pts, m_rad, zb - 0.5, zt + 0.50, col_lines):
                continue
            out.append(p)
            continue
        if thick is not None:
            grow_th = PIER_TAPER * max(float(zt) - float(zb), 0.0)
            n_w = max(3, int(math.ceil(width / 2.0)) + 1)
            pts = c_xy[None] + nrm[None] * np.linspace(-width / 2, width / 2, n_w)[:, None]
            if _pier_hits_poly(pts, float(thick) / 2 + grow_th + 0.35, zb - 0.5, zt + 0.50, col_lines):
                continue
            out.append(p)
            continue
        cap_w = width / 2 + PARAPET_W
        ncap = max(3, int(math.ceil((2.0 * cap_w) / 2.0)) + 1)
        cap_pts = c_xy[None] + nrm[None] * np.linspace(-cap_w, cap_w, ncap)[:, None]
        if _pier_hits_poly(cap_pts, PIER_T / 2 + 0.5, zt - PIER_CAP_H - 0.3, zt + 0.50, col_lines):
            continue
        if width > PIER_BENT_W:
            h_sh = max((float(zt) - PIER_CAP_H) - float(zb), 0.0)
            c_dim = _fit_column_dims(PIER_COLUMN_DRAWN / 2, PIER_COLUMN_DRAWN / 2, h_sh)
            if c_dim is None:
                continue
            ht_c, hn_c = c_dim
            inset = max(1.8, 1.0 + hn_c)
            nc = max(2, int(round(width / 9.0)))
            span_c = max(0.0, width / 2 - inset)
            shaft_pts = c_xy[None] + nrm[None] * np.linspace(-span_c, span_c, nc)[:, None]
            reach_r = float(dnp.hypot(ht_c, hn_c)) + 0.35
        else:
            h_sh = max((float(zt) - PIER_CAP_H) - float(zb), 0.0)
            grow_w = PIER_TAPER * h_sh
            wall = float(np.clip(0.42 * width, 1.4, 5.5)) / 2 + grow_w
            nw = max(3, int(math.ceil((2.0 * wall) / 1.5)) + 1)
            shaft_pts = c_xy[None] + nrm[None] * np.linspace(-wall, wall, nw)[:, None]
            reach_r = PIER_T / 2 + 0.5 * grow_w + 0.45
        if _pier_hits_poly(shaft_pts, reach_r, zb - 0.5, zt - PIER_CAP_H + 0.3, col_lines):
            continue
        out.append(p)
    return out


GROUND_COVER_MIN_W = 3.0    # m: a ground road this wide at a deck edge's height leaves it without a parapet


def _ground_carriageways(chunks):
    """[(ribbon with the nodes' own heights, chunk)] of the tile's ground roads (no decks, tunnels, sidewalks, markings,
    gutters or driveways) for _parapet_cover: a deck at grade across a road has no parapet over its lanes (GitHub #96:
    the Pitt River Bridge's ramps, at grade over Lougheed Highway, stood their walls across its lanes)."""
    out = []
    for c in chunks:
        if c.get("deck") or c.get("tunnel") or c.get("fixed") or c.get("h") is not None or c.get("drive") \
                or float(c.get("w", 0.0)) < GROUND_COVER_MIN_W or layer_of(c) != "base":
            continue
        pts = np.asarray(c["n"], np.float64)
        if len(pts) < 2 or pts.shape[1] < 3:
            continue
        xy, sv, z = _resample(pts, DRAPE_STEP)
        if len(xy) < 2:
            continue
        n = _normals(xy) * (float(c["w"]) / 2)
        out.append(((xy + n, xy - n, sv, c["m"], "base", z), c))
    return out


MEDIAN_NOSE_M = 1.5     # m of gap before MEDIAN_JOIN_M over which a diverging pair's joined slab narrows to a point
                        # (the gore up to it flat pavement, as the real bridge's: 3 m ran the nose's barriers far up
                        # the gore, a lip between the lanes, the user 2026-10-31)
NOSE_LOOK_PTS = 5       # ... where the gap widens toward the run's end by NOSE_WIDEN_M over this many points
NOSE_WIDEN_M = 0.5


def _noses(g):
    """(slab extension m, covered) per edge point from its median gap g (_median_gaps): to the median's middle and no
    parapet, as before, except where the gap widens toward the end of its run past MEDIAN_JOIN_M - MEDIAN_NOSE_M (an
    exit or entrance ramp parting from its road's deck): there the extension narrows to nothing and the parapets follow
    it, the two decks' meeting at a point (a gore nose; the user, 2026-10-31, an I-95 exit by the Middle Branch: the
    slab ended square 6 m across and both walls started there in a step). Pure."""
    g = np.asarray(g, np.float64)
    ext = np.where(g > 0, g / 2 + 0.05, 0.0)
    cov = g > 0
    k = len(g)
    i = 0
    while i < k:
        if g[i] <= 0:
            i += 1
            continue
        j = i
        while j + 1 < k and g[j + 1] > 0:
            j += 1
        for end, inward in ((j, -1), (i, 1)):
            back = g[min(max(end + inward * NOSE_LOOK_PTS, i), j)]
            if g[end] <= MEDIAN_JOIN_M - MEDIAN_NOSE_M or g[end] - back < NOSE_WIDEN_M:
                continue
            q = end
            while i <= q <= j and g[q] > MEDIAN_JOIN_M - MEDIAN_NOSE_M:
                f = min(max((MEDIAN_JOIN_M - g[q]) / MEDIAN_NOSE_M, 0.0), 1.0)
                ext[q] *= f
                cov[q] = False
                q += inward
        i = j + 1
    return ext, cov


SHEET_REACH_MAX_M = 40.0    # m past its road's edge a through deck's slab reaches over an exit's union at most
SHEET_TOL_M = 0.01          # m past an outline piece's ends a row still meets it


def _shown(chunks):
    """chunks without today's deck chunks the road system's own faces stand in for (BNE_ROADSYS=surface, "rs_hide")."""
    return [c for c in chunks if not c.get("rs_hide")]


def _slab_chunks(chunks):
    """chunks without the decks that draw no slab of their own (road revamp v2 P2b, "noslab": a branch's road surface
    inside an exit's union, on the through deck's slab): for the slabs, their parapets and the tests beside them."""
    return [c for c in chunks if not c.get("noslab")]


def _sheet_reach(c, left, right):
    """(left, right) per row of a deck ribbon: how far its slab reaches past the road's edge over an exit's union
    (road revamp v2 P2b, roads._sheet_tag's "sx": the union's outer edge, the branch's far slab edge, on that side):
    along the row's line out from the edge to where it meets that edge (0: it does not, within SHEET_REACH_MAX_M).
    Basic arithmetic only."""
    k = len(left)
    sl, sr = np.zeros(k), np.zeros(k)
    sx = c.get("sx")
    if not sx or k == 0:
        return sl, sr
    lat = left - right
    u = lat / np.maximum(dnp.hypot(lat[:, 0], lat[:, 1]), 1e-9)[:, None]
    for side, far in sx:
        F = np.asarray(far, np.float64)[:, :2]
        if len(F) < 2:
            continue
        E, d = (left, u) if side > 0 else (right, -u)
        P, D = F[:-1], F[1:] - F[:-1]
        den = d[:, None, 0] * D[None, :, 1] - d[:, None, 1] * D[None, :, 0]
        wx, wy = P[None, :, 0] - E[:, None, 0], P[None, :, 1] - E[:, None, 1]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        t = (wx * D[None, :, 1] - wy * D[None, :, 0]) / den
        s = (wx * d[:, None, 1] - wy * d[:, None, 0]) / den
        # (a centimetre past either end of a piece still meets it: the outline's last point is on the split line to
        # the millimetre, the through deck's last row on it too)
        tol = SHEET_TOL_M / np.maximum(dnp.hypot(D[:, 0], D[:, 1]), 1e-9)[None, :]
        ok &= (s >= -tol) & (s <= 1.0 + tol) & (t >= 0.0) & (t <= SHEET_REACH_MAX_M)
        tt = np.where(ok, t, np.inf).min(1)
        tt = np.where(np.isfinite(tt), tt, 0.0)
        if side > 0:
            sl = np.maximum(sl, tt)
        else:
            sr = np.maximum(sr, tt)
    return sl, sr


def _sheet_max(reach, s):
    """reach where s (an exit union's reach, _sheet_reach) is 0, else the larger: a negative reach (a median barrier
    inside two overlapping decks, _opposite) is kept as it is off the unions (np.maximum with 0 lifted it to 0: every
    such slab changed with the switch off, SD Fwy's overlap 2,553 -> 3,307 m2)."""
    return np.where(s > 0.0, np.maximum(reach, s), reach)


def _sheet_medians(med, sl, sr):
    """_median_gaps' row of a ribbon with no median where its slab reaches over an exit's union (P2b: the union's
    outer edge is the slab's, its parapet on it)."""
    gl, gr, ol, or_, vl, vr = med
    if not (sl > 0).any() and not (sr > 0).any():
        return med
    ml, mr = sl > 0, sr > 0
    return (np.where(ml, 0.0, gl), np.where(mr, 0.0, gr), ol & ~ml, or_ & ~mr, vl & ~ml, vr & ~mr)


def _travel_vec(left, right, tdir):
    """Per ribbon point its traffic's direction (k, 2): the line's tangent times tdir (+1 / -1; 0 two-way: zeros)."""
    lat = left - right
    u = lat / np.maximum(dnp.hypot(lat[:, 0], lat[:, 1]), 1e-9)[:, None]
    return np.stack([u[:, 1], -u[:, 0]], 1) * float(tdir or 0)


MEDIAN_ALONG = 0.6      # another deck's nearest edge point counts as across a median only this far along (x the gap) ...
MEDIAN_ALONG_M = 1.2    # ... or m (its edge points' spacing)
MEDIAN_INSIDE_M = 0.3   # m: and no further inside this deck's edge


def _apply_stepped_median_reach(c, left, right, u, z, rl, rr, sl, sr, wide, stepped, hard_stepped, gr_corrs):
    """Clamp stepped-median and lower-ground-road slab widening without stripping parapet edge width."""
    st_l, st_r = stepped
    if c.get("rch"):
        seg_len = float(dnp.hypot(*np.diff(0.5 * (left + right), axis=0).T).sum()) if len(left) >= 2 else 0.0
        w_nom = float(np.median(dnp.hypot(*(left - right).T))) if len(left) else 0.0
        if seg_len > 1.6 * max(w_nom, 1.0):
            if hard_stepped is not None:
                st_l, st_r = hard_stepped
            else:
                st_l = np.zeros(len(st_l), bool)
                st_r = np.zeros(len(st_r), bool)
    if gr_corrs and not c.get("tunnel") and len(left) >= 2:
        mid_d = 0.5 * (left + right)
        seg_d = np.diff(mid_d, axis=0)
        ld = np.maximum(dnp.hypot(seg_d[:, 0], seg_d[:, 1]), 1e-9)
        td_row = np.vstack([seg_d / ld[:, None], (seg_d[-1:] / ld[-1:, None])])
        for g_mid, _sg, _tot, g_hw, g_z, g_tg, g_lo, g_hi in gr_corrs:
            if (mid_d[:, 0].max() + 12.0 < g_lo[0] or mid_d[:, 0].min() - 12.0 > g_hi[0]
                    or mid_d[:, 1].max() + 12.0 < g_lo[1] or mid_d[:, 1].min() - 12.0 > g_hi[1]):
                continue
            ga, gb = g_mid[:-1], g_mid[1:]
            gab = gb - ga
            gl2 = np.maximum((gab * gab).sum(1), 1e-12)
            gt = np.clip(((mid_d[:, None, :] - ga[None, :, :]) * gab[None, :, :]).sum(2) / gl2[None, :], 0.0, 1.0)
            gproj = ga[None, :, :] + gt[..., None] * gab[None, :, :]
            gdd = dnp.hypot(*(mid_d[:, None, :] - gproj).transpose(2, 0, 1))
            gsi = np.argmin(gdd, axis=1)
            grr = np.arange(len(mid_d))
            zg = g_z[gsi] + gt[grr, gsi] * (g_z[gsi + 1] - g_z[gsi])
            par_dot = np.abs((td_row * g_tg[gsi]).sum(1))
            dz_g = z - zg
            step_down = (dz_g > TRIM_DZ[0]) & (dz_g <= 3.0) & (par_dot >= TRIM_ALONG_COS)
            if step_down.any():
                el_c = left + u * np.maximum(rl, sl)[:, None]
                er_c = right - u * np.maximum(rr, sr)[:, None]
                dl_g, _ = _seg_nearest_z(el_c, g_mid, g_z)
                dr_g, _ = _seg_nearest_z(er_c, g_mid, g_z)
                st_l = st_l | (step_down & (rl > wide) & (dl_g <= g_hw + 0.15))
                st_r = st_r | (step_down & (rr > wide) & (dr_g <= g_hw + 0.15))
    if st_l.any():
        rl = np.where(st_l, 0.0, rl)
        sl = np.where(st_l, 0.0, sl)
    if st_r.any():
        rr = np.where(st_r, 0.0, rr)
        sr = np.where(st_r, 0.0, sr)
    return rl, rr, sl, sr


def _median_gaps(rb, context=(), skip=(), stepped_out=None, hard_stepped_out=None):
    """Per deck ribbon (left, right, opposite left, opposite right): the gap (m) from each edge point to the nearest
    edge of another deck within MEDIAN_JOIN_M at about its height (PARAPET_COVER_DZ), else 0: a median between two
    carriageways' decks; and whether that deck carries the opposite traffic (both one-way, their chunks' "tdir").
    rb and context: [(ribbon, chunk)]; the context's pieces of the same deck (its fid: the deck going on in the tiles
    around) are not another deck (they had hidden every median at 0 m). skip: the indices of rb worked out elsewhere
    (None in their place: a chunk with its line's reach, _slab_reach); still edges for the others."""
    edges = []                      # (owner, points (k, 3), traffic vec (k, 2), centerline (k, 2))
    end_pts = {}
    for n, ((left, right, v, m, layer, z), c) in enumerate(rb):
        key = c.get("fid", ("own", n))
        tv = _travel_vec(left, right, c.get("tdir", 0))
        mid_ = 0.5 * (left + right)
        edges.append((key, np.c_[left, z], tv, mid_))
        edges.append((key, np.c_[right, z], tv, mid_))
        if len(mid_):
            end_pts.setdefault(key, []).extend([(float(mid_[0, 0]), float(mid_[0, 1]), float(z[0])),
                                                (float(mid_[-1, 0]), float(mid_[-1, 1]), float(z[-1]))])
    for k, ((left, right, v, m, layer, z), c) in enumerate(context):
        key = c.get("fid", ("ctx", k))
        tv = _travel_vec(left, right, c.get("tdir", 0))
        mid_ = 0.5 * (left + right)
        edges.append((key, np.c_[left, z], tv, mid_))
        edges.append((key, np.c_[right, z], tv, mid_))
        if len(mid_):
            end_pts.setdefault(key, []).extend([(float(mid_[0, 0]), float(mid_[0, 1]), float(z[0])),
                                                (float(mid_[-1, 0]), float(mid_[-1, 1]), float(z[-1]))])
    out = []
    for n, ((left, right, v, m, layer, z), c) in enumerate(rb):
        own = c.get("fid", ("own", n))
        mine = _travel_vec(left, right, c.get("tdir", 0))
        my_mid = 0.5 * (left + right)
        my_ends = end_pts.get(own, ())
        sh_by_owner = {}
        for o_key, o_ends in end_pts.items():
            if o_key == own:
                continue
            pts_sh = []
            for pa in my_ends:
                for pb in o_ends:
                    if abs(pa[2] - pb[2]) <= PARAPET_COVER_DZ and float(dnp.hypot(pa[0] - pb[0], pa[1] - pb[1])) <= JUNCTION_JOIN_M + 0.1:
                        pts_sh.append((0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])))
            if pts_sh:
                sh_by_owner[o_key] = pts_sh
        sides, opps, hit_owners, overs, step_sides, hard_sides = [], [], [], [], [], []
        for E, out_ in ((np.c_[left, z], left - right), (np.c_[right, z], right - left)):
            g = np.zeros(len(E))
            opp = np.zeros(len(E), bool)
            over = np.zeros(len(E), bool)
            stp = np.zeros(len(E), bool)
            hstp = np.zeros(len(E), bool)
            own_hit = [None] * len(E)
            tan = np.gradient(E[:, :2], axis=0) if len(E) > 1 else np.zeros((len(E), 2))
            tan = tan / np.maximum(dnp.hypot(tan[:, 0], tan[:, 1]), 1e-9)[:, None]
            out_ = out_ / np.maximum(dnp.hypot(out_[:, 0], out_[:, 1]), 1e-9)[:, None]
            for owner, O, tv, O_mid in edges:
                if owner == own or not len(O):
                    continue
                # (only near ones: a cheap box test first)
                if (O[:, 0].min() > E[:, 0].max() + MEDIAN_JOIN_M or O[:, 0].max() < E[:, 0].min() - MEDIAN_JOIN_M
                        or O[:, 1].min() > E[:, 1].max() + MEDIAN_JOIN_M
                        or O[:, 1].max() < E[:, 1].min() - MEDIAN_JOIN_M):
                    continue
                d = dnp.hypot(E[:, None, 0] - O[None, :, 0], E[:, None, 1] - O[None, :, 1])
                dz = np.abs(E[:, None, 2] - O[None, :, 2])
                d = np.where(dz < PARAPET_COVER_DZ, d, np.inf)
                j = d.argmin(1)
                dz_j = dz[np.arange(len(E)), j]
                d = d[np.arange(len(E)), j]
                # (beside, not behind or ahead: a deck going on from this one's end at a merge was a "median" growing
                # with the distance back to its end, the slab filled toward it and the parapet gone; the two ramps
                # merging on I-95 by the Middle Branch, 2026-10-31)
                # and outside this edge (another deck's edge over this one's slab, two merging roads side by side on
                # one deck: no gap)
                rel = O[j, :2] - E[:, :2]
                along = np.abs((rel * tan).sum(1))
                # (nor this edge's end on another's end when end-to-end; keep parallel side-by-side twin ends)
                ends = np.zeros(len(E), bool)
                for ei in (0, -1):
                    if (j[ei] == 0 or j[ei] == len(O) - 1) and float((rel[ei] * out_[ei]).sum()) <= 0.5 * float(d[ei]):
                        ends[ei] = True
                front = ((O_mid[j] - my_mid) * out_).sum(1) > 0.0
                near_sh = np.zeros(len(E), bool)
                if owner in sh_by_owner:
                    for vx, vy in sh_by_owner[owner]:
                        near_sh |= dnp.hypot(my_mid[:, 0] - vx, my_mid[:, 1] - vy) <= 30.0
                against = ((mine * tv[j]).sum(1) < -0.5) & front & ~near_sh
                # (opposite traffic over each other's slab still gets its median barrier between them)
                hit = ((d < MEDIAN_JOIN_M) & ((g == 0) | (d < g)) & (along <= np.maximum(MEDIAN_ALONG * d, MEDIAN_ALONG_M))
                       & (((rel * out_).sum(1) > -MEDIAN_INSIDE_M) | against) & ~ends)
                g = np.where(hit, np.maximum(d, 1e-3), g)
                opp = np.where(hit, against, opp)
                over = np.where(hit, (rel * out_).sum(1) < 0.0, over)     # (its edge over this slab: _opposite)
                stp = np.where(hit, dz_j > COP_TOL_M, stp)
                hstp = np.where(hit, dz_j > np.where(against, 0.30, 0.50), hstp)
                for idx in np.flatnonzero(hit):
                    own_hit[idx] = owner
            sides.append(g)
            opps.append(opp)
            hit_owners.append(own_hit)
            overs.append(over)
            step_sides.append(stp)
            hard_sides.append(hstp)
        # (an edge facing away from the other deck is near it too where the decks are narrow: only the nearer edge
        # of the two faces the median when both edges saw the same target deck; when facing different decks on left
        # and right, both medians are kept, #651)
        gl, gr = sides
        same_target = np.array([ol is not None and ol == or_ for ol, or_ in zip(hit_owners[0], hit_owners[1])])
        both = (gl > 0) & (gr > 0) & same_target
        gl = np.where(both & (gl > gr), 0.0, gl)
        gr = np.where(both & (gr >= sides[0]), 0.0, gr)
        gl, gr = _fill_short(gl, MEDIAN_FILL_PTS), _fill_short(gr, MEDIAN_FILL_PTS)
        if stepped_out is not None or hard_stepped_out is not None:
            sl_p = step_sides[0] & (gl > 0)
            sr_p = step_sides[1] & (gr > 0)
            hl_p = hard_sides[0] & (gl > 0)
            hr_p = hard_sides[1] & (gr > 0)
            if len(sl_p) >= 2:
                sl_p = (sl_p | np.r_[False, sl_p[:-1]] | np.r_[sl_p[1:], False]) & (gl > 0)
                hl_p = (hl_p | np.r_[False, hl_p[:-1]] | np.r_[hl_p[1:], False]) & (gl > 0)
            if len(sr_p) >= 2:
                sr_p = (sr_p | np.r_[False, sr_p[:-1]] | np.r_[sr_p[1:], False]) & (gr > 0)
                hr_p = (hr_p | np.r_[False, hr_p[:-1]] | np.r_[hr_p[1:], False]) & (gr > 0)
            if stepped_out is not None:
                stepped_out.append((sl_p, sr_p))
            if hard_stepped_out is not None:
                hard_stepped_out.append((hl_p, hr_p))
        if n in skip:
            out.append(None)
            continue
        out.append((gl, gr, opps[0] & (gl > 0), opps[1] & (gr > 0), overs[0] & (gl > 0), overs[1] & (gr > 0)))
    return out


# Opposite traffic either side of a median (a divided road's two carriageways on their decks): never one open slab,
# their traffic meeting across it with nothing between (the I-95 viaduct by the Middle Branch, joined where its two
# decks came within MEDIAN_JOIN_M; the aerial: two decks, a narrow gap). Up to MEDIAN_BARRIER_M apart the gap is
# filled and each deck's parapet stands at its middle (back to back: a median barrier); wider, each its own at its own
# edge, the gap open. The user, 2026-10-31.
MEDIAN_BARRIER_M = 4.0


REACH_SLOPE = 0.35      # m the slab's reach past its road (a median's fill, a nose) may change per m along its edge
REACH_STEP_M = 2.0      # m between the stations a deck part's reach is worked out at along its whole line (_slab_reach)
NOSE_WALK_PTS = 10      # stations a gore nose narrows over at most, in from its run's end (along a line: the reach a
                        # function of the line within a bounded distance, roads.REACH_WINDOW_M)


def _slab_reach(c, v, med, sl, sr, wide, left, right):
    """Per row of a deck ribbon (v: its texture coordinate along it) the slab's reach past the road's edge, before an
    exit union's (_sheet_max), whether a median covers the edge, and whether the edge is a gore nose's or a median
    barrier's (full barriers): (reach left, right, covered left, right, nose left, right). A drawn deck chunk with its
    part's reach along the whole line ("rch": roads._reach_tag, earthfast deck_reach) samples it at its rows, the
    flags at the nearest station: the same at a tile's cut in both tiles (seamprobe). Else from the chunk's own median
    gaps (med: _median_gaps' row), as before."""
    rc = c.get("rch")
    if rc:
        nodes = np.asarray(c["n"], np.float64)
        a = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(nodes[:, :2], axis=0).T))]
        s = dnp.interp(np.asarray(v, np.float64) * float(c.get("tl") or 10.0), a, np.asarray(rc["st"], np.float64))
        S = np.asarray(rc["s"], np.float64)
        rl = dnp.interp(s, S, np.asarray(rc["l"], np.float64))
        rr = dnp.interp(s, S, np.asarray(rc["r"], np.float64))
        j = np.clip(np.searchsorted(S, s), 1, len(S) - 1)
        j = np.where(s - S[j - 1] <= S[j] - s, j - 1, j)
        f = np.asarray(rc["f"], np.int64)[j]
        ml, mr = sl > 0, sr > 0         # (over an exit's union: no median there, _sheet_medians)
        return (rl, rr, (f & 1 > 0) & ~ml, (f & 2 > 0) & ~mr, (f & 4 > 0) & ~ml, (f & 8 > 0) & ~mr)
    if med is None:
        z_f = np.zeros(len(sl), np.float64)
        b_f = np.zeros(len(sl), bool)
        return (_reach(wide, z_f), _reach(wide, z_f), b_f, b_f, b_f, b_f)
    gl_, gr_, ol_, or_, vl_, vr_ = _sheet_medians(med, sl, sr)
    (xl, cl), (xr, cr_) = _opposite(gl_, ol_, *_noses(gl_), vl_), _opposite(gr_, or_, *_noses(gr_), vr_)
    return (_smooth_reach(_reach(wide, xl), left), _smooth_reach(_reach(wide, xr), right), cl, cr_,
            ((gl_ > 0) & ~cl & ~ol_) | (ol_ & (gl_ <= MEDIAN_BARRIER_M)),
            ((gr_ > 0) & ~cr_ & ~or_) | (or_ & (gr_ <= MEDIAN_BARRIER_M)))


def _slab_edges(r, c, med):
    """Unit left, the drawn slab top's edges, and per-side parapet cover and nose flags."""
    left, right, v, _, _, _ = r
    lat = left - right
    u = lat / np.maximum(dnp.hypot(lat[:, 0], lat[:, 1]), 1e-9)[:, None]
    wide = 0.0 if c.get("tunnel") else PARAPET_W
    sl, sr = _sheet_reach(c, left, right)
    rl, rr, cl, cr, nl, nr = _slab_reach(c, v, med, sl, sr, wide, left, right)
    rl, rr, cl, cr = _cop_reach(c, rl, rr, cl, cr)
    el = left + u * _sheet_max(rl, sl)[:, None]
    er = right - u * _sheet_max(rr, sr)[:, None]
    return u, el, er, (cl, cr), (nl, nr)


def _reach(wide, ext):
    """The slab's reach past the road's edge: at least wide, or ext where it is negative (a median barrier in the
    middle of two overlapping decks, _opposite)."""
    ext = np.asarray(ext, np.float64)
    return np.where(ext < 0.0, ext, np.maximum(wide, ext))


def _smooth_reach(ext, edge):
    """ext (per edge point the slab's reach past the road) with no change steeper than REACH_SLOPE along the edge
    (k, 2): only ever more (a fill ends in a wedge instead of a square end), never less (no hole). The fill to a
    median's middle came and went with the deck beside it, a 1.2-2.6 m notch each time (11 along Springfield's Old
    Keene Mill Road, deckedges.py 2026-10-31). Pure."""
    ext = np.asarray(ext, np.float64).copy()
    if len(ext) < 2:
        return ext
    ds = dnp.hypot(*np.diff(np.asarray(edge, np.float64)[:, :2], axis=0).T) * REACH_SLOPE
    for k in range(1, len(ext)):
        ext[k] = max(ext[k], ext[k - 1] - ds[k - 1])
    for k in range(len(ext) - 2, -1, -1):
        ext[k] = max(ext[k], ext[k + 1] - ds[k])
    return ext


def _opposite(g, opp, ext, cov, over=None):
    """(ext, cov) of _noses with the points facing opposite traffic (opp) made a median barrier or an open gap. Where
    the other deck's edge lies over this slab (over: the drawn carriageways overlap), the barrier stands in the
    middle of the overlap, ext negative (within the road's edge): at this one's edge it stood 1.7 m into the other
    carriageway's lanes (the S7's viaducts at Gdansk, GitHub #1025)."""
    ext, cov = ext.copy(), cov.copy()
    near = opp & (g > 0) & (g <= MEDIAN_BARRIER_M)
    far = opp & (g > MEDIAN_BARRIER_M)
    inside = near & over if over is not None else np.zeros(len(g), bool)
    ext = np.where(inside, -g / 2, np.where(near, g / 2 + 0.05, np.where(far, 0.0, ext)))
    cov = np.where(opp, False, cov)
    return ext, cov


MEDIAN_FILL_PTS = 8     # a median's run of points missing it between two that face it (this many or fewer) faces it too


def _fill_short(g, k):
    """g (per edge point the median gap, 0 none) with each run of zeros of k points or fewer between two nonzero
    points filled by the interpolation of its ends: an edge facing a median now and then missed it a point at a time
    and the slab's edge zigzagged, black teeth of the ground under the Four Level's 110 deck (Los Angeles, 2026-10-27)."""
    g = np.asarray(g, np.float64).copy()
    nz = np.flatnonzero(g > 0)
    if len(nz) < 2:
        return g
    for a, b in zip(nz[:-1], nz[1:]):
        if 1 < b - a <= k + 1:
            g[a + 1:b] = dnp.interp(np.arange(a + 1, b), [a, b], [g[a], g[b]])
    return g


def _parapet_cover(rb, context=()):
    """Per deck ribbon (left, right edge points) whether another deck's surface lies there (no parapet):
    earthfast.deck_edges_covered over every ribbon's centre line, its half width + PARAPET_W; Python else."""
    import fast
    out = []
    if not rb:
        return out
    pts, own, A, B, HW, OS, EN = [], [], [], [], [], [], []

    def square(k):                  # (its first and last segments end the deck square: earthfast's ends)
        e = np.zeros(k - 1, np.int64)
        if k > 1:
            e[0] |= 1
            e[-1] |= 2
        return e
    for n, ((left, right, v, m, layer, z), c) in enumerate(rb):
        lat = left - right
        u = lat / np.maximum(dnp.hypot(lat[:, 0], lat[:, 1]), 1e-9)[:, None]
        mid = (left + right) / 2
        hw = float(np.median(dnp.hypot(lat[:, 0], lat[:, 1]))) / 2 + PARAPET_W
        oid = hash(c.get("fid", n)) & 0x3FFFFFFF
        for e in (left + u * PARAPET_W / 2, right - u * PARAPET_W / 2):
            pts.append(np.c_[e, z])
            own.append(np.full(len(z), oid))
        A.append(np.c_[mid[:-1], z[:-1]])
        B.append(np.c_[mid[1:], z[1:]])
        HW.append(np.full(len(z) - 1, hw))
        OS.append(np.full(len(z) - 1, oid))
        EN.append(square(len(z)))
    for (left, right, v, m, layer, z), c in context:     # the decks around the tile: surfaces only
        lat = left - right
        mid = (left + right) / 2
        hw = float(np.median(dnp.hypot(lat[:, 0], lat[:, 1]))) / 2 + PARAPET_W
        oid = hash(c.get("fid", "ctx")) & 0x3FFFFFFF
        A.append(np.c_[mid[:-1], z[:-1]])
        B.append(np.c_[mid[1:], z[1:]])
        HW.append(np.full(len(z) - 1, hw))
        OS.append(np.full(len(z) - 1, oid))
        # (a ground road's end is no deck's: one meeting a deck's side at grade ends on its edge, the parapet open
        # there; square, they stood across a driveway at the JFX and one in Springfield, rampcheck.py)
        EN.append(square(len(z)) if c.get("deck") else np.zeros(max(len(z) - 1, 0), np.int64))
    P_, O_ = np.concatenate(pts), np.concatenate(own).astype(np.int64)
    A_, B_, H_, S_ = np.concatenate(A), np.concatenate(B), np.concatenate(HW), np.concatenate(OS).astype(np.int64)
    fast.require(122, "deck_edges_covered")
    cov = np.asarray(fast._ef.deck_edges_covered(np.ascontiguousarray(P_), O_, np.ascontiguousarray(A_),
                                                  np.ascontiguousarray(B_), H_, S_, PARAPET_COVER_DZ,
                                                  np.concatenate(EN)))
    k0 = 0
    for (left, right, v, m, layer, z), c in rb:
        k = len(z)
        out.append((cov[k0:k0 + k], cov[k0 + k:k0 + 2 * k]))
        k0 += 2 * k
    return out



def _open_face_runs(runs, roads, pads):
    """Open the free outline wherever an approach or junction pad occupies its height."""
    import fast
    import roads as roadsmod
    if not runs or (not roads and not len(pads)):
        return runs
    pts = np.concatenate([np.c_[r["edge"], r["z"]] for r in runs])
    blocked = np.zeros(len(pts), bool)
    if roads:
        starts, stops, widths = [], [], []
        for (left, right, _, _, _, z), ch in roads:
            mid = np.c_[(left + right) * 0.5, z]
            starts.append(mid[:-1])
            stops.append(mid[1:])
            if ch.get("deck"):
                # The taper can extend beyond the underlying carriageway.
                # Keep a barrier clear of both at a lane add or drop.
                half = dnp.hypot(*(left - right).T) * 0.5
                widths.append(np.maximum(np.minimum(half[:-1], half[1:]), ch["w"] * 0.5))
            else:
                widths.append(np.full(len(z) - 1, ch["w"] * 0.5 + PARAPET_W))
        half = np.concatenate(widths)
        segment = np.zeros(len(half), np.int64)
        blocked |= np.asarray(fast._ef.deck_edges_covered(
            pts, np.full(len(pts), -1, np.int64), np.concatenate(starts), np.concatenate(stops),
            half, segment, PARAPET_COVER_DZ, segment), bool)
    if len(pads):
        blocked |= roadsmod.pad_inside(pads, pts[:, :2], z=pts[:, 2])
    out, start = [], 0
    for run in runs:
        n = len(run["z"])
        free = ~blocked[start:start+n]
        start += n
        changes = np.flatnonzero(np.diff(np.r_[False, free, False])).reshape(-1, 2)
        for a, b in changes:
            if b - a < 2:
                continue
            piece = dict(run)
            for k in ("mid", "line", "edge", "inner", "z", "out"):
                piece[k] = run[k][a:b]
            piece["ends"] = list(run["ends"])
            if a:
                piece["ends"].append(piece["edge"][0])
            if b < n:
                piece["ends"].append(piece["edge"][-1])
            out.append(piece)
    return out


def _make_cover_strip(xy, z, hw, dz_lim, end_tol_m, meta=None, end_tol_hi=False):
    """Precompute segment geometry and XY bounds for a polyline cover strip."""
    xy = np.asarray(xy, np.float64)[:, :2]
    z = np.asarray(z, np.float64).reshape(-1)
    hw = np.asarray(hw, np.float64).reshape(-1)
    if len(xy) < 2 or len(z) != len(xy) or len(hw) != len(xy):
        return None
    if not (np.isfinite(xy).all() and np.isfinite(z).all() and np.isfinite(hw).all()):
        return None
    keep = np.r_[True, dnp.hypot(*np.diff(xy, axis=0).T) > 1e-6]
    if int(keep.sum()) < 2:
        return None
    xy, z, hw = xy[keep], z[keep], hw[keep]
    a_xy, b_xy = xy[:-1], xy[1:]
    ab_xy = b_xy - a_xy
    l2 = np.maximum((ab_xy * ab_xy).sum(axis=1), 1e-12)
    seg_len = np.sqrt(l2)
    tol_lo = end_tol_m
    tol_hi = end_tol_m if end_tol_hi is False else end_tol_hi
    max_tol = max(0.5 if tol_lo is None else float(tol_lo), 0.5 if tol_hi is None else float(tol_hi))
    pad = float(np.max(hw)) + max_tol + 0.05
    return (
        meta,
        a_xy,
        ab_xy,
        l2,
        seg_len,
        z[:-1],
        z[1:],
        hw[:-1],
        hw[1:],
        float(dz_lim),
        (tol_lo, tol_hi),
        xy.min(axis=0) - pad,
        xy.max(axis=0) + pad,
    )


def _strip_hits_points(pts_xy, pts_z, strip):
    """Return boolean mask (n,) of query points covered by `strip`, or None on bbox miss."""
    _meta, a_xy, ab_xy, l2, seg_len, z0, z1, hw0, hw1, dz_lim, end_tols, lo_xy, hi_xy = strip
    if (float(pts_xy[:, 0].max()) < float(lo_xy[0]) or float(pts_xy[:, 0].min()) > float(hi_xy[0])
            or float(pts_xy[:, 1].max()) < float(lo_xy[1]) or float(pts_xy[:, 1].min()) > float(hi_xy[1])):
        return None
    dx = pts_xy[:, None, 0] - a_xy[None, :, 0]
    dy = pts_xy[:, None, 1] - a_xy[None, :, 1]
    tu = (dx * ab_xy[None, :, 0] + dy * ab_xy[None, :, 1]) / l2[None, :]
    tc = np.clip(tu, 0.0, 1.0)
    px = a_xy[None, :, 0] + tc * ab_xy[None, :, 0]
    py = a_xy[None, :, 1] + tc * ab_xy[None, :, 1]
    d = dnp.hypot(pts_xy[:, None, 0] - px, pts_xy[:, None, 1] - py)
    z_at = z0[None, :] + tc * (z1 - z0)[None, :]
    hw_at = hw0[None, :] + tc * (hw1 - hw0)[None, :]
    ok = (d < hw_at) & (np.abs(pts_z[:, None] - z_at) < dz_lim)
    tol_lo, tol_hi = end_tols
    if tol_lo is not None:
        ok[:, 0] &= tu[:, 0] >= -float(tol_lo) / max(float(seg_len[0]), 1e-6)
    if tol_hi is not None:
        ok[:, -1] &= tu[:, -1] <= 1.0 + float(tol_hi) / max(float(seg_len[-1]), 1e-6)
    return ok.any(axis=1)


def _pad_wall_cover_strips(rb, cr_all, chunks, context, ground):
    """Build cover strips for masking pad[2] rim barriers across widened decks, sidewalks, and ground roads."""
    PAD_DECK_JOIN_M = 4.0
    strips = []
    dk_items = [
        ((left, right, z), c)
        for (left, right, _v, _m, _ly, z), c in list(rb) + list(cr_all)
        if z is not None and not c.get("tunnel") and not c.get("surface_ref") and len(left) >= 2
    ]
    raw_dks = [
        (c, np.asarray(c["n"], np.float64))
        for c in list(chunks) + list(context)
        if (c.get("deck") and not c.get("tunnel") and not c.get("rs_hide") and not c.get("noslab")
            and not c.get("surface_ref") and "n" in c and len(c["n"]) >= 2)
    ]
    dk_ends = []
    for (left, right, z), c in dk_items:
        mid = 0.5 * (left + right)
        dk_ends.append((c.get("fid"), mid[0], float(z[0]), mid[-1], float(z[-1])))
    for c, pts in raw_dks:
        if pts.ndim == 2 and pts.shape[1] >= 3:
            dk_ends.append((c.get("fid"), pts[0, :2], float(pts[0, 2]), pts[-1, :2], float(pts[-1, 2])))
    for idx_i, ((left, right, z), c) in enumerate(dk_items):
        mid = 0.5 * (left + right)
        nom_hw = 0.5 * float(c.get("w") or 0.0)
        hw = np.maximum(0.5 * dnp.hypot(*(left - right).T), nom_hw) + 0.04
        fid_i = c.get("fid")
        p0, z0_e, p1, z1_e = mid[0], float(z[0]), mid[-1], float(z[-1])
        join_lo = any(
            idx_j != idx_i and (fid_i is None or fid_j != fid_i)
            and ((float(dnp.hypot(*(p0 - q0))) <= PAD_DECK_JOIN_M and abs(z0_e - qz0) <= JUNCTION_JOIN_Z_M)
                 or (float(dnp.hypot(*(p0 - q1))) <= PAD_DECK_JOIN_M and abs(z0_e - qz1) <= JUNCTION_JOIN_Z_M))
            for idx_j, (fid_j, q0, qz0, q1, qz1) in enumerate(dk_ends)
        )
        join_hi = any(
            idx_j != idx_i and (fid_i is None or fid_j != fid_i)
            and ((float(dnp.hypot(*(p1 - q0))) <= PAD_DECK_JOIN_M and abs(z1_e - qz0) <= JUNCTION_JOIN_Z_M)
                 or (float(dnp.hypot(*(p1 - q1))) <= PAD_DECK_JOIN_M and abs(z1_e - qz1) <= JUNCTION_JOIN_Z_M))
            for idx_j, (fid_j, q0, qz0, q1, qz1) in enumerate(dk_ends)
        )
        st = _make_cover_strip(
            mid, z, hw, PARAPET_COVER_DZ,
            None if join_lo else 0.20,
            end_tol_hi=(None if join_hi else 0.20),
        )
        if st is not None:
            strips.append(st)
    for c in list(chunks) + list(context):
        if (not c.get("deck") or c.get("tunnel") or c.get("rs_hide") or c.get("noslab")
                or c.get("surface_ref") or "n" not in c):
            continue
        pts = np.asarray(c["n"], np.float64)
        w = float(c.get("w") or 0.0)
        if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] < 3 or w < 1.2:
            continue
        fid_c = c.get("fid")
        p0, z0_e, p1, z1_e = pts[0, :2], float(pts[0, 2]), pts[-1, :2], float(pts[-1, 2])
        join_lo = any(
            (fid_c is None or fid_j != fid_c)
            and ((float(dnp.hypot(*(p0 - q0))) <= PAD_DECK_JOIN_M and abs(z0_e - qz0) <= JUNCTION_JOIN_Z_M)
                 or (float(dnp.hypot(*(p0 - q1))) <= PAD_DECK_JOIN_M and abs(z0_e - qz1) <= JUNCTION_JOIN_Z_M))
            for fid_j, q0, qz0, q1, qz1 in dk_ends
        )
        join_hi = any(
            (fid_c is None or fid_j != fid_c)
            and ((float(dnp.hypot(*(p1 - q0))) <= PAD_DECK_JOIN_M and abs(z1_e - qz0) <= JUNCTION_JOIN_Z_M)
                 or (float(dnp.hypot(*(p1 - q1))) <= PAD_DECK_JOIN_M and abs(z1_e - qz1) <= JUNCTION_JOIN_Z_M))
            for fid_j, q0, qz0, q1, qz1 in dk_ends
        )
        st = _make_cover_strip(
            pts[:, :2], pts[:, 2], np.full(len(pts), 0.5 * w + 0.04, np.float64), PARAPET_COVER_DZ,
            None if join_lo else 0.20,
            end_tol_hi=(None if join_hi else 0.20),
        )
        if st is not None:
            strips.append(st)
    for c in list(chunks) + list(context) + list(ground):
        if (c.get("deck") or c.get("tunnel") or c.get("rs_hide") or c.get("noslab")
                or c.get("surface_ref") or c.get("tube_only") or c.get("drive") or "n" not in c):
            continue
        ly = layer_of(c)
        w = float(c.get("w") or 0.0)
        if ly not in ("base", "frontage") or w < 1.2:
            continue
        pts = np.asarray(c["n"], np.float64)
        if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] < 3:
            continue
        if w >= GROUND_COVER_MIN_W:
            hw = np.full(len(pts), 0.5 * w + 0.05, np.float64)
            end_tol = 0.65
        else:
            hw = np.full(len(pts), 0.5 * w + 0.04, np.float64)
            end_tol = 0.15
        st = _make_cover_strip(pts[:, :2], pts[:, 2], hw, PARAPET_COVER_DZ, end_tol)
        if st is not None:
            strips.append(st)
    return strips


def _open_pad_walls(walls, strips, field=None):
    """Mask/split pad[2] rim barrier runs where inner toes cross covered decks, sidewalks, or ground roads."""
    out = []
    for pts_raw, out_raw in walls:
        pts_w = np.asarray(pts_raw, np.float64)
        out_w = np.asarray(out_raw, np.float64)
        n = len(pts_w)
        if n < 2:
            continue
        edge_w = pts_w[:, :2] + out_w * JERSEY_HALF_W
        pz_w = field.at(pts_w[:, :2]) if field is not None else pts_w[:, 2] - PAD_DROP
        if not strips:
            out.append((pts_w, out_w, edge_w, pz_w, [tuple(edge_w[0]), tuple(edge_w[-1])]))
            continue
        blocked = np.zeros(n, bool)
        q_xy = pts_w[:, :2]
        m_xy = q_xy + out_w * (0.5 * JERSEY_HALF_W)
        for st in strips:
            hit = _strip_hits_points(q_xy, pz_w, st)
            if hit is not None:
                blocked |= hit
            if st[10] != (0.20, 0.20) and float(st[7][0]) < 3.0:
                hit_m = _strip_hits_points(m_xy, pz_w, st)
                if hit_m is not None:
                    blocked |= hit_m
        if not blocked.any():
            out.append((pts_w, out_w, edge_w, pz_w, [tuple(edge_w[0]), tuple(edge_w[-1])]))
            continue
        free = ~blocked
        changes = np.flatnonzero(np.diff(np.r_[False, free, False])).reshape(-1, 2)
        for a, b in changes:
            if b - a < 2:
                continue
            sub_edge = edge_w[a:b]
            sub_len = float(dnp.hypot(*np.diff(sub_edge, axis=0).T).sum())
            if a > 0 and b < n and sub_len < 2.0:
                continue
            if (a > 0 or b < n) and sub_len < 1.0:
                continue
            out.append((pts_w[a:b], out_w[a:b], sub_edge, pz_w[a:b], [tuple(sub_edge[0]), tuple(sub_edge[-1])]))
    return out


def _separate_opposing_nose_edges(runs, rb):
    """Pull back crossing nose=True median barrier outer edges so opposing jersey top caps never z-fight."""
    shifts = {}
    for r_idx, run in enumerate(runs):
        dk_idx = int(run.get("deck", -1))
        if not run.get("nose") or dk_idx < 0:
            continue
        ed = np.asarray(run["edge"], np.float64)
        z_r = np.asarray(run["z"], np.float64)
        out_r = np.asarray(run["out"], np.float64)
        n_pts = len(ed)
        if n_pts < 2:
            continue
        own_fid = rb[dk_idx][1].get("fid") if 0 <= dk_idx < len(rb) else None
        shift = np.zeros(n_pts, np.float64)
        for o_idx, other in enumerate(runs):
            if o_idx == r_idx:
                continue
            o_dk = int(other.get("deck", -1))
            if o_dk == dk_idx:
                continue
            o_fid = rb[o_dk][1].get("fid") if 0 <= o_dk < len(rb) else None
            if own_fid is not None and o_fid == own_fid:
                continue
            o_ed = np.asarray(other["edge"], np.float64)
            o_z = np.asarray(other["z"], np.float64)
            o_out = np.asarray(other["out"], np.float64)
            if len(o_ed) < 2:
                continue
            pad = JERSEY_HALF_W * 2.0
            if (float(ed[:, 0].max()) + pad < float(o_ed[:, 0].min())
                    or float(ed[:, 0].min()) - pad > float(o_ed[:, 0].max())
                    or float(ed[:, 1].max()) + pad < float(o_ed[:, 1].min())
                    or float(ed[:, 1].min()) - pad > float(o_ed[:, 1].max())):
                continue
            a, b = o_ed[:-1], o_ed[1:]
            ab = b - a
            seg_len = dnp.hypot(ab[:, 0], ab[:, 1])
            l2 = np.maximum(seg_len * seg_len, 1e-12)
            f = np.clip(((ed[:, None, :] - a[None, :, :]) * ab[None, :, :]).sum(axis=2) / l2[None, :], 0.0, 1.0)
            proj = a[None, :, :] + f[:, :, None] * ab[None, :, :]
            d_mat = dnp.hypot(ed[:, None, 0] - proj[:, :, 0], ed[:, None, 1] - proj[:, :, 1])
            jj = np.argmin(d_mat, axis=1)
            ii = np.arange(n_pts)
            d_best = d_mat[ii, jj]
            f_best = f[ii, jj]
            q_best = proj[ii, jj]
            o_z_best = o_z[jj] + f_best * (o_z[jj + 1] - o_z[jj])
            o_out_best = o_out[jj] + f_best[:, None] * (o_out[jj + 1] - o_out[jj])
            o_out_u = o_out_best / np.maximum(dnp.hypot(o_out_best[:, 0], o_out_best[:, 1]), 1e-9)[:, None]
            ab_u = ab[jj] / np.maximum(seg_len[jj], 1e-9)[:, None]
            long_off = np.abs(((ed - q_best) * ab_u).sum(axis=1))
            out_dot = (out_r * o_out_u).sum(axis=1)
            cross = ((ed - q_best) * out_r).sum(axis=1)
            opp_hit = (
                (d_best < JERSEY_HALF_W * 1.5)
                & (long_off < 0.25)
                & (np.abs(z_r - o_z_best) < JERSEY_H + 0.25)
                & (out_dot < -0.5)
                & (cross > -0.004)
            )
            if not opp_hit.any():
                continue
            other_moves = bool(other.get("nose") and o_dk >= 0)
            need = (0.5 * cross + 0.003) if other_moves else (cross + 0.006)
            shift = np.where(opp_hit, np.maximum(shift, np.clip(need, 0.0, JERSEY_HALF_W)), shift)
        if (shift > 0.0).any():
            shifts[r_idx] = (ed - shift[:, None] * out_r, out_r)
    if not shifts:
        return runs
    adjusted = []
    for r_idx, run in enumerate(runs):
        if r_idx not in shifts:
            adjusted.append(run)
            continue
        ed_new, out_r = shifts[r_idx]
        nr = dict(run)
        nr["edge"] = ed_new
        if "inner" in nr:
            nr["inner"] = ed_new - out_r * JERSEY_HALF_W
        adjusted.append(nr)
    return adjusted


def _trim_nose_parapet_runs(runs, rb, cr_all, chunks, context, ground, extra_edges=()):
    """Clip nose=True gore/median parapet stations that intrude onto ground roads, shoulders, sidewalks, or partner decks."""
    if not runs or not any(r.get("nose") and int(r.get("deck", -1)) >= 0 for r in runs):
        return runs
    runs = _separate_opposing_nose_edges(runs, rb)
    deck_strips = []
    for di, ((left, right, _v, _m, _ly, z), c) in enumerate(rb):
        if z is None or c.get("tunnel") or c.get("surface_ref") or len(left) < 2:
            continue
        mid = 0.5 * (left + right)
        hw = np.maximum(0.5 * dnp.hypot(*(left - right).T) - 0.02, 0.25)
        tv = _travel_vec(left, right, c.get("tdir", 0))
        st = _make_cover_strip(mid, z, hw, PARAPET_COVER_DZ, 0.15, meta=(c.get("fid"), di, tv, mid))
        if st is not None:
            deck_strips.append(st)
    for (left, right, _v, _m, _ly, z), c in cr_all:
        if z is None or c.get("tunnel") or c.get("surface_ref") or len(left) < 2:
            continue
        mid = 0.5 * (left + right)
        hw = np.maximum(0.5 * dnp.hypot(*(left - right).T) - 0.02, 0.25)
        tv = _travel_vec(left, right, c.get("tdir", 0))
        st = _make_cover_strip(mid, z, hw, PARAPET_COVER_DZ, 0.15, meta=(c.get("fid"), -1, tv, mid))
        if st is not None:
            deck_strips.append(st)

    surf_strips = []
    edge_strips = []
    for c in list(chunks) + list(context) + list(ground) + list(extra_edges):
        if (c.get("deck") or c.get("tunnel") or c.get("rs_hide") or c.get("noslab")
                or c.get("surface_ref") or c.get("tube_only") or c.get("drive") or "n" not in c):
            continue
        pts = np.asarray(c["n"], np.float64)
        if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] < 3:
            continue
        ly = layer_of(c)
        w = float(c.get("w") or 0.0)
        if ly in ("base", "frontage") and w >= 1.2:
            hw_val = (0.5 * w - 0.10) if w < GROUND_COVER_MIN_W else (0.5 * w - 0.02)
            st = _make_cover_strip(
                pts[:, :2], pts[:, 2], np.full(len(pts), max(hw_val, 0.25), np.float64),
                1.25, 0.25 if w >= GROUND_COVER_MIN_W else max(0.25, hw_val),
                meta=(bool(c.get("fixed")), c.get("fid"), w),
            )
            if st is not None:
                surf_strips.append(st)
        elif ly == "edge" and w >= 1.0:
            hw_val = max(0.25, 0.5 * w - 0.22)
            st = _make_cover_strip(
                pts[:, :2], pts[:, 2], np.full(len(pts), hw_val, np.float64), 1.20, None,
            )
            if st is not None:
                edge_strips.append(st)

    nose_indices = [idx for idx, r in enumerate(runs) if r.get("nose") and int(r.get("deck", -1)) >= 0]
    out = []
    for r_idx, run in enumerate(runs):
        dk_idx = int(run.get("deck", -1))
        if not run.get("nose") or dk_idx < 0:
            out.append(run)
            continue
        ed = np.asarray(run["edge"], np.float64)
        z_r = np.asarray(run["z"], np.float64)
        out_r = np.asarray(run["out"], np.float64)
        n_pts = len(ed)
        if n_pts < 2:
            continue
        own_fid = rb[dk_idx][1].get("fid") if 0 <= dk_idx < len(rb) else None
        own_tv = None
        own_mid = None
        if 0 <= dk_idx < len(rb):
            l_o, r_o = rb[dk_idx][0][0], rb[dk_idx][0][1]
            own_tv = _travel_vec(l_o, r_o, rb[dk_idx][1].get("tdir", 0))
            own_mid = 0.5 * (l_o + r_o)

        blocked = np.zeros(n_pts, bool)
        b_mid = ed - out_r * (0.5 * JERSEY_HALF_W)
        for st in edge_strips:
            hit = _strip_hits_points(ed, z_r, st)
            if hit is not None:
                blocked |= hit
            hit_em = _strip_hits_points(b_mid, z_r, st)
            if hit_em is not None:
                blocked |= hit_em
        for st in surf_strips:
            is_fixed, s_fid, s_w = st[0]
            if is_fixed and own_fid is not None and s_fid == own_fid and s_w >= GROUND_COVER_MIN_W:
                continue
            hit_e = _strip_hits_points(ed, z_r, st)
            if hit_e is not None:
                blocked |= hit_e
            if not (is_fixed and own_fid is not None and s_fid == own_fid):
                hit_m = _strip_hits_points(b_mid, z_r, st)
                if hit_m is not None:
                    blocked |= hit_m
        for st in deck_strips:
            s_fid, s_di, s_tv, s_mid = st[0]
            if s_di == dk_idx or (own_fid is not None and s_fid == own_fid):
                continue
            hit_d = _strip_hits_points(ed, z_r, st)
            hit_bm = _strip_hits_points(b_mid, z_r, st)
            cand = np.zeros(n_pts, bool)
            if hit_d is not None:
                cand |= hit_d
            if hit_bm is not None:
                cand |= hit_bm
            if not cand.any():
                continue
            if own_tv is not None and own_mid is not None and len(own_mid) >= 2 and len(s_mid) >= 2:
                c_idxs = np.flatnonzero(cand)
                q_c = ed[c_idxs]
                j_own = np.argmin(dnp.hypot(q_c[:, None, 0] - own_mid[None, :, 0],
                                            q_c[:, None, 1] - own_mid[None, :, 1]), axis=1)
                j_oth = np.argmin(dnp.hypot(q_c[:, None, 0] - s_mid[None, :, 0],
                                            q_c[:, None, 1] - s_mid[None, :, 1]), axis=1)
                dots = (own_tv[j_own] * s_tv[j_oth]).sum(axis=1)
                d_own, _ = _seg_nearest_z(q_c, own_mid, np.zeros(len(own_mid)))
                d_oth, _ = _seg_nearest_z(q_c, s_mid, np.zeros(len(s_mid)))
                keep_opp = (dots < -0.5) & (d_oth >= d_own - 0.15)
                cand[c_idxs[keep_opp]] = False
            blocked |= cand

        run_len_self = float(dnp.hypot(*np.diff(ed, axis=0).T).sum())
        for o_idx in nose_indices:
            if o_idx == r_idx:
                continue
            other = runs[o_idx]
            o_dk = int(other.get("deck", -1))
            if o_dk == dk_idx:
                continue
            o_fid = rb[o_dk][1].get("fid") if 0 <= o_dk < len(rb) else None
            if own_fid is not None and o_fid == own_fid:
                continue
            o_ed = np.asarray(other["edge"], np.float64)
            o_z = np.asarray(other["z"], np.float64)
            o_out = np.asarray(other["out"], np.float64)
            if len(o_ed) < 2:
                continue
            if (float(ed[:, 0].max()) + 0.5 < float(o_ed[:, 0].min())
                    or float(ed[:, 0].min()) - 0.5 > float(o_ed[:, 0].max())
                    or float(ed[:, 1].max()) + 0.5 < float(o_ed[:, 1].min())
                    or float(ed[:, 1].min()) - 0.5 > float(o_ed[:, 1].max())):
                continue
            o_len = float(dnp.hypot(*np.diff(o_ed, axis=0).T).sum())
            if (round(run_len_self, 4), -r_idx) > (round(o_len, 4), -o_idx):
                continue
            if own_tv is not None and 0 <= o_dk < len(rb):
                lo2, ro2 = rb[o_dk][0][0], rb[o_dk][0][1]
                otv = _travel_vec(lo2, ro2, rb[o_dk][1].get("tdir", 0))
                if len(own_tv) and len(otv) and float((own_tv.mean(axis=0) * otv.mean(axis=0)).sum()) < -0.35:
                    continue
            d_mat = dnp.hypot(ed[:, None, 0] - o_ed[None, :, 0], ed[:, None, 1] - o_ed[None, :, 1])
            jj = np.argmin(d_mat, axis=1)
            ii = np.arange(n_pts)
            d_near = d_mat[ii, jj]
            dz_near = np.abs(z_r - o_z[jj])
            out_dot = (out_r * o_out[jj]).sum(axis=1)
            rel_proj = ((o_ed[jj] - ed) * out_r).sum(axis=1)
            blocked |= (d_near < JERSEY_HALF_W - 0.03) & (dz_near < PARAPET_COVER_DZ) & (out_dot < -0.25) & (rel_proj < -0.04)

        if not blocked.any():
            out.append(run)
            continue
        free = ~blocked
        changes = np.flatnonzero(np.diff(np.r_[False, free, False])).reshape(-1, 2)
        for a, b in changes:
            if b - a < 2:
                continue
            sub_edge = ed[a:b]
            sub_len = float(dnp.hypot(*np.diff(sub_edge, axis=0).T).sum())
            if a > 0 and b < n_pts and sub_len < 2.0:
                continue
            if (a > 0 or b < n_pts) and sub_len < 1.0:
                continue
            piece = dict(run)
            for k in ("mid", "line", "edge", "inner", "z", "out", "v"):
                if k in run:
                    piece[k] = run[k][a:b]
            ends_p = list(run["ends"])
            if a > 0:
                ends_p.append(tuple(piece["mid"][0]))
            if b < n_pts:
                ends_p.append(tuple(piece["mid"][-1]))
            piece["ends"] = ends_p
            out.append(piece)
    return out


def parapet_runs(chunks, context=(), _rb=None, ground=(), pads=(), extra_edges=()):
    """Actual generated bridge parapets as XY centre lines plus the mesh geometry.

    Uses the same coverage masks, edge offsets, tunnel exclusion, and minimum-run rule as deck().
    _rb lets deck() share its already-computed ribbons. Returned dictionaries are ordered by deck
    chunk and edge, and include the points deck() uses verbatim.
    """
    if _rb is None and pads and isinstance(chunks, list) and not any(c.get("rs_face") for c in chunks):
        import roads
        chunks[:] = roads.clip_marks_outside_pads(chunks, pads, ground=ground)
    raw_edges = list(extra_edges) + [c for c in _shown(chunks) + _shown(context) if layer_of(c) == "edge"]
    chunks, context = _slab_chunks(_shown(chunks)), _slab_chunks(_shown(context))
    junctions = _junction_surfaces(chunks, context, ground=ground)
    if _rb is None:
        chunks, context = _smooth_steep_kinked_deck_chunks(chunks, context, junction_fids=junctions, ground=ground)
    cr_all = [(r, c) for r, c in ribbon_pairs(list(context)) if r[5] is not None]
    if _rb is None:
        dch = [c for c in chunks if c.get("deck")]
        rb_in = _weld_collinear_deck_ribbons([(r, c) for r, c in ribbon_pairs(dch) if r[5] is not None], junctions)
        rb = trim_overlaps(rb_in, cr_all, junctions, coplanar=_coplanar_decks(), min_dz=TRIM_DZ[0])
        rb, _ = _trim_parallel_deck_over_ground(rb, ground)
        rb = _weld_collinear_deck_ribbons(rb, junctions)
    else:
        rb = _rb
    face_runs = [dict(run, deck=-1-i) for i, c in enumerate(chunks) for run in c.get("deck_runs", ())]
    if not rb and not face_runs:
        return []
    approaches = _ground_carriageways(list(chunks) + list(ground))
    if face_runs:
        face_runs = _open_face_runs(face_runs, approaches + rb + cr_all, pads)
    if not rb:
        return face_runs
    cr = [r for r in ribbons(list(context)) if r[5] is not None]
    cov_ctx = [(r, c) for r, c in zip(cr, context)] + approaches
    covered = _parapet_cover([(r, c) for r, c in rb], cov_ctx)
    g_items = [x for x in cov_ctx if not x[1].get("deck")]
    ground_cov = _parapet_cover([(r, c) for r, c in rb], g_items) if g_items else None
    stepped_medians = []
    hard_stepped = []
    medians = _median_gaps([(r, c) for r, c in rb],
                           [(r, c) for r, c in zip(ribbons(list(context)), context)
                            if r[5] is not None and not c.get("tunnel")],
                           skip={n for n, (_r, c) in enumerate(rb) if c.get("rch") or c.get("tunnel")},
                           stepped_out=stepped_medians,
                           hard_stepped_out=hard_stepped)
    gr_corrs = _ground_corridors(ground)
    out = face_runs
    for n, (r, c) in enumerate(rb):
        left, right, v, _m, _layer, z = r
        if c.get("surface_ref") or c.get("tunnel"):       # deck() draws the tunnel floor without parapets
            continue
        lat = left - right
        u = lat / np.maximum(dnp.hypot(lat[:, 0], lat[:, 1]), 1e-9)[:, None]
        wide = 0.0 if c.get("tunnel") else PARAPET_W
        sl, sr = _sheet_reach(c, left, right)
        rl, rr, cl, cr_, nl, nr = _slab_reach(c, v, medians[n], sl, sr, wide, left, right)
        rl, rr, cl, cr_ = _cop_reach(c, rl, rr, cl, cr_)
        covered[n] = (covered[n][0] | cl, covered[n][1] | cr_)
        nose = (nl, nr)
        if stepped_medians and stepped_medians[n] is not None:
            rl, rr, sl, sr = _apply_stepped_median_reach(
                c, left, right, u, z, rl, rr, sl, sr, wide, stepped_medians[n],
                hard_stepped[n] if hard_stepped else None, gr_corrs,
            )
        if len(pads):               # (none inside a junction pad: roads.deck_pads)
            import roads as _roads
            covered[n] = (covered[n][0] | _roads.pad_inside(pads, left, z=z),
                          covered[n][1] | _roads.pad_inside(pads, right, z=z))
        el = left + u * _sheet_max(rl, sl)[:, None]
        er = right - u * _sheet_max(rr, sr)[:, None]
        if gr_corrs and not c.get("tunnel"):
            el, er = _clamp_deck_reach_over_ground(left, right, el, er, z, gr_corrs, dd=c.get("dd"))
        if not c.get("tunnel"):
            el, er = _clamp_deck_reach_over_lower_decks(left, right, el, er, z, list(rb) + list(cr_all),
                                                         dd=c.get("dd"), self_fid=c.get("fid"))
            el, er = _smooth_trimmed_abut_notch(el, er)
        k = len(z)
        for side_i, (sgn, edge, inner, cov, nz) in enumerate((
            (1, el, left, covered[n][0], nose[0]),
            (-1, er, right, covered[n][1], nose[1]),
        )):
            g_cov = ground_cov[n][side_i] if ground_cov is not None else None
            i = 0
            while i < k:
                if cov[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < k and not cov[j + 1]:
                    j += 1
                a, b = i, j
                grown = False
                if a == b and k > 1 and c.get("rch"):
                    # (a free row alone on a cut at the tile's edge, the next one covered: the parapet goes on to that
                    # row, as it goes on to the cut in the other tile; dropped, the other tile's ended on the cut, its
                    # part's reach the same in both but the rows its cover changes between not: seamprobe, Fort Pitt)
                    # (full height to it, no end taper there: the other tile's run is full height at the cut)
                    # (never grow onto a point already covered by a ground carriageway crossing the approach)
                    if a == 0 and c.get("ct0") is not None and (g_cov is None or not g_cov[1]):
                        b, grown = 1, True
                    elif a == k - 1 and c.get("ct1") is not None and (g_cov is None or not g_cov[k - 2]):
                        a, grown = k - 2, True
                run_len = float(dnp.hypot(*np.diff(edge[a:b + 1], axis=0).T).sum()) if b > a else 0.0
                # Drop short isolated median pockets and isolated sub-2 m edge stubs not cut at a tile seam.
                is_isolated_median = bool(a > 0 and b < k - 1 and not grown and nz[a:b + 1].any())
                is_short_stub = bool(a == 0 and b == k - 1 and c.get("ct0") is None and c.get("ct1") is None and run_len < 2.0)
                if b > a and (run_len >= PARAPET_MIN_M or a == 0 or b == k - 1) and not (is_isolated_median and run_len < 14.0) and not is_short_stub:
                    sl = slice(a, b + 1)
                    edge_run, inner_run = edge[sl], inner[sl]
                    mid_ = (left + right) / 2
                    ends = list(c.get("abut") or [])
                    if a > 0 and not grown:                         # the run stops there (a gap, a gore)
                        ends.append(tuple(mid_[a]))
                    if b < k - 1 and not grown:
                        ends.append(tuple(mid_[b]))
                    out.append({
                        "mid": mid_[sl],
                        "ends": ends,
                        "deck": n,
                        "line": (edge_run + inner_run) * 0.5,
                        "edge": edge_run,
                        "inner": inner_run,
                        "z": junctions[c['fid']].at(edge_run) if c.get('fid') in junctions else
                        (tilted(left, right, z, _bank_rows(c, k), edge)[sl] if _bank_rows(c, k) is not None
                         else z[sl]),
                        "v": v[sl],
                        "out": u[sl] * sgn,
                        "nose": bool(nz[sl].any()),     # (a gore nose's: a full barrier, never the low curb)
                    })
                i = j + 1
    return [_de_loop_parapet_run(p) for p in _trim_nose_parapet_runs(out, rb, cr_all, chunks, context, ground, extra_edges=raw_edges)]


def _fit_column_dims(ht, hn, h_col):
    """Bound column half-dims (ht, hn) so d_max <= 2.15 m, d_min >= 0.40 m, and slenderness stays in [1.48, 26.5]
    (or transition ultra-tall >38 m shafts to aspect >= 2.45 blade piers)."""
    h_col = float(h_col)
    if h_col < 0.45:
        return None
    ht, hn = float(ht), float(hn)
    if h_col > 38.0:
        ht_b = max(0.72, h_col / 48.0)
        return ht_b, 2.45 * ht_b
    diag = 2.0 * float(dnp.hypot(ht, hn))
    d_max_lim = min(2.15, max(0.56, h_col / 1.48))
    if diag > d_max_lim and diag > 1e-6:
        sc = d_max_lim / diag
        ht *= sc
        hn *= sc
    d_min_req = max(0.40, h_col / 26.5)
    cur_min = 2.0 * min(ht, hn)
    if cur_min < d_min_req and cur_min > 1e-6:
        sc_up = d_min_req / cur_min
        ht *= sc_up
        hn *= sc_up
        diag2 = 2.0 * float(dnp.hypot(ht, hn))
        if diag2 > 2.22:
            ht = hn = 0.5 * d_min_req
            if 2.0 * float(dnp.hypot(ht, hn)) > 2.22:
                ht_b = max(0.72, h_col / 48.0)
                return ht_b, 2.45 * ht_b
    return ht, hn


def _pier(p, origin, P, T, UV, M, mat):
    """One pier (roads.pier_sites) appended to P, T, UV, M: a tapered wall with a cap under the girders, or for a deck
    wider than PIER_BENT_W a bent: square columns under a cap beam."""
    x, y, ux, uy, zt, zb, width = p[:7]
    if (float(zt) - float(zb)) < 1.40:
        return
    thick = p[7] if len(p) > 7 else None        # a truss's anchor pier: one solid wall this thick, the truss's width
    tag = p[8] if len(p) > 8 and isinstance(p[8], tuple) and p[8] else None
    median = tag if tag is not None and tag[0] == "median" else None
    pinfo = _portal_columns(p)
    if pinfo is False:
        return
    t = np.array([ux, uy])
    nrm = np.array([-uy, ux])
    c = np.array([x, y])
    boxes = []                                  # (centre, half along t, half across, z0, z1, widen per m down)
    cap_w = max(width / 2 - 0.15, 1.5)
    if pinfo is not None:
        _z_road, left_c, right_c, cap_bot = pinfo
        c_dim = _fit_column_dims(PIER_COLUMN_DRAWN / 2, PIER_COLUMN_DRAWN / 2, cap_bot - zb)
        if c_dim is None:
            return
        ht_c, hn_c = c_dim
        c_dk = c + nrm * _portal_deck_off(p)
        mid_lat = 0.5 * (left_c + right_c)
        cap_half = min(12.4, 0.5 * (right_c - left_c) + min(hn_c, PIER_COLUMN_DRAWN / 2))
        boxes.append((c_dk + nrm * mid_lat, PIER_SHAFT_T / 2 + 0.15, cap_half, cap_bot, zt, 0.0))
        for lat in (left_c, right_c):
            boxes.append((c_dk + nrm * lat, ht_c, hn_c, zb, cap_bot, 0.0))
    elif median is not None:
        ht, hn = float(median[1]), float(median[2])
        offs = median[3] if len(median) > 3 else (0.0,)
        cap_h = PIER_CAP_H if zt - zb >= 3.0 else min(PIER_CAP_H, 0.35 * max(zt - zb, 0.2))
        cap_bot = zt - cap_h
        c_dim = _fit_column_dims(ht, hn, cap_bot - zb)
        if c_dim is None:
            return
        ht_c, hn_c = c_dim
        boxes.append((c, max(min(ht_c, 0.85) + 0.15, PIER_SHAFT_T / 2 + 0.15), cap_w, cap_bot, zt, 0.0))
        for lat in offs:
            boxes.append((c + nrm * float(lat), ht_c, hn_c, zb, cap_bot, 0.0))
    elif thick is not None:
        h_th = max(float(zt) - float(zb), 0.0)
        grow_th = PIER_TAPER * h_th
        if float(width) < 2.10:
            c_dim = _fit_column_dims(float(thick) / 2, float(width) / 2, h_th)
            if c_dim is not None:
                boxes.append((c, c_dim[0], c_dim[1], zb, zt, 0.0))
        else:
            ht_th = float(thick) / 2
            if h_th >= 2.0 and (float(width) + 2.0 * grow_th) / max(float(thick) + grow_th, 1e-6) < 2.40:
                ht_th = min(ht_th, max(0.36, (float(width) + 2.0 * grow_th) / 4.90 - 0.5 * grow_th))
            boxes.append((c, ht_th, width / 2, zb, zt, PIER_TAPER))
    else:
        h_clear = max(float(zt) - float(zb) - FOOTING_M, 0.0)
        cap_h = PIER_CAP_H if h_clear >= 3.5 else min(PIER_CAP_H, max(0.55, 0.35 * h_clear))
        boxes.append((c, PIER_SHAFT_T / 2 + 0.15, cap_w, zt - cap_h, zt, 0.0))
    if pinfo is not None or median is not None or thick is not None:
        pass
    elif width > PIER_BENT_W:
        h_sh = max((float(zt) - cap_h) - float(zb), 0.0)
        c_dim = _fit_column_dims(PIER_COLUMN_DRAWN / 2, PIER_COLUMN_DRAWN / 2, h_sh)
        if c_dim is None:
            return
        ht_c, hn_c = c_dim
        inset = max(1.8, 1.0 + hn_c)
        span_c = max(0.0, width / 2 - inset)
        nc = max(2, int(round(width / 9.0)))
        for off in np.linspace(-span_c, span_c, nc):
            boxes.append((c + nrm * off, ht_c, hn_c, zb, zt - cap_h, 0.0))
    else:
        h_sh = max((float(zt) - cap_h) - float(zb), 0.0)
        if h_sh < 0.45:
            return
        pw = float(np.clip(0.42 * width, 1.4, 5.5))
        grow_w = PIER_TAPER * h_sh
        if pw < 2.10:
            c_dim = _fit_column_dims(min(0.65, 0.25 * pw), min(0.65, 0.25 * pw), h_sh)
            if c_dim is not None:
                boxes.append((c, c_dim[0], c_dim[1], zb, zt - cap_h, 0.0))
        else:
            ht_sh = min(PIER_SHAFT_T / 2, max(0.36, (pw + 2.0 * grow_w) / 4.90 - 0.5 * grow_w))
            boxes.append((c, ht_sh, 0.5 * pw, zb, zt - cap_h, PIER_TAPER))
    for idx_b, (cc, ht, hn, z0, z1, taper) in enumerate(boxes):
        grow = taper * max(z1 - z0, 0.0)
        top = [cc + t * a * ht + nrm * b * hn for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        bot = [cc + t * a * (ht + grow * 0.5) + nrm * b * (hn + grow) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        nv = sum(len(a) for a in P)
        V = np.array([[*q, z1] for q in top] + [[*q, z0] for q in bot]) - np.asarray(origin, np.float64)
        P.append(V)
        UV.append(np.c_[np.r_[0, 1, 0, 1, 0, 1, 0, 1] * 0.25, np.r_[0, 0, 0, 0, 1, 1, 1, 1] * (z1 - z0) / 8.0])
        tri = []
        for i in range(4):                      # sides (outward: the corners go counter-clockwise from above)
            a, b = i, (i + 1) % 4
            tri += [(a, b + 4, b), (a, a + 4, b + 4)]
        covered_top = z1 < float(zt) - 0.05 and any(
            idx_c != idx_b
            and abs(float(z1) - float(cz0)) <= 1e-4
            and abs(float(dnp.dot(cc - ccc, t))) + ht <= cht + 1e-4
            and abs(float(dnp.dot(cc - ccc, nrm))) + hn <= chn + 1e-4
            for idx_c, (ccc, cht, chn, cz0, _cz1, _ct) in enumerate(boxes)
        )
        if not covered_top:
            tri += [(0, 1, 2), (0, 2, 3)]       # top
        if float(z0) > float(zb) + 0.05:
            tri += [(4, 6, 5), (4, 7, 6)]       # bottom soffit of elevated pier cap / crosshead
        tri = np.array(tri, np.int64)
        # outward winding: check one side's normal against the outward direction, flip all if wrong
        Vn = V[tri]
        nrm_ = np.cross(Vn[:, 1] - Vn[:, 0], Vn[:, 2] - Vn[:, 0])
        cen = V.mean(0)
        flip = (nrm_ * (Vn.mean(1) - cen)).sum(1) < 0
        tri[flip] = tri[flip][:, ::-1]
        T.append(tri + nv)
        M.append(np.full(len(tri), mat))


TUNNEL_SHOULDER = 1.2      # m of concrete floor between the road's edge and the wall
TUNNEL_WALL_H = 4.6        # m of upright wall before the vault
TUNNEL_H = 6.8             # m from the floor to the vault's top
TUBE_KERB_M = 0.2          # m the shoulders of the one tube round a row of bores stand over its floor (tunnel(): the chunk's "row")
PORTAL_FRAME = 6.0         # m of portal face around the opening (hides the terrain hole's 2 m steps)
TUNNEL_SIDE = DECK_SIDE    # the tube's concrete (portal faces) ...
TUNNEL_INNER = "bne_tunnel_inner"   # ... and inside a full tube darker (tunnel.materials.json): lit by the sky as the
                            # engine lights it, the Caldecott's tube was as bright as the day outside (its photos:
                            # dark, lit by its lamps, 2026-10-18)
TUNNEL_STONE = "bne_tunnel_stone"  # a low arch's portal faces and the retaining walls: grey coursed rubble (Central
                                    # Park's transverse walls and arches; the buildings' pale dressed stone read as
                                    # concrete, 2026-10-17)
TUNNEL_STONE_IN = "bne_tunnel_stone_in"   # the same stone darker: a low arch's vault (in its shade)
PORTAL_COLLAR = "bne_portal_collar"   # a portal's collar round the opening: fair-faced / painted concrete, lighter than
                                      # its headwall (Loibl's white ring in a stone wall, Laerdal's pale hood in the
                                      # slope; Mapillary 2026-11-12)
TUNNEL_SOIL = "bne_tunnel_soil"     # grass on the ground over the masonry: a retaining wall's top behind its coping,
                                    # a low arch's top (stone slabs on the grass, the user 2026-10-17: "blend the
                                    # stone and terrain better")
WALL_SCREE = "bne_wall_scree"       # ... a mountain pass road's: rocky ground (the terrain's bngEarthGroundRock detail)
SCREE_UV_M = 2.0           # m per repeat of the scree (bngEarthGroundRock's detail size)
SOIL_UV_M = 1.0            # m per repeat of the grass (the terrain's detail texture: bngEarthGroundGrass, size 1)
WALL_COPING_M = 0.5        # m of a retaining wall's top in stone (its coping), the rest of it soil
WALL_SKIRT_M = 2.0         # m a retaining wall's back reaches down from its top
STONE_UV_M = 3.0           # m per repeat of the stone on a low arch
CONCRETE_UV_M = 4.0        # m per repeat of the concrete (as a tunnel's)
LOW_PORTAL_UP = 1.4        # m a low arch's portal face reaches over the vault (to the ground over it) ...
LOW_PORTAL_SIDE = 3.0      # ... and beside the opening
LOW_RISE = 0.4             # a low arch's vault rises this share of its height from its walls (a segmental arch)
BOX_HAUNCH_M = 0.5         # m a cut-and-cover box's corner haunch reaches into its roof and walls
ARCH_CAP_OVER = 0.75       # m a low arch's top lies over its vault (roads.ARCH_SOIL_MIN of soil there, + a little)
LOW_CAP_MIN = 1.0          # m: a stone top shorter than this (a road just behind the face) is left out
LOW_CAP_M = 7.0            # m a low arch's stone top runs back from its portal face over the mouth: the terrain there
                           # dips to the floor and is cut away (roads.arch_raise, LOW_HOLE_M + LOW_HOLE_STEP): from
                           # above a row of dark terrain teeth behind the face (79th Street Transverse, 2026-10-17)
TUNNEL_OVERLAP = 0.25      # m a tube piece reaches past a tile edge
TUNNEL_LIGHT = "bne_tunnel_light"   # the lamps' emissive material (levels/beamng_earth/art/shapes/beamngEarth)
TUNNEL_LAMP_EVERY = 6.0    # m between the lamp fixtures along each wall ...
TUNNEL_LAMP_L = 1.2        # ... each this long, ...
TUNNEL_LAMP_W = 0.3        # ... this tall, ...
TUNNEL_LAMP_DROP = 0.25    # ... its middle this far under the wall's top, ...
TUNNEL_LAMP_IN = 0.08      # ... this far in from the wall


def _tunnel_section(hw, th=TUNNEL_H, low=False, box=False):
    """The tube's cross-section from the left road edge's floor over the vault to the right one: (lateral offset
    from the centre line, positive = left; height over the floor) for half-width hw (centre to wall) and a vault
    th over the floor (its walls in proportion). low: a park arch's segmental vault, a shallow circular arc rising
    LOW_RISE of th from its walls (Central Park's transverse arches). box: a cut-and-cover box, its roof flat at th
    with a haunch BOX_HAUNCH_M into each upper corner (a major road's low tube: Perth's Northbridge, Washington's
    I-395 and Paris's Porte d'Italie mouths are rectangular, not arches, 2026-11-12)."""
    if box:
        hn_lim = 0.20 if th < 3.85 else BOX_HAUNCH_M
        hn = min(hn_lim, 0.25 * th, 0.25 * hw)
        top_xs = np.linspace(hw - hn, -hw + hn, 5)
        vault = [(hw, th - hn)] + [(float(tx), th) for tx in top_xs] + [(-hw, th - hn)]
    elif low:
        wall = th * (1.0 - LOW_RISE)
        if th < 4.95:
            wall = max(wall, min(th - 0.12, 3.38))
        elif hw > 6.5:
            wall = max(wall, min(th - 0.25, 0.66 * th))
        rise = th - wall
        r = (hw * hw + rise * rise) / (2 * rise)
        a0 = dmath.asin(min(1.0, hw / r))
        vault = [(r * dmath.sin(a), th - r + r * dmath.cos(a)) for a in np.linspace(a0, -a0, 9)]
    else:
        wall = TUNNEL_WALL_H * th / TUNNEL_H
        vault = [(dnp.cos(a) * hw, wall + dnp.sin(a) * (th - wall))
                 for a in np.linspace(0.0, np.pi, 9)]
    return np.array([(hw - TUNNEL_SHOULDER, 0.0), (hw, 0.0)] + vault + [(-hw, 0.0), (-hw + TUNNEL_SHOULDER, 0.0)],
                    np.float64)


WALL_THICK_M = 2.4         # a retaining wall's top: over the grading's flat strip behind it (grading.WALL_FLAT_M)


def _smooth_wall_face(b, tw, thick):
    """Smooth coarse 1 m lateral quantization notches along +tw for non-parapet retaining walls,
    preserving endpoints, back terrain line, and smooth curves (WallSolidTest)."""
    k = len(b)
    if k < 4:
        return b, thick
    b = b.copy()
    thick = thick.copy()
    for _pass in range(6):
        for i in range(1, k - 1):
            if float(dnp.matmul(tw[i - 1], tw[i + 1])) < 0.85:
                continue
            h0 = float(dnp.hypot(*(b[i] - b[i - 1])))
            h1 = float(dnp.hypot(*(b[i + 1] - b[i])))
            if h0 < 1e-6 or h1 < 1e-6:
                continue
            ta = h0 / (h0 + h1)
            mid = (1.0 - ta) * b[i - 1] + ta * b[i + 1]
            scurv = -0.5 * ta * (1.0 - ta) * float(dnp.matmul(tw[i + 1] - tw[i - 1], b[i + 1] - b[i - 1]))
            err = float(dnp.matmul(mid - b[i], tw[i])) - scurv
            if 0.02 < err <= 1.2:
                b[i] = b[i] + err * tw[i]
                thick[i] += err
    return b, thick


def _retaining_walls(walls, origin, P, T, UV, M, nv, bore_envs=(), road_envs=()):
    """roads.retaining_walls' walls as stone (material index 2): the face toward the road, the top, the ends;
    appended to P, T, UV, M. Returns the new vertex count."""
    for w in walls:
        p_wall_start = len(P)
        t_wall_start = len(T)
        b = np.asarray(w["base"], np.float64)
        top, foot, tw = np.asarray(w["top"]), np.asarray(w["foot"]), np.asarray(w["toward"], np.float64)
        k = len(b)
        if k < 2:
            continue
        thick = np.asarray(w.get("thick", np.full(k, WALL_THICK_M)), np.float64)    # (roads.retaining_walls)
        face_m, face_uv = (0, CONCRETE_UV_M) if w.get("concrete") else (2, STONE_UV_M)  # (a major road's: concrete)
        back = b - tw * thick[:, None]
        if not w.get("parapet") and k >= 4:
            b, thick = _smooth_wall_face(b, tw, thick)
        s = np.concatenate(([0.0], np.cumsum(dnp.hypot(*np.diff(b, axis=0).T))))
        # (its top behind the coping up to the ground at its back edge: roads.retaining_walls' back_top)
        btop = np.maximum(np.asarray(w.get("back_top", top), np.float64), top)
        face_lo = np.c_[b, foot] - origin
        face_hi = np.c_[b, top] - origin
        back_hi = np.c_[back, btop] - origin
        cop = np.minimum(WALL_COPING_M, thick)
        cop_hi = np.c_[b - tw * cop[:, None], top] - origin
        quads = [(face_lo, face_hi, foot, top, face_m), (face_hi, cop_hi, None, float(np.mean(cop)), face_m)]
        if (thick > cop + 0.01).any():          # the soil behind the coping (a parapet is all stone)
            # Concrete urban walls keep concrete tops; rural walls use stone with scree/grass behind coping.
            top_m = face_m if w.get("concrete") else (6 if w.get("mountain") else 4)
            quads.append((cop_hi, back_hi, None, float(np.mean(thick - cop)), top_m))
        if w.get("parapet"):                    # a parapet's back, seen from the valley
            bot = foot
        else:                                   # a retaining wall's back: down into the ground behind it (where the
            bot = btop - WALL_SKIRT_M           # ground there lies lower, its edge was open, seen from above)
        back_lo = np.c_[back, bot] - origin
        quads.append((back_lo, back_hi, bot, btop, face_m))
        # its underside, from the back's bottom to the face's foot: a closed solid (2026-10-27: no face of it open,
        # its ends one-sided caps of its section; every edge shared by two faces, test_shortdecks.WallSolidTest)
        quads.append((back_lo, face_lo, None, float(np.mean(thick)), face_m))
        for qi, (lo_, hi_, vlo, vhi, mat) in enumerate(quads):
            P.append(np.concatenate([lo_, hi_]))
            if vlo is not None:
                UV.append(np.column_stack((np.concatenate((s, s)) / face_uv, np.concatenate((vlo, vhi)) / face_uv)))
            else:
                sc = SOIL_UV_M if mat == 4 else (SCREE_UV_M if mat == 6 else face_uv)
                UV.append(np.column_stack((np.concatenate((s, s)) / sc, np.concatenate((np.zeros(k), np.full(k, vhi))) / sc)))
            i = np.arange(k - 1)
            A, A1, B, B1 = nv + i, nv + i + 1, nv + k + i, nv + k + i + 1
            tri = np.concatenate([np.stack([A, B, B1], 1), np.stack([A, B1, A1], 1)])
            pts = np.concatenate([lo_, hi_])
            nrm = np.cross(pts[tri[:, 1] - nv] - pts[tri[:, 0] - nv], pts[tri[:, 2] - nv] - pts[tri[:, 0] - nv])
            # the face looks toward the road, the top up, the back away from the road, the underside down
            if vlo is not None:
                sgn = -1.0 if qi == len(quads) - 2 else 1.0
                look = np.c_[sgn * np.concatenate([tw[i], tw[i]]), np.zeros(2 * (k - 1))]
            else:
                look = np.tile([0.0, 0.0, -1.0 if qi == len(quads) - 1 else 1.0], (2 * (k - 1), 1))
            flip = (nrm * look).sum(1) < 0
            tri[flip] = tri[flip][:, ::-1]
            T.append(tri)
            M.append(mat)
            nv += 2 * k
        for at, nb in ((0, 1), (k - 1, k - 2)):     # the ends: the section (face foot, face top, coping, back top,
            # back bottom) as one-sided caps facing out along the wall (they were two-sided quads foot to top, open to
            # the coping and the skirt), world-scale planar uv
            q = np.array([face_lo[at], face_hi[at], cop_hi[at], back_hi[at], back_lo[at]], np.float64)
            out = np.r_[b[at] - b[nb], 0.0]
            out /= max(float(dnp.hypot(out[0], out[1])), 1e-9)
            across = np.r_[-tw[at], 0.0]
            P.append(q)
            UV.append(np.column_stack(((dnp.matmul(q, across)) / face_uv, q[:, 2] / face_uv)))
            tri = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]], np.int64)
            e1, e2 = q[tri[:, 1]] - q[tri[:, 0]], q[tri[:, 2]] - q[tri[:, 0]]
            nrm = np.cross(e1, e2)
            keep = dnp.hypot(*nrm.T) > 1e-9              # (the coping at the back: no soil, a corner twice)
            tri = tri[keep]
            flip = (dnp.matmul(nrm[keep], out)) < 0
            tri[flip] = tri[flip][:, ::-1]
            T.append(tri + nv)
            M.append(face_m)
            nv += 5
        for run in w.get("skirt", ()):          # (the vanilla slopes: soil along its foot, roads.wall_skirts)
            run = np.asarray(run, np.float64)   # (k, rows, 3): up the face, then out over the ground
            m, nr = run.shape[0], run.shape[1]
            if m < 2:
                continue
            mat = 6 if w.get("mountain") else 4
            sc = SCREE_UV_M if mat == 6 else SOIL_UV_M
            pts = run.transpose(1, 0, 2).reshape(-1, 3)      # (row-major: row r's k points at r * k)
            P.append(pts - origin)
            UV.append(pts[:, :2] / sc)                       # (world-planar, as the terrain's detail lies)
            i = np.arange(m - 1)
            tris = []
            for r in range(nr - 1):
                A, A1, B, B1 = nv + r * m + i, nv + r * m + i + 1, nv + (r + 1) * m + i, nv + (r + 1) * m + i + 1
                tris += [np.stack([A, B, B1], 1), np.stack([A, B1, A1], 1)]
            tri = np.concatenate(tris)
            q = pts[tri - nv]
            up = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])[:, 2] < 0     # (facing up)
            tri[up] = tri[up][:, ::-1]
            T.append(tri)
            M.append(mat)
            nv += len(pts)
        if bore_envs or road_envs:
            wall_mid_xy = 0.5 * (b + back)[:, :2] - origin[:2]
            if bore_envs:
                _clip_exterior_outside_bores(
                    P, None, bore_envs, p_wall_start, ref_pts=wall_mid_xy,
                    z_top_extra=6.0, z_bot_extra=2.5,
                )
            _cull_exterior_bore_tris(
                P, T, M, t_wall_start, bore_envs, road_envs=road_envs, cull_ground_roads=True,
            )
    return nv


def _tunnel_road_key(fid):
    """Feature road key matching roads._tunnel_road without importing roads."""
    if fid is None:
        return None
    s = str(fid).split("#", 1)[0]
    return s.rsplit(".", 1)[0] if "." in s else s


def _interp_wall_lr(c, mid_ref, hw):
    """Interpolate (wl, wr) along ribbon centerline mid_ref from chunk wall_lr, clamped to [0.4, hw]."""
    wlr_raw = c.get("wall_lr")
    if wlr_raw is None or len(wlr_raw) < 2 or len(mid_ref) < 2:
        return None, None
    cn = np.asarray(c["n"], np.float64)[:, :2]
    wlr = np.asarray(wlr_raw, np.float64)
    if len(cn) != len(wlr):
        return None, None
    sn = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(cn, axis=0).T))]
    sm = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid_ref, axis=0).T))]
    sq = sm * (sn[-1] / max(float(sm[-1]), 1e-9)) if sn[-1] > 1e-9 else sm
    wl = np.maximum(dnp.interp(sq, sn, wlr[:, 0]), 0.4)
    wr = np.maximum(dnp.interp(sq, sn, wlr[:, 1]), 0.4)
    return wl, wr


def _precompute_bore_envs(rb, origin):
    """Precompute 3D interior clearance prisms (origin-relative) for all tunnel tubes in rb."""
    envs = []
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    oxy = np.array([ox, oy], np.float64)
    for (left, right, _v, _, _, z), c in rb:
        mid = (left + right) * 0.5
        if len(mid) < 2:
            continue
        lat = left - right
        lw = np.maximum(dnp.hypot(lat[:, 0], lat[:, 1]), 1e-9)
        w_med_e = float(np.median(lw))
        hw = w_med_e / 2.0 + TUNNEL_SHOULDER
        miter_e = np.clip(lw / max(w_med_e, 1e-6), 1.0, 1.8)
        th = float(c.get("tunnel_h") or TUNNEL_H)
        wl, wr = _interp_wall_lr(c, mid, hw)
        if wl is None:
            hl = hw * miter_e
            hr = hw * miter_e
        else:
            min_own_e = 0.5 * w_med_e + 0.05
            hl = np.maximum(np.maximum(wl, min_own_e), hw * miter_e)
            hr = np.maximum(np.maximum(wr, min_own_e), hw * miter_e)
        mid_loc = mid - oxy
        z_loc = np.asarray(z, np.float64) - oz
        p0 = mid_loc[:-1]
        p1 = mid_loc[1:]
        ab = p1 - p0
        l2 = np.maximum((ab * ab).sum(1), 1e-12)
        seg_len = np.sqrt(l2)
        s = np.r_[0.0, np.cumsum(seg_len)]
        L = float(s[-1])
        t = ab / np.maximum(seg_len, 1e-9)[:, None]
        u = np.c_[-t[:, 1], t[:, 0]]
        portal = tuple(bool(x) for x in (c.get("portal") or (False, False)))
        s_lo = -3.0 if portal[0] else -TUNNEL_OVERLAP
        s_hi = L + 3.0 if portal[1] else L + TUNNEL_OVERLAP
        hw_max = max(float(np.max(hl)), float(np.max(hr))) + 3.5
        low_e = th < TUNNEL_H - 0.05
        stone_e = low_e and not c.get("concrete")
        box_e = low_e and not stone_e and portals.ON
        if box_e:
            hn_e = min(0.20 if th < 3.85 else BOX_HAUNCH_M, 0.25 * th, 0.25 * hw)
            spring_h = th - hn_e - 0.15
        elif low_e:
            w_h = th * (1.0 - LOW_RISE)
            if th < 4.95:
                w_h = max(w_h, min(th - 0.12, 3.38))
            spring_h = w_h - 0.20
        else:
            spring_h = max(TUNNEL_WALL_H * th / TUNNEL_H - 0.15, min(4.48, 0.66 * th))
        r_key = _tunnel_road_key(c.get("fid"))
        own_keys = ({r_key} if r_key else set()) | set(c.get("twin_roads") or ())
        envs.append({
            "mid": mid_loc, "z": z_loc, "p0": p0, "ab": ab, "l2": l2, "seg_len": seg_len,
            "s": s, "L": L, "u": u, "hl": hl, "hr": hr, "th": th, "spring_h": spring_h,
            "s_lo": s_lo, "s_hi": s_hi, "portal": portal, "road_key": r_key, "own_keys": own_keys,
            "tube_only": bool(c.get("tube_only")),
            "x_min": float(mid_loc[:, 0].min()) - hw_max, "x_max": float(mid_loc[:, 0].max()) + hw_max,
            "y_min": float(mid_loc[:, 1].min()) - hw_max, "y_max": float(mid_loc[:, 1].max()) + hw_max,
            "z_lo": float(z_loc.min()) - 0.6, "z_hi": float(z_loc.max()) + th,
        })
    return envs


def _clip_exterior_outside_bores(P, owner_idx, bore_envs, start_p_idx, ref_pt=None,
                                 z_top_extra=0.0, z_bot_extra=0.0, ref_pts=None,
                                 self_end_s=None, self_dir=None, self_excl_s=4.5):
    """Push exterior vertices emitted in P[start_p_idx:] outside sibling or curved-self bore clearance prisms."""
    if not bore_envs or start_p_idx >= len(P):
        return
    owner_keys = bore_envs[owner_idx]["own_keys"] if owner_idx is not None else ()
    owner_mid = bore_envs[owner_idx]["mid"] if owner_idx is not None else None
    for env_idx, env in enumerate(bore_envs):
        is_self = (owner_idx is not None and env_idx == owner_idx)
        if is_self and self_end_s is None:
            continue
        if not is_self and owner_idx is not None and env["road_key"] and env["road_key"] in owner_keys:
            continue
        p0, ab, l2, seg_len = env["p0"], env["ab"], env["l2"], env["seg_len"]
        s, L, u, hl, hr, z_e, th_e = env["s"], env["L"], env["u"], env["hl"], env["hr"], env["z"], env["th"]
        s_lo, s_hi = env["s_lo"], env["s_hi"]
        if owner_idx is None:
            pr_e = env.get("portal") or (False, False)
            if not pr_e[0]:
                s_lo = min(s_lo, -max(3.5, 0.75 * max(float(hl[0]), float(hr[0]))))
            if not pr_e[1]:
                s_hi = max(s_hi, L + max(3.5, 0.75 * max(float(hl[-1]), float(hr[-1]))))
        n_seg = len(p0)
        if n_seg == 0:
            continue
        seg_t = ab / np.maximum(seg_len, 1e-9)[:, None]
        for arr in P[start_p_idx:]:
            if len(arr) == 0:
                continue
            ax_min, ax_max = float(arr[:, 0].min()), float(arr[:, 0].max())
            ay_min, ay_max = float(arr[:, 1].min()), float(arr[:, 1].max())
            az_min, az_max = float(arr[:, 2].min()), float(arr[:, 2].max())
            if (ax_max < env["x_min"] or ax_min > env["x_max"]
                    or ay_max < env["y_min"] or ay_min > env["y_max"]
                    or az_max < env["z_lo"] - z_bot_extra or az_min > env["z_hi"] + z_top_extra):
                continue
            dx = arr[:, 0:1] - p0[None, :, 0]
            dy = arr[:, 1:2] - p0[None, :, 1]
            t0 = (dx * ab[None, :, 0] + dy * ab[None, :, 1]) / l2[None, :]
            tc = np.clip(t0, 0.0, 1.0)
            px = p0[None, :, 0] + tc * ab[None, :, 0]
            py = p0[None, :, 1] + tc * ab[None, :, 1]
            dd = dnp.hypot(arr[:, 0:1] - px, arr[:, 1:2] - py)
            ks = np.argmin(dd, axis=1)
            span_core_z = bool(z_bot_extra > 0.0 and az_max >= env["z_lo"] + 0.10 and az_min <= env["z_hi"] - 0.05)
            for vi in range(len(arr)):
                kk = int(ks[vi])
                tu = float(t0[vi, kk])
                tcl = float(tc[vi, kk])
                if kk == 0 and tu < 0.0:
                    s_m = tu * float(seg_len[0])
                    ax_x = float(p0[0, 0] + tu * ab[0, 0])
                    ax_y = float(p0[0, 1] + tu * ab[0, 1])
                elif kk == n_seg - 1 and tu > 1.0:
                    s_m = L + (tu - 1.0) * float(seg_len[-1])
                    ax_x = float(p0[-1, 0] + tu * ab[-1, 0])
                    ax_y = float(p0[-1, 1] + tu * ab[-1, 1])
                else:
                    s_m = float(s[kk] + tcl * seg_len[kk])
                    ax_x = float(px[vi, kk])
                    ax_y = float(py[vi, kk])
                if s_m < s_lo or s_m > s_hi:
                    continue
                if is_self:
                    ds_mouth = abs(s_m - float(self_end_s))
                    align = (
                        float(seg_t[kk, 0] * self_dir[0] + seg_t[kk, 1] * self_dir[1])
                        if self_dir is not None else 1.0
                    )
                    if ds_mouth <= 3.5 or (ds_mouth <= float(self_excl_s) and align >= 0.72):
                        continue
                z_m = float(z_e[kk] + tcl * (z_e[kk + 1] - z_e[kk]))
                zv = float(arr[vi, 2])
                span_here = span_core_z and az_max >= z_m - 0.10
                if (not span_here and zv < z_m - 0.50 - z_bot_extra) or zv > z_m + th_e - 0.05 + z_top_extra:
                    continue
                ux, uy = float(u[kk, 0]), float(u[kk, 1])
                hl_m = float(hl[kk] + tcl * (hl[kk + 1] - hl[kk]))
                hr_m = float(hr[kk] + tcl * (hr[kk + 1] - hr[kk]))
                lat_v = (float(arr[vi, 0]) - ax_x) * ux + (float(arr[vi, 1]) - ax_y) * uy
                if (-hr_m - 0.05) < lat_v < (hl_m + 0.05):
                    if ref_pts is not None and len(ref_pts):
                        rj = int(np.argmin(dnp.hypot(ref_pts[:, 0] - arr[vi, 0], ref_pts[:, 1] - arr[vi, 1])))
                        rx, ry = float(ref_pts[rj, 0]), float(ref_pts[rj, 1])
                    elif ref_pt is not None:
                        rx, ry = float(ref_pt[0]), float(ref_pt[1])
                    elif owner_mid is not None:
                        oj = int(np.argmin(dnp.hypot(owner_mid[:, 0] - arr[vi, 0], owner_mid[:, 1] - arr[vi, 1])))
                        rx, ry = float(owner_mid[oj, 0]), float(owner_mid[oj, 1])
                    else:
                        rx, ry = float(arr[vi, 0]), float(arr[vi, 1])
                    lat_ref = (rx - ax_x) * ux + (ry - ax_y) * uy
                    if zv < z_m - 0.50 and not (span_here and abs(lat_ref) > 0.45 * min(hl_m, hr_m)):
                        continue
                    sgn = 1.0 if lat_ref >= 0.0 else -1.0
                    push = (hl_m if sgn > 0.0 else hr_m) + 0.05
                    arr[vi, 0] = ax_x + ux * (sgn * push)
                    arr[vi, 1] = ax_y + uy * (sgn * push)


def _dense_tri_samples(tv, max_step=0.75):
    """Return list of (N_sub, n_samples, 3) sample batches subdividing wide/tall 3D triangles so no edge exceeds max_step."""
    e01 = np.sqrt(((tv[:, 1] - tv[:, 0]) ** 2).sum(axis=1))
    e12 = np.sqrt(((tv[:, 2] - tv[:, 1]) ** 2).sum(axis=1))
    e20 = np.sqrt(((tv[:, 0] - tv[:, 2]) ** 2).sum(axis=1))
    emax = np.maximum(e01, np.maximum(e12, e20))
    small = emax <= 2.2
    fracs = np.array([0.2, 0.4, 0.6, 0.8], np.float64)[:, None]
    batches = []
    if np.any(small):
        idx_s = np.flatnonzero(small)
        tvs = tv[idx_s]
        s_list = [tvs.mean(axis=1)[:, None, :], tvs]
        for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
            va, vb = tvs[:, a_i, None, :], tvs[:, b_i, None, :]
            s_list.append(va * (1.0 - fracs[None, :, :]) + vb * fracs[None, :, :])
        batches.append((idx_s, np.concatenate(s_list, axis=1)))
    if np.any(~small):
        idx_l = np.flatnonzero(~small)
        tvl = tv[idx_l]
        nsub = min(24, max(5, int(np.ceil(float(emax[idx_l].max()) / max(float(max_step), 0.35)))))
        bary = []
        for ia in range(nsub + 1):
            fa = float(ia) / float(nsub)
            for ib in range(nsub + 1 - ia):
                fb = float(ib) / float(nsub)
                fc = max(0.0, 1.0 - fa - fb)
                bary.append((fa, fb, fc))
        b_arr = np.asarray(bary, np.float64)
        samp_l = (
            tvl[:, None, 0, :] * b_arr[None, :, 0:1]
            + tvl[:, None, 1, :] * b_arr[None, :, 1:2]
            + tvl[:, None, 2, :] * b_arr[None, :, 2:3]
        )
        batches.append((idx_l, samp_l))
    return batches


def _cull_exterior_bore_tris(P, T, M, start_t_idx, bore_envs, owner_idx=None, mouth_s=None,
                             road_envs=(), cull_ground_roads=False):
    """Remove exterior wall/portal/cap triangles slicing through any bore's or paved road's clearance box."""
    if (not bore_envs and not road_envs) or start_t_idx >= len(T) or not P:
        return
    pos = np.concatenate(P)
    new_T, new_M = [], []
    owner_env = bore_envs[owner_idx] if (owner_idx is not None and owner_idx < len(bore_envs)) else None
    owner_rk = owner_env.get("road_key") if owner_env is not None else None
    owner_is_tube_only = bool(owner_env is not None and owner_env.get("tube_only"))
    mouth_xy = None
    if owner_env is not None and mouth_s is not None and len(owner_env["p0"]):
        mouth_xy = (
            owner_env["p0"][0]
            if float(mouth_s) <= 0.5
            else (owner_env["p0"][-1] + owner_env["ab"][-1])
        )
    for ti_blk in range(start_t_idx, len(T)):
        tri = np.asarray(T[ti_blk], np.int64)
        mat = M[ti_blk]
        if len(tri) == 0:
            continue
        tv = pos[tri]
        cr_e = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        area2_e = dnp.hypot(dnp.hypot(cr_e[:, 0], cr_e[:, 1]), cr_e[:, 2])
        xy_span_e = np.maximum(
            tv[:, :, 0].max(axis=1) - tv[:, :, 0].min(axis=1),
            tv[:, :, 1].max(axis=1) - tv[:, :, 1].min(axis=1),
        )
        keep = (area2_e > 1e-4) & (xy_span_e > 1e-3)
        if not np.any(keep):
            continue
        for sub_idx, samp in _dense_tri_samples(tv):
            nt, ns_p, _ = samp.shape
            flat = samp.reshape(-1, 3)
            fx_min, fx_max = float(flat[:, 0].min()), float(flat[:, 0].max())
            fy_min, fy_max = float(flat[:, 1].min()), float(flat[:, 1].max())
            fz_min, fz_max = float(flat[:, 2].min()), float(flat[:, 2].max())
            bad_flat = np.zeros(len(flat), dtype=bool)
            for env_idx, env in enumerate(bore_envs):
                if len(env["p0"]) == 0 or env["spring_h"] <= 0.35:
                    continue
                if (fx_max < env["x_min"] or fx_min > env["x_max"]
                        or fy_max < env["y_min"] or fy_min > env["y_max"]
                        or fz_max < env["z_lo"] or fz_min > env["z_hi"]):
                    continue
                dx = flat[:, 0:1] - env["p0"][None, :, 0]
                dy = flat[:, 1:2] - env["p0"][None, :, 1]
                t0 = (dx * env["ab"][None, :, 0] + dy * env["ab"][None, :, 1]) / env["l2"][None, :]
                tc = np.clip(t0, 0.0, 1.0)
                px = env["p0"][None, :, 0] + tc * env["ab"][None, :, 0]
                py = env["p0"][None, :, 1] + tc * env["ab"][None, :, 1]
                dd = dnp.hypot(flat[:, 0:1] - px, flat[:, 1:2] - py)
                ks = np.argmin(dd, axis=1)
                is_self = (owner_idx is not None and env_idx == owner_idx)
                for pi in range(len(flat)):
                    if bad_flat[pi]:
                        continue
                    kk = int(ks[pi])
                    tu = float(t0[pi, kk])
                    tcl = float(tc[pi, kk])
                    if (kk == 0 and tu < 0.0) or (kk == len(env["p0"]) - 1 and tu > 1.0):
                        if is_self and mouth_s is not None:
                            at_m0 = (kk == 0 and tu < 0.0 and float(mouth_s) <= 0.5)
                            at_m1 = (kk == len(env["p0"]) - 1 and tu > 1.0 and abs(float(mouth_s) - env["L"]) <= 0.5)
                            if at_m0 or at_m1:
                                out_d = (-tu * float(env["seg_len"][0])) if at_m0 else ((tu - 1.0) * float(env["seg_len"][-1]))
                                if out_d <= 0.65:
                                    hl_0 = float(env["hl"][kk] + tcl * (env["hl"][kk + 1] - env["hl"][kk]))
                                    hr_0 = float(env["hr"][kk] + tcl * (env["hr"][kk + 1] - env["hr"][kk]))
                                    ux_0, uy_0 = float(env["u"][kk, 0]), float(env["u"][kk, 1])
                                    lat_0 = (float(flat[pi, 0]) - float(px[pi, kk])) * ux_0 + (float(flat[pi, 1]) - float(py[pi, kk])) * uy_0
                                    z_m0 = float(env["z"][kk] + tcl * (env["z"][kk + 1] - env["z"][kk]))
                                    zv0 = float(flat[pi, 2])
                                    clr_l = max(0.25, hl_0 - TUNNEL_SHOULDER - 0.12)
                                    clr_r = max(0.25, hr_0 - TUNNEL_SHOULDER - 0.12)
                                    if (-clr_r < lat_0 < clr_l) and (z_m0 + 0.20 <= zv0 <= z_m0 + env["spring_h"]):
                                        bad_flat[pi] = True
                        elif owner_idx is None:
                            pr_e = env.get("portal") or (False, False)
                            at_e0 = (kk == 0 and tu < 0.0)
                            at_e1 = (kk == len(env["p0"]) - 1 and tu > 1.0)
                            if at_e0 or at_e1:
                                is_port_end = bool(pr_e[0] if at_e0 else pr_e[1])
                                out_d = (-tu * float(env["seg_len"][0])) if at_e0 else ((tu - 1.0) * float(env["seg_len"][-1]))
                                hl_0 = float(env["hl"][0] if at_e0 else env["hl"][-1])
                                hr_0 = float(env["hr"][0] if at_e0 else env["hr"][-1])
                                max_out = 2.5 if is_port_end else max(3.5, 0.75 * max(hl_0, hr_0))
                                if out_d <= max_out:
                                    ax_x = float(env["p0"][kk, 0] + tu * env["ab"][kk, 0])
                                    ax_y = float(env["p0"][kk, 1] + tu * env["ab"][kk, 1])
                                    ux_0, uy_0 = float(env["u"][kk, 0]), float(env["u"][kk, 1])
                                    lat_0 = (float(flat[pi, 0]) - ax_x) * ux_0 + (float(flat[pi, 1]) - ax_y) * uy_0
                                    z_m0 = float(env["z"][0] if at_e0 else env["z"][-1])
                                    zv0 = float(flat[pi, 2])
                                    if is_port_end:
                                        lim_l = max(0.35, hl_0 - TUNNEL_SHOULDER + 0.35)
                                        lim_r = max(0.35, hr_0 - TUNNEL_SHOULDER + 0.35)
                                    else:
                                        lim_l = hl_0 - 0.15
                                        lim_r = hr_0 - 0.15
                                    if (-lim_r < lat_0 < lim_l) and (z_m0 + 0.15 <= zv0 <= z_m0 + env["th"] + 0.25):
                                        bad_flat[pi] = True
                        continue
                    s_m = float(env["s"][kk] + tcl * env["seg_len"][kk])
                    if is_self and mouth_s is not None and abs(s_m - float(mouth_s)) < 0.45:
                        hl_0 = float(env["hl"][kk] + tcl * (env["hl"][kk + 1] - env["hl"][kk]))
                        hr_0 = float(env["hr"][kk] + tcl * (env["hr"][kk + 1] - env["hr"][kk]))
                        ux_0, uy_0 = float(env["u"][kk, 0]), float(env["u"][kk, 1])
                        lat_0 = (float(flat[pi, 0]) - float(px[pi, kk])) * ux_0 + (float(flat[pi, 1]) - float(py[pi, kk])) * uy_0
                        z_m0 = float(env["z"][kk] + tcl * (env["z"][kk + 1] - env["z"][kk]))
                        zv0 = float(flat[pi, 2])
                        if ((-hr_0 + 0.20) < lat_0 < (hl_0 - 0.20)) and (z_m0 + 0.20 <= zv0 <= z_m0 + env["spring_h"]):
                            bad_flat[pi] = True
                            continue
                        if env["L"] >= 16.0:
                            s_mids = env["s"][:-1] + 0.5 * env["seg_len"]
                            far_k = np.flatnonzero(np.abs(s_mids - float(mouth_s)) >= 6.0)
                            if len(far_k):
                                kk = int(far_k[int(np.argmin(dd[pi, far_k]))])
                                tu = float(t0[pi, kk])
                                tcl = float(tc[pi, kk])
                                if (kk == 0 and tu < 0.0) or (kk == len(env["p0"]) - 1 and tu > 1.0):
                                    continue
                                s_m = float(env["s"][kk] + tcl * env["seg_len"][kk])
                                if s_m < 0.15 or s_m > env["L"] - 0.15:
                                    continue
                            else:
                                continue
                        else:
                            continue
                    elif s_m < 0.15 or s_m > env["L"] - 0.15:
                        continue
                    z_m = float(env["z"][kk] + tcl * (env["z"][kk + 1] - env["z"][kk]))
                    zv = float(flat[pi, 2])
                    if zv < z_m + 0.20 or zv > z_m + env["spring_h"]:
                        continue
                    hl_m = float(env["hl"][kk] + tcl * (env["hl"][kk + 1] - env["hl"][kk]))
                    hr_m = float(env["hr"][kk] + tcl * (env["hr"][kk + 1] - env["hr"][kk]))
                    ux, uy = float(env["u"][kk, 0]), float(env["u"][kk, 1])
                    lat_v = (float(flat[pi, 0]) - float(px[pi, kk])) * ux + (float(flat[pi, 1]) - float(py[pi, kk])) * uy
                    lat_margin = 0.08 if (1.5 <= s_m <= env["L"] - 1.5) else 0.18
                    if (-hr_m + lat_margin) < lat_v < (hl_m - lat_margin):
                        bad_flat[pi] = True
            for renv in road_envs:
                use_p_z = bool(renv.get("portal_ground"))
                if not renv["has_z"] and not use_p_z and not cull_ground_roads:
                    continue
                is_own_rk = (owner_rk is not None and renv.get("road_key") == owner_rk)
                if owner_is_tube_only and renv["is_tunnel"]:
                    is_own_rk = False
                if not cull_ground_roads and not use_p_z and is_own_rk and renv["is_tunnel"]:
                    continue
                is_hood_collar = (mat == 7 and mouth_xy is not None and not renv["is_tunnel"])
                bb_pad = 1.60 if is_hood_collar else (0.15 if (not renv["is_tunnel"] and not is_own_rk) else 0.0)
                if (fx_max < renv["x_min"] - bb_pad or fx_min > renv["x_max"] + bb_pad
                        or fy_max < renv["y_min"] - bb_pad or fy_min > renv["y_max"] + bb_pad):
                    continue
                if (renv["has_z"] or use_p_z) and (fz_max < renv["z_lo"] or fz_min > renv["z_hi"]):
                    continue
                dx = flat[:, 0:1] - renv["p0"][None, :, 0]
                dy = flat[:, 1:2] - renv["p0"][None, :, 1]
                t0 = (dx * renv["ab"][None, :, 0] + dy * renv["ab"][None, :, 1]) / renv["l2"][None, :]
                tc = np.clip(t0, 0.0, 1.0)
                px = renv["p0"][None, :, 0] + tc * renv["ab"][None, :, 0]
                py = renv["p0"][None, :, 1] + tc * renv["ab"][None, :, 1]
                dd = dnp.hypot(flat[:, 0:1] - px, flat[:, 1:2] - py)
                ks = np.argmin(dd, axis=1)
                if is_own_rk and not renv["is_tunnel"]:
                    lim_r = renv["hw_p"] - 0.12
                elif use_p_z:
                    lim_r = renv["hw_p"] + 0.08
                elif renv["is_tunnel"] and not is_own_rk:
                    lim_r = renv["hw_p"] + TUNNEL_SHOULDER - 0.15
                elif not renv["is_tunnel"] and not is_own_rk:
                    lim_r = renv["hw_p"] + 0.65
                else:
                    lim_r = renv["hw_p"] + (0.26 if renv["is_tunnel"] else 0.18)
                for pi in range(len(flat)):
                    if bad_flat[pi]:
                        continue
                    kk = int(ks[pi])
                    tu = float(t0[pi, kk])
                    if (kk == 0 and tu < 0.0) or (kk == len(renv["p0"]) - 1 and tu > 1.0):
                        continue
                    eff_lim = lim_r
                    if is_hood_collar:
                        d_mouth = float(dnp.hypot(float(flat[pi, 0]) - float(mouth_xy[0]),
                                                  float(flat[pi, 1]) - float(mouth_xy[1])))
                        if d_mouth > 1.8:
                            eff_lim = max(eff_lim, renv["hw_p"] + 1.95)
                    if float(dd[pi, kk]) >= eff_lim:
                        continue
                    tcl = float(tc[pi, kk])
                    if use_p_z and not renv["has_z"]:
                        s_r = float(renv["s"][kk] + tcl * renv["seg_len"][kk])
                        p_hits = renv.get("p_s_hits") or ()
                        near_hit = any(abs(s_r - sh) <= 25.0 for sh in p_hits)
                        if not near_hit and not ((renv["p_end0"] and s_r <= 45.0) or (renv["p_end1"] and (renv["L"] - s_r) <= 45.0)):
                            continue
                    if renv["has_z"] or use_p_z:
                        z_r = float(renv["z"][kk] + tcl * (renv["z"][kk + 1] - renv["z"][kk]))
                        zv = float(flat[pi, 2])
                        if zv < z_r + 0.24 or zv > z_r + renv["h_clear"]:
                            continue
                    bad_flat[pi] = True
            keep[sub_idx] &= ~bad_flat.reshape(nt, ns_p).any(axis=1)
        if np.any(keep):
            new_T.append(tri[keep])
            new_M.append(mat)
    T[start_t_idx:] = new_T
    M[start_t_idx:] = new_M


def _precompute_road_envs(chunks, origin, lane_envs=()):
    """Precompute paved carriageway envelopes (tunnel floors, bridge decks, and ground roads) for wall exclusion."""
    envs = []
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    oxy = np.array([ox, oy], np.float64)
    portal_pts = []
    for ln in (lane_envs or ()):
        pr = ln.get("portal") or (False, False)
        if len(ln["p0"]):
            if pr[0]:
                portal_pts.append((float(ln["p0"][0, 0]), float(ln["p0"][0, 1]), float(ln["z"][0])))
            if pr[1]:
                portal_pts.append((
                    float(ln["p0"][-1, 0] + ln["ab"][-1, 0]),
                    float(ln["p0"][-1, 1] + ln["ab"][-1, 1]),
                    float(ln["z"][-1]),
                ))
    for c in chunks:
        if c.get("tube_only") or c.get("apron"):
            continue
        mat_l = str(c.get("m") or "").lower()
        if any(tok in mat_l for tok in ("line", "marking", "arrow", "soil", "grass", "dirt", "m_road_edge")):
            continue
        hw_p = 0.5 * float(c.get("w") or 0.0)
        if hw_p < 0.75:
            continue
        pts = np.asarray(c.get("n") or (), np.float64)
        if pts.ndim != 2 or len(pts) < 2:
            continue
        mid_loc = pts[:, :2] - oxy
        p0, p1 = mid_loc[:-1], mid_loc[1:]
        ab = p1 - p0
        l2 = np.maximum((ab * ab).sum(1), 1e-12)
        seg_len = np.sqrt(l2)
        s_cum = np.r_[0.0, np.cumsum(seg_len)]
        tot_l = float(s_cum[-1])
        has_z = pts.shape[1] >= 3 and np.isfinite(pts[:, 2]).all()
        z_loc = (pts[:, 2] - oz) if has_z else None
        is_tun = bool(c.get("tunnel"))
        portal_ground = False
        p_end0, p_end1 = False, False
        p_s_hits = []
        if not has_z and not is_tun and portal_pts:
            pz0, pz1 = None, None
            d0_best, d1_best = 4.0, 4.0
            for px_p, py_p, pz_p in portal_pts:
                d0 = float(dnp.hypot(mid_loc[0, 0] - px_p, mid_loc[0, 1] - py_p))
                if d0 <= d0_best:
                    d0_best, pz0 = d0, pz_p
                d1 = float(dnp.hypot(mid_loc[-1, 0] - px_p, mid_loc[-1, 1] - py_p))
                if d1 <= d1_best:
                    d1_best, pz1 = d1, pz_p
            if pz0 is not None and pz1 is not None:
                w_s = s_cum / max(tot_l, 1e-9)
                z_loc = pz0 * (1.0 - w_s) + pz1 * w_s
                portal_ground, p_end0, p_end1 = True, True, True
            elif pz0 is not None:
                z_loc = np.full(len(mid_loc), pz0, np.float64)
                portal_ground, p_end0 = True, True
            elif pz1 is not None:
                z_loc = np.full(len(mid_loc), pz1, np.float64)
                portal_ground, p_end1 = True, True
            else:
                # Also detect ground roads crossing or passing right in front of a portal mouth (T-junction).
                d_seg_best, pz_seg = max(12.5, hw_p + 8.5), None
                for px_p, py_p, pz_p in portal_pts:
                    tc_p = np.clip(((px_p - p0[:, 0]) * ab[:, 0] + (py_p - p0[:, 1]) * ab[:, 1]) / l2, 0.0, 1.0)
                    proj_x = p0[:, 0] + tc_p * ab[:, 0]
                    proj_y = p0[:, 1] + tc_p * ab[:, 1]
                    dd_p = dnp.hypot(px_p - proj_x, py_p - proj_y)
                    k_p = int(np.argmin(dd_p))
                    d_p = float(dd_p[k_p])
                    if d_p <= hw_p + 8.5:
                        p_s_hits.append(float(s_cum[k_p] + float(tc_p[k_p]) * seg_len[k_p]))
                        if d_p < d_seg_best:
                            d_seg_best, pz_seg = d_p, pz_p
                if pz_seg is not None:
                    z_loc = np.full(len(mid_loc), pz_seg, np.float64)
                    portal_ground, p_end0, p_end1 = True, True, True
        th = float(c.get("tunnel_h") or TUNNEL_H) if is_tun else 4.2
        h_clear = min(max(1.8, th - 0.25), 4.25)
        has_any_z = has_z or portal_ground
        envs.append({
            "p0": p0, "ab": ab, "l2": l2, "seg_len": seg_len, "s": s_cum, "L": tot_l, "hw_p": hw_p,
            "is_tunnel": is_tun, "has_z": has_z, "portal_ground": portal_ground,
            "p_end0": p_end0, "p_end1": p_end1, "p_s0": 0.0, "p_s1": tot_l, "p_s_hits": p_s_hits,
            "z": z_loc, "h_clear": h_clear,
            "road_key": _tunnel_road_key(c.get("fid")),
            "x_min": float(mid_loc[:, 0].min()) - hw_p - 0.6,
            "x_max": float(mid_loc[:, 0].max()) + hw_p + 0.6,
            "y_min": float(mid_loc[:, 1].min()) - hw_p - 0.6,
            "y_max": float(mid_loc[:, 1].max()) + hw_p + 0.6,
            "z_lo": (float(z_loc.min()) - (1.8 if portal_ground else -0.15)) if has_any_z else -1e9,
            "z_hi": (float(z_loc.max()) + h_clear + (1.8 if portal_ground else 0.15)) if has_any_z else 1e9,
        })
    return envs


def _precompute_lane_envs(chunks, rb, origin):
    """Precompute active paved carriageway footprints for tunnel chunks so inner sidewalls never block lanes."""
    lanes = []
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    oxy = np.array([ox, oy], np.float64)
    seen_deck_keys = []
    for c in chunks:
        if not c.get("tunnel") or c.get("tube_only"):
            continue
        pts = np.asarray(c.get("n") or (), np.float64)
        if pts.ndim != 2 or len(pts) < 2:
            continue
        hw_p = 0.5 * float(c.get("w") or 0.0)
        if hw_p < 0.4:
            continue
        mid_loc = pts[:, :2] - oxy
        z_loc = pts[:, 2] - oz
        p0, p1 = mid_loc[:-1], mid_loc[1:]
        ab = p1 - p0
        l2 = np.maximum((ab * ab).sum(1), 1e-12)
        th = float(c.get("tunnel_h") or TUNNEL_H)
        portal = tuple(bool(x) for x in (c.get("portal") or (False, False)))
        lanes.append({
            "p0": p0, "ab": ab, "l2": l2, "z": z_loc, "hw_p": hw_p, "th": th,
            "road_key": _tunnel_road_key(c.get("fid")),
            "portal": portal,
            "x_min": float(mid_loc[:, 0].min()) - hw_p - 1.0,
            "x_max": float(mid_loc[:, 0].max()) + hw_p + 1.0,
            "y_min": float(mid_loc[:, 1].min()) - hw_p - 1.0,
            "y_max": float(mid_loc[:, 1].max()) + hw_p + 1.0,
        })
        seen_deck_keys.append(True)
    if not seen_deck_keys:
        for (left, right, _v, _, _, z), c in rb:
            mid = 0.5 * (left + right)
            if len(mid) < 2:
                continue
            lat = left - right
            hw_p = 0.5 * float(np.median(dnp.hypot(lat[:, 0], lat[:, 1])))
            if hw_p < 0.4:
                continue
            mid_loc = mid - oxy
            z_loc = np.asarray(z, np.float64) - oz
            p0, p1 = mid_loc[:-1], mid_loc[1:]
            ab = p1 - p0
            l2 = np.maximum((ab * ab).sum(1), 1e-12)
            th = float(c.get("tunnel_h") or TUNNEL_H)
            portal = tuple(bool(x) for x in (c.get("portal") or (False, False)))
            lanes.append({
                "p0": p0, "ab": ab, "l2": l2, "z": z_loc, "hw_p": hw_p, "th": th,
                "road_key": _tunnel_road_key(c.get("fid")),
                "portal": portal,
                "x_min": float(mid_loc[:, 0].min()) - hw_p - 1.0,
                "x_max": float(mid_loc[:, 0].max()) + hw_p + 1.0,
                "y_min": float(mid_loc[:, 1].min()) - hw_p - 1.0,
                "y_max": float(mid_loc[:, 1].max()) + hw_p + 1.0,
            })
    return lanes


def _joint_end_adjustments(bi, left, right, z, c, bore_envs, origin):
    """Detect connected interior tunnel joints at non-portal ends; return (skip_ov, flare_l, flare_r)."""
    portal = c.get("portal") or (False, False)
    skip_ov = [bool(portal[0]), bool(portal[1])]
    flare_l = [None, None]
    flare_r = [None, None]
    if len(left) < 2 or len(bore_envs) < 2:
        return skip_ov, flare_l, flare_r
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    mid0 = 0.5 * (left + right)
    lat0 = left - right
    lw0 = np.maximum(dnp.hypot(lat0[:, 0], lat0[:, 1]), 1e-9)
    hw0 = 0.5 * float(np.median(lw0)) + TUNNEL_SHOULDER
    th0 = float(c.get("tunnel_h") or TUNNEL_H)
    wl0, wr0 = _interp_wall_lr(c, mid0, hw0)
    for ei, (at, nb) in enumerate(((0, 1), (-1, -2))):
        if skip_ov[ei]:
            continue
        px, py = float(mid0[at, 0]) - ox, float(mid0[at, 1]) - oy
        pz = float(z[at]) - oz
        td = mid0[at] - mid0[nb]
        tl = max(float(dnp.hypot(td[0], td[1])), 1e-9)
        tx, ty = float(td[0]) / tl, float(td[1]) / tl
        ux, uy = float(lat0[at, 0] / lw0[at]), float(lat0[at, 1] / lw0[at])
        wl_at = float(wl0[at]) if wl0 is not None else hw0
        wr_at = float(wr0[at]) if wr0 is not None else hw0
        for ej, env in enumerate(bore_envs):
            if ej == bi or len(env["p0"]) == 0:
                continue
            dx = px - env["p0"][:, 0]
            dy = py - env["p0"][:, 1]
            tc = np.clip((dx * env["ab"][:, 0] + dy * env["ab"][:, 1]) / env["l2"], 0.0, 1.0)
            qx = env["p0"][:, 0] + tc * env["ab"][:, 0]
            qy = env["p0"][:, 1] + tc * env["ab"][:, 1]
            dd = dnp.hypot(px - qx, py - qy)
            kk = int(np.argmin(dd))
            d_min = float(dd[kk])
            tcl = float(tc[kk])
            zq = float(env["z"][kk] + tcl * (env["z"][kk + 1] - env["z"][kk]))
            hl_j = float(env["hl"][kk] + tcl * (env["hl"][kk + 1] - env["hl"][kk]))
            hr_j = float(env["hr"][kk] + tcl * (env["hr"][kk + 1] - env["hr"][kk]))
            if d_min > max(2.2, max(hl_j, hr_j) + 0.35) or abs(pz - zq) > 1.5:
                continue
            tj = env["ab"][kk] / max(float(env["seg_len"][kk]), 1e-9)
            align = abs(tx * float(tj[0]) + ty * float(tj[1]))
            uj = env["u"][kk]
            same_u = (ux * float(uj[0]) + uy * float(uj[1])) >= 0.0
            nb_l = hl_j if same_u else hr_j
            nb_r = hr_j if same_u else hl_j
            if d_min <= 2.2 and (
                align < 0.985 or abs(nb_l - wl_at) > 0.15 or abs(nb_r - wr_at) > 0.15 or abs(env["th"] - th0) > 0.20
            ):
                skip_ov[ei] = True
            if d_min <= 2.2 and align >= 0.72:
                if nb_l > wl_at + 0.15:
                    flare_l[ei] = nb_l if flare_l[ei] is None else max(flare_l[ei], nb_l)
                if nb_r > wr_at + 0.15:
                    flare_r[ei] = nb_r if flare_r[ei] is None else max(flare_r[ei], nb_r)
    return skip_ov, flare_l, flare_r


def _densify_ribbon_near_bores(bi, left, right, v, z, bore_envs, origin):
    """Subdivide ribbon segments longer than 0.80 m overlapping sibling bore envelopes for crisp joint clipping."""
    if len(bore_envs) < 2 or len(left) < 2:
        return left, right, v, z
    ox, oy = float(origin[0]), float(origin[1])
    mid_loc = 0.5 * (left + right) - np.array([ox, oy], np.float64)
    others = [e for ej, e in enumerate(bore_envs) if ej != bi]
    if not others:
        return left, right, v, z
    need_any = False
    counts = []
    for i in range(len(left) - 1):
        seg_l = float(dnp.hypot(*(mid_loc[i + 1] - mid_loc[i])))
        if seg_l <= 0.85:
            counts.append(1)
            continue
        sx0 = min(float(mid_loc[i, 0]), float(mid_loc[i + 1, 0])) - 4.0
        sx1 = max(float(mid_loc[i, 0]), float(mid_loc[i + 1, 0])) + 4.0
        sy0 = min(float(mid_loc[i, 1]), float(mid_loc[i + 1, 1])) - 4.0
        sy1 = max(float(mid_loc[i, 1]), float(mid_loc[i + 1, 1])) + 4.0
        hit = any(
            not (sx1 < e["x_min"] or sx0 > e["x_max"] or sy1 < e["y_min"] or sy0 > e["y_max"])
            for e in others
        )
        if hit:
            nsub = max(2, int(np.ceil(seg_l / 0.75)))
            counts.append(nsub)
            need_any = True
        else:
            counts.append(1)
    if not need_any:
        return left, right, v, z
    l_out, r_out, v_out, z_out = [], [], [], []
    for i, nsub in enumerate(counts):
        for s_i in range(nsub):
            f = float(s_i) / float(nsub)
            l_out.append(left[i] * (1.0 - f) + left[i + 1] * f)
            r_out.append(right[i] * (1.0 - f) + right[i + 1] * f)
            v_out.append(float(v[i]) * (1.0 - f) + float(v[i + 1]) * f)
            z_out.append(float(z[i]) * (1.0 - f) + float(z[i + 1]) * f)
    l_out.append(left[-1])
    r_out.append(right[-1])
    v_out.append(float(v[-1]))
    z_out.append(float(z[-1]))
    return np.asarray(l_out, np.float64), np.asarray(r_out, np.float64), np.asarray(v_out, np.float64), np.asarray(z_out, np.float64)


def _bore_is_self_looping(env):
    """True if a single bore loops back close enough to itself along distant arc stations for wall self-intrusion."""
    if env is None or env["L"] < 14.0 or len(env["p0"]) < 4:
        return False
    mid = env["mid"]
    s = env["s"]
    z = env["z"]
    hw_max = max(float(np.max(env["hl"])), float(np.max(env["hr"])))
    min_arc = max(10.0, 3.0 * hw_max)
    if env["L"] < min_arc + 2.0:
        return False
    reach = 2.0 * hw_max + 2.0
    for i in range(len(mid)):
        ds = np.abs(s - s[i])
        far = np.flatnonzero(ds >= min_arc)
        if not len(far):
            continue
        dd = dnp.hypot(mid[far, 0] - mid[i, 0], mid[far, 1] - mid[i, 1])
        dz = np.abs(z[far] - z[i])
        if np.any((dd < reach) & (dz <= env["th"] + 1.0)):
            return True
    return False


def _filter_intruding_sidewall_tris(tri, pts, cen, nrm, bi, bore_envs, lane_envs, road_envs=(), self_gr=None,
                                    is_shoulder=False, self_loop=False, tri_s=None, sub_flat_roof=False):
    """Drop non-crown inner sidewall/shoulder triangles and lower-bore crowns intruding inside overlapping sibling bores."""
    if len(tri) == 0:
        return tri
    nlen = np.maximum(dnp.hypot(dnp.hypot(nrm[:, 0], nrm[:, 1]), nrm[:, 2]), 1e-12)
    nz = nrm[:, 2] / nlen
    keep = np.ones(len(tri), dtype=bool)
    allow_crown = len(bore_envs) >= 2 or len(lane_envs) >= 2 or bool(road_envs)
    cand_mask = (nz >= -0.78) if not allow_crown else np.ones(len(tri), dtype=bool)
    if not np.any(cand_mask):
        return tri
    c_idx = np.flatnonzero(cand_mask)
    is_sidewall = nz[c_idx] >= -0.78
    tv = pts[tri[c_idx]]
    s_parts = [cen[c_idx][:, None, :], tv]
    for f_q in (0.25, 0.50, 0.75):
        s_parts.append(tv * (1.0 - f_q) + np.roll(tv, -1, axis=1) * f_q)
    samp_k = np.concatenate(s_parts, axis=1)  # (nc, 13, 3)
    nc, nk_s, _ = samp_k.shape
    c_pts = cen[c_idx]
    cx_min, cx_max = float(tv[:, :, 0].min()), float(tv[:, :, 0].max())
    cy_min, cy_max = float(tv[:, :, 1].min()), float(tv[:, :, 1].max())
    self_th_b = float(bore_envs[bi]["th"]) if (bi < len(bore_envs)) else 0.0
    for ej, env in enumerate(bore_envs):
        if ej == bi or len(env["p0"]) == 0:
            continue
        if cx_max < env["x_min"] or cx_min > env["x_max"] or cy_max < env["y_min"] or cy_min > env["y_max"]:
            continue
        flat_b = samp_k.reshape(-1, 3)
        dx = flat_b[:, 0:1] - env["p0"][None, :, 0]
        dy = flat_b[:, 1:2] - env["p0"][None, :, 1]
        t0 = (dx * env["ab"][None, :, 0] + dy * env["ab"][None, :, 1]) / env["l2"][None, :]
        tc = np.clip(t0, 0.0, 1.0)
        px = env["p0"][None, :, 0] + tc * env["ab"][None, :, 0]
        py = env["p0"][None, :, 1] + tc * env["ab"][None, :, 1]
        dd = dnp.hypot(flat_b[:, 0:1] - px, flat_b[:, 1:2] - py)
        ks = np.argmin(dd, axis=1)
        sw_h_lim = min(env["th"] - 0.25, max(4.15, env["spring_h"] + 0.35))
        cr_h_lim = (
            min(env["th"] - 0.35, 4.08)
            if env["th"] >= 4.90
            else min(env["th"] - 0.25, max(3.28, min(4.10, 0.59 * env["th"] + 0.15)))
        )
        bad_b = np.zeros(len(flat_b), dtype=bool)
        for pi_b in range(len(flat_b)):
            ti_loc = pi_b // nk_s
            if not keep[c_idx[ti_loc]] or bad_b[pi_b]:
                continue
            kk = int(ks[pi_b])
            tcl = float(tc[pi_b, kk])
            tu = float(t0[pi_b, kk])
            if (kk == 0 and tu < -0.55 / max(float(env["seg_len"][0]), 1e-6)) or (
                kk == len(env["p0"]) - 1 and tu > 1.0 + 0.55 / max(float(env["seg_len"][-1]), 1e-6)
            ):
                continue
            z_m = float(env["z"][kk] + tcl * (env["z"][kk + 1] - env["z"][kk]))
            zv = float(flat_b[pi_b, 2])
            h_lim = sw_h_lim if bool(is_sidewall[ti_loc]) else cr_h_lim
            if zv < z_m + 0.15 or zv > z_m + h_lim:
                continue
            hl_m = float(env["hl"][kk] + tcl * (env["hl"][kk + 1] - env["hl"][kk]))
            hr_m = float(env["hr"][kk] + tcl * (env["hr"][kk + 1] - env["hr"][kk]))
            ux, uy = float(env["u"][kk, 0]), float(env["u"][kk, 1])
            lat_v = (float(flat_b[pi_b, 0]) - float(px[pi_b, kk])) * ux + (float(flat_b[pi_b, 1]) - float(py[pi_b, kk])) * uy
            if not bool(is_sidewall[ti_loc]) and self_th_b >= 3.95:
                l_lim_b = max(0.20, hl_m - TUNNEL_SHOULDER + 0.10)
                r_lim_b = max(0.20, hr_m - TUNNEL_SHOULDER + 0.10)
                if -r_lim_b < lat_v < l_lim_b:
                    bad_b[pi_b] = True
            elif (-hr_m + 0.20) < lat_v < (hl_m - 0.20):
                bad_b[pi_b] = True
        drop_b = bad_b.reshape(nc, nk_s).any(axis=1)
        keep[c_idx[drop_b]] = False
    if self_loop and tri_s is not None and bi < len(bore_envs) and len(bore_envs[bi]["p0"]):
        env = bore_envs[bi]
        sw_pos_sl = np.flatnonzero(is_sidewall & keep[c_idx])
        if len(sw_pos_sl):
            flat_sl = samp_k[sw_pos_sl].reshape(-1, 3)
            dx = flat_sl[:, 0:1] - env["p0"][None, :, 0]
            dy = flat_sl[:, 1:2] - env["p0"][None, :, 1]
            t0 = (dx * env["ab"][None, :, 0] + dy * env["ab"][None, :, 1]) / env["l2"][None, :]
            tc = np.clip(t0, 0.0, 1.0)
            px = env["p0"][None, :, 0] + tc * env["ab"][None, :, 0]
            py = env["p0"][None, :, 1] + tc * env["ab"][None, :, 1]
            dd = dnp.hypot(flat_sl[:, 0:1] - px, flat_sl[:, 1:2] - py)
            s_mids = env["s"][:-1] + 0.5 * env["seg_len"]
            hw_sl = max(float(np.max(env["hl"])), float(np.max(env["hr"])))
            min_arc = max(8.0, 2.5 * hw_sl)
            sw_h_lim = min(env["th"] - 0.25, max(4.15, env["spring_h"] + 0.35))
            bad_sl = np.zeros(len(flat_sl), dtype=bool)
            for pi_s in range(len(flat_sl)):
                loc_i = pi_s // nk_s
                s_own = float(tri_s[c_idx[sw_pos_sl[loc_i]]])
                far_k = np.flatnonzero(np.abs(s_mids - s_own) >= min_arc)
                if not len(far_k):
                    continue
                kk = int(far_k[int(np.argmin(dd[pi_s, far_k]))])
                tu = float(t0[pi_s, kk])
                tcl = float(tc[pi_s, kk])
                if (kk == 0 and tu < -0.55 / max(float(env["seg_len"][0]), 1e-6)) or (
                    kk == len(env["p0"]) - 1 and tu > 1.0 + 0.55 / max(float(env["seg_len"][-1]), 1e-6)
                ):
                    continue
                z_m = float(env["z"][kk] + tcl * (env["z"][kk + 1] - env["z"][kk]))
                zv = float(flat_sl[pi_s, 2])
                if zv < z_m + 0.15 or zv > z_m + sw_h_lim:
                    continue
                hl_m = float(env["hl"][kk] + tcl * (env["hl"][kk + 1] - env["hl"][kk]))
                hr_m = float(env["hr"][kk] + tcl * (env["hr"][kk + 1] - env["hr"][kk]))
                ux, uy = float(env["u"][kk, 0]), float(env["u"][kk, 1])
                lat_v = (float(flat_sl[pi_s, 0]) - float(px[pi_s, kk])) * ux + (float(flat_sl[pi_s, 1]) - float(py[pi_s, kk])) * uy
                if (-hr_m + 0.15) < lat_v < (hl_m - 0.15):
                    bad_sl[pi_s] = True
            drop_sl = bad_sl.reshape(len(sw_pos_sl), nk_s).any(axis=1)
            keep[c_idx[sw_pos_sl[drop_sl]]] = False
    if len(lane_envs) >= 2:
        self_mid = bore_envs[bi]["mid"] if bi < len(bore_envs) else None
        self_z = bore_envs[bi]["z"] if bi < len(bore_envs) else None
        self_z_med = float(np.median(self_z)) if (self_z is not None and len(self_z)) else None
        sw_pos = np.flatnonzero(is_sidewall)
        if len(sw_pos):
            flat4 = samp_k[sw_pos].reshape(-1, 3)
            bad_lane = np.zeros(len(flat4), dtype=bool)
            for _ln_idx, ln in enumerate(lane_envs):
                if cx_max < ln["x_min"] - 2.5 or cx_min > ln["x_max"] + 2.5 or cy_max < ln["y_min"] - 2.5 or cy_min > ln["y_max"] + 2.5:
                    continue
                is_own_lane = False
                if self_mid is not None and len(self_mid) and len(ln["p0"]):
                    ln_mid_pt = ln["p0"][len(ln["p0"]) // 2] + 0.5 * ln["ab"][len(ln["ab"]) // 2]
                    d_own = float(np.min(dnp.hypot(self_mid[:, 0] - ln_mid_pt[0], self_mid[:, 1] - ln_mid_pt[1])))
                    z_own_ok = self_z_med is None or abs(float(np.median(ln["z"])) - self_z_med) < 0.60
                    is_own_lane = d_own < 0.45 and z_own_ok
                if is_shoulder and is_own_lane:
                    continue
                seg_l_ln = np.sqrt(ln["l2"])
                dx = flat4[:, 0:1] - ln["p0"][None, :, 0]
                dy = flat4[:, 1:2] - ln["p0"][None, :, 1]
                t0 = (dx * ln["ab"][None, :, 0] + dy * ln["ab"][None, :, 1]) / ln["l2"][None, :]
                ln_portal = ln.get("portal") or (False, False)
                t_lo = np.zeros(len(seg_l_ln), np.float64)
                t_hi = np.ones(len(seg_l_ln), np.float64)
                t_lo[0] = (-0.55 / max(float(seg_l_ln[0]), 1e-6)) if ln_portal[0] else (-2.5 / max(float(seg_l_ln[0]), 1e-6))
                t_hi[-1] = (1.0 + 0.55 / max(float(seg_l_ln[-1]), 1e-6)) if ln_portal[1] else (1.0 + 2.5 / max(float(seg_l_ln[-1]), 1e-6))
                tc_ext = np.clip(t0, t_lo[None, :], t_hi[None, :])
                px = ln["p0"][None, :, 0] + tc_ext * ln["ab"][None, :, 0]
                py = ln["p0"][None, :, 1] + tc_ext * ln["ab"][None, :, 1]
                dd = dnp.hypot(flat4[:, 0:1] - px, flat4[:, 1:2] - py)
                ks = np.argmin(dd, axis=1)
                lim_d = (ln["hw_p"] - 0.08) if is_own_lane else (ln["hw_p"] + 0.30)
                for pi in range(len(flat4)):
                    if bad_lane[pi]:
                        continue
                    kk = int(ks[pi])
                    if (kk == 0 and ln_portal[0] and float(t0[pi, kk]) < t_lo[0]) or (
                        kk == len(seg_l_ln) - 1 and ln_portal[1] and float(t0[pi, kk]) > t_hi[-1]
                    ):
                        continue
                    d_xy = float(dd[pi, kk])
                    if d_xy >= lim_d:
                        continue
                    tcl = float(np.clip(t0[pi, kk], 0.0, 1.0))
                    z_ln = float(ln["z"][kk] + tcl * (ln["z"][kk + 1] - ln["z"][kk]))
                    zv = float(flat4[pi, 2])
                    dz_seg_ln = abs(float(ln["z"][kk + 1] - ln["z"][kk])) / max(float(seg_l_ln[kk]), 1e-6)
                    z_lo_off = 0.04 if dz_seg_ln > 0.35 else 0.16
                    if zv < z_ln + z_lo_off or zv > z_ln + min(ln["th"] - 0.25, 4.10):
                        continue
                    bad_lane[pi] = True
            drop_tri = bad_lane.reshape(len(sw_pos), nk_s).any(axis=1)
            keep[c_idx[sw_pos[drop_tri]]] = False
        cr_pos = np.flatnonzero(~is_sidewall)
        self_env = bore_envs[bi] if (bi < len(bore_envs) and len(bore_envs[bi]["p0"])) else None
        self_own_keys = self_env.get("own_keys", ()) if self_env is not None else ()
        if len(cr_pos) and self_env is not None:
            flat_cr = samp_k[cr_pos].reshape(-1, 3)
            dx_s = flat_cr[:, 0:1] - self_env["p0"][None, :, 0]
            dy_s = flat_cr[:, 1:2] - self_env["p0"][None, :, 1]
            tc_s = np.clip(
                (dx_s * self_env["ab"][None, :, 0] + dy_s * self_env["ab"][None, :, 1]) / self_env["l2"][None, :],
                0.0, 1.0,
            )
            px_s = self_env["p0"][None, :, 0] + tc_s * self_env["ab"][None, :, 0]
            py_s = self_env["p0"][None, :, 1] + tc_s * self_env["ab"][None, :, 1]
            ks_s = np.argmin(dnp.hypot(flat_cr[:, 0:1] - px_s, flat_cr[:, 1:2] - py_s), axis=1)
            idx_a = np.arange(len(flat_cr))
            tcl_s = tc_s[idx_a, ks_s]
            z_self_arr = self_env["z"][ks_s] + tcl_s * (self_env["z"][ks_s + 1] - self_env["z"][ks_s])
            z_self_min = float(z_self_arr.min())
            bad_cr = np.zeros(len(flat_cr), dtype=bool)
            dz_min_cr = 0.60 if sub_flat_roof else 2.00
            lat_pad_cr = 0.55 if sub_flat_roof else (0.10 if float(self_env["th"]) >= 3.95 else 0.28)
            z_lo_cr = -0.18 if sub_flat_roof else -0.12
            for ln in lane_envs:
                if ln.get("road_key") and ln["road_key"] == self_env.get("road_key"):
                    continue
                if float(ln["z"].max()) <= z_self_min + dz_min_cr:
                    continue
                if cx_max < ln["x_min"] - 1.0 or cx_min > ln["x_max"] + 1.0 or cy_max < ln["y_min"] - 1.0 or cy_min > ln["y_max"] + 1.0:
                    continue
                dx = flat_cr[:, 0:1] - ln["p0"][None, :, 0]
                dy = flat_cr[:, 1:2] - ln["p0"][None, :, 1]
                t0 = (dx * ln["ab"][None, :, 0] + dy * ln["ab"][None, :, 1]) / ln["l2"][None, :]
                tc = np.clip(t0, 0.0, 1.0)
                px = ln["p0"][None, :, 0] + tc * ln["ab"][None, :, 0]
                py = ln["p0"][None, :, 1] + tc * ln["ab"][None, :, 1]
                dd = dnp.hypot(flat_cr[:, 0:1] - px, flat_cr[:, 1:2] - py)
                ks = np.argmin(dd, axis=1)
                z_hi_off = min(ln["th"] - 0.25, 3.12) if sub_flat_roof else (ln["th"] - 0.25)
                for pi in range(len(flat_cr)):
                    if bad_cr[pi]:
                        continue
                    kk = int(ks[pi])
                    tu = float(t0[pi, kk])
                    if (kk == 0 and tu < 0.0) or (kk == len(ln["p0"]) - 1 and tu > 1.0):
                        continue
                    if float(dd[pi, kk]) >= ln["hw_p"] + lat_pad_cr:
                        continue
                    tcl = float(tc[pi, kk])
                    z_ln = float(ln["z"][kk] + tcl * (ln["z"][kk + 1] - ln["z"][kk]))
                    if z_ln <= float(z_self_arr[pi]) + dz_min_cr:
                        continue
                    zv = float(flat_cr[pi, 2])
                    if z_ln + z_lo_cr <= zv <= z_ln + z_hi_off:
                        bad_cr[pi] = True
            keep[c_idx[cr_pos[bad_cr.reshape(len(cr_pos), nk_s).any(axis=1)]]] = False
    if road_envs:
        sw_pos_r = np.flatnonzero(is_sidewall & keep[c_idx])
        self_env_r = bore_envs[bi] if (bi < len(bore_envs) and len(bore_envs[bi]["p0"])) else None
        if len(sw_pos_r) and self_env_r is not None:
            flat_r = samp_k[sw_pos_r].reshape(-1, 3)
            dx_sr = flat_r[:, 0:1] - self_env_r["p0"][None, :, 0]
            dy_sr = flat_r[:, 1:2] - self_env_r["p0"][None, :, 1]
            tc_sr = np.clip(
                (dx_sr * self_env_r["ab"][None, :, 0] + dy_sr * self_env_r["ab"][None, :, 1]) / self_env_r["l2"][None, :],
                0.0, 1.0,
            )
            px_sr = self_env_r["p0"][None, :, 0] + tc_sr * self_env_r["ab"][None, :, 0]
            py_sr = self_env_r["p0"][None, :, 1] + tc_sr * self_env_r["ab"][None, :, 1]
            ks_sr = np.argmin(dnp.hypot(flat_r[:, 0:1] - px_sr, flat_r[:, 1:2] - py_sr), axis=1)
            ia_sr = np.arange(len(flat_r))
            tcl_sr = tc_sr[ia_sr, ks_sr]
            z_sr = self_env_r["z"][ks_sr] + tcl_sr * (self_env_r["z"][ks_sr + 1] - self_env_r["z"][ks_sr])
            gr_sr = (
                (self_gr[ks_sr] + tcl_sr * (self_gr[ks_sr + 1] - self_gr[ks_sr]))
                if (self_gr is not None and len(self_gr) == len(self_env_r["z"])) else None
            )
            bad_r = np.zeros(len(flat_r), dtype=bool)
            self_rk_sw = self_env_r.get("road_key")
            for renv in road_envs:
                if renv["is_tunnel"]:
                    continue
                if cx_max < renv["x_min"] or cx_min > renv["x_max"] or cy_max < renv["y_min"] or cy_min > renv["y_max"]:
                    continue
                has_rz = bool(renv["has_z"] or renv.get("portal_ground"))
                if not has_rz and gr_sr is None:
                    continue
                dx = flat_r[:, 0:1] - renv["p0"][None, :, 0]
                dy = flat_r[:, 1:2] - renv["p0"][None, :, 1]
                t0 = (dx * renv["ab"][None, :, 0] + dy * renv["ab"][None, :, 1]) / renv["l2"][None, :]
                tc = np.clip(t0, 0.0, 1.0)
                px = renv["p0"][None, :, 0] + tc * renv["ab"][None, :, 0]
                py = renv["p0"][None, :, 1] + tc * renv["ab"][None, :, 1]
                dd = dnp.hypot(flat_r[:, 0:1] - px, flat_r[:, 1:2] - py)
                ks = np.argmin(dd, axis=1)
                lim_r = renv["hw_p"] - 0.12
                if lim_r <= 0.25:
                    continue
                # Cull sidewall shards grazing even 0.02 m above a distinct fixed road/deck lane while keeping 0.22 m
                # clearance for same-road continuations and ground-only roads.
                diff_road_sw = not (self_rk_sw and renv.get("road_key") == self_rk_sw)
                z_lo_sw = 0.02 if (renv["has_z"] and diff_road_sw) else 0.22
                for pi in range(len(flat_r)):
                    if bad_r[pi]:
                        continue
                    kk = int(ks[pi])
                    tu = float(t0[pi, kk])
                    if (kk == 0 and tu < 0.0) or (kk == len(renv["p0"]) - 1 and tu > 1.0):
                        continue
                    if float(dd[pi, kk]) >= lim_r:
                        continue
                    tcl = float(tc[pi, kk])
                    zv = float(flat_r[pi, 2])
                    if renv["has_z"]:
                        z_r = float(renv["z"][kk] + tcl * (renv["z"][kk + 1] - renv["z"][kk]))
                    elif renv.get("portal_ground"):
                        s_r = float(renv["s"][kk] + tcl * renv["seg_len"][kk])
                        if not ((renv["p_end0"] and s_r <= 45.0) or (renv["p_end1"] and (renv["L"] - s_r) <= 45.0)):
                            if gr_sr is None or float(gr_sr[pi]) >= float(z_sr[pi]) + 3.6:
                                continue
                            z_r = float(z_sr[pi])
                        else:
                            z_r = float(renv["z"][kk] + tcl * (renv["z"][kk + 1] - renv["z"][kk]))
                            if abs(z_r - float(z_sr[pi])) > 3.2:
                                continue
                    else:
                        if float(gr_sr[pi]) >= float(z_sr[pi]) + 3.6:
                            continue
                        z_r = float(z_sr[pi])
                    if z_r + z_lo_sw <= zv <= z_r + renv["h_clear"]:
                        bad_r[pi] = True
            keep[c_idx[sw_pos_r[bad_r.reshape(len(sw_pos_r), nk_s).any(axis=1)]]] = False
        cr_pos_r = np.flatnonzero((~is_sidewall) & keep[c_idx])
        if len(cr_pos_r):
            flat_cr = samp_k[cr_pos_r].reshape(-1, 3)
            dx_sc = flat_cr[:, 0:1] - self_env_r["p0"][None, :, 0]
            dy_sc = flat_cr[:, 1:2] - self_env_r["p0"][None, :, 1]
            tc_sc = np.clip(
                (dx_sc * self_env_r["ab"][None, :, 0] + dy_sc * self_env_r["ab"][None, :, 1]) / self_env_r["l2"][None, :],
                0.0, 1.0,
            )
            px_sc = self_env_r["p0"][None, :, 0] + tc_sc * self_env_r["ab"][None, :, 0]
            py_sc = self_env_r["p0"][None, :, 1] + tc_sc * self_env_r["ab"][None, :, 1]
            ks_sc = np.argmin(dnp.hypot(flat_cr[:, 0:1] - px_sc, flat_cr[:, 1:2] - py_sc), axis=1)
            ia_sc = np.arange(len(flat_cr))
            tcl_sc = tc_sc[ia_sc, ks_sc]
            z_sc = self_env_r["z"][ks_sc] + tcl_sc * (self_env_r["z"][ks_sc + 1] - self_env_r["z"][ks_sc])
            gr_sc = (
                (self_gr[ks_sc] + tcl_sc * (self_gr[ks_sc + 1] - self_gr[ks_sc]))
                if (self_gr is not None and len(self_gr) == len(self_env_r["z"])) else None
            )
            bad_cr = np.zeros(len(flat_cr), dtype=bool)
            self_rk_r = self_env_r.get("road_key")
            for renv in road_envs:
                if renv["is_tunnel"] or (not renv["has_z"] and gr_sc is None):
                    continue
                if cx_max < renv["x_min"] or cx_min > renv["x_max"] or cy_max < renv["y_min"] or cy_min > renv["y_max"]:
                    continue
                dx = flat_cr[:, 0:1] - renv["p0"][None, :, 0]
                dy = flat_cr[:, 1:2] - renv["p0"][None, :, 1]
                t0 = (dx * renv["ab"][None, :, 0] + dy * renv["ab"][None, :, 1]) / renv["l2"][None, :]
                tc = np.clip(t0, 0.0, 1.0)
                px = renv["p0"][None, :, 0] + tc * renv["ab"][None, :, 0]
                py = renv["p0"][None, :, 1] + tc * renv["ab"][None, :, 1]
                dd = dnp.hypot(flat_cr[:, 0:1] - px, flat_cr[:, 1:2] - py)
                ks = np.argmin(dd, axis=1)
                lim_cr = renv["hw_p"] + 0.15
                z_hi_cr = min(float(renv["h_clear"]), 3.95) if renv["has_z"] else 2.80
                for pi in range(len(flat_cr)):
                    if bad_cr[pi]:
                        continue
                    kk = int(ks[pi])
                    tu = float(t0[pi, kk])
                    if (kk == 0 and tu < 0.0) or (kk == len(renv["p0"]) - 1 and tu > 1.0):
                        continue
                    if float(dd[pi, kk]) >= lim_cr:
                        continue
                    tcl = float(tc[pi, kk])
                    z_r = (
                        float(renv["z"][kk] + tcl * (renv["z"][kk + 1] - renv["z"][kk]))
                        if renv["has_z"] else float(gr_sc[pi])
                    )
                    # Allow a distinct elevated crossing road/deck 0.35..1.5 m above a plunging tunnel floor
                    # to cull ceiling triangles hanging low across its traffic lane, while keeping flush and
                    # same-road continuations untouched.
                    diff_road = not (self_rk_r and renv.get("road_key") == self_rk_r)
                    min_dz_cr = 0.35 if (renv["has_z"] and diff_road) else 1.5
                    if z_r < float(z_sc[pi]) + min_dz_cr:
                        continue
                    zv = float(flat_cr[pi, 2])
                    # Preserve buried tunnel crowns grazing only the outer shoulder of an adjacent sub-grade ramp
                    # buried >= 2.5 m below the tunnel's surface ground (gr_sc); surface roads and central crossings
                    # still cull intruding crowns normally. Check the triangle centroid distance (samp_k[:, 0]) so an
                    # outer edge vertex touching the ramp curb cannot wipe out an entire buried ceiling triangle.
                    pi_cen = (pi // nk_s) * nk_s
                    d_cen_r = float(dd[pi_cen, int(ks[pi_cen])])
                    if (renv["has_z"] and gr_sc is not None
                            and float(gr_sc[pi]) - z_r >= 2.50
                            and zv <= float(gr_sc[pi]) - 0.25
                            and (float(dd[pi, kk]) >= renv["hw_p"] - 1.20
                                 or d_cen_r >= renv["hw_p"] - 0.90)):
                        continue
                    if z_r + 0.18 <= zv <= z_r + z_hi_cr:
                        bad_cr[pi] = True
            keep[c_idx[cr_pos_r[bad_cr.reshape(len(cr_pos_r), nk_s).any(axis=1)]]] = False
    return tri[keep]


def _drop_trimmed_cover_walls(cov_mesh, mid_rel, u, hw, wl_k, wr_k):
    """Drop portals.cover concrete side-wall triangles along seam-trimmed (wall_lr < hw - 0.05) sides."""
    Pm, Tm, UVm, Cm = cov_mesh
    Tm = np.asarray(Tm, np.int64)
    Cm = np.asarray(Cm, np.int64)
    if len(Tm) == 0 or wl_k is None or wr_k is None or len(mid_rel) < 2:
        return cov_mesh
    Pm_arr = np.asarray(Pm, np.float64)
    keep = np.ones(len(Tm), dtype=bool)
    conc_idx = np.flatnonzero(Cm == 0)
    if len(conc_idx) == 0:
        return cov_mesh
    cen_xy = Pm_arr[Tm[conc_idx], :2].mean(axis=1)
    d2 = np.sum(dnp.sq(cen_xy[:, None, :] - mid_rel[None, :, :]), axis=2)
    st = np.argmin(d2, axis=1)
    uu = u[st]
    lat = np.sum((cen_xy - mid_rel[st]) * uu, axis=1)
    wl_s = wl_k[st]
    wr_s = wr_k[st]
    drop_l = (lat > 0.20 * float(hw)) & (wl_s < float(hw) - 0.05)
    drop_r = (lat < -0.20 * float(hw)) & (wr_s < float(hw) - 0.05)
    keep[conc_idx[drop_l | drop_r]] = False
    return (Pm, Tm[keep], UVm, Cm[keep])


def tunnel(chunks, origin, walls=()):
    """The tunnels of a tile as one colliding mesh: around every "tunnel" chunk (its road surface: a deck, deck()
    makes its slab) a tube of concrete (TUNNEL_SIDE) faced inwards: shoulders, walls and a vault TUNNEL_H over the
    floor; at a chunk end that is a portal ("portal") a face around the opening, seen from both sides. (positions,
    tris, uvs, materials, tri material index) or None. Pure."""
    tc = [c for c in chunks if c.get("tunnel") and not c.get("no_tube")]     # (twins: one tube_only round both)
    rb = [(r, c) for r, c in zip(ribbons(tc), tc) if r[5] is not None] if tc else []
    import fences
    extra_walls = fences.take_bridge_noise_walls(origin, chunks)
    if extra_walls:
        walls = list(walls) + extra_walls
    if walls:
        walls = fences.taper_tunnel_noise_walls(walls, chunks)
    if not rb and not walls:
        return None
    P, T, UV, M = [], [], [], []           # M: per T entry its material index (0 concrete, 1 lamps, 2 stone, 3 dark stone,
                                            # 4 soil)
    origin_arr = np.asarray(origin, np.float64)
    bore_envs = _precompute_bore_envs(rb, origin_arr) if rb else []
    lane_envs = _precompute_lane_envs(chunks, rb, origin_arr) if rb else []
    road_envs = _precompute_road_envs(chunks, origin_arr, lane_envs=lane_envs) if (walls or rb) else []
    nv = _retaining_walls(walls, origin_arr, P, T, UV, M, 0, bore_envs=bore_envs, road_envs=road_envs) if walls else 0
    for bi, ((left, right, v, _, _, z), c) in enumerate(rb):
        # a piece ending at a tile edge reaches TUNNEL_OVERLAP past it: the next tile's piece meets it there without a
        # hairline of daylight (2026-10-17, inside Eisenhower)
        left, right, v, z = left.copy(), right.copy(), np.asarray(v, np.float64).copy(), z.copy()
        skip_ov, flare_l, flare_r = _joint_end_adjustments(bi, left, right, z, c, bore_envs, origin_arr)
        left, right, v, z = _densify_ribbon_near_bores(bi, left, right, v, z, bore_envs, origin_arr)
        # Subdivide steep tunnel ribbon segments (|dz| > 0.55 m) so ceiling triangle centroids stay close to true local roof height.
        if len(left) >= 2:
            mid_st = 0.5 * (left + right)
            ds_st = dnp.hypot(*np.diff(mid_st, axis=0).T)
            dz_st = np.abs(np.diff(z))
            if np.any((dz_st > 0.55) & (ds_st > 1.2)):
                l_out, r_out, v_out, z_out = [left[0:1]], [right[0:1]], [v[0:1]], [z[0:1]]
                for si in range(len(dz_st)):
                    if dz_st[si] > 0.55 and ds_st[si] > 1.2:
                        ns = max(2, int(dmath.ceil(float(dz_st[si]) / 0.50)))
                        t = np.arange(1, ns + 1, dtype=np.float64) / float(ns)
                        l_out.append(left[si] + t[:, None] * (left[si + 1] - left[si]))
                        r_out.append(right[si] + t[:, None] * (right[si + 1] - right[si]))
                        v_out.append(v[si] + t * (v[si + 1] - v[si]))
                        z_out.append(z[si] + t * (z[si + 1] - z[si]))
                    else:
                        l_out.append(left[si + 1:si + 2])
                        r_out.append(right[si + 1:si + 2])
                        v_out.append(v[si + 1:si + 2])
                        z_out.append(z[si + 1:si + 2])
                left = np.vstack(l_out)
                right = np.vstack(r_out)
                v = np.concatenate(v_out)
                z = np.concatenate(z_out)
        mid0 = (left + right) / 2
        shell_stop = c.get("shell_stop") or (False, False)
        for ei, (at, nb) in enumerate(((0, 1), (-1, -2))):
            if skip_ov[ei] or shell_stop[ei] or len(left) < 2:
                continue
            seg_m = float(dnp.hypot(*(mid0[at] - mid0[nb])))
            for arr in (left, right):
                t = arr[at] - arr[nb]
                arr[at] += t / max(float(dnp.hypot(*t)), 1e-9) * TUNNEL_OVERLAP
            if seg_m > 1e-6:
                z[at] += (z[at] - z[nb]) * (TUNNEL_OVERLAP / seg_m)
        mid = (left + right) / 2
        lat = left - right
        lw = np.maximum(dnp.hypot(lat[:, 0], lat[:, 1]), 1e-9)
        u = lat / lw[:, None]                               # unit left
        w_med = float(np.median(lw))
        hw = w_med / 2 + TUNNEL_SHOULDER
        miter = np.clip(lw / max(w_med, 1e-6), 1.0, 1.8)
        th = float(c.get("tunnel_h") or TUNNEL_H)
        br_capped = False
        # Cap tunnel vault under fixed non-tunnel overhead bridge decks present in the same tile.
        seg_dz_max = float(np.max(np.abs(np.diff(z)))) if len(z) >= 2 else 0.0
        seg_ds_min = float(np.min(np.maximum(dnp.hypot(*np.diff(mid, axis=0).T), 1e-6))) if len(mid) >= 2 else 1.0
        is_steep_ramp = (seg_dz_max / seg_ds_min) > 0.35
        if 4.65 < th <= TUNNEL_H + 0.50 and not is_steep_ramp and road_envs:
            mid_rel_b = mid - origin_arr[:2]
            z_rel_b = z - float(origin_arr[2])
            mx0, mx1 = float(mid_rel_b[:, 0].min()) - hw, float(mid_rel_b[:, 0].max()) + hw
            my0, my1 = float(mid_rel_b[:, 1].min()) - hw, float(mid_rel_b[:, 1].max()) + hw
            best_th = th
            for renv in road_envs:
                if renv["is_tunnel"] or not renv["has_z"]:
                    continue
                if mx1 < renv["x_min"] or mx0 > renv["x_max"] or my1 < renv["y_min"] or my0 > renv["y_max"]:
                    continue
                if float(renv["z"].min()) >= float(z_rel_b.max()) + th + 0.15:
                    continue
                if float(renv["z"].max()) <= float(z_rel_b.min()) + 5.00:
                    continue
                dx_br = mid_rel_b[:, 0:1] - renv["p0"][None, :, 0]
                dy_br = mid_rel_b[:, 1:2] - renv["p0"][None, :, 1]
                tc_br = np.clip((dx_br * renv["ab"][None, :, 0] + dy_br * renv["ab"][None, :, 1]) / renv["l2"][None, :], 0.0, 1.0)
                px_br = renv["p0"][None, :, 0] + tc_br * renv["ab"][None, :, 0]
                py_br = renv["p0"][None, :, 1] + tc_br * renv["ab"][None, :, 1]
                dd_br = dnp.hypot(mid_rel_b[:, 0:1] - px_br, mid_rel_b[:, 1:2] - py_br)
                ks_br = np.argmin(dd_br, axis=1)
                for si_b in range(len(mid_rel_b)):
                    kk_b = int(ks_br[si_b])
                    if float(dd_br[si_b, kk_b]) <= hw + renv["hw_p"] - 0.5:
                        tcl_b = float(tc_br[si_b, kk_b])
                        z_br = float(renv["z"][kk_b] + tcl_b * (renv["z"][kk_b + 1] - renv["z"][kk_b]))
                        h_br = z_br - float(z_rel_b[si_b])
                        if 5.10 <= h_br < th + 0.15:
                            cand_th = max(4.55, h_br - 0.55)
                            if cand_th < best_th:
                                best_th = cand_th
            if best_th < th - 0.10:
                th = round(best_th, 3)
                br_capped = True
        low = th < TUNNEL_H - 0.05                          # a low arch: stone, a short portal face
        # (a major road's low arch in concrete, as its cutting's walls: the Gotthard road tunnel's portal, a cut-and-cover
        # box under the meadow at Goeschenen, stood as a park's stone arch, 2026-10-28)
        stone = low and not c.get("concrete") and not br_capped
        mat = 3 if stone else 5                               # (its portal faces: 2, the stone in daylight; a full
                                                            # tube's inside: 5, TUNNEL_INNER)
        sec = _tunnel_section(hw, th, low, box=low and not stone and portals.ON)    # (a major road's low tube: a box)
        if c.get("row"):
            # (a kerb TUBE_KERB_M high along each wall. t1g, BNE_ROADSYS=surface: the one tube round a row of underwater bores, roads.bore_rows: its shoulders
            # at the floors' mean stood 1-5 cm off the outer bores' floors where they ease to their portals, a lip all
            # along each wall)
            sec = sec.copy()
            sec[[0, 1, -2, -1], 1] = TUBE_KERB_M
        k, m = len(mid), len(sec)
        wl_k, wr_k = _interp_wall_lr(c, mid0, hw)
        if wl_k is not None:
            min_own_w = 0.5 * w_med + 0.05
            wl_k = np.maximum(wl_k, min_own_w)
            wr_k = np.maximum(wr_k, min_own_w)
        if any(x is not None for x in flare_l + flare_r) and k >= 2:
            if wl_k is None:
                wl_k = np.full(k, hw, np.float64)
                wr_k = np.full(k, hw, np.float64)
            else:
                wl_k, wr_k = wl_k.copy(), wr_k.copy()
            s_fl = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid, axis=0).T))]
            tot_fl = float(s_fl[-1])
            ramp_m = min(3.0, max(0.8, 0.35 * tot_fl))
            for ei, d_arr in ((0, s_fl), (1, tot_fl - s_fl)):
                w_ramp = np.clip(1.0 - d_arr / ramp_m, 0.0, 1.0)
                if flare_l[ei] is not None:
                    wl_k = np.maximum(wl_k, wl_k * (1.0 - w_ramp) + float(flare_l[ei]) * w_ramp)
                if flare_r[ei] is not None:
                    wr_k = np.maximum(wr_k, wr_k * (1.0 - w_ramp) + float(flare_r[ei]) * w_ramp)
        rows = np.empty((m, k, 3))
        if wl_k is not None:
            for j, (off, h) in enumerate(sec):
                scale = np.maximum((wl_k / max(hw, 1e-6)) if off >= 0.0 else (wr_k / max(hw, 1e-6)), miter)
                rows[j, :, :2] = mid + u * (off * scale)[:, None]
                rows[j, :, 2] = z + h
        else:
            for j, (off, h) in enumerate(sec):
                rows[j, :, :2] = mid + u * (off * miter)[:, None]
                rows[j, :, 2] = z + h
        if c.get("shoulder_dz") is not None:
            # The vault stays on the shared axis. Each shoulder lands on its own bore's slab.
            from roadmarkings import arc
            stations = arc(np.asarray(c["n"], np.float64))
            offsets = np.asarray(c["shoulder_dz"], np.float64)
            along = v * float(c["tl"])
            rows[:2, :, 2] += dnp.interp(along, stations, offsets[:, 0])
            rows[-2:, :, 2] += dnp.interp(along, stations, offsets[:, 1])
        rows -= origin
        # inward: towards the tube's axis (a point th / 2 over the floor's centre)
        axis = np.c_[mid, z + th / 2] - origin
        self_loop_b = bi < len(bore_envs) and _bore_is_self_looping(bore_envs[bi])
        tri_s_arr = None
        if self_loop_b and k >= 2:
            s_mid_b = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid, axis=0).T))]
            s_seg_b = 0.5 * (s_mid_b[:-1] + s_mid_b[1:])
            tri_s_arr = np.concatenate([s_seg_b, s_seg_b])
        self_gr_b = None
        if bi < len(bore_envs) and c.get("ground") is not None and len(c["ground"]) == len(c["n"]) and len(c["n"]) >= 2:
            cn_g = np.asarray(c["n"], np.float64)[:, :2]
            sc_g = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(cn_g, axis=0).T))]
            sm_g = bore_envs[bi]["s"]
            self_gr_b = (
                dnp.interp(sm_g * (sc_g[-1] / max(float(sm_g[-1]), 1e-9)), sc_g, np.asarray(c["ground"], np.float64))
                - float(origin_arr[2])
            )
        along_stone = np.concatenate(([0.0], np.cumsum(dnp.hypot(*np.diff(mid, axis=0).T)))) if stone else None
        has_elev_sib = False
        if low and not stone and portals.ON and len(lane_envs) >= 2:
            z_b_min = float(np.min(z)) - float(origin_arr[2])
            self_rk_b = bore_envs[bi].get("road_key") if bi < len(bore_envs) else None
            has_elev_sib = any(
                (ln.get("road_key") != self_rk_b) and float(ln["z"].max()) > z_b_min + 1.5
                for ln in lane_envs
            )
            if has_elev_sib and th < 3.60 and bi < len(bore_envs):
                my_env = bore_envs[bi]
                has_stacked_over = any(
                    be_i != bi and be.get("road_key") != self_rk_b
                    and float(be["z"].max()) + float(be["th"]) > z_b_min + 6.2
                    and not (
                        be["x_max"] < my_env["x_min"] - 4.0 or be["x_min"] > my_env["x_max"] + 4.0
                        or be["y_max"] < my_env["y_min"] - 4.0 or be["y_min"] > my_env["y_max"] + 4.0
                    )
                    for be_i, be in enumerate(bore_envs)
                )
                if has_stacked_over:
                    has_elev_sib = False
        for j in range(m - 1):
            a_full, b_full = rows[j], rows[j + 1]
            span_j = float(np.max(dnp.hypot(b_full[:, 0] - a_full[:, 0], b_full[:, 1] - a_full[:, 1])))
            nsub_j = 1
            if not stone and th >= 4.2 and (len(bore_envs) >= 2 or len(lane_envs) >= 2) and span_j > 11.5 and abs(float(sec[j + 1, 1] - sec[j, 1])) <= 0.65:
                nsub_j = min(12, max(2, int(dmath.ceil(span_j / 1.8))))
            elif has_elev_sib and span_j > 5.0 and abs(float(sec[j + 1, 1] - sec[j, 1])) <= 0.05:
                nsub_j = min(12, max(2, int(dmath.ceil(span_j / 1.8))))
            sj_full = float(dnp.hypot(*(sec[min(j + 1, m - 1)] - sec[j]))) if stone else 0.0
            s0_full = float(np.sum(dnp.hypot(*np.diff(sec[:j + 1], axis=0).T))) if (stone and j) else 0.0
            for sub_k in range(nsub_j):
                f0_s = float(sub_k) / float(nsub_j)
                f1_s = float(sub_k + 1) / float(nsub_j)
                a = a_full * (1.0 - f0_s) + b_full * f0_s if nsub_j > 1 else a_full
                b = a_full * (1.0 - f1_s) + b_full * f1_s if nsub_j > 1 else b_full
                P.append(np.concatenate([a, b]))
                if stone:                                       # the stone at its scale: around the section, along
                    u0_s = s0_full + sj_full * f0_s
                    u1_s = s0_full + sj_full * f1_s
                    UV.append(np.column_stack((np.concatenate((np.full(k, u0_s), np.full(k, u1_s))) / STONE_UV_M, np.concatenate((along_stone, along_stone)) / STONE_UV_M)))
                else:
                    u0_c = (j + f0_s) / 4.0
                    u1_c = (j + f1_s) / 4.0
                    UV.append(np.column_stack((np.concatenate((np.full(k, u0_c), np.full(k, u1_c))), np.concatenate((v, v)))))
                i = np.arange(k - 1)
                A, A1, B, B1 = nv + i, nv + i + 1, nv + k + i, nv + k + i + 1
                tri = np.concatenate([np.stack([A, B, B1], 1), np.stack([A, B1, A1], 1)])
                pts = np.concatenate(P)
                nrm = np.cross(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]])
                cen = (pts[tri[:, 0]] + pts[tri[:, 1]] + pts[tri[:, 2]]) / 3
                ax = np.concatenate([axis[i], axis[i]])
                flip = (nrm * (ax - cen)).sum(1) < 0
                tri[flip] = tri[flip][:, ::-1]
                nrm[flip] = -nrm[flip]
                if 0 <= j <= m - 2 and (len(bore_envs) >= 2 or len(lane_envs) >= 2 or bool(road_envs) or self_loop_b):
                    tri = _filter_intruding_sidewall_tris(
                        tri, pts, cen, nrm, bi, bore_envs, lane_envs, road_envs=road_envs, self_gr=self_gr_b,
                        is_shoulder=(j == 0 or j == m - 2), self_loop=self_loop_b, tri_s=tri_s_arr,
                        sub_flat_roof=bool(has_elev_sib and nsub_j > 1),
                    )
                # Keep ceiling/vault geometry strictly single-sided inward; exterior faces use _arch_cap / portals.cover so
                # box roofs and low vaults never carry coincident reversed duplicate faces that invert crown ray checks.
                if len(tri):
                    T.append(tri)
                    M.append(mat)
                nv += 2 * k
        # the lamps: under the vault along both lines, every other step, faced down (a long tunnel's; not under an arch)
        if not low:
            nv = _tunnel_lamps(P, T, UV, M, nv, mid, u, z, hw, origin, wl_k=wl_k, wr_k=wr_k)
        fits = c.get("fit") or (None, None)
        seam_trim = c.get("seam_trim") or (False, False)
        has_seam_trim = bool(seam_trim[0] or seam_trim[1])
        new_portal = portals.ON
        if new_portal and not low and not has_seam_trim and c.get("ground") is not None and len(c["ground"]) == len(c["n"]) and k >= 2:
            # the tube's outside where the ground does not cover it (portals.cover: a box, soil on its top); the
            # chunk's ground at the ribbon's rows, by the arc along it
            cn = np.asarray(c["n"], np.float64)[:, :2]
            sc = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(cn, axis=0).T))]
            sm = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid, axis=0).T))]
            mid_rel_cov = mid - origin_arr[:2]
            u_cov = u
            z_cov = z - origin[2]
            wl_cov, wr_cov = wl_k, wr_k
            cuts_cov = []
            for e_, f_ in enumerate(fits if c.get("portal") else ()):
                if f_ is not None and (c.get("portal") or (False, False))[e_]:
                    sb_ = portals.setback(f_)
                    if sb_ > 0.0 and sb_ + 0.5 < float(sm[-1]) - 0.25:
                        s_cut = (sb_ + 0.35) if e_ == 0 else (float(sm[-1]) - (sb_ + 0.35))
                        if float(np.min(np.abs(sm - s_cut))) > 0.25:
                            cuts_cov.append(s_cut)
            if cuts_cov:
                sm_new = np.unique(np.r_[sm, cuts_cov])
                mid_rel_cov = np.c_[dnp.interp(sm_new, sm, mid_rel_cov[:, 0]), dnp.interp(sm_new, sm, mid_rel_cov[:, 1])]
                ux_new = dnp.interp(sm_new, sm, u_cov[:, 0])
                uy_new = dnp.interp(sm_new, sm, u_cov[:, 1])
                ul_new = np.maximum(dnp.hypot(ux_new, uy_new), 1e-9)
                u_cov = np.c_[ux_new / ul_new, uy_new / ul_new]
                z_cov = dnp.interp(sm_new, sm, z_cov)
                if wl_cov is not None:
                    wl_cov = dnp.interp(sm_new, sm, wl_cov)
                    wr_cov = dnp.interp(sm_new, sm, wr_cov)
                sm = sm_new
            gr = dnp.interp(sm * (sc[-1] / max(float(sm[-1]), 1e-9)), sc, np.asarray(c["ground"], np.float64))
            # (no cover under a hood: it is the tube's outside from its mouth back to the hill's face)
            for e_, f_ in enumerate(fits if c.get("portal") else ()):
                if f_ is not None and (c.get("portal") or (False, False))[e_]:
                    d_ = sm if e_ == 0 else sm[-1] - sm
                    sb_ = portals.setback(f_)
                    gr = np.where(d_ <= sb_ + 0.2 if sb_ > 0 else False, np.inf, gr)
            p_cov_start = len(P)
            t_cov_start = len(T)
            cov_mesh = portals.cover(
                mid_rel_cov, u_cov, z_cov, gr - origin[2], hw, th, (False, False),
                CONCRETE_UV_M, SOIL_UV_M, sec,
                over=portals.COVER_OVER_BOX if c.get("uw_cover") else portals.COVER_OVER,
            )
            if wl_cov is not None:
                cov_mesh = _drop_trimmed_cover_walls(cov_mesh, mid_rel_cov, u_cov, hw, wl_cov, wr_cov)
            nv = _add_blocks(P, T, UV, M, nv, cov_mesh, 0)
            if wl_cov is not None:
                _clamp_cover_to_wall_lr(P[p_cov_start:], origin_arr[:2], mid_rel_cov + origin_arr[:2], u_cov, hw, wl_cov, wr_cov)
            _clip_exterior_outside_bores(P, bi, bore_envs, p_cov_start, z_top_extra=4.5, z_bot_extra=4.5)
            _cull_exterior_bore_tris(P, T, M, t_cov_start, bore_envs, owner_idx=bi, road_envs=road_envs)
        pups = c.get("portal_up") or (None, None)
        caps = c.get("cap_m") or (None, None)       # (a road over the mouth: its stone top shorter, TunnelProfiles.caps)
        sm_bore = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(mid, axis=0).T))] if k >= 2 else np.zeros(1, np.float64)
        bore_len = float(sm_bore[-1]) if len(sm_bore) else 0.0
        env_self_L = float(bore_envs[bi]["L"]) if bi < len(bore_envs) else bore_len
        for end, at, pup, cap_m in zip(c.get("portal") or (False, False), (0, k - 1), pups, caps):
            if not end:
                continue
            p_idx_start = len(P)
            t_idx_start = len(T)
            fitd = fits[0 if at == 0 else 1] if new_portal else None
            end_trim_l = bool(wl_k[at] < hw - 0.05) if wl_k is not None else bool(seam_trim[0])
            end_trim_r = bool(wr_k[at] < hw - 0.05) if wr_k is not None else bool(seam_trim[1])
            end_has_trim = end_trim_l or end_trim_r
            wl_end = float(wl_k[at]) if wl_k is not None else hw
            wr_end = float(wr_k[at]) if wr_k is not None else hw
            sec_end = sec
            sec_trim = sec
            if wl_k is not None and (abs(wl_end - hw) > 0.05 or abs(wr_end - hw) > 0.05):
                sec_end = sec.copy()
                sec_end[sec_end[:, 0] >= 0.0, 0] *= wl_end / max(hw, 1e-6)
                sec_end[sec_end[:, 0] < 0.0, 0] *= wr_end / max(hw, 1e-6)
            if wl_k is not None and (end_trim_l or end_trim_r):
                sec_trim = sec.copy()
                if end_trim_l:
                    sec_trim[sec_trim[:, 0] >= 0.0, 0] *= wl_end / max(hw, 1e-6)
                if end_trim_r:
                    sec_trim[sec_trim[:, 0] < 0.0, 0] *= wr_end / max(hw, 1e-6)
            tt_f = mid[1] - mid[0] if at == 0 else mid[-1] - mid[-2]
            tt_f = tt_f / max(float(dnp.hypot(*tt_f)), 1e-9)
            self_end_s = 0.0 if at == 0 else env_self_L
            sb_self = portals.setback(fitd, low) if fitd is not None else 0.0
            self_excl = max(sb_self + 2.5, 4.5)
            if fitd is not None:
                if end_has_trim:
                    fitd = dict(fitd)
                    if end_trim_l:
                        fitd["sl"], fitd["wl"] = 0.0, None
                    if end_trim_r:
                        fitd["sr"], fitd["wr"] = 0.0, None
                # the mouth's structure from the ground round it (portals.structure: collar, headwall, wing walls);
                # in concrete (a park's low arch: stone)
                tt = tt_f
                ul, outv = np.array([-tt[1], tt[0]]), (-tt if at == 0 else tt)
                near = [False, False]
                for si, sg in enumerate((1.0, -1.0)):
                    q = mid[at] + ul * sg * (hw + 3.0) + outv * 4.0
                    near[si] = any(float(dnp.hypot(*(np.asarray(w["base"], np.float64)[:, :2] - q).T).min()) < 5.0
                                   for w in walls if len(w["base"]))
                stone_p = stone if low else False     # (a full tube's mouth: concrete, its hood or box; stone only
                                                      # on a park's low arch)
                nv = _add_blocks(P, T, UV, M, nv, portals.structure(
                    fitd, np.r_[mid[at], z[at]] - origin, ul, outv, sec_trim, th, hw, STONE_UV_M if stone_p else CONCRETE_UV_M,
                    near, low), 2 if stone_p else 0, 2 if (low and stone_p) else 7)
                bore_s_in = sm_bore if at == 0 else (bore_len - sm_bore[::-1])
                bore_dz_in = (z - float(z[0])) if at == 0 else (z[::-1] - float(z[-1]))
                _follow_portal_headwall_grade(
                    P[p_idx_start:], origin_arr[:2], mid[at], outv,
                    bore_s_in, bore_dz_in, max_s_in=max(sb_self + 0.75, 1.25),
                )
                if wl_k is not None and (wl_end > hw + 0.05 or wr_end > hw + 0.05):
                    _scale_wide_end_vertices(P[p_idx_start:], origin_arr[:2], mid[at], u[at], hw, wl_end, wr_end)
                _clip_exterior_outside_bores(
                    P, bi, bore_envs, p_idx_start,
                    ref_pt=mid[at] - origin_arr[:2], z_top_extra=4.5, z_bot_extra=4.5,
                    self_end_s=self_end_s, self_dir=tt_f, self_excl_s=self_excl,
                )
                p_skirt_start = len(P)
                if not low and not fitd.get("skip"):
                    nv = _portal_hill_skirt(
                        P, T, UV, M, nv, fitd, np.r_[mid[at], z[at]] - origin, ul, outv, th, hw,
                        2 if stone_p else 0, STONE_UV_M if stone_p else CONCRETE_UV_M,
                        bore_len=bore_len, bore_s=bore_s_in, bore_dz=bore_dz_in,
                    )
                    if wl_k is not None and (wl_end > hw + 0.05 or wr_end > hw + 0.05):
                        _scale_wide_end_vertices(P[p_skirt_start:], origin_arr[:2], mid[at], u[at], hw, wl_end, wr_end)
                if low and not fitd.get("skip") and (cap_m is None or cap_m >= LOW_CAP_MIN):
                    # a low arch's top over its mouth (the terrain is cut away there): at the ground behind the
                    # headwall, as wide as the headwall
                    soil = portals.crown_top(fitd, th, low) - portals.parapet(fitd, low)
                    cap_side = hw + min(float(fitd["sl"]), float(fitd["sr"]))
                    cap_l = max(cap_side, wl_end) if (wl_k is not None and wl_end > hw + 0.05) else cap_side
                    cap_r = max(cap_side, wr_end) if (wl_k is not None and wr_end > hw + 0.05) else cap_side
                    nv = _arch_cap(P, T, UV, M, nv, mid, u, z, at, k, cap_l,
                                   soil + (LOW_PORTAL_UP - ARCH_CAP_OVER), th, origin,
                                   LOW_CAP_M if cap_m is None else min(LOW_CAP_M, float(cap_m)), 2 if stone_p else 0,
                                   side_r=cap_r)
                if end_has_trim:
                    cx_p = float(mid[at, 0] - origin[0])
                    cy_p = float(mid[at, 1] - origin[1])
                    ux_p, uy_p = float(ul[0]), float(ul[1])
                    for p_arr in P[p_idx_start:]:
                        lat_v = (p_arr[:, 0] - cx_p) * ux_p + (p_arr[:, 1] - cy_p) * uy_p
                        if end_trim_l:
                            ov_l = np.maximum(0.0, lat_v - wl_end)
                            p_arr[:, 0] -= ov_l * ux_p
                            p_arr[:, 1] -= ov_l * uy_p
                        if end_trim_r:
                            ov_r = np.minimum(0.0, lat_v + wr_end)
                            p_arr[:, 0] -= ov_r * ux_p
                            p_arr[:, 1] -= ov_r * uy_p
            else:
                # the face: from the opening's outline out to a frame PORTAL_FRAME wider and higher, both sides
                inner = rows[:, at]
                o = sec_end.copy()
                up, side = (LOW_PORTAL_UP, LOW_PORTAL_SIDE) if low else (PORTAL_FRAME, PORTAL_FRAME)
                if pup is not None:     # to the ground over the portal (TunnelProfiles.portal_ups); a low arch's at least
                    # LOW_PORTAL_UP unless capped under a lower overpass road (_road_caps)
                    if low:
                        up = max(0.15, float(pup)) if cap_m is not None else max(LOW_PORTAL_UP, float(pup))
                    else:
                        up = float(pup)
                o[:, 0] = np.sign(o[:, 0]) * (np.abs(o[:, 0]) + side)
                # its foot under the ground (2 m into a hillside; a low arch's mouth is flat: just under its floor, or the
                # face's bottom stood as a dark wedge beside the opening)
                if low:     # a flat top over the arch (a parapet), not following its curve
                    o[:, 1] = np.where(o[:, 1] > 0.0, th + up, -0.3)
                else:
                    o[:, 1] = np.where(o[:, 1] > 0.0, o[:, 1] + up, -2.0)
                outer = np.empty((m, 3))
                outer[:, :2] = mid[at] + u[at] * o[:, :1]
                outer[:, 2] = z[at] + o[:, 1]
                outer -= origin
                P.append(np.concatenate([inner, outer]))
                sc = STONE_UV_M if stone else 4.0
                UV.append(np.column_stack((np.concatenate((sec_end[:, 0], o[:, 0])) / sc, np.concatenate((sec_end[:, 1], o[:, 1])) / sc)))
                i = np.arange(m - 1)
                A, A1, B, B1 = nv + i, nv + i + 1, nv + m + i, nv + m + i + 1
                tri = np.concatenate([np.stack([A, B, B1], 1), np.stack([A, B1, A1], 1)])
                T.append(tri)   # seen from outside and from in the tube without cancelling face_normal_sum
                M.append(2 if stone else 0)
                nv += 2 * m
                P.append(np.concatenate([inner, outer]))
                UV.append(UV[-1])
                T.append(tri[:, ::-1] + 2 * m)
                M.append(2 if stone else 0)
                nv += 2 * m
                if low and (cap_m is None or cap_m >= LOW_CAP_MIN):
                    cap_l = max(float(o[:, 0].max()), wl_end) if (wl_k is not None and wl_end > hw + 0.05) else float(o[:, 0].max())
                    cap_r = max(float(-o[:, 0].min()), wr_end) if (wl_k is not None and wr_end > hw + 0.05) else float(-o[:, 0].min())
                    nv = _arch_cap(P, T, UV, M, nv, mid, u, z, at, k, cap_l, float(o[:, 1].max()), th, origin,
                                   LOW_CAP_M if cap_m is None else min(LOW_CAP_M, float(cap_m)), 2 if stone else 0,
                                   side_r=cap_r)
            _clip_exterior_outside_bores(
                P, bi, bore_envs, p_idx_start if (fitd is None or end_has_trim) else p_skirt_start,
                ref_pt=mid[at] - origin_arr[:2], z_top_extra=4.5, z_bot_extra=4.5,
                self_end_s=self_end_s, self_dir=tt_f, self_excl_s=self_excl,
            )
            _cull_exterior_bore_tris(P, T, M, t_idx_start, bore_envs, owner_idx=bi, mouth_s=self_end_s, road_envs=road_envs)
    allm = [TUNNEL_SIDE, TUNNEL_LIGHT, TUNNEL_STONE, TUNNEL_STONE_IN, TUNNEL_SOIL, TUNNEL_INNER, WALL_SCREE,
            PORTAL_COLLAR]
    if not T:
        return None
    Tall = np.concatenate(T)
    Mall = np.concatenate([np.full(len(t), m, np.int64) for t, m in zip(T, M)]) if M else np.zeros(len(Tall), np.int64)
    used = sorted(set(int(v) for v in np.unique(Mall)) | {0, 1})     # (concrete and lamps first, as before)
    remap = np.zeros(len(allm), np.int64)
    remap[used] = np.arange(len(used))
    return (np.concatenate(P), Tall, np.concatenate(UV), [allm[i] for i in used], remap[Mall])


def _follow_portal_headwall_grade(parts, origin_xy, mouth_xy, outv, bore_s_in, bore_dz_in, max_s_in=1.25):
    """Lift back-extruded portal headwall vertices behind the mouth so steep bores rising inward
    do not collide with a flat headwall inner face."""
    if not parts or bore_s_in is None or bore_dz_in is None or len(bore_s_in) < 2 or len(bore_dz_in) != len(bore_s_in):
        return
    s_arr = np.asarray(bore_s_in, np.float64)
    dz_arr = np.asarray(bore_dz_in, np.float64)
    near = s_arr <= float(max_s_in)
    if float(np.max(dz_arr[near])) <= 0.02 and float(dnp.interp(float(max_s_in), s_arr, dz_arr)) <= 0.02:
        return
    mx = float(mouth_xy[0]) - float(origin_xy[0])
    my = float(mouth_xy[1]) - float(origin_xy[1])
    ox, oy = float(outv[0]), float(outv[1])
    for p_arr in parts:
        if not len(p_arr):
            continue
        s_in = -((p_arr[:, 0] - mx) * ox + (p_arr[:, 1] - my) * oy)
        mask = (s_in > 0.01) & (s_in <= float(max_s_in))
        if mask.any():
            dz = np.maximum(0.0, dnp.interp(s_in[mask], s_arr, dz_arr))
            p_arr[mask, 2] += dz


def _portal_hill_skirt(P, T, UV, M, nv, fitd, p0, ul, outv, th, hw, face_mat, face_uv,
                       bore_climb=0.0, bore_len=20.0, bore_s=None, bore_dz=None):
    """Seal mountain portal cliff cutouts above portals.structure's capped headwall with a collar-trimmed upper brow
    and a sloped rock/soil return skirt extending >= 5 m into the hillside so steep TER_HOLE cells never show sky."""
    if fitd.get("cap") or fitd.get("skip"):
        return nv
    fx = np.asarray(fitd.get("fx") or (), np.float64)
    fg = np.asarray(fitd.get("fg") or (), np.float64)
    if len(fx) < 2 or len(fg) != len(fx) or not np.isfinite(fg).any():
        return nv
    st = portals._look(fitd, False)
    lk = portals.LOOKS[st]
    ct, wt, par, tmin, tmax, _foot, emin = (float(lk[k]) for k in (2, 3, 4, 5, 6, 7, 8))
    tmax = portals._fit_tmax(fitd, th, lk)
    max_fg = float(np.nanmax(fg))
    rz = np.asarray(fitd.get("rz") or (), np.float64)
    rz0 = max(float(rz[0]), 0.0) if len(rz) and np.isfinite(rz[0]) else 0.0
    if max_fg - rz0 <= th + tmax + 0.5:
        return nv
    sb = portals.setback(fitd, False)
    base_p = np.asarray(p0, np.float64) - np.r_[np.asarray(outv, np.float64) * sb, 0.0]
    side_l = min(float(fitd["sl"]), portals.LOOK_SIDE[st])
    side_r = min(float(fitd["sr"]), portals.LOOK_SIDE[st])
    el = hw + max(side_l, ct + 0.1)
    er = hw + max(side_r, ct + 0.1)
    core = hw + max(ct, portals.COVER_SIDE + 0.1)
    xs = np.linspace(-er, el, 9)
    gx = dnp.interp(xs, fx, fg)
    gx = np.where(np.isfinite(gx), gx, float(np.nanmedian(fg)))
    f_sh = np.where(np.abs(xs) <= core + 1e-9, 0.0,
                    np.clip((np.abs(xs) - core) / np.maximum(np.where(xs > 0.0, el, er) - core, 1e-6), 0.0, 1.0))
    need = (th + tmin) * (1.0 - f_sh) + emin * f_sh
    h_hw = np.clip(np.maximum(gx + par, need), emin, th + tmax)
    # 1. Upper headwall brow + welded PORTAL_COLLAR coping lip flush on top of headwall_top
    h_brow = np.maximum(h_hw + 0.12, np.minimum(gx + 0.45, th + max(tmax + 0.25, 4.2)))
    nk = len(xs)

    def _dz_at(s_in):
        if bore_s is None or bore_dz is None or len(bore_s) < 2:
            return 0.0
        d_q = min(max(sb + float(s_in), 0.0), float(bore_s[-1]))
        return float(dnp.interp(d_q, bore_s, bore_dz))

    def _wpt(x_arr, s_in, h_arr):
        return np.c_[
            base_p[0] + ul[0] * x_arr - outv[0] * s_in,
            base_p[1] + ul[1] * x_arr - outv[1] * s_in,
            base_p[2] + h_arr,
        ]

    def _emit_strip(p_a, p_b, uv_a, uv_b, look_vec, mat_id):
        nonlocal nv
        pts_s = np.vstack([p_a, p_b])
        P.append(pts_s)
        UV.append(np.vstack([uv_a, uv_b]))
        ii = np.arange(len(p_a) - 1)
        A, A1, B, B1 = nv + ii, nv + ii + 1, nv + len(p_a) + ii, nv + len(p_a) + ii + 1
        tri = np.vstack([np.c_[A, B, B1], np.c_[A, B1, A1]])
        nrm = np.cross(pts_s[tri[:, 1] - nv] - pts_s[tri[:, 0] - nv], pts_s[tri[:, 2] - nv] - pts_s[tri[:, 0] - nv])
        ar = dnp.norm(nrm, axis=1)
        keep_t = ar > 1e-7
        if keep_t.any():
            tri = tri[keep_t]
            nrm = nrm[keep_t]
            lv = np.asarray(look_vec, np.float64)
            flip = (nrm[:, 0] * lv[0] + nrm[:, 1] * lv[1] + nrm[:, 2] * lv[2]) < 0.0
            tri[flip] = tri[flip][:, ::-1]
            T.append(tri)
            M.append(mat_id)
        nv += len(pts_s)

    f_lo, f_hi = _wpt(xs, 0.0, h_hw), _wpt(xs, 0.0, h_brow)
    cop_in = min(0.35, 0.5 * wt)
    p_cop = _wpt(xs, cop_in, h_brow)
    b_lo, b_hi = _wpt(xs, wt, h_hw), _wpt(xs, wt, h_brow)
    _emit_strip(f_lo, f_hi, np.c_[xs, h_hw] / face_uv, np.c_[xs, h_brow] / face_uv,
                [outv[0], outv[1], 0.0], face_mat)
    # Fair-faced collar coping band (mat 7 = PORTAL_COLLAR) welds brow + hillside skirt into the portal component
    _emit_strip(f_hi, p_cop, np.c_[xs, np.zeros(nk)] / face_uv, np.c_[xs, np.full(nk, cop_in)] / face_uv,
                [0.0, 0.0, 1.0], 7)
    _emit_strip(p_cop, b_hi, np.c_[xs, np.full(nk, cop_in)] / face_uv, np.c_[xs, np.full(nk, wt)] / face_uv,
                [0.0, 0.0, 1.0], face_mat)
    _emit_strip(b_lo, b_hi, np.c_[xs, h_hw] / face_uv, np.c_[xs, h_brow] / face_uv,
                [-outv[0], -outv[1], 0.0], face_mat)
    for idx_e, sgn_u in ((0, -1.0), (nk - 1, 1.0)):
        if h_brow[idx_e] - h_hw[idx_e] > 0.05:
            _emit_strip(
                np.array([f_lo[idx_e], b_lo[idx_e]]),
                np.array([f_hi[idx_e], b_hi[idx_e]]),
                np.array([[0.0, h_hw[idx_e]], [wt, h_hw[idx_e]]]) / face_uv,
                np.array([[0.0, h_brow[idx_e]], [wt, h_brow[idx_e]]]) / face_uv,
                [sgn_u * ul[0], sgn_u * ul[1], 0.0],
                face_mat,
            )

    # 2. Sloped rock/soil return hood extending >= 5.2 m (up to 7.0 m on deep bores) into hillside up to cliff rim,
    # keeping back-curtain and hood stations strictly above the climbing/descending bore's exterior vault roof.
    hill_mat = 6 if (st in (0, 2) or max_fg > th + 3.0) else 4
    hill_uv = SCREE_UV_M if hill_mat == 6 else SOIL_UV_M
    s2_max = min(max(5.2, min(0.45 * max(bore_len - sb, 0.0), 7.0)), 7.0)
    s0_in, s1_in, s2_in = cop_in, 0.5 * (cop_in + s2_max), s2_max
    roof_s1 = _dz_at(s1_in) + th + 0.25
    roof_s2 = _dz_at(s2_in) + th + 0.25
    h_s0 = h_brow.copy()
    h_back_bot = np.full(nk, roof_s2)
    h_s2 = np.maximum(np.maximum(h_s0 + 0.25, gx + 0.45), h_back_bot + 0.20)
    h_s1 = np.maximum(0.5 * (h_s0 + h_s2), roof_s1 + 0.20)
    p_s0, p_s1, p_s2 = p_cop, _wpt(xs, s1_in, h_s1), _wpt(xs, s2_in, h_s2)
    out_up = [0.5 * outv[0], 0.5 * outv[1], 0.86]
    _emit_strip(p_s0, p_s1, np.c_[xs, np.full(nk, s0_in)] / hill_uv, np.c_[xs, np.full(nk, s1_in)] / hill_uv,
                out_up, hill_mat)
    _emit_strip(p_s1, p_s2, np.c_[xs, np.full(nk, s1_in)] / hill_uv, np.c_[xs, np.full(nk, s2_in)] / hill_uv,
                out_up, hill_mat)
    p_s2_bot = _wpt(xs, s2_in, h_back_bot)
    _emit_strip(p_s2_bot, p_s2, np.c_[xs, h_back_bot] / hill_uv, np.c_[xs, h_s2] / hill_uv,
                [-outv[0], -outv[1], 0.0], hill_mat)
    for idx_e, sgn_u in ((0, -1.0), (nk - 1, 1.0)):
        c_b0 = min(float(h_hw[idx_e]), float(h_s0[idx_e]) - 0.02)
        c_b1 = min(max(float(h_hw[idx_e]), _dz_at(s1_in) + 0.5 * th), float(h_s1[idx_e]) - 0.05)
        c_b2 = min(max(float(h_hw[idx_e]), roof_s2), float(h_s2[idx_e]) - 0.05)
        c_bot = np.array([
            _wpt(np.array([xs[idx_e]]), s0_in, np.array([c_b0]))[0],
            _wpt(np.array([xs[idx_e]]), s1_in, np.array([c_b1]))[0],
            _wpt(np.array([xs[idx_e]]), s2_in, np.array([c_b2]))[0],
        ])
        c_top = np.array([p_s0[idx_e], p_s1[idx_e], p_s2[idx_e]])
        s_arr = np.array([s0_in, s1_in, s2_in])
        _emit_strip(c_bot, c_top, np.c_[s_arr, c_bot[:, 2] - base_p[2]] / hill_uv,
                    np.c_[s_arr, c_top[:, 2] - base_p[2]] / hill_uv,
                    [sgn_u * ul[0], sgn_u * ul[1], 0.0], hill_mat)
    return nv


def _add_blocks(P, T, UV, M, nv, mesh, face_mat, collar_mat=7):
    """A portal kernel's mesh (positions, triangles, uvs, codes: 0 the structure, 1 soil, 2 the collar) appended to
    tunnel()'s lists, the structure in material index face_mat, the collar in collar_mat; returns the new vertex
    count."""
    Pm, Tm, UVm, Cm = mesh
    if not len(Tm):
        return nv
    P.append(np.asarray(Pm, np.float64))
    UV.append(np.asarray(UVm, np.float64))
    Tm, Cm = np.asarray(Tm, np.int64) + nv, np.asarray(Cm, np.int64)
    for code, mat in ((0, face_mat), (1, 4), (2, collar_mat)):
        sel = Cm == code
        if sel.any():
            T.append(Tm[sel])
            M.append(mat)
    return nv + len(Pm)


def _scale_wide_end_vertices(P_slice, origin_xy, pt, uv, hw, wl_end, wr_end):
    """Scale widened portal vertices on sides exceeding hw outward to wl_end / wr_end."""
    if not P_slice or (wl_end <= hw + 0.05 and wr_end <= hw + 0.05):
        return
    pt_rel = np.asarray(pt, np.float64)[:2] - np.asarray(origin_xy, np.float64)[:2]
    ux, uy = float(uv[0]), float(uv[1])
    sl = float(wl_end) / max(float(hw), 1e-6) if wl_end > hw + 0.05 else 1.0
    sr = float(wr_end) / max(float(hw), 1e-6) if wr_end > hw + 0.05 else 1.0
    for arr in P_slice:
        if len(arr) == 0:
            continue
        lat = (arr[:, 0] - pt_rel[0]) * ux + (arr[:, 1] - pt_rel[1]) * uy
        scale = np.where(lat >= 0.0, sl, sr)
        delta = lat * (scale - 1.0)
        if np.any(np.abs(delta) > 1e-6):
            arr[:, 0] += ux * delta
            arr[:, 1] += uy * delta


def _clamp_cover_to_wall_lr(P_slice, origin_xy, mid, u, hw, wl_k, wr_k):
    """Align variable-wall tunnel cover vertices with each station's trimmed or widened wall_lr limit."""
    if not P_slice or wl_k is None or wr_k is None or len(mid) < 2:
        return
    mid_rel = mid[:, :2] - np.asarray(origin_xy, np.float64)[:2]
    cover_w = max(float(hw) + portals.COVER_SIDE, 1e-6)
    for arr in P_slice:
        if len(arr) == 0:
            continue
        xy = arr[:, :2]
        d2 = np.sum(dnp.sq(xy[:, None, :] - mid_rel[None, :, :]), axis=2)
        idx = np.argmin(d2, axis=1)
        uu = u[idx]
        lat = np.sum((xy - mid_rel[idx]) * uu, axis=1)
        hw_safe = max(float(hw), 1e-6)
        wl_i = wl_k[idx]
        wr_i = wr_k[idx]
        wide_l = wl_i > hw + 0.05
        wide_r = wr_i > hw + 0.05
        scaled_l = np.where(lat <= hw, lat * (wl_i / hw_safe), lat + (wl_i - hw))
        scaled_r = np.where(-lat <= hw, lat * (wr_i / hw_safe), lat - (wr_i - hw))
        scaled = np.where(lat >= 0.0, np.where(wide_l, scaled_l, lat), np.where(wide_r, scaled_r, lat))
        max_l = np.where(wl_i < hw - 0.05, wl_i, wl_i + portals.COVER_SIDE)
        max_r = np.where(wr_i < hw - 0.05, wr_i, wr_i + portals.COVER_SIDE)
        clamped = np.clip(scaled, -max_r, max_l)
        delta = clamped - lat
        if np.any(np.abs(delta) > 1e-6):
            arr[:, :2] = xy + uu * delta[:, None]


def _arch_cap(P, T, UV, M, nv, mid, u, z, at, k, side, top, th, origin, depth=None, side_mat=2, side_r=None):
    """A low arch's stone top over its mouth following the bore's curve and longitudinal grade from row `at` inward,
    keeping each face one-sided facing outward without intruding into sloped or curved headroom."""
    s_m = np.concatenate(([0.0], np.cumsum(dnp.hypot(*np.diff(mid, axis=0).T))))
    total = float(s_m[-1])
    req_d = LOW_CAP_M if depth is None else float(depth)
    d_cap = min(req_d, max(total - 0.1, 0.5)) if total > 0.5 else req_d
    cap_rise = min(float(th) + ARCH_CAP_OVER, float(top) - 0.05)
    if cap_rise <= float(th) + 0.12 or total < 1e-6:
        return nv
    if at == 0:
        s_end = min(d_cap, total)
        n_sub = max(2, int(np.ceil(s_end / 1.5)) + 1)
        s_int = s_m[(s_m > 0.05) & (s_m < s_end - 0.05)]
        s_seq = np.unique(np.r_[np.linspace(0.0, s_end, n_sub), s_int])
    else:
        s_end = max(0.0, total - d_cap)
        n_sub = max(2, int(np.ceil((total - s_end) / 1.5)) + 1)
        s_int = s_m[(s_m > s_end + 0.05) & (s_m < total - 0.05)]
        s_seq = np.unique(np.r_[np.linspace(s_end, total, n_sub), s_int])[::-1]
    if len(s_seq) < 2:
        return nv
    px = dnp.interp(s_seq, s_m, mid[:, 0])
    py = dnp.interp(s_seq, s_m, mid[:, 1])
    zq = dnp.interp(s_seq, s_m, z)
    ux = dnp.interp(s_seq, s_m, u[:, 0])
    uy = dnp.interp(s_seq, s_m, u[:, 1])
    un = np.maximum(dnp.hypot(ux, uy), 1e-9)
    uq = np.c_[ux / un, uy / un]
    side_l = float(side)
    side_rv = side_l if side_r is None else float(side_r)
    ns = len(s_seq)
    d0 = np.array([float(px[1] - px[0]), float(py[1] - py[0])], np.float64)
    t_mouth = d0 / max(float(dnp.hypot(*d0)), 1e-9)
    valid_steps = []
    for si in range(ns - 1):
        a = np.array([float(px[si]), float(py[si])], np.float64)
        b = np.array([float(px[si + 1]), float(py[si + 1])], np.float64)
        ua = uq[si]
        ub = uq[si + 1]
        seg_d = b - a
        seg_l = max(float(dnp.hypot(*seg_d)), 1e-9)
        t_in = seg_d / seg_l
        if si > 0 and float(t_in[0] * t_mouth[0] + t_in[1] * t_mouth[1]) < 0.50:
            break
        dl_rail = (b + ub * side_l) - (a + ua * side_l)
        dr_rail = (b - ub * side_rv) - (a - ua * side_rv)
        if si > 0 and (
            float(dl_rail[0] * t_in[0] + dl_rail[1] * t_in[1]) <= 0.05 * seg_l
            or float(dr_rail[0] * t_in[0] + dr_rail[1] * t_in[1]) <= 0.05 * seg_l
        ):
            break
        valid_steps.append((a, b, ua, ub, float(zq[si]), float(zq[si + 1]), seg_l, t_in))
    n_val = len(valid_steps)
    for si, (a, b, ua, ub, za, zb, seg_l, t_in) in enumerate(valid_steps):
        z0_a = za + cap_rise
        z0_b = zb + cap_rise
        u_mid = 0.5 * (ua + ub)
        u_mid = u_mid / max(float(dnp.hypot(*u_mid)), 1e-9)
        corners = np.array([[*(a + ua * side_l), z0_a], [*(a - ua * side_rv), z0_a],
                            [*(b - ub * side_rv), z0_b], [*(b + ub * side_l), z0_b]])
        foot = np.array([[*(a + ua * side_l), za], [*(a - ua * side_rv), za],
                         [*(b - ub * side_rv), zb], [*(b + ub * side_l), zb]])
        slope = (zb - za) / seg_l
        top_look = np.array([-t_in[0] * slope, -t_in[1] * slope, 1.0], np.float64)
        step_quads = [
            (corners, top_look, 4, SOIL_UV_M),
            (np.array([corners[0], corners[3], foot[3], foot[0]]), np.r_[u_mid, 0.0], side_mat, STONE_UV_M),
            (np.array([corners[1], corners[2], foot[2], foot[1]]), np.r_[-u_mid, 0.0], side_mat, STONE_UV_M),
        ]
        if si == n_val - 1:
            over_b = np.array([[*(b - ub * side_rv), zb + th + 0.1], [*(b + ub * side_l), zb + th + 0.1]])
            step_quads.append(
                (np.array([corners[3], corners[2], over_b[0], over_b[1]]), np.r_[t_in, 0.0], side_mat, STONE_UV_M)
            )
        # each face one-sided, facing out of the block (up, back into the soil, sideways): the top drawn both ways was
        # two coincident triangles facing opposite ways, pulling a car driving over it down into the block
        for q, lk_v, q_mat, uv_sc in step_quads:
            P.append(q - origin)
            w = float(dnp.hypot(*(q[1, :2] - q[0, :2]))) or float(abs(q[1, 2] - q[0, 2]))
            h = float(dnp.hypot(*(q[2, :2] - q[1, :2]))) + float(abs(q[2, 2] - q[1, 2]))
            UV.append(np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64) / uv_sc)
            tri = np.array([[nv, nv + 1, nv + 2], [nv, nv + 2, nv + 3]], np.int64)
            e = q - q[0]
            nrm = np.cross(e[1], e[2]) + np.cross(e[2], e[3])
            T.append(tri if float(dnp.matmul(nrm, lk_v)) >= 0.0 else tri[:, ::-1])
            M.append(q_mat)
            nv += 4
    return nv


def _tunnel_lamps(P, T, UV, M, nv, mid, u, z, hw, origin, wl_k=None, wr_k=None):
    """Lamp fixtures along both walls of a tube (material TUNNEL_LIGHT, index 1): TUNNEL_LAMP_L long every
    TUNNEL_LAMP_EVERY m, just under the springing, faced into the tube; appended to P, T, UV, M; returns the new vertex
    count. (Two dashed strips under the vault read as lane markings on the ceiling: the Caldecott Tunnel on Mapillary
    has fixtures along its walls, 2026-10-18.) Pure but for the lists."""
    k = len(mid)
    if k < 2:
        return nv
    s = np.concatenate(([0.0], np.cumsum(dnp.hypot(*np.diff(mid, axis=0).T))))
    h = TUNNEL_WALL_H - TUNNEL_LAMP_DROP
    for sc in np.arange(TUNNEL_LAMP_EVERY / 2, s[-1] - TUNNEL_LAMP_L / 2, TUNNEL_LAMP_EVERY):
        j = min(int(np.searchsorted(s, sc)), k - 1)
        jj = max(j - 1, 0)
        t = mid[j] - mid[jj]
        t = t / max(float(dnp.hypot(*t)), 1e-9)
        p = np.array([dnp.interp(sc, s, mid[:, 0]), dnp.interp(sc, s, mid[:, 1])])
        zc = float(dnp.interp(sc, s, z))
        uu = u[j]
        for side in (-1.0, 1.0):
            if side > 0.0 and wl_k is not None:
                hw_s = float(dnp.interp(sc, s, wl_k))
            elif side < 0.0 and wr_k is not None:
                hw_s = float(dnp.interp(sc, s, wr_k))
            else:
                hw_s = hw
            e = p + uu * side * (hw_s - TUNNEL_LAMP_IN)
            quad = [[*(e + t * a * TUNNEL_LAMP_L / 2), zc + h + b * TUNNEL_LAMP_W / 2] for a in (-1, 1) for b in (-1, 1)]
            q = np.asarray(quad, np.float64) - origin
            P.append(q)
            UV.append(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float64))
            tri = np.array([[nv, nv + 2, nv + 3], [nv, nv + 3, nv + 1]], np.int64)
            nrm = np.cross(q[2] - q[0], q[1] - q[0])
            inward = -side * np.r_[uu, 0.0]
            if float(dnp.matmul(nrm, inward)) < 0:     # faced into the tube
                tri = tri[:, ::-1]
            T.append(tri)
            M.append(1)
            nv += 4
    return nv


_PLAZA_GRIDS_LOCK = threading.Lock()
_PLAZA_GRIDS = OrderedDict()
_PLAZA_MESH_MATS = frozenset(("italy_sidewalk_tiles", "italy_cobblestone", "eca_bld_bricks_dark"))
_POST_PLAZA_EXTRA_MATS = frozenset(("road_asphalt_2lane", "bne_sidewalk_brick"))


def _plaza_prefix_sig(P_arr):
    k = min(8, len(P_arr))
    return bytes(np.round(np.asarray(P_arr[:k, :3], np.float64), 4).tobytes())


def _stash_plaza_grid(P_arr, origin, grid_pack, lift, frame=None, elev_fn=None, slab_tris=None, n_build_tris=0):
    if P_arr is None or not len(P_arr) or grid_pack is None:
        return
    key = (len(P_arr), _plaza_prefix_sig(P_arr))
    val = (np.asarray(origin, np.float64).copy(), grid_pack, float(lift), frame, elev_fn, slab_tris, int(n_build_tris))
    with _PLAZA_GRIDS_LOCK:
        _PLAZA_GRIDS[key] = val
        _PLAZA_GRIDS.move_to_end(key)
        while len(_PLAZA_GRIDS) > 24:
            _PLAZA_GRIDS.popitem(last=False)


def _lookup_plaza_grid(P_arr):
    if P_arr is None or not len(P_arr):
        return None
    n_p = len(P_arr)
    sig_full = None
    with _PLAZA_GRIDS_LOCK:
        for (k_len, sig_b), val in reversed(list(_PLAZA_GRIDS.items())):
            if n_p < k_len:
                continue
            k_pref = min(8, k_len)
            if k_pref == min(8, n_p):
                if sig_full is None:
                    sig_full = _plaza_prefix_sig(P_arr)
                cand_sig = sig_full
            else:
                cand_sig = bytes(np.round(np.asarray(P_arr[:k_pref, :3], np.float64), 4).tobytes())
            if cand_sig == sig_b:
                return val
    return None


def _refine_merged_plaza_tris(mesh):
    """Subdivide and re-drape coarse merged plaza triangles crossing steep road-bank edges (> 0.70 slope dropped)."""
    P, T, UV, mats, M = mesh[:5]
    uvs2 = mesh[5] if len(mesh) > 5 else None
    if not len(T) or M is None:
        return mesh
    got = _lookup_plaza_grid(P)
    is_post = np.zeros(len(T), dtype=bool)
    if got is not None:
        origin_s, _gp, _lv, _fr, _ef, slab_tris, n_build_tris = got
        is_post = np.arange(len(T)) >= n_build_tris
        if slab_tris is not None and len(T) > n_build_tris:
            m_arr_s = np.asarray(M, np.int64)
            is_rd_s = np.array([str(m).startswith(("road_", "line_")) or str(m) == "crossing_white" for m in mats], bool)[m_arr_s]
            cand_s = is_post & is_rd_s
            if cand_s.any():
                o_s = np.asarray(origin_s, np.float64)
                P, UV, T, M, _aux_e, uvs2 = _clip_tris_under_slabs(
                    np.asarray(P, np.float64),
                    np.asarray(UV, np.float64),
                    np.asarray(T, np.int64),
                    m_arr_s,
                    cand_s,
                    slab_tris[0] - o_s,
                    slab_tris[1] - o_s,
                    slab_tris[2] - o_s,
                    aux_tri=(is_post,),
                    uvs2=np.asarray(uvs2, np.float64) if uvs2 is not None else None,
                )
                is_post = np.asarray(_aux_e[0], dtype=bool)
    p_mis = [i for i, m in enumerate(mats) if str(m) in _PLAZA_MESH_MATS]
    pe_mis = [i for i, m in enumerate(mats) if str(m) in _POST_PLAZA_EXTRA_MATS] if got is not None else []
    if (not p_mis and not pe_mis) or not len(T):
        return (P, T, UV, mats, M) if uvs2 is None else (P, T, UV, mats, M, uvs2)
    m_arr = np.asarray(M, np.int64)
    is_p = np.isin(m_arr, p_mis) if p_mis else np.zeros(len(T), dtype=bool)
    if pe_mis:
        is_p = is_p | (is_post & np.isin(m_arr, pe_mis))
    if not is_p.any():
        return (P, T, UV, mats, M) if uvs2 is None else (P, T, UV, mats, M, uvs2)
    if got is None:
        return (P, T, UV, mats, M) if uvs2 is None else (P, T, UV, mats, M, uvs2)
    origin, (g_arr, gi0, gj0), lift_val, frame_ref, elev_ref, _slab_t, _n_bt = got
    p_tris = np.asarray(T[is_p], np.int64)
    p_mats = m_arr[is_p]
    # Clone plaza vertex slots so shared indices (if any) on road triangles stay untouched.
    pP = np.asarray(P, np.float64)[p_tris].reshape(-1, 3).copy()
    pUV = np.asarray(UV, np.float64)[p_tris].reshape(-1, 2).copy()
    pUV2 = np.asarray(uvs2, np.float64)[p_tris].reshape(-1, 2).copy() if uvs2 is not None else None
    pT = np.arange(len(pP), dtype=np.int64).reshape(-1, 3)

    ny_g, nx_g = g_arr.shape
    if frame_ref is not None and elev_ref is not None and len(pP):
        xy_p0 = pP[:, :2] + origin[:2]
        pi0 = int(dmath.floor(float(xy_p0[:, 0].min()) / GRID_M)) - 3
        pi1 = int(dmath.floor(float(xy_p0[:, 0].max()) / GRID_M)) + 4
        pj0 = int(dmath.floor(float(xy_p0[:, 1].min()) / GRID_M)) - 3
        pj1 = int(dmath.floor(float(xy_p0[:, 1].max()) / GRID_M)) + 4
        nx_p, ny_p = pi1 - pi0, pj1 - pj0
        g_plaza = np.full((ny_p, nx_p), np.nan, dtype=np.float64)
        ox0, ox1 = max(pi0, gi0), min(pi1, gi0 + nx_g)
        oy0, oy1 = max(pj0, gj0), min(pj1, gj0 + ny_g)
        if ox1 > ox0 and oy1 > oy0:
            g_plaza[oy0 - pj0:oy1 - pj0, ox0 - pi0:ox1 - pi0] = g_arr[oy0 - gj0:oy1 - gj0, ox0 - gi0:ox1 - gi0]
        tv_p0 = xy_p0.reshape(-1, 3, 2)
        x0s = np.clip(np.floor(tv_p0[:, :, 0].min(axis=1) / GRID_M).astype(np.int64) - pi0 - 3, 0, nx_p - 1)
        x1s = np.clip(np.floor(tv_p0[:, :, 0].max(axis=1) / GRID_M).astype(np.int64) - pi0 + 4, 1, nx_p)
        y0s = np.clip(np.floor(tv_p0[:, :, 1].min(axis=1) / GRID_M).astype(np.int64) - pj0 - 3, 0, ny_p - 1)
        y1s = np.clip(np.floor(tv_p0[:, :, 1].max(axis=1) / GRID_M).astype(np.int64) - pj0 + 4, 1, ny_p)
        near_p = np.zeros((ny_p, nx_p), dtype=bool)
        for ax0, ax1, ay0, ay1 in zip(x0s.tolist(), x1s.tolist(), y0s.tolist(), y1s.tolist()):
            near_p[ay0:ay1, ax0:ax1] = True
        miss_j, miss_i = np.nonzero(near_p & ~np.isfinite(g_plaza))
        if len(miss_i):
            mx = (miss_i + pi0) * GRID_M
            my = (miss_j + pj0) * GRID_M
            la_m, lo_m, _ = frame_ref.enu_to_geodetic(mx, my, 0.0)
            h_m = np.asarray(elev_ref(la_m, lo_m), np.float64)
            _, _, z_m = frame_ref.geodetic_to_enu(la_m, lo_m, h_m)
            g_plaza[miss_j, miss_i] = np.asarray(z_m, np.float64)
    else:
        g_plaza, pi0, pj0 = g_arr, gi0, gj0

    def _plaza_floor_z(xy_w, z_fb):
        zf = _phase_step_floor(xy_w, g_plaza, pi0, pj0, z_fb)
        if not len(xy_w) or g_plaza.shape[0] < 3 or g_plaza.shape[1] < 3:
            return zf
        z_xm = _grid_bilinear(np.c_[xy_w[:, 0] - 1.0, xy_w[:, 1]], g_plaza, pi0, pj0)
        z_xp = _grid_bilinear(np.c_[xy_w[:, 0] + 1.0, xy_w[:, 1]], g_plaza, pi0, pj0)
        z_ym = _grid_bilinear(np.c_[xy_w[:, 0], xy_w[:, 1] - 1.0], g_plaza, pi0, pj0)
        z_yp = _grid_bilinear(np.c_[xy_w[:, 0], xy_w[:, 1] + 1.0], g_plaza, pi0, pj0)
        ok_2m = np.isfinite(z_xm) & np.isfinite(z_xp) & np.isfinite(z_ym) & np.isfinite(z_yp)
        if ok_2m.any():
            z_2m = 0.25 * (z_xm[ok_2m] + z_xp[ok_2m] + z_ym[ok_2m] + z_yp[ok_2m])
            zf = zf.copy()
            zf[ok_2m] = np.maximum(zf[ok_2m], z_2m)
        return zf

    for _pass in range(3):
        e01 = dnp.hypot(*(pP[pT[:, 1], :2] - pP[pT[:, 0], :2]).T)
        e12 = dnp.hypot(*(pP[pT[:, 2], :2] - pP[pT[:, 1], :2]).T)
        e20 = dnp.hypot(*(pP[pT[:, 0], :2] - pP[pT[:, 2], :2]).T)
        big = np.maximum(e01, np.maximum(e12, e20)) > 1.1
        if not big.any():
            break
        keep_t = ~big
        sub = pT[big]
        which = np.argmax(np.c_[e01[big], e12[big], e20[big]], axis=1)
        rr = np.arange(len(sub))
        a = sub[rr, which]
        b = sub[rr, (which + 1) % 3]
        c = sub[rr, (which + 2) % 3]
        pm = 0.5 * (pP[a] + pP[b])
        uvm = 0.5 * (pUV[a] + pUV[b])
        xy_w = pm[:, :2] + origin[:2]
        zf_m = _plaza_floor_z(xy_w, pm[:, 2] + origin[2]) - origin[2]
        pm[:, 2] = np.maximum(pm[:, 2], zf_m + 0.02 + lift_val)
        m_idx = len(pP) + rr
        pP = np.vstack([pP, pm])
        pUV = np.vstack([pUV, uvm])
        if pUV2 is not None:
            pUV2 = np.vstack([pUV2, 0.5 * (pUV2[a] + pUV2[b])])
        pT = np.vstack([pT[keep_t], np.c_[a, m_idx, c], np.c_[m_idx, b, c]])
        p_mats = np.concatenate([p_mats[keep_t], p_mats[big], p_mats[big]])

    # Lift any buried original plaza vertices cleanly and drop triangles steeper than MAX_SLOPE (0.70).
    xy_all = pP[:, :2] + origin[:2]
    zf_all = _plaza_floor_z(xy_all, pP[:, 2] + origin[2]) - origin[2]
    buried = pP[:, 2] < (zf_all - 0.15)
    if buried.any():
        pP[buried, 2] = zf_all[buried] + 0.02 + lift_val
    ev = pP[pT]
    nrm = np.cross(ev[:, 1] - ev[:, 0], ev[:, 2] - ev[:, 0])
    level = dnp.hypot(nrm[:, 0], nrm[:, 1]) <= 0.70 * np.abs(nrm[:, 2])
    pT = pT[level]
    p_mats = p_mats[level]
    if len(pT):
        ctr_p = pP[pT].mean(axis=1)
        zf_c = _plaza_floor_z(ctr_p[:, :2] + origin[:2], ctr_p[:, 2] + origin[2]) - origin[2]
        ok_c = (ctr_p[:, 2] - zf_c) >= -0.38
        pT = pT[ok_c]
        p_mats = p_mats[ok_c]

    if len(pT) and _slab_t is not None:
        # Re-clip subdivided plaza/post-road triangles against deck slabs after terrain-floor
        # lifts so vertices lifted into the slab thickness (0.018..0.65 m below deck top) are trimmed.
        o_sl = np.asarray(origin, np.float64)
        pP, pUV, pT, p_mats, _axp, pUV2 = _clip_tris_under_slabs(
            pP, pUV, pT, p_mats, np.ones(len(pT), dtype=bool),
            _slab_t[0] - o_sl, _slab_t[1] - o_sl, _slab_t[2] - o_sl,
            uvs2=pUV2, max_dz=0.65, passes=3, min_e2=0.09, drop_any_v=True,
        )
        # Drop post-build plaza asphalt under low bridge deck overhangs and outer truss chord planes
        # (PARAPET_W + SIDE_GAP_M outside deck edge; _slab_t already includes PARAPET_W).
        if len(pT) and "road_asphalt_2lane" in mats:
            ra_mi = mats.index("road_asphalt_2lane")
            cand_ra = (p_mats == ra_mi)
            if cand_ra.any():
                pT, p_mats = _drop_post_asphalt_under_deck_band(
                    pP, pT, p_mats, cand_ra,
                    _slab_t[0] - o_sl, _slab_t[1] - o_sl, _slab_t[2] - o_sl,
                )

    keep_non = ~is_p
    T_keep = np.asarray(T[keep_non], np.int64)
    M_keep = m_arr[keep_non]
    if not len(pT):
        return (P, T_keep, UV, mats, M_keep) if uvs2 is None else (P, T_keep, UV, mats, M_keep, uvs2)
    base_n = len(P)
    P_out = np.vstack([P, pP])
    UV_out = np.vstack([UV, pUV])
    T_out = np.vstack([T_keep, pT + base_n])
    M_out = np.concatenate([M_keep, p_mats])
    if uvs2 is None:
        return P_out, T_out, UV_out, mats, M_out
    return P_out, T_out, UV_out, mats, M_out, np.vstack([np.asarray(uvs2, np.float64), pUV2])


def write(path, mesh, close=True, collider=False, materials=None):
    """mesh: build's (positions, tris, uvs, materials, tri material) and, with a dirt or gravel strip in it, its fade
    uv: the second uv, in the vertex format that also carries a colour (white: the strips' materials leave vertColor
    off, and the others in the mesh ignore it or multiply by 1). collider: the drawn mesh is its own collider (the
    mod's "Visible Mesh Final": decks, tunnels, median barriers): moved off the axis-aligned lattice (cdae.unalign; a
    straight N-S / E-W deck's rows are a degenerate input for the Windows collision build, 8k triangles ~200 ms)."""
    if not collider:
        mesh = _refine_merged_plaza_tris(mesh)
    P, T, UV, mats, M = mesh[:5]
    uvs2 = mesh[5] if len(mesh) > 5 else None
    colors = None if uvs2 is None else np.full((len(P), 4), 255, np.uint8)
    over = np.array([overlay_material(m) for m in mats], bool) if len(mats) else np.zeros(0, bool)
    open_tris = over[np.asarray(M, np.int64)] if over.any() and M is not None else None
    import roadsurf3
    return cdae.write(path, P, T, uvs=UV, uvs2=uvs2, material=mats if materials is None else materials, tri_materials=M, object_name="road", open_tris=open_tris,
                      colors=colors, close=close, split_drawn=SURFACE_V2 or roadsurf3.ON, unaligned=bool(collider))
