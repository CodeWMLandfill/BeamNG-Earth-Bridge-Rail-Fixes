"""The mesh of railway stations (railstations.py's RailStation, task 037): the platforms as raised slabs whose top stands the
station's height over the rail head, with a kerb wall to the ballast, the tactile strip along the track edge and the white
safety line. In the road mesh's form (positions relative to origin, tris, uvs, [material], tri material index), merged into a
tile's road mesh like busstationmesh's (blockworker._with_rail_stations). A tile takes the triangles whose centre lies in
its box, so every tile that sees a station makes the same one and the pieces join.

Heights: the ground under a track is graded to its bed line (railways.GRADE_HALF_M either side), so the drawn ground at a
platform's edge IS the bed there; the rail head stands RAIL_TOP_M over it (railways.RAIL_TOP_M) and the platform top
HEIGHT over that (the mapped `height`, else the country's norm: railstations.norm). One height reference per platform:
the edge's points, smoothed along it, weighted by distance for the points inside.
"""
import math

import numpy as np
import dnp

import busstationmesh as bm
import busstations as bs
import railbridges
import railcrossings
import railunderpass
import railstations as rs

RAIL_TOP_M = 0.58           # the rail head over the bed (railways.RAIL_TOP_M: ballast 0.3 - sleeper sink 0.08 + sleeper 0.2 + rail 0.16)
SMOOTH_N = 11               # reference points averaged along the track (REF_STEP_M apart), twice: the DEM's noise out of it
REF_STEP_M = 4.0
REF_NEAR_M = 14.0           # track points this near the platform are its reference
REF_REACH_M = 25.0          # a platform with no edge at a track follows the nearest track within this
REF_K = 6                   # nearest reference points weighed for a point inside
STRIP_IN_M = 0.25           # the yellow edge band stands this far in from the edge ...
STRIP_W_M = 0.60
LINE_IN_M = 0.85            # ... the thin white line beside it this far
LINE_W_M = 0.10
LIFT_M = 0.006              # strips over the slab's top (no z-fighting)
RUN_BREAK_M = 6.0           # a gap in the snapped points longer than this ends a run of the edge
TILE_MARGIN_M = 6.0

CONCRETE = bm.PLATFORM_TOP
TOP = (rs.PAVERS, 2.0)      # the platform's top: concrete pavers, one texture over 2 m
KERB = bm.KERB
LINE = bm.TACTILE
BAND = (rs.TACTILE, 1.2)    # the yellow tactile band along the kerb, one texture (4 x 4 tiles) over 1.2 m


TURN_BREAK_DEG = 35.0       # a run of the track edge ends at a corner this sharp (a platform's end)


def _runs(snapped, ring, tidx=None):
    """[[index, ...]] the runs of consecutive snapped ring points (the ring is closed: a run may wrap), split at corners
    sharper than TURN_BREAK_DEG and where the track the edge was put by changes (tidx): an island platform's two edges
    and the corners between them are not one run."""
    n = len(ring)
    idx = np.flatnonzero(snapped)
    if not len(idx):
        return []
    runs, cur = [], [int(idx[0])]
    for i in idx[1:]:
        i = int(i)
        gap = float(dnp.hypot(*(ring[i] - ring[cur[-1]])))
        if i - cur[-1] <= 2 and gap < RUN_BREAK_M:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == n - 1 and             float(dnp.hypot(*(ring[0] - ring[-1]))) < RUN_BREAK_M:
        runs[0] = runs.pop() + runs[0]
    out = []
    cos_max = dnp.cos(np.radians(TURN_BREAK_DEG))
    for run in runs:
        cut = [0]
        for k in range(1, len(run) - 1):
            a = ring[run[k]] - ring[run[k - 1]]
            b = ring[run[k + 1]] - ring[run[k]]
            la, lb = float(dnp.hypot(*a)), float(dnp.hypot(*b))
            sharp = la > 1e-6 and lb > 1e-6 and float(dnp.dot(a, b)) / (la * lb) < cos_max
            moved = tidx is not None and int(tidx[run[k]]) != int(tidx[run[k - 1]])
            if sharp or moved:
                cut.append(k if sharp else k)
        cut.append(len(run))
        for a, b in zip(cut[:-1], cut[1:]):
            # (a sharp corner point belongs to neither side: it is the end's)
            part = run[a + (1 if a > 0 and a in cut[1:-1] else 0):b]
            if len(part) >= 2:
                out.append(part)
    return out


def _smooth(z, n):
    if len(z) < 3 or n < 3:
        return z
    k = min(n, len(z) if len(z) % 2 else len(z) - 1)
    pad = k // 2
    zp = np.concatenate((np.full(pad, z[0]), z, np.full(pad, z[-1])))
    return dnp.convolve(zp, np.ones(k) / k, mode="valid")


def platform_height(pl, country, n_platforms):
    """The platform top's height over the rail head: the mapped one, else the country's norm."""
    h = pl.height_tag
    return h if h is not None else rs.norm(country, n_platforms)[1]


def _resample(xy, step):
    s = np.concatenate(([0.0], np.cumsum(dnp.hypot(*np.diff(xy, axis=0).T))))
    if s[-1] < 1e-6:
        return xy[:1]
    t = np.arange(0.0, s[-1], step)
    return np.c_[dnp.interp(t, s, xy[:, 0]), dnp.interp(t, s, xy[:, 1])]


def _ref_tracks(pl):
    """The tracks the platform's height follows: those its edge was put by, else the nearest one within REF_REACH_M."""
    used = sorted({int(k) for k in pl.tidx[pl.snapped]})
    if used:
        return [pl.tracks[k][1] for k in used]
    best = None
    for _tid, xy in pl.tracks:
        d = min(bs.dist_to_path(xy, p) for p in pl.ring[::max(1, len(pl.ring) // 12)])
        if d < REF_REACH_M and (best is None or d < best[0]):
            best = (d, xy)
    return [best[1]] if best else []


def _finite_1d(vals):
    """Fill non-finite 1D samples by linear interpolation from finite neighbors; return None if none are finite."""
    arr = np.asarray(vals, np.float64)
    if not len(arr):
        return None
    fin = np.isfinite(arr)
    if fin.all():
        return arr
    if not fin.any():
        return None
    idx = np.arange(len(arr), dtype=np.float64)
    return np.interp(idx, idx[fin], arr[fin])


def reference(frame, elev, pl):
    """[(poly (k, 2), z (k,))] the rail head's height along each track the platform stands by: the drawn ground at points
    every REF_STEP_M of the track within REF_NEAR_M of the platform (and a window past its ends), smoothed along the track (the
    DEM's noise out of it; the ground under a track is graded to its bed, so it is the bed), plus the rail head over the bed.
    [] without a track. top_z reads it as a profile along the track: a platform is as flat across as a track is."""
    out = []
    ring = pl.ring[::max(1, len(pl.ring) // 160)]
    for xy in _ref_tracks(pl):
        q = _resample(np.asarray(xy, float), REF_STEP_M)
        if len(q) < 2:
            continue
        d = np.sqrt((dnp.sq(q[:, None, :] - ring[None, :, :])).sum(2)).min(1)
        keep = d < REF_NEAR_M
        if not keep.any():
            continue
        i = np.flatnonzero(keep)
        lo, hi = max(0, int(i[0]) - SMOOTH_N), min(len(q) - 1, int(i[-1]) + SMOOTH_N)    # (a window's width past the platform's ends)
        sel = q[lo:hi + 1]
        if len(sel) < 2:
            continue
        g = _finite_1d(bm.ground(frame, elev, sel))
        if g is None:
            continue
        z = _smooth(_smooth(g, SMOOTH_N), SMOOTH_N) + RAIL_TOP_M
        out.append((sel, z))
    return out


def _profile_z(poly, z, xy):
    """(distance, height) of each point of xy (k, 2) against the polyline: the height of the foot of the perpendicular (the
    ends clamped), linear along each segment."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    l2 = np.maximum((ab * ab).sum(1), 1e-9)
    t = np.clip(((xy[:, None, 0] - a[None, :, 0]) * ab[None, :, 0] + (xy[:, None, 1] - a[None, :, 1]) * ab[None, :, 1]) / l2, 0.0, 1.0)
    f = a[None] + ab[None] * t[:, :, None]
    d = dnp.hypot(f[:, :, 0] - xy[:, None, 0], f[:, :, 1] - xy[:, None, 1])
    j = np.argmin(d, axis=1)
    r = np.arange(len(xy))
    tt = t[r, j]
    return d[r, j], z[j] + (z[j + 1] - z[j]) * tt


ISLAND_M = 14.0             # tracks this far from a point (beyond the nearest) are not the platform's other side
ISLAND_FADE_M = 6.0


def top_z(ref, xy, fallback):
    """Heights (k,) of the platform's top at xy: the rail head's profile along the platform's tracks. An island platform
    between two tracks (whose beds differ by a few cm to decimetres) stands at the MEAN of the two profiles at the point's
    feet: flat across, with no ridge where the nearer track changes. A track farther than ISLAND_M past the nearest (another
    platform's) counts for nothing, fading over ISLAND_FADE_M. Without a reference (fallback: xy -> z) the terrain's."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0, float)
    if not ref:
        return fallback(xy)
    out = np.empty(len(xy))
    for c in range(0, len(xy), 1500):
        q = xy[c:c + 1500]
        ds, zs = [], []
        for poly, z in ref:
            d, zz = _profile_z(poly, z, q)
            ds.append(d)
            zs.append(zz)
        ds, zs = np.array(ds), np.array(zs)
        valid = np.isfinite(zs) & np.isfinite(ds)
        ds_eff = np.where(valid, ds, np.inf)
        dmin = ds_eff.min(0)
        extra = np.where(np.isfinite(dmin), ds_eff - dmin, np.inf)             # (how much farther than the nearest track)
        w = np.where(valid, np.clip((ISLAND_M - extra) / ISLAND_FADE_M, 0.0, 1.0), 0.0)
        wsum = w.sum(0)
        zs_safe = np.where(valid, zs, 0.0)
        chunk = (w * zs_safe).sum(0) / np.maximum(wsum, 1e-12)
        miss = wsum <= 1e-12
        if miss.any():
            chunk = np.where(miss, fallback(q), chunk)
        out[c:c + 1500] = chunk
    return out


BAND_M = 4.0                # the top is cut into bands this long across the platform's axis (small triangles)


def _clip_half(poly, u, c, keep_ge):
    """Sutherland-Hodgman: the part of the polygon (k, 2) where poly @ u >= c (keep_ge) or <= c."""
    out = []
    n = len(poly)
    if n == 0:
        return poly
    v = dnp.matmul(poly, u) - c
    if not keep_ge:
        v = -v
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        va, vb = v[i], v[(i + 1) % n]
        if va >= 0:
            out.append(a)
        if (va >= 0) != (vb >= 0):
            denom = va - vb
            if abs(denom) > 1e-12:
                t = va / denom
                out.append(a + (b - a) * t)
    return np.asarray(out) if out else np.zeros((0, 2))


def bands(ring, step=BAND_M):
    """[polygon (k, 2)] the ring cut by lines across its long axis every `step` m (counter-clockwise pieces): each piece is
    small, so its ear-clipped triangles are too, and the top follows the track's profile between them (one ear-clipped
    ring made slivers the length of the platform: facets and waves across it)."""
    ring = np.asarray(ring, float)
    if len(ring) < 3 or not np.isfinite(ring).all():
        return []
    ring = bm._ccw(ring)
    import buildings
    try:
        _c, u, _hl, _hw = buildings.oriented_box(ring)
        u = np.asarray(u, float)
    except Exception:
        u = np.array([1.0, 0.0])
    t = dnp.matmul(ring, u)
    if not (np.isfinite(t).all() and t.max() > t.min()):
        return []
    out = []
    lo = np.floor(t.min() / step) * step
    for c0 in np.arange(lo, t.max(), step):
        piece = _clip_half(_clip_half(ring, u, c0, True), u, c0 + step, False)
        if len(piece) >= 3 and abs(bm._signed(piece)) > 0.05:
            out.append(piece)
    return out


PLATFORM_BURY_LIM_M = 0.35
LINK_BURY_LIM_M = 0.20


def _ground_2m_env(frame, elev, xy):
    """Return max(exact ground, 4-point +/-1 m cardinal average) to capture 2 m heightmap cell slope over embankment toes."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0, np.float64)
    z0 = np.asarray(bm.ground(frame, elev, xy), np.float64)
    off = np.vstack([
        np.c_[xy[:, 0] - 1.0, xy[:, 1]],
        np.c_[xy[:, 0] + 1.0, xy[:, 1]],
        np.c_[xy[:, 0], xy[:, 1] - 1.0],
        np.c_[xy[:, 0], xy[:, 1] + 1.0],
    ])
    zn = np.asarray(bm.ground(frame, elev, off), np.float64).reshape(4, len(xy))
    fin_n = np.isfinite(zn)
    cnt_n = fin_n.sum(axis=0)
    z_avg = np.where(cnt_n > 0, np.where(fin_n, zn, 0.0).sum(axis=0) / np.maximum(cnt_n, 1), np.nan)
    return np.where(np.isfinite(z_avg) & ((~np.isfinite(z0)) | ((z_avg - z0) > 1e-6)), z_avg, z0)


def _trim_buried_platform_tris(P, UV, T, frame, elev, bury_lim=PLATFORM_BURY_LIM_M):
    """Clip or drop platform top/strip triangles buried deeper than -bury_lim under graded ground."""
    P = np.asarray(P, np.float64)
    UV = np.asarray(UV, np.float64)
    T = np.asarray(T, np.int64)
    if not len(P) or not len(T) or elev is None:
        return P, UV, T
    zg_v = _ground_2m_env(frame, elev, P[:, :2])
    dv_all = P[:, 2] - zg_v
    v_ok0 = ~np.isfinite(zg_v) | (dv_all >= -bury_lim)
    ctr0 = P[T].mean(axis=1)
    zg_c0 = _ground_2m_env(frame, elev, ctr0[:, :2])
    c_ok0 = ~np.isfinite(zg_c0) | ((ctr0[:, 2] - zg_c0) >= -bury_lim)
    if bool(v_ok0.all()) and bool(c_ok0.all()):
        return P, UV, T
    hit = (~np.all(v_ok0[T], axis=1)) | (~c_ok0)
    safe_T = [T[~hit]] if (~hit).any() else []
    cand_T = T[hit]
    fP, fUV = P, UV
    for _ in range(4):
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
        sub = cand_T[need]
        which = np.argmax(np.c_[e01[need], e12[need], e20[need]], axis=1)
        rr = np.arange(len(sub))
        a = sub[rr, which]
        b = sub[rr, (which + 1) % 3]
        c = sub[rr, (which + 2) % 3]
        m_idx = len(fP) + rr
        fP = np.vstack([fP, 0.5 * (fP[a] + fP[b])])
        fUV = np.vstack([fUV, 0.5 * (fUV[a] + fUV[b])])
        cand_T = np.vstack([cand_T[~need], np.c_[a, m_idx, c], np.c_[m_idx, b, c]])
    if len(cand_T):
        zg_f = _ground_2m_env(frame, elev, fP[:, :2])
        dv_f = fP[:, 2] - zg_f
        v_ok = ~np.isfinite(zg_f) | (dv_f >= -bury_lim)
        tok = v_ok[cand_T]
        npos = tok.sum(axis=1)
        m3 = npos == 3
        if m3.any():
            t3 = cand_T[m3]
            c3 = fP[t3].mean(axis=1)
            zg3 = _ground_2m_env(frame, elev, c3[:, :2])
            ok3 = ~np.isfinite(zg3) | ((c3[:, 2] - zg3) >= -bury_lim)
            if ok3.any():
                safe_T.append(t3[ok3])

        def _clip_edge(i_ok, i_bad):
            d_ok = dv_f[i_ok]
            d_bad = dv_f[i_bad]
            denom = np.where(np.abs(d_ok - d_bad) > 1e-9, d_ok - d_bad, 1.0)
            t = np.clip((d_ok + bury_lim) / denom, 0.0, 1.0)[:, None]
            return fP[i_ok] + (fP[i_bad] - fP[i_ok]) * t, fUV[i_ok] + (fUV[i_bad] - fUV[i_ok]) * t

        m1 = npos == 1
        if m1.any():
            t1 = cand_T[m1]
            sh1 = np.argmax(tok[m1], axis=1)
            r1 = np.arange(len(t1))
            p0 = t1[r1, sh1]
            n1 = t1[r1, (sh1 + 1) % 3]
            n2 = t1[r1, (sh1 + 2) % 3]
            pe1, uve1 = _clip_edge(p0, n1)
            pe2, uve2 = _clip_edge(p0, n2)
            ie1 = len(fP) + r1
            ie2 = len(fP) + len(t1) + r1
            fP = np.vstack([fP, pe1, pe2])
            fUV = np.vstack([fUV, uve1, uve2])
            nt1 = np.c_[p0, ie1, ie2]
            ar1 = dnp.norm(np.cross(fP[nt1[:, 1]] - fP[nt1[:, 0]], fP[nt1[:, 2]] - fP[nt1[:, 0]]), axis=1)
            c1 = fP[nt1].mean(axis=1)
            zg1 = _ground_2m_env(frame, elev, c1[:, :2])
            ok1 = (ar1 > 1e-5) & (~np.isfinite(zg1) | ((c1[:, 2] - zg1) >= -bury_lim))
            if ok1.any():
                safe_T.append(nt1[ok1])
        m2 = npos == 2
        if m2.any():
            t2 = cand_T[m2]
            neg_pos = np.argmin(tok[m2], axis=1)
            sh2 = (neg_pos + 1) % 3
            r2 = np.arange(len(t2))
            p0 = t2[r2, sh2]
            p1 = t2[r2, (sh2 + 1) % 3]
            n2 = t2[r2, (sh2 + 2) % 3]
            pe1, uve1 = _clip_edge(p1, n2)
            pe0, uve0 = _clip_edge(p0, n2)
            ie1 = len(fP) + r2
            ie0 = len(fP) + len(t2) + r2
            fP = np.vstack([fP, pe1, pe0])
            fUV = np.vstack([fUV, uve1, uve0])
            nt2 = np.vstack([np.c_[p0, p1, ie1], np.c_[p0, ie1, ie0]])
            ar2 = dnp.norm(np.cross(fP[nt2[:, 1]] - fP[nt2[:, 0]], fP[nt2[:, 2]] - fP[nt2[:, 0]]), axis=1)
            c2 = fP[nt2].mean(axis=1)
            zg2 = _ground_2m_env(frame, elev, c2[:, :2])
            ok2 = (ar2 > 1e-5) & (~np.isfinite(zg2) | ((c2[:, 2] - zg2) >= -bury_lim))
            if ok2.any():
                safe_T.append(nt2[ok2])
    out_T = np.vstack([t for t in safe_T if len(t)]) if any(len(t) for t in safe_T) else np.empty((0, 3), np.int64)
    return fP, fUV, out_T


def _merge_trimmed_upward(dst, sub, frame, elev, bury_lim=LINK_BURY_LIM_M):
    """Merge sub-mesh into dst, clipping upward (nz > 0.5) faces buried deeper than -bury_lim under 2 m terrain."""
    if not sub.P:
        return
    P_all = np.concatenate(sub.P)
    UV_all = np.concatenate(sub.UV)
    T_all = np.concatenate(sub.T)
    M_all = np.concatenate(sub.M)
    if not len(T_all):
        return
    ev = P_all[T_all]
    nrm = np.cross(ev[:, 1] - ev[:, 0], ev[:, 2] - ev[:, 0])
    nl = dnp.norm(nrm, axis=1)
    is_up = (nl > 1e-12) & (nrm[:, 2] > 0.5 * nl)
    for mi, mat in enumerate(sub.mats):
        sel = M_all == mi
        if not sel.any():
            continue
        sel_dn = sel & (~is_up)
        if sel_dn.any():
            td = T_all[sel_dn]
            u, inv = np.unique(td, return_inverse=True)
            dst.add(mat, P_all[u], UV_all[u], inv.reshape(-1, 3))
        sel_up = sel & is_up
        if sel_up.any():
            tu = T_all[sel_up]
            u, inv = np.unique(tu, return_inverse=True)
            fP, fUV, fT = _trim_buried_platform_tris(
                P_all[u], UV_all[u], inv.reshape(-1, 3), frame, elev, bury_lim=bury_lim,
            )
            if len(fT):
                dst.add(mat, fP, fUV, fT)


def _slab(mesh, frame, elev, ref, ring, height):
    """The slab of a platform: its top in bands across the platform (bands), every point at the reference height + height
    (the same function along the cut lines on both sides: no cracks); the kerb wall from below the ground to the top."""
    dense = bm._densify(ring, bm.SLAB_STEP_M)
    fb = lambda xy: bm.ground(frame, elev, xy) + RAIL_TOP_M
    for piece in bands(dense):
        T = bm._triangulate(piece)
        if not len(T):
            continue
        zt = _finite_1d(top_z(ref, piece, fb) + height)
        if zt is None:
            continue
        fP, fUV, fT = _trim_buried_platform_tris(
            np.column_stack((piece, zt)), piece / TOP[1], T, frame, elev
        )
        if len(fT):
            mesh.add(TOP[0], fP, fUV, fT)
    zd = np.asarray(bm.ground(frame, elev, dense), np.float64)
    zt = _finite_1d(top_z(ref, dense, fb) + height)
    if zt is None:
        return dense, np.full(len(dense), np.nan)
    zd_safe = np.where(np.isfinite(zd), zd, zt - 0.3)
    bm.walls(mesh, KERB[0], KERB[1], dense, np.minimum(zd_safe, zt - 0.3) - bm.SLAB_FOOT_M, zt)
    return dense, zt


def _strips(mesh, ref, pl, height, frame, elev):
    """The tactile strip and the safety line along each run of the track edge, on the platform's side."""
    fb = lambda xy: bm.ground(frame, elev, xy) + RAIL_TOP_M
    ring = pl.ring
    n = len(ring)
    for run in _runs(pl.snapped, ring, pl.tidx):
        if len(run) < 3:
            continue
        pts = ring[run]
        # the ring is counter-clockwise: the platform lies to the left of its direction
        d = np.zeros_like(pts)
        d[1:-1] = pts[2:] - pts[:-2]
        d[0] = pts[1] - pts[0]
        d[-1] = pts[-1] - pts[-2]
        d /= np.maximum(dnp.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
        nrm = np.c_[-d[:, 1], d[:, 0]]
        for off, w, mat in ((STRIP_IN_M, STRIP_W_M, BAND), (LINE_IN_M, LINE_W_M, LINE)):
            a, b = pts + nrm * off, pts + nrm * (off + w)
            za = top_z(ref, a, fb) + height + LIFT_M
            zb = top_z(ref, b, fb) + height + LIFT_M
            if not (np.isfinite(za).all() and np.isfinite(zb).all()):
                continue
            P = np.vstack((np.column_stack((a, za)), np.column_stack((b, zb))))
            m = len(pts)
            T = []
            for i in range(m - 1):
                T += [[i, i + 1, m + i + 1], [i, m + i + 1, m + i]]
            s = np.concatenate(([0.0], np.cumsum(dnp.hypot(*np.diff(pts, axis=0).T))))
            UV = np.vstack((np.c_[s / mat[1], np.zeros(m)], np.c_[s / mat[1], np.full(m, w / mat[1])]))
            fP, fUV, fT = _trim_buried_platform_tris(P, UV, T, frame, elev)
            if len(fT):
                mesh.add(mat[0], fP, fUV, fT)


def surface(frame, elev, st, pl):
    """xy (k, 2) -> z (k,): the top of the platform pl (the same heights its slab is made with)."""
    h = platform_height(pl, st.country, len(st.platforms))
    ref = reference(frame, elev, pl)
    fb = lambda xy: bm.ground(frame, elev, xy) + RAIL_TOP_M
    return lambda xy: top_z(ref, np.asarray(xy, float).reshape(-1, 2), fb) + h


ROOF_H_M = 4.2              # a roof's underside over the platform: a platform canopy
ROOF_THICK_M = 0.30
ROOF_STEP_M = 12.0          # the roof's faces and walls are cut to this: every road tile has its share of them
ROOF_VERTS_MAX = 30000
COLUMN_TRACK_M = 0.9        # a column stands this far in from the platform's track edge at least
STEEL = bm.STEEL


def _roof_columns(st, ring, plats, surf):
    """[(x, y)] the columns of a roof: bm._column_points, only on a platform it covers and off the track edge."""
    edge = rs.norm(st.country)[0]
    out = []
    for p in bm._column_points(ring):
        if not any(bs.contains(pl.ring, p) for pl in plats):
            continue
        if min(bs.dist_to_path(xy, p) for _t, xy in st.tracks) < edge + COLUMN_TRACK_M:
            continue
        out.append(p)
    return out


def _roofs(mesh, frame, elev, st, box, columns_only=False):
    """The roofs over the platforms (RailStation.roofs): a flat slab ROOF_H_M over the platform's top, open on columns that
    stand on the platform (a grid and along the edge, bm._column_points)."""
    placed = []
    for rid, ring in st.roofs:
        ring = np.asarray(ring, float)
        if len(ring) < 3 or not np.isfinite(ring).all():
            continue
        ring = bm._ccw(ring)
        lo, hi = ring.min(0), ring.max(0)
        if hi[0] < box[0] - 15 or lo[0] > box[2] + 15 or hi[1] < box[1] - 15 or lo[1] > box[3] + 15:
            continue
        plats = [pl for pl in st.platforms if rid in pl.roofs]
        if not plats:
            continue
        surfs = [surface(frame, elev, st, pl) for pl in plats]
        probe = np.vstack((ring, bs.centroid(ring)[None]))
        zs = np.concatenate([f(probe) for f in surfs])
        zs_fin = zs[np.isfinite(zs)]
        if not len(zs_fin):
            continue
        ztop = float(np.median(zs_fin)) + ROOF_H_M + ROOF_THICK_M          # (one height for the whole roof: every tile alike)
        zbot = ztop - ROOF_THICK_M
        step = ROOF_STEP_M
        mat, rep = rs.canopy_material(st.roof_looks.get(rid, rs.CANOPY_DEFAULT)), STEEL[1]
        if not columns_only:                # (the lean collider has the columns only)
            bm._face(mesh, mat, rep, ring, lambda P, z=ztop: np.full(len(P), z), step=step)
            bm._face(mesh, mat, rep, ring, lambda P, z=zbot: np.full(len(P), z), up=False, step=step)
            bm.walls(mesh, mat, rep, bm._densify(ring, step), zbot, ztop)
        pts = [q for q in _roof_columns(st, ring, plats, surfs) if all(float(dnp.hypot(*(q - o))) >= 1.5 for o in placed)]
        placed += pts
        for q in pts:
            col_zs = np.asarray([f(np.asarray(q)[None])[0] for f in surfs], np.float64)
            col_fin = col_zs[np.isfinite(col_zs)]
            zf = float(np.median(col_fin)) if len(col_fin) else (zbot - ROOF_H_M)
            if not math.isfinite(zf) or zf - 0.05 >= zbot:
                continue
            half = bm.COLUMN_M / 2
            sq = np.array([[q[0] - half, q[1] - half], [q[0] + half, q[1] - half],
                           [q[0] + half, q[1] + half], [q[0] - half, q[1] + half]])
            bm.walls(mesh, mat, rep, sq, zf - 0.05, zbot)


LINK_MARGIN_M = 40.0        # a footbridge's flights may run this far past its way's ends


def _link_near(ln, box, margin=LINK_MARGIN_M):
    parts = [np.asarray(ln.xy, float)] + [np.asarray(s, float) for s in ln.steps]
    parts = [p.reshape(-1, 2) for p in parts if len(p)]
    if not parts:
        return False
    pts = np.vstack(parts)
    if not np.isfinite(pts).all():
        return False
    lo, hi = pts.min(0), pts.max(0)
    return not (hi[0] < box[0] - margin or lo[0] > box[2] + margin or hi[1] < box[1] - margin or lo[1] > box[3] + margin)


RAMP_SLOPE = 0.125          # 1:8, a ramp's rise over its run
RAMP_W_M = 2.0
RAMP_IN_M = 1.5             # the ramp's centre line stands this far in from the track edge
RAMP_MIN_H_M = 0.25         # a platform lower than this over the ground at its end has no ramp
RAMP_MAX_M = 24.0
RAMP_MIN_RUN_M = 30.0       # only the ends of a run of the track edge at least this long


def _ramps(mesh, frame, elev, ref, pl, height):
    """A ramp past each end of each long run of the platform's track edge: down to the ground, 1:8, RAMP_W_M wide, on the
    run's direction, standing RAMP_IN_M in from the edge."""
    fb = lambda xy: bm.ground(frame, elev, xy) + RAIL_TOP_M
    for run in _runs(pl.snapped, pl.ring, pl.tidx):
        pts = pl.ring[run]
        if len(pts) < 3 or float(dnp.hypot(*np.diff(pts, axis=0).T).sum()) < RAMP_MIN_RUN_M:
            continue
        for end, away in ((0, -1.0), (-1, 1.0)):
            a, b = (pts[0], pts[1]) if end == 0 else (pts[-1], pts[-2])
            d = (a - b)
            dl = float(dnp.hypot(*d))
            if dl < 1e-6:
                continue
            t = d / dl                                   # (out of the platform along the edge)
            run_dir = (pts[1] - pts[0]) if end == 0 else (pts[-1] - pts[-2])
            n = np.array([-run_dir[1], run_dir[0]])
            n = n / max(float(dnp.hypot(*n)), 1e-9)       # (inward: the platform is to the left of the run's direction)
            start = a + n * RAMP_IN_M
            z0 = float(top_z(ref, start[None], fb)[0]) + height
            g0 = float(bm.ground(frame, elev, start[None])[0])
            if not (math.isfinite(z0) and math.isfinite(g0)) or z0 - g0 < RAMP_MIN_H_M:
                continue
            length = min(RAMP_MAX_M, (z0 - g0) / RAMP_SLOPE)
            line = np.c_[start[0] + t[0] * np.arange(0.0, length + 0.5, 1.0), start[1] + t[1] * np.arange(0.0, length + 0.5, 1.0)]
            line = line[:max(2, int(length) + 1)]
            s_ = np.arange(len(line)) * 1.0
            z = z0 - s_ * RAMP_SLOPE
            lat_n = np.array([-t[1], t[0]]) * (0.5 * RAMP_W_M)
            g_c = _ground_2m_env(frame, elev, line)
            g_p = _ground_2m_env(frame, elev, line + lat_n)
            g_m = _ground_2m_env(frame, elev, line - lat_n)
            gg = np.maximum(
                np.where(np.isfinite(g_c), g_c, -np.inf),
                np.maximum(
                    np.where(np.isfinite(g_p), g_p, -np.inf),
                    np.where(np.isfinite(g_m), g_m, -np.inf),
                ),
            )
            z = np.where(np.isfinite(gg), np.maximum(z, gg + 0.03), z)
            sub = bm._Mesh()
            railbridges._strip(sub, line, z, RAMP_W_M, 0.4, CONCRETE, KERB)
            _merge_trimmed_upward(mesh, sub, frame, elev)


def _near(pl, box, margin=TILE_MARGIN_M):
    ring = np.asarray(pl.ring, float)
    if len(ring) < 3 or not np.isfinite(ring).all():
        return False
    lo, hi = ring.min(0), ring.max(0)
    return not (hi[0] < box[0] - margin or lo[0] > box[2] + margin or hi[1] < box[1] - margin or lo[1] > box[3] + margin)


def build(frame, box, stations, elev, mesh, tactile=True, collide=False):
    """The platforms (and, drawn, the roofs) of stations that reach the tile box into mesh (a busstationmesh._Mesh);
    collide: for the lean collider, the slabs and the roofs' columns."""
    for st in stations:
        bands = getattr(elev, "content_bands", None)
        if bands:
            footprints = [pl.ring for pl in st.platforms] + [ring for _, ring in st.roofs]
            for link in st.links:
                footprints.extend([link.xy, *link.steps])
            if any(bands.intersects(ring, 6.0, filled=True) for ring in footprints):
                continue
        for pl in st.platforms:
            if not _near(pl, box) or len(pl.ring) < 3:
                continue
            h = platform_height(pl, st.country, len(st.platforms))
            ref = reference(frame, elev, pl)
            _slab(mesh, frame, elev, ref, pl.ring, h)
            if tactile and ref:
                _strips(mesh, ref, pl, h, frame, elev)
            if ref:
                _ramps(mesh, frame, elev, ref, pl, h)
        _roofs(mesh, frame, elev, st, box, columns_only=collide)
        for ln in st.links:
            if ln.kind == "over" and _link_near(ln, box):
                sub = bm._Mesh()
                railbridges.add(sub, frame, elev, st, ln, collide=collide)
                _merge_trimmed_upward(mesh, sub, frame, elev)
            elif ln.kind == "under" and _link_near(ln, box):
                railunderpass.add(mesh, frame, elev, st, ln, collide=collide)
            elif ln.kind == "level" and _link_near(ln, box, 6.0):
                sub = bm._Mesh()
                railcrossings.add(sub, frame, elev, st, ln, collide=collide)
                _merge_trimmed_upward(mesh, sub, frame, elev)


def mesh(frame, box, stations, elev, origin, overlap=False):
    """The station meshes of the tile box (x0, y0, x1, y1): (V, T, UV, mats, idx) in the road mesh's form, or None."""
    m = bm._Mesh()
    build(frame, box, stations, elev, m)
    return m.result(box, origin, overlap)


def collision(frame, box, stations, elev, origin):
    """(mesh, boxes) the platforms' lean collision of the tile box: the slabs' tops and kerb walls, as busstationmesh's, and
    their 20 m boxes [x0, y0, z0, x1, y1, z1] (frame metres); (None, []) without any."""
    m = bm._Mesh()
    build(frame, box, stations, elev, m, tactile=False, collide=True)
    got = m.result(box, origin)
    if got is None:
        return None, []
    V = np.asarray(got[0], float) + np.asarray(origin, float)
    V = V[np.isfinite(V).all(axis=1)]
    if not len(V):
        return None, []
    boxes = []
    keys = np.floor(V[:, :2] / 20.0).astype(np.int64)
    for k in np.unique(keys, axis=0):
        sel = V[(keys[:, 0] == k[0]) & (keys[:, 1] == k[1])]
        boxes.append([round(float(sel[:, 0].min() - 0.5), 2), round(float(sel[:, 1].min() - 0.5), 2),
                      round(float(sel[:, 2].min() - 0.5), 2), round(float(sel[:, 0].max() + 0.5), 2),
                      round(float(sel[:, 1].max() + 0.5), 2), round(float(sel[:, 2].max() + 0.5), 2)])
    return got, boxes
