"""Tunnel lids (GitHub #1083): the ground a bare-earth DEM leaves out over a tunnel under a road mapped on the ground.

A lidar terrain model leaves out structures: over a short cut-and-cover underpass (Vienna's Suedtiroler Platz over the
Wiedner Guertel, Porte Maillot in Paris), a motorway's cover section, or a road bridge mapped as a plain way over a
road mapped as a tunnel, it has the cutting's floor where the lid or the deck should be. tunnel_sections then saw no
ground over the tunnel (an open road), and the road mapped on top followed the DEM down into the trench: a pit 3-7 m
deep across a square or a road, retaining walls along it, its asphalt broken over the steps.

The evidence is the road on top: a ground road for motor traffic crossing over a tunnel cannot be at its floor. Where
the DEM puts it within LID_FLOOR_M of the tunnel's floor while the same road stands TUNNEL_OPEN_COVER over that floor
on both sides of the crossing (within LID_REACH_M, along itself), the structure is missing: a lid is put back under
the road, straight between where it leaves the trench on either side, as a deck between its abutments
(lids_of). Two such roads crossing one tunnel less than LID_JOIN_M apart, the banks between them high too: the
tunnel's width between them is filled as well (the square between Suedtiroler Platz and its slip roads).

Lids.apply puts them in the shared ground (z = max(z, lid)) before anything plans from it: the road plans
(PlanStore's elev), the tunnel sections (which then find a low arch under the road), the terrain blocks, the road
tiles and the props, in every process alike (blockworker.ground, earthd.Server.ground).
"""
import math
import os
import threading
from collections import OrderedDict

import numpy as np
import dmath
import dnp

# Enabled by default (can still be turned off via BNE_TUNNEL_LIDS=off/0/false).
ON = os.environ.get("BNE_TUNNEL_LIDS", "on").lower() in ("1", "on", "true")

CREST_MIN_STEP_M = 0.04  # m: continue walking gentle sloped trench banks (>= 2%) past TUNNEL_OPEN_COVER
CREST_WALK_M = 24.0      # m: max distance beyond TUNNEL_OPEN_COVER to walk up to the bank crest
LID_ARCH_CLEAR_M = 3.40  # m: minimum low-arch headroom below TUNNEL_SOIL_M under a restored lid

LID_FLOOR_M = 1.0       # m: the road on top's DEM this near the tunnel's floor at the crossing: in the trench
LID_REACH_M = 60.0      # m along the road on top, either side of the crossing, where it must climb out of the trench
                        # (Capitol Crossing over I-395: a trench ~60 m wide)
LID_STEP_M = 2.0        # m: the road on top sampled this often
LID_JOIN_M = 40.0       # m: two lids over one tunnel this near each other (along it): the ground between them too
LID_BANK_M = (8.0, 16.0, 24.0)  # m past the tunnel's edge where its banks are read (a join's)
TUNNEL_STEP_M = 4.0     # m: the tunnel sampled this often (grading.VERTEX_STEP)
NOT_MOTOR = {"footway", "path", "steps", "cycleway", "pedestrian", "bridleway", "track", "corridor", "sidewalk",
             "crossing", "living_street_foot"}
SADDLE_WALK_CLASSES = {"footway", "pedestrian", "cycleway", "path", "steps"}
SADDLE_PORTAL_PAD_M = 6.0   # m inside an already-covered section before restoring a shallow vault-saddle lid
CELLS_KEPT = 256        # cells' lids kept per process
M_LAT = 111320.0


def _resample(xy, step):
    """(xy, s): the polyline xy every ~step m (its vertices' arc lengths s). Pure."""
    xy = np.asarray(xy, np.float64)
    d = dnp.hypot(*np.diff(xy, axis=0).T)
    s0 = np.r_[0.0, np.cumsum(d)]
    if s0[-1] <= 0:
        return xy[:1], np.zeros(1)
    n = max(1, int(math.ceil(s0[-1] / step)))
    s = np.linspace(0.0, s0[-1], n + 1)
    return np.c_[dnp.interp(s, s0, xy[:, 0]), dnp.interp(s, s0, xy[:, 1])], s


def _cross(a, b, p, q):
    """(t, u) of the segments a-b and p-q where they cross (0 <= t, u <= 1), else None. Pure."""
    r, d = b - a, q - p
    den = r[0] * d[1] - r[1] * d[0]
    if abs(den) < 1e-12:
        return None
    w = p - a
    t = (w[0] * d[1] - w[1] * d[0]) / den
    u = (w[0] * r[1] - w[1] * r[0]) / den
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return t, u
    return None


def _crossings(T, R):
    """[(s along T, s along R, sine of the angle)] where the polylines T and R cross. Pure. Each road segment's
    crossing tests against all of T's segments run as arrays (the elementwise float64 operations of _cross, so the same
    bits: tests/test_tunnellids.py checks it against _crossings_ref); only the hits take the Python path below, in T's
    order."""
    sT = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(T, axis=0).T))]
    sR = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(R, axis=0).T))]
    out = []
    lo, hi = T.min(axis=0), T.max(axis=0)
    lo0, lo1, hi0, hi1 = float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])
    A = T[:-1]
    rv = T[1:] - A                          # (the tunnel's segments' vectors)
    r0, r1 = rv[:, 0], rv[:, 1]
    la_all = dnp.hypot(r0, r1)
    for j in range(len(R) - 1):
        p, q = R[j], R[j + 1]
        px, py = float(p[0]), float(p[1])
        qx, qy = float(q[0]), float(q[1])
        if (px > hi0 and qx > hi0) or (px < lo0 and qx < lo0) or (py > hi1 and qy > hi1) or (py < lo1 and qy < lo1):
            continue
        d = q - p
        den = r0 * d[1] - r1 * d[0]
        ok = np.abs(den) >= 1e-12
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        dn = den[idx]
        w0, w1 = p[0] - A[idx, 0], p[1] - A[idx, 1]
        t = (w0 * d[1] - w1 * d[0]) / dn
        u = (w0 * r1[idx] - w1 * r0[idx]) / dn
        hit = (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)
        if not hit.any():
            continue
        lb = dnp.hypot(*d)
        for k in np.flatnonzero(hit):
            i = int(idx[k])
            la = la_all[i]
            if la <= 0 or lb <= 0:
                continue
            a = rv[i]
            sin = abs(a[0] * d[1] - a[1] * d[0]) / (la * lb)
            c = (sT[i] + t[k] * la, sR[j] + u[k] * lb, float(sin))
            if not any(abs(c[0] - o[0]) < 0.5 and abs(c[1] - o[1]) < 0.5 for o in out):    # (at a shared vertex)
                out.append(c)
    return out


def _along(R, s0, ds, reach):
    """Points of the polyline R from arc length s0 on in direction ds (+1 / -1) every LID_STEP_M up to reach, carried
    on straight past its end (a road ending at a junction short of the bank goes on there): (points (k, 2), their
    distances from s0). Pure."""
    sR = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(R, axis=0).T))]
    d = np.arange(0.0, reach + 1e-9, LID_STEP_M)
    s = s0 + ds * d
    pts = np.c_[dnp.interp(s, sR, R[:, 0]), dnp.interp(s, sR, R[:, 1])]
    past = (s < 0.0) | (s > sR[-1])
    if past.any():
        end = 0 if ds < 0 else len(R) - 1
        nb = 1 if ds < 0 else len(R) - 2
        u = R[end] - R[nb]
        n = dnp.hypot(*u)
        if n > 0:
            u = u / n
            over = np.where(s < 0.0, -s, s - sR[-1])[past]
            pts[past] = R[end] + over[:, None] * u
    return pts, d


def lid_clear(th_min=0.0):
    """m over the tunnel's floor a road crossing over it must keep: its vault's top (the tube is never lower than th_min,
    a major road's 5 m under roads.MAJOR_LOW_H, and never lower than a low arch's LID_ARCH_CLEAR_M) and TUNNEL_SOIL_M of
    arch and soil over it, never less than TUNNEL_OPEN_COVER. Pure."""
    from roads import TUNNEL_OPEN_COVER, TUNNEL_SOIL_M
    return max(float(TUNNEL_OPEN_COVER), float(TUNNEL_SOIL_M) + max(LID_ARCH_CLEAR_M, float(th_min or 0.0)))


def _free_portal_rays(tunnels):
    """[(p_end (2,), out_unit (2,), thw)] for every non-joined tunnel endpoint in `tunnels`. Pure."""
    ends = []
    for item in tunnels:
        arr = np.asarray(item[0], np.float64)[:, :2]
        if len(arr) >= 2:
            ends.append((arr, float(item[1])))
    rays = []
    for i, (arr, thw) in enumerate(ends):
        for p_e, p_nb in ((arr[0], arr[1]), (arr[-1], arr[-2])):
            joined = any(
                j != i and (
                    float(dnp.hypot(*(p_e - other[0]))) < 2.0
                    or float(dnp.hypot(*(p_e - other[-1]))) < 2.0
                )
                for j, (other, _hw_o) in enumerate(ends)
            )
            if joined:
                continue
            dv = p_e - p_nb
            dn = float(dnp.hypot(dv[0], dv[1]))
            if dn > 1e-9:
                rays.append((p_e, dv / dn, thw))
    return rays


def _cap_lid_hw_away_from_portals(xy, hw, rhw, portal_rays):
    """Clamp lid half-width `hw` so its capsule never touches a free portal sill or outward approach centerline;
    returns adjusted `hw`, or None if the crossing road itself overlaps the open portal mouth."""
    if not portal_rays or len(xy) < 2:
        return float(hw)
    a = xy[:-1]
    ab = xy[1:] - a
    l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
    lo = xy.min(axis=0) - float(hw) - 1.0
    hi = xy.max(axis=0) + float(hw) + 1.0
    out_steps = np.arange(0.0, 34.0, 2.0, dtype=np.float64)
    min_allow = max(float(rhw), 0.75) + 0.25
    hw_cur = float(hw)
    for p_e, out_u, _thw in portal_rays:
        q = p_e[None, :] + out_steps[:, None] * out_u[None, :]
        in_box = (
            (q[:, 0] >= lo[0]) & (q[:, 0] <= hi[0])
            & (q[:, 1] >= lo[1]) & (q[:, 1] <= hi[1])
        )
        if not in_box.any():
            continue
        q_sub = q[in_box]
        t = np.clip(
            ((q_sub[:, None, 0] - a[None, :, 0]) * ab[None, :, 0]
             + (q_sub[:, None, 1] - a[None, :, 1]) * ab[None, :, 1]) / l2[None, :],
            0.0,
            1.0,
        )
        px = a[None, :, 0] + t * ab[None, :, 0]
        py = a[None, :, 1] + t * ab[None, :, 1]
        d_min = float(np.min(dnp.hypot(q_sub[:, None, 0] - px, q_sub[:, None, 1] - py)))
        if d_min <= min_allow:
            return None
        if d_min - 0.35 < hw_cur:
            hw_cur = d_min - 0.35
    return hw_cur


def _camber_lid(pa, da, za, pb, db, zb, f, lid_min_clear, thw_skew):
    """Build (xy, z, z_cross) along a crossing strip, keeping full lift across thw_skew and tapering flush to za/zb."""
    xy = np.r_[pa[::-1], pb[1:]]
    t = np.r_[-(np.arange(len(pa)) * LID_STEP_M)[::-1], np.arange(1, len(pb)) * LID_STEP_M]
    z = za + (zb - za) * (t + da) / max(da + db, 1e-9)
    z_cross = za + (zb - za) * da / max(da + db, 1e-9)
    need_lift = max(0.0, (f + lid_min_clear) - z_cross)
    if need_lift > 1e-6:
        thw_cam = min(float(thw_skew), max(0.0, min(da, db) - 2.0))
        span_side = np.where(t < 0.0, np.maximum(da - thw_cam, 2.0), np.maximum(db - thw_cam, 2.0))
        w_cam = np.clip(1.0 - np.maximum(0.0, np.abs(t) - thw_cam) / span_side, 0.0, 1.0)
        w_cam[0] = 0.0
        w_cam[-1] = 0.0
        z = z + need_lift * w_cam
        z_cross = z_cross + need_lift
    return xy, z, z_cross


def lids_of(tunnels, roads, z_at, walk_roads=()):
    """The lids of one map cell in a metric frame: [(xy (k, 2), z (k,), half width)].

    tunnels: [(xy (k, 2), half width)] of the tunnel parts; roads: [(xy (k, 2), half width)] of the ground parts of
    the roads for motor traffic; walk_roads: optional [(xy (k, 2), half width)] of surface walkways considered only
    for shallow DEM saddles over already-covered tunnel sections; z_at(xy) -> the raw DEM's heights. Pure."""
    from roads import (
        SECTION_MIN_M,
        TUNNEL_OPEN_COVER,
        TUNNEL_ROAD_CLEAR_M,
        TUNNEL_ROAD_MIN_SIN,
        TUNNEL_SOIL_M,
        tunnel_sections,
    )
    from grading import TUNNEL_KEEP_M
    if not tunnels or (not roads and not walk_roads):
        return []
    road_boxes = [(R, rhw, float(R[:, 0].min()), float(R[:, 1].min()), float(R[:, 0].max()), float(R[:, 1].max()))
                  for R, rhw in roads if len(R) >= 2]
    walk_boxes = [(R, rhw, float(R[:, 0].min()), float(R[:, 1].min()), float(R[:, 0].max()), float(R[:, 1].max()))
                  for R, rhw in walk_roads if len(R) >= 2]
    if not road_boxes and not walk_boxes:
        return []
    portal_rays = _free_portal_rays(tunnels)
    out = []
    for item in tunnels:
        T0, thw = item[0], item[1]
        # (a tunnel's own lowest tube height, when its caller knows it: the lid keeps its vault's top and soil under the road)
        lid_min_clear = lid_clear(item[2] if len(item) > 2 else 0.0)
        T, sT = _resample(T0, TUNNEL_STEP_M)
        if len(T) < 3:
            continue
        tx0, ty0 = float(T[:, 0].min()), float(T[:, 1].min())
        tx1, ty1 = float(T[:, 0].max()), float(T[:, 1].max())
        candidates = []
        for R, rhw, rx0, ry0, rx1, ry1 in road_boxes:
            if rx0 > tx1 or rx1 < tx0 or ry0 > ty1 or ry1 < ty0:
                continue
            for s_t, s_r, sin in _crossings(T, R):
                if sin >= TUNNEL_ROAD_MIN_SIN:
                    candidates.append((R, rhw, s_t, s_r, sin))
        walk_candidates = []
        for R, rhw, rx0, ry0, rx1, ry1 in walk_boxes:
            if rx0 > tx1 or rx1 < tx0 or ry0 > ty1 or ry1 < ty0:
                continue
            for s_t, s_r, sin in _crossings(T, R):
                if sin >= TUNNEL_ROAD_MIN_SIN:
                    walk_candidates.append((R, rhw, s_t, s_r, sin))
        if not candidates and not walk_candidates:
            continue
        gT = np.asarray(z_at(T), np.float64)
        if not np.isfinite(gT).all():
            continue
        floor, _kinds = tunnel_sections(sT, gT)
        lids = []                       # (s along the tunnel, the lid's height there)
        for R, rhw, s_t, s_r, sin in candidates:
            f = float(dnp.interp(s_t, sT, floor))
            thw_skew = (float(thw) + 1.0) / max(float(sin), 0.35)
            ends = []
            raw_sides = []
            for ds in (-1.0, 1.0):
                pts, d = _along(R, s_r, ds, LID_REACH_M)
                z = np.asarray(z_at(pts), np.float64)
                if not np.isfinite(z).all() or z[0] - f > LID_FLOOR_M:
                    break
                up = np.flatnonzero(z >= f + TUNNEL_OPEN_COVER)
                if not len(up):
                    break
                k0 = int(up[0])
                k = k0
                while (k + 1 < len(z) and (d[k + 1] - d[k0]) <= CREST_WALK_M
                       and z[k + 1] > z[k] + CREST_MIN_STEP_M):
                    k += 1
                ends.append((pts[:k + 1], d[k], float(z[k])))
                raw_sides.append((pts, d, z, k))
            if len(ends) != 2:
                continue
            (pa, da, za), (pb, db, zb) = ends
            z_cross0 = za + (zb - za) * da / max(da + db, 1e-9)
            if z_cross0 < f + lid_min_clear - 1e-6:
                ext_ends = []
                for pts_s, d_s, z_s, k_s in raw_sides:
                    kk = k_s
                    while kk + 1 < len(z_s) and d_s[kk] < thw_skew + 4.0 and z_s[kk + 1] >= f + TUNNEL_OPEN_COVER:
                        kk += 1
                    ext_ends.append((pts_s[:kk + 1], d_s[kk], float(z_s[kk])))
                (pa, da, za), (pb, db, zb) = ext_ends
            xy, z, z_cross = _camber_lid(pa, da, za, pb, db, zb, f, lid_min_clear, thw_skew)
            hw = _cap_lid_hw_away_from_portals(
                xy, max(rhw + TUNNEL_ROAD_CLEAR_M, 0.5 * SECTION_MIN_M + 1.0), rhw, portal_rays,
            )
            if hw is None:
                continue
            out.append((xy, z, hw))
            lids.append((s_t, z_cross))
        if (_kinds > 0).any() and float(sT[-1]) > 2.0 * SADDLE_PORTAL_PAD_M:
            cov_f = (_kinds > 0).astype(np.float64)
            s_max = float(sT[-1])
            for R, rhw, s_t, s_r, sin in candidates + walk_candidates:
                if s_t < SADDLE_PORTAL_PAD_M or s_t > s_max - SADDLE_PORTAL_PAD_M:
                    continue
                if (float(dnp.interp(s_t, sT, cov_f)) < 0.99
                        or float(dnp.interp(s_t - SADDLE_PORTAL_PAD_M, sT, cov_f)) < 0.99
                        or float(dnp.interp(s_t + SADDLE_PORTAL_PAD_M, sT, cov_f)) < 0.99):
                    continue
                f = float(dnp.interp(s_t, sT, floor))
                thw_skew = (float(thw) + 1.2) / max(float(sin), 0.35)
                s_ends = []
                for ds in (-1.0, 1.0):
                    pts, d = _along(R, s_r, ds, LID_REACH_M)
                    z = np.asarray(z_at(pts), np.float64)
                    if not np.isfinite(z).all():
                        break
                    dz0 = float(z[0]) - f
                    if dz0 <= LID_FLOOR_M or dz0 >= lid_min_clear - 0.05:
                        break
                    up = np.flatnonzero(z >= f + lid_min_clear)
                    if not len(up):
                        # (a road that never climbs to its lid's height inside the reach: the lid runs out to the
                        # ground at the reach's end, as a ramp, not a missing vault cover)
                        up = np.array([len(z) - 1])
                    k0 = int(up[0])
                    k = k0
                    while (k + 1 < len(z) and (d[k + 1] - d[k0]) <= CREST_WALK_M
                           and z[k + 1] > z[k] + CREST_MIN_STEP_M):
                        k += 1
                    while k + 1 < len(z) and d[k] < thw_skew + 4.0 and z[k + 1] >= f + lid_min_clear:
                        k += 1
                    s_ends.append((pts[:k + 1], d[k], float(z[k])))
                if len(s_ends) != 2:
                    continue
                (pa, da, za), (pb, db, zb) = s_ends
                xy, z, _zc = _camber_lid(pa, da, za, pb, db, zb, f, lid_min_clear, thw_skew)
                hw_s = _cap_lid_hw_away_from_portals(
                    xy, float(rhw) + float(TUNNEL_ROAD_CLEAR_M), rhw, portal_rays,
                )
                if hw_s is not None:
                    out.append((xy, z, hw_s))
        lids.sort()
        for (s1, z1), (s2, z2) in zip(lids, lids[1:]):
            if not 0.0 < s2 - s1 <= LID_JOIN_M:
                continue
            m = (sT >= s1) & (sT <= s2)
            if m.sum() < 2:
                continue
            seg = T[m]
            mid = len(seg) // 2
            u = seg[min(mid + 1, len(seg) - 1)] - seg[max(mid - 1, 0)]
            n = dnp.hypot(*u)
            if n <= 0:
                continue
            nrm = np.array([-u[1], u[0]]) / n
            banks = []
            for side in (-1.0, 1.0):
                pts = seg[mid] + side * (thw + np.asarray(LID_BANK_M))[:, None] * nrm
                banks.append(float(np.median(np.asarray(z_at(pts), np.float64))))
            fm = float(dnp.interp(0.5 * (s1 + s2), sT, floor))
            if min(banks) < fm + TUNNEL_OPEN_COVER:
                continue
            zj = max(min(min(banks), z1, z2), fm + lid_min_clear)
            out.append((seg, np.full(len(seg), zj), thw + TUNNEL_KEEP_M))
    return out


def lid_z(lids, x, y):
    """The lids' height at the points (x, y) of their frame (NaN where none). Pure."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    out = np.full(x.shape, np.nan)
    for xy, z, hw in lids:
        lo, hi = xy.min(axis=0) - hw, xy.max(axis=0) + hw
        m = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
        if not m.any():
            continue
        px, py = x[m], y[m]
        best = np.full(px.shape, np.inf)
        bz = np.full(px.shape, np.nan)
        for i in range(len(xy) - 1):
            a, b = xy[i], xy[i + 1]
            ab = b - a
            L2 = float(dnp.matmul(ab, ab))
            t = np.zeros(px.shape) if L2 <= 0 else np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / L2, 0, 1)
            d = dnp.hypot(px - (a[0] + t * ab[0]), py - (a[1] + t * ab[1]))
            nz = z[i] + t * (z[i + 1] - z[i])
            w = d < best
            best = np.where(w, d, best)
            bz = np.where(w, nz, bz)
        bz = np.where(best <= hw, bz, np.nan)
        cur = out[m]
        out[m] = np.where(np.isnan(cur), bz, np.fmax(cur, bz))
    return out


class Lids:
    """The lids of the map cells around any points, from mapdata's roads layer and the raw DEM (raw(lat, lon) -> m:
    the planning zoom's, grading.PROFILE_ZOOM, in every process alike), each cell's once."""

    def __init__(self, md, raw):
        self.md, self.raw = md, raw
        self.lock = threading.Lock()
        self.cells = OrderedDict()      # cell key -> (lat0, lon0, [lids in the cell's own metric frame])
        self.key_locks = {}             # cell key -> the lock of its build

    def _feats(self, key):
        got = self.md.cell(key, layers=("roads",), kind="demand")
        return got.layers.get("roads") if got is not None else None

    def _cell(self, key):
        with self.lock:
            got = self.cells.get(key)
            if got is not None:
                self.cells.move_to_end(key)
                return got
        with self.lock:
            kl = self.key_locks.setdefault(key, threading.Lock())
        with kl:                        # (one build of a cell at a time: a second asker takes the first's)
            with self.lock:
                got = self.cells.get(key)
                if got is not None:
                    self.cells.move_to_end(key)
                    return got
            try:
                got = self._build(key)
            except Exception as e:      # (no lids this time; asked again next time, not remembered)
                import logging
                logging.getLogger("earthd.tunnellids").debug("tunnel lids of %s: %s: %s", key, type(e).__name__, e)
                return 0.0, 0.0, []
        with self.lock:
            self.cells[key] = got
            while len(self.cells) > CELLS_KEPT:
                self.cells.popitem(last=False)
        return got

    def _build(self, key):
        import mapcells
        import roads as roadsmod
        lon0, lat0, lon1, lat1 = key.bounds()
        la0, lo0 = 0.5 * (lat0 + lat1), 0.5 * (lon0 + lon1)
        k = M_LAT * dmath.cos(math.radians(la0))
        feats = self._feats(key)
        if feats is None or not len(feats):
            return la0, lo0, []

        def xy(ring):
            r = np.asarray(ring, np.float64)
            return np.c_[(r[:, 0] - lo0) * k, (r[:, 1] - la0) * M_LAT]
        ts = roadsmod.tunnel_specs(feats)
        def th_min(spec):
            """The lowest tube a tunnel of this class is drawn with (roads.MAJOR_LOW_H on a major road)."""
            major = getattr(spec, "cls", None) in roadsmod.CONCRETE_WALL_CLASSES
            return float(roadsmod.MAJOR_LOW_H if major else roadsmod.TUNNEL_LOW_H)

        raw_tunnels = [
            (r, ts[i].width / 2, th_min(ts[i]))
            for i in range(len(feats))
            if ts[i] is not None
            for r in roadsmod.tunnel_parts(feats, i)
            if len(r) >= 2
        ]
        if not raw_tunnels:
            return la0, lo0, []
        tunnels = [(xy(r), thw, thm) for r, thw, thm in raw_tunnels]
        t_all = np.vstack([np.asarray(r, np.float64)[:, :2] for r, _, _ in raw_tunnels])
        eps_lat = 10.0 / M_LAT
        eps_lon = 10.0 / max(0.05, k)
        tlon0, tlat0 = float(t_all[:, 0].min()) - eps_lon, float(t_all[:, 1].min()) - eps_lat
        tlon1, tlat1 = float(t_all[:, 0].max()) + eps_lon, float(t_all[:, 1].max()) + eps_lat
        pad_lat = (LID_REACH_M + 20.0) / M_LAT
        pad_lon = (LID_REACH_M + 20.0) / max(0.05, k)
        try:
            nkeys = list(mapcells.cells_for_bbox(tlat0 - pad_lat, tlon0 - pad_lon,
                                                 tlat1 + pad_lat, tlon1 + pad_lon))
        except Exception:
            nkeys = [key]
        if key not in nkeys:
            nkeys.insert(0, key)

        roads, walk_roads, seen = [], [], set()
        for nk in nkeys:
            nf = feats if nk == key else None
            if nf is None:
                try:
                    nf = self._feats(nk)
                except Exception:
                    continue
            if nf is None or not len(nf):
                continue
            cls = nf.attrs.get("class")
            sub = nf.attrs.get("subtype")
            po = getattr(nf, "part_off", None)
            ro = getattr(nf, "ring_off", None)
            co = getattr(nf, "coord_off", None)
            ll = getattr(nf, "lonlat", None)
            has_bbox = po is not None and ro is not None and co is not None and ll is not None
            rs = None
            for i in range(len(nf)):
                c_name = str(cls[i]) if cls is not None else ""
                is_walk = c_name in SADDLE_WALK_CLASSES and (sub is None or str(sub[i]) == "road")
                if not is_walk and c_name in NOT_MOTOR:
                    continue
                if has_bbox:
                    c0 = int(co[int(ro[int(po[i])])])
                    c1 = int(co[int(ro[int(po[i]) + 1])])
                    if c1 <= c0:
                        continue
                    pts_ll = ll[c0:c1]
                    if (float(pts_ll[:, 0].max()) < tlon0 or float(pts_ll[:, 0].min()) > tlon1
                            or float(pts_ll[:, 1].max()) < tlat0 or float(pts_ll[:, 1].min()) > tlat1):
                        continue
                if rs is None:
                    rs = roadsmod.road_specs(nf)
                is_motor = rs[i] is not None and c_name not in NOT_MOTOR
                if not is_motor and not is_walk:
                    continue
                hw_i = float(rs[i].width) / 2.0 if rs[i] is not None else 1.5
                fid = str(nf.ids[i])
                for r in roadsmod.ground_parts(nf, i):
                    if len(r) < 2:
                        continue
                    sig = (
                        fid,
                        round(float(r[0][0]), 6),
                        round(float(r[0][1]), 6),
                        round(float(r[-1][0]), 6),
                        round(float(r[-1][1]), 6),
                        len(r),
                    )
                    if sig in seen:
                        continue
                    seen.add(sig)
                    if is_motor:
                        roads.append((xy(r), hw_i))
                    else:
                        walk_roads.append((xy(r), hw_i))

        def z_at(p):
            p = np.asarray(p, np.float64)
            return self.raw(la0 + p[:, 1] / M_LAT, lo0 + p[:, 0] / k)
        return la0, lo0, lids_of(tunnels, roads, z_at, walk_roads=walk_roads)

    def apply(self, la, lo, z):
        """z (the ground at (la, lo)) raised to the lids there."""
        import mapcells
        la_a, z_a = np.broadcast_arrays(np.asarray(la, np.float64), np.asarray(z, np.float64))
        shape = z_a.shape
        la_ = la_a.ravel()
        lo_ = np.broadcast_to(np.asarray(lo, np.float64), shape).ravel()
        if not len(la_):
            return z
        zz = z_a.ravel().copy()
        pad = (LID_REACH_M + 20.0) / M_LAT
        try:
            keys = mapcells.cells_for_points(la_, lo_, pad, pad / max(0.05, dmath.cos(math.radians(float(la_.mean())))))
        except Exception:
            return z
        for key in keys:
            lat0, lon0, lids = self._cell(key)
            if not lids:
                continue
            k = M_LAT * dmath.cos(math.radians(lat0))
            got = lid_z(lids, (lo_ - lon0) * k, (la_ - lat0) * M_LAT)
            zz = np.where(np.isnan(got), zz, np.fmax(zz, got))
        return zz.reshape(shape) if shape else zz.reshape(())[()]
