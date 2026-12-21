"""Tunnel entrances: the glue round earthfast's portal kernels (native/earthfast/src/portal.rs; 2026-11-12, the user:
"focus on tunnel entrances ... Many entrances are broken or ugly and look nothing like the real version").

fit(): per tunnel chunk of a road tile (roads._tunnel_chunks) the ground the entrance is built from: over the tube's
rows ("ground": where it does not cover the tube, roadmesh.tunnel builds the tube's outside), and at each end that is
a portal ("fit"): the ground along the mouth's plane (the headwall's top), beside the approach (the wing walls), the
approach's own heights, how far the headwall may reach either side before another road, and the mouth's look
(earthfast.portal_style: a mountain bore, a cut-and-cover mouth, a lesser road's shorter hood).
structure(): the mesh pieces of one mouth for roadmesh.tunnel.

The ground is the tile's own (the graded ground the terrain shows); nothing here changes a tunnel's floor, sections
or holes. BNE_PORTALS=0: the old portal face (one frame round the opening).
"""
import os

import numpy as np

import fast
import dnp

ON = os.environ.get("BNE_PORTALS", "1") != "0"
# BNE_TUNNEL_ROAD_OVER (aligned with roads.ROAD_OVER_ON, on by default): a road crossing over a mouth keeps its
# surface: the headwall's top under each column a crossing road covers no higher than that road (fit's "cap",
# capped()), not a parapet standing across its lanes (the user's report 72, 2026-11-17: Atlanta Motor Speedway's
# infield tunnel, the service road passing over its south mouth half blocked by the headwall and its soil top).
ROAD_OVER_ON = os.environ.get("BNE_TUNNEL_ROAD_OVER", "on") != "off"
WALL_IN = (0.3,)            # (ROAD_OVER_ON) m inside the mouth's plane the headwall's own footprint is read for roads
LINTEL_MIN = 0.3            # m of headwall over the crown at least under a crossing road (a road nearer the crown than
                            # this: the lintel stands this over it, capped()'s short; the tube's own height is the
                            # tunnel solve's, roads.TunnelProfiles' bore fit)
VERSION = 259               # earthfast's portal kernels
FACE_IN = (1.0, 3.0, 5.0)   # m inside the mouth's plane the ground behind the headwall is read (the highest of them:
                            # the grading flattens the approach a few metres into the mapped mouth, the hill's face
                            # stands 3 - 5 m in; the headwall holds that face, 2026-11-12)
FACE_SIDE = 3.0             # m of headwall beside the opening (over the terrain hole's ragged edge) ...
FACE_SIDE_MIN = 0.7         # ... at least, where another road runs beside the mouth
FACE_STEP = 0.5             # m between the tries of a shorter side
FACE_X = (0.5, 1.5, 3.0)    # m beyond the tube's wall where the ground along the mouth's plane is read ...
ROAD_GAP = 0.4              # m the headwall and the wings keep from another road's carriageway
WING_S = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0)   # m out of the mouth: a wing wall's stations
WING_BACK = 1.2             # m behind a wing wall's face its ground is read
RISE_IN = 12.0              # m inside the mouth where the hill over the tube is read (portal_style's rise)
SIDES_OUT = (5.0, 10.0)     # m out of the mouth where the approach's sides are read (portal_style's sides) ...
SIDES_OFF = 3.0             # ... this far beside the tube's wall
COVER_NEED = 1.0            # m of ground over the crown that covers a tube (less: its outside is built; the terrain's
                            # holes reach TUNNEL_HOLE_MARGIN over the vault, and a square's rise)
COVER_OVER = 0.3            # m the cover's top lies over the crown
COVER_OVER_BOX = 0.05       # (UNDERWATER_BOX, t1k) ... over a solved underwater part's tube (its chunks' "uw_cover"):
                            # its top 0.3 m over the crown stood 14-15 cm over the sidewalk's ground beside Holland's
                            # New Jersey mouths (ground 0.13 m over the crown), 30 lips there; the ground over it 5 cm
                            # or more now hides it
COVER_SIDE = 1.5            # m the cover's sides stand outside the tube's wall (past the terrain hole's edge)
COVER_FOOT = 1.0            # m its sides reach under the floor
COVER_EDGE_M = 0.5          # (T1) m past a record's cover's sides the ground its top follows is read (fit)
FOLLOW_DIP = 0.2           # (T1) m a record's cover's top lies under the ground it follows (cover(); over 15 cm: no
                            # second surface under the terrain or a road on it, no hand-over lip against it)
COVER_REACH = 1.0           # the ground over the tube: the lowest of its axis and this far beyond its walls either side
                            # (the terrain's holes reach TUNNEL_HOLE_MARGIN and a square past the wall)
TWIN_GAP = 0.5              # m a headwall keeps from another tube's wall (a twin bore's collar)
MAJOR = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"}

# per look: collar_out, rake, collar_t, wall_t, parapet, top_min, top_max, foot, end_min, wing_t, wing_flare, wing_low
# 0 a mountain bore on a major road: a raked concrete hood (the E39's and the A2's bores, Mapillary 2026-11-12)
# 1 a cut-and-cover mouth: a square-set collar, a lintel with a parapet over the ground, walls straight along the road
# 2 a lesser road's portal in a hillside: a shorter raked concrete hood in a low wall (Rv83 Kilbotn, GitHub #1066: the
#   entrance survey of 2026-11-12 found raked concrete hoods at 5 of its 8 mountain mouths whatever the road, Loibl,
#   Laerdal, Kilbotn, Lantos, Damsgard; masonry only at old ones, Malibu Canyon, the N85, Central Park's arches)
# 3 a low arch (an underpass, a park's transverse): a ring a hand deep in a wall with a parapet, its foot at the floor
# (the hoods: the structure one sees is the hood standing 2 - 4 m out of the slope, the headwall behind it a low ring;
# the first cut, a 0.9 m hood in a headwall 1.8 m over the crown and 3 m beside the opening, read as a flat slab next
# to the Kilbotn / Laerdal photos, 2026-11-12)
LOOKS = {
    0: (2.0, 2.5, 0.55, 0.6, 0.3, 0.6, 1.2, 1.0, 0.8, 0.5, 0.35, 0.5),
    1: (0.25, 0.0, 0.5, 0.6, 1.0, 0.9, 2.5, 1.0, 1.0, 0.5, 0.0, 0.6),
    2: (1.5, 2.0, 0.45, 0.6, 0.3, 0.5, 1.0, 1.0, 0.7, 0.5, 0.3, 0.5),
    3: (0.15, 0.0, 0.4, 0.5, 0.9, 0.6, 2.5, 0.3, 0.9, 0.45, 0.0, 0.6),
}
HOOD_FACE = 0.6             # the hill's face: the ground over the floor this share of the opening's height
LOOK_SIDE = {0: 2.2, 1: FACE_SIDE, 2: 2.0, 3: FACE_SIDE}    # m of headwall beside the opening at most, per look


def _others(roads, cells, frame, parts, tunnels=None, box=None):
    """fast.Others of the roads a mouth's walls keep off: (idx, half_w, xy, road_id, is_tunnel_part, z_arr, is_br)."""
    import mapgeom
    lines = []
    for feats in cells:
        if feats is None or len(feats) == 0:
            continue
        rs = roads.road_specs(feats)
        bs = roads.bridge_specs(feats) if hasattr(roads, "bridge_specs") else rs
        ids = getattr(feats, "ids", None)
        for i, sp in enumerate(rs):
            if sp is not None and sp.kind in roads.BUILT:
                for ring in roads.ground_parts(feats, i):
                    e, n = mapgeom.enu_xy(feats, frame, ring)
                    xy = np.c_[e, n]
                    if len(xy) >= 2:
                        lines.append((len(lines), sp.width / 2, xy, None, False, None, False))
            bsp = bs[i] if i < len(bs) else None
            if bsp is not None and bsp.kind in roads.BUILT:
                fid_r = str(ids[i]) if ids is not None and i < len(ids) else None
                rid_r = roads._tunnel_road(fid_r) if fid_r is not None else None
                for ring in roads.bridge_parts(feats, i):
                    e, n = mapgeom.enu_xy(feats, frame, ring)
                    xy = np.c_[e, n]
                    if len(xy) >= 2:
                        lines.append((len(lines), bsp.width / 2, xy, rid_r, False, None, True))
    if tunnels is not None and box is not None and getattr(tunnels, "open_parts", None) is not None:
        for fid, spec, xy, z_op, _lon in tunnels.open_parts(cells, box):
            xy_arr = np.asarray(xy, np.float64)[:, :2]
            z_arr = np.asarray(z_op, np.float64).reshape(-1)
            if len(xy_arr) >= 2 and len(z_arr) == len(xy_arr) and np.isfinite(z_arr).all():
                lines.append((len(lines), spec.width / 2, xy_arr, roads._tunnel_road(fid), False, z_arr, False))
    import roadmesh
    for fid, spec, xy, z_p, _lon in parts:
        xy = np.asarray(xy, np.float64)[:, :2]
        z_arr = np.asarray(z_p, np.float64).reshape(-1)
        if len(xy) >= 2:
            # (a twin bore's tube and its collar, not only its carriageway: the two headwalls stopped on each other's
            # roads and overlapped by the shoulders between)
            lines.append((len(lines), spec.width / 2 + roadmesh.TUNNEL_SHOULDER + TWIN_GAP, xy,
                          roads._tunnel_road(fid), True, z_arr if len(z_arr) == len(xy) else None, False))
    return lines


def _crossing(xy, p, t):
    """Does the line xy cross the tube's axis t (unit) at more than 45 degrees where it passes nearest p?"""
    a, b = xy[:-1], xy[1:]
    d = b - a
    tt = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
    j = int(np.argmin(dnp.hypot(*(a + tt[:, None] * d - p).T)))
    u = d[j] / max(float(dnp.hypot(*d[j])), 1e-9)
    return abs(float(u[0] * t[0] + u[1] * t[1])) < 0.7071


def _through(lines, p, reach, own_roads=None):
    """The indices of the lines passing within reach of p: the mouth's own carriageways (not separate parallel or
    staggered tunnel bores / open approaches / bridges when own_roads is given): not kept off."""
    own = set()
    for row in lines:
        k, _hw, xy = row[0], row[1], row[2]
        if own_roads is not None and len(row) >= 4 and row[3] is not None and row[3] not in own_roads:
            continue
        a, b = xy[:-1], xy[1:]
        d = b - a
        t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
        if float(dnp.hypot(*(a + t[:, None] * d - p).T).min()) < reach:
            own.add(k)
    return own


def _line_z_near(xy, z_arr, p, max_d=30.0):
    """(z_min, z_max) of vertices on polyline xy within max_d of p, or None if none / no z_arr."""
    if z_arr is None or len(z_arr) != len(xy):
        return None
    d = dnp.hypot(*(xy - p).T)
    hit = d <= max_d
    if not hit.any():
        return None
    return float(z_arr[hit].min()), float(z_arr[hit].max())


def _same_level_line(row, p, zf, th):
    """True when line `row` sits near mouth elevation (not a high overhead crossing or distant bridge span)."""
    is_br = len(row) >= 7 and bool(row[6])
    if is_br:
        xy = row[2]
        d_end = min(float(dnp.hypot(*(xy[0] - p))), float(dnp.hypot(*(xy[-1] - p))))
        if d_end > 30.0:
            return False
    z_arr = row[5] if len(row) >= 6 else None
    zr = _line_z_near(row[2], z_arr, p)
    if zr is None:
        return True
    return zr[0] <= zf + th - 0.3 and zr[1] >= zf - th


def _hood_clear(oth_surf, oth_tun, p, ul, out, hl, hr, reach_s=4.0, oth_self=None):
    """True if projecting the portal hood forward along out does not collide with another lane or converging bore."""
    xs = (-hr, -0.5 * hr, 0.0, 0.5 * hl, hl)
    for s_fwd in (1.0, 2.0, min(3.5, reach_s)):
        base = p + out * s_fwd
        for x in xs:
            q = base + ul * x
            if not oth_surf.clear(q, None, ROAD_GAP) or not oth_tun.clear(q, None, 0.25):
                return False
            if oth_self is not None and not oth_self.clear(q, None, 0.25):
                return False
    return True


def _bore_self_lines(xy, s_bore, at_end, hw_keep, min_arc):
    """Segments of bore `xy` separated from mouth `at_end` by >= min_arc along the bore (U-turn / S-curve keep-off)."""
    if len(xy) < 3 or len(s_bore) != len(xy):
        return []
    tot = float(s_bore[-1])
    if tot < min_arc + 1.0:
        return []
    segs = []
    for j in range(len(xy) - 1):
        d_arc = float(s_bore[j]) if at_end == 0 else (tot - float(s_bore[j + 1]))
        if d_arc >= min_arc:
            segs.append((len(segs), hw_keep, np.asarray(xy[j:j + 2], np.float64)))
    return segs


def _curve_dev_max(xy, s_bore, end_idx, p_e, out_e, max_s):
    """Max XY offset between linear portal tangent `p_e - out_e * s` and curved bore axis within `max_s` of mouth."""
    tot = float(s_bore[-1]) if len(s_bore) else 0.0
    lim = min(tot, float(max_s))
    if lim <= 1e-6 or len(xy) < 3:
        return 0.0
    sq = np.linspace(0.0, lim, 7)
    s_pos = sq if end_idx == 0 else (tot - sq)
    px = dnp.interp(s_pos, s_bore, xy[:, 0])
    py = dnp.interp(s_pos, s_bore, xy[:, 1])
    lx = float(p_e[0]) - float(out_e[0]) * sq
    ly = float(p_e[1]) - float(out_e[1]) * sq
    return float(dnp.hypot(px - lx, py - ly).max())


def _trim_curved_bore_tris(pm, tm, uvm, cm, bxy, bz, clr_hw, th):
    """Drop exterior portal/cover triangles that slice into a curved bore's interior clearance prism."""
    pm_arr = np.asarray(pm, np.float64)
    tm_arr = np.asarray(tm, np.int64)
    uvm_arr = np.asarray(uvm, np.float64)
    cm_arr = np.asarray(cm, np.int64)
    if not len(pm_arr) or not len(tm_arr) or len(bxy) < 2:
        return pm_arr, tm_arr, uvm_arr, cm_arr
    seg = np.diff(bxy, axis=0)
    slen = np.maximum(dnp.hypot(seg[:, 0], seg[:, 1]), 1e-9)
    slen2 = slen * slen
    s_nodes = np.r_[0.0, np.cumsum(slen)]
    tot_l = float(s_nodes[-1])
    if tot_l <= 0.9:
        return pm_arr, tm_arr, uvm_arr, cm_arr
    wall_h = 0.676 * float(th)
    z_ceil = max(2.2, min(wall_h - 0.12, float(th) - 0.85))
    tv = pm_arr[tm_arr]
    keep = np.ones(len(tm_arr), dtype=bool)
    for ti in range(len(tm_arr)):
        tri = tv[ti]
        probes = (
            (tri[0] + tri[1] + tri[2]) / 3.0,
            tri[0],
            tri[1],
            tri[2],
            0.5 * (tri[0] + tri[1]),
            0.5 * (tri[1] + tri[2]),
            0.5 * (tri[2] + tri[0]),
        )
        for pr in probes:
            rel = pr[:2] - bxy[:-1]
            t = np.clip((rel[:, 0] * seg[:, 0] + rel[:, 1] * seg[:, 1]) / slen2, 0.0, 1.0)
            proj = bxy[:-1] + t[:, None] * seg
            dd = dnp.hypot(pr[0] - proj[:, 0], pr[1] - proj[:, 1])
            kk = int(np.argmin(dd))
            best_d = float(dd[kk])
            if best_d >= clr_hw:
                continue
            best_s = float(s_nodes[kk]) + float(t[kk]) * float(slen[kk])
            if best_s < 0.40 or best_s > tot_l - 0.40:
                continue
            best_zf = float(bz[kk]) + float(t[kk]) * float(bz[kk + 1] - bz[kk])
            h_rel = float(pr[2]) - best_zf
            if 0.25 <= h_rel <= z_ceil:
                keep[ti] = False
                break
    if not keep.all():
        tm_arr = tm_arr[keep]
        cm_arr = cm_arr[keep]
    return pm_arr, tm_arr, uvm_arr, cm_arr


def _cover_ground(xy, z, left, hw, th, g_rows, oth_surf, oth_tun=None, wlr=None):
    """Ground over tube's rows, suppressing cover emission on bare rows colliding with a surface lane or twin bore."""
    k = len(xy)
    row_g = np.minimum(np.minimum(g_rows[:k], g_rows[k:2 * k]), g_rows[2 * k:3 * k])
    if oth_surf is None and oth_tun is None and wlr is None:
        return [round(float(v), 2) for v in row_g]
    out_g = []
    for ri in range(k):
        val = float(row_g[ri])
        if val - float(z[ri]) < th + COVER_NEED:
            suppress = False
            if wlr is not None and ri < len(wlr):
                if float(wlr[ri][0]) < hw - 0.05 or float(wlr[ri][1]) < hw - 0.05:
                    suppress = True
            if not suppress:
                for sg in (1.0, -1.0):
                    for off in (hw, hw + COVER_SIDE - 0.1):
                        q_lat = xy[ri] + left[ri] * (sg * off)
                        if oth_surf is not None and not oth_surf.clear(q_lat, None, ROAD_GAP):
                            suppress = True
                            break
                        if oth_tun is not None and not oth_tun.clear(q_lat, None, 0.0):
                            suppress = True
                            break
                    if suppress:
                        break
            if suppress:
                val = float(z[ri]) + th + COVER_NEED + 1.0
        out_g.append(round(val, 2))
    return out_g


SURF_WALK_CLASSES = {"footway", "pedestrian", "cycleway", "path", "steps"}


def _surface_walk_lines(roads, cells, frame):
    """[(idx, half_w, xy)] of mapped surface walkways in cells for overhead vault-clearance checks."""
    import mapgeom
    out = []
    base_idx = 1000000
    for feats in cells:
        if feats is None or len(feats) == 0:
            continue
        cls = feats.attrs.get("class")
        if cls is None:
            continue
        sub = feats.attrs.get("subtype")
        w_col = feats.attrs.get("width")
        rs = roads.road_specs(feats)
        for i in range(len(feats)):
            cname = str(cls[i])
            if cname not in SURF_WALK_CLASSES:
                continue
            if sub is not None and str(sub[i]) != "road":
                continue
            if rs[i] is not None:
                hw = max(0.9, 0.5 * float(rs[i].width))
            elif w_col is not None and w_col[i] is not None and float(w_col[i]) > 0.4:
                hw = max(0.9, 0.5 * float(w_col[i]))
            else:
                hw = 1.25
            for ring in roads.ground_parts(feats, i):
                e, n = mapgeom.enu_xy(feats, frame, ring)
                xy = np.c_[e, n]
                if len(xy) >= 2:
                    out.append((base_idx + len(out), hw, xy))
    return out


def _slice_tube_chunk(c, a, b, p0_flag, p1_flag, th_new=None, extra_twins=()):
    """Clone tunnel chunk `c` over vertex slice `[a:b]` with updated portal flags and optional height/twins."""
    sub = dict(c)
    pts = np.asarray(c["n"], np.float64)[a:b]
    sub["n"] = pts.tolist()
    if c.get("wall_lr") is not None and len(c["wall_lr"]) == len(c["n"]):
        sub["wall_lr"] = [list(r) for r in c["wall_lr"][a:b]]
    if c.get("ws") is not None and len(c["ws"]) == len(c["n"]):
        sub["ws"] = list(c["ws"][a:b])
    sub["portal"] = [bool(p0_flag), bool(p1_flag)]
    if c.get("portal_up") is not None:
        pu = c["portal_up"]
        sub["portal_up"] = [pu[0] if a == 0 else None, pu[1] if b == len(c["n"]) else None]
    if c.get("cap_m") is not None:
        cm = c["cap_m"]
        sub["cap_m"] = [cm[0] if a == 0 else None, cm[1] if b == len(c["n"]) else None]
    if th_new is not None:
        sub["tunnel_h"] = round(float(th_new), 3)
    if extra_twins:
        merged = sorted(set(c.get("twin_roads") or ()) | set(extra_twins))
        if merged:
            sub["twin_roads"] = merged
    return sub


def _retract_orphan_twin_walls(roads, tunnels, cells, fit_box, chunks, parts, others, walk_lines, shoulder,
                               check_open_z=False):
    """Retract expanded twin wall_lr wings only where all underground lanes have ended and a surface road crosses."""
    sub_polys = []
    for _pfid, _psp, pxy, pz, _plon in (parts or ()):
        arr = np.asarray(pxy, np.float64)[:, :2]
        zar = np.asarray(pz, np.float64).reshape(-1) if pz is not None else None
        if len(arr) >= 2:
            prid = roads._tunnel_road(_pfid) if _pfid is not None else None
            sub_polys.append((arr, zar if (zar is not None and len(zar) == len(arr)) else None, False, prid))
    if tunnels is not None and fit_box is not None and getattr(tunnels, "open_parts", None) is not None:
        for _ofid, _osp, oxy, oz, _olon in tunnels.open_parts(cells, fit_box):
            arr = np.asarray(oxy, np.float64)[:, :2]
            zar = np.asarray(oz, np.float64).reshape(-1) if oz is not None else None
            if len(arr) >= 2:
                orid = roads._tunnel_road(_ofid) if _ofid is not None else None
                sub_polys.append((arr, zar if (zar is not None and len(zar) == len(arr)) else None, True, orid))
    dedicated_th = {}
    for ch in chunks:
        if ch.get("tunnel") and not ch.get("no_tube") and ch.get("fid") is not None:
            crid = roads._tunnel_road(ch.get("fid"))
            cth = float(ch.get("tunnel_h") or 6.8)
            if crid is not None and (crid not in dedicated_th or cth < dedicated_th[crid]):
                dedicated_th[crid] = cth
        if ch.get("tunnel") and ch.get("deck") and "n" in ch and len(ch["n"]) >= 2:
            pts_c = np.asarray(ch["n"], np.float64)
            zar_c = pts_c[:, 2] if pts_c.ndim == 2 and pts_c.shape[1] >= 3 else None
            crid_d = roads._tunnel_road(ch.get("fid")) if ch.get("fid") is not None else None
            sub_polys.append((pts_c[:, :2], zar_c, False, crid_d))
    g_fn_ret = getattr(tunnels, "_ground", None) if tunnels is not None else None
    if not sub_polys:
        return
    surf_all = [ln[:3] for ln in (others or ()) if not (len(ln) >= 5 and ln[4]) and not (len(ln) >= 7 and ln[6])]
    surf_all.extend(walk_lines or ())
    extra_idx = 2000000
    for ch in chunks:
        if ch.get("tunnel") or ch.get("tube_only") or ch.get("apron"):
            continue
        mat_l = str(ch.get("m") or "").lower()
        if any(tok in mat_l for tok in ("line", "marking", "arrow", "soil", "grass", "dirt", "gutter", "m_road_edge")):
            continue
        w_s = float(ch.get("w") or 0.0)
        n_s = ch.get("n")
        if w_s >= 1.5 and n_s is not None and len(n_s) >= 2:
            arr_s = np.asarray(n_s, np.float64)[:, :2]
            surf_all.append((extra_idx, 0.5 * w_s, arr_s))
            extra_idx += 1
    oth_surf_any = fast.Others(surf_all) if surf_all else None
    for c in chunks:
        if not (c.get("tunnel") and not c.get("no_tube") and c.get("twin_roads") and c.get("wall_lr")):
            continue
        n = np.asarray(c["n"], np.float64)
        wlr = np.asarray(c["wall_lr"], np.float64).copy()
        if len(n) < 2 or len(wlr) != len(n):
            continue
        hw = 0.5 * float(c["w"]) + float(shoulder)
        if not ((wlr[:, 0] > hw + 0.8).any() or (wlr[:, 1] > hw + 0.8).any()):
            continue
        xy = n[:, :2]
        z_c = n[:, 2] if n.ndim == 2 and n.shape[1] >= 3 else None
        th_c = float(c.get("tunnel_h") or 6.8)
        seg_d = dnp.hypot(*np.diff(xy, axis=0).T)
        s_c = np.r_[0.0, np.cumsum(seg_d)]
        d = np.gradient(xy, axis=0)
        d /= np.maximum(dnp.hypot(*d.T), 1e-9)[:, None]
        u = np.c_[-d[:, 1], d[:, 0]]
        own_xy = xy
        own_rid_c = roads._tunnel_road(c.get("fid")) if c.get("fid") is not None else None
        changed = False
        for col, sgn in ((0, 1.0), (1, -1.0)):
            if not (wlr[:, col] > hw + 0.8).any():
                continue
            active = np.zeros(len(xy), dtype=bool)
            for ri in range(len(xy)):
                if wlr[ri, col] <= hw + 0.8:
                    continue
                p_ri = xy[ri]
                u_ri = u[ri]
                lim_d = float(wlr[ri, col]) + 2.5
                for sxy, sz, is_open, srid in sub_polys:
                    if len(sxy) == len(own_xy) and float(dnp.hypot(*(sxy[0] - own_xy[0]))) < 0.2 and float(dnp.hypot(*(sxy[-1] - own_xy[-1]))) < 0.2:
                        continue
                    a, ab = sxy[:-1], np.diff(sxy, axis=0)
                    l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
                    t_raw = ((p_ri - a) * ab).sum(axis=1) / l2
                    tc = np.clip(t_raw, 0.0, 1.0)
                    proj = a + tc[:, None] * ab
                    dd = dnp.hypot(p_ri[0] - proj[:, 0], p_ri[1] - proj[:, 1])
                    kk = int(np.argmin(dd))
                    if float(dd[kk]) > lim_d:
                        continue
                    lat_s = ((float(proj[kk, 0]) - float(p_ri[0])) * float(u_ri[0])
                             + (float(proj[kk, 1]) - float(p_ri[1])) * float(u_ri[1])) * sgn
                    if lat_s < 1.5:
                        continue
                    if kk == 0 and float(t_raw[0]) < 0.0:
                        slen0 = max(float(np.sqrt(l2[0])), 1e-9)
                        if -float(t_raw[0]) * slen0 > 1.5:
                            continue
                    if kk == len(ab) - 1 and float(t_raw[-1]) > 1.0:
                        slen1 = max(float(np.sqrt(l2[-1])), 1e-9)
                        if (float(t_raw[-1]) - 1.0) * slen1 > 1.5:
                            continue
                    if check_open_z and sz is not None and z_c is not None:
                        z_sub = float(sz[kk] + float(tc[kk]) * (sz[kk + 1] - sz[kk]))
                        if is_open:
                            if z_sub > float(z_c[ri]) + 0.65 or (z_sub + 3.55 > float(z_c[ri]) + th_c):
                                continue
                        elif (
                            g_fn_ret is not None and srid is not None and srid != own_rid_c
                            and srid in dedicated_th and dedicated_th[srid] < th_c - 0.5
                            and z_sub < float(z_c[ri]) - 0.8
                        ):
                            try:
                                g_w = np.asarray(g_fn_ret(proj[kk:kk + 1]), np.float64)
                                if np.isfinite(g_w).all() and float(g_w[0]) < float(z_c[ri]) + th_c - 0.15:
                                    continue
                            except Exception:
                                pass
                    active[ri] = True
                    break
            if (~active).any():
                # Only retract when a surface road or walkway runs over the orphan wing (or no cell context in partial runs)
                if not active.any():
                    if not check_open_z or oth_surf_any is None:
                        continue
                    wing_hit = False
                    for ri in np.flatnonzero(wlr[:, col] > hw + 0.8):
                        for frac_w in (0.5, 0.85):
                            q_w = xy[ri] + u[ri] * (sgn * (hw + frac_w * (float(wlr[ri, col]) - hw)))
                            if not oth_surf_any.clear(q_w, None, 3.0):
                                wing_hit = True
                                break
                        if wing_hit:
                            break
                    if not wing_hit:
                        continue
                    for ri in range(len(xy)):
                        if wlr[ri, col] > hw + 1e-3:
                            wlr[ri, col] = hw
                            changed = True
                else:
                    if oth_surf_any is not None and cells:
                        wing_hit = False
                        for ri in np.flatnonzero(~active):
                            q_w = xy[ri] + u[ri] * (sgn * 0.5 * (hw + float(wlr[ri, col])))
                            if not oth_surf_any.clear(q_w, None, 3.0):
                                wing_hit = True
                                break
                        if not wing_hit:
                            continue
                    act_s = s_c[active]
                    act_w = wlr[active, col]
                    for ri in np.flatnonzero(~active):
                        ds_min = float(np.min(np.abs(act_s - float(s_c[ri]))))
                        j_near = int(np.argmin(np.abs(act_s - float(s_c[ri]))))
                        w_cap = max(hw, float(act_w[j_near]) - 1.5 * max(0.0, ds_min - 0.5))
                        if w_cap < wlr[ri, col] - 1e-3:
                            wlr[ri, col] = w_cap
                            changed = True
        if changed:
            c["wall_lr"] = [[round(float(a), 3), round(float(b), 3)] for a, b in wlr]


def _decouple_overtall_stacked_caverns(roads, chunks, parts, default_th, shoulder):
    """Decouple overtall (> default_th + 2.2 m) twin caverns that swallowed a distinct upper stacked bore (dz >= 3.4 m)."""
    walk_cls = getattr(roads, "WALK_TUNNEL_CLASSES", ())
    floors = []
    for ch in chunks:
        if ch.get("tunnel") and ch.get("deck") and not ch.get("surface_ref") and len(ch.get("n") or ()) >= 2:
            if ch.get("cls") in walk_cls:
                continue
            pts = np.asarray(ch["n"], np.float64)
            if pts.ndim == 2 and pts.shape[1] >= 3:
                arr, zar = pts[:, :2], pts[:, 2]
                hp = 0.5 * float(ch.get("w") or 0.0)
                rid = roads._tunnel_road(ch.get("fid")) if ch.get("fid") is not None else None
                floors.append((rid, hp, arr, zar, arr.min(axis=0), arr.max(axis=0)))
    for pfid, psp, pxy, pz, _plon in (parts or ()):
        if getattr(psp, "cls", None) in walk_cls:
            continue
        arr = np.asarray(pxy, np.float64)[:, :2]
        zar = np.asarray(pz, np.float64).reshape(-1)
        if len(arr) >= 2 and len(zar) == len(arr):
            hp = 0.5 * float(getattr(psp, "width", 0.0) or 0.0)
            floors.append((roads._tunnel_road(pfid), hp, arr, zar, arr.min(axis=0), arr.max(axis=0)))
    if not floors:
        return
    for c in chunks:
        if not (c.get("tunnel") and not c.get("no_tube") and len(c.get("n") or ()) >= 2):
            continue
        th = float(c.get("tunnel_h") or default_th)
        if th <= float(default_th) + 2.2:
            continue
        n = np.asarray(c["n"], np.float64)
        xy, z = n[:, :2], n[:, 2]
        hw = 0.5 * float(c["w"]) + float(shoulder)
        wlr = np.asarray(c["wall_lr"], np.float64).copy() if (c.get("wall_lr") and len(c["wall_lr"]) == len(xy)) else None
        if wlr is None or not ((wlr[:, 0] > hw + 0.5).any() or (wlr[:, 1] > hw + 0.5).any()):
            continue
        own_rid = roads._tunnel_road(c.get("fid")) if c.get("fid") is not None else None
        max_lat = max(float(np.max(wlr)) if wlr is not None else hw, hw) + 2.0
        c_lo, c_hi = xy.min(axis=0) - max_lat, xy.max(axis=0) + max_lat
        d = np.gradient(xy, axis=0)
        d /= np.maximum(dnp.hypot(*d.T), 1e-9)[:, None]
        u = np.c_[-d[:, 1], d[:, 0]]
        has_upper = False
        min_up_dz = np.inf
        same_lvl_l = np.zeros(len(xy), dtype=bool)
        same_lvl_r = np.zeros(len(xy), dtype=bool)
        for rid_f, hp_f, fxy, fz, flo, fhi in floors:
            if rid_f is not None and rid_f == own_rid:
                continue
            if (fhi < c_lo).any() or (flo > c_hi).any():
                continue
            fa, fab = fxy[:-1], np.diff(fxy, axis=0)
            fl2 = np.maximum((fab * fab).sum(axis=1), 1e-12)
            for ri in range(len(xy)):
                tc = np.clip(((xy[ri] - fa) * fab).sum(axis=1) / fl2, 0.0, 1.0)
                proj = fa + tc[:, None] * fab
                dd = dnp.hypot(xy[ri, 0] - proj[:, 0], xy[ri, 1] - proj[:, 1])
                kk = int(np.argmin(dd))
                d_min = float(dd[kk])
                lim_l = float(wlr[ri, 0]) if wlr is not None else hw
                lim_r = float(wlr[ri, 1]) if wlr is not None else hw
                if d_min > max(lim_l, lim_r) + hp_f + 1.0:
                    continue
                zf = float(fz[kk] + float(tc[kk]) * (fz[kk + 1] - fz[kk]))
                dz = zf - float(z[ri])
                lat = ((float(proj[kk, 0]) - float(xy[ri, 0])) * float(u[ri, 0])
                       + (float(proj[kk, 1]) - float(xy[ri, 1])) * float(u[ri, 1]))
                if abs(dz) <= 2.2:
                    if lat > 1.5 and lat <= lim_l + hp_f + 1.0:
                        same_lvl_l[ri] = True
                    elif lat < -1.5 and -lat <= lim_r + hp_f + 1.0:
                        same_lvl_r[ri] = True
                elif dz >= 3.4:
                    if -(lim_r + hp_f + 1.0) <= lat <= (lim_l + hp_f + 1.0):
                        has_upper = True
                        if d_min <= hw + hp_f - 0.5 and dz < min_up_dz:
                            min_up_dz = dz
        if not has_upper:
            continue
        # Never decouple if an upper bore overlaps c's own retracted footprint with < 5.0 m vertical separation.
        if np.isfinite(min_up_dz) and min_up_dz < 5.0:
            continue
        if wlr is not None:
            for ri in range(len(xy)):
                if not same_lvl_l[ri] and wlr[ri, 0] > hw:
                    wlr[ri, 0] = hw
                if not same_lvl_r[ri] and wlr[ri, 1] > hw:
                    wlr[ri, 1] = hw
            c["wall_lr"] = [[round(float(a), 3), round(float(b), 3)] for a, b in wlr]
        if np.isfinite(min_up_dz) and min_up_dz < float(default_th) + 0.45:
            new_th = max(4.55, min(float(default_th), float(min_up_dz) - 0.35))
        else:
            new_th = float(default_th)
        c["tunnel_h"] = round(new_th, 3)
        if new_th < float(default_th) - 0.05:
            c["concrete"] = True


def _clamp_border_sibling_walls(roads, chunks, parts, shoulder, default_th=4.5):
    """Clamp seam-trimmed wall_lr and add hidden lane refs for border-straddling sibling parts."""
    if not parts:
        return
    walk_cls = getattr(roads, "WALK_TUNNEL_CLASSES", ())
    sib_list = []
    for pfid, psp, pxy, pz, _plon in parts:
        if getattr(psp, "cls", None) in walk_cls:
            continue
        arr = np.asarray(pxy, np.float64)[:, :2]
        zar = np.asarray(pz, np.float64).reshape(-1)
        if len(arr) >= 2 and len(zar) == len(arr):
            hp = 0.5 * float(psp.width)
            sib_list.append((pfid, roads._tunnel_road(pfid), hp, arr, zar, arr.min(axis=0), arr.max(axis=0)))
    if not sib_list:
        return
    matched_sibs = {}
    for c in chunks:
        if not (c.get("tunnel") and c.get("tube_only") and c.get("wall_lr")):
            continue
        n = np.asarray(c["n"], np.float64)
        wlr = np.asarray(c["wall_lr"], np.float64).copy()
        if len(n) < 2 or len(wlr) != len(n):
            continue
        xy, z = n[:, :2], n[:, 2]
        half_c = 0.5 * float(c["w"])
        hw_c = half_c + float(shoulder)
        th_c = float(c.get("tunnel_h") or default_th)
        own_rid = roads._tunnel_road(c.get("fid")) if c.get("fid") is not None else None
        twins = set(c.get("twin_roads") or ())
        c_lo, c_hi = xy.min(axis=0), xy.max(axis=0)
        d = np.gradient(xy, axis=0)
        d /= np.maximum(dnp.hypot(*d.T), 1e-9)[:, None]
        u = np.c_[-d[:, 1], d[:, 0]]
        changed = False
        for pfid, prid, hp, pxy, pz, p_lo, p_hi in sib_list:
            if prid == own_rid or prid in twins:
                continue
            reach = hw_c + hp + 0.6
            if (c_lo > p_hi + reach).any() or (c_hi < p_lo - reach).any():
                continue
            a, ab = pxy[:-1], np.diff(pxy, axis=0)
            l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
            slen = np.sqrt(l2)
            tp = ab / np.maximum(slen, 1e-9)[:, None]
            sib_hit = False
            for ri in range(len(xy)):
                p_ri = xy[ri]
                tc = np.clip(((p_ri - a) * ab).sum(axis=1), None, None) / l2
                tc = np.clip(tc, 0.0, 1.0)
                proj = a + tc[:, None] * ab
                dd = dnp.hypot(p_ri[0] - proj[:, 0], p_ri[1] - proj[:, 1])
                kk = int(np.argmin(dd))
                d_min = float(dd[kk])
                if d_min >= reach:
                    continue
                align = abs(float(d[ri, 0] * tp[kk, 0] + d[ri, 1] * tp[kk, 1]))
                if align < 0.75:
                    continue
                z_p = float(pz[kk] + float(tc[kk]) * (pz[kk + 1] - pz[kk]))
                if abs(float(z[ri]) - z_p) > 2.0:
                    continue
                sib_hit = True
                if d_min - hp < half_c - 0.30:
                    continue
                lim = max(half_c - 0.13, d_min - hp - 0.16)
                lat = ((float(proj[kk, 0]) - float(p_ri[0])) * float(u[ri, 0])
                       + (float(proj[kk, 1]) - float(p_ri[1])) * float(u[ri, 1]))
                if lat > 0.0 and lim < wlr[ri, 0] - 1e-3:
                    wlr[ri, 0] = lim
                    changed = True
                elif lat < 0.0 and lim < wlr[ri, 1] - 1e-3:
                    wlr[ri, 1] = lim
                    changed = True
            if sib_hit and c.get("seam_trim"):
                prev = matched_sibs.get(pfid)
                if prev is None:
                    matched_sibs[pfid] = (hp, pxy, pz, c_lo.copy(), c_hi.copy(), th_c)
                else:
                    matched_sibs[pfid] = (
                        hp, pxy, pz,
                        np.minimum(prev[3], c_lo),
                        np.maximum(prev[4], c_hi),
                        max(prev[5], th_c),
                    )
        if changed:
            c["wall_lr"] = [[round(float(a), 3), round(float(b), 3)] for a, b in wlr]
    for pfid, (hp, pxy, pz, r_lo, r_hi, th_ref) in matched_sibs.items():
        in_b = ((pxy[:, 0] >= r_lo[0] - 20.0) & (pxy[:, 0] <= r_hi[0] + 20.0)
                & (pxy[:, 1] >= r_lo[1] - 20.0) & (pxy[:, 1] <= r_hi[1] + 20.0))
        idx_b = np.flatnonzero(in_b)
        if len(idx_b):
            k0 = max(0, int(idx_b[0]) - 1)
            k1 = min(len(pxy) - 1, int(idx_b[-1]) + 1)
        else:
            k0, k1 = 0, len(pxy) - 1
        if k1 - k0 >= 1:
            chunks.append({
                "m": "bne_bridge_asphalt",
                "w": round(2.0 * hp, 3),
                "tl": 10.0,
                "p": 0,
                "fixed": True,
                "deck": False,
                "tunnel": True,
                "no_tube": True,
                "rs_hide": True,
                "surface_ref": True,
                "fid": pfid,
                "tunnel_h": round(th_ref, 3),
                "n": [[round(float(pxy[k, 0]), 3), round(float(pxy[k, 1]), 3), round(float(pz[k]), 3)]
                      for k in range(k0, k1 + 1)],
            })


def _ensure_border_twinned_tubes(roads, chunks, parts, shoulder, default_th=6.8):
    """Synthesize seam-trimmed tube_only chunks for twinned no_tube carriageway stretches whose shared twin midline
    fell outside the tile clip box or above a decoupled stacked cavern."""
    walk_cls = getattr(roads, "WALK_TUNNEL_CLASSES", ())
    own_tube_fids = {
        tc.get("fid") for tc in chunks
        if tc.get("tunnel") and tc.get("tube_only") and tc.get("fid") is not None
    }
    floors = []
    for c in chunks:
        if not (c.get("tunnel") and c.get("deck") and c.get("no_tube") and not c.get("surface_ref")):
            continue
        if len(c.get("n") or ()) < 2:
            continue
        w_fc = float(c.get("w") or 0.0)
        if w_fc >= 4.0 and c.get("cls") not in walk_cls:
            floors.append(c)
        elif w_fc >= 2.5 and c.get("fid") in own_tube_fids:
            floors.append(c)
        elif w_fc >= 1.2:
            fxy_chk = np.asarray(c["n"], np.float64)[:, :2]
            if float(dnp.hypot(*np.diff(fxy_chk, axis=0).T).sum()) >= 20.0:
                floors.append(c)
    if not floors:
        return
    tubes = []
    for tc in chunks:
        if not (tc.get("tunnel") and not tc.get("no_tube") and len(tc.get("n") or ()) >= 2):
            continue
        tn = np.asarray(tc["n"], np.float64)
        txy, tz = tn[:, :2], tn[:, 2]
        hw_t = 0.5 * float(tc["w"]) + float(shoulder)
        if tc.get("wall_lr") and len(tc["wall_lr"]) == len(txy):
            wlr_t = np.asarray(tc["wall_lr"], np.float64)
            reach_t = max(float(np.max(wlr_t)), hw_t) + 0.75
        else:
            wlr_t = None
            reach_t = hw_t + 0.75
        ta, tab = txy[:-1], np.diff(txy, axis=0)
        tl2 = np.maximum((tab * tab).sum(axis=1), 1e-12)
        tslen = np.sqrt(tl2)
        ut = np.c_[-tab[:, 1], tab[:, 0]] / np.maximum(tslen, 1e-9)[:, None]
        th_t = float(tc.get("tunnel_h") or default_th)
        tubes.append((tc.get("fid"), ta, tab, tl2, tslen, tz, th_t, reach_t, wlr_t, ut, hw_t, txy.min(axis=0) - reach_t, txy.max(axis=0) + reach_t))

    sib_parts = []
    for pfid, psp, pxy, pz, _plon in (parts or ()):
        if getattr(psp, "cls", None) in walk_cls:
            continue
        arr = np.asarray(pxy, np.float64)[:, :2]
        zar = np.asarray(pz, np.float64).reshape(-1)
        if len(arr) >= 2 and len(zar) == len(arr):
            sib_parts.append((pfid, roads._tunnel_road(pfid), 0.5 * float(psp.width), arr, zar))

    added = []
    for fc in floors:
        fn = np.asarray(fc["n"], np.float64)
        fxy, fz = fn[:, :2], fn[:, 2]
        th_f = float(fc.get("tunnel_h") or default_th)
        w_fc_cur = float(fc.get("w") or 0.0)
        fc_fid = fc.get("fid")
        has_own_tube = fc_fid in own_tube_fids
        strict_local_wlr = w_fc_cur < 4.0
        if has_own_tube and w_fc_cur < 4.0:
            s_fc = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(fxy, axis=0).T))]
            tot_fc = float(s_fc[-1])
            n_res = int(tot_fc / 0.5) + 2
            if tot_fc > 1.5 and n_res > len(fxy):
                s_new = np.linspace(0.0, tot_fc, n_res)
                fxy = np.c_[dnp.interp(s_new, s_fc, fxy[:, 0]), dnp.interp(s_new, s_fc, fxy[:, 1])]
                fz = dnp.interp(s_new, s_fc, fz)
                fn = np.c_[fxy, fz]
        end_tol = 0.05 if (has_own_tube and w_fc_cur < 4.0) else 0.5
        covered = np.zeros(len(fxy), dtype=bool)
        for ri in range(len(fxy)):
            px, py, pz_i = float(fxy[ri, 0]), float(fxy[ri, 1]), float(fz[ri])
            for tc_fid, ta, tab, tl2, tslen, tz, th_t, reach_t, wlr_t, ut, hw_t, tlo, thi in tubes:
                if has_own_tube and w_fc_cur < 4.0 and tc_fid != fc_fid:
                    continue
                if px < tlo[0] or px > thi[0] or py < tlo[1] or py > thi[1]:
                    continue
                t_raw = ((fxy[ri] - ta) * tab).sum(axis=1) / tl2
                tc = np.clip(t_raw, 0.0, 1.0)
                proj = ta + tc[:, None] * tab
                dd = dnp.hypot(px - proj[:, 0], py - proj[:, 1])
                kk = int(np.argmin(dd))
                if kk == 0 and float(t_raw[0]) * float(tslen[0]) < -end_tol:
                    continue
                if kk == len(tab) - 1 and (float(t_raw[-1]) - 1.0) * float(tslen[-1]) > end_tol:
                    continue
                if strict_local_wlr and wlr_t is not None:
                    tcl = float(tc[kk])
                    wl_k = float(wlr_t[kk, 0] + tcl * (wlr_t[kk + 1, 0] - wlr_t[kk, 0]))
                    wr_k = float(wlr_t[kk, 1] + tcl * (wlr_t[kk + 1, 1] - wlr_t[kk, 1]))
                    lat_t = (px - float(proj[kk, 0])) * float(ut[kk, 0]) + (py - float(proj[kk, 1])) * float(ut[kk, 1])
                    in_lat = (-wr_k - 0.15) <= lat_t <= (wl_k + 0.15)
                else:
                    in_lat = float(dd[kk]) <= reach_t
                if in_lat:
                    zt_k = float(tz[kk] + float(tc[kk]) * (tz[kk + 1] - tz[kk]))
                    if has_own_tube and w_fc_cur < 4.0 and tc_fid != fc_fid and abs(zt_k - pz_i) > 0.5:
                        continue
                    z_crown = zt_k + th_t
                    if zt_k - 1.5 <= pz_i and (pz_i + 1.5 <= z_crown <= pz_i + th_f + 2.2):
                        covered[ri] = True
                        break
        cov_thresh = 0.90 if (has_own_tube and w_fc_cur < 4.0) else 0.76
        if covered.all() or float(np.mean(covered)) >= cov_thresh:
            continue
        min_sub_len = 1.5 if (has_own_tube and w_fc_cur < 4.0) else (12.0 if w_fc_cur < 4.0 else (8.0 if covered.any() else 1.5))
        half_f = 0.5 * float(fc["w"])
        hw_f = half_f + float(shoulder)
        own_rid = roads._tunnel_road(fc.get("fid")) if fc.get("fid") is not None else None
        p_orig = fc.get("portal") or (False, False)
        i = 0
        while i < len(fxy):
            if covered[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(fxy) and not covered[j + 1]:
                j += 1
            a_idx = max(0, i - 1) if i > 0 else 0
            b_idx = min(len(fxy) - 1, j + 1) if j + 1 < len(fxy) else (len(fxy) - 1)
            sub_xy = fxy[a_idx:b_idx + 1]
            sub_z = fz[a_idx:b_idx + 1]
            if len(sub_xy) >= 2 and float(dnp.hypot(*np.diff(sub_xy, axis=0).T).sum()) >= min_sub_len:
                d_sub = np.gradient(sub_xy, axis=0)
                d_sub /= np.maximum(dnp.hypot(*d_sub.T), 1e-9)[:, None]
                u_sub = np.c_[-d_sub[:, 1], d_sub[:, 0]]
                wlr = np.full((len(sub_xy), 2), hw_f, np.float64)
                trim_l, trim_r = False, False
                twins = set(fc.get("twin_roads") or ())
                for _pfid, prid, hp, pxy, pz in sib_parts:
                    if prid == own_rid:
                        continue
                    sa, sab = pxy[:-1], np.diff(pxy, axis=0)
                    sl2 = np.maximum((sab * sab).sum(axis=1), 1e-12)
                    slen = np.sqrt(sl2)
                    stp = sab / np.maximum(slen, 1e-9)[:, None]
                    reach_s = hw_f + hp + 2.5
                    for ri in range(len(sub_xy)):
                        tc = np.clip(((sub_xy[ri] - sa) * sab).sum(axis=1) / sl2, 0.0, 1.0)
                        proj = sa + tc[:, None] * sab
                        dd = dnp.hypot(sub_xy[ri, 0] - proj[:, 0], sub_xy[ri, 1] - proj[:, 1])
                        kk = int(np.argmin(dd))
                        d_min = float(dd[kk])
                        if d_min > reach_s:
                            continue
                        if abs(float(d_sub[ri, 0] * stp[kk, 0] + d_sub[ri, 1] * stp[kk, 1])) < 0.70:
                            continue
                        zp_k = float(pz[kk] + float(tc[kk]) * (pz[kk + 1] - pz[kk]))
                        if abs(zp_k - float(sub_z[ri])) > 2.0:
                            continue
                        if prid is not None:
                            twins.add(prid)
                        lim = max(half_f - 0.12, min(hw_f - 0.10, 0.5 * d_min))
                        lat = ((float(proj[kk, 0]) - float(sub_xy[ri, 0])) * float(u_sub[ri, 0])
                               + (float(proj[kk, 1]) - float(sub_xy[ri, 1])) * float(u_sub[ri, 1]))
                        if lat > 0.0 and lim < wlr[ri, 0] - 1e-3:
                            wlr[ri, 0] = lim
                            trim_l = True
                        elif lat < 0.0 and lim < wlr[ri, 1] - 1e-3:
                            wlr[ri, 1] = lim
                            trim_r = True
                syn = dict(fc)
                syn.pop("no_tube", None)
                syn["deck"] = False
                syn["tube_only"] = True
                syn["n"] = fn[a_idx:b_idx + 1].tolist()
                syn["portal"] = [bool(p_orig[0] and a_idx == 0), bool(p_orig[1] and b_idx == len(fxy) - 1)]
                syn["shell_stop"] = [bool(a_idx > 0), bool(b_idx < len(fxy) - 1)]
                if trim_l or trim_r:
                    syn["wall_lr"] = [[round(float(a), 3), round(float(b), 3)] for a, b in wlr]
                    syn["seam_trim"] = [bool(trim_l), bool(trim_r)]
                if twins:
                    syn["twin_roads"] = sorted(twins)
                syn.setdefault("tunnel_h", round(th_f, 3))
                added.append(syn)
            i = j + 1
    if added:
        chunks.extend(added)


def _trim_height_step_joint_overlaps(chunks, default_th):
    """Clip <= 2.5 m end-overlaps and set shell_stop where a lower tube meets a taller tube end-to-end."""
    tubes = [(idx, c) for idx, c in enumerate(chunks) if c.get("tunnel") and not c.get("no_tube") and len(c["n"]) >= 2]
    if len(tubes) < 2:
        return
    geom = []
    for idx, c in tubes:
        n = np.asarray(c["n"], np.float64)
        xy, z = n[:, :2], n[:, 2]
        th = float(c.get("tunnel_h") or default_th)
        a, ab = xy[:-1], np.diff(xy, axis=0)
        l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
        slen = np.sqrt(l2)
        tp = ab / np.maximum(slen, 1e-9)[:, None]
        s_cum = np.r_[0.0, np.cumsum(slen)]
        geom.append((idx, c, n, xy, z, th, a, ab, l2, slen, tp, s_cum))

    for gi, (_idx_a, c_a, n_a, xy_a, z_a, th_a, _aa, _aba, _l2a, _sla, _tpa, s_a) in enumerate(geom):
        port_a = c_a.get("portal") or (False, False)
        stop_a = list(c_a.get("shell_stop") or [False, False])
        cur_n = n_a.copy()
        cur_wlr = (
            np.asarray(c_a["wall_lr"], np.float64).copy()
            if c_a.get("wall_lr") and len(c_a["wall_lr"]) == len(cur_n) else None
        )
        changed = False
        for ei in (0, 1):
            if port_a[ei] or len(cur_n) < 2:
                continue
            at = 0 if ei == 0 else -1
            nb = 1 if ei == 0 else -2
            p_at = cur_n[at, :2]
            z_at = float(cur_n[at, 2])
            td = cur_n[at, :2] - cur_n[nb, :2]
            tl = max(float(dnp.hypot(td[0], td[1])), 1e-9)
            tx, ty = float(td[0]) / tl, float(td[1]) / tl
            for gj, (_idx_b, _c_b, _n_b, xy_b, z_b, th_b, a_b, ab_b, l2_b, sl_b, tp_b, s_b) in enumerate(geom):
                if gj == gi or th_b <= th_a + 0.35 or len(a_b) == 0:
                    continue
                tc = np.clip(((p_at - a_b) * ab_b).sum(axis=1) / l2_b, 0.0, 1.0)
                proj = a_b + tc[:, None] * ab_b
                dd = dnp.hypot(p_at[0] - proj[:, 0], p_at[1] - proj[:, 1])
                kk = int(np.argmin(dd))
                if float(dd[kk]) > 2.25:
                    continue
                tcl = float(tc[kk])
                zq = float(z_b[kk] + tcl * (z_b[kk + 1] - z_b[kk]))
                if abs(z_at - zq) > 1.5:
                    continue
                if abs(tx * float(tp_b[kk, 0]) + ty * float(tp_b[kk, 1])) < 0.72:
                    continue
                stop_a[ei] = True
                changed = True
                s_hit = float(s_b[kk] + tcl * sl_b[kk])
                tot_b = float(s_b[-1])
                pen = s_hit if s_hit <= 0.5 * tot_b else (tot_b - s_hit)
                if 0.02 < pen <= 2.5 and float(s_a[-1]) > pen + 1.5:
                    b_end_xy = xy_b[0] if s_hit <= 0.5 * tot_b else xy_b[-1]
                    seg_len_e = float(dnp.hypot(*(cur_n[at, :2] - cur_n[nb, :2])))
                    if pen < seg_len_e - 0.05:
                        frac = pen / max(seg_len_e, 1e-9)
                        cur_n[at] = cur_n[at] + frac * (cur_n[nb] - cur_n[at])
                        cur_n[at, :2] = b_end_xy
                        if cur_wlr is not None:
                            cur_wlr[at] = cur_wlr[at] + frac * (cur_wlr[nb] - cur_wlr[at])
                    elif len(cur_n) >= 3 and (float(s_a[-1]) - seg_len_e) >= max(2.5, 0.65 * float(s_a[-1])):
                        if ei == 0:
                            cur_n = cur_n[1:]
                            if cur_wlr is not None:
                                cur_wlr = cur_wlr[1:]
                        else:
                            cur_n = cur_n[:-1]
                            if cur_wlr is not None:
                                cur_wlr = cur_wlr[:-1]
                break
        if changed:
            c_a["shell_stop"] = stop_a
            c_a["n"] = cur_n.tolist()
            if cur_wlr is not None:
                c_a["wall_lr"] = [[round(float(a), 3), round(float(b), 3)] for a, b in cur_wlr]


def _align_flare_joint_heights(chunks, default_th, shoulder):
    """Split ~4 m transition tails at tube joints where a lower bore flares into a taller shared envelope."""
    tubes = [(idx, c) for idx, c in enumerate(chunks) if c.get("tunnel") and not c.get("no_tube") and len(c["n"]) >= 2]
    if len(tubes) < 2:
        return chunks
    geom = []
    for idx, c in tubes:
        n = np.asarray(c["n"], np.float64)
        xy, z = n[:, :2], n[:, 2]
        hw = 0.5 * float(c["w"]) + float(shoulder)
        th = float(c.get("tunnel_h") or default_th)
        wlr = np.asarray(c["wall_lr"], np.float64) if c.get("wall_lr") and len(c["wall_lr"]) == len(xy) else None
        a, ab = xy[:-1], np.diff(xy, axis=0)
        l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
        slen = np.sqrt(l2)
        tp = ab / np.maximum(slen, 1e-9)[:, None]
        up = np.c_[-tp[:, 1], tp[:, 0]]
        geom.append((idx, c, xy, z, hw, th, wlr, a, ab, l2, slen, tp, up))
    replacements = {}
    for gi, (idx_a, c_a, xy_a, z_a, hw_a, th_a, wlr_a, _aa, _aba, _l2a, slen_a, _tpa, _upa) in enumerate(geom):
        port_a = c_a.get("portal") or (False, False)
        s_a = np.r_[0.0, np.cumsum(slen_a)]
        tot_a = float(s_a[-1])
        hit_ends = {}
        for ei, (at, nb) in enumerate(((0, 1), (-1, -2))):
            if port_a[ei]:
                continue
            p_at = xy_a[at]
            z_at = float(z_a[at])
            td = xy_a[at] - xy_a[nb]
            tl = max(float(dnp.hypot(td[0], td[1])), 1e-9)
            tx, ty = float(td[0]) / tl, float(td[1]) / tl
            ux, uy = (-ty, tx) if ei == 1 else (ty, -tx)
            wl_at = float(wlr_a[at, 0]) if wlr_a is not None else hw_a
            wr_at = float(wlr_a[at, 1]) if wlr_a is not None else hw_a
            best_th = None
            best_twins = ()
            for gj, (_idx_b, c_b, _xy_b, z_b, hw_b, th_b, wlr_b, a_b, ab_b, l2_b, _sl_b, tp_b, up_b) in enumerate(geom):
                if gj == gi or th_b <= th_a + 0.45:
                    continue
                tc = np.clip(((p_at - a_b) * ab_b).sum(axis=1) / l2_b, 0.0, 1.0)
                proj = a_b + tc[:, None] * ab_b
                dd = dnp.hypot(p_at[0] - proj[:, 0], p_at[1] - proj[:, 1])
                kk = int(np.argmin(dd))
                d_min = float(dd[kk])
                if d_min > 2.25:
                    continue
                tcl = float(tc[kk])
                zq = float(z_b[kk] + tcl * (z_b[kk + 1] - z_b[kk]))
                if abs(z_at - zq) > 1.5:
                    continue
                align = abs(tx * float(tp_b[kk, 0]) + ty * float(tp_b[kk, 1]))
                if align < 0.72:
                    continue
                hl_j = float(wlr_b[kk, 0] + tcl * (wlr_b[kk + 1, 0] - wlr_b[kk, 0])) if wlr_b is not None else hw_b
                hr_j = float(wlr_b[kk, 1] + tcl * (wlr_b[kk + 1, 1] - wlr_b[kk, 1])) if wlr_b is not None else hw_b
                same_u = (ux * float(up_b[kk, 0]) + uy * float(up_b[kk, 1])) >= 0.0
                nb_l = hl_j if same_u else hr_j
                nb_r = hr_j if same_u else hl_j
                if nb_l > wl_at + 0.15 or nb_r > wr_at + 0.15:
                    if best_th is None or th_b > best_th:
                        best_th = th_b
                        best_twins = tuple(c_b.get("twin_roads") or ())
            if best_th is not None:
                orig_th_a = float(c_a.get("_orig_th") or th_a)
                if orig_th_a < 4.2:
                    best_th = min(best_th, orig_th_a + 2.35)
                if best_th > th_a + 0.15:
                    hit_ends[ei] = (best_th, best_twins)
        if not hit_ends:
            continue
        if (tot_a <= 5.5 and not port_a[0] and not port_a[1]) or len(xy_a) < 3:
            th_max = max(v[0] for v in hit_ends.values())
            tw_all = [r for v in hit_ends.values() for r in v[1]]
            replacements[idx_a] = [_slice_tube_chunk(c_a, 0, len(xy_a), port_a[0], port_a[1], th_max, tw_all)]
            continue
        if 1 in hit_ends and 0 not in hit_ends:
            th_hi, tw_hi = hit_ends[1]
            cand = np.flatnonzero((tot_a - s_a) >= 3.2)
            ks = int(cand[-1]) if len(cand) else (len(xy_a) - 2)
            ks = max(1, min(ks, len(xy_a) - 2))
            replacements[idx_a] = [
                _slice_tube_chunk(c_a, 0, ks + 1, port_a[0], False),
                _slice_tube_chunk(c_a, ks, len(xy_a), False, port_a[1], th_hi, tw_hi),
            ]
        elif 0 in hit_ends and 1 not in hit_ends:
            th_lo, tw_lo = hit_ends[0]
            cand = np.flatnonzero(s_a >= 3.2)
            ks = int(cand[0]) if len(cand) else 1
            ks = max(1, min(ks, len(xy_a) - 2))
            replacements[idx_a] = [
                _slice_tube_chunk(c_a, 0, ks + 1, port_a[0], False, th_lo, tw_lo),
                _slice_tube_chunk(c_a, ks, len(xy_a), False, port_a[1]),
            ]
    if not replacements:
        return chunks
    out = []
    for idx, c in enumerate(chunks):
        if idx in replacements:
            out.extend(replacements[idx])
        else:
            out.append(c)
    return out


def _line_crosses_tube(lxy, xy_s, d_s):
    """True if surface polyline `lxy` crosses or turns across tube samples `(xy_s, d_s)` at >= 20 deg."""
    if len(lxy) < 2 or len(xy_s) < 2:
        return False
    a, ab = lxy[:-1], np.diff(lxy, axis=0)
    l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
    slen = np.sqrt(l2)
    tl = ab / np.maximum(slen, 1e-9)[:, None]
    for si in range(0, len(xy_s), max(1, len(xy_s) // 16)):
        p = xy_s[si]
        tc = np.clip(((p - a) * ab).sum(axis=1) / l2, 0.0, 1.0)
        proj = a + tc[:, None] * ab
        dd = dnp.hypot(p[0] - proj[:, 0], p[1] - proj[:, 1])
        kk = int(np.argmin(dd))
        if float(dd[kk]) <= 22.0:
            dot_v = abs(float(d_s[si, 0] * tl[kk, 0] + d_s[si, 1] * tl[kk, 1]))
            if dot_v <= 0.94:
                return True
    return False


def _raise_twin_tube_headroom(roads, chunks, parts, default_th, shoulder, tunnels=None, others=None):
    """Raise low shared-tube tunnel_h when a covered higher twin floor or adjacent surface road would drop headroom < 3.2 m."""
    walk_cls = getattr(roads, "WALK_TUNNEL_CLASSES", ())
    twin_floors = []
    surf_roads = []
    g_fn = getattr(tunnels, "_ground", None) if tunnels is not None else None
    for ch in chunks:
        if ch.get("tunnel") and ch.get("deck") and not ch.get("surface_ref"):
            if ch.get("cls") in walk_cls or len(ch.get("n") or ()) < 2:
                continue
            pts = np.asarray(ch["n"], np.float64)
            if pts.ndim == 2 and pts.shape[1] >= 3:
                arr, zar = pts[:, :2], pts[:, 2]
                rid = roads._tunnel_road(ch.get("fid")) if ch.get("fid") is not None else None
                hp_t = 0.5 * float(ch.get("w") or 6.0)
                twin_floors.append((rid, hp_t, arr, zar, arr.min(axis=0), arr.max(axis=0)))
        elif not ch.get("tunnel") and not ch.get("tube_only") and not ch.get("apron") and float(ch.get("w") or 0.0) >= 2.0:
            mat_l = str(ch.get("m") or "").lower()
            if any(tok in mat_l for tok in ("line", "marking", "arrow", "soil", "grass", "dirt", "gutter", "m_road_edge")):
                continue
            pts = np.asarray(ch.get("n") or (), np.float64)
            if pts.ndim == 2 and len(pts) >= 2 and pts.shape[1] >= 3 and np.isfinite(pts[:, 2]).all():
                arr, zar = pts[:, :2], pts[:, 2]
                hw_s = 0.5 * float(ch.get("w") or 2.0)
                surf_roads.append((hw_s, arr, zar, arr.min(axis=0) - hw_s, arr.max(axis=0) + hw_s))
    for oth in (others or ()):
        if len(oth) < 7:
            continue
        _oi, hw_o, oxy, _rid_o, is_tun_o, oz, is_br_o = oth[:7]
        if is_tun_o or is_br_o or oz is None or float(hw_o) < 1.0:
            continue
        arr = np.asarray(oxy, np.float64)
        if arr.ndim != 2 or len(arr) < 2:
            continue
        arr = arr[:, :2]
        zar = np.asarray(oz, np.float64).reshape(-1)
        if len(zar) != len(arr) or not np.isfinite(zar).all():
            continue
        hw_s = float(hw_o)
        surf_roads.append((hw_s, arr, zar, arr.min(axis=0) - hw_s, arr.max(axis=0) + hw_s))
    if not twin_floors and not surf_roads and g_fn is None:
        return
    replacements = {}
    for idx_c, c in enumerate(chunks):
        if not (c.get("tunnel") and not c.get("no_tube") and c.get("wall_lr") and len(c.get("n") or ()) >= 2):
            continue
        th = float(c.get("tunnel_h") or default_th)
        is_tall_conc = bool(th >= 4.85 and c.get("concrete") and th < float(default_th) - 0.1)
        is_low_twin = bool(th < 4.2 and c.get("twin_roads") and g_fn is not None)
        if th >= 4.85 and not is_tall_conc:
            continue
        n = np.asarray(c["n"], np.float64)
        wlr = np.asarray(c["wall_lr"], np.float64)
        if len(wlr) != len(n):
            continue
        xy, z = n[:, :2], n[:, 2]
        hw = 0.5 * float(c["w"]) + float(shoulder)
        has_wide_wing = bool((wlr[:, 0] > hw + 0.6).any() or (wlr[:, 1] > hw + 0.6).any())
        if not is_tall_conc and not is_low_twin and not has_wide_wing:
            continue
        own_rid = roads._tunnel_road(c.get("fid")) if c.get("fid") is not None else None
        twins = set(c.get("twin_roads") or ())
        d = np.gradient(xy, axis=0)
        d /= np.maximum(dnp.hypot(*d.T), 1e-9)[:, None]
        u = np.c_[-d[:, 1], d[:, 0]]
        max_lat = max(float(np.max(wlr)), hw) + 1.0
        c_lo, c_hi = xy.min(axis=0) - max_lat, xy.max(axis=0) + max_lat
        max_dz = 0.0
        min_upper_h = np.inf
        upper_h_v = np.full(len(xy), np.inf, np.float64)
        dz_hi_lim = 2.4 if is_tall_conc else 1.8
        for rid_t, hp_t, txy, tz, tlo, thi in twin_floors:
            if (thi < c_lo - hp_t).any() or (tlo > c_hi + hp_t).any():
                continue
            ta, tab = txy[:-1], np.diff(txy, axis=0)
            tl2 = np.maximum((tab * tab).sum(axis=1), 1e-12)
            for ri in range(len(xy)):
                lim_l = float(wlr[ri, 0])
                lim_r = float(wlr[ri, 1])
                tc = np.clip(((xy[ri] - ta) * tab).sum(axis=1) / tl2, 0.0, 1.0)
                proj = ta + tc[:, None] * tab
                dd = dnp.hypot(xy[ri, 0] - proj[:, 0], xy[ri, 1] - proj[:, 1])
                kk = int(np.argmin(dd))
                d_val = float(dd[kk])
                if d_val > max(lim_l, lim_r) + hp_t + 0.5:
                    continue
                lat_b = ((float(proj[kk, 0]) - float(xy[ri, 0])) * float(u[ri, 0])
                         + (float(proj[kk, 1]) - float(xy[ri, 1])) * float(u[ri, 1]))
                zt = float(tz[kk] + float(tc[kk]) * (tz[kk + 1] - tz[kk]))
                dz = zt - float(z[ri])
                if has_wide_wing or is_tall_conc:
                    if d_val <= max(lim_l, lim_r) + 0.5 and -(lim_r + 0.5) <= lat_b <= (lim_l + 0.5):
                        if 0.08 < dz <= dz_hi_lim and dz > max_dz:
                            max_dz = dz
                if is_low_twin and rid_t != own_rid and rid_t not in twins and dz >= 3.15:
                    if -(lim_r + hp_t + 0.35) <= lat_b <= (lim_l + hp_t + 0.35):
                        if dz < min_upper_h:
                            min_upper_h = dz
                        if dz < upper_h_v[ri]:
                            upper_h_v[ri] = dz
        g_max_dz = 0.0
        g_min_dz = 0.0
        g_dz_v = None
        from_surf = False
        if th < 4.2 and g_fn is not None and (surf_roads or is_low_twin):
            try:
                gv_c = np.asarray(g_fn(xy), np.float64)
                if np.isfinite(gv_c).any():
                    g_dz_v = gv_c - z
                    g_max_dz = float(np.nanmax(g_dz_v))
                    g_min_dz = float(np.nanmin(g_dz_v))
            except Exception:
                g_max_dz, g_min_dz, g_dz_v = 0.0, 0.0, None
            if has_wide_wing and surf_roads and g_max_dz >= 4.25:
                dz_cap = min(1.2, g_max_dz - 3.95)
                for hw_s, sxy, sz, slo, shi in surf_roads:
                    if (shi < c_lo).any() or (slo > c_hi).any():
                        continue
                    sa, sab = sxy[:-1], np.diff(sxy, axis=0)
                    sl2 = np.maximum((sab * sab).sum(axis=1), 1e-12)
                    for ri in range(len(xy)):
                        lim_l = float(wlr[ri, 0])
                        lim_r = float(wlr[ri, 1])
                        tc = np.clip(((xy[ri] - sa) * sab).sum(axis=1) / sl2, 0.0, 1.0)
                        proj = sa + tc[:, None] * sab
                        dd = dnp.hypot(xy[ri, 0] - proj[:, 0], xy[ri, 1] - proj[:, 1])
                        kk = int(np.argmin(dd))
                        if float(dd[kk]) > max(lim_l, lim_r) + hw_s:
                            continue
                        lat_b = ((float(proj[kk, 0]) - float(xy[ri, 0])) * float(u[ri, 0])
                                 + (float(proj[kk, 1]) - float(xy[ri, 1])) * float(u[ri, 1]))
                        if -(lim_r + hw_s) <= lat_b <= (lim_l + hw_s):
                            zs = float(sz[kk] + float(tc[kk]) * (sz[kk + 1] - sz[kk]))
                            dz = zs - float(z[ri])
                            if 0.12 < dz <= dz_cap and dz > max_dz:
                                max_dz = dz
                                from_surf = True
        if max_dz > 0.08:
            target_th = max_dz + 3.65
            if th < 4.2 and g_max_dz >= 4.40:
                target_th = max(target_th, 4.25)
            cap_hi = float(default_th) if is_tall_conc else 4.85
            if g_fn is not None:
                try:
                    gv_tc = np.asarray(g_fn(xy), np.float64)
                    if np.isfinite(gv_tc).any():
                        g_dz_tc = gv_tc - z
                        if is_tall_conc:
                            g_max_tc = float(np.nanmax(g_dz_tc))
                            cap_hi = min(cap_hi, max(th, g_max_tc - 0.15))
                        else:
                            cov_tc = np.isfinite(g_dz_tc) & (g_dz_tc >= th - 0.15)
                            if cov_tc.any():
                                cap_hi = min(cap_hi, max(th, float(np.min(g_dz_tc[cov_tc])) - 0.15))
                except Exception:
                    if is_tall_conc:
                        cap_hi = th
            if th < min(cap_hi, target_th):
                c["tunnel_h"] = round(min(cap_hi, target_th), 3)
            if not from_surf and float(c.get("tunnel_h") or default_th) < float(default_th) - 0.05:
                c["concrete"] = True
        elif is_low_twin and g_min_dz >= 4.05:
            safe_cap = min(4.45, g_min_dz - 0.15)
            if np.isfinite(min_upper_h):
                safe_cap = min(safe_cap, min_upper_h - 0.18)
            if safe_cap >= max(th + 0.20, 3.88):
                c.setdefault("_orig_th", th)
                c["tunnel_h"] = round(safe_cap, 3)
                c["concrete"] = True
            elif np.isfinite(min_upper_h) and g_dz_v is not None and len(xy) >= 6:
                v_cap = np.minimum(4.45, g_dz_v - 0.15)
                v_cap = np.where(np.isfinite(upper_h_v), np.minimum(v_cap, upper_h_v - 0.12), v_cap)
                clear_m = np.isfinite(v_cap) & (v_cap >= max(th + 0.20, 3.98))
                if clear_m.any() and not clear_m.all():
                    s_v = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(xy, axis=0).T))]
                    runs = []
                    ri0 = 0
                    while ri0 < len(xy):
                        ri1 = ri0
                        while ri1 + 1 < len(xy) and bool(clear_m[ri1 + 1]) == bool(clear_m[ri0]):
                            ri1 += 1
                        runs.append((ri0, ri1, bool(clear_m[ri0])))
                        ri0 = ri1 + 1
                    if any(is_cl and (s_v[b] - s_v[a]) >= 3.0 for a, b, is_cl in runs):
                        port_c = c.get("portal") or (False, False)
                        pieces = []
                        for k_r, (a, b, is_cl) in enumerate(runs):
                            ia = a if k_r == 0 else max(0, a - 1)
                            ib = b + 1
                            if ib - ia < 2:
                                continue
                            p0_r = bool(port_c[0]) if k_r == 0 else False
                            p1_r = bool(port_c[1]) if k_r == len(runs) - 1 else False
                            if is_cl and (s_v[b] - s_v[a]) >= 3.0:
                                th_r = round(float(np.min(v_cap[a:b + 1])), 3)
                                pc = _slice_tube_chunk(c, ia, ib, p0_r, p1_r, th_r)
                                pc.setdefault("_orig_th", th)
                                pc["concrete"] = True
                                pc["_split_lifted"] = True
                            else:
                                pc = _slice_tube_chunk(c, ia, ib, p0_r, p1_r)
                            pieces.append(pc)
                        if len(pieces) >= 2:
                            replacements[idx_c] = pieces
    if replacements:
        out = []
        for idx_c, c in enumerate(chunks):
            if idx_c in replacements:
                out.extend(replacements[idx_c])
            else:
                out.append(c)
        chunks[:] = out


def _cap_chunk_th_under_surface(roads, tunnels, chunks, parts, others, walk_lines, default_th, shoulder):
    """Cap tunnel_h under crossing surface roads/walkways, overhead bridge decks, and higher stacked tunnel bores."""
    walk_cls = getattr(roads, "WALK_TUNNEL_CLASSES", ())
    all_bore_polys = []
    bridge_decks = []
    seen_bore_sigs = set()
    for pfid, psp, pxy, pz, _plon in (parts or ()):
        arr = np.asarray(pxy, np.float64)[:, :2]
        zar = np.asarray(pz, np.float64).reshape(-1)
        if len(arr) >= 2 and len(zar) == len(arr):
            hp_b = 0.5 * float(getattr(psp, "width", 7.0) or 7.0)
            is_walk_b = getattr(psp, "cls", None) in walk_cls
            sig = (round(float(arr[0, 0]), 1), round(float(arr[0, 1]), 1), round(float(arr[-1, 0]), 1), len(arr))
            seen_bore_sigs.add(sig)
            all_bore_polys.append((roads._tunnel_road(pfid), hp_b, is_walk_b, arr, zar, arr.min(axis=0), arr.max(axis=0)))
    for ch in chunks:
        if ch.get("tunnel") and ch.get("deck") and "n" in ch and len(ch["n"]) >= 2:
            pts_d = np.asarray(ch["n"], np.float64)
            arr_d, zar_d = pts_d[:, :2], pts_d[:, 2]
            sig = (round(float(arr_d[0, 0]), 1), round(float(arr_d[0, 1]), 1), round(float(arr_d[-1, 0]), 1), len(arr_d))
            if sig not in seen_bore_sigs:
                seen_bore_sigs.add(sig)
                rid_d = roads._tunnel_road(ch.get("fid")) if ch.get("fid") is not None else None
                hp_d = 0.5 * float(ch.get("w") or 7.0)
                is_walk_d = ch.get("cls") in walk_cls
                all_bore_polys.append((rid_d, hp_d, is_walk_d, arr_d, zar_d, arr_d.min(axis=0), arr_d.max(axis=0)))
        elif (not ch.get("tunnel") and ch.get("deck") and ch.get("fixed")
              and not ch.get("surface_ref") and ch.get("n") is not None and len(ch["n"]) >= 2):
            pts_b = np.asarray(ch["n"], np.float64)
            if pts_b.ndim == 2 and pts_b.shape[1] >= 3 and np.isfinite(pts_b[:, 2]).all():
                arr_b, zar_b = pts_b[:, :2], pts_b[:, 2]
                hp_b = 0.5 * float(ch.get("w") or 6.0)
                bridge_decks.append((hp_b, arr_b, zar_b, arr_b.min(axis=0), arr_b.max(axis=0)))
    replacements = {}
    for idx_c, c in enumerate(chunks):
        if not (c.get("tunnel") and not c.get("no_tube") and len(c["n"]) >= 2):
            continue
        if c.get("_split_lifted"):
            continue
        th = float(c.get("tunnel_h") or default_th)
        if th <= 3.45 or th > float(default_th) + 0.50:
            continue
        n = np.asarray(c["n"], np.float64)
        xy, z = n[:, :2], n[:, 2]
        hw = 0.5 * float(c["w"]) + float(shoulder)
        wlr = np.asarray(c["wall_lr"], np.float64) if c.get("wall_lr") and len(c["wall_lr"]) == len(xy) else None
        fid_c = c.get("fid")
        own_rid = roads._tunnel_road(fid_c) if fid_c is not None else None
        own_roads = ({own_rid} | set(c.get("twin_roads") or ())) if own_rid is not None else None
        own_all = _through(others, xy[0], hw, own_roads=own_roads) | _through(others, xy[-1], hw, own_roads=own_roads)
        max_lat = max(float(np.max(wlr)) if wlr is not None else hw, hw) + 2.0
        c_lo, c_hi = xy.min(axis=0) - max_lat, xy.max(axis=0) + max_lat
        s_c = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(xy, axis=0).T))]
        tot_len = float(s_c[-1])
        nsamp = max(2, int(np.ceil(tot_len / 2.0)) + 1)
        s_q = np.linspace(0.0, tot_len, nsamp)
        xy_s = np.c_[dnp.interp(s_q, s_c, xy[:, 0]), dnp.interp(s_q, s_c, xy[:, 1])]
        z_s = dnp.interp(s_q, s_c, z)
        wl_s = dnp.interp(s_q, s_c, wlr[:, 0]) if wlr is not None else np.full(nsamp, hw, np.float64)
        wr_s = dnp.interp(s_q, s_c, wlr[:, 1]) if wlr is not None else np.full(nsamp, hw, np.float64)
        d = np.gradient(xy_s, axis=0)
        d /= np.maximum(dnp.hypot(*d.T), 1e-9)[:, None]
        left = np.c_[-d[:, 1], d[:, 0]]
        grade_s = np.abs(np.gradient(z_s, s_q)) if tot_len > 1e-6 else np.zeros(nsamp, np.float64)
        surf_cross = []
        surf_para = []
        surf_own = []
        for ln in others:
            if (len(ln) >= 5 and ln[4]) or (len(ln) >= 7 and ln[6]):
                continue
            lxy = ln[2]
            if (lxy.max(axis=0) < c_lo).any() or (lxy.min(axis=0) > c_hi).any():
                continue
            is_cross = _line_crosses_tube(lxy, xy_s, d)
            if ln[0] in own_all:
                ln_rid = ln[3] if len(ln) >= 4 else None
                if own_roads is not None:
                    if ln_rid in own_roads:
                        if th <= 5.5 and c.get("concrete") and float(c["w"]) >= 10.0:
                            surf_own.append(ln[:3])
                        continue
                elif not is_cross:
                    continue
            if is_cross:
                surf_cross.append(ln[:3])
            else:
                surf_para.append(ln[:3])
        for wln in walk_lines:
            lxy = wln[2]
            if (lxy.max(axis=0) < c_lo).any() or (lxy.min(axis=0) > c_hi).any():
                continue
            if _line_crosses_tube(lxy, xy_s, d):
                surf_cross.append(wln)
            else:
                surf_para.append(wln)
        near_bores = [
            (rid_b, hp_b, is_walk_b, arr, zar)
            for rid_b, hp_b, is_walk_b, arr, zar, blo, bhi in all_bore_polys
            if not ((bhi < c_lo).any() or (blo > c_hi).any())
        ]
        upper_bores = [
            (hp_b, arr, zar)
            for rid_b, hp_b, is_walk_b, arr, zar in near_bores
            if not is_walk_b
            and (own_roads is None or rid_b not in own_roads)
            and float(np.max(zar)) >= float(np.min(z)) + 3.45
        ]
        near_bridges = [
            (hp_b, arr, zar)
            for hp_b, arr, zar, blo, bhi in bridge_decks
            if not ((bhi < c_lo).any() or (blo > c_hi).any())
            and float(np.max(zar)) >= float(np.min(z)) + 3.45
        ]
        if not surf_cross and not surf_para and not surf_own and not upper_bores and not near_bridges:
            continue
        oth_c = fast.Others(surf_cross) if surf_cross else None
        oth_p = fast.Others(surf_para) if surf_para else None
        oth_own = fast.Others(surf_own) if surf_own else None
        port_c = c.get("portal") or (False, False)
        q_pts = []
        q_rows = []
        q_is_para_edge = []
        q_is_own = []
        for si in range(nsamp):
            sv_i = float(s_q[si])
            near_port_i = (port_c[0] and sv_i < 10.0) or (port_c[1] and (tot_len - sv_i) < 10.0)
            hl_i = max(0.25, float(wl_s[si]))
            hr_i = max(0.25, float(wr_s[si]))
            if oth_c is not None:
                for off in (-hr_i, -0.5 * hr_i, 0.0, 0.5 * hl_i, hl_i):
                    q = xy_s[si] + left[si] * off
                    if not oth_c.clear(q, None, 0.45):
                        q_pts.append(q)
                        q_rows.append(si)
                        q_is_para_edge.append(False)
                        q_is_own.append(False)
            if oth_p is not None:
                for off in (-hr_i, -0.5 * hr_i, 0.0, 0.5 * hl_i, hl_i):
                    q = xy_s[si] + left[si] * off
                    p_pad = 0.75 if (near_port_i and off != 0.0) else 0.0
                    if not oth_p.clear(q, None, p_pad):
                        q_pts.append(q)
                        q_rows.append(si)
                        q_is_para_edge.append(bool(near_port_i and off != 0.0))
                        q_is_own.append(False)
            if oth_own is not None and near_port_i:
                for off in (-hr_i, -0.5 * hr_i, 0.5 * hl_i, hl_i):
                    q = xy_s[si] + left[si] * off
                    if not oth_own.clear(q, None, 0.75):
                        q_pts.append(q)
                        q_rows.append(si)
                        q_is_para_edge.append(True)
                        q_is_own.append(True)
        samp_gmin = np.full(nsamp, np.inf, np.float64)
        own_hit_mask = np.zeros(nsamp, dtype=bool)
        min_cap_h = 3.42 if float(c["w"]) >= 10.0 else 3.35
        if q_pts:
            try:
                pts_q = np.vstack(q_pts)
                g_q = np.asarray(tunnels._ground(pts_q), np.float64)
                if getattr(tunnels, "stage", None) is not None and getattr(tunnels, "_stage_ground", None) is not None:
                    gs_q = np.asarray(tunnels._stage_ground(pts_q), np.float64)
                    g_q = np.where(np.isfinite(gs_q), np.minimum(g_q, gs_q), g_q)
                for si, gv, is_pe, is_ow in zip(q_rows, g_q, q_is_para_edge, q_is_own):
                    if not np.isfinite(gv):
                        continue
                    h_pr_q = max(min_cap_h, min(4.02, 0.59 * th) + 0.45 * float(grade_s[si]))
                    if is_pe:
                        gv_rel = float(gv) - float(z_s[si])
                        if gv_rel < h_pr_q + 0.05 or gv_rel >= th + 0.25:
                            continue
                    elif float(gv) < float(z_s[si]) + h_pr_q + 0.05:
                        continue
                    if float(gv) < samp_gmin[si]:
                        samp_gmin[si] = float(gv)
                        if is_ow:
                            own_hit_mask[si] = True
            except Exception:
                pass
        surf_hit_mask = np.isfinite(samp_gmin)
        if near_bridges:
            for hp_b, pxy_b, pz_b in near_bridges:
                ab0, abb = pxy_b[:-1], np.diff(pxy_b, axis=0)
                l2b = np.maximum((abb * abb).sum(axis=1), 1e-12)
                for si in range(nsamp):
                    zf_i = float(z_s[si])
                    tcb = np.clip(((xy_s[si] - ab0) * abb).sum(axis=1) / l2b, 0.0, 1.0)
                    projb = ab0 + tcb[:, None] * abb
                    ddb = dnp.hypot(xy_s[si, 0] - projb[:, 0], xy_s[si, 1] - projb[:, 1])
                    kkb = int(np.argmin(ddb))
                    reach_b = max(float(wl_s[si]), float(wr_s[si])) + float(hp_b)
                    if float(ddb[kkb]) <= reach_b:
                        z_br = float(pz_b[kkb] + float(tcb[kkb]) * (pz_b[kkb + 1] - pz_b[kkb])) - 0.35
                        h_prism_b = max(3.35, min(4.02, 0.59 * th) + 0.45 * float(grade_s[si]))
                        if zf_i + max(3.50, h_prism_b + 0.05) <= z_br < zf_i + th + 0.45 and z_br < samp_gmin[si]:
                            samp_gmin[si] = z_br
                            surf_hit_mask[si] = True
        if upper_bores:
            for hp_b, pxy_u, pz_u in upper_bores:
                au, abu = pxy_u[:-1], np.diff(pxy_u, axis=0)
                l2u = np.maximum((abu * abu).sum(axis=1), 1e-12)
                for si in range(nsamp):
                    zf_i = float(z_s[si])
                    tcu = np.clip(((xy_s[si] - au) * abu).sum(axis=1) / l2u, 0.0, 1.0)
                    proju = au + tcu[:, None] * abu
                    ddu = dnp.hypot(xy_s[si, 0] - proju[:, 0], xy_s[si, 1] - proju[:, 1])
                    kku = int(np.argmin(ddu))
                    reach_u = float(hw) + float(hp_b) - 0.65
                    if float(ddu[kku]) <= reach_u:
                        z_up = float(pz_u[kku] + float(tcu[kku]) * (pz_u[kku + 1] - pz_u[kku]))
                        h_prism_u = max(3.35, min(4.02, 0.59 * th) + 0.45 * float(grade_s[si]))
                        if zf_i + max(3.50, h_prism_u + 0.12) <= z_up < zf_i + th + 0.45 and z_up < samp_gmin[si]:
                            samp_gmin[si] = z_up
        if not np.isfinite(samp_gmin).any():
            continue
        cap_th = np.full(nsamp, th, np.float64)
        req_th = np.full(nsamp, min_cap_h, np.float64)
        port_min_h = min(4.52, max(min_cap_h, 0.65 * th + 0.10))
        sloped_port_min_h = min(4.52, max(3.65, 0.65 * th + 0.10))
        is_sloped_port_box = bool(th >= 5.0 and (float(z.max()) - float(z.min())) >= 0.15 and not own_hit_mask.any())
        is_steep_narrow_ramp = bool(float(c["w"]) <= 6.0 and (float(z.max()) - float(z.min())) >= 0.50 and tot_len <= 30.0)
        capped_mask = np.zeros(nsamp, dtype=bool)
        has_twins = bool(c.get("twin_roads"))
        for si in range(nsamp):
            zf_i = float(z_s[si])
            zf_req = zf_i
            exp_l = float(wl_s[si]) > hw + 0.6
            exp_r = float(wr_s[si]) > hw + 0.6
            if exp_l or exp_r or has_twins:
                lim_l = (float(wl_s[si]) - 0.6) if exp_l else (hw if has_twins else 0.0)
                lim_r = (float(wr_s[si]) - 0.6) if exp_r else (hw if has_twins else 0.0)
                reach_b = max(lim_l, lim_r)
                for _rid_b, _hp_b, _wk_b, pxy, pz in near_bores:
                    a, ab = pxy[:-1], np.diff(pxy, axis=0)
                    l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
                    tc = np.clip(((xy_s[si] - a) * ab).sum(axis=1) / l2, 0.0, 1.0)
                    proj = a + tc[:, None] * ab
                    dd = dnp.hypot(xy_s[si, 0] - proj[:, 0], xy_s[si, 1] - proj[:, 1])
                    kk = int(np.argmin(dd))
                    if float(dd[kk]) <= reach_b:
                        lat_b = ((float(proj[kk, 0]) - float(xy_s[si, 0])) * float(left[si, 0])
                                 + (float(proj[kk, 1]) - float(xy_s[si, 1])) * float(left[si, 1]))
                        if -lim_r <= lat_b <= lim_l:
                            zt = float(pz[kk] + float(tc[kk]) * (pz[kk + 1] - pz[kk]))
                            if zt <= zf_i + 3.2 and zt > zf_req:
                                zf_req = zt
            sv_i = float(s_q[si])
            near_port_i = (port_c[0] and sv_i < 10.0) or (port_c[1] and (tot_len - sv_i) < 10.0)
            h_prism_i = max(min_cap_h, min(4.02, 0.59 * th) + 0.45 * float(grade_s[si]))
            twin_pad = 3.80 if (zf_req > zf_i + 0.15) else (3.65 if (has_twins and wlr is None and zf_req > zf_i + 0.05) else min_cap_h)
            min_th_i = max(h_prism_i, (zf_req - zf_i) + twin_pad)
            if th >= 4.5 and near_bores:
                for rid_b, hp_b, wk_b, pxy, pz in near_bores:
                    if wk_b or (own_roads is not None and rid_b in own_roads):
                        continue
                    a_b, ab_b = pxy[:-1], np.diff(pxy, axis=0)
                    l2_b = np.maximum((ab_b * ab_b).sum(axis=1), 1e-12)
                    tc_b = np.clip(((xy_s[si] - a_b) * ab_b).sum(axis=1) / l2_b, 0.0, 1.0)
                    pr_b = a_b + tc_b[:, None] * ab_b
                    dd_b = dnp.hypot(xy_s[si, 0] - pr_b[:, 0], xy_s[si, 1] - pr_b[:, 1])
                    kk_b = int(np.argmin(dd_b))
                    if float(dd_b[kk_b]) <= hw + float(hp_b) + 0.5:
                        zt_b = float(pz[kk_b] + float(tc_b[kk_b]) * (pz[kk_b + 1] - pz[kk_b]))
                        if zf_i + 1.5 <= zt_b <= zf_i + 3.45:
                            min_th_i = max(min_th_i, 4.02)
                            break
            if th >= 5.2 and near_port_i:
                min_th_i = max(min_th_i, sloped_port_min_h if (is_sloped_port_box and (not np.isfinite(samp_gmin[si]) or (samp_gmin[si] - zf_i) >= sloped_port_min_h + 0.10)) else port_min_h)
            elif is_sloped_port_box and near_port_i and (not np.isfinite(samp_gmin[si]) or (samp_gmin[si] - zf_i) >= sloped_port_min_h + 0.10):
                min_th_i = max(min_th_i, sloped_port_min_h)
            req_th[si] = min_th_i
            if not np.isfinite(samp_gmin[si]):
                continue
            h_avail = samp_gmin[si] - zf_i
            eff_min_i = max(min_th_i, h_prism_i)
            hi_lim_h = (th + 0.25) if near_port_i else (th + 0.45)
            can_cap = h_avail >= eff_min_i + (0.05 if bool(surf_hit_mask[si]) else 0.12)
            if can_cap and eff_min_i + 0.05 <= h_avail < hi_lim_h:
                pad_cap = 0.55 if bool(own_hit_mask[si]) else (0.38 if bool(surf_hit_mask[si]) else 0.12)
                target = max(eff_min_i, h_avail - pad_cap)
                if target < th - 0.25:
                    cap_th[si] = target
                    capped_mask[si] = True
        if not capped_mask.any():
            continue
        th_min = float(np.min(cap_th[capped_mask]))
        avail_hit = (samp_gmin[capped_mask] - z_s[capped_mask])
        g_roof_lim = float(np.min(avail_hit)) - 0.15 if (is_steep_narrow_ramp and len(avail_hit)) else th
        if not port_c[0] and not port_c[1] and tot_len <= 70.0:
            th_all_use = min(th, max(th_min, min(float(np.max(req_th)), max(th_min, g_roof_lim))))
            if th_all_use < th - 0.15:
                c["tunnel_h"] = round(th_all_use, 3)
                if th_all_use < float(default_th) - 0.05:
                    c["concrete"] = True
            continue
        cap_s = s_q[capped_mask]
        near_cap = np.array([float(np.min(np.abs(cap_s - float(sv)))) <= 8.0 for sv in s_c], dtype=bool)
        min_port_len = 12.0 if th <= 5.6 else 10.0
        cross_near_p0 = bool(port_c[0] and np.any(capped_mask & surf_hit_mask & (s_q < min_port_len)))
        cross_near_p1 = bool(port_c[1] and np.any(capped_mask & surf_hit_mask & ((tot_len - s_q) < min_port_len)))
        if cross_near_p0:
            near_cap[0] = True
        elif port_c[0]:
            near_cap[s_c < 8.0] = False
            near_cap[0] = False
        if cross_near_p1:
            near_cap[-1] = True
        elif port_c[1]:
            near_cap[(tot_len - s_c) < 8.0] = False
            near_cap[-1] = False
        if not near_cap.any():
            continue
        eff_port_min = sloped_port_min_h if (is_sloped_port_box and (len(avail_hit) == 0 or float(np.min(avail_hit)) >= sloped_port_min_h + 0.10)) else port_min_h
        th_use = max(th_min, eff_port_min) if ((th >= 5.2 or is_sloped_port_box) and (cross_near_p0 or cross_near_p1)) else th_min
        if near_cap.all():
            th_use = min(th, max(th_use, min(float(np.max(req_th)), max(th_use, g_roof_lim))))
            if th_use < th - 0.15:
                c["tunnel_h"] = round(th_use, 3)
                if th_use < float(default_th) - 0.05:
                    c["concrete"] = True
            continue
        idx_on = np.flatnonzero(near_cap)
        lo_lim = 1 if (port_c[0] and not cross_near_p0) else 0
        hi_lim = (len(xy) - 2) if (port_c[1] and not cross_near_p1) else (len(xy) - 1)
        m0 = max(lo_lim, int(idx_on[0]))
        m1 = min(hi_lim, int(idx_on[-1]))
        # Ensure sparse segments containing capped overhead hits are not left in an uncapped tail.
        if m1 < hi_lim and float(cap_s.max()) > float(s_c[m1]) + 0.5:
            m1 = min(hi_lim, m1 + 1)
        if m0 > lo_lim and float(cap_s.min()) < float(s_c[m0]) - 0.5:
            m0 = max(lo_lim, m0 - 1)
        # On short low-box chunks (th <= 5.6, L <= 36 m), carry the cap smoothly across a <= 10.5 m portal tail.
        if th <= 5.6 and tot_len <= 36.0:
            if port_c[1] and m1 < len(xy) - 1 and (tot_len - float(s_c[m1])) <= 10.5:
                m1 = len(xy) - 1
            if port_c[0] and m0 > 0 and float(s_c[m0]) <= 10.5:
                m0 = 0
        if m1 == m0:
            if m1 + 1 <= hi_lim:
                m1 += 1
            elif m0 - 1 >= lo_lim:
                m0 -= 1
        if m1 < m0 + 1:
            continue
        in_sl = (s_q >= float(s_c[m0]) - 0.5) & (s_q <= float(s_c[m1]) + 0.5)
        th_req_sl = float(np.max(req_th[in_sl])) if in_sl.any() else 3.35
        in_sl_cap = in_sl & capped_mask
        g_sl_lim = float(np.min(samp_gmin[in_sl_cap] - z_s[in_sl_cap])) - 0.15 if (is_steep_narrow_ramp and in_sl_cap.any()) else g_roof_lim
        mid_has_port = (port_c[0] and m0 == 0) or (port_c[1] and m1 == len(xy) - 1)
        th_mid = max(th_min, 4.52) if (th >= 6.0 and mid_has_port) else th_min
        th_mid = min(th, max(th_mid, min(th_req_sl, max(th_mid, g_sl_lim))))
        if th_mid >= th - 0.15:
            continue
        pieces = []
        if m0 > 0:
            pieces.append(_slice_tube_chunk(c, 0, m0 + 1, port_c[0], False))
        mid_ch = _slice_tube_chunk(
            c, m0, m1 + 1,
            port_c[0] if m0 == 0 else False,
            port_c[1] if m1 == len(xy) - 1 else False,
            th_mid,
        )
        if th_mid < float(default_th) - 0.05:
            mid_ch["concrete"] = True
        pieces.append(mid_ch)
        if m1 < len(xy) - 1:
            pieces.append(_slice_tube_chunk(c, m1, len(xy), False, port_c[1]))
        replacements[idx_c] = pieces
    if not replacements:
        return chunks
    out = []
    for idx_c, c in enumerate(chunks):
        if idx_c in replacements:
            out.extend(replacements[idx_c])
        else:
            out.append(c)
    return out


def _trim_low_cover_portal_lips(tunnels, chunks, default_th):
    """Retract <= 2.2 m off a low-arch portal lip with cap_m==0 when terrain cover at the mouth is < th."""
    g_fn = getattr(tunnels, "_ground", None) if tunnels is not None else None
    if g_fn is None:
        return
    for idx_c, c in enumerate(chunks):
        if not (c.get("tunnel") and not c.get("no_tube") and not c.get("concrete")):
            continue
        th = float(c.get("tunnel_h") or default_th)
        if th > 4.0:
            continue
        cm = c.get("cap_m")
        pr = c.get("portal") or (False, False)
        if cm is None or len(cm) < 2 or not (pr[0] or pr[1]):
            continue
        pts = np.asarray(c.get("n") or (), np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 4:
            continue
        xy, z = pts[:, :2], pts[:, 2]
        try:
            gv = np.asarray(g_fn(xy), np.float64)
        except Exception:
            continue
        if len(gv) != len(xy) or not np.isfinite(gv).any():
            continue
        dz = gv - z
        s_v = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(xy, axis=0).T))]
        tot_l = float(s_v[-1])
        if tot_l < 6.0:
            continue
        a, b = 0, len(xy)
        cm_out = [cm[0], cm[1]]
        if pr[0] and cm[0] is not None and float(cm[0]) <= 0.1 and np.isfinite(dz[0]) and float(dz[0]) < th - 0.15:
            for k in range(1, len(xy) - 2):
                if float(s_v[k]) > 2.2 or (tot_l - float(s_v[k])) < 4.0:
                    break
                if np.isfinite(dz[k]) and float(dz[k]) >= th:
                    a = k
                    break
        if pr[1] and cm[1] is not None and float(cm[1]) <= 0.1 and np.isfinite(dz[-1]) and float(dz[-1]) < th - 0.15:
            for k in range(len(xy) - 2, max(a + 1, 1), -1):
                if (tot_l - float(s_v[k])) > 2.2 or (float(s_v[k]) - float(s_v[a])) < 4.0:
                    break
                if np.isfinite(dz[k]) and float(dz[k]) >= th:
                    b = k + 1
                    break
        if a > 0 or b < len(xy):
            sub = _slice_tube_chunk(c, a, b, bool(pr[0]), bool(pr[1]))
            sub["cap_m"] = cm_out
            chunks[idx_c] = sub


def fit(roads, tunnels, cells, chunks, parts):
    """chunks with "ground" and "fit" on the tunnel tubes' (the module's head). roads: the roads module."""
    import roadmesh
    if not ON or getattr(tunnels, "_ground", None) is None:
        return chunks
    _decouple_overtall_stacked_caverns(roads, chunks, parts, roadmesh.TUNNEL_H, roadmesh.TUNNEL_SHOULDER)
    _ensure_border_twinned_tubes(roads, chunks, parts, roadmesh.TUNNEL_SHOULDER, roadmesh.TUNNEL_H)
    todo = [c for c in chunks if c.get("tunnel") and not c.get("no_tube") and len(c["n"]) >= 2]
    if not todo:
        return chunks
    fast.require(VERSION, "portal_style")
    wing_roads = None
    xy_all0 = np.vstack([np.asarray(c["n"], np.float64)[:, :2] for c in todo])
    fit_box = (float(xy_all0[:, 0].min()) - 80.0, float(xy_all0[:, 1].min()) - 80.0,
               float(xy_all0[:, 0].max()) + 80.0, float(xy_all0[:, 1].max()) + 80.0)
    others = _others(roads, cells, tunnels.frame, parts, tunnels=tunnels, box=fit_box)
    walk_lines = _surface_walk_lines(roads, cells, tunnels.frame)
    _retract_orphan_twin_walls(roads, tunnels, cells, fit_box, chunks, parts, others, walk_lines, roadmesh.TUNNEL_SHOULDER)
    _clamp_border_sibling_walls(roads, chunks, parts, roadmesh.TUNNEL_SHOULDER, roadmesh.TUNNEL_H)
    _raise_twin_tube_headroom(roads, chunks, parts, roadmesh.TUNNEL_H, roadmesh.TUNNEL_SHOULDER, tunnels=tunnels, others=others)
    chunks = _align_flare_joint_heights(chunks, roadmesh.TUNNEL_H, roadmesh.TUNNEL_SHOULDER)
    _trim_height_step_joint_overlaps(chunks, roadmesh.TUNNEL_H)
    chunks = _cap_chunk_th_under_surface(
        roads, tunnels, chunks, parts, others, walk_lines, roadmesh.TUNNEL_H, roadmesh.TUNNEL_SHOULDER,
    )
    _trim_height_step_joint_overlaps(chunks, roadmesh.TUNNEL_H)
    _retract_orphan_twin_walls(
        roads, tunnels, cells, fit_box, chunks, parts, others, walk_lines, roadmesh.TUNNEL_SHOULDER,
        check_open_z=True,
    )
    _trim_low_cover_portal_lips(tunnels, chunks, roadmesh.TUNNEL_H)
    todo = [c for c in chunks if c.get("tunnel") and not c.get("no_tube") and len(c["n"]) >= 2]
    for c in todo:
        n = np.asarray(c["n"], np.float64)
        xy, z = n[:, :2], n[:, 2]
        hw = float(c["w"]) / 2 + roadmesh.TUNNEL_SHOULDER
        th = float(c.get("tunnel_h") or roadmesh.TUNNEL_H)
        seg_d = dnp.hypot(*np.diff(xy, axis=0).T)
        s_bore = np.r_[0.0, np.cumsum(seg_d)]
        chunk_len = float(s_bore[-1])
        portals_c = c.get("portal") or (False, False)
        n_portals = sum(1 for pf in portals_c if pf)
        sb_lim = max(0.0, (0.4 * chunk_len - 1.0) if n_portals >= 2 else (chunk_len - 1.5))
        if n_portals >= 2 and chunk_len < 15.0:
            sb_lim = min(sb_lim, max(0.0, 0.25 * chunk_len - 2.0))
        d = np.gradient(xy, axis=0)
        d /= np.maximum(dnp.hypot(*d.T), 1e-9)[:, None]
        left = np.c_[-d[:, 1], d[:, 0]]
        # (T1: a record's tube, whose cover's top follows this ground (cover()), reads it past the cover's own sides: read
        # at COVER_REACH the top stood over the ground falling away beside it, a hand-over lip at its edge (Malta))
        cr = COVER_SIDE + COVER_EDGE_M if c.get("rec") and _follow() else COVER_REACH
        pts = [xy, xy + left * (hw + cr), xy - left * (hw + cr)]
        if others is None:
            others = _others(roads, cells, tunnels.frame, parts, tunnels=tunnels, box=fit_box)
        fid_c = c.get("fid")
        own_rid = roads._tunnel_road(fid_c) if fid_c is not None else None
        own_roads = ({own_rid} | set(c.get("twin_roads") or ())) if own_rid is not None else None
        own_all = _through(others, xy[0], hw, own_roads=own_roads) | _through(others, xy[-1], hw, own_roads=own_roads)
        own_only = (
            _through(others, xy[0], hw, own_roads={own_rid})
            | _through(others, xy[-1], hw, own_roads={own_rid})
        ) if own_rid is not None else own_all
        zf_mid = float(np.median(z))
        cov_surf = [ln[:3] for ln in others if ln[0] not in own_all and not (len(ln) >= 5 and ln[4])
                    and _same_level_line(ln, xy[len(xy) // 2], zf_mid, th)]
        cov_own_tun = own_all if (c.get("tube_only") and c.get("twin_roads") and c.get("wall_lr") is None) else own_only
        cov_tun = [ln[:3] for ln in others if ln[0] not in cov_own_tun and (len(ln) >= 5 and ln[4])
                   and _same_level_line(ln, xy[len(xy) // 2], zf_mid, th)]
        oth_cov = fast.Others(cov_surf) if cov_surf else None
        oth_cov_tun = fast.Others(cov_tun) if cov_tun else None
        ends = []
        wlr = c.get("wall_lr")
        for e, at in enumerate((0, len(xy) - 1)):
            if not portals_c[e]:
                ends.append(None)
                continue
            t = xy[1] - xy[0] if e == 0 else xy[-1] - xy[-2]
            t = t / max(float(dnp.hypot(*t)), 1e-9)
            ul = np.array([-t[1], t[0]])
            out = -t if e == 0 else t
            p = xy[at]
            zf_e = float(z[at])
            own = {
                k for k in _through(others, p, hw, own_roads=own_roads)
                if not (others[k][3] is None and not others[k][4] and not others[k][6] and _crossing(others[k][2], p, t))
            }
            non_own = [ln for ln in others if ln[0] not in own]
            lvl_non_own = [ln for ln in non_own if _same_level_line(ln, p, zf_e, th)]
            oth = fast.Others([ln[:3] for ln in lvl_non_own])
            oth_tun = fast.Others([ln[:3] for ln in lvl_non_own if len(ln) >= 5 and ln[4]])
            oth_surf = fast.Others([ln[:3] for ln in lvl_non_own if not (len(ln) >= 5 and ln[4])])
            self_segs = _bore_self_lines(xy, s_bore, at, hw + TWIN_GAP, max(12.0, hw + FACE_SIDE + 3.0))
            oth_self = fast.Others(self_segs) if self_segs else None
            sides = []
            wing_ok = []
            ws = np.asarray(WING_S, np.float64)
            ws_check = (-2.0, 0.0) + tuple(WING_S)
            for sg in (1.0, -1.0):          # how far the headwall reaches before another road or parallel bore
                reach = FACE_SIDE
                blocked_by_tun = False
                for dd in np.arange(0.0, FACE_SIDE + 1e-9, FACE_STEP):
                    q_probe = p + ul * sg * (hw + dd)
                    self_hit = oth_self is not None and (
                        not oth_self.clear(q_probe, None, ROAD_GAP)
                        or not oth_self.clear(q_probe + out * 1.0, None, ROAD_GAP)
                    )
                    if self_hit or not oth.clear(q_probe, None, ROAD_GAP) or not oth.clear(q_probe + out * 1.0, None, ROAD_GAP):
                        blocked_by_tun = (
                            self_hit
                            or not oth_tun.clear(q_probe, None, ROAD_GAP)
                            or not oth_tun.clear(q_probe + out * 1.0, None, ROAD_GAP)
                        )
                        reach = max(float(dd) - FACE_STEP, 0.0 if (blocked_by_tun or dd < FACE_SIDE_MIN) else FACE_SIDE_MIN)
                        break
                sides.append(reach)
                ok = (reach >= FACE_SIDE - 1e-9) and not blocked_by_tun
                if ok:
                    lp = [
                        p + ul * sg * lat_off + out * s
                        for s in ws_check
                        for lat_off in (hw + 0.5, hw + reach + 0.5)
                    ]
                    ok = all(oth.clear(q, None, ROAD_GAP) for q in lp)
                    if ok and oth_self is not None:
                        ok = all(oth_self.clear(q, None, ROAD_GAP) for q in lp)
                if ok and not oth_tun.clear(p + ul * sg * (hw + FACE_SIDE + 2.5), None, 1.0):
                    ok = False
                if ok and oth_self is not None and not oth_self.clear(p + ul * sg * (hw + FACE_SIDE + 2.5), None, 1.0):
                    ok = False
                wing_ok.append(ok)
            hl_e = float(wlr[at][0]) if wlr is not None and at < len(wlr) else hw
            hr_e = float(wlr[at][1]) if wlr is not None and at < len(wlr) else hw
            hood_ok = _hood_clear(oth_surf, oth_tun, p, ul, out, hl_e, hr_e, oth_self=oth_self)
            if hood_ok and _curve_dev_max(xy, s_bore, e, p, out, 5.0) > 0.45:
                hood_ok = False
            mouth_overlapped = any(
                not oth_surf.clear(p + ul * sg * max(0.25, hw - 0.1), None, 0.0) for sg in (1.0, -1.0)
            )
            fx = np.array([-(hw + v) for v in FACE_X[::-1]] + [-0.5 * hw, 0.0, 0.5 * hw] + [hw + v for v in FACE_X])
            look = None
            ws = np.asarray(WING_S, np.float64)
            # A lane through the portal can turn into the wing further along
            # the approach. Check both edges of a boxed mouth's wing against
            # the complete road set, including the lanes passing the portal.
            wet = c.get("uw_cover") and th < roadmesh.TUNNEL_H - 0.05
            if wet and wing_roads is None:
                wing_roads = fast.Others([ln[:3] for ln in others])
            if wet:
                for si_w, (sg, reach) in enumerate(zip((1.0, -1.0), sides)):
                    if wing_ok[si_w]:
                        wing_ok[si_w] = all(
                            wing_roads.clear(p + ul * sg * (hw + reach + offset) + out * s, None, ROAD_GAP)
                            for s in ws for offset in (0.0, LOOKS[1][9])
                        )
            # (ROAD_OVER_ON: which of the headwall's ground samples lie on another road's carriageway, a road crossing
            # over the mouth among them: one through it at more than 45 degrees to the tube, not its own approach)
            over = None
            over_min_x = None
            if ROAD_OVER_ON:
                cross_rows = []
                cross_min = []
                for ln in others:
                    if len(ln) >= 5 and ln[4]:
                        continue
                    is_cr = _crossing(ln[2], p, t)
                    if ln[0] not in own or is_cr:
                        cross_rows.append(ln[:3])
                        cross_min.append(max(1.5, 0.55 * th) if is_cr else (th - 0.3))
                cross = fast.Others(cross_rows)
                xl_max = hw + max(sides[0], 0.65)
                xr_min = -(hw + max(sides[1], 0.65))
                in_wall = (fx >= xr_min - 1e-6) & (fx <= xl_max + 1e-6)
                over = np.array([[bool(ok_x) and not cross.clear(p + ul * x - out * s_in, None, 0.0)
                                  for x, ok_x in zip(fx, in_wall)]
                                 for s_in in WALL_IN + FACE_IN], bool)
                # Store per-column floor threshold: 0.55*th when any crossing line hits column, else th-0.3
                over_cross = fast.Others([r for r, m in zip(cross_rows, cross_min) if m < th - 0.35])
                over_min_x = [max(1.5, 0.55 * th) if any(not over_cross.clear(p + ul * x - out * s_in, None, 0.0)
                                                         for s_in in WALL_IN + FACE_IN) else (th - 0.3)
                              for x in fx]
            ends.append({"e": e, "p": p, "ul": ul, "out": out, "fx": fx, "sides": sides, "wing_ok": wing_ok, "at": at,
                         "i0": sum(len(q) for q in pts), "look": look, "over": over, "over_min_x": over_min_x,
                         "oth": oth, "oth_self": oth_self, "sb_lim": sb_lim, "hood_ok": hood_ok,
                         "mouth_overlapped": mouth_overlapped})
            for s_in in FACE_IN:
                pts.append(p[None] + ul[None] * fx[:, None] - out[None] * s_in)
            for sg, reach in zip((1.0, -1.0), sides):
                pts.append(p[None] + ul[None] * sg * (hw + reach + WING_BACK) + out[None] * ws[:, None])
            pts.append(p[None] + out[None] * ws[:, None])
            pts.append((p - out * RISE_IN)[None])
            pts.append(np.array([p + ul * sg * (hw + SIDES_OFF) + out * s for sg in (1.0, -1.0) for s in SIDES_OUT]))
            if over is not None:    # (the wall's footprint rows, last: the default build's samples as they were)
                ends[-1]["iw"] = sum(len(q) for q in pts)
                for s_in in WALL_IN:
                    pts.append(p[None] + ul[None] * fx[:, None] - out[None] * s_in)
        try:
            g = np.asarray(tunnels._ground(np.vstack(pts)), np.float64)
        except Exception:               # (no ground at hand: the plain structure, the tube as it was)
            continue
        k = len(xy)
        c["ground"] = _cover_ground(xy, z, left, hw, th, g, oth_cov, oth_tun=oth_cov_tun, wlr=wlr)
        fits = []
        for en in ends:
            if en is None:
                fits.append(None)
                continue
            i, nx, nw = en["i0"], len(en["fx"]), len(WING_S)
            zf = float(z[en["at"]])
            e_idx = int(en["e"])

            def _z_ref(s_in_m):
                s_pos = min(chunk_len, float(s_in_m)) if e_idx == 0 else max(0.0, chunk_len - float(s_in_m))
                return max(zf, float(dnp.interp(s_pos, s_bore, z)))

            rows_rel = [g[i + q * nx:i + (q + 1) * nx] - _z_ref(s_in) for q, s_in in enumerate(FACE_IN)]
            face = np.max(rows_rel, axis=0)
            p_e, ul_e, out_e, oth_e = en["p"], en["ul"], en["out"], en["oth"]
            if (_z_ref(7.0) - zf) > 0.35 or _curve_dev_max(xy, s_bore, e_idx, p_e, out_e, 7.0) > 0.35:
                face = np.minimum(face, th + 2.8)
            # (ROAD_OVER_ON: per column the lowest of a crossing road's samples over the floor: the wall's top there no
            # higher, whatever higher bank stands behind it; Codex review of 80e9b3da)
            cap = None
            if en["over"] is not None and en["over"].any():
                iw = en["iw"]
                wall_rel = [g[iw + q * nx:iw + (q + 1) * nx] - _z_ref(s_in) for q, s_in in enumerate(WALL_IN)]
                rd = np.minimum(np.where(en["over"], np.asarray(wall_rel + rows_rel), np.inf).min(axis=0), face)
                mins_x = en["over_min_x"] or [th - 0.3] * len(rd)
                cap_vals = [round(float(v), 2) if (np.isfinite(v) and float(v) >= m_x) else None
                            for v, m_x in zip(rd, mins_x)]
                if any(v is not None for v in cap_vals):
                    cap = cap_vals
            # the hill's face over the axis: how far in the graded approach goes on before it (a hood reaches out of
            # the face to the mouth: Laerdal's stands ~5 m out of its slope)
            setback = 0.0
            hw_core = max(hw - 0.3, 0.5)
            for q, s_in in enumerate(FACE_IN):
                if s_in > en["sb_lim"] + 1e-9:
                    break
                if _curve_dev_max(xy, s_bore, e_idx, p_e, out_e, s_in + 6.5) > 0.25:
                    break
                p_in = p_e - out_e * s_in
                if not (oth_e.clear(p_in, None, 0.0)
                        and oth_e.clear(p_in + ul_e * hw_core, None, 0.0)
                        and oth_e.clear(p_in - ul_e * hw_core, None, 0.0)):
                    break
                if float(rows_rel[q][nx // 2]) >= HOOD_FACE * th:
                    break
                setback = s_in
            i += len(FACE_IN) * nx
            wl, wr, rz = g[i:i + nw] - zf, g[i + nw:i + 2 * nw] - zf, g[i + 2 * nw:i + 3 * nw] - zf
            i += 3 * nw
            sd = g[i + 1:i + 5] - zf
            # (the approach's sides over the road out there: the lower side's, the deeper of its two stations)
            rz_s = dnp.interp(SIDES_OUT, WING_S, rz)
            sides_h = min(float((sd[:2] - rz_s).max()), float((sd[2:] - rz_s).max()))
            # how far the hill over the tube climbs over the approach's sides (a bore into a slope: metres; a box under
            # a street level with its trough's walls: none). Over the mouth's own face ground it read nothing once
            # the face is read 5 m in, at the hill's face (Kilbotn, Laerdal: flat lintels, 2026-11-12)
            rise = float(g[i] - _z_ref(RISE_IN)) - max(sides_h, 0.0)
            args = ()
            if cap is not None and roads.MAPPED_RANGES() and not c.get("uw_cover") and th >= roadmesh.TUNNEL_H - 0.05:
                fast.require(669, "portal_style crossing clearance")
                args = ((np.asarray(cap, np.float64), roads.TUNNEL_LOW_H, LINTEL_MIN),)
            st = int(fast._ef.portal_style(c.get("cls") in MAJOR or bool(c.get("concrete")), th, rise, sides_h, *args))
            r2 = lambda v: [round(float(x), 2) for x in v]      # noqa: E731
            fits.append({"st": st, "fx": r2(en["fx"]), "fg": r2(face), "ws": list(WING_S),
                         "wl": r2(wl) if en["wing_ok"][0] else None, "wr": r2(wr) if en["wing_ok"][1] else None,
                         "rz": r2(rz), "sl": round(en["sides"][0], 2), "sr": round(en["sides"][1], 2),
                         "sb": round(setback, 2) if st in (0, 2) else 0.0})
            if not en["hood_ok"]:
                fits[-1]["co"] = 0.0
            if en["mouth_overlapped"]:
                fits[-1]["skip"] = True
            if cap is not None:         # (only then: the default build's fits as they were)
                fits[-1]["cap"] = cap
            self_near = en["oth_self"] is not None and not en["oth_self"].clear(p_e, None, 4.0)
            if _curve_dev_max(xy, s_bore, e_idx, p_e, out_e, 18.0) > 0.15 or self_near:
                xy_ord = xy if e_idx == 0 else xy[::-1]
                z_ord = z if e_idx == 0 else z[::-1]
                lim_n = min(len(xy_ord), 96)
                fits[-1]["bxy"] = [
                    [round(float(pt[0] - p_e[0]), 3), round(float(pt[1] - p_e[1]), 3)]
                    for pt in xy_ord[:lim_n]
                ]
                fits[-1]["bz"] = [round(float(zv - zf), 3) for zv in z_ord[:lim_n]]
                fits[-1]["chw"] = round(float(c["w"]) / 2.0, 3)
        if any(f is not None for f in fits):
            c["fit"] = fits
    return chunks


def _look(fitd, low):
    return 3 if low else int(fitd["st"])


def capped(fitd, th, low=False):
    """(face ground (fx,), top_min, short): fitd's headwall ground and its look's top_min with a crossing road's cap
    (fit's "cap", BNE_TUNNEL_ROAD_OVER) taken in: the ground under each capped column the road's less the parapet, so
    the wall's top there is the road's, and top_min no more than the road's height over the crown at the opening's
    columns, LINTEL_MIN at least (short: a road nearer the crown than that, the lintel standing over it)."""
    lk = LOOKS[_look(fitd, low)]
    fg = np.asarray(fitd["fg"], np.float64)
    tmin = float(lk[5])
    cap = fitd.get("cap")
    if not cap:
        return fg, tmin, False
    cv = np.array([np.inf if v is None else float(v) for v in cap], np.float64)
    # (one column further each way: the mesh kernel's top takes its breakpoints between the samples and drops a sample
    # near one, interpolating past a lone capped column; Codex review of b68ade87)
    cv = np.minimum(cv, np.minimum(np.r_[cv[1:], np.inf], np.r_[np.inf, cv[:-1]]))
    fg = np.minimum(fg, cv - float(lk[4]))
    on = np.isfinite(cv)
    if not on.any():
        return fg, tmin, False
    room = float(cv[on].min()) - th
    return fg, max(LINTEL_MIN, min(tmin, room)), room < LINTEL_MIN


def parapet(fitd, low=False):
    return LOOKS[_look(fitd, low)][4]


def _fit_tmax(fitd, th, lk):
    """Upper lintel headroom over crown for mountain/cut-and-cover portals when steep terrain holes sit higher."""
    tmax = float(lk[6])
    if fitd is None or fitd.get("cap") or int(fitd.get("st", 0)) not in (0, 1, 2):
        return tmax
    fx = fitd.get("fx") or ()
    fg = fitd.get("fg") or ()
    if len(fx) and len(fx) == len(fg):
        fmax = max(float(v) for v in fg)
        if fmax > th + tmax:
            tmax = max(tmax, min(fmax - th + 0.5, 2.8))
    return tmax


def crown_top(fitd, th, low=False):
    """The headwall's top over the floor at the opening's middle (earthfast.portal's headwall_top there)."""
    lk = LOOKS[_look(fitd, low)]
    fg, tmin, _short = capped(fitd, th, low)
    g = float(dnp.interp(0.0, fitd["fx"], fg))
    return min(max(g + lk[4], th + tmin), th + _fit_tmax(fitd, th, lk))


def prm(st, th, hw, side_l, side_r, uv_m, fitd=None):
    """earthfast.portal's Prm for look st."""
    lk = LOOKS[st]
    co, rake, ct, wt, par, tmin, tmax, foot, emin, wgt, flare, wlow = lk
    if fitd is not None and fitd.get("co") is not None:
        co = float(fitd["co"])
        if co <= 0.02:
            rake = 0.0
    tmax = _fit_tmax(fitd, th, lk)
    side_l, side_r = min(side_l, LOOK_SIDE[st]), min(side_r, LOOK_SIDE[st])
    return np.array([th, hw, co, rake, ct, wt, par, side_l, tmin, tmax, foot, emin, wgt, flare, wlow, uv_m, side_r,
                     COVER_SIDE + 0.1], np.float64)


def setback(fitd, low=False):
    """m the mouth's headwall stands back from its mouth (a hood's, at the hill's face)."""
    return 0.0 if low or fitd is None else float(fitd.get("sb") or 0.0)


def inset(fitd, low=False):
    """(BNE_ROADSYS_TUNNELS, tunnel plan T1) m the whole structure stands back so that nothing of it reaches out past
    the mouth (the record's portal: the map's tag end, nothing moved inward or outward): a hood's collar and its raked
    feet ended at the mouth, not over the approach's lanes. 0 otherwise (the structure as before)."""
    import roadsys
    if not roadsys.TUNNELS or fitd is None:
        return 0.0
    lk = LOOKS[_look(fitd, low)]
    return float(lk[0] + lk[1])


def structure(fitd, p, ul, out, sec, th, hw, uv_m, walls_near=(False, False), low=False):
    """The mouth's structure for roadmesh.tunnel: (positions (n, 3), triangles (m, 3), uvs (n, 2), codes (m,): 0 the
    structure, 1 soil). p: the mouth's floor centre in the mesh's coordinates; walls_near: (left, right) a cutting's
    retaining wall already stands there (no wing wall on that side)."""
    fast.require(VERSION, "portal_mesh")
    if fitd is not None and fitd.get("skip"):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2)), np.zeros(0, np.int64)
    st = _look(fitd, low)
    none = np.zeros(0)
    # a hood: its headwall back at the hill's face, the hood reaching out from there to the mouth
    sb = setback(fitd, low)
    ins = inset(fitd, low)
    p_mouth = np.asarray(p, np.float64)
    p = p_mouth - np.r_[np.asarray(out, np.float64) * (sb + ins), 0.0]
    ul_v = np.asarray(ul, np.float64)
    ws = np.asarray(fitd["ws"], np.float64) + sb + ins
    wl = np.asarray(fitd["wl"], np.float64) if fitd.get("wl") is not None and not walls_near[0] else none
    wr = np.asarray(fitd["wr"], np.float64) if fitd.get("wr") is not None and not walls_near[1] else none
    pr = prm(st, th, hw, float(fitd["sl"]), float(fitd["sr"]), uv_m, fitd=fitd if not low else None)
    fg, pr[8], _short = capped(fitd, th, low)       # (a crossing road's cap: BNE_TUNNEL_ROAD_OVER)
    pr[2] += sb
    pr = np.r_[pr, sb]          # (inner_from: the tube's own walls are the hood's inside up to the mouth)
    sec_arr = np.asarray(sec, np.float64)
    max_l = float(sec_arr[:, 0].max()) if len(sec_arr) >= 5 else float(hw)
    max_r = float(-sec_arr[:, 0].min()) if len(sec_arr) >= 5 else float(hw)
    trim_l = 0.05 < float(hw) - max_l and max_l > 0.25
    trim_r = 0.05 < float(hw) - max_r and max_r > 0.25
    sec_use = sec_arr
    if trim_l or trim_r:
        sec_use = sec_arr.copy()
        if trim_l:
            sec_use[sec_use[:, 0] >= 0.0, 0] *= float(hw) / max_l
        if trim_r:
            sec_use[sec_use[:, 0] < 0.0, 0] *= float(hw) / max_r
    pm, tm, uvm, cm = fast._ef.portal_mesh(
        [float(v) for v in p], [float(v) for v in ul_v], [float(v) for v in out], pr,
        np.ascontiguousarray(sec_use, np.float64), np.asarray(fitd["fx"], np.float64),
        np.ascontiguousarray(fg, np.float64), ws, wl, wr, np.asarray(fitd["rz"], np.float64))
    if (trim_l or trim_r) and len(pm) and len(tm):
        pm_arr = np.asarray(pm, np.float64).copy()
        tm_arr = np.asarray(tm, np.int64)
        cm_arr = np.asarray(cm, np.int64)
        lat = (pm_arr[:, 0] - float(p[0])) * float(ul_v[0]) + (pm_arr[:, 1] - float(p[1])) * float(ul_v[1])
        if trim_l:
            ov_l = np.maximum(0.0, lat - max_l)
            pm_arr[:, 0] -= ov_l * float(ul_v[0])
            pm_arr[:, 1] -= ov_l * float(ul_v[1])
        if trim_r:
            ov_r = np.minimum(0.0, lat + max_r)
            pm_arr[:, 0] -= ov_r * float(ul_v[0])
            pm_arr[:, 1] -= ov_r * float(ul_v[1])
        lat_c = (pm_arr[:, 0] - float(p[0])) * float(ul_v[0]) + (pm_arr[:, 1] - float(p[1])) * float(ul_v[1])
        z_rel = pm_arr[:, 2] - float(p_mouth[2])
        tv = pm_arr[tm_arr]
        cr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        area2 = dnp.hypot(dnp.hypot(cr[:, 0], cr[:, 1]), cr[:, 2])
        keep_t = area2 > 1e-5
        t_lat = lat_c[tm_arr]
        t_z = z_rel[tm_arr]
        if trim_l:
            on_seam_l = (
                (t_lat.max(axis=1) >= max_l - 0.12)
                & (t_lat.mean(axis=1) >= max(0.25, max_l - 0.85))
                & (t_z.mean(axis=1) < float(th) - 0.35)
            )
            keep_t &= ~on_seam_l
        if trim_r:
            on_seam_r = (
                (t_lat.min(axis=1) <= -max_r + 0.12)
                & (t_lat.mean(axis=1) <= -max(0.25, max_r - 0.85))
                & (t_z.mean(axis=1) < float(th) - 0.35)
            )
            keep_t &= ~on_seam_r
        pm, tm, uvm, cm = pm_arr, tm_arr[keep_t], np.asarray(uvm, np.float64), cm_arr[keep_t]
    if fitd is not None and fitd.get("bxy") and len(pm) and len(tm):
        bxy = p_mouth[:2][None, :] + np.asarray(fitd["bxy"], np.float64)
        bz = float(p_mouth[2]) + np.asarray(fitd.get("bz") or np.zeros(len(bxy)), np.float64)
        chw = float(fitd.get("chw") or max(0.5, float(hw) - 1.2))
        clr_hw = max(0.45, min(float(hw) - 0.12, chw + 0.15))
        return _trim_curved_bore_tris(pm, tm, uvm, cm, bxy, bz, clr_hw, th)
    return pm, tm, uvm, cm


def cover(mid, left, z, ground, hw, th, caps, uv_m, soil_uv_m, sec=None, rec=True, over=COVER_OVER):
    """The tube's outside over its bare rows for roadmesh.tunnel (earthfast.tunnel_cover_mesh); sec: the tube's section
    (roadmesh._tunnel_section), the opening its end caps inside the hill leave clear; rec: a tube of the road system's
    record (its top follows the ground only then: a network on the legacy solve keeps its cover as before)."""
    fast.require(VERSION, "tunnel_cover_mesh")
    follow = rec and _follow()
    # (T1: a followed top lies FOLLOW_DIP under the ground, the need lowered with it so the same rows are bare: at the
    # ground it was a second surface under the terrain where that is kept, two owners under a road crossing over the
    # tube (Seal Beach's I-405 over its connector, 2026-11-25); a hole's edge stands FOLLOW_DIP over it, within the
    # seam rule's tolerance)
    dip = FOLLOW_DIP if follow else 0.0
    mid_arr = np.ascontiguousarray(mid, np.float64)
    z_arr = np.ascontiguousarray(z, np.float64)
    pm, tm, uvm, cm = fast._ef.tunnel_cover_mesh(
        mid_arr, np.ascontiguousarray(left, np.float64), z_arr,
        np.ascontiguousarray(np.asarray(ground, np.float64) - dip),
        float(hw + COVER_SIDE), float(th), float(over), COVER_NEED - dip, COVER_FOOT,
        bool(caps[0]), bool(caps[1]), float(uv_m), float(soil_uv_m),
        np.ascontiguousarray(np.zeros((0, 2)) if sec is None else sec, np.float64),
        *((True,) if follow else ()))
    if len(mid_arr) >= 3 and len(pm) and len(tm):
        ch = mid_arr[-1] - mid_arr[0]
        clen = float(dnp.hypot(ch[0], ch[1]))
        if clen <= 1e-6:
            curved = True
        else:
            rel = mid_arr - mid_arr[0]
            perp = np.abs(rel[:, 0] * (-ch[1]) + rel[:, 1] * ch[0]) / clen
            curved = float(perp.max()) > 0.15
        if curved:
            clr_hw = max(0.45, float(hw) - 1.05)
            return _trim_curved_bore_tris(pm, tm, uvm, cm, mid_arr, z_arr, clr_hw, th)
    return pm, tm, uvm, cm


def _follow():
    """(BNE_ROADSYS_TUNNELS, 629) the tube's cover's top rises to the ground over its rows (earthfast cover_follow): the
    record's holes' edges meet it (the seam rule)."""
    import roadsys
    return roadsys.TUNNELS
