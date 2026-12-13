"""The grade separations the map has no bridge for (2026-10-27, the user: "Sure start with the missing then steep decks,
then tunnels"; GitHub #387: a railway over a trunk road with no bridge on either was drawn as a hump the road climbed
over). Where two ground lines (drawn roads, drawn railways) cross with no junction, the ground on either side of the
crossing tells which is above: the upper one, higher by SEP_M (and by SIDE_M on each side of each line, so a road up
a hillside crossing one along it is no bridge), gets a bridge over the lower one's carriageway and CLEAR_M either side.
Two more without the heights: a line over a railway's short tunnel (railways.SHORT_TUNNEL_M: OSM tags the line under a
road bridge so; the road over it had none, 2026-10-25), and a short stretch between two decks crossing a ground line (a
flyover's middle left untagged). A span past a line's end goes on along the line joined there.

A cell's are found among its roads and its neighbours' (the crossings of its lines out of the cell), with the map's own
ranges (roads.tag_level_ranges), so every cell finds the same bridges for a line: roads.level_ranges adds them where
the map has no range (MapData.cell hooks a cell's roads layer: hook()). The kernels: earthfast gradesep_candidates /
gradesep_spans; the ground: the DEM at DEM_ZOOM, raw (not graded).
"""
import logging
import os
import threading
import weakref

import numpy as np

import fast
import dnp
import jobtrace
import mapcells
import racedig
import roads
import railways

log = logging.getLogger("earthd.gradesep")

# All of it off by default (2026-10-27 in-game A/B on fresh caches): every cell whose level ranges are asked reads its
# eight neighbours, and grading asks a ring of cells round a road tile, so a first visit read about twice the roads
# cells (PC: +7-12 s to the first road tile; Steam Deck, no warm-up threads: first road tile 141 s against 91 s off).
# BNE_GRADESEP=on turns it on. The default, "tunnels": only a line over another's short tunnel (an underpass OSM maps
# as the lower road's tunnel, a railway's short "tunnel" under a road bridge: GitHub #450, the A-7 at Malaga on two
# short decks over an open road, drawn as a tube in an embankment), and a cell's neighbours read only when the cell
# has such a tunnel itself (few do: no cost elsewhere). off: none.
MODE = os.environ.get("BNE_GRADESEP", "tunnels")
ON = MODE == "on"
TUNNELS = MODE in ("on", "tunnels")
VERSION = 8             # in MapData.versions(): every cell's ranges (cell_facts) and tiles made again on a change
DEM_ZOOM = 15
SEP_M = 4.0             # m the upper line's ground stands above the lower one's (medians of four heights each)
SIDE_M = 2.0            # m ... at least, on each side of each line
END_M = 2.0             # m: a crossing this close to a line's end is a junction (or a level crossing's join)
SAMPLE_GAP_M = 8.0      # m past the other line's half width (over the sine) to the nearer height, then
SAMPLE_STEP_M = 12.0    # m on to the farther one
MIN_SIN = 0.3           # flatter crossings taken as this (the reach would run away)
CLEAR_M = 5.0           # m of span past the lower line's half width either side (shoulders, abutment slopes)
MIN_HALF_M = 8.0        # m of span at least either side of the crossing
GAP_MAX_M = 150.0       # m: a stretch between two decks this short crossing a ground line is a bridge whole, and
GAP_SHARE = 1.0         # one shorter than this times the longer deck it joins (an interchange ramp's untagged piece:
# Springfield's flyover 97 m between a 373 m and a 62 m deck stood 0 m over I-95 coming down to it; a freeway between
# its short street bridges runs on the ground). (One joining a deck that crosses a road close by, unable to come down
# there, was tried too: the DEM's ground under a short overpass is the lower road's dip smoothed, and urban freeways
# became viaducts.)
TOUCH_M = 1.0           # m: ends this close are joined
TURN_COS = 0.7          # a span goes on onto a joined line turning less than ~45 degrees
SHORT_ROAD_TUNNEL_M = 80.0  # m: a road's tunnel this short crossed by a ground line ...
MIN_UNDERPASS_TUNNEL_M = 4.0  # m: shorter isolated road-tunnel stubs are not open-air underpasses
STUB_END_TOL_M = 0.5          # m: a crossing this close to a tunnel chain's free portal is a T-junction, not a pass-through
UNDERPASS_COVER_M = 12.0    # ... with less ground over it than this (over its approaches PORTAL_OUT_M past its portals)
PORTAL_OUT_M = 10.0         # is an underpass: ground under the line over it, which gets the bridge (_underpasses)
CUT_SIDE_M = (15.0, 25.0, 35.0, 45.0)  # m along the line over a longer one's crossing where its ground is read either
                            # side: a cutting (SEP_M over the crossing's ground somewhere on both) makes it an underpass
                            # (a dual carriageway's cutting is 40 m wide and more: Highway 3 at Hameenlinna)
JOINED_ENDS = os.environ.get("BNE_GRADESEP_JOINED", "on") != "off"   # a junction over a tunnel: its arms' crossings
                            # within END_M of the node count for the underpass test (_underpasses)
NEAR_M = 60.0           # m round the cell's own lines that neighbours' lines are taken from
RAIL_HALF_M = 2.5       # m: a track's half width (its ballast)
SPUR_TUNNEL_CLASSES = frozenset({"motorway", "trunk"})
SPUR_MIN_SEG_M = 180.0
SPUR_MIN_SPAN_M = 140.0
SPUR_BRIDGE_PAD_M = 12.0
SPUR_CHORD_MIN_M = 120.0
SPUR_CHORD_MAX_M = 700.0
SPUR_MAX_CHORD_GRADE = 0.065
SPUR_MIN_PROMINENCE_M = 28.0
SPUR_MIN_WALL_GRADE = 0.20
SPUR_WALL_WIN_M = 40.0
SPUR_PORTAL_COVER_M = 5.5
SPUR_MIN_BORE_M = 80.0


def hook(md, key):
    """The callable a cell's roads layer carries (roads.level_ranges): {feature row: [(from, to, "bridge" | "ground")
    fractions]} of the bridges found and of the underpasses under them, made once per decoded layer. A making short of
    something (n faults: a neighbour or DEM tile not there, the layer itself a stand-in) is kept with its count beside
    it, one tuple: every asker within roads.FACTS_SHORT_S takes its faults too (revisit.carry), a later one makes it
    again (tq440 A)."""
    import time
    import revisit
    lock = threading.Lock()
    memo = {}

    def run(feats):
        e = memo.get("spans")
        if e is not None:
            if not e[1]:
                return e[0]
            if time.monotonic() - e[2] < roads.FACTS_SHORT_S:
                revisit.carry(e[1])
                return e[0]
        with lock:
            e = memo.get("spans")
            if e is not None and e[1] and time.monotonic() - e[2] < roads.FACTS_SHORT_S:
                revisit.carry(e[1])
            elif e is None or e[1]:
                got, n = _spans_kept(md, key, feats) if TUNNELS else ({}, 0)
                e = memo["spans"] = (got, n, time.monotonic())
        return e[0]
    return run


def _spans_kept(md, key, feats):
    """(spans, n): _spans through this process's cell cache (roads._FACTS_MEM, by the layer's cell id): the map data
    reloads a city's layers again and again, and each copy made them again (33 makings of ~0.2 s for 3 Manhattan
    cells' plans, 2026-11-02). Kept only when made whole: n, the making's faults in a scope of its own round it (the
    pool threads' too: a neighbour's or a DEM tile's stand-in is said where it is taken), carried to this thread (its
    keep tests: roads._cell_ranges); 0 clean. A stand-in layer (_bnge_fallback: its rows are not the real layer's,
    though its cell id is) neither reads nor writes the shared entry and is a fault of its own (tq440 A)."""
    import revisit
    import roads
    standin = "_bnge_fallback" in feats.__dict__
    cid = None if standin else feats.__dict__.get("_bnge_cell")
    mk = (cid, "gradesep", MODE, VERSION, ON, TUNNELS, racedig.ON) if cid is not None else None
    if jobtrace.ON:                     # (tq411's trace only, admit.py: the shared entry's record kept beside it)
        import admit as adm
        adm.enter()
    else:
        adm = None
    if mk is not None:
        with roads._FACTS_LOCK:
            got = roads._FACTS_MEM.get(mk)
            if adm is not None:
                rec = adm.SIDE.get(mk)
        if got is not None:
            spans, why = got
            feats.__dict__["_gradesep_why"] = why
            if adm is not None:
                adm.reused(feats, rec)
            return spans, 0
    with revisit.scope(local=True) as rd:
        if standin:
            revisit.fault(here=True)
        spans = _spans(md, key, feats)
    n = rd.n or (1 if rd.until is not None else 0)
    if n:
        revisit.carry(n)
    elif mk is not None:
        with roads._FACTS_LOCK:
            roads._FACTS_MEM[mk] = (spans, feats.__dict__.get("_gradesep_why"))
            if adm is not None:         # (the put done: its record beside it, no event under the lock)
                rec = adm.kept(feats)
                if rec is None:
                    adm.SIDE.pop(mk, None)
                else:
                    adm.SIDE[mk] = rec
            while len(roads._FACTS_MEM) > roads.FACTS_MEM_KEPT:
                roads._FACTS_MEM.popitem(last=False)
        if adm is not None:
            adm.put_done(feats)
    return spans, n


_POOL = None
_POOL_LOCK = threading.Lock()


def _mixed(joins, lays):
    """Fault the reader (revisit.fault(here=True)) when a layer of lays is of another join generation than joins (the
    owner's _bnge_joins; None: not checked): two generations read together are not kept (tq456 D, tq503)."""
    if joins is not None and any(f is not None and f.__dict__.get("_bnge_joins", joins) != joins for f in lays):
        import revisit
        revisit.fault(here=True)


def neighbours_hook(md, key, joins=None):
    """The callable a cell's roads layer carries (roads.lane_flow): the roads layers of the eight cells round it
    (_neighbours), held weakly: handed back while the map data (or a caller) still has them, asked again once gone; a
    cell without one is not asked again. A plain list made every layer keep its neighbours alive, and those theirs, so
    no roads layer a server process decoded was ever freed by MapData's memory cap (GitHub #893: 270 cells driven three
    times at MEM_MB 192, 647 layers alive for the 175 it kept and 500 MB of private memory, still growing; now 180 for
    180 and 241 MB, flat, in the same time). joins: the owner's join generation (mapdata._joins): a cell asked for whose
    layer is of another (one held from before the run's builds changed) faults the reader."""
    lock = threading.Lock()
    keys = _neighbour_keys(key)
    ring_n = len(keys)
    names = [str(k) for k in keys]
    all_names = list(names)
    by_name = {nm: i for i, nm in enumerate(names)}
    refs = [_UNREAD] * ring_n    # per key: a weak reference to its roads layer, None (none there) or _UNREAD

    def run(want=None):
        """The eight layers (None where a cell has none); want: only the cells with these names are read (including
        explicit z/x/y keys beyond the eight-cell ring, weakly cached; run() with want None returns only the eight-cell
        ring)."""
        with lock:
            want_set = None if want is None else set(want)
            if want_set is not None:
                for nm in sorted(want_set):
                    if nm in by_name:
                        continue
                    try:
                        k = mapcells.parse(nm)
                    except (TypeError, ValueError):
                        continue
                    by_name[nm] = len(keys)
                    keys.append(k)
                    all_names.append(nm)
                    refs.append(_UNREAD)
            got = [r() if r is not None and r is not _UNREAD else None for r in refs]
            # (a held stand-in past its time, asked for, is read again: roads._gradesep_many refuses the spans of
            # one in reach, and the map data drops it only when its own key is asked. tq440 A, L8b)
            # (and one marked short since STAND_IN_S, mapdata._layer_stale: tq456 C1)
            todo = [i for i, r in enumerate(refs) if (r is _UNREAD or (r is not None and (got[i] is None or
                    _layer_stale(got[i]))))
                    and ((i < ring_n) if want_set is None else (all_names[i] in want_set))]
            if todo:
                for i, f in zip(todo, _neighbours(md, key, [keys[i] for i in todo])):
                    got[i] = f
                    refs[i] = weakref.ref(f) if f is not None else None
        # (a stand-in asked for, fresh or held, faults its reader on every read: its first taker's fault was the
        # pool task's, a held one had none; tq503 R1)
        asked = [f for i, f in enumerate(got) if ((i < ring_n) if want_set is None else (all_names[i] in want_set))]
        if any(f is not None and "_bnge_fallback" in f.__dict__ for f in asked):
            import revisit
            revisit.fault(here=True)
        _mixed(joins, asked)
        return got[:ring_n] if want is None else got
    def _standin_names():
        with lock:
            out = set()
            for nm, r in zip(all_names, refs):
                if r is not None and r is not _UNREAD:
                    f = r()
                    if f is not None and "_bnge_fallback" in f.__dict__ and not _layer_stale(f):
                        out.add(nm)
            return out

    run.names = names
    run._standin_names = _standin_names
    return run


_UNREAD = object()


def _stand_in_stale(f):
    import mapdata
    return mapdata._stand_in_stale(f)


def _layer_stale(f):
    import mapdata
    return mapdata._layer_stale(f)


def _neighbour_keys(key):
    """The keys of the eight cells round key (fewer at the map's top and bottom rows)."""
    return [mapcells.CellKey(key.z, (key.x + dx) % key.n, key.y + dy)
            for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx or dy) and 0 <= key.y + dy < key.n]


def _neighbours(md, key, keys=None):
    """The roads layers of the eight cells round key (or of keys), asked at once (one after another, cold, they held a
    fresh place's first road tile ~7 s: 2026-10-27 A/B)."""
    global _POOL
    keys = _neighbour_keys(key) if keys is None else keys
    with _POOL_LOCK:
        if _POOL is None:
            from runtimeprofiler import ThreadPoolExecutor
            _POOL = ThreadPoolExecutor(8, thread_name_prefix="gradesep-cells")
    futs = [_POOL.submit(lambda k: md.cell(k, layers=("roads",), kind="demand").layers.get("roads"), k) for k in keys]
    if jobtrace.ON:     # (BNGE_JOBTRACE, tq449: a plan window's wait for them named, not the bound future's f_lambda)
        return [jobtrace.fut_result("f_gradesep_cells", f) for f in futs]
    return [f.result() for f in futs]


def _kind_half(feats, i):
    """(kind, half width m) of feature i as a crossing line: 0 a drawn road, 1 a drawn railway; None neither
    (_layer_rows')."""
    kinds, halves = _layer_rows(feats)[:2]
    return None if kinds[i] < 0 else (int(kinds[i]), float(halves[i]))


def _layer_rows(f):
    """Every feature's crossing line of a layer as arrays, once per decoded layer: (kind (-1: no crossing line; 0 a
    drawn road: its class's style, built; 1 a drawn railway), half width, piece offsets, piece kinds (-1: a deck), from,
    to, the ids as str). The pieces by its map ranges (roads.tag_level_ranges): its ground pieces (kind), a railway's
    short tunnels (2), a road's tunnels (3: an underpass if a line crosses over it close above, _underpasses) and its
    bridges (deck: their ends are deck ends); earthfast.gradesep_layer_rows (per feature in Python, 2026-11-02: 1.5 s
    of two cells' planning)."""
    got = f.__dict__.get("_gs_layer")
    if got is None:
        n = len(f)
        if "subtype" in f.attrs:
            fast.require(664, "gradesep_styles")
            kinds, halves = fast._ef.gradesep_styles(f, roads.STYLE, roads.unbuilt_mask, roads.cycle_streets,
                                                      railways.drawn, racedig.ON, RAIL_HALF_M)
            toff, trng, tkind = roads._tag_flat(f)
            poff, pk, pa, pb = fast._ef.gradesep_layer_rows(
                kinds, toff, trng, tkind, np.ascontiguousarray(f.lonlat, np.float64).reshape(-1, 2),
                np.ascontiguousarray(f.coord_off, np.int64), np.ascontiguousarray(f.ring_off, np.int64),
                np.ascontiguousarray(f.part_off, np.int64), roads.MIN_PART, railways.SHORT_TUNNEL_M)
        else:
            kinds, halves = np.full(n, -1, np.int64), np.zeros(n)
            poff, pk, pa, pb = np.zeros(n + 1, np.int64), np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
        ids = f.ids
        names = ids.tolist() if type(ids) is np.ndarray and ids.ndim == 1 and ids.dtype.kind == "U" else list(map(str, ids))
        got = f.__dict__["_gs_layer"] = (kinds, halves, poff, pk, pa, pb, names)
    return got


def _to_frame(f, frame, r):
    """Layer rows r (_layer_rows) with their pieces' fractions in the frame's metric, kept per frame
    (earthfast.gradesep_to_frame: the gradesep kernels measure along the frame's east/north; the ranges they read and
    give are sub_polyline's, lon scaled by the cosine of the ring's mean latitude: on a 15 km motorway the two put one
    point 8.7 m apart, its deck off the road under it, the A4 at Glaireuse, #1020)."""
    memo = f.__dict__.setdefault("_gs_frame_pab", {})
    key = (frame.lat0, frame.lon0)
    got = memo.get(key)
    if got is None:
        got = fast._ef.gradesep_to_frame(np.ascontiguousarray(f.lonlat, np.float64).reshape(-1, 2), f.xy_in(frame),
                                         np.ascontiguousarray(f.coord_off, np.int64),
                                         np.ascontiguousarray(f.ring_off, np.int64),
                                         np.ascontiguousarray(f.part_off, np.int64), r[2], r[4], r[5])
        if len(memo) >= 4:
            memo.clear()
        memo[key] = got
    return got


def _rows(frame, lays):
    """_spans' rows: the features of lays (the cell's own layer first) whose boxes in frame come within NEAR_M of the
    own layer's box, each id once (the first layer and row it is in), in the order of their ids (the same order
    whichever cell asks), with each one's row in the own layer (by its id; -1 none): (layer index, row, owner) arrays;
    None when the own layer has no box. earthfast.gradesep_rows."""
    return fast._ef.gradesep_rows([(f.xy_in(frame), np.ascontiguousarray(f.coord_off, np.int64),
                                    np.ascontiguousarray(f.ring_off, np.int64),
                                    np.ascontiguousarray(f.part_off, np.int64), roads._lane_flow_ids(f))
                                   for f in lays], NEAR_M)


def _sea_floor_blocked_tunnels(md, frame, pts, starts, kinds, halves, groups, lays, row_layer, row, keep):
    """Keep short mapped road tunnels as tunnels when every crossing road over them is an unraisable
    highway near sea level whose deck cannot reach 6 m headroom above the sea-level underpass floor."""
    import math
    import seatiles
    tun_idx = np.flatnonzero((kinds == 3) & keep)
    if not len(tun_idx):
        return keep
    road_idx = np.flatnonzero(kinds == 0)
    if not len(road_idx):
        return keep
    floor_m = seatiles.SEA_E + 0.5
    min_clear_m = 6.0
    deck_depth_m = 1.5
    fixed_cls = {"motorway", "trunk"}
    fixed_mask = np.zeros(len(road_idx), bool)
    for k_i, r_i in enumerate(road_idx):
        gi = int(groups[r_i])
        f_r = lays[int(row_layer[gi])]
        i_r = int(row[gi])
        cls_col = f_r.attrs.get("class")
        if cls_col is None or str(cls_col[i_r]) not in fixed_cls:
            continue
        sub_r = f_r.rules.get("subclass") if hasattr(f_r, "rules") else None
        if sub_r is not None and len(sub_r.feature):
            vals = sub_r.value[sub_r.feature == i_r]
            if any(str(v) == "link" for v in vals):
                continue
        fixed_mask[k_i] = True
    fixed_roads = road_idx[fixed_mask]
    if not len(fixed_roads):
        return keep
    cand_pairs = []
    for t_i in tun_idx:
        tp = pts[starts[t_i]:starts[t_i + 1]]
        if len(tp) < 2:
            continue
        tlo, thi = tp.min(0) - 2.0, tp.max(0) + 2.0
        for r_i in fixed_roads:
            rp = pts[starts[r_i]:starts[r_i + 1]]
            if len(rp) < 2:
                continue
            rlo, rhi = rp.min(0), rp.max(0)
            if rhi[0] < tlo[0] or rlo[0] > thi[0] or rhi[1] < tlo[1] or rlo[1] > thi[1]:
                continue
            a1, a2 = tp[:-1, None, :], tp[1:, None, :]
            b1, b2 = rp[None, :-1, :], rp[None, 1:, :]
            da = a2 - a1
            db = b2 - b1
            denom = da[..., 0] * db[..., 1] - da[..., 1] * db[..., 0]
            ab = b1 - a1
            good = np.abs(denom) > 1e-9
            safe_d = np.where(good, denom, 1.0)
            u = (ab[..., 0] * db[..., 1] - ab[..., 1] * db[..., 0]) / safe_d
            v = (ab[..., 0] * da[..., 1] - ab[..., 1] * da[..., 0]) / safe_d
            hit = good & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
            if hit.any():
                ti_s, ri_s = np.argwhere(hit)[0]
                pt = tp[ti_s] + float(u[ti_s, ri_s]) * (tp[ti_s + 1] - tp[ti_s])
                la_t = rp[ri_s + 1] - rp[ri_s]
                tb_v = tp[ti_s + 1] - tp[ti_s]
                sn = abs(float(tb_v[0] * la_t[1] - tb_v[1] * la_t[0])) / max(
                    float(np.hypot(*tb_v) * np.hypot(*la_t)), 1e-9)
                cand_pairs.append((t_i, r_i, pt, max(sn, MIN_SIN)))
    if not cand_pairs:
        return keep
    qpts = []
    spans = []
    for t_i, r_i, pt, sn in cand_pairs:
        h_ot = float(halves[t_i]) + CLEAR_M
        h_ln = float(halves[r_i])
        half_span = (h_ot / sn) + (h_ln * abs(math.sqrt(max(0.0, 1.0 - sn * sn)) / sn))
        half_span = max(half_span, 8.0)
        rp = pts[starts[r_i]:starts[r_i + 1]]
        s_r = np.r_[0.0, np.cumsum(np.hypot(*np.diff(rp, axis=0).T))]
        d_p = np.hypot(*(rp - pt).T)
        sc = float(s_r[int(np.argmin(d_p))])
        e0 = np.array([np.interp(max(0.0, sc - half_span), s_r, rp[:, 0]),
                       np.interp(max(0.0, sc - half_span), s_r, rp[:, 1])])
        e1 = np.array([np.interp(min(s_r[-1], sc + half_span), s_r, rp[:, 0]),
                       np.interp(min(s_r[-1], sc + half_span), s_r, rp[:, 1])])
        tp_t = pts[starts[t_i]:starts[t_i + 1]]
        p0_t, p1_t = tp_t[0], tp_t[-1]
        spans.append((t_i, half_span, len(qpts)))
        qpts.extend([pt, e0, e1, p0_t, p1_t])
    qarr = np.asarray(qpts, np.float64)
    try:
        la_q, lo_q, _ = frame.enu_to_geodetic(qarr[:, 0], qarr[:, 1], 0.0)
        z_q = np.asarray(_dem(md).sample(np.asarray(la_q), np.asarray(lo_q), DEM_ZOOM), np.float64).reshape(-1)
    except Exception:
        return keep
    by_t = {}
    for t_i, half_span, q0 in spans:
        zu, z0, z1, zp0, zp1 = (float(z_q[q0]), float(z_q[q0 + 1]), float(z_q[q0 + 2]),
                                float(z_q[q0 + 3]), float(z_q[q0 + 4]))
        if not (np.isfinite(zu) and np.isfinite(z0) and np.isfinite(z1) and np.isfinite(zp0) and np.isfinite(zp1)):
            by_t[t_i] = False
            continue
        flat_coastal = min(zp0, zp1) >= floor_m + 3.0 and (0.5 * (z0 + z1) - min(zp0, zp1)) < 2.0
        if flat_coastal:
            max_deck = 0.5 * (z0 + z1) + 0.03 * min(half_span, 20.0)
            blocked = (zu >= floor_m) and ((max_deck - deck_depth_m) < (floor_m + min_clear_m))
        else:
            max_deck = 0.5 * (z0 + z1) + 0.06 * min(half_span, 20.0)
            blocked = (zu >= floor_m) and ((max_deck - deck_depth_m) < (floor_m + min_clear_m - 0.5))
        by_t[t_i] = by_t.get(t_i, True) and blocked
    out_keep = keep.copy()
    for t_i, is_blk in by_t.items():
        if is_blk:
            out_keep[t_i] = False
    return out_keep


def _drop_stub_underpasses(pts, starts, kinds, keep):
    """Keep micro-stub road tunnels (< MIN_UNDERPASS_TUNNEL_M total connected chain length) and
    T-junction tunnels whose only ground-road contact lies at a free portal endpoint as tunnels
    rather than opening them to ground and synthesizing overpass bridges over them."""
    keep_arr = np.asarray(keep, bool)
    kept_tun = np.flatnonzero((np.asarray(kinds) == 3) & keep_arr)
    if not len(kept_tun):
        return keep_arr
    tun_idx = np.flatnonzero(np.asarray(kinds) == 3)
    gnd_idx = np.flatnonzero((np.asarray(kinds) == 0) | (np.asarray(kinds) == 1))
    ends = {}
    lens = {}
    for t_i in tun_idx.tolist():
        tp = np.asarray(pts[starts[t_i]:starts[t_i + 1]], np.float64).reshape(-1, 2)
        if len(tp) < 2:
            ends[t_i] = (tp[0], tp[0]) if len(tp) == 1 else None
            lens[t_i] = 0.0
        else:
            ends[t_i] = (tp[0], tp[-1])
            lens[t_i] = float(np.sum(dnp.hypot(*np.diff(tp, axis=0).T)))

    # Group connected road-tunnel pieces whose endpoints touch within TOUCH_M.
    tun_list = tun_idx.tolist()
    adj = {t_i: [] for t_i in tun_list}
    for a_pos, t_a in enumerate(tun_list):
        ea = ends[t_a]
        if ea is None:
            continue
        for t_b in tun_list[a_pos + 1:]:
            eb = ends[t_b]
            if eb is None:
                continue
            if any(float(dnp.hypot(*(pa - pb))) <= TOUCH_M for pa in ea for pb in eb):
                adj[t_a].append(t_b)
                adj[t_b].append(t_a)

    seen = set()
    out_keep = keep_arr.copy()
    gnd_polys = []
    for g_i in gnd_idx.tolist():
        gp = np.asarray(pts[starts[g_i]:starts[g_i + 1]], np.float64).reshape(-1, 2)
        if len(gp) >= 2:
            gnd_polys.append((gp, gp.min(0), gp.max(0)))

    for t_root in tun_list:
        if t_root in seen:
            continue
        comp = []
        stack = [t_root]
        seen.add(t_root)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if not any(keep_arr[t_i] for t_i in comp):
            continue
        total_len = sum(lens[t_i] for t_i in comp)
        if total_len < MIN_UNDERPASS_TUNNEL_M:
            for t_i in comp:
                out_keep[t_i] = False
            continue
        if not gnd_polys:
            continue
        free_ends = []
        for t_i in comp:
            ei = ends[t_i]
            if ei is None:
                continue
            for end_pt in ei:
                linked = False
                for t_o in comp:
                    if t_o == t_i or ends[t_o] is None:
                        continue
                    if any(float(dnp.hypot(*(end_pt - po))) <= TOUCH_M for po in ends[t_o]):
                        linked = True
                        break
                if not linked:
                    free_ends.append(end_pt)
        has_interior_cross = False
        for t_i in comp:
            tp = np.asarray(pts[starts[t_i]:starts[t_i + 1]], np.float64).reshape(-1, 2)
            if len(tp) < 2:
                continue
            tlo, thi = tp.min(0) - 1e-6, tp.max(0) + 1e-6
            a1, a2 = tp[:-1, None, :], tp[1:, None, :]
            da = a2 - a1
            for gp, glo, ghi in gnd_polys:
                if ghi[0] < tlo[0] or glo[0] > thi[0] or ghi[1] < tlo[1] or glo[1] > thi[1]:
                    continue
                b1, b2 = gp[None, :-1, :], gp[None, 1:, :]
                db = b2 - b1
                denom = da[..., 0] * db[..., 1] - da[..., 1] * db[..., 0]
                ab = b1 - a1
                good = np.abs(denom) > 1e-9
                safe_d = np.where(good, denom, 1.0)
                u = (ab[..., 0] * db[..., 1] - ab[..., 1] * db[..., 0]) / safe_d
                v = (ab[..., 0] * da[..., 1] - ab[..., 1] * da[..., 0]) / safe_d
                hit = good & (u >= -1e-6) & (u <= 1.0 + 1e-6) & (v >= -1e-6) & (v <= 1.0 + 1e-6)
                if not hit.any():
                    continue
                for ti_s, ri_s in np.argwhere(hit):
                    pt = tp[int(ti_s)] + float(np.clip(u[ti_s, ri_s], 0.0, 1.0)) * (tp[int(ti_s) + 1] - tp[int(ti_s)])
                    if not free_ends or min(float(dnp.hypot(*(pt - fe))) for fe in free_ends) > STUB_END_TOL_M:
                        has_interior_cross = True
                        break
                if has_interior_cross:
                    break
            if has_interior_cross:
                break
        if not has_interior_cross:
            for t_i in comp:
                out_keep[t_i] = False
    return out_keep


def _end_unit_tangent(poly, at_start):
    """Unit 2D vector pointing into poly away from its start (at_start=True) or end (at_start=False)."""
    if len(poly) < 2:
        return None
    if at_start:
        p0 = poly[0]
        for idx in range(1, len(poly)):
            v = poly[idx] - p0
            n = float(dnp.hypot(v[0], v[1]))
            if n > 1e-6:
                return v / n
    else:
        p0 = poly[-1]
        for idx in range(len(poly) - 2, -1, -1):
            v = poly[idx] - p0
            n = float(dnp.hypot(v[0], v[1]))
            if n > 1e-6:
                return v / n
    return None


def _drop_collinear_portal_bridges(cand, smp, pts, starts, kinds):
    """Drop how==1 candidates where a ground road meets a short tunnel's portal at-grade:
    either collinearly end-to-end (sin < MIN_SIN) or as an angled ground-road Y-fork terminating
    at a road tunnel's endpoint with no opposing ground road continuing across the junction."""
    if not len(cand):
        return cand, smp
    drop = np.zeros(len(cand), bool)
    gnd_road_idx = None
    for k in range(len(cand)):
        if float(cand[k, 5]) != 1.0:
            continue
        ln, ot = int(cand[k, 0]), int(cand[k, 1])
        s_ln, s_ot = float(cand[k, 2]), float(cand[k, 3])
        p_ln = pts[starts[ln]:starts[ln + 1]]
        p_ot = pts[starts[ot]:starts[ot + 1]]
        l_ln = float(np.sum(np.hypot(*np.diff(p_ln, axis=0).T))) if len(p_ln) >= 2 else 0.0
        l_ot = float(np.sum(np.hypot(*np.diff(p_ot, axis=0).T))) if len(p_ot) >= 2 else 0.0
        if not (min(s_ln, max(0.0, l_ln - s_ln)) <= END_M and min(s_ot, max(0.0, l_ot - s_ot)) <= END_M):
            continue
        if float(cand[k, 4]) < MIN_SIN:
            drop[k] = True
            continue
        if int(kinds[ln]) != 0 or int(kinds[ot]) != 3:
            continue
        at_start = s_ln <= max(0.0, l_ln - s_ln)
        ep = p_ln[0] if at_start else p_ln[-1]
        u_ln = _end_unit_tangent(p_ln, at_start)
        if u_ln is None:
            continue
        if gnd_road_idx is None:
            gnd_road_idx = np.flatnonzero(np.asarray(kinds) == 0).tolist()
        has_opposite = False
        for j in gnd_road_idx:
            if j == ln:
                continue
            p_j = pts[starts[j]:starts[j + 1]]
            if len(p_j) < 2:
                continue
            for j_start, j_pt in ((True, p_j[0]), (False, p_j[-1])):
                if float(dnp.hypot(j_pt[0] - ep[0], j_pt[1] - ep[1])) <= TOUCH_M:
                    u_j = _end_unit_tangent(p_j, j_start)
                    if u_j is not None and float(u_ln[0] * u_j[0] + u_ln[1] * u_j[1]) <= -TURN_COS:
                        has_opposite = True
                        break
            if has_opposite:
                break
        if not has_opposite:
            drop[k] = True
    if not drop.any():
        return cand, smp
    keep = ~drop
    return cand[keep], smp.reshape(-1, 8, 2)[keep].reshape(-1, 2)


def _spur_tunnels(md, feats):
    """Infer covered mountain-spur tunnel spans on unflagged motorway/trunk mainlines that pierce a steep,
    high-prominence raw DEM ridge over a low-grade valley chord with zero internal road connectors."""
    if feats is None or not len(feats) or "class" not in feats.attrs:
        return {}, []
    cls_col = feats.attrs["class"]
    cand = [i for i in range(len(feats)) if str(cls_col[i]) in SPUR_TUNNEL_CLASSES]
    if not cand:
        return {}, []
    cand_set = set(cand)
    sub_r = feats.rules.get("subclass") if hasattr(feats, "rules") else None
    if sub_r is not None and len(sub_r.feature):
        for fj, fv in zip(sub_r.feature.tolist(), sub_r.value.tolist()):
            if int(fj) in cand_set and str(fv) == "link":
                cand_set.discard(int(fj))
    if not cand_set:
        return {}, []
    conn_r = feats.rules.get("connectors") if hasattr(feats, "rules") else None
    int_conns = {}
    if conn_r is not None and len(conn_r.feature):
        for fj, fs, fe in zip(conn_r.feature.tolist(), conn_r.start.tolist(), conn_r.end.tolist()):
            fi = int(fj)
            if fi in cand_set:
                pos = 0.5 * (float(fs) + float(fe))
                if 0.002 < pos < 0.998:
                    int_conns.setdefault(fi, []).append(pos)
    import revisit
    tags = roads._tag_ranges_list(feats)
    out, why = {}, []
    dem = None
    for i in sorted(cand_set):
        parts = feats.parts(i)
        if len(parts) != 1 or len(parts[0]) != 1:
            continue
        ring = np.asarray(parts[0][0], np.float64)
        if len(ring) < 2:
            continue
        kx = 111320.0 * np.cos(np.radians(float(np.mean(ring[:, 1]))))
        ds = dnp.hypot(np.diff(ring[:, 0]) * kx, np.diff(ring[:, 1]) * 111320.0)
        s_ring = np.r_[0.0, np.cumsum(ds)]
        l_tot = float(s_ring[-1])
        if l_tot < SPUR_MIN_SEG_M:
            continue
        conns = int_conns.get(i, ())
        for ga, gb in roads.ground_ranges(tags[i]):
            sa = float(ga) * l_tot + (SPUR_BRIDGE_PAD_M if ga > 1e-3 else 0.0)
            sb = float(gb) * l_tot - (SPUR_BRIDGE_PAD_M if gb < 1.0 - 1e-3 else 0.0)
            if sb - sa < SPUR_MIN_SPAN_M:
                continue
            n_st = max(18, int(np.ceil((sb - sa) / 8.0)) + 1)
            us = np.linspace(sa, sb, n_st)
            ulo = np.interp(us, s_ring, ring[:, 0])
            ula = np.interp(us, s_ring, ring[:, 1])
            try:
                if dem is None:
                    dem = _dem(md)
                uz = np.asarray(dem.sample(ula, ulo, DEM_ZOOM), np.float64).reshape(-1)
            except Exception as exc:
                log.debug("gradesep spur ground: %s: %s", type(exc).__name__, exc)
                revisit.fault()
                return {}, []
            if len(uz) != n_st or not np.isfinite(uz).all():
                continue
            hull = []
            for k in range(n_st):
                while len(hull) >= 2:
                    k0, k1 = hull[-2], hull[-1]
                    if (us[k1] - us[k0]) * (uz[k] - uz[k0]) - (uz[k1] - uz[k0]) * (us[k] - us[k0]) < -1e-9:
                        hull.pop()
                    else:
                        break
                hull.append(k)
            step_m = (sb - sa) / (n_st - 1)
            win = max(1, int(round(SPUR_WALL_WIN_M / max(step_m, 1e-6))))
            for h0, h1 in zip(hull[:-1], hull[1:]):
                if h1 - h0 < 6:
                    continue
                s0, s1 = float(us[h0]), float(us[h1])
                lc = s1 - s0
                if lc < SPUR_CHORD_MIN_M:
                    continue
                z0, z1 = float(uz[h0]), float(uz[h1])
                if abs(z1 - z0) / lc > SPUR_MAX_CHORD_GRADE:
                    continue
                ss = us[h0:h1 + 1]
                zz = uz[h0:h1 + 1]
                cov = zz - (z0 + (z1 - z0) * (ss - s0) / lc)
                pk_rel = int(np.argmax(cov))
                if float(cov[pk_rel]) < SPUR_MIN_PROMINENCE_M:
                    continue
                base_idx = np.flatnonzero(cov >= 1.0)
                if len(base_idx) < 4:
                    continue
                l_base = float(ss[int(base_idx[-1])] - ss[int(base_idx[0])])
                if l_base < SPUR_CHORD_MIN_M or l_base > SPUR_CHORD_MAX_M:
                    continue
                if pk_rel < win or (len(ss) - 1 - pk_rel) < win:
                    continue
                up_g = (zz[win:pk_rel + 1] - zz[:pk_rel + 1 - win]) / (ss[win:pk_rel + 1] - ss[:pk_rel + 1 - win])
                dn_g = (zz[pk_rel:len(ss) - win] - zz[pk_rel + win:]) / (ss[pk_rel + win:] - ss[pk_rel:len(ss) - win])
                if float(np.max(up_g)) < SPUR_MIN_WALL_GRADE or float(np.max(dn_g)) < SPUR_MIN_WALL_GRADE:
                    continue
                above = np.flatnonzero(cov >= SPUR_PORTAL_COVER_M)
                if len(above) < 4:
                    continue
                ta = round(float(ss[int(above[0])]) / l_tot, 6)
                tb = round(float(ss[int(above[-1])]) / l_tot, 6)
                if (tb - ta) * l_tot < SPUR_MIN_BORE_M:
                    continue
                if any(ta - 0.005 <= c <= tb + 0.005 for c in conns):
                    continue
                out.setdefault(i, []).append((ta, tb, "tunnel"))
                why.append((i, ta, tb, 4))
    return out, why


def _tram_tunnel_spans(feats, lays, frame, pts, starts, kinds, halves, back):
    """Synthesize how==1 bridge ranges for built street-running tram tracks crossing kept short tunnels
    (kind 2 rail tunnels or kind 3 already-opened road underpasses). Trams stay excluded from _underpasses
    and how==0 height checks so they never open road tunnels on their own or trigger DEM-step bridges."""
    tun_idx = np.flatnonzero((kinds == 2) | (kinds == 3))
    if not len(tun_idx):
        return []
    import math
    own_by_id = {str(feats.ids[r]): r for r in range(len(feats))}
    seen_ids = set()
    pieces = []  # (owner_i, a_f, b_f, xy, s, L, lo, hi)
    for li, f in enumerate(lays):
        if "subtype" not in f.attrs or "class" not in f.attrs:
            continue
        sub_col = f.attrs["subtype"]
        cls_col = f.attrs["class"]
        unbuilt = None
        tags = None
        xy_all = None
        lonlat = None
        for i in range(len(f)):
            if str(sub_col[i]) != "rail" or str(cls_col[i]) != "tram":
                continue
            fid = str(f.ids[i])
            if fid in seen_ids:
                continue
            seen_ids.add(fid)
            if unbuilt is None:
                unbuilt = roads.unbuilt_mask(f)
            if bool(unbuilt[i]):
                continue
            p0, p1 = int(f.part_off[i]), int(f.part_off[i + 1])
            if p1 - p0 != 1:
                continue
            r0, r1 = int(f.ring_off[p0]), int(f.ring_off[p0 + 1])
            if r1 - r0 != 1:
                continue
            c0, c1 = int(f.coord_off[r0]), int(f.coord_off[r0 + 1])
            if c1 - c0 < 2:
                continue
            if tags is None:
                tags = roads._tag_ranges_list(f)
                xy_all = np.asarray(f.xy_in(frame), np.float64)
                lonlat = np.asarray(f.lonlat, np.float64).reshape(-1, 2)
            xy_full = xy_all[c0:c1]
            ll_full = lonlat[c0:c1]
            ds_f = dnp.hypot(*np.diff(xy_full, axis=0).T)
            s_f = np.r_[0.0, np.cumsum(ds_f)]
            L_f = float(s_f[-1])
            if L_f <= roads.MIN_PART:
                continue
            kx = 111320.0 * math.cos(math.radians(float(np.mean(ll_full[:, 1]))))
            ds_ll = dnp.hypot(np.diff(ll_full[:, 0]) * kx, np.diff(ll_full[:, 1]) * 111320.0)
            s_ll = np.r_[0.0, np.cumsum(ds_ll)]
            L_ll = float(s_ll[-1])
            if L_ll <= 1e-9:
                continue
            owner_i = i if li == 0 else own_by_id.get(fid, -1)
            for ga, gb in roads.ground_ranges(tags[i]):
                if gb - ga <= 1e-6:
                    continue
                sa = float(np.interp(float(ga) * L_ll, s_ll, s_f))
                sb = float(np.interp(float(gb) * L_ll, s_ll, s_f))
                if sb - sa < roads.MIN_PART:
                    continue
                mid = np.flatnonzero((s_f > sa + 1e-6) & (s_f < sb - 1e-6))
                xs = np.r_[np.interp(sa, s_f, xy_full[:, 0]), xy_full[mid, 0], np.interp(sb, s_f, xy_full[:, 0])]
                ys = np.r_[np.interp(sa, s_f, xy_full[:, 1]), xy_full[mid, 1], np.interp(sb, s_f, xy_full[:, 1])]
                xy_sub = np.column_stack([xs, ys])
                s_sub = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(xy_sub, axis=0).T))]
                L_sub = float(s_sub[-1])
                if L_sub < roads.MIN_PART:
                    continue
                pieces.append((owner_i, sa / L_f, sb / L_f, xy_sub, s_sub, L_sub, xy_sub.min(0), xy_sub.max(0)))
    if not pieces:
        return []
    tuns = []
    for t_i in tun_idx.tolist():
        tp = np.asarray(pts[starts[t_i]:starts[t_i + 1]], np.float64).reshape(-1, 2)
        if len(tp) < 2:
            continue
        ts = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(tp, axis=0).T))]
        tuns.append((tp, ts, float(ts[-1]), float(halves[t_i]), tp.min(0), tp.max(0)))
    if not tuns:
        return []
    road_lines = []
    for r_i in np.flatnonzero(kinds == 0).tolist():
        rp = np.asarray(pts[starts[r_i]:starts[r_i + 1]], np.float64).reshape(-1, 2)
        if len(rp) >= 2:
            road_lines.append((rp, float(halves[r_i]), rp.min(0), rp.max(0)))
    raw_spans = {}  # piece_idx -> list of (s0, s1)
    h_tram = float(railways.TRAM_DECK_HALF_M)
    for mi, (_oi, _af, _bf, xy_m, s_m, L_m, mlo, mhi) in enumerate(pieces):
        a1, a2 = xy_m[:-1, None, :], xy_m[1:, None, :]
        da = a2 - a1
        la = dnp.hypot(da[..., 0], da[..., 1])
        for tp, ts, L_t, h_ot, tlo, thi in tuns:
            if thi[0] < mlo[0] - 1e-6 or tlo[0] > mhi[0] + 1e-6 or thi[1] < mlo[1] - 1e-6 or tlo[1] > mhi[1] + 1e-6:
                continue
            b1, b2 = tp[None, :-1, :], tp[None, 1:, :]
            db = b2 - b1
            denom = da[..., 0] * db[..., 1] - da[..., 1] * db[..., 0]
            ab = b1 - a1
            good = np.abs(denom) > 1e-9
            safe_d = np.where(good, denom, 1.0)
            u = (ab[..., 0] * db[..., 1] - ab[..., 1] * db[..., 0]) / safe_d
            v = (ab[..., 0] * da[..., 1] - ab[..., 1] * da[..., 0]) / safe_d
            hit = good & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
            if not hit.any():
                continue
            lb = dnp.hypot(db[..., 0], db[..., 1])
            for ai, bi in np.argwhere(hit):
                ai, bi = int(ai), int(bi)
                s_tr = float(s_m[ai]) + float(u[ai, bi]) * float(la[ai, 0])
                s_tu = float(ts[bi]) + float(v[ai, bi]) * float(lb[0, bi])
                sn = abs(float(denom[ai, bi])) / max(float(la[ai, 0]) * float(lb[0, bi]), 1e-9)
                if sn < MIN_SIN and min(s_tr, L_m - s_tr) <= END_M and min(s_tu, L_t - s_tu) <= END_M:
                    continue
                # Match the widest parallel carrier road within 12 m so a street-running tram's skew
                # bridge span extends flush with the avenue bridge instead of dropping beneath its edge.
                h_eff = h_tram
                pt_c = xy_m[ai] + float(u[ai, bi]) * (xy_m[ai + 1] - xy_m[ai])
                t_dir = (xy_m[ai + 1] - xy_m[ai]) / max(float(la[ai, 0]), 1e-9)
                for rp, rh_r, rlo, rhi in road_lines:
                    if rh_r <= h_eff:
                        continue
                    if pt_c[0] < rlo[0] - 12.0 or pt_c[0] > rhi[0] + 12.0 or pt_c[1] < rlo[1] - 12.0 or pt_c[1] > rhi[1] + 12.0:
                        continue
                    d_r = roads._seg_dist(pt_c[None], rp[:-1], rp[1:])[0]
                    rj = int(np.argmin(d_r))
                    if float(d_r[rj]) <= 12.0:
                        rv = rp[rj + 1] - rp[rj]
                        rn = float(dnp.hypot(rv[0], rv[1]))
                        if rn > 1e-9 and abs(float(t_dir[0] * rv[0] + t_dir[1] * rv[1]) / rn) >= 0.85:
                            h_eff = max(h_eff, rh_r)
                sn_eff = max(sn, MIN_SIN)
                half_span = max(
                    MIN_HALF_M,
                    (h_ot + CLEAR_M) / sn_eff + h_eff * math.sqrt(max(0.0, 1.0 - sn_eff * sn_eff)) / sn_eff,
                )
                raw_spans.setdefault(mi, []).append((s_tr - half_span, s_tr + half_span))
    if not raw_spans:
        return []

    def _end_dir(xy_p, at_end):
        v = (xy_p[-1] - xy_p[-2]) if at_end else (xy_p[0] - xy_p[1])
        vn = float(dnp.hypot(v[0], v[1]))
        return v / vn if vn > 1e-9 else None

    # Propagate spans that extend past a piece end onto colinear joined tram pieces (TOUCH_M / TURN_COS).
    queue = [(mi, s0, s1, 0) for mi, ivs in raw_spans.items() for s0, s1 in ivs]
    final_spans = {}
    while queue:
        mi, s0, s1, depth = queue.pop()
        _oi, _af, _bf, xy_m, _sm, L_m, _lo, _hi = pieces[mi]
        c0, c1 = max(0.0, s0), min(L_m, s1)
        if c1 - c0 > 1e-3:
            final_spans.setdefault(mi, []).append((c0, c1))
        if depth >= 4:
            continue
        for at_end, over in ((False, -s0), (True, s1 - L_m)):
            if over <= 1e-3:
                continue
            ep = xy_m[-1] if at_end else xy_m[0]
            du = _end_dir(xy_m, at_end)
            if du is None:
                continue
            for nj, (_oj, _afj, _bfj, xy_j, _sj, L_j, _loj, _hij) in enumerate(pieces):
                if nj == mi:
                    continue
                for j_end in (False, True):
                    ep_j = xy_j[-1] if j_end else xy_j[0]
                    if float(dnp.hypot(*(ep - ep_j))) > TOUCH_M:
                        continue
                    dj = _end_dir(xy_j, j_end)
                    if dj is None:
                        continue
                    # Outgoing direction into nj is -dj
                    if float(du[0] * (-dj[0]) + du[1] * (-dj[1])) < TURN_COS:
                        continue
                    if j_end:
                        queue.append((nj, L_j - over, L_j, depth + 1))
                    else:
                        queue.append((nj, 0.0, over, depth + 1))
    got = []
    for mi, ivs in final_spans.items():
        oi, af, bf, _xy, _s, L_m, _lo, _hi = pieces[mi]
        if oi < 0 or L_m <= 0.0:
            continue
        for s0, s1 in ivs:
            got.append((oi, af + (bf - af) * float(s0) / L_m, af + (bf - af) * float(s1) / L_m))
    if not got:
        return []
    ab = back([g[0] for g in got for _ in (0, 1)], [x for g in got for x in g[1:3]])
    return [(got[k][0], round(ab[2 * k], 6), round(ab[2 * k + 1], 6)) for k in range(len(got))]


def _spans(md, key, feats):
    if feats is None or not len(feats) or "subtype" not in feats.attrs:
        return {}
    spur_out, spur_why = _spur_tunnels(md, feats)
    if not ON and not np.isin(_layer_rows(feats)[3], (2, 3)).any():
        return _merged(feats, spur_out, spur_why) if spur_out else {}                   # (tunnels only, and the cell has none)
    import revisit
    try:
        others = _neighbours(md, key)
    except Exception as e:      # (left out, and not kept: revisit.fault)
        log.debug("gradesep %s neighbours: %s: %s", key, type(e).__name__, e)
        revisit.fault()
        return {}
    _mixed(feats.__dict__.get("_bnge_joins"), others)   # (its own neighbours too: not kept when mixed, tq503)
    lat_c, lon_c = key.center()
    import geodesy
    frame = geodesy.EnuFrame(lat_c, lon_c, 0.0)
    lays = [f for f in [feats] + others if f is not None and len(f) and "subtype" in f.attrs]
    got = _rows(frame, lays)
    if got is None:
        return {}
    row_layer, row, owner = got
    if jobtrace.ON:                     # (tq411's trace only: a stand-in's rows selected, admit.py)
        import admit
        admit.spans_note(feats, lays, row_layer)
    if not len(row):
        return {}
    # the lines: the rows' ground pieces in the frame (earthfast.gradesep_gather_rows, the layers as they are)
    fast.require(169, "gradesep_gather_rows")
    lr = [_layer_rows(f) for f in lays]
    fpab = [_to_frame(f, frame, r) for f, r in zip(lays, lr)]
    pts, starts, groups, kinds, oa, ob, halves, de = fast._ef.gradesep_gather_rows(
        [(f.xy_in(frame), np.ascontiguousarray(f.coord_off, np.int64), np.ascontiguousarray(f.ring_off, np.int64),
          np.ascontiguousarray(f.part_off, np.int64), r[2], r[3], ab[0], ab[1], r[1]) for f, r, ab in zip(lays, lr, fpab)],
        row_layer, row)
    oi = owner[groups]                  # (each line's row in the cell's own layer, -1: none)
    if (kinds == 3).any():
        try:
            keep = _underpasses(md, frame, pts, starts, kinds, groups)
        except Exception as e:
            log.debug("gradesep %s underpasses: %s: %s", key, type(e).__name__, e)
            revisit.fault()
            return {}
        if racedig.ON:
            keep &= ~_under_raceways(frame, lays, pts, starts, kinds)
        if keep.any():
            keep = _sea_floor_blocked_tunnels(md, frame, pts, starts, kinds, halves, groups, lays, row_layer, row, keep)
        if keep.any():
            keep = _drop_stub_underpasses(pts, starts, kinds, keep)
        if not keep.all():
            pts = pts[np.repeat(keep, np.diff(starts))]
            starts = np.r_[0, np.cumsum(np.diff(starts)[keep])].astype(np.int64)
            kinds, halves, groups, oi, oa, ob = (v[keep] for v in (kinds, halves, groups, oi, oa, ob))
    if not len(kinds):
        return {}
    fast.require(169, "gradesep_candidates")
    cand, smp = fast._ef.gradesep_candidates(pts, starts, kinds, halves, groups, de, np.array(
        [END_M, SAMPLE_GAP_M, SAMPLE_STEP_M, MIN_SIN, TOUCH_M, GAP_MAX_M, TURN_COS, GAP_SHARE, 0.0 if ON else 1.0],
        np.float64))
    if not ON and len(cand):        # (tunnels only: the lines over a short tunnel, how 1; only those were tried)
        one = cand[:, 5] == 1.0
        cand, smp = cand[one], smp.reshape(-1, 8, 2)[one].reshape(-1, 2)
    cand, smp = _drop_collinear_portal_bridges(cand, smp, pts, starts, kinds)
    oi_l, oa_l, ob_l = oi.tolist(), oa.tolist(), ob.tolist()
    out = {k_i: list(v_i) for k_i, v_i in spur_out.items()}
    why = list(spur_why)                   # (why: (row, from, to, how) for probes, feats._gradesep_why)

    def back(rows, xs):                 # (fractions in the frame's metric as the level ranges measure them)
        if not rows:
            return []
        return fast._ef.gradesep_back(np.ascontiguousarray(feats.lonlat, np.float64).reshape(-1, 2),
                                      feats.xy_in(frame), np.ascontiguousarray(feats.coord_off, np.int64),
                                      np.ascontiguousarray(feats.ring_off, np.int64),
                                      np.ascontiguousarray(feats.part_off, np.int64), np.asarray(rows, np.int64),
                                      np.asarray(xs, np.float64)).tolist()
    under = np.flatnonzero((kinds == 3) & (oi >= 0)).tolist()     # the underpasses: ground under the road bridging them
    ab = back([oi_l[ln] for ln in under for _ in (0, 1)], [x for ln in under for x in (oa_l[ln], ob_l[ln])])
    for k, ln in enumerate(under):
        i, a, b = oi_l[ln], ab[2 * k], ab[2 * k + 1]
        out.setdefault(i, []).append((round(a, 6), round(b, 6), "ground"))
        why.append((i, round(a, 6), round(b, 6), 3))
    for i, fa, fbb in _tram_tunnel_spans(feats, lays, frame, pts, starts, kinds, halves, back):
        out.setdefault(i, []).append((fa, fbb, "bridge"))
        why.append((i, fa, fbb, 1))
    if not len(cand):
        return _merged(feats, out, why)
    z = np.full(len(smp), np.nan)
    good = np.isfinite(smp).all(axis=1)
    if good.any():
        try:
            la, lo, _ = frame.enu_to_geodetic(smp[good, 0], smp[good, 1], 0.0)
            z[good] = np.asarray(_dem(md).sample(np.asarray(la), np.asarray(lo), DEM_ZOOM), np.float64)
        except Exception as e:
            log.debug("gradesep %s ground: %s: %s", key, type(e).__name__, e)
            revisit.fault()
            return {}
    sp = fast._ef.gradesep_spans(pts, starts, kinds, halves, cand, np.ascontiguousarray(z.reshape(-1, 8)), np.array(
        [SEP_M, SIDE_M, CLEAR_M, MIN_HALF_M, MIN_SIN, TOUCH_M, TURN_COS], np.float64))
    got = []
    for ln, s0, s1, how in sp:
        ln = int(ln)
        i, a, b = oi_l[ln], oa_l[ln], ob_l[ln]
        L = float(dnp.hypot(*np.diff(pts[starts[ln]:starts[ln + 1]], axis=0).T).sum())
        if i < 0 or L <= 0 or s1 - s0 <= 0:
            continue
        got.append((i, a + (b - a) * float(s0) / L, a + (b - a) * float(s1) / L, int(how)))
    ab = back([g[0] for g in got for _ in (0, 1)], [x for g in got for x in g[1:3]])
    for k, (i, _, _, how) in enumerate(got):
        fa, fbb = round(ab[2 * k], 6), round(ab[2 * k + 1], 6)
        out.setdefault(i, []).append((fa, fbb, "bridge"))
        why.append((i, fa, fbb, how))
    return _merged(feats, out, why)


def _merged(feats, out, why):
    """out with each row's ranges of one kind sorted and joined where they overlap; why kept for the probes."""
    for i, v in out.items():
        m = []
        for a, b, k in sorted(v, key=lambda r: (r[2], r[0], r[1])):
            if m and m[-1][2] == k and a <= m[-1][1]:
                m[-1][1] = max(m[-1][1], b)
            else:
                m.append([a, b, k])
        out[i] = [tuple(r) for r in m]
    feats.__dict__["_gradesep_why"] = why
    return out


def _underpasses(md, frame, pts, starts, kinds, groups):
    """keep per line (pts rows starts[n]..starts[n + 1]; kinds, groups arrays): False for a road's tunnel (kind 3)
    that is no underpass: none of the other ground lines crosses over it away from their ends, or the ground there
    stands UNDERPASS_COVER_M or more (roads.TUNNEL_OPEN_COVER for a tunnel of SHORT_ROAD_TUNNEL_M or longer: the whole
    tunnel, Overture splits one at every node, a 2.6 km motorway tunnel into 50 m pieces) over the ground PORTAL_OUT_M
    past its portals (a short tunnel through a hill with a road over it). OSM maps an underpass as the lower road's
    tunnel under a road on the ground; built as a tunnel, its vault and soil stood over the motorway on top (the A7 at
    Brackel and at Schuby, GitHub #228 / #243). A longer one is an underpass only in a cutting the DEM shows: the ground
    of the line over it SEP_M higher either side of a crossing (CUT_SIDE_M along it), Highway 3 at Hameenlinna (GitHub
    #1009); a covered tunnel on a flat or coarse DEM is no underpass, or every street over it got a humped bridge.
    earthfast.gradesep_underpasses (the DEM read here, once)."""
    def ground(x, y):
        la, lo, _ = frame.enu_to_geodetic(x, y, 0.0)
        return np.asarray(_dem(md).sample(np.asarray(la), np.asarray(lo), DEM_ZOOM), np.float64)
    fast.require(238 if JOINED_ENDS else 169, "gradesep_underpasses")
    return np.asarray(fast._ef.gradesep_underpasses(
        np.ascontiguousarray(pts, np.float64).reshape(-1, 2), np.ascontiguousarray(starts, np.int64),
        np.ascontiguousarray(kinds, np.int64), np.ascontiguousarray(groups, np.int64),
        [TOUCH_M, END_M, PORTAL_OUT_M, SHORT_ROAD_TUNNEL_M, UNDERPASS_COVER_M, roads.TUNNEL_OPEN_COVER, SEP_M]
        + ([1.0] if JOINED_ENDS else []), list(CUT_SIDE_M), ground), bool)


def _under_raceways(frame, lays, pts, starts, kinds):
    """(n,) bool per line: a road's tunnel (kind 3) crossing under a raceway (racedig.ON: never an underpass, whatever
    else crosses over it: dug under the track, its surface kept; GitHub #1352, Daytona's infield tunnel opened to the
    ground across the oval). The raceways by the map's own bridge / tunnel tags (roads.quick_ground_parts: their level
    ranges are this module's own). Pure."""
    out = np.zeros(len(kinds), bool)
    tun = np.flatnonzero(np.asarray(kinds) == 3)
    if not len(tun):
        return out
    races, seen = [], set()
    for f in lays:
        if "class" not in f.attrs:
            continue
        cls = f.attrs["class"]
        for i in range(len(f)):
            fid = str(f.ids[i])
            if str(cls[i]) != "raceway" or fid in seen:
                continue
            seen.add(fid)
            for ring in roads.quick_ground_parts(f, i):
                e, n, _ = frame.geodetic_to_enu(np.asarray(ring)[:, 1], np.asarray(ring)[:, 0], 0.0)
                if len(ring) >= 2:
                    races.append(np.stack([np.asarray(e, np.float64), np.asarray(n, np.float64)], axis=1))
    if not races:
        return out
    lines = [np.asarray(pts[starts[t]:starts[t + 1]], np.float64).reshape(-1, 2) for t in tun.tolist()]
    for t, cr in zip(tun.tolist(), roads._crossings_by(races, lines)):
        out[t] = bool(cr)
    return out


def _dem(md):
    d = getattr(md, "dem", None)
    if d is None:
        import dem as demmod
        d = md.dem = demmod.Dem(os.path.join(md.cache_dir, "dem"), fetcher=md.fetcher)
    return d
