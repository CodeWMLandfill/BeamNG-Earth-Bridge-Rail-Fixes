"""Oil wells for the pump jacks (the mod's pumpjacks.lua; the user, 2026-10-26: matching props for the pump jack sound):
OpenStreetMap's man_made=petroleum_well / pumping_rig points, built once by tools/build_oilwells.py into oil_wells.npz
beside the modules (ODbL, (c) OpenStreetMap contributors; Overture has no well class). A well gets a pump jack unless
it is a gas well (substance=gas) or tagged pump=no; closed ones (an end_date, disused / abandoned) are left out of the
file. Rows per road tile [x, y, z, yaw] in the anchor frame (z: the ground; yaw degrees counter-clockwise from +x,
hashed from the position)."""
import os
import threading

import numpy as np

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oil_wells.npz")
GAS, NO_PUMP = 1, 2         # flags (tools/build_oilwells.py)
SCALE = 1e6                 # lat / lon stored as int32 millionths of a degree, sorted by lat

_data = None
_lock = threading.Lock()


def _load():
    global _data
    with _lock:
        if _data is None:
            if not os.path.exists(PATH):
                _data = (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.uint8))
            else:
                with np.load(PATH, allow_pickle=False) as f:
                    _data = (f["lat"], f["lon"], f["flags"])
        return _data


def near(la0, lo0, la1, lo1):
    """(lat, lon) degrees of the pump jack wells in the box."""
    lat, lon, flags = _load()
    i0, i1 = np.searchsorted(lat, [int(la0 * SCALE), int(la1 * SCALE) + 1])
    a, o, fl = lat[i0:i1], lon[i0:i1], flags[i0:i1]
    sel = (o >= int(lo0 * SCALE)) & (o <= int(lo1 * SCALE)) & ((fl & (GAS | NO_PUMP)) == 0)
    return a[sel] / SCALE, o[sel] / SCALE


def _blocked_by_decks(e, n, z, decks, pad=2.0, clear_m=7.5):
    """True for pump-jack points (e, n, z) inside a bridge deck footprint without full overhead clearance."""
    blocked = np.zeros(len(e), dtype=bool)
    pts = np.column_stack((e, n))
    for deck in decks:
        if isinstance(deck, dict):
            if not deck.get("deck", True) or len(deck.get("n", ())) < 2:
                continue
            line = np.asarray(deck["n"], np.float64)
            hw = 0.5 * float(deck.get("w", 0.0))
        else:
            line, hw = np.asarray(deck[0], np.float64), float(deck[1])
            if len(line) < 2:
                continue
        ab = np.diff(line[:, :2], axis=0)
        l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
        t = np.clip(((pts[:, None, :] - line[None, :-1, :2]) * ab[None, :, :]).sum(axis=2) / l2[None, :], 0.0, 1.0)
        proj = line[None, :-1, :2] + t[:, :, None] * ab[None, :, :]
        d = np.hypot(proj[:, :, 0] - pts[:, None, 0], proj[:, :, 1] - pts[:, None, 1])
        j = np.argmin(d, axis=1)
        rr = np.arange(len(pts))
        hit = d[rr, j] < (hw + pad)
        if hit.any() and line.shape[1] >= 3 and np.any(line[:, 2] != 0.0):
            zd = line[j, 2] + t[rr, j] * (line[j + 1, 2] - line[j, 2])
            hit &= (zd - z) < clear_m
        blocked |= hit
    return blocked


def tile_wells(frame, tx, ty, elev, decks=()):
    """The rows of road tile (tx, ty)'s pump jacks; elev(lat, lon): the ground (the tile's graded one)."""
    import buildings
    import roads
    box = roads.tile_bbox(tx, ty)
    x0, y0, x1, y1 = box
    la, lo, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1], np.float64), np.array([y0, y0, y1, y1], np.float64),
                                      np.zeros(4))
    wla, wlo = near(float(np.min(la)), float(np.min(lo)), float(np.max(la)), float(np.max(lo)))
    if len(wla) == 0:
        return []
    e, n, _ = frame.geodetic_to_enu(wla, wlo, np.zeros(len(wla)))
    e, n = np.asarray(e), np.asarray(n)
    keep = roads.box_owns(box, e, n)
    if not keep.any():
        return []
    wla, wlo, e, n = wla[keep], wlo[keep], e[keep], n[keep]
    _, _, z = frame.geodetic_to_enu(wla, wlo, np.asarray(elev(wla, wlo), np.float64))
    z = np.asarray(z, np.float64)
    fin = np.isfinite(z)
    if not fin.any():
        return []
    wla, wlo, e, n, z = wla[fin], wlo[fin], e[fin], n[fin], z[fin]
    if decks:
        ok = ~_blocked_by_decks(e, n, z, decks)
        if not ok.any():
            return []
        wla, wlo, e, n, z = wla[ok], wlo[ok], e[ok], n[ok], z[ok]
    out = []
    for a, b, c, la_, lo_ in zip(e, n, z, wla, wlo):
        yaw = buildings._hash01(int(round(la_ * SCALE)), int(round(lo_ * SCALE)), 7) * 360.0
        out.append([round(float(a), 2), round(float(b), 2), round(float(c), 2), round(float(yaw), 1)])
    return out
