"""V3 deck tile adapter. Profiles and bearing depths come from BridgeProfiles.
The native selector separates the structural levels. lane_surface supplies the
same lane faces, nose geometry and markings as a ground tile."""
import numpy as np

import dnp
import fast
import roadsurf3


def _halfplane_quad(pt, n_in, radius=1e4):
    """Build a convex quad covering half-plane (q - pt) . n_in >= 0."""
    n = np.asarray(n_in, np.float64)
    n = n / max(float(dnp.hypot(n[0], n[1])), 1e-12)
    t = np.array([-n[1], n[0]], np.float64)
    p0 = np.asarray(pt, np.float64)
    return np.array([
        p0 - t * radius,
        p0 + n * radius - t * radius,
        p0 + n * radius + t * radius,
        p0 + t * radius,
    ], np.float64)


def _clip_line_halfplane(xy, pt, n_in):
    """Clip 2D polyline against half-plane (q - pt) . n_in >= -1e-6; returns [(seg_xy, trim_start_m)]."""
    if len(xy) < 2:
        return []
    n = np.asarray(n_in, np.float64)
    d = (xy - pt) @ n
    cum = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(xy, axis=0).T))]
    segs, cur, start_s = [], [], 0.0
    for i in range(len(xy) - 1):
        d0, d1 = float(d[i]), float(d[i + 1])
        q0, q1 = xy[i], xy[i + 1]
        in0, in1 = d0 >= -1e-6, d1 >= -1e-6
        if in0 and in1:
            if not cur:
                cur.append(q0.copy())
                start_s = float(cum[i])
            cur.append(q1.copy())
        elif in0:
            if not cur:
                cur.append(q0.copy())
                start_s = float(cum[i])
            alpha = d0 / (d0 - d1) if abs(d0 - d1) > 1e-12 else 0.5
            cur.append(q0 + alpha * (q1 - q0))
            if len(cur) >= 2:
                segs.append((np.array(cur, np.float64), start_s))
            cur = []
        elif in1:
            alpha = d0 / (d0 - d1) if abs(d0 - d1) > 1e-12 else 0.5
            start_s = float(cum[i] + alpha * (cum[i + 1] - cum[i]))
            cur = [q0 + alpha * (q1 - q0), q1.copy()]
    if len(cur) >= 2:
        segs.append((np.array(cur, np.float64), start_s))
    return segs


def _piece_abutment_planes(ev_members, ext_lo_pt, ext_hi_pt):
    """Half-planes (pt, unit_n_inward) bounding an extended event to its deck slab abutments."""
    if not ev_members:
        return []
    pts_ev = np.vstack([pr[:, :2] for _, _, pr in ev_members])
    planes = []
    for end_pt in (ext_lo_pt, ext_hi_pt):
        if end_pt is None:
            continue
        ends = []
        for _fid, _sp, pr in ev_members:
            if len(pr) < 2:
                continue
            d0 = float(dnp.hypot(*(pr[0, :2] - end_pt)))
            d1 = float(dnp.hypot(*(pr[-1, :2] - end_pt)))
            at, inner = (0, 1) if d0 <= d1 else (-1, -2)
            if min(d0, d1) > 20.0:
                continue
            mid, ax = pr[at, :2], pr[at, 3:5]
            n = np.array([-ax[1], ax[0]], np.float64)
            n_norm = float(dnp.hypot(n[0], n[1]))
            if n_norm <= 1e-9:
                n = pr[inner, :2] - mid
                n_norm = float(dnp.hypot(n[0], n[1]))
            if n_norm <= 1e-9:
                continue
            n /= n_norm
            if float(np.dot(pr[inner, :2] - mid, n)) < 0.0:
                n = -n
            ends.append((mid, ax, n, pr[inner, :2] - mid))
        for mid, _ax, n, _ in ends:
            if float(((pts_ev - mid) @ n).min()) >= -0.25:
                planes.append((mid, n))
        if len(ends) >= 2:
            for i in range(len(ends)):
                for j in range(i + 1, len(ends)):
                    m1, ax1, n1, _ = ends[i]
                    m2, ax2, n2, _ = ends[j]
                    if float(dnp.hypot(*(m1 - m2))) < 2.0:
                        continue
                    for s1 in (-1.0, 1.0):
                        for s2 in (-1.0, 1.0):
                            c1, c2 = m1 + s1 * ax1, m2 + s2 * ax2
                            v_c = c2 - c1
                            v_l = float(dnp.hypot(v_c[0], v_c[1]))
                            if v_l < 1.5:
                                continue
                            nc = np.array([-v_c[1] / v_l, v_c[0] / v_l], np.float64)
                            if float(np.dot(n1 + n2, nc)) < 0.0:
                                nc = -nc
                            if float(((pts_ev - c1) @ nc).min()) >= -0.25:
                                planes.append((c1, nc))
    return planes


def _to_row4(xy):
    """Convert 2D polyline (k, 2) to lane_surface 4-column rows [x, y, nx, ny]."""
    d = np.gradient(xy, axis=0)
    length = np.hypot(d[:, 0], d[:, 1])
    length = np.where(length > 1e-9, length, 1.0)
    return np.c_[xy, -d[:, 1] / length, d[:, 0] / length]


def assembly(parts, events, exact, depths, country, frame=None, cell_fn=None):
    import roadmesh
    import roads
    ef = fast._ef
    profiles = [p for _, _, p, _ in parts]
    widths = [float(sp.width) for _, sp, _, _ in parts]
    by_id = {roadsurf3._base(fid): sp for fid, sp, _, _ in parts}
    rows_xy = ef.deck_slab_rows(profiles, widths, roadmesh.PARAPET_W)
    roads_ = [(fid, sp, row.reshape(-1, 4)) for (fid, sp, _, _), row in zip(parts, rows_xy)]
    margin = max(widths) + roadsurf3.END_EXT_M
    lo, hi = np.asarray(exact[:2]) - margin, np.asarray(exact[2:]) + margin

    specs_all, ground_all = {}, []
    if frame is not None and cell_fn is not None and events:
        specs_all, ground_all, _ = roadsurf3.tile_roads(
            frame, (float(lo[0]) - 110.0, float(lo[1]) - 110.0, float(hi[0]) + 110.0, float(hi[1]) + 110.0), cell_fn)
    by_id_ext = dict(specs_all)
    by_id_ext.update(by_id)
    ground_by_fid = {}
    for gfid, gsp, gxy in ground_all:
        if len(gxy) >= 2:
            ground_by_fid.setdefault(roadsurf3._base(gfid), []).append((gfid, gsp, gxy))

    supported = []
    piece_planes = {}
    ext_fids = set()
    ext_max = 0.0
    for ev, rows, t in events:
        ids = [roadsurf3._base(s) for s in ev["segs"]]
        ev_members = [(fid, sp, p) for fid, sp, p, _ in parts if roadsurf3._base(fid) in ids]
        main = [p for fid, _, p, _ in parts if roadsurf3._base(fid) in ids[:2]]
        if not main or (ev["kind"] in ("merge", "diverge") and (
                len(ids) < 3 or (ids[2] not in by_id and not (ev_members and ids[2] in by_id_ext)))):
            continue
        pick = ef.deck_event_rows(rows, t, main).reshape(-1, 3 + t.shape[1])
        if len(pick) < 3:
            continue
        s0, s1 = float(pick[0, 0]), float(pick[-1, 0])
        ext_lo = ext_hi = 0.0
        ext_lo_pt = ext_hi_pt = None
        if ev_members and ground_by_fid:
            my_ends = np.vstack([p[[0, -1], :2] for _, _, p in ev_members])
            has_adj_lo = any(
                min(float(dnp.hypot(*(gxy[0] - pick[0, 1:3]))),
                    float(dnp.hypot(*(gxy[-1] - pick[0, 1:3])))) < 6.0
                for sid in ids for _, _, gxy in ground_by_fid.get(sid, ())
            )
            has_adj_hi = any(
                min(float(dnp.hypot(*(gxy[0] - pick[-1, 1:3]))),
                    float(dnp.hypot(*(gxy[-1] - pick[-1, 1:3])))) < 6.0
                for sid in ids for _, _, gxy in ground_by_fid.get(sid, ())
            )
            if has_adj_lo and float(dnp.hypot(*(pick[0, 1:3] - my_ends).T).min()) < 8.0:
                ext_lo = 90.0
                ext_lo_pt = pick[0, 1:3].copy()
            if has_adj_hi and float(dnp.hypot(*(pick[-1, 1:3] - my_ends).T).min()) < 8.0:
                ext_hi = 90.0
                ext_hi_pt = pick[-1, 1:3].copy()
        if ext_lo > 0.0 or ext_hi > 0.0:
            m_s = (rows[:, 0] >= s0 - ext_lo) & (rows[:, 0] <= s1 + ext_hi)
            r_use, t_use = rows[m_s], t[m_s]
            ext_fids.update(ids)
            ext_max = max(ext_max, ext_lo, ext_hi)
            pc_idx = len(supported)
            piece_planes[pc_idx] = _piece_abutment_planes(ev_members, ext_lo_pt, ext_hi_pt)
        else:
            r_use, t_use = pick[:, :3], pick[:, 3:]
        if len(r_use) >= 3:
            supported.append((ev, r_use, t_use))

    ext_roads = list(roads_)
    if ext_fids and ground_by_fid:
        deck_ends = np.vstack([p[[0, -1], :2] for p in profiles])
        for bf in sorted(ext_fids):
            for gfid, gsp, gxy in ground_by_fid.get(bf, ()):
                if min(float(dnp.hypot(*(gxy[0] - deck_ends).T).min()),
                       float(dnp.hypot(*(gxy[-1] - deck_ends).T).min())) < 6.0:
                    ext_roads.append((gfid, gsp, _to_row4(gxy)))

    # Mesh past the tile so the free-edge walk never sees the tile cut.
    mesh_lo, mesh_hi = lo - ext_max, hi + ext_max
    got = roadsurf3._mesh_surface((*mesh_lo, *mesh_hi), country, supported, by_id_ext, ext_roads, [])
    m = got["mesh"]
    v, tri, owner_raw = m["v"], m["tri"], m["owner"]
    keep_tri_mask = (owner_raw >= 0) | (-1 - owner_raw < len(parts))
    tri = tri[keep_tri_mask]
    owner_raw = owner_raw[keep_tri_mask]
    if not len(tri):
        return None

    # Clip extended event pieces strictly back to their deck abutment boundaries.
    if piece_planes:
        v_parts = [v]
        uv_parts = [m["uv"]]
        z_parts = [ef.deck_surface_z(v, profiles, widths)]
        tri_parts = []
        own_parts = []
        base_mask = np.ones(len(tri), dtype=bool)
        v_off = len(v)
        for pc_idx, planes in piece_planes.items():
            sel_pc = owner_raw == pc_idx
            if not sel_pc.any() or not planes:
                continue
            base_mask &= ~sel_pc
            xyz_p = np.c_[v, z_parts[0]]
            uv_p = m["uv"]
            tri_p = tri[sel_pc]
            for pt_hp, n_hp in planes:
                if not len(tri_p):
                    break
                xyz_p, uv_p, tri_p, _ = ef.clip_tris_convex(
                    xyz_p, uv_p, tri_p, _halfplane_quad(pt_hp, n_hp), True)
            if len(tri_p):
                v_parts.append(xyz_p[:, :2])
                uv_parts.append(uv_p)
                z_parts.append(xyz_p[:, 2])
                tri_parts.append(tri_p + v_off)
                own_parts.append(np.full(len(tri_p), pc_idx, np.int64))
                v_off += len(xyz_p)
        v = np.vstack(v_parts)
        uv_all = np.vstack(uv_parts)
        z = np.concatenate(z_parts)
        tri = np.vstack([tri[base_mask], *tri_parts]) if tri_parts else tri[base_mask]
        owner_raw = np.concatenate([owner_raw[base_mask], *own_parts]) if own_parts else owner_raw[base_mask]
    else:
        uv_all = m["uv"]
        z = ef.deck_surface_z(v, profiles, widths)

    if not len(tri):
        return None
    x0, y0, x1, y1 = exact
    quad = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], np.float64)
    xyz, uv, clipped, src = ef.clip_tris_convex(np.c_[v, z], uv_all, tri, quad, True)
    face_owner = owner_raw[src]
    groups = {}
    for owner in np.unique(face_owner):
        if owner < 0:
            fid, spec = parts[-1 - owner][:2]
        else:
            event, spec = got["pieces"][owner]
            fid = roadsurf3._base(event["segs"][1])
        look = roads._deck_look(spec)
        depth = depths(fid) if depths is not None else None
        material = (look["m"], look["tl"], look["p"], depth or roads.DECK_FULL_DEPTH)
        groups.setdefault(material, []).append(owner)
    chunks = []
    for (mat, tl, priority, depth), owners in groups.items():
        triangles = clipped[np.isin(face_owner, owners)]
        chunk = roadsurf3._tri_chunk(xyz[:, :2], uv, triangles, mat, tl, priority, "base")
        chunk.update(fixed=True, deck_z=xyz[np.unique(triangles), 2], deck_depth=depth)
        chunks.append(chunk)
    # Physical end lines and tile cuts carry no barrier. Clip each run only
    # after walking the free boundary of the complete deck.
    data, offsets = ef.deck_surface_edges(v, tri, profiles, widths)
    data = data.reshape(-1, 5)
    runs = []
    for a, b in zip(offsets, offsets[1:]):
        full = data[a:b]
        ends = full[[0, -1], :2].tolist()
        for r in roads.clip_polyline(full, *exact):
            runs.append(dict(edge=r[:, :2], z=r[:, 2], out=r[:, 3:5], mid=r[:, :2],
                             inner=r[:, :2] - r[:, 3:5] * roadmesh.PARAPET_W,
                             line=r[:, :2] - r[:, 3:5] * (roadmesh.PARAPET_W * 0.5),
                             ends=ends, nose=False, v=None))
    if chunks:
        chunks[0]["deck_runs"] = runs
    marks = []
    if got["kept"]:
        clipped_lines = []
        for name, xy, phase, piece_k in got["lines"]:
            planes = piece_planes.get(piece_k)
            if not planes:
                clipped_lines.append((name, xy, phase, piece_k))
                continue
            segs = [(xy, float(phase))]
            for pt_hp, n_hp in planes:
                nxt = []
                for s_xy, s_ph in segs:
                    for sub_xy, trim_s in _clip_line_halfplane(s_xy, pt_hp, n_hp):
                        nxt.append((sub_xy, s_ph + trim_s))
                segs = nxt
                if not segs:
                    break
            for s_xy, s_ph in segs:
                clipped_lines.append((name, s_xy, s_ph, piece_k))
        paint = dict(got, lines=clipped_lines, mesh=dict(m, tri=np.empty((0, 3), np.int64)))
        for ch in roadsurf3.surface_chunks(paint, exact, country, parts[0][3]):
            p = np.asarray(ch["n"], np.float64)
            p[:, 2] = ef.deck_surface_z(p[:, :2], profiles, widths)
            marks.append(dict(ch, fixed=True, n=p.tolist()))
    return chunks + marks, got["cut"], got["cut_wide"]


def _profile(part, shape, widths=None):
    """Pass the existing ribbon's actual (possibly skewed or banked) cross-sections to lane_surface."""
    import roadmesh
    import roads
    fid, spec, p, lon = part
    ch = dict(roads._deck_look(spec), n=p, w=spec.width, deck=True, fixed=True, kr=True)
    if widths is not None:
        ch["ws"] = widths
    if shape:
        roads._deck_shape_ends(ch, p, shape, False)
    left, right, _, _, _, z = roadmesh.ribbons([ch])[0]
    mid = (left + right) * 0.5
    axis = (left - right) * 0.5
    dz = np.zeros_like(z)
    if shape and shape.get("bank") is not None:
        bank, _ = roads._bank_on(p, shape["bank"], mid)
        dz = roadmesh.tilted(left, right, z, bank, left) - z
    profile = np.c_[mid, z, axis, dz]
    if roads._travel(spec) < 0:
        profile = profile[::-1].copy()
        profile[:, 3:] *= -1
    return fid, spec, profile, lon


def prepare(records, shapes, exact, context, depths, frame, country, cell_fn, memo=None, solved=None):
    import roads
    fast.require(553, "deck_surface_groups")
    walks, shift_of, width_of = context
    parts, eligible, sections, keys, spans, source, profiled = [], [], [], [], [], [], []
    # Two cells may supply the same part with millimetre differences in
    # its solved rows. Their iteration order changes across tile windows.
    def order(i):
        fid, sp, p, lon = records[i]
        return roads._sheet_key(fid, p), np.asarray(p, dtype="<f8").tobytes(), lon, repr(sp)
    ordered = sorted(range(len(records)), key=order)
    for i in ordered:
        fid, sp, p, lon = records[i]
        key = roads._sheet_key(fid, p)
        if keys and keys[-1] == key:
            continue
        keys.append(key)
        profiled.append(bool(solved and solved[i]))
        ok = sp.cls in roadsurf3.V3_CLASSES and sp.kind == "paved" and not walks.get(fid)
        source.append(p)
        w = None
        if ok:
            shift = shift_of(fid, p) if shift_of else None
            p = roads.offset_polyline(p, shift) if shift is not None else p
            w = width_of(fid, p) if width_of else None
        spans.append(w)
        parts.append((fid, sp, p, lon))
        sections.append(shapes[i] if shapes else None)
        eligible.append(bool(ok))
    widths = [part[1].width if w is None else float(max(w)) for part, w in zip(parts, spans)]
    groups = fast._ef.deck_surface_groups(source, widths, eligible, exact)
    offsets = {}
    for group in groups:
        if all(profiled[i] for i in group):
            offsets.update((i, ()) for i in group)
            continue
        corrections = fast._ef.deck_ramp_offsets(
            [source[i] for i in group], [parts[i][1].width for i in group], [bool(parts[i][1].link) for i in group])
        for i, dz in zip(group, corrections):
            if profiled[i]:
                offsets[i] = ()
                continue
            offsets[i] = dz
            if any(dz):
                fid, sp, p, lon = parts[i]
                p = p.copy()
                p[:, 2] += dz
                parts[i] = (fid, sp, p, lon)
    covered, out, skip = {}, [], []
    events = roadsurf3._tile_events(frame, exact, cell_fn, {} if memo is None else memo) if groups else []
    for group in groups:
        members = [_profile(parts[i], sections[i], spans[i]) for i in group]
        result = assembly(members, events, exact, depths, country, frame=frame, cell_fn=cell_fn)
        if result is None:
            continue
        chunks, cut, wide = result
        out.extend(chunks)
        for i in group:
            covered[keys[i]] = (group[0], cut, wide, offsets[i])
        if len(group) > 1:
            ends = [p[at, :3] for i in group for p in [source[i]] for at in (0, -1)]
            for j, q in enumerate(ends):
                if any(dnp.norm(q - u) < 0.01 for u in ends[:j]):
                    skip.append(q.tolist())
    return covered, out, skip
