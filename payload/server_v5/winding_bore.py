"""Pure-NumPy 2D Cross-Section Topological Winding-Number & Half-Space BSP Bore Solver.

Opt-in feature flag `BNE_WINDING_BORE=on` (default `off`; plancache suffix `.wb1`).
Translates promoted Research-Forge `beamearth-solver gen-014/global-p01`
(Elo `990.6`, `3W/1L`, `survive`):
  - Exact vectorized 2D generalized winding-number evaluation
    `W(q) = (1 / (2*pi)) * sum_e atan2((a_e - q) x (b_e - q), (a_e - q) . (b_e - q))`
    over oriented 2D transverse tunnel bore and portal cross-sections `(u, z)`.
  - Exact 2D half-space convex prism BSP tree (`HalfSpaceBSP2D`) representing
    overhead bridge deck soffit slabs, restored cut-and-cover lids, and higher
    stacked tunnel bores without `scipy` or external geometry dependencies.
  - Sub-millisecond deterministic classification (`classify_bore_cross_section`)
    and direct analytical repair (`recommended_vault_cap_z`, non-pinching
    `wall_lr` gauge clamping, stepped shared-twin haunch headroom lift, and
    self-looping hairpin / twin cross-section midline trim).
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Sequence

import numpy as np

ENV_KEY = "BNE_WINDING_BORE"
TWO_PI = 2.0 * math.pi
_ARCH_TRIG_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _arch_trig(n_arc: int) -> tuple[np.ndarray, np.ndarray]:
    got = _ARCH_TRIG_CACHE.get(n_arc)
    if got is None:
        thetas = np.linspace(0.0, math.pi, n_arc + 1, dtype=np.float64)
        got = (np.cos(thetas), np.sin(thetas))
        _ARCH_TRIG_CACHE[n_arc] = got
    return got


def is_on() -> bool:
    """Return True when `BNE_WINDING_BORE` is explicitly enabled."""
    val = os.environ.get(ENV_KEY, "off").strip().lower()
    return val in ("1", "on", "true", "yes")


def _closed_loop_segments(loop: np.ndarray | Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 2D polygon `(K, 2)` into non-degenerate edge start/end arrays `(a, b)`."""
    pts = np.asarray(loop, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("2D loop must have shape (K, 2) with K >= 3")
    if np.linalg.norm(pts[0] - pts[-1]) <= 1e-9:
        pts = pts[:-1]
    if len(pts) < 3:
        raise ValueError("2D loop has fewer than 3 distinct vertices")
    a = pts
    b = np.roll(pts, -1, axis=0)
    keep = np.linalg.norm(b - a, axis=1) > 1e-10
    return a[keep], b[keep]


def polygon_signed_area_2d(loop: np.ndarray | Sequence[Sequence[float]]) -> float:
    """Return signed 2D shoelace area (`> 0` for counter-clockwise orientation)."""
    a, b = _closed_loop_segments(loop)
    return 0.5 * float(np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]))


def orient_loop_2d(loop: np.ndarray | Sequence[Sequence[float]], *, ccw: bool = True) -> np.ndarray:
    """Ensure a 2D polygon loop is oriented CCW (`ccw=True`, +1) or CW (`ccw=False`, -1)."""
    pts = np.asarray(loop, dtype=np.float64)
    area = polygon_signed_area_2d(pts)
    if (ccw and area < 0.0) or ((not ccw) and area > 0.0):
        return pts[::-1].copy()
    return pts.copy()


def make_asymmetric_arch_loop_2d(
    center_u: float,
    floor_z: float,
    left_hw_m: float,
    right_hw_m: float,
    vault_height_m: float,
    *,
    spring_height_m: float | None = None,
    arch_segments: int = 12,
    ccw: bool = True,
) -> np.ndarray:
    """Construct a 2D transverse tunnel bore arch polygon `(u, z)` supporting asymmetric `wall_lr`.

    In transverse coordinates `(u, z)`, `+u` points toward the left wall (`+left_hw_m`)
    and `-u` points toward the right wall (`-right_hw_m`).
    """
    wl = float(left_hw_m)
    wr = float(right_hw_m)
    vh = float(vault_height_m)
    if wl <= 0.0 or wr <= 0.0 or vh <= 0.0:
        raise ValueError("left_hw_m, right_hw_m, and vault_height_m must be positive")
    sh = min(vh * 0.58, float(spring_height_m) if spring_height_m is not None else vh * 0.55)
    crown_rise = max(0.05, vh - sh)
    n_arc = max(4, int(arch_segments))
    cos_t, sin_t = _arch_trig(n_arc)
    mid_u = float(center_u) + 0.5 * (wl - wr)
    rad_u = 0.5 * (wl + wr)
    fz = float(floor_z)
    arr = np.empty((n_arc + 3, 2), dtype=np.float64)
    arr[0, 0] = float(center_u) - wr
    arr[0, 1] = fz
    arr[1, 0] = float(center_u) + wl
    arr[1, 1] = fz
    arr[2:, 0] = mid_u + rad_u * cos_t
    arr[2:, 1] = fz + sh + crown_rise * sin_t
    return arr if ccw else arr[::-1].copy()


def make_arch_bore_loop_2d(
    center_u: float,
    floor_z: float,
    half_width_m: float,
    vault_height_m: float,
    *,
    spring_height_m: float | None = None,
    arch_segments: int = 12,
    ccw: bool = True,
) -> np.ndarray:
    """Construct a symmetric 2D transverse tunnel bore arch polygon `(u, z)` oriented CCW."""
    hw = float(half_width_m)
    return make_asymmetric_arch_loop_2d(
        center_u,
        floor_z,
        hw,
        hw,
        vault_height_m,
        spring_height_m=spring_height_m,
        arch_segments=arch_segments,
        ccw=ccw,
    )


def winding_number_2d(
    query_pts: np.ndarray | Sequence[Sequence[float]],
    loops: Sequence[np.ndarray | Sequence[Sequence[float]]],
) -> np.ndarray:
    """Vectorized exact 2D generalized winding number summed across oriented `loops`.

    Returns float64 array `(N,)` where `W(q) ~= +1.0` inside a single CCW loop,
    `0.0` outside, `>= +2.0` inside untrimmed overlapping CCW loops, and `0.0`
    inside a CW hole subtracted from a CCW outer loop.
    """
    q = np.asarray(query_pts, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 2:
        raise ValueError("query_pts must have shape (N, 2)")
    if len(q) == 0 or not loops:
        return np.zeros(len(q), dtype=np.float64)

    seg_a_list: list[np.ndarray] = []
    seg_b_list: list[np.ndarray] = []
    for lp in loops:
        a, b = _closed_loop_segments(lp)
        if len(a):
            seg_a_list.append(a)
            seg_b_list.append(b)
    if not seg_a_list:
        return np.zeros(len(q), dtype=np.float64)

    seg_a = np.vstack(seg_a_list)
    seg_b = np.vstack(seg_b_list)
    va = seg_a[None, :, :] - q[:, None, :]
    vb = seg_b[None, :, :] - q[:, None, :]
    cross = va[:, :, 0] * vb[:, :, 1] - va[:, :, 1] * vb[:, :, 0]
    dot = va[:, :, 0] * vb[:, :, 0] + va[:, :, 1] * vb[:, :, 1]
    angles = np.arctan2(cross, dot)
    return np.sum(angles, axis=1) / TWO_PI


def convex_polygon_to_halfspaces_2d(
    poly: np.ndarray | Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a 2D convex polygon into outward unit half-spaces `n . x + d <= 0`."""
    ccw_poly = orient_loop_2d(poly, ccw=True)
    a, b = _closed_loop_segments(ccw_poly)
    edges = b - a
    lens = np.maximum(np.linalg.norm(edges, axis=1), 1e-12)
    normals = np.column_stack([edges[:, 1] / lens, -edges[:, 0] / lens])
    offsets = -np.sum(normals * a, axis=1)
    bmin = ccw_poly.min(axis=0)
    bmax = ccw_poly.max(axis=0)
    return normals, offsets, bmin, bmax


def make_box_prism_2d(u_min: float, u_max: float, z_min: float, z_max: float) -> np.ndarray:
    """Create a 2D CCW axis-aligned rectangle `(4, 2)` in transverse `(u, z)` space."""
    u0, u1 = float(min(u_min, u_max)), float(max(u_min, u_max))
    z0, z1 = float(min(z_min, z_max)), float(max(z_min, z_max))
    if u1 - u0 < 1e-4:
        u1 = u0 + 1e-4
    if z1 - z0 < 1e-4:
        z1 = z0 + 1e-4
    return np.array([[u0, z0], [u1, z0], [u1, z1], [u0, z1]], dtype=np.float64)


class HalfSpaceBSP2D:
    """Pure-NumPy 2D median-split BSP index over convex half-space obstacle prisms."""

    def __init__(
        self,
        convex_obstacles: Sequence[np.ndarray | Sequence[Sequence[float]]],
        *,
        leaf_size: int = 4,
    ) -> None:
        self.leaf_size = max(1, int(leaf_size))
        self.normals_list: list[np.ndarray] = []
        self.offsets_list: list[np.ndarray] = []
        mins: list[np.ndarray] = []
        maxs: list[np.ndarray] = []
        for poly in convex_obstacles:
            n_arr, d_arr, bmin, bmax = convex_polygon_to_halfspaces_2d(poly)
            self.normals_list.append(n_arr)
            self.offsets_list.append(d_arr)
            mins.append(bmin)
            maxs.append(bmax)

        self.n = len(self.normals_list)
        if self.n == 0:
            self.prim_min = np.zeros((0, 2), dtype=np.float64)
            self.prim_max = np.zeros((0, 2), dtype=np.float64)
            self.centers = np.zeros((0, 2), dtype=np.float64)
            self.order = np.zeros(0, dtype=np.int64)
            self.nodes: list[tuple[np.ndarray, np.ndarray, int, int, int, int]] = []
            return

        self.prim_min = np.asarray(mins, dtype=np.float64)
        self.prim_max = np.asarray(maxs, dtype=np.float64)
        self.centers = 0.5 * (self.prim_min + self.prim_max)

        idx_buf = np.arange(self.n, dtype=np.int64)
        nodes: list[list[Any]] = []

        def _build(start: int, count: int) -> int:
            nid = len(nodes)
            sub = idx_buf[start : start + count]
            bmin = self.prim_min[sub].min(axis=0)
            bmax = self.prim_max[sub].max(axis=0)
            nodes.append([bmin, bmax, -1, -1, start, count])
            if count <= self.leaf_size:
                return nid
            c_sub = self.centers[sub]
            spread = c_sub.max(axis=0) - c_sub.min(axis=0)
            axis = int(np.argmax(spread))
            if float(spread[axis]) <= 1e-9:
                return nid
            part = np.argsort(c_sub[:, axis], kind="mergesort")
            idx_buf[start : start + count] = sub[part]
            mid = count // 2
            left_id = _build(start, mid)
            right_id = _build(start + mid, count - mid)
            nodes[nid][2] = left_id
            nodes[nid][3] = right_id
            return nid

        _build(0, self.n)
        self.order = idx_buf
        self.nodes = [(n[0], n[1], int(n[2]), int(n[3]), int(n[4]), int(n[5])) for n in nodes]

    def query_signed_distance(
        self,
        query_pts: np.ndarray | Sequence[Sequence[float]],
        *,
        cull_margin_m: float = 2.0,
    ) -> np.ndarray:
        """Evaluate minimum convex half-space signed distance (`<= 0` inside obstacle)."""
        pts = np.asarray(query_pts, dtype=np.float64)
        q = len(pts)
        if q == 0:
            return np.zeros(0, dtype=np.float64)
        if self.n == 0:
            return np.full(q, float("inf"), dtype=np.float64)

        min_sd = np.full(q, float("inf"), dtype=np.float64)
        pad = max(0.25, float(cull_margin_m))
        stack: list[tuple[int, np.ndarray]] = [(0, np.arange(q, dtype=np.int64))]

        while stack:
            nid, active = stack.pop()
            if len(active) == 0:
                continue
            bmin, bmax, left_id, right_id, start, count = self.nodes[nid]
            p_sub = pts[active]
            near = (
                (p_sub[:, 0] >= bmin[0] - pad) & (p_sub[:, 0] <= bmax[0] + pad)
                & (p_sub[:, 1] >= bmin[1] - pad) & (p_sub[:, 1] <= bmax[1] + pad)
            )
            if not np.any(near):
                continue
            surv = active[near]
            if left_id < 0:
                p_leaf = pts[surv]
                for k in range(start, start + count):
                    oi = int(self.order[k])
                    sd_i = np.max(p_leaf @ self.normals_list[oi].T + self.offsets_list[oi][None, :], axis=1)
                    min_sd[surv] = np.minimum(min_sd[surv], sd_i)
            else:
                stack.append((right_id, surv))
                stack.append((left_id, surv))

        return min_sd


def classify_bore_cross_section(
    bore_specs: Sequence[dict[str, Any]],
    *,
    obstacle_prisms: Sequence[np.ndarray | Sequence[Sequence[float]]] = (),
    min_obstacle_clearance_m: float = 0.08,
    lateral_samples: int = 7,
    vertical_samples: int = 6,
) -> dict[str, Any]:
    """Classify a single-bore or multi-bore 2D cross-section via Winding Number + 2D BSP.

    Each entry in `bore_specs` requires:
      - ``loop``: `(K, 2)` 2D bore vault polygon `(u, z)`
      - ``center_u``: carriageway center lateral coordinate (m)
      - ``floor_z``: carriageway floor elevation (m)
      - ``half_width``: required clear carriageway half-width (m)
      - ``min_headroom``: required clear vertical headroom above `floor_z` (m)
    """
    t0 = time.perf_counter()
    if not bore_specs:
        return {"ok": False, "classification": "empty_cross_section", "elapsed_ms": 0.0}

    ccw_loops = [orient_loop_2d(bs["loop"], ccw=True) for bs in bore_specs]
    bsp = HalfSpaceBSP2D(obstacle_prisms)

    nu = max(3, int(lateral_samples))
    nz = max(3, int(vertical_samples))
    bore_reports: list[dict[str, Any]] = []
    any_pinched = False
    any_deck_intrusion = False
    any_untrimmed_overlap = False

    all_gauge_pts: list[np.ndarray] = []
    gauge_slices: list[tuple[int, int]] = []
    offset = 0
    for bs in bore_specs:
        cu = float(bs["center_u"])
        fz = float(bs["floor_z"])
        hw = float(bs["half_width"])
        mh = float(bs["min_headroom"])
        us = np.linspace(cu - hw * 0.96, cu + hw * 0.96, nu)
        zs = np.linspace(fz + 0.05, fz + mh * 0.98, nz)
        uu, zz = np.meshgrid(us, zs)
        g_pts = np.column_stack([uu.ravel(), zz.ravel()])
        all_gauge_pts.append(g_pts)
        gauge_slices.append((offset, offset + len(g_pts)))
        offset += len(g_pts)

    stacked_pts = np.vstack(all_gauge_pts)
    total_winding = winding_number_2d(stacked_pts, ccw_loops)
    min_obs_sd = bsp.query_signed_distance(
        stacked_pts, cull_margin_m=max(1.5, float(min_obstacle_clearance_m) + 1.0),
    )

    if len(ccw_loops) >= 2:
        probe_list: list[np.ndarray] = []
        for lp in ccw_loops:
            cen = lp.mean(axis=0)
            inward = cen[None, :] + 0.85 * (lp - cen[None, :])
            probe_list.append(inward)
        inward_pts = np.vstack(probe_list)
        w_inward = winding_number_2d(inward_pts, ccw_loops)
        if float(np.max(w_inward)) > 1.45:
            any_untrimmed_overlap = True

    for idx, bs in enumerate(bore_specs):
        s0, s1 = gauge_slices[idx]
        g_pts = stacked_pts[s0:s1]
        own_w = winding_number_2d(g_pts, [ccw_loops[idx]])
        sum_w = total_winding[s0:s1]
        obs_sd = min_obs_sd[s0:s1]

        pinched_count = int(np.sum(own_w < 0.5))
        overlap_count = int(np.sum(sum_w > 1.45))
        intruded_mask = obs_sd < float(min_obstacle_clearance_m)
        intrusion_count = int(np.sum(intruded_mask))

        lp_pts = ccw_loops[idx]
        fz = float(bs["floor_z"])
        crown_pts = lp_pts[lp_pts[:, 1] > fz + 0.5 * float(bs["min_headroom"])]
        crown_sd = (
            bsp.query_signed_distance(crown_pts, cull_margin_m=1.5)
            if len(crown_pts) and bsp.n > 0
            else np.full(len(crown_pts), float("inf"))
        )
        crown_intruded = crown_sd < float(min_obstacle_clearance_m)
        crown_intrusion_count = int(np.sum(crown_intruded))

        rec_vault_cap_z: float | None = None
        if intrusion_count > 0 or crown_intrusion_count > 0:
            any_deck_intrusion = True
            lp_u_min = float(lp_pts[:, 0].min())
            lp_u_max = float(lp_pts[:, 0].max())
            overlapping_bottoms: list[float] = []
            for oi in range(bsp.n):
                if float(bsp.prim_max[oi, 0]) >= lp_u_min - 0.35 and float(bsp.prim_min[oi, 0]) <= lp_u_max + 0.35:
                    if float(bsp.prim_min[oi, 1]) > fz + 1.0:
                        overlapping_bottoms.append(float(bsp.prim_min[oi, 1]))
            if overlapping_bottoms:
                rec_vault_cap_z = round(min(overlapping_bottoms) - float(min_obstacle_clearance_m) - 0.05, 4)

        if pinched_count > 0:
            any_pinched = True
        if overlap_count > 0:
            any_untrimmed_overlap = True

        bore_reports.append({
            "bore_index": idx,
            "gauge_samples": len(g_pts),
            "min_own_winding": round(float(np.min(own_w)), 4),
            "max_total_winding": round(float(np.max(sum_w)), 4),
            "min_obstacle_signed_distance_m": (
                round(float(np.min(obs_sd)), 4) if np.any(np.isfinite(obs_sd)) else None
            ),
            "pinched_gauge_samples": pinched_count,
            "overlap_gauge_samples": overlap_count,
            "obstacle_intrusion_samples": intrusion_count + crown_intrusion_count,
            "recommended_vault_cap_z": rec_vault_cap_z,
        })

    if any_deck_intrusion:
        cls_name = "stacked_deck_prism_intrusion"
        ok = False
    elif any_untrimmed_overlap:
        cls_name = "untrimmed_twin_or_hairpin_overlap"
        ok = False
    elif any_pinched:
        cls_name = "pinched_bore_envelope"
        ok = False
    else:
        cls_name = "valid_multi_bore" if len(bore_specs) > 1 else "valid_single_bore"
        ok = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": ok,
        "classification": cls_name,
        "bore_count": len(bore_specs),
        "obstacle_prism_count": bsp.n,
        "elapsed_ms": round(elapsed_ms, 4),
        "bores": bore_reports,
    }


def reconcile_lids(
    tunnels: Sequence[tuple[Any, ...]],
    lids: list[tuple[np.ndarray, np.ndarray, float]],
    *,
    z_at: Any = None,
    soil_m: float = 0.80,
    min_arch_clear_m: float = 3.40,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Validate and lift restored ground lids whose soil soffit pinches a tunnel or sibling twin bore.

    Uses `classify_bore_cross_section` (`HalfSpaceBSP2D` + `winding_number_2d`) in transverse
    bore coordinates `(u, z)` while keeping bank tie endpoints `z[0]` and `z[-1]` pinned.
    """
    if not tunnels or not lids:
        return lids

    tun_records: list[tuple[np.ndarray, np.ndarray | None, float, float, tuple[float, float, float, float]]] = []
    for item in tunnels:
        raw_t = np.asarray(item[0], dtype=np.float64)
        if len(raw_t) < 2:
            continue
        txy = raw_t[:, :2]
        tz = raw_t[:, 2].copy() if raw_t.shape[1] >= 3 else None
        thw = float(item[1])
        thm = float(item[2]) if len(item) > 2 else 0.0
        req_h = max(float(min_arch_clear_m), thm)
        box = (
            float(txy[:, 0].min()) - thw - 1.0,
            float(txy[:, 1].min()) - thw - 1.0,
            float(txy[:, 0].max()) + thw + 1.0,
            float(txy[:, 1].max()) + thw + 1.0,
        )
        tun_records.append((txy, tz, thw, req_h, box))

    if not tun_records:
        return lids

    lazy_floors: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _get_tunnel_floor(ti: int) -> tuple[np.ndarray, np.ndarray] | None:
        if ti in lazy_floors:
            return lazy_floors[ti]
        txy, tz, _thw, _req_h, _box = tun_records[ti]
        if tz is not None and np.isfinite(tz).all():
            lazy_floors[ti] = (txy, tz)
            return txy, tz
        if z_at is None:
            return None
        try:
            from roads import tunnel_sections
            d = np.hypot(*np.diff(txy, axis=0).T)
            s0 = np.r_[0.0, np.cumsum(d)]
            if float(s0[-1]) <= 0.0:
                return None
            n_step = max(2, int(math.ceil(float(s0[-1]) / 4.0)))
            s_t = np.linspace(0.0, float(s0[-1]), n_step + 1)
            pts_t = np.column_stack([np.interp(s_t, s0, txy[:, 0]), np.interp(s_t, s0, txy[:, 1])])
            g_t = np.asarray(z_at(pts_t), dtype=np.float64)
            if not np.isfinite(g_t).all():
                return None
            floor_t, _kinds = tunnel_sections(s_t, g_t)
            lazy_floors[ti] = (pts_t, np.asarray(floor_t, dtype=np.float64))
            return lazy_floors[ti]
        except Exception:
            return None

    updated: list[tuple[np.ndarray, np.ndarray, float]] = []
    for lid_xy_raw, lid_z_raw, lid_hw_raw in lids:
        lxy = np.asarray(lid_xy_raw, dtype=np.float64)
        lz = np.asarray(lid_z_raw, dtype=np.float64).copy()
        lhw = float(lid_hw_raw)
        if len(lxy) < 3 or len(lz) != len(lxy):
            updated.append((lid_xy_raw, lid_z_raw, lid_hw_raw))
            continue

        llo0, llo1 = float(lxy[:, 0].min()) - lhw, float(lxy[:, 1].min()) - lhw
        lhi0, lhi1 = float(lxy[:, 0].max()) + lhw, float(lxy[:, 1].max()) + lhw
        s_lid = np.r_[0.0, np.cumsum(np.hypot(*np.diff(lxy, axis=0).T))]
        tot_s = float(s_lid[-1])
        if tot_s <= 4.0:
            updated.append((lid_xy_raw, lid_z_raw, lid_hw_raw))
            continue

        lift_req = np.zeros(len(lxy), dtype=np.float64)
        for ti, (_txy0, _tz0, thw, req_h, tbox) in enumerate(tun_records):
            if lhi0 < tbox[0] or llo0 > tbox[2] or lhi1 < tbox[1] or llo1 > tbox[3]:
                continue
            tf = _get_tunnel_floor(ti)
            if tf is None:
                continue
            txy, tfloor = tf
            ta = txy[:-1]
            tab = np.diff(txy, axis=0)
            tl2 = np.maximum(np.sum(tab * tab, axis=1), 1e-12)
            tslen = np.sqrt(tl2)
            u_left = np.column_stack([-tab[:, 1] / tslen, tab[:, 0] / tslen])
            reach = thw + lhw + 0.50

            for ki in range(1, len(lxy) - 1):
                if float(s_lid[ki]) < 2.0 or (tot_s - float(s_lid[ki])) < 2.0:
                    continue
                pk = lxy[ki]
                tc = np.clip(np.sum((pk - ta) * tab, axis=1) / tl2, 0.0, 1.0)
                proj = ta + tc[:, None] * tab
                dd = np.hypot(pk[0] - proj[:, 0], pk[1] - proj[:, 1])
                kk = int(np.argmin(dd))
                if float(dd[kk]) > reach:
                    continue
                fz_k = float(tfloor[kk] + float(tc[kk]) * (tfloor[kk + 1] - tfloor[kk]))
                lat_u = float((pk[0] - proj[kk, 0]) * u_left[kk, 0] + (pk[1] - proj[kk, 1]) * u_left[kk, 1])
                soffit_z = float(lz[ki]) - float(soil_m)
                if soffit_z >= fz_k + req_h + 0.12:
                    continue

                bore_loop = make_arch_bore_loop_2d(0.0, fz_k, thw, req_h, arch_segments=10)
                lid_prism = make_box_prism_2d(lat_u - lhw, lat_u + lhw, soffit_z, float(lz[ki]) + 0.50)
                rep = classify_bore_cross_section(
                    [{
                        "loop": bore_loop,
                        "center_u": 0.0,
                        "floor_z": fz_k,
                        "half_width": max(0.5, thw - 0.15),
                        "min_headroom": req_h,
                    }],
                    obstacle_prisms=[lid_prism],
                    min_obstacle_clearance_m=0.06,
                    lateral_samples=5,
                    vertical_samples=4,
                )
                if rep["classification"] == "stacked_deck_prism_intrusion":
                    need_z = fz_k + req_h + float(soil_m) + 0.08
                    if need_z > float(lz[ki]) + lift_req[ki]:
                        lift_req[ki] = need_z - float(lz[ki])

        max_lift = float(np.max(lift_req))
        if max_lift > 1e-4:
            # Smoothly taper lift to 0.0 at both bank tie endpoints
            peak_idx = int(np.argmax(lift_req))
            s_peak = float(s_lid[peak_idx])
            span_l = max(s_peak, 2.0)
            span_r = max(tot_s - s_peak, 2.0)
            w_taper = np.where(
                s_lid <= s_peak,
                np.clip(s_lid / span_l, 0.0, 1.0),
                np.clip((tot_s - s_lid) / span_r, 0.0, 1.0),
            )
            w_taper[0] = 0.0
            w_taper[-1] = 0.0
            env_lift = np.maximum(lift_req, max_lift * w_taper)
            env_lift[0] = 0.0
            env_lift[-1] = 0.0
            lz = lz + env_lift
            updated.append((lxy, lz, lhw))
        else:
            updated.append((lid_xy_raw, lid_z_raw, lid_hw_raw))

    return updated


def _clone_tube_slice(
    chunk: dict[str, Any],
    a: int,
    b: int,
    p0_flag: bool,
    p1_flag: bool,
    th_new: float | None = None,
) -> dict[str, Any]:
    """Slice tunnel tube chunk `[a:b]` preserving `wall_lr`, `ws`, `portal_up`, and `cap_m`."""
    sub = dict(chunk)
    pts = np.asarray(chunk["n"], dtype=np.float64)[a:b]
    sub["n"] = pts.tolist()
    if chunk.get("wall_lr") is not None and len(chunk["wall_lr"]) == len(chunk["n"]):
        sub["wall_lr"] = [list(r) for r in chunk["wall_lr"][a:b]]
    if chunk.get("ws") is not None and len(chunk["ws"]) == len(chunk["n"]):
        sub["ws"] = list(chunk["ws"][a:b])
    sub["portal"] = [bool(p0_flag), bool(p1_flag)]
    if chunk.get("portal_up") is not None:
        pu = chunk["portal_up"]
        sub["portal_up"] = [pu[0] if a == 0 else None, pu[1] if b == len(chunk["n"]) else None]
    if chunk.get("cap_m") is not None:
        cm = chunk["cap_m"]
        sub["cap_m"] = [cm[0] if a == 0 else None, cm[1] if b == len(chunk["n"]) else None]
    if th_new is not None:
        sub["tunnel_h"] = round(float(th_new), 3)
    return sub


def reconcile_portal_chunks(
    roads: Any,
    chunks: list[dict[str, Any]],
    parts: Sequence[Any] | None = None,
    *,
    default_th: float = 6.8,
    shoulder: float = 1.0,
) -> list[dict[str, Any]]:
    """Run 2D Winding-Number + Half-Space BSP cross-section verification and repair over tunnel tubes.

    Repairs four topological cross-section defects in sub-millisecond time per cell:
      1. Over-trimmed `wall_lr` pinching into the bore's own carriageway clearance gauge.
      2. Self-looping hairpin / U-turn bore wall overlaps (`W_sum > 1.45` across opposite legs).
      3. Stepped shared-twin carriageway floors whose upper clearance prism is pinched by a low haunch.
      4. Overhead fixed bridge deck soffit slabs intruding into the upper bore crown
         (`stacked_deck_prism_intrusion` -> `recommended_vault_cap_z`).
    """
    if not chunks:
        return chunks

    walk_cls = getattr(roads, "WALK_TUNNEL_CLASSES", ()) if roads is not None else ()
    tunnel_road_fn = getattr(roads, "_tunnel_road", None) if roads is not None else None

    def _rid(fid_val: Any) -> Any:
        if fid_val is None or tunnel_road_fn is None:
            return fid_val
        try:
            return tunnel_road_fn(fid_val)
        except Exception:
            return fid_val

    tube_indices: list[int] = []
    twin_floors: list[tuple[Any, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    overhead_decks: list[tuple[Any, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    seen_deck_sigs: set[tuple[float, float, float, int]] = set()

    if parts:
        for pfid, psp, pxy, pz, _plon in parts:
            arr_p = np.asarray(pxy, dtype=np.float64)
            zar_p = np.asarray(pz, dtype=np.float64).reshape(-1)
            if arr_p.ndim == 2 and arr_p.shape[1] >= 2 and len(arr_p) >= 2 and len(zar_p) == len(arr_p):
                arr_p2 = arr_p[:, :2]
                hp_p = 0.5 * float(getattr(psp, "width", 3.0) or 3.0) + 0.25
                sig_p = (round(float(arr_p2[0, 0]), 1), round(float(arr_p2[0, 1]), 1), round(float(arr_p2[-1, 0]), 1), len(arr_p2))
                seen_deck_sigs.add(sig_p)
                overhead_decks.append((_rid(pfid), hp_p, arr_p2, zar_p, arr_p2.min(axis=0) - hp_p, arr_p2.max(axis=0) + hp_p))

    for idx, ch in enumerate(chunks):
        n_raw = ch.get("n")
        if not n_raw or len(n_raw) < 2:
            continue
        if ch.get("tunnel") and not ch.get("no_tube"):
            tube_indices.append(idx)
        elif ch.get("tunnel") and ch.get("deck") and not ch.get("surface_ref"):
            pts = np.asarray(n_raw, dtype=np.float64)
            if pts.ndim == 2 and pts.shape[1] >= 3:
                arr, zar = pts[:, :2], pts[:, 2]
                hp = 0.5 * float(ch.get("w") or 3.0)
                rid_ch = _rid(ch.get("fid"))
                if ch.get("no_tube") and ch.get("cls") not in walk_cls:
                    twin_floors.append((rid_ch, hp, arr, zar, arr.min(axis=0), arr.max(axis=0)))
                sig_d = (round(float(arr[0, 0]), 1), round(float(arr[0, 1]), 1), round(float(arr[-1, 0]), 1), len(arr))
                if sig_d not in seen_deck_sigs:
                    seen_deck_sigs.add(sig_d)
                    hp_ov = hp + 0.25
                    overhead_decks.append((rid_ch, hp_ov, arr, zar, arr.min(axis=0) - hp_ov, arr.max(axis=0) + hp_ov))
        elif (
            not ch.get("tunnel")
            and ch.get("deck")
            and ch.get("fixed")
            and not ch.get("surface_ref")
        ):
            pts_b = np.asarray(n_raw, dtype=np.float64)
            if pts_b.ndim == 2 and pts_b.shape[1] >= 3:
                arr_b, zar_b = pts_b[:, :2], pts_b[:, 2]
                hp_b = 0.5 * float(ch.get("w") or 7.0) + 0.35
                overhead_decks.append((None, hp_b, arr_b, zar_b, arr_b.min(axis=0) - hp_b, arr_b.max(axis=0) + hp_b))

    if not tube_indices:
        return chunks

    replacements: dict[int, list[dict[str, Any]]] = {}

    for idx_c in tube_indices:
        c = chunks[idx_c]
        pts = np.asarray(c["n"], dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 2:
            continue
        xy, z = pts[:, :2], pts[:, 2]
        w_carr = float(c.get("w") or 7.0)
        half_carr = 0.5 * w_carr
        min_wall_hw = half_carr + 0.05
        hw = half_carr + float(shoulder)
        th = float(c.get("tunnel_h") or default_th)

        has_wlr = c.get("wall_lr") is not None and len(c["wall_lr"]) == len(xy)
        wlr = np.asarray(c["wall_lr"], dtype=np.float64).copy() if has_wlr else None
        wlr_changed = False

        # Pass 1: Non-pinching wall_lr gauge check via 2D winding number
        if wlr is not None and (float(np.min(wlr[:, 0])) < min_wall_hw - 1e-4 or float(np.min(wlr[:, 1])) < min_wall_hw - 1e-4):
            ri_min = int(np.argmin(np.minimum(wlr[:, 0], wlr[:, 1])))
            wl_test = max(0.25, float(wlr[ri_min, 0]))
            wr_test = max(0.25, float(wlr[ri_min, 1]))
            loop_test = make_asymmetric_arch_loop_2d(0.0, float(z[ri_min]), wl_test, wr_test, th, arch_segments=10)
            rep_pinch = classify_bore_cross_section(
                [{
                    "loop": loop_test,
                    "center_u": 0.0,
                    "floor_z": float(z[ri_min]),
                    "half_width": min_wall_hw,
                    "min_headroom": min(3.25, 0.75 * th),
                }],
                lateral_samples=5,
                vertical_samples=4,
            )
            if rep_pinch["classification"] == "pinched_bore_envelope":
                wlr[:, 0] = np.maximum(wlr[:, 0], min_wall_hw)
                wlr[:, 1] = np.maximum(wlr[:, 1], min_wall_hw)
                wlr_changed = True

        seg_d = np.hypot(*np.diff(xy, axis=0).T)
        s_c = np.r_[0.0, np.cumsum(seg_d)]
        tot_len = float(s_c[-1])
        if tot_len <= 0.5:
            if wlr_changed and wlr is not None:
                c["wall_lr"] = [[round(float(a), 3), round(float(b), 3)] for a, b in wlr]
            continue

        d_tan = np.gradient(xy, axis=0)
        d_tan /= np.maximum(np.hypot(*d_tan.T), 1e-9)[:, None]
        u_left = np.column_stack([-d_tan[:, 1], d_tan[:, 0]])

        # Pass 2: Self-looping hairpin / U-turn cross-section overlap trim via 2D winding sum
        chord_len = float(np.hypot(*(xy[-1] - xy[0])))
        min_loop_arc = max(10.0, 2.6 * hw)
        if tot_len >= max(22.0, 4.5 * hw) and chord_len < 0.85 * tot_len and len(xy) >= 5:
            eff_wlr = wlr if wlr is not None else np.full((len(xy), 2), hw, dtype=np.float64)
            trim_l = False
            trim_r = False
            sa = xy[:-1]
            sab = np.diff(xy, axis=0)
            sl2 = np.maximum(np.sum(sab * sab, axis=1), 1e-12)
            sslen = np.sqrt(sl2)
            stp = sab / np.maximum(sslen, 1e-9)[:, None]

            for ri in range(len(xy)):
                s_ri = float(s_c[ri])
                seg_arc_dist = np.minimum(np.abs(s_c[:-1] - s_ri), np.abs(s_c[1:] - s_ri))
                far_mask = seg_arc_dist >= min_loop_arc
                if not np.any(far_mask):
                    continue
                far_idx = np.flatnonzero(far_mask)
                p_ri = xy[ri]
                sa_f = sa[far_idx]
                sab_f = sab[far_idx]
                sl2_f = sl2[far_idx]
                tc = np.clip(np.sum((p_ri - sa_f) * sab_f, axis=1) / sl2_f, 0.0, 1.0)
                proj = sa_f + tc[:, None] * sab_f
                dd = np.hypot(p_ri[0] - proj[:, 0], p_ri[1] - proj[:, 1])
                k_rel = int(np.argmin(dd))
                d_min = float(dd[k_rel])
                kk = int(far_idx[k_rel])
                if d_min >= 2.0 * hw - 0.08 or d_min < half_carr + 0.35:
                    continue
                if abs(float(d_tan[ri, 0] * stp[kk, 0] + d_tan[ri, 1] * stp[kk, 1])) < 0.65:
                    continue
                z_other = float(z[kk] + float(tc[k_rel]) * (z[kk + 1] - z[kk]))
                if abs(z_other - float(z[ri])) > 2.0:
                    continue
                lat = float((proj[k_rel, 0] - p_ri[0]) * u_left[ri, 0] + (proj[k_rel, 1] - p_ri[1]) * u_left[ri, 1])
                wl_cur = float(eff_wlr[ri, 0])
                wr_cur = float(eff_wlr[ri, 1])
                loop_a = make_asymmetric_arch_loop_2d(0.0, float(z[ri]), wl_cur, wr_cur, th, arch_segments=10)
                loop_b = make_arch_bore_loop_2d(lat, z_other, hw, th, arch_segments=10)
                rep_ov = classify_bore_cross_section(
                    [
                        {
                            "loop": loop_a,
                            "center_u": 0.0,
                            "floor_z": float(z[ri]),
                            "half_width": half_carr,
                            "min_headroom": min(3.25, 0.72 * th),
                        },
                        {
                            "loop": loop_b,
                            "center_u": lat,
                            "floor_z": z_other,
                            "half_width": half_carr,
                            "min_headroom": min(3.25, 0.72 * th),
                        },
                    ],
                    lateral_samples=5,
                    vertical_samples=4,
                )
                if rep_ov["classification"] == "untrimmed_twin_or_hairpin_overlap":
                    lim = max(half_carr - 0.05, min(hw - 0.08, 0.5 * d_min - 0.06))
                    if lat > 0.0 and lim < eff_wlr[ri, 0] - 1e-3:
                        eff_wlr[ri, 0] = lim
                        trim_l = True
                    elif lat < 0.0 and lim < eff_wlr[ri, 1] - 1e-3:
                        eff_wlr[ri, 1] = lim
                        trim_r = True
            if trim_l or trim_r:
                wlr = eff_wlr
                wlr_changed = True
                prev_st = c.get("seam_trim") or [False, False]
                c["seam_trim"] = [bool(prev_st[0] or trim_l), bool(prev_st[1] or trim_r)]

        # Pass 3: Stepped shared-twin carriageway haunch headroom check via 2D winding number
        max_twin_dz = 0.0
        if twin_floors and wlr is not None and th < 4.85:
            if (wlr[:, 0] > hw + 0.6).any() or (wlr[:, 1] > hw + 0.6).any():
                own_rid = _rid(c.get("fid"))
                twins = set(c.get("twin_roads") or ())
                max_lat = max(float(np.max(wlr)), hw) + 1.0
                c_lo, c_hi = xy.min(axis=0) - max_lat, xy.max(axis=0) + max_lat
                for rid_t, hp_t, txy, tz, tlo, thi in twin_floors:
                    if (thi < c_lo).any() or (tlo > c_hi).any():
                        continue
                    if twins and rid_t is not None and rid_t not in twins and rid_t != own_rid:
                        continue
                    ta, tab = txy[:-1], np.diff(txy, axis=0)
                    tl2 = np.maximum(np.sum(tab * tab, axis=1), 1e-12)
                    for ri in range(len(xy)):
                        lim_l = float(wlr[ri, 0])
                        lim_r = float(wlr[ri, 1])
                        tc = np.clip(np.sum((xy[ri] - ta) * tab, axis=1) / tl2, 0.0, 1.0)
                        proj = ta + tc[:, None] * tab
                        dd = np.hypot(xy[ri, 0] - proj[:, 0], xy[ri, 1] - proj[:, 1])
                        kk = int(np.argmin(dd))
                        if float(dd[kk]) > max(lim_l, lim_r) + 0.5:
                            continue
                        lat_b = float(
                            (proj[kk, 0] - xy[ri, 0]) * u_left[ri, 0]
                            + (proj[kk, 1] - xy[ri, 1]) * u_left[ri, 1]
                        )
                        if -(lim_r + 0.5) <= lat_b <= (lim_l + 0.5):
                            zt = float(tz[kk] + float(tc[kk]) * (tz[kk + 1] - tz[kk]))
                            dz = zt - float(z[ri])
                            if 0.08 < dz <= 1.80 and dz > max_twin_dz:
                                shared_loop = make_asymmetric_arch_loop_2d(
                                    0.0, float(z[ri]), lim_l, lim_r, th, arch_segments=12,
                                )
                                twin_hw = min(hp_t * 0.90, max(0.5, (lim_l - lat_b) if lat_b >= 0.0 else (lim_r + lat_b)))
                                rep_tw = classify_bore_cross_section(
                                    [{
                                        "loop": shared_loop,
                                        "center_u": lat_b,
                                        "floor_z": zt,
                                        "half_width": max(0.45, twin_hw),
                                        "min_headroom": 3.25,
                                    }],
                                    lateral_samples=5,
                                    vertical_samples=4,
                                )
                                if rep_tw["classification"] == "pinched_bore_envelope" or th < dz + 3.55:
                                    max_twin_dz = dz
                if max_twin_dz > 0.08 and th < max_twin_dz + 3.55:
                    th = round(min(4.85, max_twin_dz + 3.55), 3)
                    c["tunnel_h"] = th

        if wlr_changed and wlr is not None:
            c["wall_lr"] = [[round(float(a), 3), round(float(b), 3)] for a, b in wlr]

        # Pass 4: Overhead fixed bridge deck & upper stacked bore 2D Half-Space BSP capping
        if not overhead_decks or th <= 3.45 or th > float(default_th) + 0.5:
            continue
        own_rid_c = _rid(c.get("fid"))
        own_roads_c = ({own_rid_c} | set(c.get("twin_roads") or ())) if own_rid_c is not None else None
        z_min_c = float(np.min(z))
        max_lat_c = max(float(np.max(wlr)) if wlr is not None else hw, hw) + 2.0
        c_lo, c_hi = xy.min(axis=0) - max_lat_c, xy.max(axis=0) + max_lat_c
        near_decks = [
            (hp_b, arr_b, zar_b)
            for rid_b, hp_b, arr_b, zar_b, blo, bhi in overhead_decks
            if not ((bhi < c_lo).any() or (blo > c_hi).any())
            and (rid_b is None or own_roads_c is None or rid_b not in own_roads_c)
            and float(np.max(zar_b)) >= z_min_c + 3.75
        ]
        if not near_decks:
            continue

        nsamp = max(2, int(math.ceil(tot_len / 2.5)) + 1)
        s_q = np.linspace(0.0, tot_len, nsamp)
        xy_s = np.column_stack([np.interp(s_q, s_c, xy[:, 0]), np.interp(s_q, s_c, xy[:, 1])])
        z_s = np.interp(s_q, s_c, z)
        wl_s = np.interp(s_q, s_c, wlr[:, 0]) if wlr is not None else np.full(nsamp, hw, dtype=np.float64)
        wr_s = np.interp(s_q, s_c, wlr[:, 1]) if wlr is not None else np.full(nsamp, hw, dtype=np.float64)
        d_s = np.gradient(xy_s, axis=0)
        d_s /= np.maximum(np.hypot(*d_s.T), 1e-9)[:, None]
        left_s = np.column_stack([-d_s[:, 1], d_s[:, 0]])
        grade_s = np.abs(np.gradient(z_s, s_q)) if tot_len > 1e-6 else np.zeros(nsamp, dtype=np.float64)

        deck_segs = []
        for hp_b, pxy_b, pz_b in near_decks:
            ab0 = pxy_b[:-1]
            abb = np.diff(pxy_b, axis=0)
            l2b = np.maximum(np.sum(abb * abb, axis=1), 1e-12)
            deck_segs.append((hp_b, pxy_b, pz_b, ab0, abb, l2b))

        cap_th = np.full(nsamp, th, dtype=np.float64)
        capped_mask = np.zeros(nsamp, dtype=bool)
        ok_grade = grade_s < 0.14
        max_w_s = np.maximum(wl_s, wr_s)

        for hp_b, _pxy_b, pz_b, ab0, abb, l2b in deck_segs:
            # Vectorized (nsamp, n_seg) projection from all tube stations onto deck segments
            dx = xy_s[:, None, 0] - ab0[None, :, 0]
            dy = xy_s[:, None, 1] - ab0[None, :, 1]
            tcb = np.clip((dx * abb[None, :, 0] + dy * abb[None, :, 1]) / l2b[None, :], 0.0, 1.0)
            px = ab0[None, :, 0] + tcb * abb[None, :, 0]
            py = ab0[None, :, 1] + tcb * abb[None, :, 1]
            ddb = np.hypot(xy_s[:, None, 0] - px, xy_s[:, None, 1] - py)
            kkb = np.argmin(ddb, axis=1)
            rows_idx = np.arange(nsamp)
            d_best = ddb[rows_idx, kkb]
            t_best = tcb[rows_idx, kkb]
            z_deck_s = pz_b[kkb] + t_best * (pz_b[kkb + 1] - pz_b[kkb])
            soffit_s = z_deck_s - 0.38
            rel_soffit = soffit_s - z_s
            hit_s = (
                ok_grade
                & (d_best <= max_w_s + hp_b)
                & (rel_soffit > 3.40)
                & (rel_soffit < th + 0.35)
            )
            if not np.any(hit_s):
                continue

            hit_indices = np.flatnonzero(hit_s)
            # Evaluate exact 2D Winding + HalfSpaceBSP2D predicate at the tightest station of this crossing
            si_crit = int(hit_indices[int(np.argmin(rel_soffit[hit_indices]))])
            zf_c = float(z_s[si_crit])
            wl_c = float(wl_s[si_crit])
            wr_c = float(wr_s[si_crit])
            kk_c = int(kkb[si_crit])
            lat_u = float(
                (px[si_crit, kk_c] - xy_s[si_crit, 0]) * left_s[si_crit, 0]
                + (py[si_crit, kk_c] - xy_s[si_crit, 1]) * left_s[si_crit, 1]
            )
            prism_c = make_box_prism_2d(
                lat_u - hp_b,
                lat_u + hp_b,
                float(soffit_s[si_crit]),
                float(z_deck_s[si_crit]) + 0.55,
            )
            h_prism_c = max(3.40, min(4.02, 0.59 * th) + 0.45 * float(grade_s[si_crit]))
            if max_twin_dz > 0.08:
                h_prism_c = max(h_prism_c, max_twin_dz + 3.55)
            bore_loop_c = make_asymmetric_arch_loop_2d(0.0, zf_c, wl_c, wr_c, th, arch_segments=10)
            rep_c = classify_bore_cross_section(
                [{
                    "loop": bore_loop_c,
                    "center_u": 0.0,
                    "floor_z": zf_c,
                    "half_width": half_carr,
                    "min_headroom": h_prism_c,
                }],
                obstacle_prisms=[prism_c],
                min_obstacle_clearance_m=0.25,
                lateral_samples=5,
                vertical_samples=4,
            )
            rec_z_c = rep_c["bores"][0].get("recommended_vault_cap_z")
            if rep_c["classification"] != "stacked_deck_prism_intrusion" or rec_z_c is None:
                continue

            # Analytical soffit-to-cap margin derived by HalfSpaceBSP2D at critical cross-section
            cap_margin = float(soffit_s[si_crit]) - float(rec_z_c)
            for si in hit_indices:
                h_prism_i = max(3.40, min(4.02, 0.59 * th) + 0.45 * float(grade_s[si]))
                if max_twin_dz > 0.08:
                    h_prism_i = max(h_prism_i, max_twin_dz + 3.55)
                target_h = max(h_prism_i, float(rel_soffit[si]) - cap_margin)
                if h_prism_i <= target_h < th - 0.25 and target_h < cap_th[si]:
                    cap_th[si] = target_h
                    capped_mask[si] = True

        if not capped_mask.any():
            continue

        th_min = float(np.min(cap_th[capped_mask]))
        port_c = c.get("portal") or (False, False)
        if not port_c[0] and not port_c[1] and tot_len <= 70.0:
            c["tunnel_h"] = round(th_min, 3)
            if th_min < float(default_th) - 0.05:
                c["concrete"] = True
            continue

        cap_s = s_q[capped_mask]
        near_cap = np.array([float(np.min(np.abs(cap_s - float(sv)))) <= 8.0 for sv in s_c], dtype=bool)
        min_port_len = 8.0
        cross_near_p0 = bool(port_c[0] and np.any(capped_mask & (s_q < min_port_len)))
        cross_near_p1 = bool(port_c[1] and np.any(capped_mask & ((tot_len - s_q) < min_port_len)))
        if port_c[0] and not cross_near_p0:
            near_cap[s_c < min_port_len] = False
            near_cap[0] = False
        if port_c[1] and not cross_near_p1:
            near_cap[(tot_len - s_c) < min_port_len] = False
            near_cap[-1] = False
        if not near_cap.any():
            continue
        if near_cap.all():
            c["tunnel_h"] = round(th_min, 3)
            if th_min < float(default_th) - 0.05:
                c["concrete"] = True
            continue

        idx_on = np.flatnonzero(near_cap)
        lo_lim = 1 if (port_c[0] and not cross_near_p0) else 0
        hi_lim = (len(xy) - 2) if (port_c[1] and not cross_near_p1) else (len(xy) - 1)
        m0 = max(lo_lim, int(idx_on[0]))
        m1 = min(hi_lim, int(idx_on[-1]))
        if m1 == m0:
            if m1 + 1 <= hi_lim:
                m1 += 1
            elif m0 - 1 >= lo_lim:
                m0 -= 1
        if m1 < m0 + 1:
            continue

        pieces: list[dict[str, Any]] = []
        if m0 > 0:
            pieces.append(_clone_tube_slice(c, 0, m0 + 1, bool(port_c[0]), False))
        mid_ch = _clone_tube_slice(
            c,
            m0,
            m1 + 1,
            bool(port_c[0]) if m0 == 0 else False,
            bool(port_c[1]) if m1 == len(xy) - 1 else False,
            th_min,
        )
        if th_min < float(default_th) - 0.05:
            mid_ch["concrete"] = True
        pieces.append(mid_ch)
        if m1 < len(xy) - 1:
            pieces.append(_clone_tube_slice(c, m1, len(xy), False, bool(port_c[1])))
        replacements[idx_c] = pieces

    if not replacements:
        return chunks

    out_chunks: list[dict[str, Any]] = []
    for idx_c, ch in enumerate(chunks):
        if idx_c in replacements:
            out_chunks.extend(replacements[idx_c])
        else:
            out_chunks.append(ch)
    return out_chunks
