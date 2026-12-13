"""Unified pure-NumPy joint height-clearance projection and exact 2D/3D oriented clearance prisms.

Enabled behind the ``BNE_JOINT_SOLVER=on`` environment flag (default off).
Pure Python + NumPy only (no scipy or compiled extensions).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np


ENV_FLAG = "BNE_JOINT_SOLVER"
DEFAULT_SOFFIT_CLEAR_M = 0.50
DEFAULT_UNDERPASS_CLEAR_M = 6.00
DEFAULT_STACK_CLEAR_M = 6.00
DEFAULT_TWIN_DELTA_M = 0.04
DEFAULT_TWIN_TOUCH_SEP_M = 0.012
DEFAULT_END_GRADE = 0.138
DEFAULT_INTERIOR_GRADE = 0.148
DEFAULT_DG_MAX = 0.095
DEFAULT_CURV_KMAX = 0.025


def enabled() -> bool:
    """Return True when BNE_JOINT_SOLVER is explicitly enabled via environment variable."""
    return os.environ.get(ENV_FLAG, "off").strip().lower() in ("on", "1", "true", "yes")


# ---------------------------------------------------------------------------
# Breakthrough #2: Exact 2D/3D Oriented Clearance Prisms
# ---------------------------------------------------------------------------


@dataclass
class SegmentPrisms:
    """Vectorized collection of 2D oriented deck/road segment boxes and 3D sloped height bounds."""

    p0: np.ndarray        # (M, 2) start XY
    p1: np.ndarray        # (M, 2) end XY
    center: np.ndarray    # (M, 2) midpoint XY
    u_tan: np.ndarray     # (M, 2) unit tangent
    n_nrm: np.ndarray     # (M, 2) unit left normal (-uy, ux)
    half_len: np.ndarray  # (M,) half segment length
    half_w: np.ndarray    # (M,) half carriageway/deck width
    lo_aabb: np.ndarray   # (M, 2) AABB min XY
    hi_aabb: np.ndarray   # (M, 2) AABB max XY
    line_idx: np.ndarray  # (M,) int32 parent polyline index
    seg_idx: np.ndarray   # (M,) int32 segment index within parent polyline
    s0: np.ndarray        # (M,) arc station at p0
    s1: np.ndarray        # (M,) arc station at p1
    z0: np.ndarray        # (M,) elevation at p0
    z1: np.ndarray        # (M,) elevation at p1
    depth: np.ndarray     # (M,) structural deck thickness (0 for ground roads)
    v0_idx: np.ndarray    # (M,) int32 global vertex index for p0
    v1_idx: np.ndarray    # (M,) int32 global vertex index for p1

    def __len__(self) -> int:
        return int(len(self.p0))

    def corners_2d(self) -> np.ndarray:
        """Return (M, 4, 2) exact 2D oriented rectangle corners for every segment."""
        if len(self.p0) == 0:
            return np.zeros((0, 4, 2), dtype=np.float64)
        du = self.u_tan * self.half_len[:, None]
        dn = self.n_nrm * self.half_w[:, None]
        c = self.center
        return np.stack([c - du - dn, c + du - dn, c + du + dn, c - du + dn], axis=1)


def build_segment_prisms(
    lines,
    half_widths,
    zs=None,
    depths=None,
    vertex_offsets=None,
    min_seg_len: float = 1e-4,
) -> SegmentPrisms:
    """Construct vectorized 2D/3D oriented segment prisms from polylines and half-widths."""
    p0_l, p1_l, hw_l, li_l, si_l, s0_l, s1_l, z0_l, z1_l, d_l, v0_l, v1_l = (
        [], [], [], [], [], [], [], [], [], [], [], [],
    )
    v_off = 0
    for idx, ln in enumerate(lines):
        xy = np.asarray(ln, dtype=np.float64)
        n = len(xy)
        off_i = int(vertex_offsets[idx]) if vertex_offsets is not None else v_off
        v_off += n
        if n < 2:
            continue
        xy2 = xy[:, :2]
        dxy = np.diff(xy2, axis=0)
        sl = np.hypot(dxy[:, 0], dxy[:, 1])
        keep = sl >= float(min_seg_len)
        if not np.any(keep):
            continue
        arcs = np.r_[0.0, np.cumsum(sl)]
        k_idx = np.flatnonzero(keep)
        hw_i = float(half_widths[idx]) if half_widths is not None else 3.5
        depth_i = float(depths[idx]) if depths is not None else 0.0
        if zs is not None and zs[idx] is not None and len(zs[idx]) == n:
            z_arr = np.asarray(zs[idx], dtype=np.float64)
            z0_k = z_arr[k_idx]
            z1_k = z_arr[k_idx + 1]
        else:
            z0_k = np.zeros(len(k_idx), dtype=np.float64)
            z1_k = np.zeros(len(k_idx), dtype=np.float64)
        p0_l.append(xy2[k_idx])
        p1_l.append(xy2[k_idx + 1])
        hw_l.append(np.full(len(k_idx), max(hw_i, 0.25), dtype=np.float64))
        li_l.append(np.full(len(k_idx), idx, dtype=np.int32))
        si_l.append(k_idx.astype(np.int32))
        s0_l.append(arcs[k_idx])
        s1_l.append(arcs[k_idx + 1])
        z0_l.append(z0_k)
        z1_l.append(z1_k)
        d_l.append(np.full(len(k_idx), depth_i, dtype=np.float64))
        v0_l.append((off_i + k_idx).astype(np.int32))
        v1_l.append((off_i + k_idx + 1).astype(np.int32))

    if not p0_l:
        z2 = np.zeros((0, 2), dtype=np.float64)
        z1 = np.zeros((0,), dtype=np.float64)
        zi = np.zeros((0,), dtype=np.int32)
        return SegmentPrisms(z2, z2, z2, z2, z2, z1, z1, z2, z2, zi, zi, z1, z1, z1, z1, z1, zi, zi)

    p0 = np.concatenate(p0_l, axis=0)
    p1 = np.concatenate(p1_l, axis=0)
    hw = np.concatenate(hw_l, axis=0)
    d = p1 - p0
    sl = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    u = d / sl[:, None]
    nrm = np.column_stack([-u[:, 1], u[:, 0]])
    hl = 0.5 * sl
    center = 0.5 * (p0 + p1)
    # Exact tight AABB of each 2D OBB: |u_x|*hl + |n_x|*hw
    ex = np.abs(u[:, 0]) * hl + np.abs(nrm[:, 0]) * hw
    ey = np.abs(u[:, 1]) * hl + np.abs(nrm[:, 1]) * hw
    ext = np.column_stack([ex, ey])
    return SegmentPrisms(
        p0=p0,
        p1=p1,
        center=center,
        u_tan=u,
        n_nrm=nrm,
        half_len=hl,
        half_w=hw,
        lo_aabb=center - ext,
        hi_aabb=center + ext,
        line_idx=np.concatenate(li_l, axis=0),
        seg_idx=np.concatenate(si_l, axis=0),
        s0=np.concatenate(s0_l, axis=0),
        s1=np.concatenate(s1_l, axis=0),
        z0=np.concatenate(z0_l, axis=0),
        z1=np.concatenate(z1_l, axis=0),
        depth=np.concatenate(d_l, axis=0),
        v0_idx=np.concatenate(v0_l, axis=0),
        v1_idx=np.concatenate(v1_l, axis=0),
    )


def _sat_obb_pairs(
    pa: SegmentPrisms,
    pb: SegmentPrisms,
    pad: float = 0.0,
    exclude_same_line: bool = False,
    upper_only_lines: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized AABB pruning + exact 4-axis SAT 2D OBB overlap detection.

    Returns arrays ``(ia, ib)`` of overlapping segment indices in ``(pa, pb)``.
    """
    na, nb = len(pa), len(pb)
    if na == 0 or nb == 0:
        zi = np.zeros((0,), dtype=np.int32)
        return zi, zi

    pad = float(pad)
    # Chunked AABB filtering keeps memory bounded even on mega-city cells.
    ia_parts, ib_parts = [], []
    chunk = 256
    bx0, by0 = pb.lo_aabb[:, 0] - pad, pb.lo_aabb[:, 1] - pad
    bx1, by1 = pb.hi_aabb[:, 0] + pad, pb.hi_aabb[:, 1] + pad
    for start in range(0, na, chunk):
        end = min(start + chunk, na)
        ax0 = pa.lo_aabb[start:end, 0:1]
        ay0 = pa.lo_aabb[start:end, 1:2]
        ax1 = pa.hi_aabb[start:end, 0:1]
        ay1 = pa.hi_aabb[start:end, 1:2]
        ov = (ax1 >= bx0[None, :]) & (bx1[None, :] >= ax0) & (ay1 >= by0[None, :]) & (by1[None, :] >= ay0)
        if exclude_same_line:
            ov &= (pa.line_idx[start:end, None] != pb.line_idx[None, :])
        if upper_only_lines:
            ov &= (pa.line_idx[start:end, None] < pb.line_idx[None, :])
        ra, rb = np.nonzero(ov)
        if len(ra):
            ia_parts.append((ra + start).astype(np.int32))
            ib_parts.append(rb.astype(np.int32))

    if not ia_parts:
        zi = np.zeros((0,), dtype=np.int32)
        return zi, zi

    ia = np.concatenate(ia_parts)
    ib = np.concatenate(ib_parts)

    # 4-axis Separating Axis Theorem (u_a, n_a, u_b, n_b)
    dx = pb.center[ib, 0] - pa.center[ia, 0]
    dy = pb.center[ib, 1] - pa.center[ia, 1]
    ua_x, ua_y = pa.u_tan[ia, 0], pa.u_tan[ia, 1]
    na_x, na_y = pa.n_nrm[ia, 0], pa.n_nrm[ia, 1]
    ub_x, ub_y = pb.u_tan[ib, 0], pb.u_tan[ib, 1]
    nb_x, nb_y = pb.n_nrm[ib, 0], pb.n_nrm[ib, 1]
    hla = pa.half_len[ia]
    hwa = pa.half_w[ia] + 0.5 * pad
    hlb = pb.half_len[ib]
    hwb = pb.half_w[ib] + 0.5 * pad

    c_uu = np.abs(ua_x * ub_x + ua_y * ub_y)
    c_un = np.abs(ua_x * nb_x + ua_y * nb_y)
    c_nu = np.abs(na_x * ub_x + na_y * ub_y)
    c_nn = np.abs(na_x * nb_x + na_y * nb_y)

    # Axis 1: u_a
    t1 = np.abs(dx * ua_x + dy * ua_y)
    ok = t1 <= (hla + hlb * c_uu + hwb * c_un + 1e-9)
    if not np.any(ok):
        zi = np.zeros((0,), dtype=np.int32)
        return zi, zi
    # Axis 2: n_a
    t2 = np.abs(dx * na_x + dy * na_y)
    ok &= t2 <= (hwa + hlb * c_nu + hwb * c_nn + 1e-9)
    # Axis 3: u_b
    t3 = np.abs(dx * ub_x + dy * ub_y)
    ok &= t3 <= (hlb + hla * c_uu + hwa * c_nu + 1e-9)
    # Axis 4: n_b
    t4 = np.abs(dx * nb_x + dy * nb_y)
    ok &= t4 <= (hwb + hla * c_un + hwa * c_nn + 1e-9)

    return ia[ok], ib[ok]


def _obb_overlap_contacts(
    pa: SegmentPrisms,
    pb: SegmentPrisms,
    ia: np.ndarray,
    ib: np.ndarray,
    pad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute representative 2D intersection contact parameters ``(tau_a, tau_b)`` for overlapping OBB pairs.

    For each overlapping pair ``(a, b)``, tests all 4 corners of A in B, all 4 corners of B in A,
    plus both midpoints clamped to the opposite OBB, and returns up to 2 extreme-slope contact points
    per pair (minimizing and maximizing ``z_a(tau_a) - z_b(tau_b)``, i.e. exact 3D sloped prism bounds).
    """
    k = len(ia)
    if k == 0:
        zf = np.zeros((0,), dtype=np.float64)
        zi = np.zeros((0,), dtype=np.int32)
        return zi, zi, zf, zf

    # Local coordinates of A's 4 corners plus center -> (k, 5, 2)
    ca = pa.center[ia]
    ua = pa.u_tan[ia]
    na = pa.n_nrm[ia]
    hla = pa.half_len[ia]
    hwa = pa.half_w[ia] + 0.5 * pad
    cb = pb.center[ib]
    ub = pb.u_tan[ib]
    nb = pb.n_nrm[ib]
    hlb = pb.half_len[ib]
    hwb = pb.half_w[ib] + 0.5 * pad

    du_a = ua * hla[:, None]
    dn_a = na * hwa[:, None]
    du_b = ub * hlb[:, None]
    dn_b = nb * hwb[:, None]

    # Candidate world points: 4 corners of A, 4 corners of B, midpoint of centers, and A/B centers -> (k, 10, 2)
    pts = np.stack([
        ca - du_a - dn_a,
        ca + du_a - dn_a,
        ca + du_a + dn_a,
        ca - du_a + dn_a,
        cb - du_b - dn_b,
        cb + du_b - dn_b,
        cb + du_b + dn_b,
        cb - du_b + dn_b,
        0.5 * (ca + cb),
        ca,
    ], axis=1)  # (k, 10, 2)

    # Project all 10 candidate points into local frame of A and B
    rel_a = pts - ca[:, None, :]
    la_u = rel_a[:, :, 0] * ua[:, None, 0] + rel_a[:, :, 1] * ua[:, None, 1]
    la_n = rel_a[:, :, 0] * na[:, None, 0] + rel_a[:, :, 1] * na[:, None, 1]
    in_a = (np.abs(la_u) <= hla[:, None] + 1e-6) & (np.abs(la_n) <= hwa[:, None] + 1e-6)

    rel_b = pts - cb[:, None, :]
    lb_u = rel_b[:, :, 0] * ub[:, None, 0] + rel_b[:, :, 1] * ub[:, None, 1]
    lb_n = rel_b[:, :, 0] * nb[:, None, 0] + rel_b[:, :, 1] * nb[:, None, 1]
    in_b = (np.abs(lb_u) <= hlb[:, None] + 1e-6) & (np.abs(lb_n) <= hwb[:, None] + 1e-6)

    # Also test exact segment-centerline intersection AND the 4 boundary-edge intersections
    # (parallelogram corners where +-hw_a edges of A meet +-hw_b edges of B on skewed crossings!).
    det = ua[:, 0] * ub[:, 1] - ua[:, 1] * ub[:, 0]
    par = np.abs(det) < 1e-8
    safe_det = np.where(par, 1.0, det)
    rx = cb[:, 0] - ca[:, 0]
    ry = cb[:, 1] - ca[:, 1]
    s_a_hit = (rx * ub[:, 1] - ry * ub[:, 0]) / safe_det
    s_b_hit = (rx * ua[:, 1] - ry * ua[:, 0]) / safe_det
    hit_ok = (~par) & (np.abs(s_a_hit) <= hla + 1e-6) & (np.abs(s_b_hit) <= hlb + 1e-6)

    # 4 skewed boundary-edge intersections: n_a . (p - c_a) = sa * hwa, n_b . (p - c_b) = sb * hwb
    # det_n = na_x * nb_y - na_y * nb_x == det
    rhs_a0 = na[:, 0] * ca[:, 0] + na[:, 1] * ca[:, 1]
    rhs_b0 = nb[:, 0] * cb[:, 0] + nb[:, 1] * cb[:, 1]
    edge_ta_list, edge_tb_list, edge_ok_list = [], [], []
    for sa_s in (-1.0, 1.0):
        ra = rhs_a0 + sa_s * hwa
        for sb_s in (-1.0, 1.0):
            rb = rhs_b0 + sb_s * hwb
            px_e = (ra * nb[:, 1] - na[:, 1] * rb) / safe_det
            py_e = (na[:, 0] * rb - ra * nb[:, 0]) / safe_det
            lu_a = (px_e - ca[:, 0]) * ua[:, 0] + (py_e - ca[:, 1]) * ua[:, 1]
            lu_b = (px_e - cb[:, 0]) * ub[:, 0] + (py_e - cb[:, 1]) * ub[:, 1]
            ok_e = (~par) & (np.abs(lu_a) <= hla + 1e-6) & (np.abs(lu_b) <= hlb + 1e-6)
            edge_ta_list.append(np.clip((lu_a + hla) / np.maximum(2.0 * hla, 1e-9), 0.0, 1.0)[:, None])
            edge_tb_list.append(np.clip((lu_b + hlb) / np.maximum(2.0 * hlb, 1e-9), 0.0, 1.0)[:, None])
            edge_ok_list.append(ok_e[:, None])

    # Combine candidate mask (k, 15)
    tau_a_10 = np.clip((la_u + hla[:, None]) / np.maximum(2.0 * hla[:, None], 1e-9), 0.0, 1.0)
    tau_b_10 = np.clip((lb_u + hlb[:, None]) / np.maximum(2.0 * hlb[:, None], 1e-9), 0.0, 1.0)
    tau_a_hit = np.clip((s_a_hit + hla) / np.maximum(2.0 * hla, 1e-9), 0.0, 1.0)[:, None]
    tau_b_hit = np.clip((s_b_hit + hlb) / np.maximum(2.0 * hlb, 1e-9), 0.0, 1.0)[:, None]

    tau_a_all = np.concatenate([tau_a_10, tau_a_hit] + edge_ta_list, axis=1)  # (k, 15)
    tau_b_all = np.concatenate([tau_b_10, tau_b_hit] + edge_tb_list, axis=1)  # (k, 15)
    valid = np.concatenate([in_a & in_b, hit_ok[:, None]] + edge_ok_list, axis=1)

    # Fallback: if two thin strips intersect only along edges (no corner inside, non-intersecting centerlines),
    # use clamped midpoint of centers (slot 8) which is guaranteed inside the overlap vicinity.
    none_valid = ~np.any(valid, axis=1)
    if np.any(none_valid):
        valid[none_valid, 8] = True

    # Evaluate exact 3D sloped clearance at every valid contact point to pick the worst-case contact!
    za_all = pa.z0[ia, None] + tau_a_all * (pa.z1[ia, None] - pa.z0[ia, None])
    zb_all = pb.z0[ib, None] + tau_b_all * (pb.z1[ib, None] - pb.z0[ib, None])
    dz_all = za_all - zb_all

    # Pick minimum-clearance contact (worst-case upper-over-lower pinch) AND maximum-zb contact if distinct.
    dz_masked = np.where(valid, dz_all, np.inf)
    best_min = np.argmin(dz_masked, axis=1)
    rows = np.arange(k)
    ta_min = tau_a_all[rows, best_min]
    tb_min = tau_b_all[rows, best_min]

    # Also keep the contact with maximum abs(tau_a - ta_min) when multiple corners span a sloped deck
    span_dist = np.where(valid, np.abs(tau_a_all - ta_min[:, None]) + np.abs(tau_b_all - tb_min[:, None]), -1.0)
    best_far = np.argmax(span_dist, axis=1)
    has_far = span_dist[rows, best_far] > 0.20

    out_ia = np.concatenate([ia, ia[has_far]])
    out_ib = np.concatenate([ib, ib[has_far]])
    out_ta = np.concatenate([ta_min, tau_a_all[rows[has_far], best_far[has_far]]])
    out_tb = np.concatenate([tb_min, tau_b_all[rows[has_far], best_far[has_far]]])
    return out_ia, out_ib, out_ta, out_tb


def prism_pair_overlaps(
    pa: SegmentPrisms,
    pb: SegmentPrisms,
    pad: float = 0.0,
    exclude_same_line: bool = False,
    upper_only_lines: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2D OBB overlap + 3D sloped prism worst-case contact parameters ``(ia, ib, tau_a, tau_b)``."""
    ia, ib = _sat_obb_pairs(
        pa, pb, pad=pad, exclude_same_line=exclude_same_line, upper_only_lines=upper_only_lines
    )
    if len(ia) == 0:
        zf = np.zeros((0,), dtype=np.float64)
        zi = np.zeros((0,), dtype=np.int32)
        return zi, zi, zf, zf
    return _obb_overlap_contacts(pa, pb, ia, ib, pad=pad)


def prism_ground_floors(
    lines,
    widths,
    zs,
    ground_fn,
    depths=None,
    d_pins=None,
    lift: float = 0.05,
    soffit_clear: float = DEFAULT_SOFFIT_CLEAR_M,
    soffit_abut_m: float = 8.0,
    max_poke: float = 0.60,
    sub_step_m: float = 1.5,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Sample ground across exact 2D oriented deck prisms (center + +-0.40w + +-0.42w).

    Returns ``(edge_floors, soffit_floors)`` per line:
    - ``edge_floors[k]``: lower bound preventing lateral cross-sloped ``deck_ground_poke``
    - ``soffit_floors[k]``: interior soffit clearance lower bound preventing ``soffit_ground_clearance``
    """
    n_lines = len(lines)
    edge_fl = [np.full(len(ln), -np.inf, dtype=np.float64) for ln in lines]
    sof_fl = [np.full(len(ln), -np.inf, dtype=np.float64) for ln in lines]
    if ground_fn is None or widths is None or n_lines == 0:
        return edge_fl, sof_fl

    pts_list = []
    recs = []  # (line_k, seg_j, t_sub, s_station, start_pt_idx)
    for k, (ln, zk) in enumerate(zip(lines, zs)):
        xy = np.asarray(ln, dtype=np.float64)[:, :2]
        z_arr = np.asarray(zk, dtype=np.float64)
        m = len(xy)
        w = float(widths[k]) if widths[k] is not None else 0.0
        if m < 2 or w <= 1.0 or len(z_arr) != m or not np.isfinite(z_arr).all():
            continue
        seg = np.diff(xy, axis=0)
        sl = np.hypot(seg[:, 0], seg[:, 1])
        arcs = np.r_[0.0, np.cumsum(sl)]
        hw0 = 0.40 * w
        hw1 = 0.42 * w
        for j in range(m - 1):
            lj = float(sl[j])
            if lj <= 1e-6:
                continue
            nx, ny = -float(seg[j, 1]) / lj, float(seg[j, 0]) / lj
            n_sub = max(2, int(math.ceil(lj / max(sub_step_m, 0.5))))
            t_vals = np.linspace(0.0, 1.0, n_sub + 1)
            # Skip duplicate vertex at t=0 for j > 0
            start_t = 0 if j == 0 else 1
            for ti in range(start_t, len(t_vals)):
                t = float(t_vals[ti])
                px = float(xy[j, 0] + t * seg[j, 0])
                py = float(xy[j, 1] + t * seg[j, 1])
                s_st = float(arcs[j] + t * lj)
                base_idx = len(pts_list)
                pts_list.append((px, py))
                pts_list.append((px + hw0 * nx, py + hw0 * ny))
                pts_list.append((px - hw0 * nx, py - hw0 * ny))
                pts_list.append((px + hw1 * nx, py + hw1 * ny))
                pts_list.append((px - hw1 * nx, py - hw1 * ny))
                recs.append((k, j, t, s_st, base_idx))

    if not pts_list:
        return edge_fl, sof_fl

    g_all = np.asarray(ground_fn(np.asarray(pts_list, dtype=np.float64)), dtype=np.float64).reshape(-1)
    if len(g_all) != len(pts_list):
        return edge_fl, sof_fl

    lift_m = max(float(lift), 0.05)
    for k, j, t, s_st, bi in recs:
        z_arr = np.asarray(zs[k], dtype=np.float64)
        n = len(z_arr)
        g_c = float(g_all[bi])
        vals = g_all[bi : bi + 5]
        fin = vals[np.isfinite(vals)]
        if len(fin) == 0:
            continue
        g_e = float(np.max(fin))
        z_cur = (1.0 - t) * float(z_arr[j]) + t * float(z_arr[j + 1])

        # 1) Lateral edge poke floor (same cross-slope safeguard so flat ground decks are untouched)
        poke = g_e - z_cur
        cross_rise = math.isfinite(g_c) and (g_e > g_c + 0.05)
        if poke <= max_poke and (poke > 0.0 or (cross_rise and poke > -lift_m)):
            z_req = g_e + lift_m
            if t <= 1e-6:
                if 0 < j < n - 1:
                    edge_fl[k][j] = max(edge_fl[k][j], z_req)
            elif t >= 1.0 - 1e-6:
                if 0 < j + 1 < n - 1:
                    edge_fl[k][j + 1] = max(edge_fl[k][j + 1], z_req)
            elif j > 0 and j + 1 < n - 1:
                dz = z_req - z_cur
                edge_fl[k][j] = max(edge_fl[k][j], float(z_arr[j]) + dz)
                edge_fl[k][j + 1] = max(edge_fl[k][j + 1], float(z_arr[j + 1]) + dz)
            elif j == 0 and t >= 0.15 and n >= 3:
                z1_need = float(z_arr[0]) + (z_req - float(z_arr[0])) / max(t, 0.25)
                edge_fl[k][1] = max(edge_fl[k][1], z1_need)
            elif j + 1 == n - 1 and (1.0 - t) >= 0.15 and n >= 3:
                zm2_need = float(z_arr[-1]) + (z_req - float(z_arr[-1])) / max(1.0 - t, 0.25)
                edge_fl[k][n - 2] = max(edge_fl[k][n - 2], zm2_need)

        # 2) Interior soffit-ground clearance floor (beyond soffit_abut_m from pinned abutments)
        if depths is not None and float(depths[k]) > 0.0 and d_pins is not None:
            dp_k = d_pins[k]
            dp_val = (1.0 - t) * float(dp_k[j]) + t * float(dp_k[j + 1])
            if dp_val > soffit_abut_m:
                depth_k = float(depths[k])
                # Only enforce full soffit clearance once the local deck station itself has
                # climbed to full soffit clearance above centerline ground (or on a cross-slope
                # ridge once above structural depth), so gentle approach ramps on flat ground
                # never suffer a discontinuous +soffit_clear step.
                soffit_req = depth_k + float(soffit_clear)
                if math.isfinite(g_c) and (
                    (z_cur - g_c) >= soffit_req or (cross_rise and (z_cur - g_c) >= depth_k)
                ):
                    need_sof = g_e + soffit_req
                    if need_sof > z_cur + 1e-3:
                        dz_s = need_sof - z_cur
                        if 0 < j < n - 1:
                            sof_fl[k][j] = max(sof_fl[k][j], float(z_arr[j]) + dz_s)
                        if 0 < j + 1 < n - 1:
                            sof_fl[k][j + 1] = max(sof_fl[k][j + 1], float(z_arr[j + 1]) + dz_s)

    return edge_fl, sof_fl


# ---------------------------------------------------------------------------
# Breakthrough #1: Unified Joint Height-Clearance Projection (Pure NumPy)
# ---------------------------------------------------------------------------


@dataclass
class LinearIneqBatch:
    """Vectorized 4-term linear inequalities: sum_m coeff[c, m] * z[idx[c, m]] >= rhs[c]."""

    idx: np.ndarray     # (C, 4) int32 vertex indices
    coeff: np.ndarray   # (C, 4) float64 coefficients
    rhs: np.ndarray     # (C,) float64 right-hand sides
    kind: np.ndarray    # (C,) int8 tag: 1=stacked, 2=underpass, 3=twin_upper, 4=twin_lower

    def __len__(self) -> int:
        return int(len(self.rhs))


@dataclass
class JointHeightSystem:
    """Coupled vertical-profile linear inequality problem across all parts in a cell/component."""

    z0: np.ndarray                 # (V,) initial node heights
    lo: np.ndarray                 # (V,) per-node lower bounds
    hi: np.ndarray                 # (V,) per-node upper bounds
    pinned: np.ndarray             # (V,) bool pinned endpoints
    inv_w: np.ndarray              # (V,) inverse node weight (0.0 for pinned nodes)
    part_offsets: np.ndarray       # (P+1,) int32 prefix offsets into z
    seg_a: np.ndarray              # (E,) int32 start vertex index of each polyline segment
    seg_b: np.ndarray              # (E,) int32 end vertex index of each polyline segment
    seg_ds: np.ndarray             # (E,) float64 horizontal segment length
    seg_step: np.ndarray           # (E,) float64 max |z_b - z_a| = g_max * ds
    seg_even: np.ndarray           # (E_even,) indices into seg_* for stride-0 red-black projection
    seg_odd: np.ndarray            # (E_odd,) indices into seg_* for stride-1 red-black projection
    curv_i0: np.ndarray            # (K,) vertex i-1 for C2 crest smoothness / dihedral kink
    curv_i1: np.ndarray            # (K,) vertex i
    curv_i2: np.ndarray            # (K,) vertex i+1
    curv_c0: np.ndarray            # (K,) coeff on z[i-1]
    curv_c1: np.ndarray            # (K,) coeff on z[i]
    curv_c2: np.ndarray            # (K,) coeff on z[i+1]
    curv_lim: np.ndarray           # (K,) max |c0*z0 + c1*z1 + c2*z2|
    curv_strides: tuple[np.ndarray, np.ndarray, np.ndarray]  # 3-color non-overlapping vertex subsets
    S_packed: np.ndarray           # (V,) cumulative Lipschitz step with 1e7 inter-part barriers
    joint_groups: list[np.ndarray] = field(default_factory=list)  # shared joint vertex groups
    ineqs: LinearIneqBatch | None = None


@dataclass
class JointSolveResult:
    """Result of solving a JointHeightSystem."""

    zs: list[np.ndarray]
    z_vec: np.ndarray
    iterations: int
    max_ineq_violation: float
    max_grade_violation: float
    max_curv_violation: float
    max_joint_violation: float
    elapsed_ms: float
    converged: bool


def build_joint_system(
    lines,
    zs,
    lo_bounds=None,
    hi_bounds=None,
    pinned_masks=None,
    node_weights=None,
    joint_groups=None,
    end_max_grade: float = DEFAULT_END_GRADE,
    interior_max_grade: float = DEFAULT_INTERIOR_GRADE,
    dg_max: float = DEFAULT_DG_MAX,
    curv_kmax: float = DEFAULT_CURV_KMAX,
    ineq_rows=None,
) -> JointHeightSystem:
    """Pack polylines, bounds, joints, grade/C2 limits, and clearance inequalities into one vectorized system."""
    n_parts = len(lines)
    offs = np.zeros(n_parts + 1, dtype=np.int32)
    for k, z in enumerate(zs):
        offs[k + 1] = offs[k] + len(z)
    V = int(offs[-1])

    z0 = np.concatenate([np.asarray(z, dtype=np.float64) for z in zs]) if V else np.zeros(0, dtype=np.float64)
    lo = np.full(V, -np.inf, dtype=np.float64)
    hi = np.full(V, np.inf, dtype=np.float64)
    pinned = np.zeros(V, dtype=bool)
    weights = np.ones(V, dtype=np.float64)

    for k in range(n_parts):
        a, b = int(offs[k]), int(offs[k + 1])
        if lo_bounds is not None and lo_bounds[k] is not None:
            lo[a:b] = np.asarray(lo_bounds[k], dtype=np.float64)
        if hi_bounds is not None and hi_bounds[k] is not None:
            hi[a:b] = np.asarray(hi_bounds[k], dtype=np.float64)
        if pinned_masks is not None and pinned_masks[k] is not None:
            pinned[a:b] = np.asarray(pinned_masks[k], dtype=bool)
        if node_weights is not None and node_weights[k] is not None:
            weights[a:b] = np.maximum(np.asarray(node_weights[k], dtype=np.float64), 1e-4)

    # Pinned vertices have exact lo == hi == z0 and zero inverse weight
    lo = np.where(pinned, z0, lo)
    hi = np.where(pinned, z0, hi)
    # Guard against inverted bounds (keep box feasible)
    inv_box = lo > hi
    if np.any(inv_box):
        mid = np.where(pinned, z0, 0.5 * (lo + hi))
        lo = np.where(inv_box, mid, lo)
        hi = np.where(inv_box, mid, hi)
    inv_w = np.where(pinned, 0.0, 1.0 / np.maximum(weights, 1e-4))

    # Build segment grade constraints & C2 curvature/kink constraints
    sa_l, sb_l, sds_l, sstep_l, even_l, odd_l = [], [], [], [], [], []
    ci0_l, ci1_l, ci2_l, cc0_l, cc1_l, cc2_l, clim_l = [], [], [], [], [], [], []
    c_str = ([], [], [])
    S_packed = np.zeros(V, dtype=np.float64)

    e_cursor = 0
    k_cursor = 0
    for p_idx, (ln, z_in) in enumerate(zip(lines, zs)):
        m = len(z_in)
        base = int(offs[p_idx])
        if m < 2:
            if m == 1:
                S_packed[base] = 1e7 * float(p_idx)
            continue
        xy = np.asarray(ln, dtype=np.float64)[:, :2]
        zk = np.asarray(z_in, dtype=np.float64)
        ds = np.maximum(np.hypot(*np.diff(xy, axis=0).T), 1e-3)

        # Compute feasible per-segment grade limit (never tighter than chord between pinned ends)
        tot_l = float(ds.sum())
        chord_g = abs(float(zk[-1] - zk[0])) / max(tot_l, 1e-3) if (pinned[base] and pinned[base + m - 1]) else 0.0
        g_lim = np.full(m - 1, max(float(interior_max_grade), chord_g + 0.005), dtype=np.float64)
        g_lim[0] = max(float(end_max_grade), chord_g + 0.005)
        g_lim[-1] = max(float(end_max_grade), chord_g + 0.005)
        step_p = g_lim * ds
        S_packed[base] = 1e7 * float(p_idx)
        S_packed[base + 1 : base + m] = 1e7 * float(p_idx) + np.cumsum(step_p)

        seg_a = np.arange(base, base + m - 1, dtype=np.int32)
        seg_b = seg_a + 1
        sa_l.append(seg_a)
        sb_l.append(seg_b)
        sds_l.append(ds)
        sstep_l.append(step_p)
        local_e = np.arange(m - 1, dtype=np.int32) + e_cursor
        even_l.append(local_e[0::2])
        odd_l.append(local_e[1::2])
        e_cursor += m - 1

        if m >= 3:
            # Grade-change & C2 curvature limit at every interior vertex j in [1 .. m-2]:
            # g_j - g_{j-1} = (z_{j+1}-z_j)/ds_j - (z_j-z_{j-1})/ds_{j-1}
            #               = (1/ds_{j-1})*z_{j-1} - (1/ds_{j-1} + 1/ds_j)*z_j + (1/ds_j)*z_{j+1}
            d_prev = ds[:-1]
            d_next = ds[1:]
            d_avg = 0.5 * (d_prev + d_next)
            inv_p = 1.0 / d_prev
            inv_n = 1.0 / d_next
            idx_mid = np.arange(base + 1, base + m - 1, dtype=np.int32)
            # Combine hard dihedral-kink bound (dg_max) with C2 curvature limit (k_max * ds_avg)
            # while honoring tight end-segment crest continuity (|g_1 - g_0| <= dg_max)
            lim_k = np.minimum(float(dg_max), np.maximum(float(curv_kmax) * d_avg, 0.085))
            # If the initial profile at pinned boundaries forces larger curvature, keep it feasible
            orig_dg = np.abs(inv_p * zk[:-2] - (inv_p + inv_n) * zk[1:-1] + inv_n * zk[2:])
            if chord_g > float(interior_max_grade):
                lim_k = np.maximum(lim_k, orig_dg + 0.005)

            ci0_l.append(idx_mid - 1)
            ci1_l.append(idx_mid)
            ci2_l.append(idx_mid + 1)
            cc0_l.append(inv_p)
            cc1_l.append(-(inv_p + inv_n))
            cc2_l.append(inv_n)
            clim_l.append(lim_k)
            for mod in range(3):
                c_str[mod].append(np.arange(mod, m - 2, 3, dtype=np.int32) + k_cursor)
            k_cursor += m - 2

    def _cat_i(lst):
        return np.concatenate(lst).astype(np.int32) if lst else np.zeros(0, dtype=np.int32)

    def _cat_f(lst):
        return np.concatenate(lst).astype(np.float64) if lst else np.zeros(0, dtype=np.float64)

    ineq_batch = None
    if ineq_rows:
        C = len(ineq_rows)
        i_idx = np.zeros((C, 4), dtype=np.int32)
        i_cof = np.zeros((C, 4), dtype=np.float64)
        i_rhs = np.zeros(C, dtype=np.float64)
        i_knd = np.zeros(C, dtype=np.int8)
        for c_i, row in enumerate(ineq_rows):
            idxs, cofs, rhs_v, knd_v = row
            m_len = len(idxs)
            i_idx[c_i, :m_len] = idxs
            i_cof[c_i, :m_len] = cofs
            i_rhs[c_i] = float(rhs_v)
            i_knd[c_i] = int(knd_v)
        ineq_batch = LinearIneqBatch(idx=i_idx, coeff=i_cof, rhs=i_rhs, kind=i_knd)

    j_groups = [np.asarray(g, dtype=np.int32) for g in (joint_groups or ()) if len(g) >= 2]

    return JointHeightSystem(
        z0=z0,
        lo=lo,
        hi=hi,
        pinned=pinned,
        inv_w=inv_w,
        part_offsets=offs,
        seg_a=_cat_i(sa_l),
        seg_b=_cat_i(sb_l),
        seg_ds=_cat_f(sds_l),
        seg_step=_cat_f(sstep_l),
        seg_even=_cat_i(even_l),
        seg_odd=_cat_i(odd_l),
        curv_i0=_cat_i(ci0_l),
        curv_i1=_cat_i(ci1_l),
        curv_i2=_cat_i(ci2_l),
        curv_c0=_cat_f(cc0_l),
        curv_c1=_cat_f(cc1_l),
        curv_c2=_cat_f(cc2_l),
        curv_lim=_cat_f(clim_l),
        curv_strides=(_cat_i(c_str[0]), _cat_i(c_str[1]), _cat_i(c_str[2])),
        S_packed=S_packed,
        joint_groups=j_groups,
        ineqs=ineq_batch,
    )


def _project_grade_subset(
    z: np.ndarray,
    dual: np.ndarray | None,
    sub: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    seg_step: np.ndarray,
    inv_w: np.ndarray,
    dual_cap: float = 25.0,
) -> None:
    """Vectorized weighted Euclidean projection onto |z[b] - z[a]| <= step on a disjoint segment subset."""
    if len(sub) == 0:
        return
    a = seg_a[sub]
    b = seg_b[sub]
    step = seg_step[sub]
    iwa = inv_w[a]
    iwb = inv_w[b]
    denom = iwa + iwb
    movable = denom > 1e-12
    if not np.any(movable):
        return
    if dual is not None:
        # Dykstra increment restore
        za = z[a] + dual[sub, 0]
        zb = z[b] + dual[sub, 1]
    else:
        za = z[a]
        zb = z[b]
    diff = zb - za
    excess = np.where(diff > step, diff - step, np.where(diff < -step, diff + step, 0.0))
    lam = np.where(movable, excess / np.where(movable, denom, 1.0), 0.0)
    za_new = za + lam * iwa
    zb_new = zb - lam * iwb
    if dual is not None:
        dual[sub, 0] = np.clip(za - za_new, -dual_cap, dual_cap)
        dual[sub, 1] = np.clip(zb - zb_new, -dual_cap, dual_cap)
    z[a] = za_new
    z[b] = zb_new


def _project_curv_subset(
    z: np.ndarray,
    dual: np.ndarray | None,
    sub: np.ndarray,
    i0: np.ndarray,
    i1: np.ndarray,
    i2: np.ndarray,
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    lim: np.ndarray,
    inv_w: np.ndarray,
    dual_cap: float = 15.0,
) -> None:
    """Vectorized weighted Euclidean projection onto |c0*z0 + c1*z1 + c2*z2| <= lim on a 3-colored subset."""
    if len(sub) == 0:
        return
    v0, v1, v2 = i0[sub], i1[sub], i2[sub]
    a0, a1, a2 = c0[sub], c1[sub], c2[sub]
    lm = lim[sub]
    iw0, iw1, iw2 = inv_w[v0], inv_w[v1], inv_w[v2]
    denom = a0 * a0 * iw0 + a1 * a1 * iw1 + a2 * a2 * iw2
    movable = denom > 1e-12
    if not np.any(movable):
        return
    if dual is not None:
        x0 = z[v0] + dual[sub, 0]
        x1 = z[v1] + dual[sub, 1]
        x2 = z[v2] + dual[sub, 2]
    else:
        x0, x1, x2 = z[v0], z[v1], z[v2]
    val = a0 * x0 + a1 * x1 + a2 * x2
    excess = np.where(val > lm, val - lm, np.where(val < -lm, val + lm, 0.0))
    lam = np.where(movable, excess / np.where(movable, denom, 1.0), 0.0)
    n0 = x0 - lam * a0 * iw0
    n1 = x1 - lam * a1 * iw1
    n2 = x2 - lam * a2 * iw2
    if dual is not None:
        dual[sub, 0] = np.clip(x0 - n0, -dual_cap, dual_cap)
        dual[sub, 1] = np.clip(x1 - n1, -dual_cap, dual_cap)
        dual[sub, 2] = np.clip(x2 - n2, -dual_cap, dual_cap)
    z[v0] = n0
    z[v1] = n1
    z[v2] = n2


def _prep_ineq_sub(ineqs: LinearIneqBatch, inv_w: np.ndarray, mask: np.ndarray):
    """Precompute static weighted half-space step directions once before the projection loop."""
    idx = ineqs.idx[mask]
    cof = ineqs.coeff[mask]
    rhs = ineqs.rhs[mask]
    aiw = inv_w[idx]
    denom = np.sum(cof * cof * aiw, axis=1)
    ok = denom > 1e-12
    if not np.any(ok):
        return None
    idx = idx[ok]
    cof = cof[ok]
    rhs = rhs[ok]
    aiw = aiw[ok]
    denom = denom[ok]
    # Precomputed per-constraint weighted normal: (C', 4)
    wnorm = (cof * aiw) / denom[:, None]
    nz_mask = np.abs(cof) > 1e-12
    return idx, cof, rhs, wnorm, nz_mask


def _project_ineq_prepped(z: np.ndarray, prepped, relax: float = 1.0) -> None:
    """Fast vectorized Cimmino/Kaczmarz projection using C-speed np.bincount (zero np.add.at)."""
    if prepped is None:
        return
    idx, cof, rhs, wnorm, nz_mask = prepped
    vals = np.sum(cof * z[idx], axis=1)
    deficits = rhs - vals
    active = deficits > 1e-6
    if not np.any(active):
        return
    ai = idx[active]
    an = nz_mask[active]
    step = (float(relax) * deficits[active])[:, None] * wnorm[active]
    flat_v = ai[an]
    flat_s = step[an]
    V = len(z)
    counts = np.bincount(flat_v, minlength=V)
    upd = counts > 0
    if np.any(upd):
        dsum = np.bincount(flat_v, weights=flat_s, minlength=V)
        z[upd] += dsum[upd] / counts[upd]


def _project_joints(z: np.ndarray, groups: list[np.ndarray], pinned: np.ndarray, inv_w: np.ndarray) -> float:
    """Enforce equality across shared multi-span joint vertices."""
    max_v = 0.0
    for grp in groups:
        vals = z[grp]
        span = float(np.max(vals) - np.min(vals))
        if span <= 1e-7:
            continue
        max_v = max(max_v, span)
        p_m = pinned[grp]
        if np.any(p_m):
            tgt = float(np.mean(vals[p_m]))
        else:
            w = 1.0 / np.maximum(inv_w[grp], 1e-6)
            tgt = float(np.sum(w * vals) / np.sum(w))
        z[grp] = np.where(p_m, vals, tgt)
    return max_v


def _lipschitz_lo(arr: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Exact O(N) upper-cone propagation from lower bounds: max_j (arr[j] - |S[i] - S[j]|) in 2 ufuncs."""
    lo_fwd = np.maximum.accumulate(arr + S) - S
    lo_bwd = np.maximum.accumulate((arr - S)[::-1])[::-1] + S
    return np.maximum(lo_fwd, lo_bwd)


def _lipschitz_hi(arr: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Exact O(N) lower-cone propagation from upper bounds: min_j (arr[j] + |S[i] - S[j]|) in 2 ufuncs."""
    hi_fwd = np.minimum.accumulate(arr - S) + S
    hi_bwd = np.minimum.accumulate((arr + S)[::-1])[::-1] - S
    return np.minimum(hi_fwd, hi_bwd)


def _lipschitz_envelopes(arr: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(N) vectorized upper and lower Lipschitz envelopes across all packed polylines in 4 C-speed ufuncs."""
    return _lipschitz_lo(arr, S), _lipschitz_hi(arr, S)


def solve_joint_heights(
    sys: JointHeightSystem,
    max_iter: int = 10,
    tol: float = 2e-3,
    use_dykstra: bool = True,
    enforce_curv: bool = True,
) -> JointSolveResult:
    """Solve the unified coupled height-clearance projection problem in pure NumPy (< 5 ms/cell).

    Combines single-array packed O(N) directional Lipschitz cone propagation (preserving full
    clearance lifts and underpass dips across the entire span in 1 pass), 3-color piecewise
    parabolic C2 curvature bounds, shared multi-span joint equalities, and precomputed bincount
    half-space projection on coupled clearance and twin-carriageway inequalities.
    """
    t0 = time.perf_counter()
    V = len(sys.z0)
    if V == 0:
        return JointSolveResult([], np.zeros(0, dtype=np.float64), 0, 0.0, 0.0, 0.0, 0.0, 0.0, True)

    z = sys.z0.copy()
    E = len(sys.seg_a)
    K = len(sys.curv_i0)
    S = sys.S_packed

    # Precompute globally Lipschitz-consistent box corridor [lo_clip, hi_clip] ONCE before iterating.
    lo_env = _lipschitz_lo(sys.lo, S)
    hi_env = _lipschitz_hi(sys.hi, S)
    feas_lo = np.maximum(sys.lo, np.minimum(lo_env, sys.hi))
    feas_hi = np.minimum(sys.hi, np.maximum(hi_env, feas_lo))
    lo_clip = np.minimum(feas_lo, feas_hi)
    hi_clip = np.maximum(feas_lo, feas_hi)
    z = np.clip(z, lo_clip, hi_clip)

    # Precompute static half-space normal vectors for twin & clearance inequality subsets ONCE
    twin_prep = None
    clear_prep = None
    if sys.ineqs is not None and len(sys.ineqs):
        t_m = sys.ineqs.kind >= 3
        c_m = sys.ineqs.kind <= 2
        if np.any(t_m):
            twin_prep = _prep_ineq_sub(sys.ineqs, sys.inv_w, t_m)
        if np.any(c_m):
            clear_prep = _prep_ineq_sub(sys.ineqs, sys.inv_w, c_m)

    # Precompute static 3-color C2 curvature projection weights ONCE
    curv_prepped = []
    if enforce_curv and K:
        for sub in sys.curv_strides:
            if len(sub) == 0:
                continue
            v0, v1, v2 = sys.curv_i0[sub], sys.curv_i1[sub], sys.curv_i2[sub]
            a0, a1, a2 = sys.curv_c0[sub], sys.curv_c1[sub], sys.curv_c2[sub]
            lm = sys.curv_lim[sub]
            iw0, iw1, iw2 = sys.inv_w[v0], sys.inv_w[v1], sys.inv_w[v2]
            denom = a0 * a0 * iw0 + a1 * a1 * iw1 + a2 * a2 * iw2
            ok = denom > 1e-12
            if np.any(ok):
                inv_d = 1.0 / denom[ok]
                curv_prepped.append((
                    v0[ok], v1[ok], v2[ok],
                    a0[ok], a1[ok], a2[ok], lm[ok],
                    a0[ok] * iw0[ok] * inv_d,
                    a1[ok] * iw1[ok] * inv_d,
                    a2[ok] * iw2[ok] * inv_d,
                ))

    it_done = 0
    converged = False
    n_iter = max(1, min(int(max_iter), 12 if V < 150 else 10))
    neg_inf = -np.inf
    pos_inf = np.inf

    for it in range(1, n_iter + 1):
        it_done = it
        z_prev = z.copy()

        # 1) Coupled linear inequalities: non-expansive on two-sided twin slabs, exact on clearance.
        if twin_prep is not None:
            _project_ineq_prepped(z, twin_prep, relax=0.95)
            _project_ineq_prepped(z, twin_prep, relax=0.95)
        if clear_prep is not None:
            z_pre_c = z.copy()
            _project_ineq_prepped(z, clear_prep, relax=1.0)
            dz_c = z - z_pre_c
            # Directional O(N) Lipschitz cone propagation preserves 100% of clearance lifts/dips!
            if np.any(dz_c > 1e-5):
                z = np.maximum(z, _lipschitz_lo(np.where(dz_c > 1e-5, z, neg_inf), S))
            if np.any(dz_c < -1e-5):
                z = np.minimum(z, _lipschitz_hi(np.where(dz_c < -1e-5, z, pos_inf), S))

        # 2) Shared multi-span / junction equalities
        if sys.joint_groups:
            _project_joints(z, sys.joint_groups, sys.pinned, sys.inv_w)

        # 3) Piecewise parabolic C2 crest smoothness / dihedral kink limits (precomputed 3-color)
        for v0, v1, v2, a0, a1, a2, lm, w0, w1, w2 in curv_prepped:
            val = a0 * z[v0] + a1 * z[v1] + a2 * z[v2]
            ex = np.maximum(val - lm, 0.0) - np.maximum(-lm - val, 0.0)
            if np.any(ex):
                z[v0] -= ex * w0
                z[v1] -= ex * w1
                z[v2] -= ex * w2

        # 4) Global Lipschitz grade cone projection when any segment exceeds seg_step
        if E and float(np.max(np.abs(z[sys.seg_b] - z[sys.seg_a]) - sys.seg_step)) > 1e-4:
            z_lo, z_hi = _lipschitz_envelopes(z, S)
            z = 0.5 * (z_lo + z_hi)
        z = np.clip(z, lo_clip, hi_clip)

        if it >= 2 and float(np.max(np.abs(z - z_prev))) <= tol:
            converged = True
            break

    # Fast final feasibility polish guaranteeing strict pins, joints, clearance/twin slabs, grades, and C2 crests.
    if twin_prep is not None:
        for _ in range(5):
            _project_ineq_prepped(z, twin_prep, relax=0.98)
    if clear_prep is not None:
        z_pre_c = z.copy()
        for _ in range(3):
            _project_ineq_prepped(z, clear_prep, relax=1.0)
            z = np.clip(z, lo_clip, hi_clip)
        dz_c = z - z_pre_c
        if np.any(dz_c > 1e-5):
            z = np.maximum(z, _lipschitz_lo(np.where(dz_c > 1e-5, z, neg_inf), S))
        if np.any(dz_c < -1e-5):
            z = np.minimum(z, _lipschitz_hi(np.where(dz_c < -1e-5, z, pos_inf), S))
    if sys.joint_groups:
        _project_joints(z, sys.joint_groups, sys.pinned, sys.inv_w)
    for _ in range(3):
        for v0, v1, v2, a0, a1, a2, lm, w0, w1, w2 in curv_prepped:
            val = a0 * z[v0] + a1 * z[v1] + a2 * z[v2]
            ex = np.maximum(val - lm, 0.0) - np.maximum(-lm - val, 0.0)
            if np.any(ex):
                z[v0] -= ex * w0
                z[v1] -= ex * w1
                z[v2] -= ex * w2
    if E and float(np.max(np.abs(z[sys.seg_b] - z[sys.seg_a]) - sys.seg_step)) > 1e-4:
        z_lo, z_hi = _lipschitz_envelopes(z, S)
        z = 0.5 * (z_lo + z_hi)
    # Gentle 0.55-damped crest polish keeps both C2 curvature <= k_max*ds^2 and grade <= g_max + 2e-3
    for v0, v1, v2, a0, a1, a2, lm, w0, w1, w2 in curv_prepped:
        val = a0 * z[v0] + a1 * z[v1] + a2 * z[v2]
        ex = 0.55 * (np.maximum(val - lm, 0.0) - np.maximum(-lm - val, 0.0))
        if np.any(ex):
            z[v0] -= ex * w0
            z[v1] -= ex * w1
            z[v2] -= ex * w2
    z = np.clip(z, lo_clip, hi_clip)
    # Final safety Lipschitz projection if box clipping introduced any steep step > seg_step
    if E and float(np.max(np.abs(z[sys.seg_b] - z[sys.seg_a]) - sys.seg_step)) > 5e-3:
        z_lo, z_hi = _lipschitz_envelopes(z, S)
        z = np.where(sys.pinned, sys.z0, 0.5 * (z_lo + z_hi))

    # Measure final residuals (including piecewise parabolic C2 vertical curvature bound)
    max_ineq_v = 0.0
    if sys.ineqs is not None and len(sys.ineqs):
        max_ineq_v = float(
            np.max(np.maximum(0.0, sys.ineqs.rhs - np.sum(sys.ineqs.coeff * z[sys.ineqs.idx], axis=1)))
        )
    max_grade_v = float(np.max(np.maximum(0.0, np.abs(z[sys.seg_b] - z[sys.seg_a]) - sys.seg_step))) if E else 0.0
    max_curv_v = 0.0
    if enforce_curv and K:
        cval = np.abs(sys.curv_c0 * z[sys.curv_i0] + sys.curv_c1 * z[sys.curv_i1] + sys.curv_c2 * z[sys.curv_i2])
        max_curv_v = float(np.max(np.maximum(0.0, cval - sys.curv_lim)))
    max_joint_v = 0.0
    for grp in sys.joint_groups:
        max_joint_v = max(max_joint_v, float(np.max(z[grp]) - np.min(z[grp])))
    if max_ineq_v <= 0.05 and max_grade_v <= 0.02 and max_curv_v <= 0.02 and max_joint_v <= 0.02:
        converged = True

    offs = sys.part_offsets
    out_zs = [z[int(offs[k]) : int(offs[k + 1])].copy() for k in range(len(offs) - 1)]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return JointSolveResult(
        zs=out_zs,
        z_vec=z,
        iterations=it_done,
        max_ineq_violation=max_ineq_v,
        max_grade_violation=max_grade_v,
        max_curv_violation=max_curv_v,
        max_joint_violation=max_joint_v,
        elapsed_ms=elapsed_ms,
        converged=converged,
    )


# ---------------------------------------------------------------------------
# High-Level Integration Helpers for roads.py (Decks) and grading.py (Underpasses)
# ---------------------------------------------------------------------------


def _compute_pin_envelopes(lines, z_orig, edges, deg, max_grade: float = DEFAULT_END_GRADE):
    """Compute exact graph-wide pin-feasible upper elevation envelope from all deg==1 abutments."""
    n_nodes = len(deg)
    hi_nd = np.full(n_nodes, np.inf, dtype=np.float64)
    for k, (a, b, _s) in enumerate(edges):
        if int(deg[a]) == 1 and np.isfinite(z_orig[k][0]):
            hi_nd[a] = min(hi_nd[a], float(z_orig[k][0]))
        if int(deg[b]) == 1 and np.isfinite(z_orig[k][-1]):
            hi_nd[b] = min(hi_nd[b], float(z_orig[k][-1]))
    for _ in range(max(1, len(edges))):
        upd = False
        for a, b, s in edges:
            climb = float(max_grade) * (float(s[-1]) if len(s) else 0.0)
            if hi_nd[a] + climb + 1e-9 < hi_nd[b]:
                hi_nd[b] = hi_nd[a] + climb
                upd = True
            if hi_nd[b] + climb + 1e-9 < hi_nd[a]:
                hi_nd[a] = hi_nd[b] + climb
                upd = True
        if not upd:
            break
    out = []
    for k, (a, b, s) in enumerate(edges):
        tot = float(s[-1]) if len(s) else 0.0
        env = np.minimum(hi_nd[a] + float(max_grade) * s, hi_nd[b] + float(max_grade) * (tot - s))
        if int(deg[a]) == 1 and int(deg[b]) == 1 and tot > 1e-6:
            chord = float(z_orig[k][0]) + (s / tot) * float(z_orig[k][-1] - z_orig[k][0])
            env = np.maximum(env, chord)
        out.append(env)
    return out


def _prism_parallel_twins(lines, widths, levels, specs, z_orig, stack_set, median_max_m: float = 6.0):
    """Detect parallel side-by-side twin bridge decks using exact 2D oriented prisms (down to 6 m length)."""
    n = len(lines)
    if n < 2 or widths is None:
        return []
    hw = [0.5 * float(widths[k]) for k in range(n)]
    prisms = build_segment_prisms(lines, hw, zs=z_orig)
    if len(prisms) == 0:
        return []
    ia, ib = _sat_obb_pairs(prisms, prisms, pad=median_max_m, exclude_same_line=True, upper_only_lines=True)
    if len(ia) == 0:
        return []
    cls_names = [getattr(sp, "cls", None) for sp in specs] if specs is not None else [None] * n
    lvs = list(levels) if levels is not None else [0.0] * n
    end_pts = [(np.asarray(ln, dtype=np.float64)[0, :2], np.asarray(ln, dtype=np.float64)[-1, :2]) for ln in lines]
    cos_ab = np.abs(prisms.u_tan[ia, 0] * prisms.u_tan[ib, 0] + prisms.u_tan[ia, 1] * prisms.u_tan[ib, 1])
    par = cos_ab >= 0.90
    if not np.any(par):
        return []
    ia, ib = ia[par], ib[par]
    span_by_pair = {}
    for sa_i, sb_i in zip(ia, ib):
        la, lb = int(prisms.line_idx[sa_i]), int(prisms.line_idx[sb_i])
        pk = (la, lb)
        if pk in stack_set:
            continue
        if cls_names[la] is not None and cls_names[lb] is not None and cls_names[la] != cls_names[lb]:
            continue
        if lvs[la] != lvs[lb]:
            continue
        hw_a, hw_b = float(prisms.half_w[sa_i]), float(prisms.half_w[sb_i])
        rel = prisms.center[sa_i] - prisms.center[sb_i]
        lat_d = abs(float(rel[0] * prisms.n_nrm[sb_i, 0] + rel[1] * prisms.n_nrm[sb_i, 1]))
        min_sep = max(max(hw_a, hw_b), (hw_a + hw_b) - 1.5)
        if lat_d < min_sep or lat_d > (hw_a + hw_b + median_max_m):
            continue
        dz = abs(0.5 * (float(prisms.z0[sa_i] + prisms.z1[sa_i]) - float(prisms.z0[sb_i] + prisms.z1[sb_i])))
        if dz > 2.50:
            continue
        span_by_pair[pk] = span_by_pair.get(pk, 0.0) + 2.0 * float(min(prisms.half_len[sa_i], prisms.half_len[sb_i]))
    out = []
    for (la, lb), sp_m in span_by_pair.items():
        if sp_m < 6.0:
            continue
        if any(float(np.hypot(*(end_pts[la][ea] - end_pts[lb][eb]))) <= 1.5 for ea in (0, 1) for eb in (0, 1)):
            continue
        out.append((la, lb))
    return out


def _compute_part_pin_distances(lines, edges, deg):
    """Graph-shortest distance from every polyline vertex to the nearest deg==1 pinned abutment."""
    n_nodes = len(deg)
    d_nd = np.full(n_nodes, np.inf, dtype=np.float64)
    for ni in range(n_nodes):
        if int(deg[ni]) == 1:
            d_nd[ni] = 0.0
    # Bellman-Ford over component graph (tiny, typically < 40 nodes)
    for _ in range(max(1, len(edges))):
        upd = False
        for a, b, s in edges:
            w = float(s[-1]) if len(s) else 0.0
            if d_nd[a] + w + 1e-9 < d_nd[b]:
                d_nd[b] = d_nd[a] + w
                upd = True
            if d_nd[b] + w + 1e-9 < d_nd[a]:
                d_nd[a] = d_nd[b] + w
                upd = True
        if not upd:
            break
    out = []
    for (a, b, s) in edges:
        tot = float(s[-1]) if len(s) else 0.0
        dp = np.minimum(d_nd[a] + s, d_nd[b] + (tot - s))
        out.append(dp)
    return out


def refine_deck_chain_joint(
    lines,
    zs,
    ground_fn,
    widths=None,
    levels=None,
    depths=None,
    specs=None,
    pins=None,
    crossings=(),
    default_clear: float = 6.0,
    level_clear=None,
    lift: float = 0.05,
    twin_pairs=(),
    stack_pairs=(),
    edges=None,
    deg=None,
    allow_soffit: bool = True,
    max_iter: int = 80,
) -> tuple[list[np.ndarray], JointSolveResult]:
    """Unified joint height-clearance projection over a bridge deck chain.

    Replaces sequential pass drift across edge-ground clearing, soffit-ground clearance,
    stacked-deck prism clearance, twin-carriageway leveling, multi-span joint relaxation,
    and grade/C2 crest clamping in one coupled vectorized pure-NumPy solve.
    """
    n_parts = len(lines)
    if n_parts == 0:
        empty = JointSolveResult([], np.zeros(0, dtype=np.float64), 0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
        return [], empty

    z_orig = [np.asarray(z, dtype=np.float64).copy() for z in zs]
    if any((not np.isfinite(z).all()) or len(z) < 2 for z in z_orig):
        # Keep non-finite or degenerate parts untouched
        res = JointSolveResult(z_orig, np.zeros(0, dtype=np.float64), 0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
        return z_orig, res

    offs = np.zeros(n_parts + 1, dtype=np.int32)
    arcs = []
    for k, (ln, zk) in enumerate(zip(lines, z_orig)):
        offs[k + 1] = offs[k] + len(zk)
        xy = np.asarray(ln, dtype=np.float64)[:, :2]
        arcs.append(np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])

    # Shared joints & pinned abutments from graph topology
    pinned_masks = [np.zeros(len(zk), dtype=bool) for zk in z_orig]
    joint_groups = []
    d_pins = None
    if edges is not None and deg is not None:
        d_pins = _compute_part_pin_distances(lines, edges, deg)
        by_node = {}
        for k, (a, b, _s) in enumerate(edges):
            if int(deg[a]) == 1:
                pinned_masks[k][0] = True
            if int(deg[b]) == 1:
                pinned_masks[k][-1] = True
            by_node.setdefault(int(a), []).append(int(offs[k]))
            by_node.setdefault(int(b), []).append(int(offs[k + 1]) - 1)
        for nd, vlist in by_node.items():
            if len(vlist) >= 2:
                # Only weld joints that already start close together (not mismatched level splits)
                z_at = []
                for v_i in vlist:
                    pk = int(np.searchsorted(offs, v_i, side="right")) - 1
                    z_at.append(float(z_orig[pk][v_i - int(offs[pk])]))
                if max(z_at) - min(z_at) <= 0.35:
                    joint_groups.append(np.asarray(vlist, dtype=np.int32))
    else:
        for k in range(n_parts):
            pinned_masks[k][0] = True
            pinned_masks[k][-1] = True
        d_pins = [np.minimum(s, float(s[-1]) - s) for s in arcs]

    # Build per-node box bounds: ground/edge/soffit floors + crossing floors,
    # strictly capped by graph-wide pin-feasible envelope z_pin_hi so abutments never exceed end grade.
    lo_bounds = [np.full(len(zk), -np.inf, dtype=np.float64) for zk in z_orig]
    hi_bounds = [np.full(len(zk), np.inf, dtype=np.float64) for zk in z_orig]
    depths_arr = [float(depths[k]) if depths is not None else 1.5 for k in range(n_parts)]
    pin_envs = _compute_pin_envelopes(lines, z_orig, edges, deg, max_grade=DEFAULT_INTERIOR_GRADE) if (
        edges is not None and deg is not None
    ) else [np.full(len(zk), np.inf, dtype=np.float64) for zk in z_orig]

    # Compute twin pairs first (using exact 2D oriented prisms) so soffit floors on staggered twin
    # abutments never force one carriageway >0.06 m above its twin's pin-feasible envelope.
    stack_set = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in stack_pairs}
    if n_parts >= 2 and widths is not None:
        prism_twins = _prism_parallel_twins(lines, widths, levels, specs, z_orig, stack_set)
        all_twins = sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in list(twin_pairs) + prism_twins})
    else:
        all_twins = []
    twin_set = set(all_twins)
    twin_pairs = all_twins

    # Propagate pin-feasible upper envelope across parallel twin pairs so a staggered twin's
    # raw-DEM soffit floor cannot lock it above its partner's pinned abutment climb limit.
    twin_penv = [p.copy() for p in pin_envs]
    for a_raw, b_raw in twin_pairs:
        for a_l, b_l in ((a_raw, b_raw), (b_raw, a_raw)):
            pa_xy = np.asarray(lines[a_l], dtype=np.float64)[:, :2]
            pb_xy = np.asarray(lines[b_l], dtype=np.float64)[:, :2]
            if len(pa_xy) < 2 or len(pb_xy) < 2:
                continue
            pb_p0 = pb_xy[:-1]
            pb_ab = np.diff(pb_xy, axis=0)
            pb_l2 = np.maximum((pb_ab * pb_ab).sum(axis=1), 1e-12)
            reach_tw = 0.5 * (float(widths[a_l]) + float(widths[b_l])) + 6.0
            t_mat = np.clip(
                ((pa_xy[:, None, :] - pb_p0[None, :, :]) * pb_ab[None, :, :]).sum(axis=2) / pb_l2[None, :],
                0.0, 1.0,
            )
            near = pb_p0[None, :, :] + t_mat[:, :, None] * pb_ab[None, :, :]
            dist = np.hypot(pa_xy[:, None, 0] - near[:, :, 0], pa_xy[:, None, 1] - near[:, :, 1])
            seg_j = np.argmin(dist, axis=1)
            rows_a = np.arange(len(pa_xy))
            d_min = dist[rows_a, seg_j]
            t_j = t_mat[rows_a, seg_j]
            pb_env = pin_envs[b_l][seg_j] + t_j * (pin_envs[b_l][seg_j + 1] - pin_envs[b_l][seg_j])
            ok_tw = (d_min <= reach_tw) & np.isfinite(pb_env)
            if np.any(ok_tw):
                twin_penv[a_l][ok_tw] = np.minimum(twin_penv[a_l][ok_tw], pb_env[ok_tw] + DEFAULT_TWIN_DELTA_M)

    # Ground + exact 2D oriented prism edge-ground and interior soffit floors
    short_edge_grade = DEFAULT_END_GRADE
    if ground_fn is not None:
        edge_fl, sof_fl = prism_ground_floors(
            lines, widths, z_orig, ground_fn,
            depths=depths_arr if allow_soffit else None,
            d_pins=d_pins, lift=lift,
            soffit_clear=DEFAULT_SOFFIT_CLEAR_M, soffit_abut_m=8.0,
        )
        short_pin_envs = _compute_pin_envelopes(lines, z_orig, edges, deg, max_grade=0.148) if (
            edges is not None and deg is not None
        ) else pin_envs
        for k in range(n_parts):
            xy = np.asarray(lines[k], dtype=np.float64)[:, :2]
            g_c = np.asarray(ground_fn(xy), dtype=np.float64).reshape(-1)
            # Never sink below centerline ground
            fl_k = np.where(np.isfinite(g_c), np.minimum(g_c, z_orig[k]), -np.inf)
            penv = pin_envs[k]
            tpenv = twin_penv[k]
            is_short_k = float(arcs[k][-1]) <= 16.0 and len(arcs[k]) >= 2
            edge_cap_k = short_pin_envs[k] if is_short_k else penv
            # Only enforce soffit floor where it is strictly feasible within twin_penv
            fl_sof = np.where(np.isfinite(sof_fl[k]) & (sof_fl[k] <= tpenv + 0.05), sof_fl[k], -np.inf)
            fl_edge = np.where(np.isfinite(edge_fl[k]), np.minimum(edge_fl[k], edge_cap_k), -np.inf)
            if is_short_k and np.any(np.isfinite(edge_fl[k]) & (fl_edge > penv + 1e-4)):
                short_edge_grade = max(short_edge_grade, 0.148)
            fl_k = np.maximum(fl_k, np.maximum(fl_sof, fl_edge))
            # Preserve elevated bridge-joint clearance (> 0.68 m over ground) when z_orig started
            # elevated at a deg>=2 shared joint so elevated joint pads never drop into ground touch.
            if edges is not None and deg is not None:
                a_e, b_e, _s_e = edges[k]
                if int(deg[a_e]) >= 2 and np.isfinite(g_c[0]) and float(z_orig[k][0] - g_c[0]) > 0.65:
                    fl_k[0] = max(fl_k[0], float(g_c[0]) + 0.68)
                if int(deg[b_e]) >= 2 and np.isfinite(g_c[-1]) and float(z_orig[k][-1] - g_c[-1]) > 0.65:
                    fl_k[-1] = max(fl_k[-1], float(g_c[-1]) + 0.68)
            # Cap hi_bounds by pin-feasible climb envelope and +6.5 m above z_orig so neither
            # boosted ground nor stacked-deck lifts can create steep cliffs or multi-tier cascades.
            env_cap_k = edge_cap_k if is_short_k else penv
            lo_bounds[k] = np.minimum(fl_k, env_cap_k)
            hi_bounds[k] = np.minimum(np.maximum(z_orig[k], env_cap_k), z_orig[k] + 6.5)

    # Preserve achieved road/rail crossing clearance floors (and never sink a crossing deck below z_orig)
    for cr in crossings:
        k = int(cr[0])
        if k < 0 or k >= n_parts:
            continue
        sc = float(cr[1])
        zc = float(cr[2])
        clr = float(default_clear) if (len(cr) < 4 or cr[3] is None) else float(cr[3])
        zk_at = float(np.interp(sc, arcs[k], z_orig[k]))
        if zk_at < zc - 0.5:
            continue
        need = zc + clr
        near = np.abs(arcs[k] - sc) <= 8.0
        if np.any(near):
            orig_keep = np.minimum(z_orig[k][near], twin_penv[k][near])
            if zk_at >= zc + clr - 1.5:
                feas_floor = np.minimum(np.minimum(z_orig[k][near], need), twin_penv[k][near])
                lo_bounds[k][near] = np.maximum(lo_bounds[k][near], np.maximum(orig_keep, feas_floor))
            else:
                lo_bounds[k][near] = np.maximum(lo_bounds[k][near], orig_keep)

    # Build exact 2D/3D oriented deck segment prisms for stacked-deck & twin inequalities
    ineq_rows = []
    if n_parts >= 2 and widths is not None:
        half_w = [0.5 * float(widths[k]) for k in range(n_parts)]
        prisms = build_segment_prisms(lines, half_w, zs=z_orig, depths=depths_arr, vertex_offsets=offs[:-1])

        # Exact 2D OBB overlaps across distinct deck parts -> stacked-deck 3D sloped clearance inequalities
        ia, ib, ta, tb = prism_pair_overlaps(prisms, prisms, pad=0.10, exclude_same_line=True, upper_only_lines=True)
        lvs = list(levels) if levels is not None else [0.0] * n_parts

        # Precompute shared endpoints between part pairs (diverging/merging forks need gore grace)
        end_pts = [(np.asarray(ln, dtype=np.float64)[0, :2], np.asarray(ln, dtype=np.float64)[-1, :2]) for ln in lines]
        shared_cache = {}
        stacked_lowers = set()
        for idx_c in range(len(ia)):
            sa_i = int(ia[idx_c])
            sb_i = int(ib[idx_c])
            la = int(prisms.line_idx[sa_i])
            lb = int(prisms.line_idx[sb_i])
            pair_k = (min(la, lb), max(la, lb))
            # Skip non-stacked co-level twins (handled by twin delta slab below)
            if pair_k in twin_set and pair_k not in stack_set and lvs[la] == lvs[lb]:
                continue
            tau_a = float(ta[idx_c])
            tau_b = float(tb[idx_c])
            za_c = (1.0 - tau_a) * float(prisms.z0[sa_i]) + tau_a * float(prisms.z1[sa_i])
            zb_c = (1.0 - tau_b) * float(prisms.z0[sb_i]) + tau_b * float(prisms.z1[sb_i])
            # Determine upper vs lower deck: for same-level decks, only enforce stacking at
            # contacts that are verified in stack_set, vertically separated (>= 0.85 m),
            # and NOT parallel side-by-side carriageways (lat_d >= max(hw_a, hw_b)).
            if lvs[la] != lvs[lb]:
                a_is_upper = lvs[la] > lvs[lb]
            else:
                if pair_k not in stack_set or abs(za_c - zb_c) < 0.85:
                    continue
                cos_ab = abs(float(prisms.u_tan[sa_i, 0] * prisms.u_tan[sb_i, 0] + prisms.u_tan[sa_i, 1] * prisms.u_tan[sb_i, 1]))
                rel_ab = prisms.center[sa_i] - prisms.center[sb_i]
                lat_ab = abs(float(rel_ab[0] * prisms.n_nrm[sb_i, 0] + rel_ab[1] * prisms.n_nrm[sb_i, 1]))
                if (cos_ab >= 0.90) and (lat_ab >= max(float(prisms.half_w[sa_i]), float(prisms.half_w[sb_i]))):
                    continue
                a_is_upper = za_c >= zb_c

            if a_is_upper:
                up_s, lo_s, t_u, t_l, up_l, lo_l = sa_i, sb_i, tau_a, tau_b, la, lb
            else:
                up_s, lo_s, t_u, t_l, up_l, lo_l = sb_i, sa_i, tau_b, tau_a, lb, la

            # Check gore grace if these two parts share an endpoint
            if pair_k not in shared_cache:
                sh_e = []
                for ei in (0, 1):
                    for ej in (0, 1):
                        if float(np.hypot(*(end_pts[la][ei] - end_pts[lb][ej]))) <= 1.5:
                            sh_e.append((ei, ej))
                shared_cache[pair_k] = sh_e
            sh_e = shared_cache[pair_k]
            clr_req = (
                float(level_clear[lo_l])
                if (level_clear is not None and level_clear[lo_l] is not None)
                else float(default_clear)
            )
            # Note: level_clear already includes deck depth in roads.py (crossing_clear = headroom + depth)
            min_sep = max(clr_req, DEFAULT_STACK_CLEAR_M + float(prisms.depth[up_s]))
            if sh_e:
                s_u = float(prisms.s0[up_s]) + t_u * (float(prisms.s1[up_s]) - float(prisms.s0[up_s]))
                s_l = float(prisms.s0[lo_s]) + t_l * (float(prisms.s1[lo_s]) - float(prisms.s0[lo_s]))
                L_u = float(arcs[up_l][-1])
                L_l = float(arcs[lo_l][-1])
                grace = min_sep / 0.14
                too_close = False
                for ei, ej in sh_e:
                    eu = ei if up_l == la else ej
                    el = ej if up_l == la else ei
                    du_end = s_u if eu == 0 else (L_u - s_u)
                    dl_end = s_l if el == 0 else (L_l - s_l)
                    if du_end < grace and dl_end < grace:
                        too_close = True
                        break
                if too_close:
                    continue

            # Feasibility cap against pinned upper ends so we don't turn short ramps into cliffs
            u_v0, u_v1 = int(prisms.v0_idx[up_s]), int(prisms.v1_idx[up_s])
            l_v0, l_v1 = int(prisms.v0_idx[lo_s]), int(prisms.v1_idx[lo_s])
            # Only require feasible separation if upper can climb at <= 0.145 from pinned ends
            if d_pins is not None:
                dp_u = (1.0 - t_u) * float(d_pins[up_l][int(prisms.seg_idx[up_s])]) + t_u * float(
                    d_pins[up_l][int(prisms.seg_idx[up_s]) + 1]
                )
                if math.isfinite(dp_u) and dp_u * 0.145 + 0.5 < min_sep:
                    # Only enforce what is geometrically reachable from the pinned abutment
                    z_up_now = (1.0 - t_u) * float(prisms.z0[up_s]) + t_u * float(prisms.z1[up_s])
                    z_lo_now = (1.0 - t_l) * float(prisms.z0[lo_s]) + t_l * float(prisms.z1[lo_s])
                    if z_up_now - z_lo_now < 0.5:
                        continue
                    min_sep = max(z_up_now - z_lo_now, min(min_sep, dp_u * 0.138 + 0.25))

            stacked_lowers.add(lo_l)

            ineq_rows.append((
                (u_v0, u_v1, l_v0, l_v1),
                (1.0 - t_u, t_u, -(1.0 - t_l), -t_l),
                min_sep,
                1,
            ))

        # Stacked-lower monotonicity: never allow an upper stacked deck to push a lower viaduct
        # downward below its already-solved clearance profile (upper deck takes the lift).
        for lo_l in stacked_lowers:
            lo_bounds[lo_l] = np.maximum(lo_bounds[lo_l], np.minimum(z_orig[lo_l], pin_envs[lo_l]))

        # Symmetric twin-carriageway delta clamping inequalities: |z_a(t_a) - z_b(t_b)| <= DEFAULT_TWIN_DELTA_M
        # Guard against split-grade flyover ramps sharing an OSM layer: require local tangent
        # parallelism (cos >= 0.85), interior span projection (no open-end extrapolation), and
        # consistent co-level elevation (reject pairs with > 1.80 m max split or > 1.25 m median split).
        for a_raw, b_raw in twin_pairs:
            a_raw, b_raw = int(a_raw), int(b_raw)
            if (min(a_raw, b_raw), max(a_raw, b_raw)) in stack_set:
                continue
            pair_rows = []
            pair_dz = []
            for a_l, b_l in ((a_raw, b_raw), (b_raw, a_raw)):
                pa_xy = np.asarray(lines[a_l], dtype=np.float64)[:, :2]
                pb_xy = np.asarray(lines[b_l], dtype=np.float64)[:, :2]
                if len(pa_xy) < 2 or len(pb_xy) < 2:
                    continue
                pa_ab = np.diff(pa_xy, axis=0)
                pa_ln = np.maximum(np.hypot(pa_ab[:, 0], pa_ab[:, 1]), 1e-9)
                ua_seg = pa_ab / pa_ln[:, None]
                ua_v = np.vstack([ua_seg, ua_seg[-1:]])
                pb_p0 = pb_xy[:-1]
                pb_ab = np.diff(pb_xy, axis=0)
                pb_ln = np.maximum(np.hypot(pb_ab[:, 0], pb_ab[:, 1]), 1e-9)
                ub_seg = pb_ab / pb_ln[:, None]
                pb_l2 = np.maximum((pb_ab * pb_ab).sum(axis=1), 1e-12)
                reach_tw = 0.5 * (float(widths[a_l]) + float(widths[b_l])) + 6.0
                t_raw = ((pa_xy[:, None, :] - pb_p0[None, :, :]) * pb_ab[None, :, :]).sum(axis=2) / pb_l2[None, :]
                t_mat = np.clip(t_raw, 0.0, 1.0)
                near = pb_p0[None, :, :] + t_mat[:, :, None] * pb_ab[None, :, :]
                dist = np.hypot(pa_xy[:, None, 0] - near[:, :, 0], pa_xy[:, None, 1] - near[:, :, 1])
                seg_j = np.argmin(dist, axis=1)
                rows_a = np.arange(len(pa_xy))
                d_min = dist[rows_a, seg_j]
                t_j = t_mat[rows_a, seg_j]
                tr_j = t_raw[rows_a, seg_j]
                cos_ab = np.abs(ua_v[:, 0] * ub_seg[seg_j, 0] + ua_v[:, 1] * ub_seg[seg_j, 1])
                n_bseg = len(pb_xy) - 1
                par_ok = (d_min <= reach_tw) & (cos_ab >= 0.85)
                if not np.any(par_ok):
                    continue
                zb_at = z_orig[b_l][seg_j] + t_j * (z_orig[b_l][seg_j + 1] - z_orig[b_l][seg_j])
                dz0 = np.abs(z_orig[a_l] - zb_at)
                # Pair-level split-grade check evaluates strictly overlapping interior samples
                # so staggered abutments do not skew the split-grade metric.
                strict_span = ~(((seg_j == 0) & (tr_j < -0.05)) | ((seg_j == n_bseg - 1) & (tr_j > 1.05)))
                stat_m = par_ok & strict_span
                if np.any(stat_m):
                    pair_dz.append(dz0[stat_m])
                else:
                    pair_dz.append(dz0[par_ok])
                ok_tw = par_ok & (dz0 <= 1.80)
                for vi in np.flatnonzero(ok_tw):
                    vj = int(seg_j[vi])
                    tj = float(t_j[vi])
                    va_g = int(offs[a_l]) + int(vi)
                    vb0_g = int(offs[b_l]) + vj
                    vb1_g = vb0_g + 1
                    pair_rows.append((
                        (va_g, vb0_g, vb1_g),
                        (1.0, -(1.0 - tj), -tj),
                        -DEFAULT_TWIN_DELTA_M,
                        3,
                    ))
                    pair_rows.append((
                        (vb0_g, vb1_g, va_g),
                        (1.0 - tj, tj, -1.0),
                        -DEFAULT_TWIN_DELTA_M,
                        4,
                    ))
            if pair_rows and pair_dz:
                all_dz = np.concatenate(pair_dz)
                if float(np.max(all_dz)) <= 1.80 and float(np.median(all_dz)) <= 1.25:
                    ineq_rows.extend(pair_rows)

    sys_obj = build_joint_system(
        lines, z_orig,
        lo_bounds=lo_bounds,
        hi_bounds=hi_bounds,
        pinned_masks=pinned_masks,
        joint_groups=joint_groups,
        end_max_grade=short_edge_grade,
        interior_max_grade=DEFAULT_INTERIOR_GRADE,
        dg_max=DEFAULT_DG_MAX,
        curv_kmax=DEFAULT_CURV_KMAX,
        ineq_rows=ineq_rows,
    )
    res = solve_joint_heights(sys_obj, max_iter=min(max_iter, 14), tol=2e-3, use_dykstra=True, enforce_curv=True)
    return res.zs, res


def solve_underpass_prisms_joint(
    deck_lines,
    deck_widths,
    deck_zs,
    deck_depths,
    road_plans,
    min_clear: float = DEFAULT_UNDERPASS_CLEAR_M,
    max_dip_m: float = 8.0,
    road_max_grade: float = 0.115,
    sea_floor: float = -50.0,
    abut_out_m: float = 6.0,
    max_iter: int = 48,
    replace_plan_fn=None,
    raw_dem_fn=None,
    deck_levels=None,
    bridge_abuts=(),
    skip_tag: str | None = None,
) -> tuple[bool, JointSolveResult | None]:
    """Jointly project underpass road plans (and 1-hop junction arms) beneath elevated bridge decks.

    Uses exact 2D/3D oriented clearance prisms to catch skewed and wide-motorway crossings,
    keeping bridge decks pinned and jointly projecting dipped underpasses and connected side-road
    junction arms within ``road_max_grade`` and ``max_dip_m`` so junction rims stay continuous.
    """
    if not deck_lines or not road_plans:
        return False, None

    d_hw = [0.5 * float(w) for w in deck_widths]
    d_prisms = build_segment_prisms(deck_lines, d_hw, zs=deck_zs, depths=deck_depths)
    if len(d_prisms) == 0:
        return False, None

    r_lines = [np.asarray(p.xy, dtype=np.float64)[:, :2] for _fid, p in road_plans]
    r_zs = [np.asarray(p.z, dtype=np.float64).copy() for _fid, p in road_plans]
    r_hw = [float(getattr(p, "road_half", None) or p.half) for _fid, p in road_plans]
    r_offs = np.zeros(len(r_lines) + 1, dtype=np.int32)
    for k, rz in enumerate(r_zs):
        r_offs[k + 1] = r_offs[k] + len(rz)
    r_prisms = build_segment_prisms(r_lines, r_hw, zs=r_zs, depths=[0.0] * len(r_lines), vertex_offsets=r_offs[:-1])
    if len(r_prisms) == 0:
        return False, None

    ia, ib, ta, tb = prism_pair_overlaps(d_prisms, r_prisms, pad=0.35, exclude_same_line=False)
    if len(ia) == 0:
        return False, None

    d_arcs = [
        np.r_[0.0, np.cumsum(np.hypot(*np.diff(np.asarray(ln, dtype=np.float64)[:, :2], axis=0).T))]
        if len(ln) >= 2 else np.zeros(len(ln), dtype=np.float64)
        for ln in deck_lines
    ]
    d_ends = [
        (np.asarray(ln, dtype=np.float64)[0, :2], np.asarray(ln, dtype=np.float64)[-1, :2])
        for ln in deck_lines
    ]
    r_arcs = [
        np.r_[0.0, np.cumsum(np.hypot(*np.diff(ln, axis=0).T))]
        if len(ln) >= 2 else np.zeros(len(ln), dtype=np.float64)
        for ln in r_lines
    ]
    d_lvs = [float(deck_levels[i]) for i in range(len(deck_lines))] if deck_levels is not None else [1.0] * len(deck_lines)

    # Batch-query raw DEM at contact points when available to detect underpasses whose smoothed
    # plan was pulled upward toward the bridge deck elevation.
    dem_at_c = None
    if raw_dem_fn is not None:
        c_pts = r_prisms.p0[ib] + tb[:, None] * (r_prisms.p1[ib] - r_prisms.p0[ib])
        try:
            dem_at_c = np.asarray(raw_dem_fn(c_pts), dtype=np.float64).reshape(-1)
        except Exception:
            dem_at_c = None

    hit_plans = set()
    plan_hi_caps = {}
    for k_c in range(len(ia)):
        di = int(ia[k_c])
        ri = int(ib[k_c])
        d_ln_i = int(d_prisms.line_idx[di])
        r_ln_i = int(r_prisms.line_idx[ri])
        td = float(ta[k_c])
        tr = float(tb[k_c])
        L_d = float(d_arcs[d_ln_i][-1])
        if L_d <= 2.0 * abut_out_m:
            continue
        sd = float(d_prisms.s0[di]) + td * (float(d_prisms.s1[di]) - float(d_prisms.s0[di]))
        if sd <= abut_out_m or (L_d - sd) <= abut_out_m:
            continue
        zd = (1.0 - td) * float(d_prisms.z0[di]) + td * float(d_prisms.z1[di])
        zr = (1.0 - tr) * float(r_prisms.z0[ri]) + tr * float(r_prisms.z1[ri])
        zr_eff = zr
        if dem_at_c is not None and math.isfinite(float(dem_at_c[k_c])):
            zr_eff = min(zr, float(dem_at_c[k_c]))
        depth_d = float(d_prisms.depth[di])
        # Classify grade-separated crossing: either already vertically separated (> 1.2 m),
        # or an elevated bridge span (level > 0) crossed transversely (> 36 deg) by a through-road
        # continuing >= 12 m on both sides without joining a bridge abutment.
        cos_dr = abs(float(d_prisms.u_tan[di, 0] * r_prisms.u_tan[ri, 0] + d_prisms.u_tan[di, 1] * r_prisms.u_tan[ri, 1]))
        L_r = float(r_arcs[r_ln_i][-1])
        sr = float(r_prisms.s0[ri]) + tr * (float(r_prisms.s1[ri]) - float(r_prisms.s0[ri]))
        d_near = min(sd, L_d - sd)
        in_span_interior = (d_near >= 15.0) or (d_near >= 0.25 * L_d)
        is_through = in_span_interior and (cos_dr < 0.80) and (sr >= 12.0) and ((L_r - sr) >= 12.0) and (d_lvs[d_ln_i] >= 0.0)
        if (zd - zr_eff) <= 1.2 and not is_through:
            continue
        r_xy = r_lines[r_ln_i]
        d0, d1 = d_ends[d_ln_i]
        if (min(float(np.hypot(*(r_xy[0] - d0))), float(np.hypot(*(r_xy[-1] - d0))),
                float(np.hypot(*(r_xy[0] - d1))), float(np.hypot(*(r_xy[-1] - d1)))) <= 4.0):
            continue
        # Skip tunnel plans (tunnel bores/approaches manage their own vertical cover profiles)
        r_fid = str(road_plans[r_ln_i][0])
        p_r_obj = road_plans[r_ln_i][1]
        if (skip_tag and skip_tag in r_fid) or bool(getattr(p_r_obj, "_tunnel", False)):
            continue
        # Skip roads that are themselves bridge approaches (own abutment within 12 m of crossing)
        r_abut = getattr(p_r_obj, "abut", (False, False))
        s_r_idx = int(r_prisms.seg_idx[ri])
        pt_hit = r_prisms.p0[ri] + tr * (r_prisms.p1[ri] - r_prisms.p0[ri])
        if r_abut[0] and float(np.hypot(*(r_xy[0] - pt_hit))) <= 12.0:
            continue
        if r_abut[1] and float(np.hypot(*(r_xy[-1] - pt_hit))) <= 12.0:
            continue
        clear_now = (zd - depth_d) - zr
        if clear_now >= float(min_clear) - 1e-3:
            continue
        z_ceil = (zd - depth_d) - float(min_clear)
        hit_plans.add(r_ln_i)
        cap_arr = plan_hi_caps.get(r_ln_i)
        if cap_arr is None:
            cap_arr = r_zs[r_ln_i].copy()
            plan_hi_caps[r_ln_i] = cap_arr
        # Expand flat underpass trough 1 vertex past the OBB overlap on each side so the
        # dip ramp begins outside the skewed full-width deck shadow and lateral shoulders.
        n_r = len(cap_arr)
        v_lo = max(0, s_r_idx - 1)
        v_hi = min(n_r - 1, s_r_idx + 2)
        cap_arr[v_lo : v_hi + 1] = np.minimum(cap_arr[v_lo : v_hi + 1], z_ceil)

    if not hit_plans:
        return False, None

    # Gather 1-hop connected junction arms sharing an endpoint or interior junction with a dipped plan
    # so side roads and junction pads smoothly ramp into the underpass instead of floating.
    sel_set = set(hit_plans)
    hit_pts = []
    for k in hit_plans:
        cap_k = plan_hi_caps[k]
        dip_m = cap_k < (r_zs[k] - 0.05)
        if np.any(dip_m):
            # Include dipped segment vertices and both endpoints of dipped plans
            hit_pts.append(r_lines[k][dip_m])
            hit_pts.append(r_lines[k][[0, -1]])
    if hit_pts:
        h_arr = np.vstack(hit_pts)
        h_lo, h_hi = h_arr.min(axis=0) - 2.5, h_arr.max(axis=0) + 2.5
        for k_o in range(len(road_plans)):
            if k_o in sel_set or len(r_lines[k_o]) < 2:
                continue
            p_o = road_plans[k_o][1]
            if (skip_tag and skip_tag in str(road_plans[k_o][0])) or bool(getattr(p_o, "_tunnel", False)):
                continue
            o_ab = getattr(p_o, "abut", (False, False))
            if o_ab[0] or o_ab[1]:
                continue
            oxy = r_lines[k_o]
            e0, e1 = oxy[0], oxy[-1]
            for ep in (e0, e1):
                if h_lo[0] <= ep[0] <= h_hi[0] and h_lo[1] <= ep[1] <= h_hi[1]:
                    if float(np.min(np.hypot(h_arr[:, 0] - ep[0], h_arr[:, 1] - ep[1]))) <= 2.0:
                        sel_set.add(k_o)
                        break

    # Pin any road vertices lying directly on a bridge abutment (<= 4 m), and smoothly fade out
    # dips along a road's OWN bridge-abutment ends (4..20 m) without attenuating unrelated
    # transverse underpasses crossing short bridge spans.
    ab_pts = [np.asarray(pt, dtype=np.float64)[:2] for pt in (() if bridge_abuts is None else bridge_abuts)]
    ab_arr = np.asarray(ab_pts, dtype=np.float64).reshape(-1, 2) if ab_pts else None

    sel = sorted(sel_set)
    sel_lines = [r_lines[k] for k in sel]
    sel_zs = [r_zs[k] for k in sel]
    sel_lo = [np.maximum(r_zs[k] - float(max_dip_m), float(sea_floor)) for k in sel]
    sel_hi = []
    sel_pin = []
    sel_offs = np.zeros(len(sel) + 1, dtype=np.int32)
    for idx_s, k in enumerate(sel):
        sel_offs[idx_s + 1] = sel_offs[idx_s] + len(r_zs[k])
        cap_k = plan_hi_caps[k].copy() if k in plan_hi_caps else r_zs[k].copy()
        p_obj = road_plans[k][1]
        pm = np.zeros(len(r_zs[k]), dtype=bool)
        ab_f = getattr(p_obj, "abut", (False, False))
        own_ab = []
        if ab_f[0]:
            pm[0] = True
            cap_k[0] = r_zs[k][0]
            own_ab.append(r_lines[k][0])
        elif cap_k[0] >= r_zs[k][0] - 1e-3:
            pm[0] = True
        if ab_f[1]:
            pm[-1] = True
            cap_k[-1] = r_zs[k][-1]
            own_ab.append(r_lines[k][-1])
        elif cap_k[-1] >= r_zs[k][-1] - 1e-3:
            pm[-1] = True
        if own_ab:
            xy_s = r_lines[k]
            o_arr = np.asarray(own_ab, dtype=np.float64).reshape(-1, 2)
            d_own = np.hypot(xy_s[:, 0:1] - o_arr[None, :, 0], xy_s[:, 1:2] - o_arr[None, :, 1]).min(axis=1)
            fade_w = np.clip((d_own - 4.0) / 16.0, 0.0, 1.0)
            pm |= (d_own <= 4.0)
            cap_k = r_zs[k] + (cap_k - r_zs[k]) * fade_w
            sel_lo[idx_s] = np.maximum(sel_lo[idx_s], r_zs[k] - float(max_dip_m) * fade_w)
        if ab_arr is not None and len(ab_arr):
            xy_s = r_lines[k]
            d_ab = np.hypot(xy_s[:, 0:1] - ab_arr[None, :, 0], xy_s[:, 1:2] - ab_arr[None, :, 1]).min(axis=1)
            hit_ab = d_ab <= 4.0
            if np.any(hit_ab):
                pm |= hit_ab
                cap_k[hit_ab] = r_zs[k][hit_ab]
                sel_lo[idx_s][hit_ab] = r_zs[k][hit_ab]
        cap_k = np.maximum(cap_k, sel_lo[idx_s])
        sel_hi.append(cap_k)
        sel_pin.append(pm)

    # Build joint equality groups for connected endpoints among selected plans and unpin shared junctions
    joint_groups = []
    if len(sel) >= 2:
        j_buckets = {}
        for idx_s, k in enumerate(sel):
            oxy = sel_lines[idx_s]
            base_s = int(sel_offs[idx_s])
            for pos_l, vi_l in ((0, 0), (-1, len(oxy) - 1)):
                kx = int(round(float(oxy[pos_l, 0]) / 1.5))
                ky = int(round(float(oxy[pos_l, 1]) / 1.5))
                j_buckets.setdefault((kx, ky), []).append((idx_s, vi_l, base_s + vi_l, oxy[pos_l]))
        for _bk, items_b in j_buckets.items():
            if len(items_b) < 2:
                continue
            ref_pt = items_b[0][3]
            grp = [it for it in items_b if float(np.hypot(*(it[3] - ref_pt))) <= 2.0]
            if len(grp) >= 2:
                # Only unpin the shared junction if none of the joined ends is a bridge abutment
                any_ab = any(
                    (it[1] == 0 and getattr(road_plans[sel[it[0]]][1], "abut", (False, False))[0])
                    or (it[1] > 0 and getattr(road_plans[sel[it[0]]][1], "abut", (False, False))[1])
                    for it in grp
                )
                if not any_ab:
                    for it in grp:
                        sel_pin[it[0]][it[1]] = False
                joint_groups.append(np.asarray([it[2] for it in grp], dtype=np.int32))

    sys_obj = build_joint_system(
        sel_lines,
        sel_zs,
        lo_bounds=sel_lo,
        hi_bounds=sel_hi,
        pinned_masks=sel_pin,
        joint_groups=joint_groups,
        end_max_grade=float(road_max_grade),
        interior_max_grade=float(road_max_grade),
        dg_max=0.06,
        curv_kmax=0.015,
    )
    res = solve_joint_heights(sys_obj, max_iter=max_iter, tol=1e-3, use_dykstra=True, enforce_curv=True)

    changed = False
    for idx_s, k in enumerate(sel):
        z_new = res.zs[idx_s]
        p_obj = road_plans[k][1]
        ab_f = getattr(p_obj, "abut", (False, False))
        if ab_f[0] or ab_f[1]:
            own_ab = []
            if ab_f[0]:
                own_ab.append(r_lines[k][0])
            if ab_f[1]:
                own_ab.append(r_lines[k][-1])
            xy_s = r_lines[k]
            o_arr = np.asarray(own_ab, dtype=np.float64).reshape(-1, 2)
            d_own = np.hypot(xy_s[:, 0:1] - o_arr[None, :, 0], xy_s[:, 1:2] - o_arr[None, :, 1]).min(axis=1)
            fade_w = np.clip((d_own - 4.0) / 16.0, 0.0, 1.0)
            z_new = r_zs[k] + (z_new - r_zs[k]) * fade_w
        if float(np.max(np.abs(z_new - r_zs[k]))) > 1e-3:
            if replace_plan_fn is not None:
                replace_plan_fn(k, z_new)
            else:
                road_plans[k][1].z = z_new
            changed = True
    return changed, res
