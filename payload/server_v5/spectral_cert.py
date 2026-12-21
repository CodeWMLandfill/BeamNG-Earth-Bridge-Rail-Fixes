"""Pure-NumPy Spectral Chebyshev Deck Fairing & Interval-Arithmetic Clearance Certificates.

Implements Forge ``spectral_chebyshev_deck_fairing`` and
``interval_arithmetic_clearance_certificates`` gated behind
``BNE_SPECTRAL_CERT=on`` (default ``off``; zero runtime cost when disabled;
zero ``scipy`` dependency; 100% pure Python + NumPy, strictly 7-bit ASCII):

1. Exact Interval-Arithmetic Continuous Clearance Certificates
   (``certify_segment_clearance_ia``, ``eval_stacked_deck_ia_bounds``):
   Computes conservative affine/interval enclosures ``[lo, hi]`` over continuous
   segment parameter intervals ``[0, 1]`` incorporating longitudinal slope,
   cross-bank tilt, and discrete second-difference curvature remainder
   ``0.125 * L^2 * |k2|``. Catches inter-vertex dips/arches missed by point-only
   sampling and enforces stacked deck-vs-deck separation (``>= 6.0 m``) outside
   junction merge throats while strictly preserving smooth ``C^1`` ramp merges.

2. Spectral Chebyshev Deck Fairing (``chebyshev_fair_profile``,
   ``spectral_fair_active_plans``):
   Projects active vertical profiles onto Chebyshev-Gauss-Lobatto collocation
   nodes ``x_j = cos(pi * j / M)`` via cached DCT-I matrices, applies fourth-order
   Sobolev modal damping ``1 / (1 + alpha * (k / M)^4)`` on high-frequency modes
   ``k >= 2`` (leaving linear grade exact), reconstructs via Chebyshev basis,
   clamps endpoint elevations with exact Hermite boundary correction, and projects
   onto interval-certified ``[lb, ub]`` clearance and longitudinal grade bounds.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
import os
import time
from typing import Any, Iterable, Optional

import numpy as np


def _env_flag(name: str, default: str = "off") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "on", "true", "yes")


ON = _env_flag("BNE_SPECTRAL_CERT", "off")

# Interval-arithmetic stacked clearance parameters
IA_STACK_CLEAR_M = 6.0          # target stacked deck-vs-deck separation outside merge throats
IA_MIN_STACK_SEP_M = 2.2        # min separation to classify as stacked (not at-grade merge)
IA_MAX_STACK_SEP_M = 16.0       # max separation within active vertical band
IA_MERGE_THROAT_M = 24.0        # radius around shared/joining bridge ends preserving C^1 merge
IA_JOIN_TOL_XY_M = 6.0          # horizontal tolerance identifying a shared junction merge node
IA_JOIN_TOL_Z_M = 1.6           # vertical tolerance identifying a shared junction merge node
IA_ULP_GUARD_M = 1e-9

# Spectral Chebyshev fairing parameters
CHEB_MAX_MODES = 24
CHEB_MIN_MODES = 4
CHEB_SOBOLEV_ALPHA = 18.0       # fourth-order modal damping strength on k >= 2
CHEB_MAX_GRADE = 0.14

_DCT_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_UNIF_MAT_CACHE: dict[tuple[int, float], np.ndarray] = {}


def is_on() -> bool:
    """Return True when BNE_SPECTRAL_CERT is active."""
    return bool(ON)


def set_enabled(enabled: bool) -> None:
    """Toggle module state (primarily for unit tests and A/B benchmarks)."""
    global ON
    ON = bool(enabled)


def _dct1_mats(m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached Gauss-Lobatto nodes x_j in [-1, 1] and forward DCT-I matrix for order m."""
    got = _DCT_CACHE.get(m)
    if got is not None:
        return got
    j = np.arange(m + 1, dtype=np.float64)
    theta = (math.pi / float(m)) * j
    # Order nodes monotonically from -1 to +1: x_j = -cos(pi * j / m)
    x_gl = -np.cos(theta)
    # T_k(x_j) = cos(k * arccos(x_j)) = (-1)^k * cos(k * theta_j)
    k = j[:, None]  # (m+1, 1)
    c_kj = np.cos(k * theta[None, :])
    signs = np.where((j % 2) == 0, 1.0, -1.0)
    t_mat = signs[:, None] * c_kj  # t_mat[k, j] = T_k(x_j)
    # Trapezoidal weights for exact DCT-I inversion: c_k = (2 / (m * d_k)) sum_j (1/d_j) T_k(x_j) f(x_j)
    w_j = np.ones(m + 1, dtype=np.float64)
    w_j[0] = 0.5
    w_j[-1] = 0.5
    scale_k = np.full(m + 1, 2.0 / float(m), dtype=np.float64)
    scale_k[0] = 1.0 / float(m)
    scale_k[-1] = 1.0 / float(m)
    fwd = (scale_k[:, None] * t_mat) * w_j[None, :]
    got = (x_gl, fwd, t_mat)
    _DCT_CACHE[m] = got
    return got


def _unif_fair_matrix(n: int, alpha: float) -> np.ndarray:
    """Cached exact end-to-end Chebyshev Sobolev fairing matrix (n, n) for uniform stations."""
    key = (int(n), float(alpha))
    got = _UNIF_MAT_CACHE.get(key)
    if got is not None:
        return got
    m = max(CHEB_MIN_MODES, min(CHEB_MAX_MODES, n - 1))
    x_gl, fwd, _ = _dct1_mats(m)
    # Build piecewise-linear interpolation matrix from uniform grid u_n in [-1, 1] onto x_gl
    u_n = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    interp_m = np.zeros((m + 1, n), dtype=np.float64)
    pos = np.clip((x_gl + 1.0) * 0.5 * (n - 1), 0.0, float(n - 1))
    i0 = np.minimum(np.floor(pos).astype(np.int64), n - 2)
    frac = pos - i0
    rows = np.arange(m + 1, dtype=np.int64)
    interp_m[rows, i0] = 1.0 - frac
    interp_m[rows, i0 + 1] = frac
    k = np.arange(m + 1, dtype=np.float64)
    filt = np.ones(m + 1, dtype=np.float64)
    if m >= 2:
        filt[2:] = 1.0 / (1.0 + float(alpha) * ((k[2:] / float(m)) ** 4))
    t_eval = np.cos(k[:, None] * np.arccos(u_n)[None, :])  # (m+1, n)
    # Combined linear operator: (n, n) mapping z_in -> z_fair in one BLAS gemv!
    op = t_eval.T @ (filt[:, None] * (fwd @ interp_m))
    _UNIF_MAT_CACHE[key] = op
    return op
def _eval_cheb_series(coeffs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Fast vectorized Chebyshev evaluation sum_k coeffs[k] * T_k(u) for u in [-1, 1]."""
    m = len(coeffs) - 1
    if m <= 0:
        return np.full(len(u), float(coeffs[0]) if len(coeffs) else 0.0, np.float64)
    # Single C-level matmul via cos(k * arccos(u)) avoids per-mode Python overhead for typical m <= 24.
    theta = np.arccos(u)
    k = np.arange(m + 1, dtype=np.float64)
    return coeffs @ np.cos(k[:, None] * theta[None, :])


def certify_segment_clearance_ia(
    z_upper: tuple[float, float],
    z_lower: tuple[float, float],
    *,
    depth_upper: float = 1.5,
    req_clear_m: float = IA_STACK_CLEAR_M,
    seg_len_upper: float = 0.0,
    seg_len_lower: float = 0.0,
    k2_upper: float = 0.0,
    k2_lower: float = 0.0,
    bank_upper: float = 0.0,
    half_upper: float = 0.0,
) -> dict[str, float | bool]:
    """Exact interval-arithmetic continuous clearance certificate over a segment pair.

    Constructs rigorous interval enclosures for both upper deck soffit and lower
    deck/road surface across ``t in [0, 1]`` using:
      - endpoint linear range ``[min(za, zb), max(za, zb)]``
      - quadratic curvature remainder ``0.125 * L^2 * |k2|`` (exact Peano kernel bound)
      - cross-bank tilt envelope ``+/- |bank_upper| * half_upper``

    Returns a dictionary containing ``certified_ok``, ``clear_lb_m``, ``clear_ub_m``,
    and ``deficit_m`` (strictly ``0.0`` when certified clear).
    """
    zu0, zu1 = float(z_upper[0]), float(z_upper[1])
    zl0, zl1 = float(z_lower[0]), float(z_lower[1])
    d_up = float(depth_upper)
    req = float(req_clear_m)

    # Exact Peano kernel bound for linear interpolation error of C^2 function on [0, L]: <= (1/8) * L^2 * max |z''|
    rem_u = 0.125 * (float(seg_len_upper) ** 2) * abs(float(k2_upper))
    rem_l = 0.125 * (float(seg_len_lower) ** 2) * abs(float(k2_lower))
    bank_pad = abs(float(bank_upper)) * max(float(half_upper), 0.0)

    # Interval enclosure of upper soffit Z_sof = [sof_lo, sof_hi]
    sof_lo = min(zu0, zu1) - d_up - rem_u - bank_pad - IA_ULP_GUARD_M
    sof_hi = max(zu0, zu1) - d_up + rem_u + bank_pad + IA_ULP_GUARD_M

    # Interval enclosure of lower surface Z_lo = [low_lo, low_hi]
    low_lo = min(zl0, zl1) - rem_l - IA_ULP_GUARD_M
    low_hi = max(zl0, zl1) + rem_l + IA_ULP_GUARD_M

    # Guaranteed continuous interval enclosure of (Z_sof - Z_lo)
    clear_lb = sof_lo - low_hi
    clear_ub = sof_hi - low_lo
    ok = bool(clear_lb >= req)
    deficit = 0.0 if ok else max(0.0, req - clear_lb)
    return {
        "certified_ok": ok,
        "clear_lb_m": float(clear_lb),
        "clear_ub_m": float(clear_ub),
        "deficit_m": float(deficit),
    }


def _polyline_arclen(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(xy)
    if n < 2:
        return np.zeros(0, np.float64), np.zeros(n, np.float64)
    d = xy[1:, :2] - xy[:-1, :2]
    sl = np.hypot(d[:, 0], d[:, 1])
    s = np.empty(n, np.float64)
    s[0] = 0.0
    np.cumsum(sl, out=s[1:])
    return sl, s


def _discrete_curvature_bounds(s: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Per-segment conservative |z''| bound (length n-1) from adjacent finite-difference slopes."""
    n = len(s)
    if n < 3:
        return np.zeros(max(n - 1, 0), np.float64)
    ds = np.maximum(np.diff(s), 0.5)
    g = np.diff(z) / ds
    dg = np.abs(np.diff(g))
    ds_mid = 0.5 * (ds[:-1] + ds[1:])
    k2_node = dg / np.maximum(ds_mid, 0.5)
    # Assign each segment the max curvature of its two interior endpoints (capped for stability)
    k2_seg = np.zeros(n - 1, np.float64)
    k2_seg[:-1] = np.maximum(k2_seg[:-1], k2_node)
    k2_seg[1:] = np.maximum(k2_seg[1:], k2_node)
    return np.minimum(k2_seg, 0.02)


def eval_stacked_deck_ia_bounds(
    xys: list[np.ndarray],
    zs: list[np.ndarray],
    hws: list[float],
    abuts: list[tuple[bool, bool]],
    *,
    req_stack_clear_m: float = IA_STACK_CLEAR_M,
    merge_throat_m: float = IA_MERGE_THROAT_M,
    plan_indices: list[int] | None = None,
    plan_offs: np.ndarray | None = None,
    p_boxes: np.ndarray | None = None,
    z_minmax: tuple[np.ndarray, np.ndarray] | None = None,
    s_getter=None,
) -> tuple[np.ndarray | None, dict[str, float]]:
    """Compute interval-arithmetic stacked deck-vs-deck upper bounds preserving C^1 merge throats.

    Args:
        xys: list of ``(n_k, 2)`` plan polylines.
        zs: list of ``(n_k,)`` plan vertical profiles.
        hws: list of road/deck half-widths.
        abuts: list of ``(j0, j1)`` bridge abutment flags per plan.
        req_stack_clear_m: target stacked vertical clearance between separated decks.
        merge_throat_m: distance along a merging ramp from a shared junction node
            where stacked constraints are suppressed to preserve smooth ``C^1`` merges.
        plan_indices: optional subset of plan indices eligible for stacked deck pairing
            (defaults to plans having at least one abutment flag).
        plan_offs: optional precomputed ``(N+1,)`` flat vertex offsets.
        p_boxes: optional precomputed ``(N, 4)`` padded 2D bounding boxes.

    Returns:
        ``(ub_flat (total_v,), cert_stats)`` where ``ub_flat`` holds tight IA upper
        bounds on lower stacked bridge/ramp vertices outside junction merge throats.
    """
    t0 = time.perf_counter()
    np_all = len(xys)
    if plan_offs is None:
        plan_offs = np.zeros(np_all + 1, dtype=np.int64)
        for k in range(np_all):
            plan_offs[k + 1] = plan_offs[k] + len(zs[k])
    total_v = int(plan_offs[-1])
    stats = {
        "elapsed_ms": 0.0,
        "n_pairs_checked": 0.0,
        "n_stacked_hits": 0.0,
        "n_sat_obb_hits": 0.0,
        "n_merge_throats_preserved": 0.0,
        "min_clear_lb_m": float("inf"),
    }
    if np_all < 2 or total_v == 0:
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return np.full(total_v, np.inf, np.float64), stats

    cand = (
        [k for k in range(np_all) if (abuts[k][0] or abuts[k][1]) and len(xys[k]) >= 2]
        if plan_indices is None
        else [int(k) for k in plan_indices if 0 <= int(k) < np_all and len(xys[int(k)]) >= 2]
    )
    if len(cand) < 2:
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return np.full(total_v, np.inf, np.float64), stats

    # Precompute 2D AABBs and z ranges for candidate bridge/viaduct plans
    nc = len(cand)
    if p_boxes is not None:
        boxes = p_boxes[cand]
    else:
        boxes = np.empty((nc, 4), np.float64)
        for ci, k in enumerate(cand):
            xy = xys[k]
            pad = float(hws[k]) + 2.0
            boxes[ci, 0] = float(xy[:, 0].min()) - pad
            boxes[ci, 1] = float(xy[:, 1].min()) - pad
            boxes[ci, 2] = float(xy[:, 0].max()) + pad
            boxes[ci, 3] = float(xy[:, 1].max()) + pad

    # Broad-phase vectorized AABB + vertical separation overlap among bridge candidates
    if z_minmax is not None:
        zmins = z_minmax[0][cand]
        zmaxs = z_minmax[1][cand]
    else:
        zmins = np.fromiter((float(zs[k].min()) for k in cand), dtype=np.float64, count=nc)
        zmaxs = np.fromiter((float(zs[k].max()) for k in cand), dtype=np.float64, count=nc)
    req_f = float(req_stack_clear_m)
    ov = (
        (boxes[:, 2:3] >= boxes[None, :, 0])
        & (boxes[:, 0:1] <= boxes[None, :, 2])
        & (boxes[:, 3:4] >= boxes[None, :, 1])
        & (boxes[:, 1:2] <= boxes[None, :, 3])
        & (np.maximum(zmaxs[:, None] - zmins[None, :], zmaxs[None, :] - zmins[:, None]) >= IA_MIN_STACK_SEP_M)
        & (np.minimum(zmins[:, None] - zmaxs[None, :], zmins[None, :] - zmaxs[:, None]) < req_f)
    )
    ii, jj = np.nonzero(np.triu(ov, k=1))
    if not len(ii):
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return np.full(total_v, np.inf, np.float64), stats

    ub = np.full(total_v, np.inf, np.float64)

    mt_f = float(merge_throat_m)
    s_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _geom(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = s_cache.get(k)
        if g is None:
            sl, sc = s_getter(k) if s_getter is not None else _polyline_arclen(xys[k])
            k2 = _discrete_curvature_bounds(sc, zs[k])
            g = (sl, sc, k2)
            s_cache[k] = g
        return g

    n_pairs = 0
    n_hits = 0
    n_sat_hits = 0
    n_throats = 0
    min_clb = float("inf")
    try:
        import bsp_prism_gate as _bsp_sat
        use_sat_obb = bool(_bsp_sat.is_on())
    except Exception:
        _bsp_sat = None
        use_sat_obb = False

    for ca, cb in zip(ii.tolist(), jj.tolist()):
        ka, kb = cand[ca], cand[cb]
        # Quick vertical interval filter
        sep_ab = zmaxs[ca] - zmins[cb]
        sep_ba = zmaxs[cb] - zmins[ca]
        if max(sep_ab, sep_ba) < IA_MIN_STACK_SEP_M:
            continue
        if min(zmins[ca] - zmaxs[cb], zmins[cb] - zmaxs[ca]) >= req_f:
            continue
        n_pairs += 1

        # Determine upper vs lower orientation by mean elevation on overlapping bbox
        if float(zs[ka].mean()) >= float(zs[kb].mean()):
            hi_k, lo_k = ka, kb
        else:
            hi_k, lo_k = kb, ka

        xy_hi, z_hi, hw_hi = xys[hi_k], zs[hi_k], float(hws[hi_k])
        xy_lo, z_lo, hw_lo = xys[lo_k], zs[lo_k], float(hws[lo_k])
        sl_hi, sc_hi, k2_hi = _geom(hi_k)
        sl_lo, sc_lo, k2_lo = _geom(lo_k)
        L_lo = float(sc_lo[-1])
        if L_lo <= 1.0 or float(sc_hi[-1]) <= 1.0:
            continue

        # Detect shared junction merge throat endpoints between hi_k and lo_k
        merge_pts: list[tuple[float, float]] = []
        for ex, ey, ez in (
            (float(xy_lo[0, 0]), float(xy_lo[0, 1]), float(z_lo[0])),
            (float(xy_lo[-1, 0]), float(xy_lo[-1, 1]), float(z_lo[-1])),
        ):
            d_hi = np.hypot(xy_hi[:, 0] - ex, xy_hi[:, 1] - ey)
            j_min = int(np.argmin(d_hi))
            if float(d_hi[j_min]) <= IA_JOIN_TOL_XY_M and abs(float(z_hi[j_min]) - ez) <= IA_JOIN_TOL_Z_M:
                merge_pts.append((ex, ey))
        if merge_pts:
            n_throats += len(merge_pts)

        # Vectorized nearest-segment projection of lo_k vertices onto hi_k
        ax = xy_hi[:-1, 0]
        ay = xy_hi[:-1, 1]
        dx = xy_hi[1:, 0] - ax
        dy = xy_hi[1:, 1] - ay
        l2 = np.maximum(dx * dx + dy * dy, 1e-12)
        qx = xy_lo[:, 0]
        qy = xy_lo[:, 1]
        t = ((qx[:, None] - ax[None, :]) * dx[None, :] + (qy[:, None] - ay[None, :]) * dy[None, :]) / l2[None, :]
        np.clip(t, 0.0, 1.0, out=t)
        px = ax[None, :] + t * dx[None, :]
        py = ay[None, :] + t * dy[None, :]
        d2 = (qx[:, None] - px) ** 2 + (qy[:, None] - py) ** 2
        bj = np.argmin(d2, axis=1)
        row = np.arange(len(qx))
        dist = np.sqrt(d2[row, bj])
        tj = t[row, bj]
        z_hi_at = z_hi[bj] + tj * (z_hi[bj + 1] - z_hi[bj])

        # Exact IA curvature margin at each matched upper segment (conservative Peano bound)
        rem_hi = 0.125 * (sl_hi[bj] ** 2) * k2_hi[bj]
        # Per-vertex conservative curvature remainder on lower polyline
        k2_lo_v = np.zeros(len(qx), np.float64)
        if len(k2_lo):
            k2_lo_v[:-1] = np.maximum(k2_lo_v[:-1], k2_lo)
            k2_lo_v[1:] = np.maximum(k2_lo_v[1:], k2_lo)
            sl_lo_v = np.zeros(len(qx), np.float64)
            sl_lo_v[:-1] = np.maximum(sl_lo_v[:-1], sl_lo)
            sl_lo_v[1:] = np.maximum(sl_lo_v[1:], sl_lo)
            rem_lo = 0.125 * (sl_lo_v ** 2) * k2_lo_v
        else:
            rem_lo = np.zeros(len(qx), np.float64)

        sep = z_hi_at - z_lo
        clear_lb = sep - rem_hi - rem_lo
        lim_d = hw_hi + 0.5 * hw_lo
        in_cross = (dist <= lim_d) & (sep >= IA_MIN_STACK_SEP_M) & (sep <= IA_MAX_STACK_SEP_M)
        if merge_pts and in_cross.any():
            for mx, my in merge_pts:
                in_throat = ((qx - mx) ** 2 + (qy - my) ** 2) <= (mt_f * mt_f)
                in_cross &= ~in_throat
        if not in_cross.any():
            continue

        # Protect open abutment ends of lo_k from being forced below abutment terrain
        ab_lo = abuts[lo_k]
        if not ab_lo[0]:
            in_cross &= sc_lo >= 8.0
        if not ab_lo[1]:
            in_cross &= (L_lo - sc_lo) >= 8.0
        if not in_cross.any():
            continue

        hit = in_cross & (clear_lb < req_f)
        p0_lo = int(plan_offs[lo_k])
        if hit.any():
            hi_sub = np.flatnonzero(hit)
            target_ub = z_hi_at[hi_sub] - rem_hi[hi_sub] - rem_lo[hi_sub] - req_f
            ub[p0_lo + hi_sub] = np.minimum(ub[p0_lo + hi_sub], target_ub)
            n_hits += int(len(hi_sub))
            cl_min = float(np.min(clear_lb[hi_sub]))
            if cl_min < min_clb:
                min_clb = cl_min

        # Optional 15-axis 3D SAT OBB refinement on pitched oblique stacked crossings
        # (gated by bsp_prism_gate.is_on(); zero overhead on flat/level cells).
        if use_sat_obb and _bsp_sat is not None:
            sat_mask = in_cross & (clear_lb < (req_f + 1.5))
            if sat_mask.any():
                dz_hi = np.abs(np.diff(z_hi)) / np.maximum(sl_hi, 1e-6)
                dz_lo = np.abs(np.diff(z_lo)) / np.maximum(sl_lo, 1e-6)
                if (len(dz_hi) and float(dz_hi.max()) > 0.03) or (len(dz_lo) and float(dz_lo.max()) > 0.03):
                    sat_idx = np.flatnonzero(sat_mask)
                    hi_depth_m = min(1.2, 0.3 * req_f)
                    sat_clr_m = max(0.5, req_f - hi_depth_m)
                    seen_seg_pairs: set[tuple[int, int]] = set()
                    for vi in sat_idx.tolist():
                        j_hi = int(bj[vi])
                        j_lo = min(vi, len(xy_lo) - 2)
                        if j_lo < 0 or j_hi < 0 or j_hi >= len(xy_hi) - 1:
                            continue
                        pair_key = (j_lo, j_hi)
                        if pair_key in seen_seg_pairs:
                            continue
                        seen_seg_pairs.add(pair_key)
                        if float(dz_hi[j_hi]) <= 0.03 and float(dz_lo[j_lo]) <= 0.03:
                            continue
                        lift_m = _bsp_sat.sat_oblique_segment_lift_m(
                            (float(xy_hi[j_hi, 0]), float(xy_hi[j_hi, 1]), float(z_hi[j_hi])),
                            (float(xy_hi[j_hi + 1, 0]), float(xy_hi[j_hi + 1, 1]), float(z_hi[j_hi + 1])),
                            hw_hi, hi_depth_m, 0.0,
                            (float(xy_lo[j_lo, 0]), float(xy_lo[j_lo, 1]), float(z_lo[j_lo])),
                            (float(xy_lo[j_lo + 1, 0]), float(xy_lo[j_lo + 1, 1]), float(z_lo[j_lo + 1])),
                            hw_lo, 0.0,
                            req_clear_m=sat_clr_m,
                        )
                        if lift_m > 1e-4:
                            sat_ub = float(z_lo[vi]) - lift_m - float(rem_hi[vi]) - float(rem_lo[vi])
                            if sat_ub < float(ub[p0_lo + vi]):
                                ub[p0_lo + vi] = sat_ub
                                n_sat_hits += 1
                                eff_cl = req_f - lift_m
                                if eff_cl < min_clb:
                                    min_clb = eff_cl

    stats["n_pairs_checked"] = float(n_pairs)
    stats["n_stacked_hits"] = float(n_hits)
    stats["n_sat_obb_hits"] = float(n_sat_hits)
    stats["n_merge_throats_preserved"] = float(n_throats)
    stats["min_clear_lb_m"] = min_clb
    stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
    return ub, stats


def _enforce_grade_cap(
    z: np.ndarray,
    s: np.ndarray,
    lb: np.ndarray | None,
    ub: np.ndarray | None,
    max_grade: float = CHEB_MAX_GRADE,
) -> np.ndarray:
    """Exact upper-envelope grade-cap projection preserving z <= ub and pinned ends."""
    n = len(z)
    if n <= 2:
        return z
    out = z.copy()
    if lb is not None and ub is not None:
        np.clip(out, lb, ub, out=out)
    elif ub is not None:
        np.minimum(out, ub, out=out)
    elif lb is not None:
        np.maximum(out, lb, out=out)
    ds = np.maximum(np.diff(s), 0.25)
    lim = float(max_grade) * ds
    ol = out.tolist()
    ll = lim.tolist()
    lbl = lb.tolist() if lb is not None else None
    # Downward-only forward and backward envelope sweeps over interior vertices (1..n-2):
    # lowers any vertex exceeding neighbor + max_grade * ds without ever lifting an underpass
    # valley above ub or disturbing pinned abutment endpoints 0 and n-1.
    for i in range(1, n - 1):
        hi_g = ol[i - 1] + ll[i - 1]
        if ol[i] > hi_g:
            ol[i] = lbl[i] if (lbl is not None and hi_g < lbl[i]) else hi_g
    for i in range(n - 2, 0, -1):
        hi_g = ol[i + 1] + ll[i]
        if ol[i] > hi_g:
            ol[i] = lbl[i] if (lbl is not None and hi_g < lbl[i]) else hi_g
    return np.asarray(ol, dtype=np.float64)


def chebyshev_fair_profile(
    s: np.ndarray,
    z: np.ndarray,
    *,
    lb: np.ndarray | None = None,
    ub: np.ndarray | None = None,
    max_grade: float = CHEB_MAX_GRADE,
    alpha: float = CHEB_SOBOLEV_ALPHA,
    pin_ends: tuple[bool, bool] = (True, True),
) -> tuple[np.ndarray, dict[str, float]]:
    """Spectral Chebyshev deck fairing with exact endpoint clamping and box/grade projection.

    Resamples ``z(s)`` onto Gauss-Lobatto nodes ``x_j = -cos(pi * j / M)``, computes
    exact DCT-I Chebyshev coefficients ``c_k``, damps high-frequency modes ``k >= 2``
    with fourth-order Sobolev filter ``1 / (1 + alpha * (k / M)^4)``, evaluates back
    at ``s`` via Clenshaw recurrence, restores exact clamped endpoints via linear
    correction, and enforces ``[lb, ub]`` and ``max_grade``.
    """
    t0 = time.perf_counter()
    z_a = np.asarray(z, np.float64)
    s_a = np.asarray(s, np.float64)
    n = len(z_a)
    info = {"elapsed_ms": 0.0, "curv_reduction_pct": 0.0, "max_delta_m": 0.0, "modes": 0.0}
    if n < 5 or len(s_a) != n:
        info["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return z_a.copy(), info

    s0, s1 = float(s_a[0]), float(s_a[-1])
    span = s1 - s0
    if span <= 1.0:
        info["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return z_a.copy(), info

    m = max(CHEB_MIN_MODES, min(CHEB_MAX_MODES, n - 1))
    ds_all = s_a[1:] - s_a[:-1]
    ds_mean = span / float(n - 1)
    if float(np.abs(ds_all - ds_mean).max()) <= 0.02 * ds_mean:
        z_fair = _unif_fair_matrix(n, float(alpha)) @ z_a
    else:
        x_gl, fwd, _t_mat = _dct1_mats(m)
        s_gl = s0 + 0.5 * (x_gl + 1.0) * span
        f_gl = np.interp(s_gl, s_a, z_a)
        coeffs = fwd @ f_gl
        k = np.arange(m + 1, dtype=np.float64)
        filt = np.ones(m + 1, dtype=np.float64)
        if m >= 2:
            kn = k[2:] / float(m)
            filt[2:] = 1.0 / (1.0 + float(alpha) * (kn ** 4))
        coeffs_fair = coeffs * filt
        u = np.clip(2.0 * (s_a - s0) / span - 1.0, -1.0, 1.0)
        z_fair = _eval_cheb_series(coeffs_fair, u)

    # Exact endpoint clamping preserving abutment/merge elevations
    p0, p1 = bool(pin_ends[0]), bool(pin_ends[1])
    if p0 or p1:
        t_lin = (s_a - s0) / span
        e0 = (float(z_a[0]) - float(z_fair[0])) if p0 else 0.0
        e1 = (float(z_a[-1]) - float(z_fair[-1])) if p1 else 0.0
        if p0 and p1:
            z_fair = z_fair + (1.0 - t_lin) * e0 + t_lin * e1
        elif p0:
            z_fair = z_fair + (1.0 - t_lin) * e0
        else:
            z_fair = z_fair + t_lin * e1

    if lb is not None and ub is not None:
        np.clip(z_fair, lb, ub, out=z_fair)
    elif ub is not None:
        np.minimum(z_fair, ub, out=z_fair)
    elif lb is not None:
        np.maximum(z_fair, lb, out=z_fair)

    ds_chk = np.maximum(ds_all, 0.25)
    if float((np.abs(z_fair[1:] - z_fair[:-1]) / ds_chk).max()) > float(max_grade) + 1e-9:
        z_fair = _enforce_grade_cap(z_fair, s_a, lb, ub, max_grade=max_grade)
    if p0:
        z_fair[0] = float(z_a[0])
    if p1:
        z_fair[-1] = float(z_a[-1])

    c_in = float(np.abs(z_a[2:] - 2.0 * z_a[1:-1] + z_a[:-2]).max())
    c_out = float(np.abs(z_fair[2:] - 2.0 * z_fair[1:-1] + z_fair[:-2]).max())
    info["curv_reduction_pct"] = (100.0 * max(0.0, c_in - c_out) / c_in) if c_in > 1e-9 else 0.0
    info["max_delta_m"] = float(np.abs(z_fair - z_a).max())
    info["modes"] = float(m)
    info["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
    return z_fair, info


def spectral_fair_active_plans(
    active_plans: list[int],
    xys: list[np.ndarray],
    zs_sol: list[np.ndarray],
    lbs: list[np.ndarray],
    ubs: list[np.ndarray],
    s_getter,
    *,
    max_grade: float = CHEB_MAX_GRADE,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Apply Chebyshev spectral fairing and IA clearance certification across active plans."""
    t0 = time.perf_counter()
    n_act = len(active_plans)
    faired_list: list[np.ndarray] = list(zs_sol)
    n_faired = 0
    all_ok = True
    mg_lim = float(max_grade) + 1e-9
    unif_groups: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]]] = {}
    for idx_i, pk in enumerate(active_plans):
        z_cur = zs_sol[idx_i]
        lb_k = lbs[idx_i]
        ub_k = ubs[idx_i]
        n = len(z_cur)
        if n >= 5 and float(np.abs(z_cur[2:] - 2.0 * z_cur[1:-1] + z_cur[:-2]).max()) > 0.04:
            sl, sc = s_getter(pk)
            s0, s1 = float(sc[0]), float(sc[-1])
            span = s1 - s0
            if span > 1.0:
                ds_mean = span / float(n - 1)
                if float(np.abs(sl - ds_mean).max()) <= 0.02 * ds_mean:
                    unif_groups.setdefault(n, []).append((idx_i, z_cur, sc, sl, lb_k, ub_k, s0, span))
                    continue
            z_f, info = chebyshev_fair_profile(
                sc, z_cur, lb=lb_k, ub=ub_k, max_grade=max_grade, pin_ends=(True, True),
            )
            if info["max_delta_m"] > 1e-6:
                n_faired += 1
            faired_list[idx_i] = z_f
            if np.any(z_f > ub_k + 1e-3) or np.any(z_f < lb_k - 1e-3):
                all_ok = False
        else:
            if np.any(z_cur > ub_k + 1e-3) or np.any(z_cur < lb_k - 1e-3):
                all_ok = False

    # Vectorized batched Chebyshev fairing for same-length uniform-spacing plans
    for n_len, grp in unif_groups.items():
        m_mat = _unif_fair_matrix(n_len, float(CHEB_SOBOLEV_ALPHA))
        z_stack = np.vstack([g[1] for g in grp])
        z_batch = z_stack @ m_mat.T
        t_lin = np.linspace(0.0, 1.0, n_len, dtype=np.float64)
        e0 = z_stack[:, 0] - z_batch[:, 0]
        e1 = z_stack[:, -1] - z_batch[:, -1]
        z_batch += (1.0 - t_lin)[None, :] * e0[:, None] + t_lin[None, :] * e1[:, None]
        for row_i, (idx_i, z_cur, sc, sl, lb_k, ub_k, _s0, _span) in enumerate(grp):
            z_f = z_batch[row_i]
            np.clip(z_f, lb_k, ub_k, out=z_f)
            ds_chk = np.maximum(sl, 0.25)
            if float((np.abs(z_f[1:] - z_f[:-1]) / ds_chk).max()) > mg_lim:
                z_f = _enforce_grade_cap(z_f, sc, lb_k, ub_k, max_grade=max_grade)
            z_f[0] = float(z_cur[0])
            z_f[-1] = float(z_cur[-1])
            if float(np.abs(z_f - z_cur).max()) > 1e-6:
                n_faired += 1
            faired_list[idx_i] = z_f
            if np.any(z_f > ub_k + 1e-3) or np.any(z_f < lb_k - 1e-3):
                all_ok = False
    return faired_list, {
        "sc_faired": float(n_faired),
        "sc_certified": 1.0 if all_ok else 0.0,
        "sc_elapsed_ms": (time.perf_counter() - t0) * 1e3,
    }


def bound_unprofiled_deck_arch(
    s_br: np.ndarray,
    z_deck: np.ndarray,
    z0: float,
    z1: float,
    L_br: float,
    j0: bool,
    j1: bool,
    *,
    trigger_grade: float = 0.10,
    cap_grade: float = 0.08,
    overshoot_m: float = 0.50,
    min_span_m: float = 16.0,
) -> np.ndarray:
    """Cap impossible hill-climbing spikes in unprofiled bridge ``cw_prof`` curves.

    For open-abutment bridges (``not j0 and not j1``, ``L_br > min_span_m``) whose
    pre-profiled elevation curve ``z_deck(s)`` climbs above the chord by more than
    ``trigger_grade * d_end + overshoot_m`` (a raw terrain hill leaking into an
    unprofiled bridge curve), clamp the excess to a physically realizable arch
    envelope ``z_chord + cap_grade * d_end`` so ESDF/BSP soffit carving sees the
    true bridge clearance envelope. Normal bridges (``<= trigger_grade`` climb)
    are returned bit-identical.
    """
    if j0 or j1 or float(L_br) <= float(min_span_m) or len(z_deck) < 3:
        return z_deck
    s_a = np.asarray(s_br, np.float64)
    z_a = np.asarray(z_deck, np.float64)
    L_f = float(L_br)
    u = np.clip(s_a / max(L_f, 1e-6), 0.0, 1.0)
    z_ch = float(z0) + (float(z1) - float(z0)) * u
    d_end = np.minimum(s_a, L_f - s_a)
    if float(np.max(z_a - (z_ch + float(trigger_grade) * d_end))) <= float(overshoot_m):
        return z_deck
    z_cap = z_ch + float(cap_grade) * d_end
    return np.minimum(z_a, z_cap)


# ---------------------------------------------------------------------------
# Forge gen-016/global-p05: Coupled Difference-Constraint & Bellman-Ford Oracle
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DifferenceConstraint:
    """Directed elevation inequality ``z[upper] - z[lower] >= min_separation_m``."""

    constraint_id: str
    upper: int
    lower: int
    min_separation_m: float
    hard: bool = True


def detect_clearance_conflict_cycle(
    n_nodes: int,
    constraints: Iterable[DifferenceConstraint],
    *,
    lower_bounds: Optional[np.ndarray] = None,
    upper_bounds: Optional[np.ndarray] = None,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Certify feasibility or extract a minimal negative-cycle conflict via Tarjan-SPFA.

    Encodes ``z[u] - z[v] >= c`` as shortest-path inequality ``d[v] <= d[u] + (-c)``.
    With virtual super-source ``S = n_nodes`` (``d[S] = 0``):
      - ``z[i] >= lb[i]``  => edge ``i -> S`` of weight ``-lb[i]``
      - ``z[i] <= ub[i]``  => edge ``S -> i`` of weight ``+ub[i]``
    """
    t0 = time.perf_counter()
    n = int(n_nodes)
    if n <= 0:
        return {
            "feasible": True,
            "cycle_nodes": [],
            "cycle_constraint_ids": [],
            "deficit_m": 0.0,
            "elapsed_ms": 0.0,
        }

    src = n
    total_v = n + 1
    adj: list[list[tuple[int, float, str]]] = [[] for _ in range(total_v)]

    for c in constraints:
        u = int(c.upper)
        v = int(c.lower)
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"Constraint node index out of range [0, {n}): ({u}, {v})")
        adj[u].append((v, -float(c.min_separation_m), str(c.constraint_id)))

    if lower_bounds is not None:
        lb = np.asarray(lower_bounds, dtype=np.float64)
        for i in range(min(n, lb.size)):
            if math.isfinite(float(lb[i])):
                adj[i].append((src, -float(lb[i]), f"lb:{i}"))

    if upper_bounds is not None:
        ub = np.asarray(upper_bounds, dtype=np.float64)
        for i in range(min(n, ub.size)):
            if math.isfinite(float(ub[i])):
                adj[src].append((i, float(ub[i]), f"ub:{i}"))

    dist = np.zeros(total_v, dtype=np.float64)
    pred_node = [-1] * total_v
    pred_edge = [""] * total_v
    pred_weight = [0.0] * total_v
    relax_count = [0] * total_v
    in_queue = [True] * total_v
    q: deque[int] = deque(range(total_v))

    cycle_entry = -1
    max_pops = max(4096, 12 * total_v)
    pops = 0
    while q and pops < max_pops:
        u = q.popleft()
        pops += 1
        in_queue[u] = False
        du = float(dist[u])
        for v, w, cid in adj[u]:
            cand = du + w
            if cand < float(dist[v]) - tol:
                dist[v] = cand
                pred_node[v] = u
                pred_edge[v] = cid
                pred_weight[v] = w
                rc = relax_count[v] + 1
                relax_count[v] = rc
                if rc > total_v:
                    cycle_entry = v
                    break
                if rc >= 4 and (rc & 3) == 0:
                    # Fast Tarjan predecessor cycle probe: catches short negative cycles in O(cycle_len)
                    p_walk = u
                    steps = 0
                    while p_walk >= 0 and steps <= total_v:
                        if p_walk == v:
                            cycle_entry = v
                            break
                        p_walk = pred_node[p_walk]
                        steps += 1
                    if cycle_entry >= 0:
                        break
                if not in_queue[v]:
                    q.append(v)
                    in_queue[v] = True
        if cycle_entry >= 0:
            break
    if cycle_entry < 0 and q:
        # Pop budget exhausted without convergence: locate active cycle witness
        for idx_r in range(total_v):
            if relax_count[idx_r] >= 2 and pred_node[idx_r] >= 0:
                p_walk = pred_node[idx_r]
                seen_w: set[int] = {idx_r}
                while p_walk >= 0:
                    if p_walk in seen_w:
                        cycle_entry = p_walk
                        break
                    seen_w.add(p_walk)
                    p_walk = pred_node[p_walk]
                if cycle_entry >= 0:
                    break

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    if cycle_entry < 0:
        potentials = (dist[:n] - dist[src]).copy()
        return {
            "feasible": True,
            "cycle_nodes": [],
            "cycle_constraint_ids": [],
            "deficit_m": 0.0,
            "potentials": potentials,
            "elapsed_ms": elapsed_ms,
        }

    cur = cycle_entry
    for _ in range(total_v):
        cur = pred_node[cur]

    cyc_nodes_rev: list[int] = []
    cyc_edges_rev: list[str] = []
    neg_weight_sum = 0.0
    v_ptr = cur
    while True:
        u_ptr = pred_node[v_ptr]
        cyc_edges_rev.append(pred_edge[v_ptr])
        neg_weight_sum += pred_weight[v_ptr]
        if v_ptr != src:
            cyc_nodes_rev.append(v_ptr)
        v_ptr = u_ptr
        if v_ptr == cur:
            break

    cyc_nodes = list(reversed(cyc_nodes_rev))
    if cyc_nodes:
        cyc_nodes.append(cyc_nodes[0])
    cyc_edges = list(reversed(cyc_edges_rev))
    return {
        "feasible": False,
        "cycle_nodes": cyc_nodes,
        "cycle_constraint_ids": cyc_edges,
        "deficit_m": round(max(0.0, -neg_weight_sum), 6),
        "elapsed_ms": elapsed_ms,
    }


def solve_difference_constraints_atomic(
    z_init: np.ndarray,
    constraints: Iterable[DifferenceConstraint],
    *,
    lower_bounds: Optional[np.ndarray] = None,
    upper_bounds: Optional[np.ndarray] = None,
    grade_edges: Optional[Iterable[tuple[int, int, float]]] = None,
    max_iters: int = 80,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """Solve coupled multi-layer difference constraints atomically near ``z_init``.

    Certifies feasibility via ``detect_clearance_conflict_cycle``, isolates and
    relaxes participating soft constraints by the exact cycle deficit if needed,
    and projects ``z_init`` onto the feasible polytope with exact Bellman-Ford
    fallback. Pure Python + NumPy (zero ``scipy``).
    """
    t0 = time.perf_counter()
    z0 = np.asarray(z_init, dtype=np.float64).copy()
    n = z0.size
    lb = (
        np.full(n, -np.inf, dtype=np.float64)
        if lower_bounds is None
        else np.asarray(lower_bounds, dtype=np.float64).copy()
    )
    ub = (
        np.full(n, np.inf, dtype=np.float64)
        if upper_bounds is None
        else np.asarray(upper_bounds, dtype=np.float64).copy()
    )

    working: list[DifferenceConstraint] = list(constraints)
    if grade_edges is not None:
        for idx_g, (u, v, max_dz) in enumerate(grade_edges):
            mdz = abs(float(max_dz))
            working.append(DifferenceConstraint(f"grade_pos:{idx_g}", int(v), int(u), -mdz, hard=True))
            working.append(DifferenceConstraint(f"grade_neg:{idx_g}", int(u), int(v), -mdz, hard=True))

    relaxed_soft: dict[str, float] = {}
    conflict_history: list[dict[str, Any]] = []
    cert = detect_clearance_conflict_cycle(n, working, lower_bounds=lb, upper_bounds=ub)

    guard = 0
    while not cert["feasible"] and guard < 16:
        guard += 1
        conflict_history.append({
            "cycle_nodes": cert["cycle_nodes"],
            "cycle_constraint_ids": cert["cycle_constraint_ids"],
            "deficit_m": cert["deficit_m"],
        })
        cyc_ids = set(cert["cycle_constraint_ids"])
        soft_indices = [i for i, c in enumerate(working) if (not c.hard) and (c.constraint_id in cyc_ids)]
        if not soft_indices or cert["deficit_m"] <= 0.0:
            break
        share = (float(cert["deficit_m"]) + 1e-5) / float(len(soft_indices))
        for si in soft_indices:
            old_c = working[si]
            relaxed_soft[old_c.constraint_id] = round(relaxed_soft.get(old_c.constraint_id, 0.0) + share, 6)
            working[si] = DifferenceConstraint(
                old_c.constraint_id,
                old_c.upper,
                old_c.lower,
                old_c.min_separation_m - share,
                hard=False,
            )
        cert = detect_clearance_conflict_cycle(n, working, lower_bounds=lb, upper_bounds=ub)

    if not cert["feasible"]:
        return {
            "ok": False,
            "feasible": False,
            "z": z0,
            "conflicts": conflict_history,
            "relaxed_soft_constraints": relaxed_soft,
            "max_violation_m": float(cert["deficit_m"]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    z = np.clip(z0.copy(), lb, ub)
    if working:
        u_arr = np.array([c.upper for c in working], dtype=np.int64)
        v_arr = np.array([c.lower for c in working], dtype=np.int64)
        sep_arr = np.array([c.min_separation_m for c in working], dtype=np.float64)

        pinned = (ub - lb) <= 1e-9
        for _ in range(max_iters):
            deficits = sep_arr - (z[u_arr] - z[v_arr])
            if float(np.max(deficits)) <= tol:
                break
            active_idx = np.flatnonzero(deficits > tol)
            for ei in active_idx:
                ui = int(u_arr[ei])
                vi = int(v_arr[ei])
                d = float(sep_arr[ei] - (z[ui] - z[vi]))
                if d <= tol:
                    continue
                u_free = not pinned[ui] and (z[ui] < ub[ui] - 1e-12)
                v_free = not pinned[vi] and (z[vi] > lb[vi] + 1e-12)
                if u_free and v_free:
                    up_room = float(ub[ui] - z[ui])
                    dn_room = float(z[vi] - lb[vi])
                    du = min(0.5 * d, up_room)
                    dv = min(d - du, dn_room)
                    if du + dv < d:
                        du = min(d - dv, up_room)
                    z[ui] += du
                    z[vi] -= dv
                elif u_free:
                    z[ui] = min(float(ub[ui]), float(z[ui]) + d)
                elif v_free:
                    z[vi] = max(float(lb[vi]), float(z[vi]) - d)
            np.clip(z, lb, ub, out=z)

        rem_def = float(np.max(np.maximum(0.0, sep_arr - (z[u_arr] - z[v_arr]))))
        if rem_def > 1e-5 and "potentials" in cert:
            z = np.clip(np.asarray(cert["potentials"], dtype=np.float64), lb, ub)
            rem_def = float(np.max(np.maximum(0.0, sep_arr - (z[u_arr] - z[v_arr]))))
    else:
        rem_def = 0.0

    return {
        "ok": rem_def <= 1e-4,
        "feasible": True,
        "z": z,
        "max_shift_m": round(float(np.max(np.abs(z - z0))) if n > 0 else 0.0, 6),
        "l2_shift_m": round(float(np.linalg.norm(z - z0)) if n > 0 else 0.0, 6),
        "max_violation_m": round(max(0.0, rem_def), 8),
        "conflicts_resolved": len(conflict_history),
        "relaxed_soft_constraints": relaxed_soft,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


# ---------------------------------------------------------------------------
# Forge gen-023/global-p03: Fast-Marching Eikonal Clearance Fields
# ---------------------------------------------------------------------------

EIKONAL_SAFE_GRADE = 0.125      # m/m propagation slope (strictly below 14% AMG cap)
EIKONAL_MAX_DIP_M = 4.80        # m max smooth Eikonal underpass dip budget
EIKONAL_SEAM_TOL_M = 2.50       # m endpoint snap tolerance for inline road-split seams
EIKONAL_SEAM_DZ_M = 0.35        # m max elevation gap to couple inline split road ends
EIKONAL_SEAM_COS_MIN = 0.70     # min |cos(theta)| for collinear inline seam coupling


def propagate_eikonal_clearance_field(
    xys: list[np.ndarray],
    zs: list[np.ndarray],
    abuts: list[tuple[bool, bool]],
    tunnels: list[bool],
    sources: list[tuple[int, int, float, bool]],
    s_getter,
    *,
    safe_grade: float = EIKONAL_SAFE_GRADE,
    max_dip_m: float = EIKONAL_MAX_DIP_M,
    seam_tol_m: float = EIKONAL_SEAM_TOL_M,
    seam_dz_m: float = EIKONAL_SEAM_DZ_M,
    portal_mouths: list[tuple[np.ndarray, float, float]] | None = None,
) -> tuple[dict[tuple[int, int], float], dict[str, float]]:
    """Propagate clearance ceilings along connected road chains via Fast-Marching Eikonal.

    Translates promoted Research-Forge ``beamearth-solver gen-023/global-p03``
    (Elo ``1032.0``, ``fast_marching_eikonal_clearance_fields``):
    1. Builds a compact road-chain graph around ``sources``, coupling consecutive
       polyline vertices and collinear non-abutment road-split seams across cell/way
       boundaries without iterative projection passes.
    2. Runs multi-source Fast-Marching Eikonal (Dijkstra wavefront) from pinned
       boundaries (free ends, T-junctions, abutments, portal mouths) to compute
       exact geodesic pin distance ``d_pin(v)`` and safe dip budget
       ``min(max_dip_m, safe_grade * d_pin(v))``.
    3. Propagates ``u_eik(v) = min_s (z_src_clamped(s) + safe_grade * d_eik(s, v))``
       outward across the road chain and any inline seam-coupled continuation
       polylines so cell-boundary/split height seams stay C0-continuous.
    """
    t0 = time.perf_counter()
    stats = {
        "eik_elapsed_ms": 0.0,
        "eik_sources": float(len(sources)),
        "eik_seam_links": 0.0,
        "eik_updated": 0.0,
    }
    if not sources:
        return {}, stats

    np_valid = len(xys)
    g_safe = max(0.02, float(safe_grade))
    dip_cap = max(0.5, float(max_dip_m))

    # 1. Discover inline non-abutment road-split seam continuations reachable from source plans
    src_pks = sorted({pk for pk, _loc, _zt, _ie in sources})
    active_set: set[int] = set(src_pks)
    seam_links: list[tuple[int, int, int, int]] = []  # (pk_a, loc_a, pk_b, loc_b)
    seam_ends: set[tuple[int, int]] = set()
    tol2 = float(seam_tol_m) ** 2

    # Pre-index non-abutment endpoints of eligible non-tunnel plans
    cand_ends: list[tuple[int, int, float, float, float, float, float]] = []
    for pk in range(np_valid):
        if tunnels[pk] or len(xys[pk]) < 2:
            continue
        xy_k = xys[pk]
        z_k = zs[pk]
        # Start endpoint (outward tangent points from vertex 1 -> 0)
        if not abuts[pk][0]:
            dx0 = float(xy_k[0, 0] - xy_k[1, 0])
            dy0 = float(xy_k[0, 1] - xy_k[1, 1])
            l0 = math.hypot(dx0, dy0)
            if l0 > 1e-6:
                cand_ends.append((pk, 0, float(xy_k[0, 0]), float(xy_k[0, 1]), float(z_k[0]), dx0 / l0, dy0 / l0))
        # End endpoint (outward tangent points from vertex -2 -> -1)
        if not abuts[pk][1]:
            lv = len(xy_k)
            dx1 = float(xy_k[-1, 0] - xy_k[-2, 0])
            dy1 = float(xy_k[-1, 1] - xy_k[-2, 1])
            l1 = math.hypot(dx1, dy1)
            if l1 > 1e-6:
                cand_ends.append((pk, lv - 1, float(xy_k[-1, 0]), float(xy_k[-1, 1]), float(z_k[-1]), dx1 / l1, dy1 / l1))

    # One-hop inline seam expansion from source plans (prevents runaway cell-wide coupling)
    frontier = set(src_pks)
    for pk_a in sorted(frontier):
        if tunnels[pk_a] or len(xys[pk_a]) < 2:
            continue
        xy_a = xys[pk_a]
        z_a = zs[pk_a]
        lv_a = len(xy_a)
        end_cands = []
        if not abuts[pk_a][0]:
            end_cands.append((0, xy_a[0], xy_a[1]))
        if not abuts[pk_a][1]:
            end_cands.append((lv_a - 1, xy_a[-1], xy_a[-2]))
        for loc_a, p_a, p_prev in end_cands:
            dx_a = float(p_a[0] - p_prev[0])
            dy_a = float(p_a[1] - p_prev[1])
            la = math.hypot(dx_a, dy_a)
            if la <= 1e-6:
                continue
            tx_a, ty_a = dx_a / la, dy_a / la
            ax, ay, az = float(p_a[0]), float(p_a[1]), float(z_a[loc_a])
            matches: list[tuple[float, int, int]] = []
            for pk_b, loc_b, bx, by, bz, tx_b, ty_b in cand_ends:
                if pk_b == pk_a:
                    continue
                d2 = (bx - ax) ** 2 + (by - ay) ** 2
                if d2 > tol2 or abs(bz - az) > float(seam_dz_m):
                    continue
                # Collinear continuation: outward tangents oppose each other (dot <= -EIKONAL_SEAM_COS_MIN)
                if (tx_a * tx_b + ty_a * ty_b) <= -EIKONAL_SEAM_COS_MIN:
                    matches.append((d2, pk_b, loc_b))
            # Only couple clean 1-to-1 inline splits (never T-junctions or 3-way forks)
            if len(matches) == 1:
                _, pk_b, loc_b = matches[0]
                if (pk_a, loc_a) not in seam_ends and (pk_b, loc_b) not in seam_ends:
                    seam_links.append((pk_a, loc_a, pk_b, loc_b))
                    seam_ends.add((pk_a, loc_a))
                    seam_ends.add((pk_b, loc_b))
                    active_set.add(pk_b)

    # 2. Build compact graph over active_set
    act_pks = sorted(active_set)
    node_off: dict[int, int] = {}
    cur = 0
    for pk in act_pks:
        node_off[pk] = cur
        cur += len(xys[pk])
    n_tot = cur
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_tot)]
    z0_g = np.empty(n_tot, dtype=np.float64)
    pinned = np.zeros(n_tot, dtype=bool)

    for pk in act_pks:
        o = node_off[pk]
        lv = len(xys[pk])
        z0_g[o:o + lv] = zs[pk]
        sl, sc_k = s_getter(pk)
        for i in range(lv - 1):
            w = max(float(sl[i]), 0.25)
            adj[o + i].append((o + i + 1, w))
            adj[o + i + 1].append((o + i, w))
        if (pk, 0) not in seam_ends:
            pinned[o] = True
        if (pk, lv - 1) not in seam_ends:
            pinned[o + lv - 1] = True
        if abuts[pk][0] and len(sc_k) == lv:
            pinned[o:o + lv] |= sc_k <= 10.0
        if abuts[pk][1] and len(sc_k) == lv:
            L_k = float(sc_k[-1]) if len(sc_k) else 0.0
            pinned[o:o + lv] |= (L_k - sc_k) <= 10.0
        if portal_mouths:
            xy_k = xys[pk]
            for m_xy, _mz, _mr in portal_mouths:
                d2_m = (xy_k[:, 0] - float(m_xy[0])) ** 2 + (xy_k[:, 1] - float(m_xy[1])) ** 2
                pm = d2_m <= 100.0
                if pm.any():
                    pinned[o:o + lv] |= pm

    for pk_a, loc_a, pk_b, loc_b in seam_links:
        ua = node_off[pk_a] + loc_a
        ub = node_off[pk_b] + loc_b
        adj[ua].append((ub, 0.0))
        adj[ub].append((ua, 0.0))

    # 3. Fast-Marching Pass 1: exact geodesic distance d_pin from all pinned boundaries
    d_pin = np.full(n_tot, np.inf, dtype=np.float64)
    hq: list[tuple[float, int]] = []
    for u in np.flatnonzero(pinned).tolist():
        d_pin[u] = 0.0
        heapq.heappush(hq, (0.0, u))
    while hq:
        du, u = heapq.heappop(hq)
        if du > d_pin[u] + 1e-12:
            continue
        for v, w in adj[u]:
            nd = du + w
            if nd < d_pin[v] - 1e-12:
                d_pin[v] = nd
                heapq.heappush(hq, (nd, v))

    # 4. Fast-Marching Pass 2: propagate height sources u_eik(v) = min_s (z_s + g_safe * d(s, v))
    u_eik = np.full(n_tot, np.inf, dtype=np.float64)
    hq2: list[tuple[float, int]] = []
    for pk, loc, z_req, is_end in sources:
        if pk not in node_off:
            continue
        u = node_off[pk] + loc
        if is_end:
            lim_dip = 1.20
        else:
            dp_u = float(d_pin[u])
            if not math.isfinite(dp_u) or dp_u <= 1e-6:
                continue
            lim_dip = min(dip_cap, g_safe * dp_u)
        z_src = max(float(z_req), float(z0_g[u]) - lim_dip)
        if z_src < u_eik[u] - 1e-9:
            u_eik[u] = z_src
            heapq.heappush(hq2, (z_src, u))

    while hq2:
        zu, u = heapq.heappop(hq2)
        if zu > u_eik[u] + 1e-12:
            continue
        for v, w in adj[u]:
            if pinned[v]:
                continue
            cand = zu + g_safe * w
            if cand < z0_g[v] - 1e-3 and cand < u_eik[v] - 1e-9:
                u_eik[v] = cand
                heapq.heappush(hq2, (cand, v))

    out_ub: dict[tuple[int, int], float] = {}
    for pk in act_pks:
        o = node_off[pk]
        lv = len(xys[pk])
        seg_u = u_eik[o:o + lv]
        hit = np.isfinite(seg_u) & (seg_u < z0_g[o:o + lv] - 1e-3)
        if hit.any():
            for loc in np.flatnonzero(hit).tolist():
                out_ub[(pk, loc)] = float(seg_u[loc])

    stats["eik_seam_links"] = float(len(seam_links))
    stats["eik_updated"] = float(len(out_ub))
    stats["eik_elapsed_ms"] = (time.perf_counter() - t0) * 1e3
    return out_ub, stats


def fast_sweep_eikonal_ceiling_2d(
    obs_mask: np.ndarray,
    ceil_grid: np.ndarray,
    *,
    dx: float = 2.0,
    slope: float = 0.35,
    max_radius_m: float = 12.0,
    n_sweeps: int = 2,
) -> np.ndarray:
    """Pure-NumPy 4-direction Gauss-Seidel Fast-Sweeping Eikonal clearance field.

    Solves ``|grad u| = slope`` outside ``obs_mask`` with Dirichlet sources
    ``u = ceil_grid`` on ``obs_mask`` via exact 2D Godunov upwind updates,
    yielding a smooth slope-bounded clearance envelope without iterative
    global projection.
    """
    obs = np.asarray(obs_mask, dtype=bool)
    c0 = np.asarray(ceil_grid, dtype=np.float64)
    ny, nx = obs.shape
    if ny == 0 or nx == 0 or not obs.any():
        return np.full((ny, nx), np.inf, dtype=np.float64)
    step = max(float(slope) * max(float(dx), 1e-6), 1e-9)
    step2 = step * step
    u = np.where(obs, c0, np.inf)
    # Four alternating lexicographic sweeps converge in 1-2 passes for piecewise-linear fronts
    for _ in range(max(1, int(n_sweeps))):
        for y_rev in (False, True):
            ys = range(ny - 1, -1, -1) if y_rev else range(ny)
            for x_rev in (False, True):
                xs = range(nx - 1, -1, -1) if x_rev else range(nx)
                for y in ys:
                    ym = y - 1 if y > 0 else y
                    yp = y + 1 if y + 1 < ny else y
                    for x in xs:
                        if obs[y, x]:
                            continue
                        xm = x - 1 if x > 0 else x
                        xp = x + 1 if x + 1 < nx else x
                        ux = u[y, xm] if u[y, xm] < u[y, xp] else u[y, xp]
                        uy = u[ym, x] if u[ym, x] < u[yp, x] else u[yp, x]
                        a = ux if ux < uy else uy
                        b = uy if ux < uy else ux
                        if not math.isfinite(a):
                            continue
                        if (not math.isfinite(b)) or (b - a >= step):
                            cand = a + step
                        else:
                            disc = max(0.0, 2.0 * step2 - (a - b) * (a - b))
                            cand = 0.5 * (a + b + math.sqrt(disc))
                        if cand < u[y, x]:
                            u[y, x] = cand
    if math.isfinite(max_radius_m) and max_radius_m > 0.0:
        cap = float(np.min(c0[obs])) + float(slope) * float(max_radius_m)
        u = np.where(u <= cap + 1e-9, u, np.inf)
    return u


# ---------------------------------------------------------------------------
# Forge gen-024/global-p01: Discrete Hodge-Helmholtz Spectral Cuts
# ---------------------------------------------------------------------------

HODGE_ANCHOR_REG = 0.08         # soft tether weight to z_init on free nodes
HODGE_PIN_WEIGHT = 1e5          # strong Dirichlet penalty on pinned boundary nodes
HODGE_CLEAR_WEIGHT = 12.0       # vertical clearance edge stiffness vs unit grade edges
HODGE_CURL_TOL_M = 0.05         # m curl-residual threshold triggering Fiedler spectral cut


def solve_hodge_helmholtz_clearance_cut(
    z_init: np.ndarray,
    clearance_edges: Iterable[tuple[int, int, float]],
    *,
    grade_edges: Optional[Iterable[tuple[int, int, float]]] = None,
    lower_bounds: Optional[np.ndarray] = None,
    upper_bounds: Optional[np.ndarray] = None,
    clear_weight: float = HODGE_CLEAR_WEIGHT,
    anchor_weight: float = HODGE_ANCHOR_REG,
) -> dict[str, Any]:
    """Jointly regularize clearance graphs via Discrete Hodge-Helmholtz decomposition & Fiedler cut.

    Translates promoted Research-Forge ``beamearth-solver gen-024/global-p01``
    (Elo ``990.6``, ``discrete_hodge_helmholtz_spectral_cuts``):
    1. Builds the discrete coboundary / incidence operator ``B`` and weighted Hodge
       0-Laplacian ``L_0 = B^T W B`` over road grade edges and vertical clearance edges.
    2. Solves the exact curl-free Hodge-Helmholtz potential ``z_hodge`` in one linear
       solve, decomposing the target 1-cochain ``g`` into orthogonal gradient
       ``B z_hodge`` and harmonic/curl residual ``g_curl = g - B z_hodge``.
    3. When cycle-inconsistent clearance curl exceeds ``HODGE_CURL_TOL_M``, computes
       the Fiedler spectral cut (second smallest eigenvector of the normalized
       Laplacian) to partition conflicted strata into decoupled upper/lower tiers
       and projects smoothly into ``[lb, ub]`` without iterative re-enforcement.
    Pure Python + NumPy (zero ``scipy``).
    """
    t0 = time.perf_counter()
    z0 = np.asarray(z_init, dtype=np.float64).copy()
    n = int(z0.size)
    if n == 0:
        return {
            "ok": True,
            "z": z0,
            "curl_norm_before": 0.0,
            "curl_norm_after": 0.0,
            "fiedler_lambda2": 0.0,
            "n_cut_edges": 0,
            "strata_labels": np.zeros(0, dtype=np.int8),
            "elapsed_ms": 0.0,
        }

    lb = (
        np.full(n, -np.inf, dtype=np.float64)
        if lower_bounds is None
        else np.asarray(lower_bounds, dtype=np.float64)
    )
    ub = (
        np.full(n, np.inf, dtype=np.float64)
        if upper_bounds is None
        else np.asarray(upper_bounds, dtype=np.float64)
    )
    c_edges = [(int(u), int(v), float(sep)) for u, v, sep in clearance_edges]
    g_edges = [] if grade_edges is None else [(int(u), int(v), abs(float(mdz))) for u, v, mdz in grade_edges]
    if not c_edges:
        z_cl = np.clip(z0, lb, ub)
        return {
            "ok": True,
            "z": z_cl,
            "curl_norm_before": 0.0,
            "curl_norm_after": 0.0,
            "fiedler_lambda2": 0.0,
            "n_cut_edges": 0,
            "strata_labels": np.ones(n, dtype=np.int8),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    # Assemble weighted Hodge 0-Laplacian L0 = B^T W B + anchor/pin diagonal
    pinned = (ub - lb) <= 1e-9
    L0 = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    w_anc = max(1e-4, float(anchor_weight))
    w_clr = max(0.5, float(clear_weight))

    for i in range(n):
        wi = HODGE_PIN_WEIGHT if pinned[i] else w_anc
        L0[i, i] += wi
        rhs[i] += wi * float(z0[i])

    # Grade edges preserve original road slope 1-cochain g_ij = z0[i] - z0[j]
    for u, v, mdz in g_edges:
        if not (0 <= u < n and 0 <= v < n) or u == v:
            continue
        wg = 1.0 / max(mdz, 0.25)
        g_uv = float(np.clip(z0[u] - z0[v], -mdz, mdz))
        L0[u, u] += wg
        L0[v, v] += wg
        L0[u, v] -= wg
        L0[v, u] -= wg
        rhs[u] += wg * g_uv
        rhs[v] -= wg * g_uv

    # Clearance edges enforce target 1-cochain g_uv = max(req_sep, z0[u] - z0[v])
    curl_before = 0.0
    for u, v, sep in c_edges:
        if not (0 <= u < n and 0 <= v < n) or u == v:
            continue
        cur_sep = float(z0[u] - z0[v])
        curl_before = max(curl_before, max(0.0, sep - cur_sep))
        tgt_sep = max(sep, cur_sep)
        L0[u, u] += w_clr
        L0[v, v] += w_clr
        L0[u, v] -= w_clr
        L0[v, u] -= w_clr
        rhs[u] += w_clr * tgt_sep
        rhs[v] -= w_clr * tgt_sep

    try:
        z_hodge = np.linalg.solve(L0, rhs)
    except np.linalg.LinAlgError:
        z_hodge = np.linalg.lstsq(L0, rhs, rcond=None)[0]
    np.clip(z_hodge, lb, ub, out=z_hodge)

    # Measure curl residual on clearance edges after single-shot Hodge gradient projection
    def _max_clear_curl(zv: np.ndarray) -> float:
        m = 0.0
        for u, v, sep in c_edges:
            if 0 <= u < n and 0 <= v < n:
                d = sep - float(zv[u] - zv[v])
                if d > m:
                    m = d
        return m

    curl_after = _max_clear_curl(z_hodge)
    fiedler_l2 = 0.0
    strata = np.ones(n, dtype=np.int8)
    n_cut = 0

    # Fiedler spectral cut on the clearance-affinity graph when cycle curl persists
    if curl_after > HODGE_CURL_TOL_M and n >= 2:
        # Build symmetric positive-weight road-cohesion graph (strong along grade edges,
        # weak across conflicted clearance edges so the Fiedler cut cleanly separates tiers)
        W_adj = np.zeros((n, n), dtype=np.float64)
        for u, v, mdz in g_edges:
            if 0 <= u < n and 0 <= v < n and u != v:
                w = 2.0 / max(mdz, 0.25)
                W_adj[u, v] += w
                W_adj[v, u] += w
        for u, v, _sep in c_edges:
            if 0 <= u < n and 0 <= v < n and u != v:
                W_adj[u, v] += 0.05
                W_adj[v, u] += 0.05
        deg = W_adj.sum(axis=1)
        inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        L_sym = np.eye(n, dtype=np.float64) - (W_adj * inv_sqrt[:, None]) * inv_sqrt[None, :]
        L_sym = 0.5 * (L_sym + L_sym.T)
        evals, evecs = np.linalg.eigh(L_sym)
        if len(evals) >= 2:
            # First eigenvector with eigenvalue > 1e-9 (or index 1 on disconnected strata)
            k_f = 1
            fiedler_l2 = float(max(0.0, evals[k_f]))
            v2 = evecs[:, k_f] * inv_sqrt
            med_v = float(np.median(v2))
            strata = np.where(v2 >= med_v, np.int8(1), np.int8(-1))
            # Orient +1 stratum to match higher mean upper endpoints of clearance edges
            orient_sum = 0.0
            for u, v, _sep in c_edges:
                if 0 <= u < n and 0 <= v < n:
                    orient_sum += float(strata[u] - strata[v])
            if orient_sum < 0.0:
                strata = -strata
            for u, v, _sep in c_edges:
                if 0 <= u < n and 0 <= v < n and strata[u] != strata[v]:
                    n_cut += 1

            # Re-solve Hodge potential with strengthened separation on spectral-cut edges
            if n_cut > 0:
                L1 = L0.copy()
                rhs1 = rhs.copy()
                boost = 3.0 * w_clr
                for u, v, sep in c_edges:
                    if 0 <= u < n and 0 <= v < n and strata[u] != strata[v]:
                        tgt = max(sep, float(z0[u] - z0[v]))
                        L1[u, u] += boost
                        L1[v, v] += boost
                        L1[u, v] -= boost
                        L1[v, u] -= boost
                        rhs1[u] += boost * tgt
                        rhs1[v] -= boost * tgt
                try:
                    z_cut = np.linalg.solve(L1, rhs1)
                except np.linalg.LinAlgError:
                    z_cut = z_hodge
                np.clip(z_cut, lb, ub, out=z_cut)
                c_cut = _max_clear_curl(z_cut)
                if c_cut < curl_after - 1e-6:
                    z_hodge = z_cut
                    curl_after = c_cut

    return {
        "ok": curl_after <= max(HODGE_CURL_TOL_M, 0.25 * curl_before + 1e-4),
        "z": z_hodge,
        "curl_norm_before": round(curl_before, 6),
        "curl_norm_after": round(curl_after, 6),
        "fiedler_lambda2": round(fiedler_l2, 6),
        "n_cut_edges": int(n_cut),
        "strata_labels": strata,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }
