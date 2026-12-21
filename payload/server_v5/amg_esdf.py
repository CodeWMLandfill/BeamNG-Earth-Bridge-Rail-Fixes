"""Pure-NumPy 2-level AMG clearance relaxation and ESDF heightfield carving.

Implements two systemic Tower A solver passes gated behind ``BNE_AMG_ESDF=on``
(default ``off``; zero runtime cost when disabled; zero ``scipy`` dependency):

1. ``relax_cell_plans`` (2-level Algebraic Multigrid clearance relaxation):
   Builds a 2D spatial-hash broad-phase over cell plans, elevated deck spans,
   and tunnel portal mouths; assembles coupled vertical clearance inequalities
   for stacked viaducts, tunnel portals, and multi-level crossings; and runs
   monotone 2-level AMG V-cycles (Red-Black Projected Gauss-Seidel smoother +
   strength-of-connection aggregate coarsening + exact Thomas coarse solve)
   so vertical clearance corrections propagate smoothly along long approaches.

2. ``carve_heightfield_esdf`` (ESDF grid heightfield carving):
   Rasterizes active overhead viaduct soffits and tunnel portal mouths onto a
   tight local 2D grid, computes an exact banded 2D Euclidean Signed Distance
   Field (ESDF) with Voronoi nearest-ceiling propagation in separable pure
   NumPy passes, and applies a smooth C1 carving envelope that clears stacked
   viaduct undersides, tunnel portals, and trapped multi-clearance pockets
   without creating shear vertical cliffs or damaging protected carriageways.
"""
from __future__ import annotations

import copy
import math
import os
import time

import numpy as np


def _env_flag(name: str, default: str = "off") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "on", "true", "yes")


ON = _env_flag("BNE_AMG_ESDF", "off")

# 2-level AMG relaxation parameters
AMG_CELL_M = 16.0
AMG_AGG_STRIDE = 4
AMG_VCYCLES = 2
AMG_SMOOTH_SWEEPS = 1
AMG_OMEGA = 0.85
AMG_STIFFNESS = 18.0
AMG_W_FREE = 0.12
AMG_W_PIN = 120.0
AMG_MAX_GRADE = 0.14
AMG_MIN_SEP_FOR_MULTILEVEL_M = 2.0
AMG_MAX_SEP_FOR_MULTILEVEL_M = 16.0
AMG_PLAN_CLEAR_M = 4.8
AMG_DECK_SOFFIT_CLEAR_M = 0.35
AMG_PORTAL_CLEAR_M = 0.25
AMG_ABUT_GUARD_M = 3.5

# ESDF heightfield carving parameters
ESDF_GRID_DX_M = 2.0
ESDF_MAX_GRID_DIM = 112
ESDF_BATTER_M = 10.0
ESDF_BATTER_SLOPE = 0.45
ESDF_BATTER_QUAD = 0.35
ESDF_SOFFIT_MARGIN_M = 0.55     # strictly >= 0.45 m audit floor + 0.10 m guard (matches grading.SOFFIT_GROUND_CLEAR_M)
ESDF_SOFFIT_ABUT_M = 8.0


def is_on() -> bool:
    """Return True when BNE_AMG_ESDF is active."""
    return bool(ON)


def set_enabled(enabled: bool) -> None:
    """Toggle module state (primarily for unit tests and A/B benchmarks)."""
    global ON
    ON = bool(enabled)


def _polyline_arclen(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (seg_lengths (n-1,), cumulative_s (n,)) for a 2D polyline."""
    n = len(xy)
    if n < 2:
        return np.zeros(0, np.float64), np.zeros(n, np.float64)
    dx = xy[1:, 0] - xy[:-1, 0]
    dy = xy[1:, 1] - xy[:-1, 1]
    sl = np.hypot(dx, dy)
    s = np.empty(n, np.float64)
    s[0] = 0.0
    np.cumsum(sl, out=s[1:])
    return sl, s


def _nearest_on_polyline(
    qx: np.ndarray,
    qy: np.ndarray,
    xy: np.ndarray,
    z: np.ndarray | None = None,
    s_cum: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized nearest-segment distance, interpolated z, and arc-length s."""
    m = len(qx)
    n_xy = len(xy)
    if m == 0 or n_xy < 2:
        inf = np.full(m, np.inf, np.float64)
        nan = np.full(m, np.nan, np.float64)
        return inf, nan, np.zeros(m, np.float64)
    if n_xy == 2:
        ax0, ay0 = float(xy[0, 0]), float(xy[0, 1])
        dx0, dy0 = float(xy[1, 0]) - ax0, float(xy[1, 1]) - ay0
        l2 = max(dx0 * dx0 + dy0 * dy0, 1e-12)
        t = ((qx - ax0) * dx0 + (qy - ay0) * dy0) / l2
        np.clip(t, 0.0, 1.0, out=t)
        px = ax0 + t * dx0
        py = ay0 + t * dy0
        dist = np.hypot(qx - px, qy - py)
        zq = (float(z[0]) + t * (float(z[1]) - float(z[0]))) if (z is not None and len(z) == 2) else np.full(m, np.nan, np.float64)
        seg_l = float(s_cum[1] - s_cum[0]) if (s_cum is not None and len(s_cum) == 2) else math.sqrt(l2)
        sq = (float(s_cum[0]) if (s_cum is not None and len(s_cum) == 2) else 0.0) + t * seg_l
        return dist, zq, sq
    ax = xy[:-1, 0]
    ay = xy[:-1, 1]
    dx = xy[1:, 0] - ax
    dy = xy[1:, 1] - ay
    l2 = np.maximum(dx * dx + dy * dy, 1e-12)
    t = ((qx[:, None] - ax[None, :]) * dx[None, :] + (qy[:, None] - ay[None, :]) * dy[None, :]) / l2[None, :]
    np.clip(t, 0.0, 1.0, out=t)
    px = ax[None, :] + t * dx[None, :]
    py = ay[None, :] + t * dy[None, :]
    d2 = (qx[:, None] - px) ** 2 + (qy[:, None] - py) ** 2
    j = np.argmin(d2, axis=1)
    row = np.arange(m)
    dist = np.sqrt(d2[row, j])
    tj = t[row, j]
    if z is not None and len(z) == n_xy:
        zq = z[j] + tj * (z[j + 1] - z[j])
    else:
        zq = np.full(m, np.nan, np.float64)
    if s_cum is not None and len(s_cum) == n_xy:
        sq = s_cum[j] + tj * (s_cum[j + 1] - s_cum[j])
    else:
        sl = np.sqrt(l2)
        sc = np.r_[0.0, np.cumsum(sl)]
        sq = sc[j] + tj * sl[j]
    return dist, zq, sq


def _spatial_hash_overlap_pairs(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray | None = None,
    cell_m: float = AMG_CELL_M,
    self_pairs: bool = False,
) -> list[tuple[int, int]]:
    """Fast 2D uniform-grid broad-phase returning overlapping bbox index pairs.

    ``boxes_a`` and ``boxes_b`` have shape ``(N, 4)`` with ``[x0, y0, x1, y1]``.
    Pure Python + NumPy (no ``scipy``).
    """
    na = len(boxes_a)
    if na == 0:
        return []
    if boxes_b is None:
        boxes_b = boxes_a
        self_pairs = True
    nb = len(boxes_b)
    if nb == 0:
        return []
    # Vectorized exact bbox overlap for typical cell sizes (O(na*nb) C-speed NumPy, < 0.05 ms for N<=512)
    if na * nb <= 262144:
        ov = (
            (boxes_a[:, 2:3] >= boxes_b[None, :, 0])
            & (boxes_a[:, 0:1] <= boxes_b[None, :, 2])
            & (boxes_a[:, 3:4] >= boxes_b[None, :, 1])
            & (boxes_a[:, 1:2] <= boxes_b[None, :, 3])
        )
        if self_pairs:
            ii, jj = np.nonzero(np.triu(ov, k=1))
        else:
            ii, jj = np.nonzero(ov)
        return list(zip(ii.tolist(), jj.tolist()))
    inv = 1.0 / max(float(cell_m), 1.0)
    grid: dict[tuple[int, int], list[int]] = {}
    ix0_b = np.floor(boxes_b[:, 0] * inv).astype(np.int64)
    iy0_b = np.floor(boxes_b[:, 1] * inv).astype(np.int64)
    ix1_b = np.floor(boxes_b[:, 2] * inv).astype(np.int64)
    iy1_b = np.floor(boxes_b[:, 3] * inv).astype(np.int64)
    for j in range(nb):
        x0, y0, x1, y1 = int(ix0_b[j]), int(iy0_b[j]), int(ix1_b[j]), int(iy1_b[j])
        # Cap degenerate huge spans to avoid blowing up the cell table
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 4096:
            x1 = min(x1, x0 + 63)
            y1 = min(y1, y0 + 63)
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                grid.setdefault((gx, gy), []).append(j)
    ix0_a = np.floor(boxes_a[:, 0] * inv).astype(np.int64)
    iy0_a = np.floor(boxes_a[:, 1] * inv).astype(np.int64)
    ix1_a = np.floor(boxes_a[:, 2] * inv).astype(np.int64)
    iy1_a = np.floor(boxes_a[:, 3] * inv).astype(np.int64)
    pairs: set[tuple[int, int]] = set()
    for i in range(na):
        ax0, ay0, ax1, ay1 = float(boxes_a[i, 0]), float(boxes_a[i, 1]), float(boxes_a[i, 2]), float(boxes_a[i, 3])
        x0, y0, x1, y1 = int(ix0_a[i]), int(iy0_a[i]), int(ix1_a[i]), int(iy1_a[i])
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 4096:
            x1 = min(x1, x0 + 63)
            y1 = min(y1, y0 + 63)
        seen_j: set[int] = set()
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                bucket = grid.get((gx, gy))
                if not bucket:
                    continue
                for j in bucket:
                    if self_pairs and j <= i:
                        continue
                    if j in seen_j:
                        continue
                    seen_j.add(j)
                    if (
                        ax1 >= float(boxes_b[j, 0])
                        and ax0 <= float(boxes_b[j, 2])
                        and ay1 >= float(boxes_b[j, 1])
                        and ay0 <= float(boxes_b[j, 3])
                    ):
                        pairs.add((i, j))
    return sorted(pairs)


def _solve_tridiag_thomas(
    diag: np.ndarray,
    off: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Exact O(N) symmetric tridiagonal solver (Thomas algorithm) in pure NumPy.

    Solves ``A x = rhs`` where ``A`` has main diagonal ``diag`` (length N, > 0)
    and symmetric sub/super-diagonal ``off`` (length N-1, typically <= 0).
    Disconnected components (``off[i] == 0``) decouple naturally with zero cost.
    """
    n = len(diag)
    if n == 0:
        return np.zeros(0, np.float64)
    if n == 1:
        return np.array([rhs[0] / max(float(diag[0]), 1e-12)], np.float64)
    dl = diag.tolist()
    ol = off.tolist()
    rl = rhs.tolist()
    cp = [0.0] * (n - 1)
    dp = [0.0] * n
    b0 = dl[0]
    if abs(b0) < 1e-12:
        b0 = 1e-12
    cp[0] = ol[0] / b0
    dp[0] = rl[0] / b0
    for i in range(1, n):
        op = ol[i - 1]
        denom = dl[i] - op * cp[i - 1]
        if abs(denom) < 1e-12:
            denom = 1e-12
        if i < n - 1:
            cp[i] = ol[i] / denom
        dp[i] = (rl[i] - op * dp[i - 1]) / denom
    xl = [0.0] * n
    xl[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        xl[i] = dp[i] - cp[i] * xl[i + 1]
    return np.asarray(xl, np.float64)


def amg_solve_1d_chains(
    z0: np.ndarray,
    w: np.ndarray,
    k_edge: np.ndarray,
    chain_id: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    vcycles: int = AMG_VCYCLES,
    smooth_sweeps: int = AMG_SMOOTH_SWEEPS,
    omega: float = AMG_OMEGA,
    agg_stride: int = AMG_AGG_STRIDE,
) -> tuple[np.ndarray, dict[str, float]]:
    """2-level Monotone Algebraic Multigrid (AMG) solver for constrained 1D chains.

    Minimizes the quadratic energy::

        0.5 * sum_i w[i] * (z[i] - z0[i])^2
        + 0.5 * sum_{i: same chain} k_edge[i] * (z[i+1] - z[i])^2

    subject to box clearance constraints ``lb[i] <= z[i] <= ub[i]``.

    The fine-level operator ``A_f`` is SPD tridiagonal (disconnected across
    ``chain_id`` boundaries where ``k_edge[i] == 0``). Each V-cycle performs:
      1. Pre-smoothing via vectorized Red-Black Projected Gauss-Seidel.
      2. Active-set residual computation (zeroed at active obstacle bounds).
      3. Strength-of-connection algebraic aggregation into coarse blocks of
         size ``agg_stride``, assembling the exact Galerkin coarse operator
         ``A_c = R A_f P`` in pure NumPy.
      4. Exact coarse-grid solve via ``_solve_tridiag_thomas``.
      5. Linear prolongation ``e_f = P e_c`` with obstacle projection.
      6. Post-smoothing via vectorized Red-Black Projected Gauss-Seidel.
    """
    n = len(z0)
    if n == 0:
        return z0.copy(), {"n_fine": 0.0, "n_coarse": 0.0, "vcycles": 0.0}
    z0 = np.asarray(z0, np.float64)
    w = np.maximum(np.asarray(w, np.float64), 1e-6)
    k_e = np.asarray(k_edge, np.float64).copy()
    if len(k_e) == n - 1 and n > 1:
        same_chain = chain_id[:-1] == chain_id[1:]
        k_e[~same_chain] = 0.0
    elif n == 1:
        k_e = np.zeros(0, np.float64)
    lb = np.asarray(lb, np.float64)
    ub = np.asarray(ub, np.float64)
    # Guard against inverted bounds (keep midpoint feasible)
    inv_m = lb > ub
    if inv_m.any():
        mid = 0.5 * (lb[inv_m] + ub[inv_m])
        lb = lb.copy()
        ub = ub.copy()
        lb[inv_m] = mid
        ub[inv_m] = mid

    # Fine-level diagonal and RHS
    diag_f = w.copy()
    if n > 1:
        diag_f[:-1] += k_e
        diag_f[1:] += k_e
    inv_diag_f = 1.0 / np.maximum(diag_f, 1e-12)
    rhs_f = w * z0
    z = np.clip(z0, lb, ub)

    # Build algebraic coarse aggregates respecting chain boundaries (pure NumPy)
    stride = max(2, int(agg_stride))
    if n == 1:
        agg = np.zeros(1, np.int64)
        nc = 1
    else:
        brk = (chain_id[1:] != chain_id[:-1]) | (k_e <= 1e-12)
        # Local index within each continuous chain segment
        seg_id = np.empty(n, np.int64)
        seg_id[0] = 0
        np.cumsum(brk, out=seg_id[1:])
        seg_starts = np.r_[0, np.flatnonzero(brk) + 1]
        local_idx = np.arange(n, dtype=np.int64) - seg_starts[seg_id]
        agg_brk = np.zeros(n, dtype=bool)
        agg_brk[1:] = brk | ((local_idx[1:] % stride) == 0)
        agg = np.cumsum(agg_brk, dtype=np.int64)
        nc = int(agg[-1]) + 1

    # Assemble coarse Galerkin operator A_c = R A_f P (piecewise-constant R, P = R^T)
    diag_c = np.zeros(nc, np.float64)
    np.add.at(diag_c, agg, w)
    off_c = np.zeros(max(nc - 1, 0), np.float64)
    if n > 1 and nc > 1:
        inter = (agg[:-1] != agg[1:]) & (k_e > 0.0)
        if inter.any():
            a_l = agg[:-1][inter]
            k_inter = k_e[inter]
            np.add.at(off_c, a_l, -k_inter)
            np.add.at(diag_c, a_l, k_inter)
            np.add.at(diag_c, a_l + 1, k_inter)

    # Precompute aggregate centers and piecewise-linear prolongation weights
    # within each chain so coarse corrections prolongate smoothly without stair-stepping.
    agg_counts = np.bincount(agg, minlength=nc).astype(np.float64)
    idx_f = np.arange(n, dtype=np.float64)
    agg_center = np.bincount(agg, weights=idx_f, minlength=nc) / np.maximum(agg_counts, 1.0)
    agg_chain = np.empty(nc, np.int64)
    agg_chain[agg] = chain_id

    # Prolongation interpolation indices (p_lo, p_hi, p_alpha) for each fine DOF
    p_lo = agg.copy()
    p_hi = agg.copy()
    p_alpha = np.zeros(n, np.float64)
    if nc > 1:
        right_m = (idx_f > agg_center[agg]) & (agg + 1 < nc)
        if right_m.any():
            ri = np.flatnonzero(right_m)
            ar = agg[ri]
            same_r = agg_chain[ar + 1] == chain_id[ri]
            ri = ri[same_r]
            if len(ri):
                ar = agg[ri]
                span = np.maximum(agg_center[ar + 1] - agg_center[ar], 1e-9)
                p_lo[ri] = ar
                p_hi[ri] = ar + 1
                p_alpha[ri] = np.clip((idx_f[ri] - agg_center[ar]) / span, 0.0, 1.0)
        left_m = (idx_f < agg_center[agg]) & (agg > 0)
        if left_m.any():
            li = np.flatnonzero(left_m)
            al = agg[li]
            same_l = agg_chain[al - 1] == chain_id[li]
            li = li[same_l]
            if len(li):
                al = agg[li]
                span = np.maximum(agg_center[al] - agg_center[al - 1], 1e-9)
                p_lo[li] = al - 1
                p_hi[li] = al
                p_alpha[li] = np.clip((idx_f[li] - agg_center[al - 1]) / span, 0.0, 1.0)

    def _rb_smooth(z_cur: np.ndarray, sweeps: int) -> np.ndarray:
        if n == 1:
            return np.clip(rhs_f * inv_diag_f, lb, ub)
        for _ in range(sweeps):
            # Even (red) indices: 0, 2, 4, ...
            e_idx = slice(0, n, 2)
            acc = rhs_f[e_idx].copy()
            # Left neighbor (odd index i-1) for i >= 2
            if n > 2:
                acc[1:] += k_e[1:n - 1:2] * z_cur[1:n - 1:2]
            # Right neighbor (odd index i+1) for i <= n-2
            n_even_r = (n - 1 + 1) // 2  # count of even i with i+1 < n
            if n_even_r > 0:
                acc[:n_even_r] += k_e[0:2 * n_even_r:2] * z_cur[1:2 * n_even_r + 1:2]
            z_new = (1.0 - omega) * z_cur[e_idx] + omega * (acc * inv_diag_f[e_idx])
            z_cur[e_idx] = np.clip(z_new, lb[e_idx], ub[e_idx])

            # Odd (black) indices: 1, 3, 5, ...
            if n > 1:
                o_idx = slice(1, n, 2)
                acc_o = rhs_f[o_idx].copy()
                # Left neighbor (even index i-1) always exists for every odd index
                n_odd = len(acc_o)
                acc_o += k_e[0:2 * n_odd:2] * z_cur[0:2 * n_odd:2]
                # Right neighbor (even index i+1) for odd i with i+1 < n
                n_odd_r = (n - 2 + 1) // 2 if n > 2 else 0
                if n_odd_r > 0:
                    acc_o[:n_odd_r] += k_e[1:2 * n_odd_r + 1:2] * z_cur[2:2 * n_odd_r + 2:2]
                z_new_o = (1.0 - omega) * z_cur[o_idx] + omega * (acc_o * inv_diag_f[o_idx])
                z_cur[o_idx] = np.clip(z_new_o, lb[o_idx], ub[o_idx])
        return z_cur

    for _ in range(max(1, int(vcycles))):
        z = _rb_smooth(z, smooth_sweeps)
        # Fine residual r_f = rhs_f - A_f z
        az = diag_f * z
        if n > 1:
            az[:-1] -= k_e * z[1:]
            az[1:] -= k_e * z[:-1]
        r_f = rhs_f - az
        # Monotone active-set masking: do not push into an active obstacle bound
        at_ub = (z >= ub - 1e-6) & (r_f > 0.0)
        at_lb = (z <= lb + 1e-6) & (r_f < 0.0)
        active = at_ub | at_lb
        if active.any():
            r_f = np.where(active, 0.0, r_f)
        # Restrict residual to coarse grid (and add strong diagonal penalty on
        # coarse aggregates dominated by active obstacles so coarse solve stays monotone)
        r_c = np.zeros(nc, np.float64)
        np.add.at(r_c, agg, r_f)
        if active.any():
            act_w = np.zeros(nc, np.float64)
            np.add.at(act_w, agg, np.where(active, AMG_W_PIN, 0.0))
            d_c_eff = diag_c + act_w
        else:
            d_c_eff = diag_c
        e_c = _solve_tridiag_thomas(d_c_eff, off_c, r_c)
        # Linear prolongation to fine grid + monotone projection
        e_f = (1.0 - p_alpha) * e_c[p_lo] + p_alpha * e_c[p_hi]
        z = np.clip(z + e_f, lb, ub)
        z = _rb_smooth(z, smooth_sweeps)

    return z, {"n_fine": float(n), "n_coarse": float(nc), "vcycles": float(vcycles)}


def _enforce_chain_grade_cap(
    z: np.ndarray,
    s_cum: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    max_grade: float = AMG_MAX_GRADE,
) -> np.ndarray:
    """Enforce longitudinal slope ``|dz/ds| <= max_grade`` around clamped nodes."""
    n = len(z)
    if n < 2:
        return z
    ds = np.maximum(s_cum[1:] - s_cum[:-1], 0.25)
    lim = max_grade * ds
    if not np.any(np.abs(z[1:] - z[:-1]) > lim + 1e-9):
        return np.clip(z, lb, ub)
    ol = z.tolist()
    ll = lim.tolist()
    lbl = lb.tolist()
    ubl = ub.tolist()
    for i in range(n - 1):
        hi = ol[i] + ll[i]
        lo = ol[i] - ll[i]
        v = ol[i + 1]
        if v > hi:
            ol[i + 1] = lbl[i + 1] if hi < lbl[i + 1] else (ubl[i + 1] if hi > ubl[i + 1] else hi)
        elif v < lo:
            ol[i + 1] = lbl[i + 1] if lo < lbl[i + 1] else (ubl[i + 1] if lo > ubl[i + 1] else lo)
    for i in range(n - 2, -1, -1):
        hi = ol[i + 1] + ll[i]
        lo = ol[i + 1] - ll[i]
        v = ol[i]
        if v > hi:
            ol[i] = lbl[i] if hi < lbl[i] else (ubl[i] if hi > ubl[i] else hi)
        elif v < lo:
            ol[i] = lbl[i] if lo < lbl[i] else (ubl[i] if lo > ubl[i] else lo)
    return np.clip(np.asarray(ol, np.float64), lb, ub)


def _infer_same_fid_bridge_chords(
    plans: list,
    valid_idx: list[int],
    xys: list[np.ndarray],
    zs: list[np.ndarray],
    hws: list[float],
    abuts: list[tuple[bool, bool]],
    *,
    clear_m: float = 7.15,
    min_span_m: float = 5.0,
    max_span_m: float = 260.0,
) -> list[tuple[np.ndarray, np.ndarray, float, float, tuple[bool, bool], str]]:
    """Reconstruct bridge deck span chords between same-fid and collinear cross-fid abutments."""
    by_fid: dict[str, list[int]] = {}
    for pk, orig_i in enumerate(valid_idx):
        if abuts[pk][0] or abuts[pk][1]:
            fid_s = str(plans[orig_i][0])
            by_fid.setdefault(fid_s, []).append(pk)
    chords: list[tuple[np.ndarray, np.ndarray, float, float, tuple[bool, bool], str]] = []
    matched_out: set[int] = set()
    matched_in: set[int] = set()
    for fid_s, pks in by_fid.items():
        if len(pks) < 2:
            continue
        ends_out = [k for k in pks if abuts[k][1]]
        starts_in = [k for k in pks if abuts[k][0]]
        if not ends_out or not starts_in:
            continue
        used_in: set[int] = set()
        for ka in ends_out:
            pa = xys[ka][-1]
            za = float(zs[ka][-1])
            ta = pa - xys[ka][-2]
            na = float(math.hypot(float(ta[0]), float(ta[1])))
            if na < 1e-6:
                continue
            ta_u = ta / na
            best = None
            for kb in starts_in:
                if kb == ka or kb in used_in:
                    continue
                pb = xys[kb][0]
                ch = pb - pa
                L = float(math.hypot(float(ch[0]), float(ch[1])))
                if L < min_span_m or L > max_span_m:
                    continue
                ch_u = ch / L
                if float(ta_u[0] * ch_u[0] + ta_u[1] * ch_u[1]) < 0.35:
                    continue
                tb = xys[kb][1] - pb
                nb = float(math.hypot(float(tb[0]), float(tb[1])))
                if nb < 1e-6:
                    continue
                if float((tb[0] / nb) * ch_u[0] + (tb[1] / nb) * ch_u[1]) < 0.35:
                    continue
                if best is None or L < best[0]:
                    best = (L, kb, pb, float(zs[kb][0]))
            if best is not None:
                _L, kb, pb, zb = best
                used_in.add(kb)
                matched_out.add(ka)
                matched_in.add(kb)
                chords.append((
                    np.array([[float(pa[0]), float(pa[1])], [float(pb[0]), float(pb[1])]], np.float64),
                    np.array([za, zb], np.float64),
                    max(hws[ka], hws[kb]),
                    float(clear_m),
                    (True, True),
                    fid_s,
                ))
    # Pair remaining unpaired strictly collinear cross-fid facing abutments (e.g. way-split viaducts)
    rem_out: list[tuple[int, str, np.ndarray, float, np.ndarray, float]] = []
    rem_in: list[tuple[int, str, np.ndarray, float, np.ndarray, float]] = []
    for fid_s, pks in by_fid.items():
        for pk in pks:
            if len(xys[pk]) < 2:
                continue
            if abuts[pk][1] and pk not in matched_out:
                p = xys[pk][-1]
                t = p - xys[pk][-2]
                nt = float(math.hypot(float(t[0]), float(t[1])))
                if nt > 1e-6:
                    rem_out.append((pk, fid_s, p, float(zs[pk][-1]), t / nt, float(hws[pk])))
            if abuts[pk][0] and pk not in matched_in:
                p = xys[pk][0]
                t = p - xys[pk][1]  # outward into gap
                nt = float(math.hypot(float(t[0]), float(t[1])))
                if nt > 1e-6:
                    rem_in.append((pk, fid_s, p, float(zs[pk][0]), t / nt, float(hws[pk])))
    if rem_out and rem_in:
        cross_used_in: set[int] = set()
        for ka, fa, pa, za, ta_u, hwa in rem_out:
            best_c = None
            for kb, fb, pb, zb, tb_u, hwb in rem_in:
                if kb == ka or kb in cross_used_in or fa == fb:
                    continue
                if abs(hwa - hwb) > 2.0:
                    continue
                ch = pb - pa
                L = float(math.hypot(float(ch[0]), float(ch[1])))
                if L < min_span_m or L > max_span_m:
                    continue
                if abs(zb - za) > 0.14 * L + 1.5:
                    continue
                ch_u = ch / L
                c1 = float(ta_u[0] * ch_u[0] + ta_u[1] * ch_u[1])
                c2 = float(-tb_u[0] * ch_u[0] - tb_u[1] * ch_u[1])
                if c1 >= 0.90 and c2 >= 0.90:
                    if best_c is None or L < best_c[0]:
                        best_c = (L, kb, fb, pb, zb, hwb)
            if best_c is not None:
                _L, kb, _fb, pb, zb, hwb = best_c
                cross_used_in.add(kb)
                matched_out.add(ka)
                matched_in.add(kb)
                chords.append((
                    np.array([[float(pa[0]), float(pa[1])], [float(pb[0]), float(pb[1])]], np.float64),
                    np.array([za, zb], np.float64),
                    max(hwa, hwb),
                    float(clear_m),
                    (True, True),
                    fa,
                ))
    # Propagate parallel unpaired twin-carriageway abutments running alongside an inferred bridge chord
    if chords:
        matched_fids = {c[5] for c in chords}
        twin_extra: list[tuple[np.ndarray, np.ndarray, float, float, tuple[bool, bool], str]] = []
        base_chords = list(chords)
        for fid_s, pks in by_fid.items():
            if fid_s in matched_fids:
                continue
            for pk in pks:
                a0, a1 = abuts[pk]
                if a0 == a1 or len(xys[pk]) < 2:
                    continue
                if (a1 and pk in matched_out) or (a0 and pk in matched_in):
                    continue
                if a1:
                    pu = xys[pk][-1]
                    zu = float(zs[pk][-1])
                    tu = pu - xys[pk][-2]  # points outward from abutment into bridge gap
                else:
                    pu = xys[pk][0]
                    zu = float(zs[pk][0])
                    tu = pu - xys[pk][1]   # points outward from abutment into bridge gap
                nu = float(math.hypot(float(tu[0]), float(tu[1])))
                if nu < 1e-6:
                    continue
                tu_u = tu / nu
                for c_xy, c_z, _chw, _cclr, _cab, _cfid in base_chords:
                    cv = c_xy[1] - c_xy[0]
                    cL = float(math.hypot(float(cv[0]), float(cv[1])))
                    if cL < min_span_m:
                        continue
                    cu = cv / cL
                    dot_d = float(tu_u[0] * cu[0] + tu_u[1] * cu[1])
                    if abs(dot_d) < 0.85:
                        continue
                    if dot_d > 0.0:
                        ref_p, dir_u, dz_c = c_xy[0], cu, float(c_z[1] - c_z[0])
                    else:
                        ref_p, dir_u, dz_c = c_xy[1], -cu, float(c_z[0] - c_z[1])
                    rel = pu - ref_p
                    along = abs(float(rel[0] * dir_u[0] + rel[1] * dir_u[1]))
                    lat = abs(float(-rel[0] * dir_u[1] + rel[1] * dir_u[0]))
                    if along <= 8.0 and 3.0 <= lat <= 22.0:
                        p_end = pu + dir_u * cL
                        twin_extra.append((
                            np.array([[float(pu[0]), float(pu[1])], [float(p_end[0]), float(p_end[1])]], np.float64),
                            np.array([zu, zu + dz_c], np.float64),
                            float(hws[pk]),
                            float(clear_m),
                            (True, True),
                            fid_s,
                        ))
                        break
        chords.extend(twin_extra)
    return chords


def _resolve_coupled_difference_constraints(
    plans: list,
    valid_idx: list[int],
    active_plans: list[int],
    z_active_list: list[np.ndarray],
    lb_active_list: list[np.ndarray],
    ub_active_list: list[np.ndarray],
    xys: list[np.ndarray],
    zs: list[np.ndarray],
    hws: list[float],
    abuts: list[tuple[bool, bool]],
    abut_uppers: list[int],
    p_boxes: np.ndarray,
    z_minmax: tuple[np.ndarray, np.ndarray] | None,
    s_getter,
    *,
    max_grade: float,
    clone_modified: bool,
    cloned_orig: set[int],
    stats: dict[str, float],
    updated_orig: set[int] | None = None,
) -> tuple[int, float]:
    """Resolve residual grade-capped clearance conflicts via coupled difference constraints.

    Invoked strictly when one-way lowering leaves ``n_viol_after > 0`` or a
    grade-capped clearance pinch under ``BNE_SPECTRAL_CERT=on``. Uses O(1) 2D
    AABB + vertical-band prefiltering so cells without crossing upper bridge
    plans incur negligible overhead.
    """
    import spectral_cert
    if not abut_uppers:
        return 0, 0.0

    active_pos = {pk: idx for idx, pk in enumerate(active_plans)}
    mg_lim = float(max_grade) + 1e-3
    z_mins_all = z_minmax[0] if z_minmax is not None else None
    z_maxs_all = z_minmax[1] if z_minmax is not None else None
    moved_mids = {
        u for u in abut_uppers
        if u in active_pos and float(np.max(np.abs(z_active_list[active_pos[u]] - zs[u]))) > 1e-3
    }
    if moved_mids:
        # Keep only middle-tier abut_uppers that actually sit beneath another abut_upper in 3D
        stacked_mids: set[int] = set()
        for m_pk in moved_mids:
            mx0, my0, mx1, my1 = (
                float(p_boxes[m_pk, 0]), float(p_boxes[m_pk, 1]),
                float(p_boxes[m_pk, 2]), float(p_boxes[m_pk, 3]),
            )
            mz_min = float(z_mins_all[m_pk]) if z_mins_all is not None else float(zs[m_pk].min())
            mz_max = float(z_maxs_all[m_pk]) if z_maxs_all is not None else float(zs[m_pk].max())
            for top_pk in abut_uppers:
                if top_pk == m_pk:
                    continue
                if (
                    float(p_boxes[top_pk, 2]) < mx0 or float(p_boxes[top_pk, 0]) > mx1
                    or float(p_boxes[top_pk, 3]) < my0 or float(p_boxes[top_pk, 1]) > my1
                ):
                    continue
                tz_min = float(z_mins_all[top_pk]) if z_mins_all is not None else float(zs[top_pk].min())
                tz_max = float(z_maxs_all[top_pk]) if z_maxs_all is not None else float(zs[top_pk].max())
                if tz_max - mz_min >= 1.2 and tz_min - mz_max <= AMG_MAX_SEP_FOR_MULTILEVEL_M:
                    stacked_mids.add(m_pk)
                    break
        moved_mids = stacked_mids
    coupled_edges: list[tuple[int, int, int, int, float]] = []  # (hi_pk, hi_vi, lo_pk, lo_vi, req_sep)
    edge_seen: set[tuple[int, int, int, int]] = set()

    def _collect_edges(
        lo_candidates: list[int],
        hi_candidates: list[int],
        *,
        slack_ub: float,
        slack_sep: float,
        require_conflict: bool,
    ) -> None:
        for lo_pk in lo_candidates:
            c_idx = active_pos[lo_pk]
            z_lo = z_active_list[c_idx]
            ub_lo = ub_active_list[c_idx]
            sl_lo = s_getter(lo_pk)[0]
            g_over = (
                len(z_lo) >= 3
                and float((np.abs(z_lo[1:] - z_lo[:-1]) / np.maximum(sl_lo, 0.25)).max()) > mg_lim
            )
            res_mask = z_lo > ub_lo + 1e-3
            if g_over or slack_ub > 0.0:
                res_mask |= np.isfinite(ub_lo) & (z_lo >= ub_lo - max(1e-3, slack_ub))
            res_mask[0] = False
            res_mask[-1] = False
            res_idx = np.flatnonzero(res_mask)
            if not len(res_idx):
                continue
            lb_x0, lb_y0, lb_x1, lb_y1 = (
                float(p_boxes[lo_pk, 0]), float(p_boxes[lo_pk, 1]),
                float(p_boxes[lo_pk, 2]), float(p_boxes[lo_pk, 3]),
            )
            lo_zmin = float(z_mins_all[lo_pk]) if z_mins_all is not None else float(zs[lo_pk].min())
            lo_zmax = float(z_maxs_all[lo_pk]) if z_maxs_all is not None else float(zs[lo_pk].max())
            xy_lo = xys[lo_pk]
            z_lo0 = zs[lo_pk]
            for hi_pk in hi_candidates:
                if hi_pk == lo_pk or len(xys[hi_pk]) < 3:
                    continue
                if (
                    float(p_boxes[hi_pk, 2]) < lb_x0 or float(p_boxes[hi_pk, 0]) > lb_x1
                    or float(p_boxes[hi_pk, 3]) < lb_y0 or float(p_boxes[hi_pk, 1]) > lb_y1
                ):
                    continue
                if z_maxs_all is not None:
                    if float(z_maxs_all[hi_pk]) - lo_zmin < 1.2 or float(z_mins_all[hi_pk]) - lo_zmax > AMG_MAX_SEP_FOR_MULTILEVEL_M:
                        continue
                xy_hi = xys[hi_pk]
                z_hi0 = zs[hi_pk]
                z_hi_cur = z_active_list[active_pos[hi_pk]] if hi_pk in active_pos else z_hi0
                _sl_h, sc_hi = s_getter(hi_pk)
                dist, z_hi_at, _s_at = _nearest_on_polyline(
                    xy_lo[res_idx, 0], xy_lo[res_idx, 1], xy_hi, z_hi0, sc_hi,
                )
                _d2, z_hi_cur_at, _s2 = _nearest_on_polyline(
                    xy_lo[res_idx, 0], xy_lo[res_idx, 1], xy_hi, z_hi_cur, sc_hi,
                ) if hi_pk in active_pos else (dist, z_hi_at, _s_at)
                lim_d = hws[hi_pk] + 0.5
                for r_pos, vi in enumerate(res_idx.tolist()):
                    if float(dist[r_pos]) > lim_d:
                        continue
                    sep0 = float(z_hi_at[r_pos]) - float(z_lo0[vi])
                    if not (1.2 <= sep0 <= AMG_MAX_SEP_FOR_MULTILEVEL_M):
                        continue
                    req_sep = float(z_hi_at[r_pos]) - float(ub_lo[vi])
                    if req_sep <= 0.5 or req_sep > AMG_MAX_SEP_FOR_MULTILEVEL_M:
                        continue
                    live_sep = float(z_hi_cur_at[r_pos]) - float(z_lo[vi])
                    if require_conflict and (not g_over) and live_sep >= req_sep - 1e-3:
                        continue
                    if (not require_conflict) and live_sep > req_sep + slack_sep:
                        continue
                    d2_hi = (xy_hi[:, 0] - float(xy_lo[vi, 0])) ** 2 + (xy_hi[:, 1] - float(xy_lo[vi, 1])) ** 2
                    hi_vi = int(np.argmin(d2_hi))
                    if 0 < hi_vi < len(xy_hi) - 1:
                        ek = (hi_pk, hi_vi, lo_pk, vi)
                        if ek not in edge_seen:
                            edge_seen.add(ek)
                            coupled_edges.append((hi_pk, hi_vi, lo_pk, vi, req_sep))

    # Pass 1: strictly violated / grade-pinched crossings (plus lowered middle-tier crossings)
    _collect_edges(active_plans, abut_uppers, slack_ub=0.0, slack_sep=0.0, require_conflict=True)
    if moved_mids:
        _collect_edges(active_plans, sorted(moved_mids), slack_ub=1.5, slack_sep=0.0, require_conflict=True)

    if not coupled_edges:
        return 0, 0.0

    # Pass 2: if any conflicted edge touches a middle-tier bridge, include its tight adjacent tier edges
    mid_chain = sorted({e[0] for e in coupled_edges if e[0] in active_pos})
    if mid_chain:
        _collect_edges(mid_chain, abut_uppers, slack_ub=1.5, slack_sep=0.50, require_conflict=False)

    # Assemble compact subgraph over ONLY the coupled plans (bounded for sub-ms per-cell budget)
    sub_pks = sorted({e[0] for e in coupled_edges} | {e[2] for e in coupled_edges})
    if sum(len(zs[pk]) for pk in sub_pks) > 320:
        # Keep only strictly violated edges when a dense interchange has > 320 subgraph nodes
        strict_edges = []
        for hi_pk, hi_vi, lo_pk, lo_vi, req_sep in coupled_edges:
            z_hi_c = z_active_list[active_pos[hi_pk]] if hi_pk in active_pos else zs[hi_pk]
            z_lo_c = z_active_list[active_pos[lo_pk]]
            if float(z_hi_c[hi_vi]) - float(z_lo_c[lo_vi]) < req_sep - 1e-3:
                strict_edges.append((hi_pk, hi_vi, lo_pk, lo_vi, req_sep))
        if not strict_edges:
            return 0, 0.0
        coupled_edges = strict_edges
        sub_pks = sorted({e[0] for e in coupled_edges} | {e[2] for e in coupled_edges})
        if sum(len(zs[pk]) for pk in sub_pks) > 320:
            return 0, 0.0
    hi_set = {e[0] for e in coupled_edges}
    lo_set = {e[2] for e in coupled_edges}
    sub_off: dict[int, int] = {}
    z_init_parts: list[np.ndarray] = []
    lb_parts: list[np.ndarray] = []
    ub_parts: list[np.ndarray] = []
    grade_edges: list[tuple[int, int, float]] = []
    cur_off = 0
    for pk in sub_pks:
        sub_off[pk] = cur_off
        z_cur = z_active_list[active_pos[pk]] if pk in active_pos else zs[pk]
        z0_k = zs[pk]
        n_k = len(z0_k)
        lb_k = np.full(n_k, -np.inf, dtype=np.float64)
        ub_k = np.full(n_k, np.inf, dtype=np.float64)
        if pk in active_pos:
            lb_k = np.maximum(lb_k, lb_active_list[active_pos[pk]])
            if pk not in lo_set:
                ub_k = np.minimum(ub_k, ub_active_list[active_pos[pk]])
        if pk in hi_set and pk not in lo_set:
            # Upper bridge interior can lift gently up to +2.5 m without sagging below original deck
            lb_k = np.maximum(lb_k, z0_k - 0.05)
            ub_k = np.minimum(ub_k, z0_k + 2.50)
        # Strictly pin both endpoints of every participating plan
        lb_k[0] = float(z0_k[0])
        ub_k[0] = float(z0_k[0])
        lb_k[-1] = float(z0_k[-1])
        ub_k[-1] = float(z0_k[-1])
        z_init_parts.append(np.asarray(z_cur, dtype=np.float64))
        lb_parts.append(lb_k)
        ub_parts.append(ub_k)
        sl_k, _sc_k = s_getter(pk)
        for si in range(n_k - 1):
            grade_edges.append((cur_off + si, cur_off + si + 1, float(max_grade) * max(float(sl_k[si]), 0.25)))
        cur_off += n_k

    z_init_sub = np.concatenate(z_init_parts)
    lb_sub = np.concatenate(lb_parts)
    ub_sub = np.concatenate(ub_parts)
    dc_list = [
        spectral_cert.DifferenceConstraint(
            f"clr:{hi_pk}:{hi_vi}:{lo_pk}:{lo_vi}",
            sub_off[hi_pk] + hi_vi,
            sub_off[lo_pk] + lo_vi,
            req_sep,
            hard=False,
        )
        for hi_pk, hi_vi, lo_pk, lo_vi, req_sep in coupled_edges
    ]

    sol = spectral_cert.solve_difference_constraints_atomic(
        z_init_sub, dc_list, lower_bounds=lb_sub, upper_bounds=ub_sub, grade_edges=grade_edges,
    )
    stats["dc_elapsed_ms"] = float(sol.get("elapsed_ms", 0.0))
    stats["dc_conflicts_resolved"] = float(sol.get("conflicts_resolved", 0))
    if (not sol.get("feasible") or sol.get("conflicts_resolved", 0) > 0) and len(z_init_sub) <= 128:
        hodge_edges = [
            (sub_off[hi_pk] + hi_vi, sub_off[lo_pk] + lo_vi, req_sep)
            for hi_pk, hi_vi, lo_pk, lo_vi, req_sep in coupled_edges
        ]
        h_sol = spectral_cert.solve_hodge_helmholtz_clearance_cut(
            z_init_sub, hodge_edges,
            grade_edges=grade_edges, lower_bounds=lb_sub, upper_bounds=ub_sub,
        )
        stats["hodge_elapsed_ms"] = float(h_sol.get("elapsed_ms", 0.0))
        stats["hodge_cut_edges"] = float(h_sol.get("n_cut_edges", 0))
        if not sol.get("feasible") and h_sol.get("ok"):
            sol = {"feasible": True, "z": h_sol["z"], "conflicts_resolved": sol.get("conflicts_resolved", 0)}
    if not sol.get("feasible"):
        return 0, 0.0

    z_out = np.asarray(sol["z"], dtype=np.float64)
    # Verify actual improvement (higher clearance OR reduced grade-cap violation) before writing back
    improved = False
    for hi_pk, hi_vi, lo_pk, lo_vi, _req in coupled_edges:
        u_i = sub_off[hi_pk] + hi_vi
        v_i = sub_off[lo_pk] + lo_vi
        if float(z_out[u_i] - z_out[v_i]) > float(z_init_sub[u_i] - z_init_sub[v_i]) + 1e-3:
            improved = True
            break
    if not improved:
        for pk in lo_set:
            o0 = sub_off[pk]
            o1 = o0 + len(zs[pk])
            ds_k = np.maximum(s_getter(pk)[0], 0.25)
            g_old = float((np.abs(np.diff(z_init_sub[o0:o1])) / ds_k).max())
            g_new = float((np.abs(np.diff(z_out[o0:o1])) / ds_k).max())
            if g_old > mg_lim and g_new < g_old - 1e-3:
                improved = True
                break
    if not improved:
        return 0, 0.0

    import copy as _copy
    max_dz = 0.0
    n_updated = 0
    for pk in sub_pks:
        o0 = sub_off[pk]
        o1 = o0 + len(zs[pk])
        z_new = z_out[o0:o1].copy()
        dz = float(np.abs(z_new - zs[pk]).max())
        if dz <= 1e-9:
            continue
        if dz > max_dz:
            max_dz = dz
        orig_i = valid_idx[pk]
        fid_o, pl_o = plans[orig_i]
        if clone_modified and orig_i not in cloned_orig:
            pl_o = _copy.copy(pl_o)
            plans[orig_i] = (fid_o, pl_o)
            cloned_orig.add(orig_i)
        pl_o.z = z_new
        if pk in active_pos:
            z_active_list[active_pos[pk]] = z_new
        if updated_orig is not None:
            updated_orig.add(orig_i)
        n_updated += 1
    if n_updated:
        stats["dc_coupled_applied"] = float(n_updated)
    return n_updated, max_dz


def _apply_hermite_twist_pass(
    plans: list,
    valid_idx: list[int],
    xys: list[np.ndarray],
    hws: list[float],
    plan_offs: np.ndarray,
    lb_all: np.ndarray,
    ub_all: np.ndarray,
    s_getter,
    *,
    clone_modified: bool,
    cloned_orig: set[int],
    max_grade: float,
    stats: dict[str, float],
    check_bounds: bool = False,
    skip_orig: set[int] | None = None,
) -> float:
    """Apply BNE_HERMITE_TWIST C^2 deck dihedral fairing to curved/kinked cell plans."""
    import hermite_twist
    if not hermite_twist.is_on():
        return 0.0
    ht_cands: list[tuple[int, int, bool, np.ndarray, np.ndarray | None]] = []
    ht_decks: list[dict] = []
    has_any_lb = bool(np.isfinite(lb_all).any())
    has_any_ub = bool(np.isfinite(ub_all).any())
    for pk, orig_i in enumerate(valid_idx):
        if skip_orig and orig_i in skip_orig:
            continue
        _fid_h, pl_h = plans[orig_i]
        d_h = getattr(pl_h, "__dict__", None)
        z_cur = d_h.get("z") if d_h is not None else pl_h.z
        if not (isinstance(z_cur, np.ndarray) and z_cur.dtype == np.float64):
            z_cur = np.asarray(z_cur, np.float64)
        n_v = len(z_cur)
        if n_v < 5:
            continue
        b_raw = d_h.get("bank") if d_h is not None else getattr(pl_h, "bank", None)
        has_b = b_raw is not None and len(b_raw) == n_v
        b_cur = (
            b_raw if (has_b and isinstance(b_raw, np.ndarray) and b_raw.dtype == np.float64)
            else (np.asarray(b_raw, np.float64) if has_b else None)
        )
        has_bank_var = bool(has_b and float(np.abs(b_cur).max()) > 1e-4)
        has_bound_viol = False
        p0 = int(plan_offs[pk])
        p1 = int(plan_offs[pk + 1])
        lb_k = lb_all[p0:p1] if has_any_lb else None
        ub_k = ub_all[p0:p1] if has_any_ub else None
        if check_bounds:
            has_bound_viol = bool(
                (lb_k is not None and (z_cur[2:-2] < lb_k[2:-2] - 1e-6).any())
                or (ub_k is not None and (z_cur[2:-2] > ub_k[2:-2] + 1e-6).any())
            )
        has_z_kink = False
        if not has_bank_var and not has_bound_viol:
            dz_v = z_cur[1:] - z_cur[:-1]
            if float(np.abs(dz_v).max()) > 0.10:
                sl_h, _sc_h = s_getter(pk)
                if len(sl_h) and float(sl_h.min()) >= 0.05:
                    g_v = dz_v / sl_h
                    has_z_kink = float(np.abs(g_v[1:] - g_v[:-1]).max()) > 0.145
            if not has_z_kink:
                continue
        else:
            sl_h, _sc_h = s_getter(pk)
            if len(sl_h) and float(sl_h.min()) < 0.05:
                continue
        ht_cands.append((orig_i, pk, has_b, z_cur, b_cur))
        ht_decks.append({
            "xy": xys[pk],
            "z": z_cur,
            "bank": b_cur,
            "half_width_m": hws[pk],
            "lb": lb_k if (lb_k is not None and np.isfinite(lb_k).any()) else None,
            "ub": ub_k if (ub_k is not None and np.isfinite(ub_k).any()) else None,
        })
    if not ht_decks:
        return 0.0
    ht_out, ht_st = hermite_twist.fair_cell_decks_hermite(ht_decks)
    stats["ht_decks_faired"] = ht_st.get("ht_decks_faired", 0.0)
    stats["ht_elapsed_ms"] = ht_st.get("ht_elapsed_ms", 0.0)
    max_dz = 0.0
    if ht_st.get("ht_decks_faired", 0.0) > 0.0:
        for (orig_i, pk, has_b, z_prev, b_prev), upd in zip(ht_cands, ht_out):
            z_h = upd["z"]
            b_h = upd.get("bank")
            dz_h = float(np.abs(z_h - z_prev).max())
            db_h = (
                float(np.abs(b_h - b_prev).max()) if (has_b and b_h is not None)
                else (float(np.abs(b_h).max()) if b_h is not None else 0.0)
            )
            if dz_h <= 1e-9 and db_h <= 1e-9:
                continue
            sl_h, _sc_h = s_getter(pk)
            ds_h = np.maximum(sl_h, 0.25)
            g_prev = float((np.abs(z_prev[1:] - z_prev[:-1]) / ds_h).max())
            g_new = float((np.abs(z_h[1:] - z_h[:-1]) / ds_h).max())
            if g_new > max(g_prev + 1e-3, max_grade + 1e-3):
                continue
            fid_o, pl_o = plans[orig_i]
            if clone_modified and orig_i not in cloned_orig:
                pl_o = copy.copy(pl_o)
                plans[orig_i] = (fid_o, pl_o)
                cloned_orig.add(orig_i)
            if dz_h > 1e-9:
                pl_o.z = z_h
                if dz_h > max_dz:
                    max_dz = dz_h
            if has_b and b_h is not None and db_h > 1e-9:
                pl_o.bank = b_h
    return max_dz


def relax_cell_plans(
    plans: list[tuple[str, object]],
    deck_obstacles: list[tuple[np.ndarray, np.ndarray, float, float, tuple[bool, bool]]] | None = None,
    portal_mouths: list[tuple[np.ndarray, float, float]] | None = None,
    *,
    vcycles: int = AMG_VCYCLES,
    max_grade: float = AMG_MAX_GRADE,
    clone_modified: bool = False,
) -> dict[str, float]:
    """2-level AMG vertical clearance relaxation across a cell's plans in-place.

    Args:
        plans: list of ``(fid, Plan)`` where each ``Plan`` has ``.xy (n, 2)``,
            ``.z (n,)``, ``.half`` / ``.road_half``, ``.abut (bool, bool)``,
            and optional ``.rank`` / ``._tunnel``.
        deck_obstacles: optional list of ``(xy (m, 2), z_ceil (m,), half_w,
            clr_m, (j0, j1))`` representing elevated viaduct/bridge deck spans
            whose interior underside requires clearance ``z <= z_ceil - clr_m``.
        portal_mouths: optional list of ``(xy_pt (2,), z_mouth, radius_m)``
            anchoring tunnel portal mouth heights against sudden approach steps.

    Returns:
        Telemetry dict (``elapsed_ms``, ``n_plans``, ``n_active_plans``,
        ``n_violated_before``, ``n_violated_after``, ``max_delta_m``).
    """
    t0 = time.perf_counter()
    stats = {
        "elapsed_ms": 0.0,
        "n_plans": float(len(plans)),
        "n_active_plans": 0.0,
        "n_violated_before": 0.0,
        "n_violated_after": 0.0,
        "max_delta_m": 0.0,
    }
    if not plans:
        return stats

    # Extract plan metadata once and compute all bboxes vectorized via reduceat
    valid_idx: list[int] = []
    xys: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    hws: list[float] = []
    abuts: list[tuple[bool, bool]] = []
    tunnels: list[bool] = []
    lens_list: list[int] = []
    total_v = 0

    for idx, (_fid, pl) in enumerate(plans):
        d = getattr(pl, "__dict__", None)
        if d is not None:
            xy = d.get("xy")
            z = d.get("z")
        else:
            xy = getattr(pl, "xy", None)
            z = getattr(pl, "z", None)
        if xy is None or z is None:
            continue
        xy_a = xy if (isinstance(xy, np.ndarray) and xy.dtype == np.float64) else np.asarray(xy, np.float64)
        z_a = z if (isinstance(z, np.ndarray) and z.dtype == np.float64) else np.asarray(z, np.float64)
        n_v = len(xy_a)
        if n_v < 2 or len(z_a) != n_v:
            continue
        if d is not None:
            hw = float(d.get("road_half", d.get("half", 4.0)))
            ab = d.get("abut")
            is_tun = bool(d.get("_tunnel", False))
        else:
            hw = float(getattr(pl, "road_half", getattr(pl, "half", 4.0)))
            ab = getattr(pl, "abut", None)
            is_tun = bool(getattr(pl, "_tunnel", False))
        valid_idx.append(idx)
        xy2 = xy_a[:, :2] if xy_a.shape[1] > 2 else xy_a
        xys.append(xy2)
        zs.append(z_a)
        hws.append(hw)
        abuts.append((bool(ab[0]), bool(ab[1])) if ab else (False, False))
        tunnels.append(is_tun)
        lens_list.append(n_v)
        total_v += n_v

    np_valid = len(valid_idx)
    if np_valid == 0:
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return stats

    # Pack all valid plan vertices once into contiguous flat arrays
    lens = np.asarray(lens_list, dtype=np.int64)
    plan_offs = np.empty(np_valid + 1, np.int64)
    plan_offs[0] = 0
    np.cumsum(lens, out=plan_offs[1:])
    if np_valid == 1:
        xy0 = xys[0]
        all_x = xy0[:, 0].copy()
        all_y = xy0[:, 1].copy()
        all_z = zs[0].copy()
        all_pid = np.zeros(total_v, np.int64)
    else:
        all_xy = np.concatenate(xys, axis=0)
        all_x = np.ascontiguousarray(all_xy[:, 0])
        all_y = np.ascontiguousarray(all_xy[:, 1])
        all_z = np.concatenate(zs)
        all_pid = np.repeat(np.arange(np_valid, dtype=np.int64), lens)

    starts = plan_offs[:-1]
    pads = np.asarray(hws, dtype=np.float64) + 1.5
    p_boxes = np.empty((np_valid, 4), np.float64)
    p_boxes[:, 0] = np.minimum.reduceat(all_x, starts) - pads
    p_boxes[:, 1] = np.minimum.reduceat(all_y, starts) - pads
    p_boxes[:, 2] = np.maximum.reduceat(all_x, starts) + pads
    p_boxes[:, 3] = np.maximum.reduceat(all_y, starts) + pads
    cell_x0 = float(p_boxes[:, 0].min())
    cell_y0 = float(p_boxes[:, 1].min())
    cell_x1 = float(p_boxes[:, 2].max())
    cell_y1 = float(p_boxes[:, 3].max())

    ub_all = np.full(total_v, np.inf, np.float64)
    lb_all = np.full(total_v, -np.inf, np.float64)
    s_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _get_s(k: int) -> tuple[np.ndarray, np.ndarray]:
        got = s_cache.get(k)
        if got is None:
            got = _polyline_arclen(xys[k])
            s_cache[k] = got
        return got

    portal_pins: dict[int, list[int]] = {}
    eik_pks_all: set[int] = set()

    # 1. Deck-span clearance constraints (stacked viaducts & overpasses)
    if deck_obstacles:
        import bsp_prism_gate
        if bsp_prism_gate.is_on():
            bsp_bank = bsp_prism_gate.build_deck_prisms(
                deck_obstacles, abut_guard_m=AMG_ABUT_GUARD_M,
            )
            if bsp_bank.count > 0:
                z_ub_bsp, bsp_hits = bsp_prism_gate.eval_prism_plan_ceilings(
                    bsp_bank, all_x, all_y, all_z,
                    min_sep_m=1.2, max_sep_m=AMG_MAX_SEP_FOR_MULTILEVEL_M,
                )
                if bsp_hits > 0:
                    np.minimum(ub_all, z_ub_bsp, out=ub_all)
                    stats["bsp_prism_hits"] = float(bsp_hits)
        else:
            for dxy, dz, dhw, dclr, (j0, j1) in deck_obstacles:
                dxy_a = dxy if (isinstance(dxy, np.ndarray) and dxy.dtype == np.float64) else np.asarray(dxy, np.float64)
                if dxy_a.shape[1] > 2:
                    dxy_a = dxy_a[:, :2]
                dz_a = dz if (isinstance(dz, np.ndarray) and dz.dtype == np.float64) else np.asarray(dz, np.float64)
                if len(dxy_a) < 2 or len(dz_a) != len(dxy_a):
                    continue
                pad_d = float(dhw) + 1.5
                dmin = dxy_a.min(axis=0)
                dmax = dxy_a.max(axis=0)
                dx0_b, dy0_b = float(dmin[0]) - pad_d, float(dmin[1]) - pad_d
                dx1_b, dy1_b = float(dmax[0]) + pad_d, float(dmax[1]) + pad_d
                if dx1_b < cell_x0 or dx0_b > cell_x1 or dy1_b < cell_y0 or dy0_b > cell_y1:
                    continue
                in_b = (all_x >= dx0_b) & (all_x <= dx1_b) & (all_y >= dy0_b) & (all_y <= dy1_b)
                if not in_b.any():
                    continue
                sc_d = _polyline_arclen(dxy_a)[1]
                L_d = float(sc_d[-1])
                if L_d <= 2.0:
                    continue
                ib = np.flatnonzero(in_b)
                dist, z_dk, s_dk = _nearest_on_polyline(all_x[ib], all_y[ib], dxy_a, dz_a, sc_d)
                dz_below = z_dk - all_z[ib]
                hit_sub = (
                    (dist <= float(dhw) + 0.35)
                    & (dz_below >= 1.2)
                    & (dz_below <= AMG_MAX_SEP_FOR_MULTILEVEL_M)
                )
                if not j0:
                    hit_sub &= s_dk >= AMG_ABUT_GUARD_M
                if not j1:
                    hit_sub &= (L_d - s_dk) >= AMG_ABUT_GUARD_M
                if hit_sub.any():
                    hi_idx = ib[hit_sub]
                    ub_all[hi_idx] = np.minimum(ub_all[hi_idx], z_dk[hit_sub] - float(dclr))
    else:
        import hermite_twist
        import spectral_cert
        if hermite_twist.is_on() and spectral_cert.is_on() and np_valid >= 3:
            inferred = _infer_same_fid_bridge_chords(plans, valid_idx, xys, zs, hws, abuts)
            if inferred:
                skip_mask = np.zeros(total_v, dtype=bool)
                for pk_a in range(np_valid):
                    p0_a = int(plan_offs[pk_a])
                    p1_a = int(plan_offs[pk_a + 1])
                    if tunnels[pk_a]:
                        skip_mask[p0_a:p1_a] = True
                    elif abuts[pk_a][0] or abuts[pk_a][1]:
                        _sl_a, sc_a = _get_s(pk_a)
                        L_a = float(sc_a[-1]) if len(sc_a) else 0.0
                        if abuts[pk_a][0]:
                            skip_mask[p0_a:p1_a] |= sc_a <= 12.0
                        if abuts[pk_a][1]:
                            skip_mask[p0_a:p1_a] |= (L_a - sc_a) <= 12.0
                eik_sources: list[tuple[int, int, float, bool]] = []
                for dxy_a, dz_a, dhw, dclr, _ab_c, br_fid in inferred:
                    dclr_eff = max(float(dclr), 7.75) if float(dhw) >= 3.8 else float(dclr)
                    pad_d = float(dhw) + 1.5
                    dx0 = min(float(dxy_a[0, 0]), float(dxy_a[1, 0])) - pad_d
                    dy0 = min(float(dxy_a[0, 1]), float(dxy_a[1, 1])) - pad_d
                    dx1 = max(float(dxy_a[0, 0]), float(dxy_a[1, 0])) + pad_d
                    dy1 = max(float(dxy_a[0, 1]), float(dxy_a[1, 1])) + pad_d
                    if dx1 < cell_x0 or dx0 > cell_x1 or dy1 < cell_y0 or dy0 > cell_y1:
                        continue
                    in_box = (~skip_mask) & (all_x >= dx0) & (all_x <= dx1) & (all_y >= dy0) & (all_y <= dy1)
                    if not in_box.any():
                        continue
                    ib = np.flatnonzero(in_box)
                    cdx = float(dxy_a[1, 0] - dxy_a[0, 0])
                    cdy = float(dxy_a[1, 1] - dxy_a[0, 1])
                    L_c = math.hypot(cdx, cdy)
                    if L_c <= 2.0:
                        continue
                    tx_c, ty_c = cdx / L_c, cdy / L_c
                    sc_d = _polyline_arclen(dxy_a)[1]
                    dist, z_dk, s_dk = _nearest_on_polyline(all_x[ib], all_y[ib], dxy_a, dz_a, sc_d)
                    sep = z_dk - all_z[ib]
                    lim_d = float(dhw) + 0.5
                    hit_sub = (
                        (dist <= lim_d)
                        & (s_dk >= 1.5)
                        & ((L_c - s_dk) >= 1.5)
                        & (sep >= 0.5)
                        & (sep < dclr_eff)
                    )
                    if not hit_sub.any():
                        continue
                    cand_i = ib[hit_sub]
                    sep_sub = sep[hit_sub]
                    s_dk_sub = s_dk[hit_sub]
                    z_dk_sub = z_dk[hit_sub]
                    c_end0 = dxy_a[0]
                    c_end1 = dxy_a[1]
                    abut_touch_cache: dict[int, bool] = {}
                    for ci_k, gi in enumerate(cand_i.tolist()):
                        pk_l = int(all_pid[gi])
                        if str(plans[valid_idx[pk_l]][0]) == br_fid:
                            continue
                        loc = gi - int(plan_offs[pk_l])
                        xy_l = xys[pk_l]
                        lv = len(xy_l)
                        sep_v = float(sep_sub[ci_k])
                        s_v = float(s_dk_sub[ci_k])
                        is_end = (loc == 0 or loc == lv - 1)
                        if is_end:
                            if sep_v < 2.0:
                                continue
                            # Protect junction endpoints and tunnel portals; only lower isolated free dead-ends
                            gx_e, gy_e = float(all_x[gi]), float(all_y[gi])
                            other_d2 = (all_x - gx_e) ** 2 + (all_y - gy_e) ** 2
                            if bool(((all_pid != pk_l) & (other_d2 <= 9.0)).any()):
                                continue
                            if portal_mouths and any(
                                (float(m_xy[0]) - gx_e) ** 2 + (float(m_xy[1]) - gy_e) ** 2 <= 100.0
                                for m_xy, _mz, _mr in portal_mouths
                            ):
                                continue
                        elif sep_v < 2.0:
                            # Shallow initial terrain separation: require strict mid-span transverse crossing
                            # >= 6 m from both bridge abutments and >= 4 m clearance from abutment seats
                            if s_v < 6.0 or (L_c - s_v) < 6.0:
                                continue
                            touched = abut_touch_cache.get(pk_l)
                            if touched is None:
                                d2_0 = (xy_l[:, 0] - float(c_end0[0])) ** 2 + (xy_l[:, 1] - float(c_end0[1])) ** 2
                                d2_1 = (xy_l[:, 0] - float(c_end1[0])) ** 2 + (xy_l[:, 1] - float(c_end1[1])) ** 2
                                touched = bool((d2_0.min() <= 16.0) or (d2_1.min() <= 16.0))
                                abut_touch_cache[pk_l] = touched
                            if touched:
                                continue
                        p_prev = xy_l[max(0, loc - 1)]
                        p_next = xy_l[min(lv - 1, loc + 1)]
                        dlx = float(p_next[0] - p_prev[0])
                        dly = float(p_next[1] - p_prev[1])
                        dll = math.hypot(dlx, dly)
                        cos_lim = 0.50 if sep_v < 2.0 else 0.72
                        if dll > 1e-6 and abs((dlx / dll) * tx_c + (dly / dll) * ty_c) > cos_lim:
                            continue
                        eik_sources.append((pk_l, loc, float(z_dk_sub[ci_k]) - dclr_eff, is_end))
                if eik_sources:
                    eik_ub, eik_st = spectral_cert.propagate_eikonal_clearance_field(
                        xys, zs, abuts, tunnels, eik_sources, _get_s,
                        portal_mouths=portal_mouths,
                    )
                    stats.update(eik_st)
                    for (pk_u, loc_u), z_u in eik_ub.items():
                        gi_u = int(plan_offs[pk_u]) + loc_u
                        if z_u < ub_all[gi_u]:
                            ub_all[gi_u] = z_u
                            eik_pks_all.add(pk_u)

    # 2. Plan-vs-plan multi-level stacked crossing constraints (pre-filtered to abutment uppers / tunnel lowers)
    abut_uppers: list[int] = []
    z_minmax_all: tuple[np.ndarray, np.ndarray] | None = None
    if np_valid >= 2:
        abut_uppers = [k for k in range(np_valid) if abuts[k][0] or abuts[k][1]]
        tunnel_lowers = [k for k in range(np_valid) if tunnels[k]]
        hi_mode: dict[int, bool] = {}  # hi_k -> True if all lowers allowed, False if tunnel lowers only
        if abut_uppers or tunnel_lowers:
            z_mins = np.minimum.reduceat(all_z, starts)
            z_maxs = np.maximum.reduceat(all_z, starts)
            z_minmax_all = (z_mins, z_maxs)
        if abut_uppers:
            hi_boxes = p_boxes[abut_uppers]
            for pk, hi_pos in _spatial_hash_overlap_pairs(p_boxes, hi_boxes, cell_m=AMG_CELL_M):
                hi_k = abut_uppers[hi_pos]
                if pk == hi_k:
                    continue
                if z_maxs[hi_k] - z_mins[pk] < AMG_MIN_SEP_FOR_MULTILEVEL_M or z_mins[hi_k] - z_maxs[pk] >= AMG_PLAN_CLEAR_M:
                    continue
                hi_mode[hi_k] = True
        if tunnel_lowers:
            tun_boxes = p_boxes[tunnel_lowers]
            for tun_pos, hi_k in _spatial_hash_overlap_pairs(tun_boxes, p_boxes, cell_m=AMG_CELL_M):
                lo_k = tunnel_lowers[tun_pos]
                if lo_k == hi_k:
                    continue
                if z_maxs[hi_k] - z_mins[lo_k] < AMG_MIN_SEP_FOR_MULTILEVEL_M or z_mins[hi_k] - z_maxs[lo_k] >= AMG_PLAN_CLEAR_M:
                    continue
                if hi_k not in hi_mode:
                    hi_mode[hi_k] = False
        if hi_mode:
            # Protect bridge abutment ends (within 10 m of any bridge abutment seat),
            # tunnel portal mouth throats ([0, 10 m] / [L - 10 m, L]), and plan junction
            # endpoints so plan-vs-plan lowering never buries portal mouths or detaches junctions.
            abut_prot_v = np.zeros(total_v, dtype=bool)
            abut_prot_v[plan_offs[:-1]] = True
            abut_prot_v[plan_offs[1:] - 1] = True
            for lk in tunnel_lowers:
                p0_t = int(plan_offs[lk])
                p1_t = int(plan_offs[lk + 1])
                _sl_t, sc_t = _get_s(lk)
                L_t = float(sc_t[-1]) if len(sc_t) else 0.0
                abut_prot_v[p0_t:p1_t] |= (sc_t <= 10.0) | ((L_t - sc_t) <= 10.0)
            abut_pts = []
            for k in abut_uppers:
                p0_k = int(plan_offs[k])
                p1_k = int(plan_offs[k + 1])
                _sl_k, sc_k = _get_s(k)
                L_k = float(sc_k[-1]) if len(sc_k) else 0.0
                if abuts[k][0]:
                    abut_prot_v[p0_k:p1_k] |= sc_k <= 10.0
                    abut_pts.append((float(xys[k][0, 0]), float(xys[k][0, 1])))
                if abuts[k][1]:
                    abut_prot_v[p0_k:p1_k] |= (L_k - sc_k) <= 10.0
                    abut_pts.append((float(xys[k][-1, 0]), float(xys[k][-1, 1])))
            if abut_pts:
                r2_ab = 10.0 * 10.0
                for ax_ab, ay_ab in abut_pts:
                    abut_prot_v |= ((all_x - ax_ab) ** 2 + (all_y - ay_ab) ** 2) <= r2_ab
            all_is_tun = None
            if any(not allow_all for allow_all in hi_mode.values()):
                all_is_tun = np.zeros(total_v, dtype=bool)
                for lk in tunnel_lowers:
                    all_is_tun[plan_offs[lk]:plan_offs[lk + 1]] = True
            for hi_k, allow_all in hi_mode.items():
                hx0, hy0, hx1, hy1 = (
                    float(p_boxes[hi_k, 0]),
                    float(p_boxes[hi_k, 1]),
                    float(p_boxes[hi_k, 2]),
                    float(p_boxes[hi_k, 3]),
                )
                in_hb = (
                    (all_x >= hx0)
                    & (all_x <= hx1)
                    & (all_y >= hy0)
                    & (all_y <= hy1)
                    & (all_pid != hi_k)
                    & (~abut_prot_v)
                )
                if not allow_all and all_is_tun is not None:
                    in_hb &= all_is_tun
                if not in_hb.any():
                    continue
                ib = np.flatnonzero(in_hb)
                dist, z_hi_at, s_hi_at = _nearest_on_polyline(
                    all_x[ib], all_y[ib], xys[hi_k], zs[hi_k], _get_s(hi_k)[1]
                )
                sep = z_hi_at - all_z[ib]
                lim_d = hws[hi_k] + 0.25
                hit_sub = (dist <= lim_d) & (sep >= AMG_MIN_SEP_FOR_MULTILEVEL_M) & (sep < AMG_PLAN_CLEAR_M)
                if hit_sub.any():
                    # For non-tunnel ground plans, only apply plan-vs-plan lowering on genuine transverse crossings
                    # (|cos(theta)| <= 0.55), never on parallel retaining-wall frontage roads beside an embankment.
                    hit_pos = np.flatnonzero(hit_sub)
                    xy_hi = xys[hi_k]
                    sc_hi = _get_s(hi_k)[1]
                    hi_seg_idx = np.clip(np.searchsorted(sc_hi, s_hi_at[hit_pos]) - 1, 0, len(xy_hi) - 2)
                    dhx = xy_hi[hi_seg_idx + 1, 0] - xy_hi[hi_seg_idx, 0]
                    dhy = xy_hi[hi_seg_idx + 1, 1] - xy_hi[hi_seg_idx, 1]
                    dhl = np.maximum(np.hypot(dhx, dhy), 1e-9)
                    htx = dhx / dhl
                    hty = dhy / dhl
                    g_hits = ib[hit_pos]
                    cos_ang = np.empty(len(hit_pos), np.float64)
                    for ci_h, gi_h in enumerate(g_hits.tolist()):
                        pk_h = int(all_pid[gi_h])
                        loc_h = gi_h - int(plan_offs[pk_h])
                        xy_lo = xys[pk_h]
                        si_lo = min(loc_h, len(xy_lo) - 2)
                        dlx = float(xy_lo[si_lo + 1, 0] - xy_lo[si_lo, 0])
                        dly = float(xy_lo[si_lo + 1, 1] - xy_lo[si_lo, 1])
                        dll = max(math.hypot(dlx, dly), 1e-9)
                        cos_ang[ci_h] = abs((dlx / dll) * float(htx[ci_h]) + (dly / dll) * float(hty[ci_h]))
                    keep_cross = cos_ang <= 0.55
                    if all_is_tun is not None:
                        keep_cross |= all_is_tun[g_hits]
                    if keep_cross.any():
                        hi_idx = g_hits[keep_cross]
                        ub_all[hi_idx] = np.minimum(ub_all[hi_idx], z_hi_at[hit_pos[keep_cross]] - AMG_PLAN_CLEAR_M)

    # 3. Portal mouth anchoring (keep tunnel portal mouth vertex pinned smoothly)
    import spectral_cert
    if spectral_cert.is_on() and len(abut_uppers) >= 2:
        sc_ub, sc_ia = spectral_cert.eval_stacked_deck_ia_bounds(
            xys, zs, hws, abuts,
            plan_indices=abut_uppers,
            plan_offs=plan_offs,
            p_boxes=p_boxes,
            z_minmax=z_minmax_all,
            s_getter=_get_s,
        )
        if (sc_ia["n_stacked_hits"] > 0.0) or (sc_ia.get("n_sat_obb_hits", 0.0) > 0.0):
            np.minimum(ub_all, sc_ub, out=ub_all)
            stats["sc_stacked_hits"] = sc_ia["n_stacked_hits"]
            if sc_ia.get("n_sat_obb_hits", 0.0) > 0.0:
                stats["sc_sat_obb_hits"] = sc_ia["n_sat_obb_hits"]

    if portal_mouths:
        for m_xy, m_z, m_r in portal_mouths:
            mx, my = float(m_xy[0]), float(m_xy[1])
            mr = float(m_r)
            if cell_x1 < mx - mr or cell_x0 > mx + mr or cell_y1 < my - mr or cell_y0 > my + mr:
                continue
            d2 = (all_x - mx) ** 2 + (all_y - my) ** 2
            near = np.flatnonzero(d2 <= mr * mr)
            if not len(near):
                continue
            best_by_plan: dict[int, tuple[float, int]] = {}
            for gidx in near.tolist():
                pk = int(all_pid[gidx])
                dv = float(d2[gidx])
                prev = best_by_plan.get(pk)
                if prev is None or dv < prev[0]:
                    best_by_plan[pk] = (dv, gidx)
            mz_f = float(m_z)
            for pk, (_dv, gidx) in best_by_plan.items():
                if abs(float(all_z[gidx]) - mz_f) <= 3.5:
                    if mz_f + AMG_PORTAL_CLEAR_M < ub_all[gidx]:
                        ub_all[gidx] = mz_f + AMG_PORTAL_CLEAR_M
                    if mz_f - AMG_PORTAL_CLEAR_M > lb_all[gidx]:
                        lb_all[gidx] = mz_f - AMG_PORTAL_CLEAR_M
                    portal_pins.setdefault(pk, []).append(gidx - int(plan_offs[pk]))

    # Identify active plans that actually have at least one violated clearance bound
    viol = (all_z > ub_all + 1e-4) | (all_z < lb_all - 1e-4)
    n_viol_before = int(viol.sum())
    stats["n_violated_before"] = float(n_viol_before)
    if n_viol_before == 0:
        cloned_zero: set[int] = set()
        import clothoid_ease
        if clothoid_ease.is_on():
            ce_st = clothoid_ease.ease_cell_plans(
                plans,
                ub_flat=(ub_all, lb_all, plan_offs, valid_idx),
                clone_modified=clone_modified,
            )
            stats["ce_vert_eased"] = ce_st["n_vert_eased"]
            stats["ce_bank_eased"] = ce_st["n_bank_eased"]
        ht_dz = _apply_hermite_twist_pass(
            plans, valid_idx, xys, hws, plan_offs, lb_all, ub_all, _get_s,
            clone_modified=clone_modified, cloned_orig=cloned_zero,
            max_grade=max_grade, stats=stats,
        )
        if ht_dz > 0.0:
            stats["max_delta_m"] = max(stats.get("max_delta_m", 0.0), ht_dz)
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return stats

    active_plans = np.unique(all_pid[viol]).tolist()
    stats["n_active_plans"] = float(len(active_plans))

    # Assemble flat arrays across active plans for vectorized 2-level AMG V-cycles
    z0_cat = []
    w_cat = []
    k_cat = []
    cid_cat = []
    lb_cat = []
    ub_cat = []
    offsets = [0]
    for c_idx, pk in enumerate(active_plans):
        p0 = int(plan_offs[pk])
        p1 = int(plan_offs[pk + 1])
        z_a = zs[pk]
        sl, sc_k = _get_s(pk)
        n_k = p1 - p0
        ub_k = ub_all[p0:p1]
        lb_k = lb_all[p0:p1]
        w_k = np.full(n_k, AMG_W_FREE, np.float64)
        if abuts[pk][0] or tunnels[pk] or (not math.isfinite(float(ub_k[0])) and not math.isfinite(float(lb_k[0]))):
            w_k[0] = AMG_W_PIN
            ub_k[0] = float(z_a[0])
            lb_k[0] = float(z_a[0])
        if abuts[pk][1] or tunnels[pk] or (not math.isfinite(float(ub_k[-1])) and not math.isfinite(float(lb_k[-1]))):
            w_k[-1] = AMG_W_PIN
            ub_k[-1] = float(z_a[-1])
            lb_k[-1] = float(z_a[-1])
        if pk in eik_pks_all and (abuts[pk][0] or abuts[pk][1]):
            L_pin = float(sc_k[-1]) if len(sc_k) else 0.0
            pin_col = np.zeros(n_k, dtype=bool)
            if abuts[pk][0]:
                pin_col |= sc_k <= 10.0
            if abuts[pk][1]:
                pin_col |= (L_pin - sc_k) <= 10.0
            if pin_col.any():
                w_k[pin_col] = AMG_W_PIN
                ub_k[pin_col] = z_a[pin_col]
                lb_k[pin_col] = z_a[pin_col]
        for pi in portal_pins.get(pk, ()):
            w_k[pi] = AMG_W_PIN
        k_k = AMG_STIFFNESS / np.maximum(sl, 1.0)
        z0_cat.append(z_a)
        w_cat.append(w_k)
        if c_idx > 0:
            k_cat.append(np.array([0.0], np.float64))
        k_cat.append(k_k)
        cid_cat.append(np.full(n_k, c_idx, np.int64))
        lb_cat.append(lb_k)
        ub_cat.append(ub_k)
        offsets.append(offsets[-1] + n_k)

    z0_solve = np.concatenate(z0_cat)
    w_solve = np.concatenate(w_cat)
    k_solve = np.concatenate(k_cat) if len(z0_solve) > 1 else np.zeros(0, np.float64)
    cid_solve = np.concatenate(cid_cat)
    lb_solve = np.concatenate(lb_cat)
    ub_solve = np.concatenate(ub_cat)

    z_sol, amg_info = amg_solve_1d_chains(
        z0_solve, w_solve, k_solve, cid_solve, lb_solve, ub_solve, vcycles=vcycles
    )
    stats.update(amg_info)
    import bsp_prism_gate
    if bsp_prism_gate.is_on():
        z_sol, bar_info = bsp_prism_gate.active_set_barrier_solve(
            z_sol, z0_solve, w_solve, k_solve, cid_solve, lb_solve, ub_solve,
        )
        stats["bsp_barrier_ms"] = bar_info["elapsed_ms"]

    # Write back relaxed profiles with grade-cap guard (+ optional Chebyshev spectral fairing)
    max_delta = 0.0
    n_viol_after = 0
    if clone_modified:
        import copy
    sc_on = spectral_cert.is_on()
    z_active_list: list[np.ndarray] = []
    lb_active_list: list[np.ndarray] = []
    ub_active_list: list[np.ndarray] = []
    for c_idx, pk in enumerate(active_plans):
        a0, a1 = offsets[c_idx], offsets[c_idx + 1]
        p0, p1 = int(plan_offs[pk]), int(plan_offs[pk + 1])
        ub_k = ub_all[p0:p1]
        lb_k = lb_all[p0:p1]
        z_new = _enforce_chain_grade_cap(
            z_sol[a0:a1],
            _get_s(pk)[1],
            lb_k,
            ub_k,
            max_grade=max_grade,
        )
        z_active_list.append(z_new)
        lb_active_list.append(lb_k)
        ub_active_list.append(ub_k)
    if sc_on and active_plans:
        z_active_list, sc_st = spectral_cert.spectral_fair_active_plans(
            active_plans, xys, z_active_list, lb_active_list, ub_active_list,
            _get_s, max_grade=max_grade,
        )
        stats.update(sc_st)
    cloned_orig: set[int] = set()
    sc_faired_orig: set[int] = set()
    has_grade_viol = False
    for c_idx, pk in enumerate(active_plans):
        z_new = z_active_list[c_idx]
        lb_k = lb_active_list[c_idx]
        ub_k = ub_active_list[c_idx]
        delta = float(np.abs(z_new - zs[pk]).max())
        if delta > max_delta:
            max_delta = delta
        viol_a = (z_new > ub_k + 1e-3) | (z_new < lb_k - 1e-3)
        n_viol_after += int(viol_a.sum())
        if sc_on and not has_grade_viol and len(z_new) >= 3:
            sl_g = _get_s(pk)[0]
            if float((np.abs(z_new[1:] - z_new[:-1]) / np.maximum(sl_g, 0.25)).max()) > float(max_grade) + 1e-3:
                has_grade_viol = True
        orig_i = valid_idx[pk]
        if sc_on:
            sc_faired_orig.add(orig_i)
        fid_o, pl = plans[orig_i]
        if clone_modified and delta > 1e-9:
            pl = copy.copy(pl)
            pl.z = z_new
            plans[orig_i] = (fid_o, pl)
            cloned_orig.add(orig_i)
        else:
            pl.z = z_new

    dc_updated_orig: set[int] = set()
    if sc_on and abut_uppers and (
        n_viol_after > 0
        or has_grade_viol
        or (len(abut_uppers) >= 2 and any(u in active_plans for u in abut_uppers))
    ):
        dc_n, dc_dz = _resolve_coupled_difference_constraints(
            plans, valid_idx, active_plans, z_active_list, lb_active_list, ub_active_list,
            xys, zs, hws, abuts, abut_uppers, p_boxes, z_minmax_all, _get_s,
            max_grade=max_grade, clone_modified=clone_modified, cloned_orig=cloned_orig,
            stats=stats, updated_orig=dc_updated_orig,
        )
        if dc_updated_orig:
            sc_faired_orig.update(dc_updated_orig)
        if dc_dz > max_delta:
            max_delta = dc_dz
        if dc_n > 0:
            n_viol_after = 0
            for c_idx in range(len(active_plans)):
                z_ck = z_active_list[c_idx]
                n_viol_after += int(((z_ck > ub_active_list[c_idx] + 1e-3) | (z_ck < lb_active_list[c_idx] - 1e-3)).sum())

    import clothoid_ease
    if clothoid_ease.is_on():
        ce_st = clothoid_ease.ease_cell_plans(
            plans,
            ub_flat=(ub_all, lb_all, plan_offs, valid_idx),
            clone_modified=clone_modified,
            skip_vert_indices=sc_faired_orig if sc_on else None,
            already_cloned=cloned_orig if cloned_orig else None,
        )
        stats["ce_vert_eased"] = ce_st["n_vert_eased"]
        stats["ce_bank_eased"] = ce_st["n_bank_eased"]

    ht_dz = _apply_hermite_twist_pass(
        plans, valid_idx, xys, hws, plan_offs, lb_all, ub_all, _get_s,
        clone_modified=clone_modified, cloned_orig=cloned_orig,
        max_grade=max_grade, stats=stats, check_bounds=(n_viol_after > 0),
        skip_orig=dc_updated_orig if dc_updated_orig else None,
    )
    if ht_dz > max_delta:
        max_delta = ht_dz

    stats["n_violated_after"] = float(n_viol_after)
    stats["max_delta_m"] = max_delta
    stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
    return stats


def _banded_edt_1d_voronoi(
    f_d2: np.ndarray,
    f_val: np.ndarray,
    dx: float,
    k_rad: int,
    axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact banded 1D squared-EDT with Voronoi nearest-value propagation.

    Computes ``min_{|dk| <= k_rad} (f_d2[..., i+dk] + (dk * dx)^2)`` along
    ``axis`` (0 or 1), propagating ``f_val`` from the minimizing source cell
    (breaking distance ties by taking the minimum ``f_val``, which is
    conservative for multi-clearance ceilings between parallel viaducts).
    """
    n_ax = f_d2.shape[axis]
    best_d2 = f_d2.copy()
    best_val = f_val.copy()
    dx2 = float(dx) * float(dx)
    dt_fn = f_d2.dtype.type
    k_lim = min(int(k_rad), max(n_ax - 1, 0))
    for dk in range(1, k_lim + 1):
        pen = dt_fn(float(dk * dk) * dx2)
        if axis == 1:
            # Shift right (source at x - dk)
            cand_d2 = f_d2[:, :-dk] + pen
            cand_v = f_val[:, :-dk]
            cur_d2 = best_d2[:, dk:]
            cur_v = best_val[:, dk:]
            better = (cand_d2 < cur_d2) | ((cand_d2 == cur_d2) & (cand_v < cur_v))
            if better.any():
                cur_d2[better] = cand_d2[better]
                cur_v[better] = cand_v[better]
            # Shift left (source at x + dk)
            cand_d2 = f_d2[:, dk:] + pen
            cand_v = f_val[:, dk:]
            cur_d2 = best_d2[:, :-dk]
            cur_v = best_val[:, :-dk]
            better = (cand_d2 < cur_d2) | ((cand_d2 == cur_d2) & (cand_v < cur_v))
            if better.any():
                cur_d2[better] = cand_d2[better]
                cur_v[better] = cand_v[better]
        else:
            # Shift down (source at y - dk)
            cand_d2 = f_d2[:-dk, :] + pen
            cand_v = f_val[:-dk, :]
            cur_d2 = best_d2[dk:, :]
            cur_v = best_val[dk:, :]
            better = (cand_d2 < cur_d2) | ((cand_d2 == cur_d2) & (cand_v < cur_v))
            if better.any():
                cur_d2[better] = cand_d2[better]
                cur_v[better] = cand_v[better]
            # Shift up (source at y + dk)
            cand_d2 = f_d2[dk:, :] + pen
            cand_v = f_val[dk:, :]
            cur_d2 = best_d2[:-dk, :]
            cur_v = best_val[:-dk, :]
            better = (cand_d2 < cur_d2) | ((cand_d2 == cur_d2) & (cand_v < cur_v))
            if better.any():
                cur_d2[better] = cand_d2[better]
                cur_v[better] = cand_v[better]
    return best_d2, best_val


def compute_esdf_2d(
    obs_mask: np.ndarray,
    ceil_grid: np.ndarray,
    dx: float = ESDF_GRID_DX_M,
    max_radius_m: float = ESDF_BATTER_M,
    interior_dist: bool = True,
    dtype=np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact banded 2D ESDF ``phi`` and Voronoi nearest ``ceil_near``.

    - ``phi <= 0`` inside ``obs_mask`` (negative Euclidean distance to exterior).
    - ``phi > 0`` outside ``obs_mask`` (positive Euclidean distance to obstacle,
      capped at ``max_radius_m + dx`` beyond the transition band).
    - ``ceil_near`` holds the nearest obstacle cell's clearance ceiling (and
      minimum ceiling on ties, naturally depressing narrow pockets trapped
      between parallel viaducts).
    """
    obs = np.asarray(obs_mask, dtype=bool)
    ceil_a = np.asarray(ceil_grid, dtype=dtype)
    ny, nx = obs.shape
    if ny == 0 or nx == 0 or not obs.any():
        return np.full((ny, nx), max_radius_m + dx, dtype), np.full((ny, nx), np.inf, dtype)

    k_rad = max(1, int(math.ceil(float(max_radius_m) / max(float(dx), 1e-6))))
    big = dtype((float(max_radius_m) + 2.0 * float(dx)) ** 2)

    # Exterior EDT + Voronoi ceiling propagation
    d2_out = np.where(obs, dtype(0.0), big)
    v_out = np.where(obs, ceil_a, dtype(np.inf))
    d2_out, v_out = _banded_edt_1d_voronoi(d2_out, v_out, dx, k_rad, axis=1)
    d2_out, v_out = _banded_edt_1d_voronoi(d2_out, v_out, dx, k_rad, axis=0)
    dist_out = np.sqrt(np.minimum(d2_out, big))

    # Interior EDT (distance to nearest exterior cell) for negative signed distance
    if not interior_dist:
        phi = np.where(obs, dtype(-float(dx)), dist_out)
        return phi, v_out
    if obs.all():
        dist_in = np.full((ny, nx), float(max_radius_m), dtype)
    else:
        k_in = min(k_rad, 6)
        d2_in = np.where(~obs, dtype(0.0), big)
        dummy = np.zeros((ny, nx), dtype)
        d2_in, _ = _banded_edt_1d_voronoi(d2_in, dummy, dx, k_in, axis=1)
        d2_in, _ = _banded_edt_1d_voronoi(d2_in, dummy, dx, k_in, axis=0)
        dist_in = np.sqrt(np.minimum(d2_in, big))

    phi = np.where(obs, -dist_in, dist_out)
    return phi, v_out


def _bilinear_sample_2d_pair(
    grid_a: np.ndarray,
    grid_b: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
    qx: np.ndarray,
    qy: np.ndarray,
    fill_a: float = np.inf,
    fill_b: float = np.inf,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized bilinear interpolation of two aligned 2D grids in one pass."""
    ny, nx = grid_a.shape
    fx = (qx - x0) / dx - 0.5
    fy = (qy - y0) / dx - 0.5
    ix = np.floor(fx).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    wx = fx - ix
    wy = fy - iy
    valid = (ix >= 0) & (ix < nx - 1) & (iy >= 0) & (iy < ny - 1)
    out_a = np.full(len(qx), fill_a, np.float64)
    out_b = np.full(len(qx), fill_b, np.float64)
    if not valid.any():
        return out_a, out_b
    vi = np.flatnonzero(valid)
    ixv, iyv = ix[vi], iy[vi]
    wxv, wyv = wx[vi], wy[vi]
    omx, omy = 1.0 - wxv, 1.0 - wyv
    w00 = omy * omx
    w10 = omy * wxv
    w01 = wyv * omx
    w11 = wyv * wxv
    out_a[vi] = (
        w00 * grid_a[iyv, ixv]
        + w10 * grid_a[iyv, ixv + 1]
        + w01 * grid_a[iyv + 1, ixv]
        + w11 * grid_a[iyv + 1, ixv + 1]
    )
    b00 = grid_b[iyv, ixv]
    b10 = grid_b[iyv, ixv + 1]
    b01 = grid_b[iyv + 1, ixv]
    b11 = grid_b[iyv + 1, ixv + 1]
    all_fin = np.isfinite(b00) & np.isfinite(b10) & np.isfinite(b01) & np.isfinite(b11)
    res_b = np.full(len(vi), fill_b, np.float64)
    if all_fin.any():
        res_b[all_fin] = (
            w00[all_fin] * b00[all_fin]
            + w10[all_fin] * b10[all_fin]
            + w01[all_fin] * b01[all_fin]
            + w11[all_fin] * b11[all_fin]
        )
    part = ~all_fin
    if part.any():
        res_b[part] = np.minimum(np.minimum(b00[part], b10[part]), np.minimum(b01[part], b11[part]))
    out_b[vi] = res_b
    return out_a, out_b


def carve_heightfield_esdf(
    e: np.ndarray,
    n: np.ndarray,
    out: np.ndarray,
    base: np.ndarray,
    deck_obstacles: list[tuple[np.ndarray, np.ndarray, float, tuple[bool, bool]]] | None = None,
    portal_pockets: list[tuple[np.ndarray, np.ndarray, float, float]] | None = None,
    *,
    protect_mask: np.ndarray | None = None,
    keep_mask: np.ndarray | None = None,
    dx: float = ESDF_GRID_DX_M,
    batter_m: float = ESDF_BATTER_M,
    batter_slope: float = ESDF_BATTER_SLOPE,
    batter_quad: float = ESDF_BATTER_QUAD,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply smooth ESDF-guided heightfield carving around viaducts and portals.

    Args:
        e, n: 1D query coordinates (N,) in local ENU metres.
        out: 1D current graded terrain heights (N,) -- modified copy returned.
        base: 1D raw ungraded DEM heights (N,).
        deck_obstacles: list of ``(xy (m, 2), z_soffit (m,), hw_slab, (j0, j1))``
            where ``z_soffit`` is the target clearance ceiling under each deck.
        portal_pockets: optional list of ``(xy (m, 2), z_ceil (m,), hw, margin)``
            for open tunnel portal throats needing smooth pocket carving.
        protect_mask: boolean (N,) mask of protected built surface carriageways
            that must not be carved in the outer batter halo (``phi > 0``).
        keep_mask: boolean (N,) mask of tunnel cover terrain over closed bores.

    Returns:
        ``(carved_out, stats)`` where ``carved_out <= out`` everywhere (never
        raises terrain).
    """
    t0 = time.perf_counter()
    stats = {
        "elapsed_ms": 0.0,
        "grid_nx": 0.0,
        "grid_ny": 0.0,
        "n_carved": 0.0,
        "max_carve_m": 0.0,
    }
    e = np.asarray(e, np.float64)
    n = np.asarray(n, np.float64)
    out_a = np.asarray(out, np.float64)
    if len(e) == 0 or (not deck_obstacles and not portal_pockets):
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return out_a, stats

    emin, emax = float(e.min()), float(e.max())
    nmin, nmax = float(n.min()), float(n.max())
    pad = float(batter_m) + 2.0 * float(dx)

    # Filter obstacles overlapping query bbox
    active_decks = []
    ox0, oy0, ox1, oy1 = np.inf, np.inf, -np.inf, -np.inf
    if deck_obstacles:
        for dxy, z_sof, hw_s, (j0, j1) in deck_obstacles:
            dxy_a = np.asarray(dxy, np.float64)[:, :2]
            z_a = np.asarray(z_sof, np.float64)
            if len(dxy_a) < 2 or len(z_a) != len(dxy_a):
                continue
            bx0 = float(dxy_a[:, 0].min()) - float(hw_s) - pad
            by0 = float(dxy_a[:, 1].min()) - float(hw_s) - pad
            bx1 = float(dxy_a[:, 0].max()) + float(hw_s) + pad
            by1 = float(dxy_a[:, 1].max()) + float(hw_s) + pad
            if bx1 < emin or bx0 > emax or by1 < nmin or by0 > nmax:
                continue
            active_decks.append((dxy_a, z_a, float(hw_s), bool(j0), bool(j1)))
            ox0 = min(ox0, max(bx0, emin - pad))
            oy0 = min(oy0, max(by0, nmin - pad))
            ox1 = max(ox1, min(bx1, emax + pad))
            oy1 = max(oy1, min(by1, nmax + pad))

    portal_lip_m = 2.0
    active_portals = []
    if portal_pockets:
        p_pad = portal_lip_m + 0.5
        for pxy, pz_c, phw, _pm in portal_pockets:
            pxy_a = np.asarray(pxy, np.float64)[:, :2]
            pz_a = np.asarray(pz_c, np.float64)
            if len(pxy_a) < 2 or len(pz_a) != len(pxy_a):
                continue
            bx0 = float(pxy_a[:, 0].min()) - float(phw) - p_pad
            by0 = float(pxy_a[:, 1].min()) - float(phw) - p_pad
            bx1 = float(pxy_a[:, 0].max()) + float(phw) + p_pad
            by1 = float(pxy_a[:, 1].max()) + float(phw) + p_pad
            if bx1 < emin or bx0 > emax or by1 < nmin or by0 > nmax:
                continue
            active_portals.append((pxy_a, pz_a, float(phw), bx0, by0, bx1, by1))

    if not active_decks and not active_portals:
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return out_a, stats

    res = None
    n_carved_tot = 0
    max_carve_tot = 0.0

    # 1. Exact analytical portal pocket carving (100% query-batch invariant, tight 2.0 m lip)
    if active_portals:
        p_env = np.full(len(e), np.inf, np.float64)
        p_hit = np.zeros(len(e), dtype=bool)
        for pxy_a, pz_a, phw, bx0, by0, bx1, by1 in active_portals:
            in_p = (e >= bx0) & (e <= bx1) & (n >= by0) & (n <= by1)
            if not in_p.any():
                continue
            ip = np.flatnonzero(in_p)
            dist_p, z_p, _sp = _nearest_on_polyline(e[ip], n[ip], pxy_a, pz_a)
            r_in = phw + 0.25
            d_out = np.maximum(dist_p - r_in, 0.0)
            ok_p = d_out < portal_lip_m
            if not ok_p.any():
                continue
            idx_p = ip[ok_p]
            dp = d_out[ok_p]
            z_lim = z_p[ok_p] + 0.65 * dp + (0.25 / portal_lip_m) * (dp * dp)
            p_env[idx_p] = np.minimum(p_env[idx_p], z_lim)
            p_hit[idx_p] = True
        if p_hit.any():
            if keep_mask is not None:
                p_hit &= ~keep_mask
            if protect_mask is not None:
                p_hit &= ~protect_mask
            need_p = p_hit & (out_a > p_env)
            if need_p.any():
                res = out_a.copy()
                deltas_p = res[need_p] - p_env[need_p]
                res[need_p] = p_env[need_p]
                n_carved_tot += int(np.sum(need_p))
                max_carve_tot = max(max_carve_tot, float(np.max(deltas_p)))

    if not active_decks:
        stats["n_carved"] = float(n_carved_tot)
        stats["max_carve_m"] = max_carve_tot
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return (res if res is not None else out_a), stats

    # 2. Analytical 3D half-space BSP prism ceiling fast path when BNE_BSP_PRISM=on:
    #    100% query-batch invariant, zero grid stair-stepping, and ~3x faster than 2D EDT.
    import bsp_prism_gate
    if bsp_prism_gate.is_on():
        bsp_decks = [(d, z, hw, (j0, j1)) for d, z, hw, j0, j1 in active_decks]
        bsp_env, bsp_hit, _bst = bsp_prism_gate.bsp_prism_heightfield_ceiling(
            e, n, bsp_decks,
            batter_m=batter_m, batter_slope=batter_slope, abut_guard_m=ESDF_SOFFIT_ABUT_M,
            apply_abut_shield=False,
        )
        if not bsp_hit.any():
            stats["n_carved"] = float(n_carved_tot)
            stats["max_carve_m"] = max_carve_tot
            stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
            return (res if res is not None else out_a), stats
        qb = np.flatnonzero(bsp_hit)
        env = bsp_env[qb]
        can_carve = np.ones(len(qb), dtype=bool)
        if keep_mask is not None:
            can_carve &= ~keep_mask[qb]
        if protect_mask is not None:
            can_carve &= ~protect_mask[qb]
        if any((not j0 or not j1) for _dxy, _za, _hw, j0, j1 in active_decks):
            abut_shield = bsp_prism_gate.open_abutment_shield_mask(
                e[qb], n[qb], active_decks, abut_guard_m=ESDF_SOFFIT_ABUT_M,
            )
            if abut_shield.any():
                can_carve &= ~abut_shield
        cur_z = res[qb] if res is not None else out_a[qb]
        need = can_carve & (cur_z > env)
        if not need.any():
            stats["n_carved"] = float(n_carved_tot)
            stats["max_carve_m"] = max_carve_tot
            stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
            return (res if res is not None else out_a), stats
        if res is None:
            res = out_a.copy()
        hit_idx = qb[need]
        carve_z = env[need]
        deltas = res[hit_idx] - carve_z
        res[hit_idx] = carve_z
        stats["n_carved"] = float(n_carved_tot + len(hit_idx))
        stats["max_carve_m"] = max(max_carve_tot, float(np.max(deltas)))
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return res, stats

    # 3. World-aligned local 2D ESDF grid fallback when BNE_BSP_PRISM=off
    span_x = max(ox1 - ox0, 2.0 * dx)
    span_y = max(oy1 - oy0, 2.0 * dx)
    raw_dx = max(float(dx), span_x / (ESDF_MAX_GRID_DIM - 4), span_y / (ESDF_MAX_GRID_DIM - 4))
    dx_f = max(float(dx), 0.5)
    eff_dx = dx_f * float(max(1, int(math.ceil(raw_dx / dx_f))))
    gx0 = math.floor((ox0 - eff_dx) / eff_dx) * eff_dx
    gy0 = math.floor((oy0 - eff_dx) / eff_dx) * eff_dx
    nx = max(4, min(ESDF_MAX_GRID_DIM, int(math.ceil((ox1 + eff_dx - gx0) / eff_dx)) + 1))
    ny = max(4, min(ESDF_MAX_GRID_DIM, int(math.ceil((oy1 + eff_dx - gy0) / eff_dx)) + 1))
    stats["grid_nx"] = float(nx)
    stats["grid_ny"] = float(ny)

    xs_g = gx0 + (np.arange(nx, dtype=np.float64) + 0.5) * eff_dx
    ys_g = gy0 + (np.arange(ny, dtype=np.float64) + 0.5) * eff_dx
    obs_mask = np.zeros((ny, nx), dtype=bool)
    ceil_grid = np.full((ny, nx), np.inf, np.float64)

    # Rasterize active bridge deck interiors onto the local 2D grid (per-segment 2D broadcast)
    for dxy_a, z_a, hw_s, j0, j1 in active_decks:
        sl, s_cum = _polyline_arclen(dxy_a)
        L_d = float(s_cum[-1])
        if L_d <= 1.0:
            continue
        r_in = hw_s + 0.25
        r_in2 = r_in * r_in
        r_rast = hw_s + 0.5 * eff_dx
        n_seg = len(dxy_a) - 1
        for si in range(n_seg):
            ax0, ay0 = float(dxy_a[si, 0]), float(dxy_a[si, 1])
            bx0, by0 = float(dxy_a[si + 1, 0]), float(dxy_a[si + 1, 1])
            six0 = max(0, int(math.floor((min(ax0, bx0) - r_rast - gx0) / eff_dx)))
            six1 = min(nx, int(math.ceil((max(ax0, bx0) + r_rast - gx0) / eff_dx)) + 1)
            siy0 = max(0, int(math.floor((min(ay0, by0) - r_rast - gy0) / eff_dx)))
            siy1 = min(ny, int(math.ceil((max(ay0, by0) + r_rast - gy0) / eff_dx)) + 1)
            if six1 <= six0 or siy1 <= siy0:
                continue
            dx_s, dy_s = bx0 - ax0, by0 - ay0
            l2 = max(dx_s * dx_s + dy_s * dy_s, 1e-12)
            vx = xs_g[six0:six1][None, :] - ax0
            vy = ys_g[siy0:siy1][:, None] - ay0
            t = (vx * dx_s + vy * dy_s) / l2
            np.clip(t, 0.0, 1.0, out=t)
            px = vx - t * dx_s
            py = vy - t * dy_s
            d2 = px * px + py * py
            inside = d2 <= r_in2
            if not j0 or not j1:
                s_q = float(s_cum[si]) + t * float(sl[si])
                if not j0:
                    inside &= s_q >= ESDF_SOFFIT_ABUT_M
                if not j1:
                    inside &= (L_d - s_q) >= ESDF_SOFFIT_ABUT_M
            if inside.any():
                z_seg = float(z_a[si]) + t * (float(z_a[si + 1]) - float(z_a[si]))
                sub_obs = obs_mask[siy0:siy1, six0:six1]
                sub_ceil = ceil_grid[siy0:siy1, six0:six1]
                sub_obs |= inside
                sub_ceil[inside] = np.minimum(sub_ceil[inside], z_seg[inside])

    if not obs_mask.any():
        stats["n_carved"] = float(n_carved_tot)
        stats["max_carve_m"] = max_carve_tot
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return (res if res is not None else out_a), stats

    phi_grid, ceil_near = compute_esdf_2d(
        obs_mask, ceil_grid, dx=eff_dx, max_radius_m=batter_m, interior_dist=False, dtype=np.float32,
    )

    # Query points inside grid bounds
    in_q = (e >= gx0) & (e <= gx0 + nx * eff_dx) & (n >= gy0) & (n <= gy0 + ny * eff_dx)
    if not in_q.any():
        stats["n_carved"] = float(n_carved_tot)
        stats["max_carve_m"] = max_carve_tot
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return (res if res is not None else out_a), stats

    qi = np.flatnonzero(in_q)
    phi_q, ceil_q = _bilinear_sample_2d_pair(
        phi_grid, ceil_near, gx0, gy0, eff_dx, e[qi], n[qi],
        fill_a=batter_m + eff_dx, fill_b=np.inf,
    )

    in_band = np.isfinite(ceil_q) & (phi_q < batter_m)
    if not in_band.any():
        stats["n_carved"] = float(n_carved_tot)
        stats["max_carve_m"] = max_carve_tot
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return (res if res is not None else out_a), stats

    qb = qi[in_band]
    phi_b = phi_q[in_band]
    ceil_b = ceil_q[in_band]

    # Smooth C1 ESDF batter envelope:
    #   phi <= 0: strict ceiling
    #   0 < phi < batter_m: ceil + slope * phi + 0.5 * quad * phi^2 / batter_m
    pos_phi = np.maximum(phi_b, 0.0)
    env = ceil_b + float(batter_slope) * pos_phi + (0.5 * float(batter_quad) / max(float(batter_m), 1.0)) * (pos_phi * pos_phi)
    import bsp_prism_gate
    if bsp_prism_gate.is_on() and deck_obstacles:
        bsp_env, bsp_hit, _bst = bsp_prism_gate.bsp_prism_heightfield_ceiling(
            e[qb], n[qb], deck_obstacles,
            batter_m=batter_m, batter_slope=batter_slope, abut_guard_m=ESDF_SOFFIT_ABUT_M,
            apply_abut_shield=False,
        )
        if bsp_hit.any():
            np.minimum(env, bsp_env, out=env)

    # Protect closed tunnel covers, built surface carriageways, and open bridge abutment seats everywhere
    can_carve = np.ones(len(qb), dtype=bool)
    if keep_mask is not None:
        can_carve &= ~keep_mask[qb]
    if protect_mask is not None:
        can_carve &= ~protect_mask[qb]
    if active_decks and any((not j0 or not j1) for _dxy, _za, _hw, j0, j1 in active_decks):
        abut_shield = bsp_prism_gate.open_abutment_shield_mask(
            e[qb], n[qb], active_decks, abut_guard_m=ESDF_SOFFIT_ABUT_M,
        )
        if abut_shield.any():
            can_carve &= ~abut_shield

    # Avoid carving ground that is already far below the obstacle (only lower terrain poking above env)
    cur_z = res[qb] if res is not None else out_a[qb]
    need = can_carve & (cur_z > env)
    if not need.any():
        stats["n_carved"] = float(n_carved_tot)
        stats["max_carve_m"] = max_carve_tot
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return (res if res is not None else out_a), stats

    if res is None:
        res = out_a.copy()
    hit_idx = qb[need]
    carve_z = env[need]
    deltas = res[hit_idx] - carve_z
    res[hit_idx] = carve_z
    stats["n_carved"] = float(n_carved_tot + len(hit_idx))
    stats["max_carve_m"] = max(max_carve_tot, float(np.max(deltas)))
    stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
    return res, stats


def build_deck_obstacles_from_cache(
    valid_decks: list,
    *,
    soffit_margin_m: float = ESDF_SOFFIT_MARGIN_M,
) -> list[tuple[np.ndarray, np.ndarray, float, tuple[bool, bool]]]:
    """Convert grading._get_deck_ceil_cache entries into ESDF deck obstacles."""
    import spectral_cert
    sc_on = spectral_cert.is_on()
    out = []
    for entry in valid_decks:
        (
            _x0, _y0, _x1, _y1, xy, _seg, _slen, s_br, L_br,
            hw_slab, z0, z1, j0, j1, dk_depth, cw_prof, sof_active, _surf_prof, z_rel,
        ) = entry[:19]
        if not sof_active or not z_rel or len(xy) < 2 or L_br <= 1.0:
            continue
        s_a = np.asarray(s_br, np.float64)
        if cw_prof is not None and isinstance(cw_prof, tuple) and len(cw_prof) == 2:
            z_deck = np.interp(s_a, cw_prof[0], cw_prof[1])
        elif cw_prof is not None and np.ndim(cw_prof) == 1 and len(cw_prof) == len(xy):
            z_deck = np.asarray(cw_prof, np.float64)
        else:
            u = np.clip(s_a / max(float(L_br), 1e-6), 0.0, 1.0)
            z_deck = float(z0) + (float(z1) - float(z0)) * u
        if sc_on and cw_prof is not None:
            z_deck = spectral_cert.bound_unprofiled_deck_arch(
                s_a, z_deck, float(z0), float(z1), float(L_br), bool(j0), bool(j1),
            )
        z_sof = z_deck - float(dk_depth) - float(soffit_margin_m)
        out.append((np.asarray(xy, np.float64)[:, :2], z_sof, float(hw_slab), (bool(j0), bool(j1))))
    return out
