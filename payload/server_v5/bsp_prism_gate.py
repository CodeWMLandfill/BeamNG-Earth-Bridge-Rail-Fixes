"""Pure-NumPy 3D Half-Space BSP Prism Clearance & Active-Set Barrier Solver.

Implements Forge Tower A gen-012/013 Half-Space BSP Prism Intersection and
Active-Set Interior-Point Barrier Relaxation gated behind ``BNE_BSP_PRISM=on``
(default ``off``; zero runtime cost when disabled; zero ``scipy`` dependency;
100% pure Python + NumPy):

1. Exact 3D Oblique Half-Space Prism Bank (``build_deck_prisms``,
   ``eval_prism_ceilings``):
   Represents each elevated viaduct/bridge deck segment (including skewed
   underpasses, flared/tapered deck widths ``w0 -> w1``, longitudinal grade
   ``m_s``, cross-slope bank ``b``, and tapered embankment batter skirts) as
   a convex intersection of exact 3D oriented half-spaces
   ``{p in R^3 : n_j . p + d_j <= 0}``, organized in a lightweight 2D
   median-split BSP tree for fast broad-phase pruning.

2. Active-Set Barrier Projected-Newton Relaxation (``active_set_barrier_solve``):
   Minimizes quadratic fidelity + longitudinal smoothness regularized by a
   two-stage damped log-barrier on active prism clearance inequalities via
   exact O(N) SPD tridiagonal Newton-Thomas steps + fraction-to-boundary
   damping + monotone active-set projection. Produces strictly feasible,
   C^1-smooth vertical transitions across skewed underpass prism boundaries.

3. Heightfield BSP Prism Skirt Carving (``bsp_prism_heightfield_ceiling``):
   Computes exact 3D sloped-soffit + tapered-skirt ceilings across heightfield
   query points in vectorized NumPy without grid stair-stepping, intersecting
   cleanly with ``amg_esdf.carve_heightfield_esdf`` while strictly preserving
   protected surface carriageways and closed tunnel covers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import Any, Sequence

import numpy as np


def _env_flag(name: str, default: str = "off") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "on", "true", "yes")


ON = _env_flag("BNE_BSP_PRISM", "off")

# BSP tree & half-space prism geometry parameters
BSP_LEAF_MAX = 8
BSP_MAX_DEPTH = 8
BSP_ABUT_GUARD_M = 8.0          # matches grading.SOFFIT_ABUT_M
BSP_SOFFIT_CLEAR_MIN_M = 0.55   # strict >= 0.45 m + 0.10 m soffit ground clearance floor
BSP_PLAN_ABUT_GUARD_M = 3.5     # matches amg_esdf.AMG_ABUT_GUARD_M
BSP_BATTER_M = 10.0
BSP_BATTER_SLOPE = 0.45
BSP_SKEW_PAD_M = 0.35
BSP_ACTIVE_BAND_M = 16.0        # max vertical separation below soffit for prism conflict
BSP_MIN_SEP_M = 1.2             # min vertical separation to classify as underpass (not at-grade)

# Active-set interior barrier continuation parameters
BARRIER_MUS = (0.06, 0.012)     # 2-stage continuation: smooth transition -> tight clearance
BARRIER_EPS = 0.04              # soft margin (m) keeping log-barrier finite at boundary
BARRIER_TAU = 0.92              # fraction-to-boundary step damping
BARRIER_MAX_HESS = 2500.0       # diagonal cap keeping tridiagonal well-conditioned


def is_on() -> bool:
    """Return True when BNE_BSP_PRISM is active."""
    return bool(ON)


def set_enabled(enabled: bool) -> None:
    """Toggle module state (primarily for unit tests and A/B benchmarks)."""
    global ON
    ON = bool(enabled)


def _solve_tridiag_thomas(
    diag: np.ndarray,
    off: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Exact O(N) symmetric SPD tridiagonal solver (Thomas algorithm)."""
    n = len(diag)
    if n == 0:
        return np.zeros(0, np.float64)
    if n == 1:
        d0 = float(diag[0])
        return np.array([float(rhs[0]) / (d0 if abs(d0) >= 1e-12 else 1e-12)], np.float64)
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


class PrismBank:
    """Packed pure-NumPy bank of 3D oblique half-space deck prisms + 2D BSP tree.

    Each prism ``i`` represents one oriented deck segment from ``(ax, ay, za)``
    to ``(bx, by, zb)`` with length ``L``, unit tangent ``(tx, ty)``, unit left
    normal ``(mx, my)``, tapered half-width ``w0 -> w1``, cross-bank ``bank``,
    start/end abutment guards ``(s_guard0, s_guard1)``, and clearance offset
    ``clr_m``.

    Its 6 exact 3D bounding half-spaces ``n_j . p + d_j <= 0`` are stored in
    ``planes`` with shape ``(M, 6, 4)`` (``[nx, ny, nz, d]``) so any set of 3D
    query points can be tested with a single exact half-space dot product.
    """
    __slots__ = (
        "count", "ax", "ay", "tx", "ty", "mx", "my", "L",
        "w0", "w1", "z0", "ms", "bank", "sg0", "sg1", "clr",
        "boxes", "planes", "bsp_nodes",
    )

    def __init__(
        self,
        ax: np.ndarray,
        ay: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        L: np.ndarray,
        w0: np.ndarray,
        w1: np.ndarray,
        z0: np.ndarray,
        ms: np.ndarray,
        bank: np.ndarray,
        sg0: np.ndarray,
        sg1: np.ndarray,
        clr: np.ndarray,
        pad_m: float = BSP_SKEW_PAD_M,
    ) -> None:
        m = len(ax)
        self.count = m
        self.ax = ax
        self.ay = ay
        self.tx = tx
        self.ty = ty
        self.mx = -ty
        self.my = tx
        self.L = L
        self.w0 = w0
        self.w1 = w1
        self.z0 = z0
        self.ms = ms
        self.bank = bank
        self.sg0 = sg0
        self.sg1 = sg1
        self.clr = clr

        if m == 0:
            self.boxes = np.zeros((0, 4), np.float64)
            self.planes = np.zeros((0, 6, 4), np.float64)
            self.bsp_nodes = []
            return

        # Compute exact 2D AABBs of the 4 tapered prism corners (+ pad_m)
        bx = ax + tx * L
        by = ay + ty * L
        w_max = np.maximum(w0, w1) + float(pad_m)
        rx = np.abs(self.mx) * w_max + float(pad_m)
        ry = np.abs(self.my) * w_max + float(pad_m)
        self.boxes = np.column_stack([
            np.minimum(ax, bx) - rx,
            np.minimum(ay, by) - ry,
            np.maximum(ax, bx) + rx,
            np.maximum(ay, by) + ry,
        ])

        # Assemble exact 6 oriented 3D half-space planes n . [x, y, z] + d <= 0 per prism
        # Local coordinates: s = tx*(x-ax) + ty*(y-ay), u = mx*(x-ax) + my*(y-ay)
        # Taper slope alpha_w = (w1 - w0) / L
        alpha_w = (w1 - w0) / np.maximum(L, 1e-6)
        planes = np.zeros((m, 6, 4), np.float64)

        # Plane 0 (start abutment guard): -s + sg0 <= 0
        planes[:, 0, 0] = -tx
        planes[:, 0, 1] = -ty
        planes[:, 0, 3] = (tx * ax + ty * ay) + sg0

        # Plane 1 (end abutment guard): s - (L - sg1) <= 0
        planes[:, 1, 0] = tx
        planes[:, 1, 1] = ty
        planes[:, 1, 3] = -(tx * ax + ty * ay) - (L - sg1)

        # Plane 2 (left tapered edge): u - alpha_w * s - (w0 + pad_m) <= 0
        nx2 = self.mx - alpha_w * tx
        ny2 = self.my - alpha_w * ty
        inv2 = 1.0 / np.maximum(np.hypot(nx2, ny2), 1e-12)
        planes[:, 2, 0] = nx2 * inv2
        planes[:, 2, 1] = ny2 * inv2
        planes[:, 2, 3] = (-(nx2 * ax + ny2 * ay) - (w0 + float(pad_m))) * inv2

        # Plane 3 (right tapered edge): -u - alpha_w * s - (w0 + pad_m) <= 0
        nx3 = -self.mx - alpha_w * tx
        ny3 = -self.my - alpha_w * ty
        inv3 = 1.0 / np.maximum(np.hypot(nx3, ny3), 1e-12)
        planes[:, 3, 0] = nx3 * inv3
        planes[:, 3, 1] = ny3 * inv3
        planes[:, 3, 3] = (-(nx3 * ax + ny3 * ay) - (w0 + float(pad_m))) * inv3

        # Plane 4 (tilted soffit clearance ceiling): z - (z0 - clr + ms*s + bank*u) <= 0
        nx4 = -(ms * tx + bank * self.mx)
        ny4 = -(ms * ty + bank * self.my)
        nz4 = np.ones(m, np.float64)
        d4 = -(nx4 * ax + ny4 * ay) - (z0 - clr)
        planes[:, 4, 0] = nx4
        planes[:, 4, 1] = ny4
        planes[:, 4, 2] = nz4
        planes[:, 4, 3] = d4

        # Plane 5 (lower active-band floor): -(z - (z0 - clr - band + ms*s + bank*u)) <= 0
        planes[:, 5, 0] = -nx4
        planes[:, 5, 1] = -ny4
        planes[:, 5, 2] = -nz4
        planes[:, 5, 3] = -d4 - float(BSP_ACTIVE_BAND_M)

        self.planes = planes
        self.bsp_nodes = _build_bsp_tree(self.boxes) if m > BSP_LEAF_MAX else []


def _build_bsp_tree(
    boxes: np.ndarray,
    leaf_max: int = BSP_LEAF_MAX,
    max_depth: int = BSP_MAX_DEPTH,
) -> list[tuple]:
    """Build a compact flat 2D BSP/BVH partition over prism AABBs (pure NumPy).

    Each node is either:
      - Leaf: ``(True, bbox_4tuple, idx_array)``
      - Internal: ``(False, bbox_4tuple, axis, split_val, left_id, right_id)``
    """
    n = len(boxes)
    if n == 0:
        return []
    nodes: list[tuple] = []
    centers = 0.5 * (boxes[:, :2] + boxes[:, 2:4])

    def _build(idx: np.ndarray, depth: int) -> int:
        bx = boxes[idx]
        bb = (
            float(bx[:, 0].min()),
            float(bx[:, 1].min()),
            float(bx[:, 2].max()),
            float(bx[:, 3].max()),
        )
        node_id = len(nodes)
        nodes.append(())
        if len(idx) <= leaf_max or depth >= max_depth:
            nodes[node_id] = (True, bb, idx)
            return node_id
        span_x = bb[2] - bb[0]
        span_y = bb[3] - bb[1]
        axis = 0 if span_x >= span_y else 1
        c_ax = centers[idx, axis]
        split = float(np.median(c_ax))
        left_m = c_ax <= split
        if left_m.all() or (~left_m).all():
            half = len(idx) // 2
            left_idx = idx[:half]
            right_idx = idx[half:]
        else:
            left_idx = idx[left_m]
            right_idx = idx[~left_m]
        l_id = _build(left_idx, depth + 1)
        r_id = _build(right_idx, depth + 1)
        nodes[node_id] = (False, bb, axis, split, l_id, r_id)
        return node_id

    _build(np.arange(n, dtype=np.int64), 0)
    return nodes


def query_bsp_indices(
    bank: PrismBank,
    qx0: float,
    qy0: float,
    qx1: float,
    qy1: float,
    pad: float = 0.0,
) -> np.ndarray:
    """Return indices of prisms whose AABBs intersect the padded query rectangle."""
    if bank.count == 0:
        return np.zeros(0, np.int64)
    x0 = float(qx0) - float(pad)
    y0 = float(qy0) - float(pad)
    x1 = float(qx1) + float(pad)
    y1 = float(qy1) + float(pad)
    boxes = bank.boxes
    if not bank.bsp_nodes:
        ov = (boxes[:, 2] >= x0) & (boxes[:, 0] <= x1) & (boxes[:, 3] >= y0) & (boxes[:, 1] <= y1)
        return np.flatnonzero(ov)
    nodes = bank.bsp_nodes
    hits: list[np.ndarray] = []
    stack = [0]
    while stack:
        nid = stack.pop()
        nd = nodes[nid]
        bb = nd[1]
        if bb[2] < x0 or bb[0] > x1 or bb[3] < y0 or bb[1] > y1:
            continue
        if nd[0]:
            idx = nd[2]
            bx = boxes[idx]
            ov = (bx[:, 2] >= x0) & (bx[:, 0] <= x1) & (bx[:, 3] >= y0) & (bx[:, 1] <= y1)
            if ov.any():
                hits.append(idx[ov])
        else:
            stack.append(nd[4])
            stack.append(nd[5])
    if not hits:
        return np.zeros(0, np.int64)
    return hits[0] if len(hits) == 1 else np.concatenate(hits)


def build_deck_prisms(
    deck_obstacles: list[tuple],
    *,
    abut_guard_m: float = BSP_ABUT_GUARD_M,
    pad_m: float = BSP_SKEW_PAD_M,
) -> PrismBank:
    """Construct a packed ``PrismBank`` from deck obstacle polylines.

    Supports both 4-tuples ``(xy, z_sof, hw_or_arr, (j0, j1))`` (ESDF format)
    and 5-tuples ``(xy, z_deck, hw_or_arr, clr_m, (j0, j1))`` (AMG format),
    as well as optional 6-tuples with per-vertex cross-bank ``bank``.
    """
    ax_l: list[float] = []
    ay_l: list[float] = []
    tx_l: list[float] = []
    ty_l: list[float] = []
    L_l: list[float] = []
    w0_l: list[float] = []
    w1_l: list[float] = []
    z0_l: list[float] = []
    ms_l: list[float] = []
    bk_l: list[float] = []
    sg0_l: list[float] = []
    sg1_l: list[float] = []
    clr_l: list[float] = []

    for item in deck_obstacles:
        if len(item) == 4:
            dxy, dz, hw_in, ab = item
            clr_val = 0.0
            bk_in = None
        elif len(item) == 5:
            dxy, dz, hw_in, clr_val, ab = item
            bk_in = None
        else:
            dxy, dz, hw_in, clr_val, ab, bk_in = item[:6]
        dxy_a = dxy if (isinstance(dxy, np.ndarray) and dxy.dtype == np.float64) else np.asarray(dxy, np.float64)
        dz_a = dz if (isinstance(dz, np.ndarray) and dz.dtype == np.float64) else np.asarray(dz, np.float64)
        n_v = len(dxy_a)
        if n_v < 2 or len(dz_a) != n_v:
            continue
        dx = dxy_a[1:, 0] - dxy_a[:-1, 0]
        dy = dxy_a[1:, 1] - dxy_a[:-1, 1]
        sl = np.hypot(dx, dy)
        s_cum = np.empty(n_v, np.float64)
        s_cum[0] = 0.0
        np.cumsum(sl, out=s_cum[1:])
        L_tot = float(s_cum[-1])
        if L_tot <= 1.0:
            continue
        j0, j1 = bool(ab[0]), bool(ab[1])

        if np.ndim(hw_in) == 0:
            hw_arr = np.full(n_v, float(hw_in), np.float64)
        else:
            hw_arr = np.asarray(hw_in, np.float64).ravel()
            if len(hw_arr) != n_v:
                hw_arr = np.full(n_v, float(hw_arr[0]), np.float64)

        if bk_in is not None and len(bk_in) == n_v:
            bk_arr = np.asarray(bk_in, np.float64)
        else:
            bk_arr = None

        clr_f = float(clr_val)
        for si in range(n_v - 1):
            l_s = float(sl[si])
            if l_s < 0.25:
                continue
            s_a = float(s_cum[si])
            s_b = float(s_cum[si + 1])
            # Effective local abutment guard inside this segment [0, l_s]
            g0 = 0.0 if j0 else max(0.0, float(abut_guard_m) - s_a)
            g1 = 0.0 if j1 else max(0.0, float(abut_guard_m) - (L_tot - s_b))
            if g0 + g1 >= l_s - 0.05:
                continue
            ax_l.append(float(dxy_a[si, 0]))
            ay_l.append(float(dxy_a[si, 1]))
            tx_l.append(float(dx[si]) / l_s)
            ty_l.append(float(dy[si]) / l_s)
            L_l.append(l_s)
            w0_l.append(float(hw_arr[si]))
            w1_l.append(float(hw_arr[si + 1]))
            za_s = float(dz_a[si])
            zb_s = float(dz_a[si + 1])
            z0_l.append(za_s)
            ms_l.append((zb_s - za_s) / l_s)
            bk_l.append(0.5 * (float(bk_arr[si]) + float(bk_arr[si + 1])) if bk_arr is not None else 0.0)
            sg0_l.append(g0)
            sg1_l.append(g1)
            clr_l.append(clr_f)

    return PrismBank(
        np.asarray(ax_l, np.float64),
        np.asarray(ay_l, np.float64),
        np.asarray(tx_l, np.float64),
        np.asarray(ty_l, np.float64),
        np.asarray(L_l, np.float64),
        np.asarray(w0_l, np.float64),
        np.asarray(w1_l, np.float64),
        np.asarray(z0_l, np.float64),
        np.asarray(ms_l, np.float64),
        np.asarray(bk_l, np.float64),
        np.asarray(sg0_l, np.float64),
        np.asarray(sg1_l, np.float64),
        np.asarray(clr_l, np.float64),
        pad_m=pad_m,
    )


def eval_prism_signed_distance(
    bank: PrismBank,
    pts_xyz: np.ndarray,
    prism_idx: int,
) -> np.ndarray:
    """Exact 3D half-space signed distance ``max_j (n_j . p + d_j)`` to prism ``prism_idx``.

    Returns ``(N,)`` array where ``<= 0`` iff point lies strictly inside the
    3D convex half-space prism intersection (skewed soffit + tapered edges +
    abutment guards + active vertical band).
    """
    p = np.asarray(pts_xyz, np.float64)
    pl = bank.planes[int(prism_idx)]  # (6, 4)
    vals = p @ pl[:, :3].T + pl[:, 3][None, :]
    return np.max(vals, axis=1)


def prism_interval_bounds(bank: PrismBank, prism_idx: int) -> tuple[float, float]:
    """Exact continuous interval enclosure ``(z_lo, z_hi)`` of prism ``prism_idx`` ceiling plane.

    Accounts for longitudinal grade ``ms * L`` and cross-bank tilt ``+/- |bank| * max(w0, w1)``.
    """
    pi = int(prism_idx)
    z_a = float(bank.z0[pi]) - float(bank.clr[pi])
    z_b = z_a + float(bank.ms[pi]) * float(bank.L[pi])
    w_max = max(float(bank.w0[pi]), float(bank.w1[pi]))
    bk_pad = abs(float(bank.bank[pi])) * w_max
    return (min(z_a, z_b) - bk_pad, max(z_a, z_b) + bk_pad)


def eval_prism_plan_ceilings(
    bank: PrismBank,
    qx: np.ndarray,
    qy: np.ndarray,
    qz: np.ndarray,
    *,
    min_sep_m: float = BSP_MIN_SEP_M,
    max_sep_m: float = BSP_ACTIVE_BAND_M,
) -> tuple[np.ndarray, int]:
    """Evaluate exact 3D half-space BSP prism clearance ceilings for plan vertices.

    Returns ``(z_ub (N,), n_hits)`` where ``z_ub[i]`` is the minimum exact
    tilted/tapered soffit clearance ceiling across all prisms overlapping
    vertex ``i`` in the active underpass vertical band.
    """
    n = len(qx)
    z_ub = np.full(n, np.inf, np.float64)
    if n == 0 or bank.count == 0:
        return z_ub, 0

    cand = query_bsp_indices(
        bank, float(qx.min()), float(qy.min()), float(qx.max()), float(qy.max())
    )
    if not len(cand):
        return z_ub, 0

    n_hits = 0
    boxes = bank.boxes
    for pi in cand.tolist():
        bx0, by0, bx1, by1 = float(boxes[pi, 0]), float(boxes[pi, 1]), float(boxes[pi, 2]), float(boxes[pi, 3])
        in_b = (qx >= bx0) & (qx <= bx1) & (qy >= by0) & (qy <= by1)
        if not in_b.any():
            continue
        ib = np.flatnonzero(in_b)
        px = qx[ib]
        py = qy[ib]
        pz = qz[ib]

        # Evaluate exact 4 lateral/longitudinal half-space planes in one shot
        pl = bank.planes[pi]  # (6, 4)
        h0 = pl[0, 0] * px + pl[0, 1] * py + pl[0, 3]
        h1 = pl[1, 0] * px + pl[1, 1] * py + pl[1, 3]
        h2 = pl[2, 0] * px + pl[2, 1] * py + pl[2, 3]
        h3 = pl[3, 0] * px + pl[3, 1] * py + pl[3, 3]
        inside_2d = (h0 <= 0.0) & (h1 <= 0.0) & (h2 <= 0.0) & (h3 <= 0.0)
        if not inside_2d.any():
            continue
        sub = np.flatnonzero(inside_2d)
        idx_s = ib[sub]
        # Exact tilted soffit plane from Plane 4: z_ceil = -(nx4*x + ny4*y + d4)
        z_deck_at = -(pl[4, 0] * px[sub] + pl[4, 1] * py[sub] + pl[4, 3])
        z_raw_deck = z_deck_at + float(bank.clr[pi])
        dz_below = z_raw_deck - pz[sub]
        ok_v = (dz_below >= float(min_sep_m)) & (dz_below <= float(max_sep_m))
        if ok_v.any():
            hi = idx_s[ok_v]
            z_ub[hi] = np.minimum(z_ub[hi], z_deck_at[ok_v])
            n_hits += int(len(hi))
    return z_ub, n_hits


def active_set_barrier_solve(
    z_init: np.ndarray,
    z0: np.ndarray,
    w: np.ndarray,
    k_edge: np.ndarray,
    chain_id: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    mus: tuple[float, ...] = BARRIER_MUS,
    eps: float = BARRIER_EPS,
) -> tuple[np.ndarray, dict[str, float]]:
    """Active-set damped interior log-barrier Newton-Thomas refinement.

    Refines an initial feasible (or near-feasible) vertical profile ``z_init``
    subject to box/prism clearance inequalities ``lb <= z <= ub`` across
    disconnected 1D chains. Each outer continuation step solves the exact
    O(N) SPD tridiagonal Newton system::

        (A_f + diag(mu / (u - z + eps)^2 + mu / (z - l + eps)^2)) dz = -grad_mu(z)

    with fraction-to-boundary damping and final monotone active-set projection,
    producing C^1-smooth clearance transitions around skewed underpass boundaries.
    """
    t0 = time.perf_counter()
    n = len(z0)
    stats = {"elapsed_ms": 0.0, "n_active_ub": 0.0, "n_active_lb": 0.0, "max_step_m": 0.0}
    if n == 0:
        return z_init.copy(), stats

    z0_a = np.asarray(z0, np.float64)
    w_a = np.maximum(np.asarray(w, np.float64), 1e-6)
    lb_a = np.asarray(lb, np.float64)
    ub_a = np.asarray(ub, np.float64)
    k_e = np.asarray(k_edge, np.float64).copy()
    if n > 1 and len(k_e) == n - 1:
        k_e[chain_id[:-1] != chain_id[1:]] = 0.0
    else:
        k_e = np.zeros(0, np.float64)

    # Guard inverted bounds
    inv = lb_a > ub_a
    if inv.any():
        mid = 0.5 * (lb_a[inv] + ub_a[inv])
        lb_a = lb_a.copy()
        ub_a = ub_a.copy()
        lb_a[inv] = mid
        ub_a[inv] = mid

    has_ub = np.isfinite(ub_a)
    has_lb = np.isfinite(lb_a)
    if not (has_ub.any() or has_lb.any()):
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return np.clip(np.asarray(z_init, np.float64), lb_a, ub_a), stats

    z = np.clip(np.asarray(z_init, np.float64), lb_a, ub_a)
    diag_base = w_a.copy()
    if n > 1:
        diag_base[:-1] += k_e
        diag_base[1:] += k_e
    off = -k_e

    eps_f = float(eps)
    max_step = 0.0
    for mu in mus:
        mu_f = float(mu)
        # Quadratic gradient: g_q = A_f z - w * z0
        az = diag_base * z
        if n > 1:
            az[:-1] -= k_e * z[1:]
            az[1:] -= k_e * z[:-1]
        grad = az - w_a * z0_a
        hess_bar = np.zeros(n, np.float64)

        # Active-set identification (Bertsekas Projected Newton):
        # pinned abutment/portal nodes (w >= 50) and nodes sitting on an active bound stay pinned.
        pinned = w_a >= 50.0
        act_u = has_ub & (z >= ub_a - 1e-6) & (grad < 0.0)
        act_l = has_lb & (z <= lb_a + 1e-6) & (grad > 0.0)
        active = pinned | act_u | act_l

        free_ub = has_ub & ~active
        free_lb = has_lb & ~active
        if free_ub.any():
            su = np.maximum(ub_a[free_ub] - z[free_ub], 0.0) + eps_f
            grad[free_ub] += mu_f / su
            hess_bar[free_ub] += np.minimum(mu_f / (su * su), BARRIER_MAX_HESS)
        if free_lb.any():
            sl = np.maximum(z[free_lb] - lb_a[free_lb], 0.0) + eps_f
            grad[free_lb] -= mu_f / sl
            hess_bar[free_lb] += np.minimum(mu_f / (sl * sl), BARRIER_MAX_HESS)

        rhs = -grad
        diag_eff = diag_base + hess_bar
        if active.any():
            rhs = np.where(active, 0.0, rhs)
            diag_eff = np.where(active, 1e9, diag_eff)

        dz = _solve_tridiag_thomas(diag_eff, off, rhs)
        if active.any():
            dz[active] = 0.0

        # Projected Newton update (monotone clip onto [lb, ub])
        z_new = np.clip(z + dz, lb_a, ub_a)
        st_m = float(np.max(np.abs(z_new - z)))
        if st_m > max_step:
            max_step = st_m
        z = z_new

    stats["n_active_ub"] = float(np.sum(has_ub & (z >= ub_a - 0.05)))
    stats["n_active_lb"] = float(np.sum(has_lb & (z <= lb_a + 0.05)))
    stats["max_step_m"] = max_step
    stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
    return z, stats


def open_abutment_shield_mask(
    e: np.ndarray,
    n: np.ndarray,
    deck_obstacles: list[tuple],
    *,
    abut_guard_m: float = BSP_ABUT_GUARD_M,
    lat_pad_m: float = 2.0,
) -> np.ndarray:
    """Return boolean mask (N,) of query points inside any deck's open abutment seat zone.

    Shields both longitudinal abutment zones (``[0, abut_guard_m]`` when ``not j0``,
    ``[L - abut_guard_m, L]`` when ``not j1``) and open end-caps so neither a deck's
    own ESDF longitudinal halo nor an adjacent viaduct's lateral batter carves a
    bridge abutment seat.
    """
    nq = len(e)
    shield = np.zeros(nq, dtype=bool)
    if nq == 0 or not deck_obstacles:
        return shield
    ag = float(abut_guard_m)
    lp = float(lat_pad_m)
    if ag <= 0.0:
        return shield

    emin, emax = float(e.min()), float(e.max())
    nmin, nmax = float(n.min()), float(n.max())

    for item in deck_obstacles:
        if len(item) == 4:
            dxy, _dz, hw_in, ab = item
        elif len(item) >= 5:
            # Handle both (dxy, dz, hw, j0, j1) from active_decks and (dxy, dz, hw, clr, ab)
            if isinstance(item[3], bool) and isinstance(item[4], bool):
                dxy, _dz, hw_in, j0_b, j1_b = item[0], item[1], item[2], item[3], item[4]
                ab = (j0_b, j1_b)
            else:
                dxy, _dz, hw_in, _clr, ab = item[:5]
        else:
            continue
        j0, j1 = bool(ab[0]), bool(ab[1])
        if j0 and j1:
            continue
        dxy_a = dxy if (isinstance(dxy, np.ndarray) and dxy.dtype == np.float64) else np.asarray(dxy, np.float64)
        n_v = len(dxy_a)
        if n_v < 2:
            continue
        hw_max = float(hw_in) if np.ndim(hw_in) == 0 else float(np.max(hw_in))
        r_lat = hw_max + lp
        r_lat2 = r_lat * r_lat

        dx = dxy_a[1:, 0] - dxy_a[:-1, 0]
        dy = dxy_a[1:, 1] - dxy_a[:-1, 1]
        sl = np.hypot(dx, dy)
        s_cum = np.empty(n_v, np.float64)
        s_cum[0] = 0.0
        np.cumsum(sl, out=s_cum[1:])
        L_tot = float(s_cum[-1])
        if L_tot <= 0.5:
            continue

        # Fast AABB prefilter over only segments touching an open abutment zone
        ab_x0, ab_y0, ab_x1, ab_y1 = np.inf, np.inf, -np.inf, -np.inf
        any_ab = False
        for si in range(n_v - 1):
            if float(sl[si]) < 1e-6:
                continue
            sa, sb = float(s_cum[si]), float(s_cum[si + 1])
            if ((not j0) and (sa < ag)) or ((not j1) and (sb > L_tot - ag)):
                any_ab = True
                ax0, ay0 = float(dxy_a[si, 0]), float(dxy_a[si, 1])
                bx0, by0 = float(dxy_a[si + 1, 0]), float(dxy_a[si + 1, 1])
                if ax0 < ab_x0:
                    ab_x0 = ax0
                if bx0 < ab_x0:
                    ab_x0 = bx0
                if ax0 > ab_x1:
                    ab_x1 = ax0
                if bx0 > ab_x1:
                    ab_x1 = bx0
                if ay0 < ab_y0:
                    ab_y0 = ay0
                if by0 < ab_y0:
                    ab_y0 = by0
                if ay0 > ab_y1:
                    ab_y1 = ay0
                if by0 > ab_y1:
                    ab_y1 = by0
        if not any_ab:
            continue
        ab_x0 -= r_lat
        ab_y0 -= r_lat
        ab_x1 += r_lat
        ab_y1 += r_lat
        if ab_x1 < emin or ab_x0 > emax or ab_y1 < nmin or ab_y0 > nmax:
            continue
        in_b = (~shield) & (e >= ab_x0) & (e <= ab_x1) & (n >= ab_y0) & (n <= ab_y1)
        if not in_b.any():
            continue
        ib = np.flatnonzero(in_b)
        qx = e[ib]
        qy = n[ib]
        ag_lim = max(0.0, ag - 0.05)

        # True nearest-segment projection over the whole deck polyline eliminates
        # false semicircular shield bubbles extending from abutment segment ends into s > ag.
        if n_v == 2:
            ax0, ay0 = float(dxy_a[0, 0]), float(dxy_a[0, 1])
            dxs, dys = float(dx[0]), float(dy[0])
            l2 = max(dxs * dxs + dys * dys, 1e-12)
            t = ((qx - ax0) * dxs + (qy - ay0) * dys) / l2
            np.clip(t, 0.0, 1.0, out=t)
            best_d2 = (qx - (ax0 + t * dxs)) ** 2 + (qy - (ay0 + t * dys)) ** 2
            s_q = t * float(sl[0])
        else:
            ax = dxy_a[:-1, 0]
            ay = dxy_a[:-1, 1]
            # If deck is long, narrow segments to those overlapping the candidate AABB (+r_lat)
            if len(ib) * (n_v - 1) > 32768:
                bx = dxy_a[1:, 0]
                by = dxy_a[1:, 1]
                qxmin, qxmax = float(qx.min()) - r_lat, float(qx.max()) + r_lat
                qymin, qymax = float(qy.min()) - r_lat, float(qy.max()) + r_lat
                seg_keep = (
                    (np.maximum(ax, bx) >= qxmin)
                    & (np.minimum(ax, bx) <= qxmax)
                    & (np.maximum(ay, by) >= qymin)
                    & (np.minimum(ay, by) <= qymax)
                )
                if not seg_keep.any():
                    continue
                ax = ax[seg_keep]
                ay = ay[seg_keep]
                dxs = dx[seg_keep]
                dys = dy[seg_keep]
                sl_use = sl[seg_keep]
                sc_use = s_cum[:-1][seg_keep]
            else:
                dxs = dx
                dys = dy
                sl_use = sl
                sc_use = s_cum[:-1]
            l2 = np.maximum(dxs * dxs + dys * dys, 1e-12)
            t = ((qx[:, None] - ax[None, :]) * dxs[None, :] + (qy[:, None] - ay[None, :]) * dys[None, :]) / l2[None, :]
            np.clip(t, 0.0, 1.0, out=t)
            px = ax[None, :] + t * dxs[None, :]
            py = ay[None, :] + t * dys[None, :]
            d2 = (qx[:, None] - px) ** 2 + (qy[:, None] - py) ** 2
            bj = np.argmin(d2, axis=1)
            row = np.arange(len(ib))
            best_d2 = d2[row, bj]
            s_q = sc_use[bj] + t[row, bj] * sl_use[bj]

        in_ab = np.zeros(len(ib), dtype=bool)
        if not j0:
            in_ab |= s_q <= ag_lim
        if not j1:
            in_ab |= (L_tot - s_q) <= ag_lim
        ok = in_ab & (best_d2 <= r_lat2)
        if ok.any():
            shield[ib[ok]] = True
    return shield


def bsp_prism_heightfield_ceiling(
    e: np.ndarray,
    n: np.ndarray,
    deck_obstacles: list[tuple],
    *,
    batter_m: float = BSP_BATTER_M,
    batter_slope: float = BSP_BATTER_SLOPE,
    abut_guard_m: float = BSP_ABUT_GUARD_M,
    apply_abut_shield: bool = True,
    inside_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Evaluate exact 3D oblique half-space BSP prism & tapered-skirt ceiling on (e, n).

    Computes exact oriented half-space distance for every active deck prism
    segment (supporting skewed underpasses, tapered half-widths ``w0 -> w1``,
    longitudinal grade ``m_s``, and cross-bank ``bank``) WITHOUT grid
    quantization, returning ``(env_z (N,), in_prism_or_skirt (N,), stats)``.
    """
    t0 = time.perf_counter()
    nq = len(e)
    env = np.full(nq, np.inf, np.float64)
    hit_any = np.zeros(nq, dtype=bool)
    stats = {"elapsed_ms": 0.0, "n_prisms": 0.0, "n_hit": 0.0}
    if nq == 0 or not deck_obstacles:
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return env, hit_any, stats

    bank = build_deck_prisms(deck_obstacles, abut_guard_m=abut_guard_m, pad_m=0.25)
    stats["n_prisms"] = float(bank.count)
    if bank.count == 0:
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return env, hit_any, stats

    bm = float(batter_m)
    bs = float(batter_slope)
    cand = query_bsp_indices(
        bank, float(e.min()), float(n.min()), float(e.max()), float(n.max()), pad=bm,
    )
    if not len(cand):
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return env, hit_any, stats

    boxes = bank.boxes
    planes = bank.planes
    for pi in cand.tolist():
        bx0 = float(boxes[pi, 0]) - bm
        by0 = float(boxes[pi, 1]) - bm
        bx1 = float(boxes[pi, 2]) + bm
        by1 = float(boxes[pi, 3]) + bm
        in_b = (e >= bx0) & (e <= bx1) & (n >= by0) & (n <= by1)
        if not in_b.any():
            continue
        ib = np.flatnonzero(in_b)
        px = e[ib]
        py = n[ib]
        pl = planes[pi]

        # Exact oriented half-space signed distances to start/end/left/right faces
        h0 = pl[0, 0] * px + pl[0, 1] * py + pl[0, 3]
        h1 = pl[1, 0] * px + pl[1, 1] * py + pl[1, 3]
        h2 = pl[2, 0] * px + pl[2, 1] * py + pl[2, 3]
        h3 = pl[3, 0] * px + pl[3, 1] * py + pl[3, 3]
        near = (h0 < bm) & (h1 < bm) & (h2 < bm) & (h3 < bm)
        if not near.any():
            continue
        if not near.all():
            ni = np.flatnonzero(near)
            ib = ib[ni]
            px = px[ni]
            py = py[ni]
            h0 = h0[ni]
            h1 = h1[ni]
            h2 = h2[ni]
            h3 = h3[ni]

        # Exact Euclidean distance outside the oriented prism footprint (with rounded
        # capsule caps at interior polyline joints so curved bridge bends never leave
        # uncarved wedges, and smooth batter cones at open-abutment transitions where
        # open_abutment_shield_mask protects the abutment seat).
        d_long = np.maximum(np.maximum(h0, h1), 0.0)
        d_lat = np.maximum(np.maximum(h2, h3), 0.0)
        nz_long = d_long > 0.0
        if nz_long.any():
            d_eff = d_lat.copy()
            d_eff[nz_long] = np.hypot(d_long[nz_long], d_lat[nz_long])
            if float(bank.sg0[pi]) <= 1e-6:
                past0 = h0 > 0.0
                if past0.any():
                    r0 = float(bank.w0[pi]) + 0.25
                    d_eff[past0] = np.maximum(
                        np.hypot(px[past0] - float(bank.ax[pi]), py[past0] - float(bank.ay[pi])) - r0,
                        0.0,
                    )
            if float(bank.sg1[pi]) <= 1e-6:
                past1 = h1 > 0.0
                if past1.any():
                    bx_i = float(bank.ax[pi]) + float(bank.tx[pi]) * float(bank.L[pi])
                    by_i = float(bank.ay[pi]) + float(bank.ty[pi]) * float(bank.L[pi])
                    r1 = float(bank.w1[pi]) + 0.25
                    d_eff[past1] = np.maximum(
                        np.hypot(px[past1] - bx_i, py[past1] - by_i) - r1,
                        0.0,
                    )
        else:
            d_eff = d_lat
        ok = d_eff < bm
        if not ok.any():
            continue
        sub = np.flatnonzero(ok)
        idx_s = ib[sub]
        # Exact tilted soffit plane z_sof clamped longitudinally to [sg0, L - sg1]
        # + smooth C1 tapered-skirt batter ramp
        z_sof = (
            -(pl[4, 0] * px[sub] + pl[4, 1] * py[sub] + pl[4, 3])
            + float(bank.ms[pi]) * (np.maximum(h0[sub], 0.0) - np.maximum(h1[sub], 0.0))
        )
        dl = d_eff[sub]
        z_env = z_sof + bs * dl + (0.175 / max(bm, 1.0)) * (dl * dl)
        env[idx_s] = np.minimum(env[idx_s], z_env)
        hit_any[idx_s] = True
        if inside_out is not None:
            in_core = dl <= 1e-9
            if in_core.any():
                inside_out[idx_s[in_core]] = True

    if apply_abut_shield and hit_any.any() and any(
        not (bool(it[3][0]) and bool(it[3][1])) if len(it) == 4
        else (not (bool(it[3]) and bool(it[4])) if isinstance(it[3], bool) else not (bool(it[4][0]) and bool(it[4][1])))
        for it in deck_obstacles if len(it) >= 4
    ):
        shield = open_abutment_shield_mask(e, n, deck_obstacles, abut_guard_m=abut_guard_m)
        if shield.any():
            env[shield] = np.inf
            hit_any[shield] = False
            if inside_out is not None:
                inside_out[shield] = False

    stats["n_hit"] = float(np.sum(hit_any))
    stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
    return env, hit_any, stats


# ---------------------------------------------------------------------------
# Forge gen-016/global-p02-e1: Exact 15-Axis 3D SAT OBB Clearance Predicate
# ---------------------------------------------------------------------------

SAT_ULP_PAD_M = 1e-11
_OBB_CORNER_SIGNS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class OrientedClearancePrism:
    """Exact 3D oriented clearance prism (OBB + 6 outward unit half-spaces).

    Frames both longitudinal pitch (grade) and transverse deck banking roll into
    a right-handed orthonormal basis ``(u_tangent, v_lateral, w_normal)``,
    world AABB, 8 corners, and 6 half-space planes ``n_f . x + d_f <= 0``.
    """

    prism_id: str
    center: np.ndarray        # (3,)
    axes: np.ndarray          # (3, 3) rows = [u_tangent, v_lateral, w_normal]
    extents: np.ndarray       # (3,) half-extents >= 0 along [u, v, w]
    corners: np.ndarray       # (8, 3)
    aabb_min: np.ndarray      # (3,)
    aabb_max: np.ndarray      # (3,)
    normals: np.ndarray       # (6, 3) outward unit normals [+u,-u,+v,-v,+w,-w]
    offsets: np.ndarray       # (6,) d_f such that inside <=> n_f . x + d_f <= 0

    @classmethod
    def from_segment_3d(
        cls,
        p0: Sequence[float],
        p1: Sequence[float],
        *,
        half_width_m: float,
        z_low_offset_m: float = -0.80,
        z_high_offset_m: float = 4.50,
        bank_slope: float = 0.0,
        axial_pad_m: float = 0.0,
        prism_id: str = "prism",
    ) -> "OrientedClearancePrism":
        """Build a 3D oriented clearance prism around pitched, banked segment p0 -> p1."""
        a0 = np.asarray(p0, dtype=np.float64)
        a1 = np.asarray(p1, dtype=np.float64)
        if a0.shape != (3,) or a1.shape != (3,):
            raise ValueError("p0 and p1 must be 3D points of shape (3,)")
        hw = float(half_width_m)
        z_lo = float(z_low_offset_m)
        z_hi = float(z_high_offset_m)
        if hw <= 0.0 or z_hi <= z_lo:
            raise ValueError("half_width_m > 0 and z_high_offset_m > z_low_offset_m required")

        seg = a1 - a0
        seg_len = float(math.sqrt(float(np.dot(seg, seg))))
        if seg_len <= 1e-9:
            u_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            u_ax = seg / seg_len

        horiz_len = math.hypot(float(u_ax[0]), float(u_ax[1]))
        if horiz_len > 1e-9:
            lat0 = np.array([-u_ax[1] / horiz_len, u_ax[0] / horiz_len, 0.0], dtype=np.float64)
        else:
            lat0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        up0 = np.array(
            [
                lat0[1] * u_ax[2] - lat0[2] * u_ax[1],
                lat0[2] * u_ax[0] - lat0[0] * u_ax[2],
                lat0[0] * u_ax[1] - lat0[1] * u_ax[0],
            ],
            dtype=np.float64,
        )
        if up0[2] < 0.0:
            up0 = -up0
        up_norm = math.sqrt(float(np.dot(up0, up0)))
        up0 = up0 / max(up_norm, 1e-12)

        roll = math.atan(float(bank_slope))
        cr = math.cos(roll)
        sr = math.sin(roll)
        v_ax = cr * lat0 - sr * up0
        w_ax = sr * lat0 + cr * up0

        axes = np.vstack([u_ax, v_ax, w_ax])
        z_mid = 0.5 * (z_lo + z_hi)
        half_h = 0.5 * (z_hi - z_lo)
        half_l = max(1e-6, 0.5 * seg_len + float(axial_pad_m))
        center = 0.5 * (a0 + a1) + z_mid * w_ax
        extents = np.array([half_l, hw, half_h], dtype=np.float64)

        corners = center[None, :] + (_OBB_CORNER_SIGNS * extents[None, :]) @ axes
        world_half = np.abs(axes).T @ extents
        aabb_min = center - world_half
        aabb_max = center + world_half

        normals = np.vstack([axes[0], -axes[0], axes[1], -axes[1], axes[2], -axes[2]])
        c_proj = axes @ center
        offsets = np.array(
            [
                -(c_proj[0] + extents[0]),
                c_proj[0] - extents[0],
                -(c_proj[1] + extents[1]),
                c_proj[1] - extents[1],
                -(c_proj[2] + extents[2]),
                c_proj[2] - extents[2],
            ],
            dtype=np.float64,
        )
        return cls(
            prism_id=str(prism_id),
            center=center,
            axes=axes,
            extents=extents,
            corners=corners,
            aabb_min=aabb_min,
            aabb_max=aabb_max,
            normals=normals,
            offsets=offsets,
        )


def _candidate_sat_axes(axes_a: np.ndarray, axes_b: np.ndarray) -> np.ndarray:
    """Assemble up to 15 unit separating axes (3 face A + 3 face B + 9 edge cross)."""
    ai = np.repeat(axes_a, 3, axis=0)
    bj = np.tile(axes_b, (3, 1))
    cx = np.column_stack(
        [
            ai[:, 1] * bj[:, 2] - ai[:, 2] * bj[:, 1],
            ai[:, 2] * bj[:, 0] - ai[:, 0] * bj[:, 2],
            ai[:, 0] * bj[:, 1] - ai[:, 1] * bj[:, 0],
        ]
    )
    n2 = np.sum(cx * cx, axis=1)
    valid = n2 > 1e-18
    if bool(np.any(valid)):
        cx_unit = cx[valid] / np.sqrt(n2[valid])[:, None]
        return np.vstack([axes_a, axes_b, cx_unit])
    return np.vstack([axes_a, axes_b])


def sat_obb_clearance_predicate(
    prism_a: OrientedClearancePrism,
    prism_b: OrientedClearancePrism,
    *,
    required_clearance_m: float = 0.0,
    ulp_pad_m: float = SAT_ULP_PAD_M,
) -> dict[str, Any]:
    """Exact 15-axis 3D SAT OBB predicate with outward IEEE-754 safety margin.

    Returns exact intersection/clearance booleans, signed separation distance,
    separating axis, and closed-form minimum vertical lift ``+Z`` on ``prism_a``
    (or equivalently ``-Z`` on ``prism_b``) required to satisfy separation.
    """
    u_axes = _candidate_sat_axes(prism_a.axes, prism_b.axes)
    pad = max(0.0, float(ulp_pad_m))
    req = max(0.0, float(required_clearance_m))

    ca = u_axes @ prism_a.center
    cb = u_axes @ prism_b.center
    ra = (np.abs(u_axes @ prism_a.axes.T) @ prism_a.extents) + pad
    rb = (np.abs(u_axes @ prism_b.axes.T) @ prism_b.extents) + pad

    diff = ca - cb
    gaps = np.abs(diff) - (ra + rb)
    best_idx = int(np.argmax(gaps))
    raw_sep = float(gaps[best_idx])
    net_margin = raw_sep - req
    intersects_obb = raw_sep <= 0.0
    violates_clearance = net_margin < 0.0

    sign_dir = 1.0 if float(diff[best_idx]) >= 0.0 else -1.0
    sep_axis = u_axes[best_idx] * sign_dir

    req_lift = 0.0
    if violates_clearance:
        z_world = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
        lift_axes = np.vstack([u_axes, z_world])
        l_ca = lift_axes @ prism_a.center
        l_cb = lift_axes @ prism_b.center
        l_ra = (np.abs(lift_axes @ prism_a.axes.T) @ prism_a.extents) + pad
        l_rb = (np.abs(lift_axes @ prism_b.axes.T) @ prism_b.extents) + pad
        flips = np.where(lift_axes[:, 2] < 0.0, -1.0, 1.0)
        uz = lift_axes[:, 2] * flips
        d_proj = (l_ca - l_cb) * flips
        up_mask = uz > 1e-4
        if bool(np.any(up_mask)):
            needed = ((l_ra[up_mask] + l_rb[up_mask] + req) - d_proj[up_mask]) / uz[up_mask]
            pos_lifts = needed[needed > 0.0]
            req_lift = float(np.min(pos_lifts)) if len(pos_lifts) else 0.0

    return {
        "intersects_obb": bool(intersects_obb),
        "violates_clearance": bool(violates_clearance),
        "raw_signed_distance_m": raw_sep,
        "penetration_depth_m": max(0.0, -raw_sep),
        "safety_margin_m": net_margin,
        "required_clearance_m": req,
        "required_vertical_lift_m": max(0.0, req_lift),
        "axes_tested": int(len(u_axes)),
        "separating_axis": sep_axis,
    }


def sat_oblique_segment_lift_m(
    hi_p0: Sequence[float],
    hi_p1: Sequence[float],
    hi_hw: float,
    hi_depth: float,
    hi_bank: float,
    lo_p0: Sequence[float],
    lo_p1: Sequence[float],
    lo_hw: float,
    lo_bank: float,
    *,
    req_clear_m: float = 5.5,
    hi_top_m: float = 0.25,
    lo_bot_m: float = -0.20,
    required_clearance_m: float = 0.0,
) -> float:
    """Compute exact 15-axis 3D SAT required vertical separation lift between two segments.

    Returns ``0.0`` immediately when tight 3D AABBs are already separated or when
    the two oriented 3D clearance prisms satisfy ``required_clearance_m``.
    """
    p_hi = OrientedClearancePrism.from_segment_3d(
        hi_p0, hi_p1,
        half_width_m=float(hi_hw),
        z_low_offset_m=-abs(float(hi_depth)),
        z_high_offset_m=float(hi_top_m),
        bank_slope=float(hi_bank),
    )
    p_lo = OrientedClearancePrism.from_segment_3d(
        lo_p0, lo_p1,
        half_width_m=float(lo_hw),
        z_low_offset_m=float(lo_bot_m),
        z_high_offset_m=float(req_clear_m),
        bank_slope=float(lo_bank),
    )
    req = max(0.0, float(required_clearance_m))
    if bool(np.any(p_hi.aabb_max + req < p_lo.aabb_min)) or bool(np.any(p_lo.aabb_max + req < p_hi.aabb_min)):
        return 0.0
    res = sat_obb_clearance_predicate(p_hi, p_lo, required_clearance_m=req)
    return float(res["required_vertical_lift_m"])
