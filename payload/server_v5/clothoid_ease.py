"""Pure-NumPy Fresnel-Euler clothoid and C^2 vertical/bank transition easing.

Implements Forge Tower A Winner #3 (curvature-bounded clothoid & C^2 vertical
spline easing), gated behind ``BNE_CLOTHOID_EASE=on`` (default ``off``; zero
runtime cost when disabled; zero ``scipy`` dependency; 100% pure Python/NumPy):

1. Lateral Fresnel-Euler Clothoid Easing (``ease_lateral_clothoid``,
   ``ease_road_layer``):
   Computes discrete signed curvature ``kappa(s)``, solves a minimum-energy
   piecewise-linear curvature profile ``kappa(s)`` bounded by ``max_kappa``
   and ``max_dkappa_ds`` via exact O(N) Thomas tridiagonal solve, and integrates
   the exact Fresnel-Euler clothoid ODE via vectorized 8-point Gauss-Legendre
   quadrature with bit-exact endpoint/connector pinning and bounded deviation.

2. Vertical C^2 Grade-Rate Easing (``ease_vertical_profile``):
   Eliminates sharp ramp grade kinks (``excessive_ramp_grade_kink`` /
   ``deck_segment_cliff``) by solving a curvature-bounded C^2 vertical transition
   spline in grade space (bounded ``|dz/ds|`` and ``|d^2 z / ds^2|``), clamped
   strictly within terrain/headroom clearance bounds ``[lb, ub]`` and preserving
   pinned abutment/portal vertices.

3. Bank / Cross-Slope Twist Easing (``ease_bank_twist``):
   Eliminates S-curve roll-angle twist kinks (``cdae_deck_twist_kink``) by
   solving a smooth C^2 roll transition bounded in ``deg/m`` and per-segment
   step degrees.
"""
from __future__ import annotations

import copy
import math
import os
import time

import numpy as np


def _env_flag(name: str, default: str = "off") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "on", "true", "yes")


ON = _env_flag("BNE_CLOTHOID_EASE", "off")

# 8-point Gauss-Legendre quadrature nodes on [0, 1] and weights (exact to < 1e-12)
_GL8_U = np.array([
    0.019855071751231884,
    0.10166676129318663,
    0.2372337950418355,
    0.4082826787521751,
    0.5917173212478249,
    0.7627662049581645,
    0.8983332387068134,
    0.9801449282487681,
], dtype=np.float64)
_GL8_W = np.array([
    0.05061426814518813,
    0.11119051722668723,
    0.15685332293894364,
    0.18134189168918099,
    0.18134189168918099,
    0.15685332293894364,
    0.11119051722668723,
    0.05061426814518813,
], dtype=np.float64)

# Lateral clothoid transition parameters
CLOTHOID_MAX_KAPPA = 0.08           # 1/m (R_min = 12.5 m)
CLOTHOID_MAX_DKAPPA_DS = 0.012      # 1/m^2 (smooth curvature transition rate)
CLOTHOID_TRIGGER_DEFLECT_DEG = 10.0 # deg (fast-path skip below this corner turn)
CLOTHOID_MAX_DEFLECT_DEG = 145.0    # deg (skip hairpins/reversals)
CLOTHOID_MAX_DEV_M = 0.35           # m max lateral displacement from input polyline
CLOTHOID_SMOOTH_ALPHA = 28.0        # curvature smoothness stiffness
CLOTHOID_CLOSED_M = 0.05            # m endpoints closer than this -> closed ring

# Vertical C^2 grade-rate transition parameters
VERT_MAX_GRADE = 0.138              # m/m (13.8% max grade target, strictly below 14% cliff audits)
VERT_MAX_CURV = 0.022               # 1/m (max |d^2 z / ds^2|, R_v >= 45 m)
VERT_TRIGGER_GRADE = 0.1415         # m/m (fast-path skip normal <=14.0% AMG ramps; catch >14.15% cliffs)
VERT_TRIGGER_CURV = 0.032           # 1/m (fast-path skip gentle crests/sags)
VERT_MAX_DELTA_M = 0.45             # m max terrain deviation when no clearance bound forces more
VERT_SMOOTH_BETA = 32.0             # grade-rate smoothing weight

# Bank / cross-slope twist transition parameters
BANK_MAX_TWIST_DEG_M = 1.2          # deg/m roll rate cap
BANK_MAX_STEP_DEG = 6.0             # deg per-segment roll jump cap (< 11 deg CDAE kink)
BANK_MAX_SLOPE = 0.12               # m/m max cross-slope
BANK_SMOOTH_GAMMA = 24.0            # roll-rate smoothing weight


def is_on() -> bool:
    """Return True when BNE_CLOTHOID_EASE is active."""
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
    """Exact O(N) symmetric tridiagonal solver (Thomas algorithm) in pure Python."""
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


def _clamp_rate_1d(
    vals: np.ndarray,
    ds: np.ndarray,
    max_rate: float,
    max_abs: float | None = None,
    max_step: float | None = None,
    pin_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Two-pass monotone Lipschitz rate clamp on 1D samples along arc-length ds."""
    n = len(vals)
    if n < 2:
        out = vals.copy()
        if max_abs is not None:
            np.clip(out, -max_abs, max_abs, out=out)
        return out
    lim = float(max_rate) * np.maximum(ds, 0.1)
    if max_step is not None:
        lim = np.minimum(lim, float(max_step))
    arr = vals.copy()
    if max_abs is not None:
        np.clip(arr, -max_abs, max_abs, out=arr)
    if not np.any(np.abs(arr[1:] - arr[:-1]) > lim + 1e-9):
        return arr
    ol = arr.tolist()
    ll = lim.tolist()
    pm = pin_mask.tolist() if pin_mask is not None else None
    for i in range(n - 1):
        if pm is not None and pm[i + 1]:
            continue
        hi = ol[i] + ll[i]
        lo = ol[i] - ll[i]
        v = ol[i + 1]
        if v > hi:
            ol[i + 1] = hi
        elif v < lo:
            ol[i + 1] = lo
    for i in range(n - 2, -1, -1):
        if pm is not None and pm[i]:
            continue
        hi = ol[i + 1] + ll[i]
        lo = ol[i + 1] - ll[i]
        v = ol[i]
        if v > hi:
            ol[i] = hi
        elif v < lo:
            ol[i] = lo
    res = np.asarray(ol, np.float64)
    if max_abs is not None:
        np.clip(res, -max_abs, max_abs, out=res)
    return res


def fresnel_clothoid_segment(
    length: float,
    kappa0: float,
    kappa1: float,
) -> tuple[float, float, float]:
    """Exact 8-point Gauss-Legendre Fresnel-Euler clothoid integral on [0, L].

    Integrates ``theta(s) = kappa0 * s + 0.5 * (kappa1 - kappa0) / L * s^2``
    starting from ``(0, 0)`` with initial tangent along ``+x``.

    Returns ``(dx, dy, dtheta)``.
    """
    L = float(length)
    if L <= 1e-12:
        return 0.0, 0.0, 0.0
    k0 = float(kappa0)
    k1 = float(kappa1)
    u = _GL8_U
    s = L * u
    th = k0 * s + 0.5 * (k1 - k0) * L * (u * u)
    dx = L * float(np.dot(_GL8_W, np.cos(th)))
    dy = L * float(np.dot(_GL8_W, np.sin(th)))
    dtheta = 0.5 * (k0 + k1) * L
    return dx, dy, dtheta


def integrate_clothoid_polyline(
    s_cum: np.ndarray,
    kappa: np.ndarray,
    xy0: np.ndarray,
    theta0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate piecewise-linear clothoid curvature ``kappa(s)`` in one NumPy call.

    Args:
        s_cum: cumulative arc-length knots ``(n,)`` (non-decreasing).
        kappa: signed curvature values ``(n,)`` at each knot.
        xy0: starting 2D coordinate ``(2,)``.
        theta0: starting heading angle in radians.

    Returns:
        ``(xy (n, 2), theta (n,))`` exact integrated clothoid vertices & headings.
    """
    n = len(s_cum)
    xy = np.empty((n, 2), np.float64)
    theta = np.empty(n, np.float64)
    xy[0, 0] = float(xy0[0])
    xy[0, 1] = float(xy0[1])
    theta[0] = float(theta0)
    if n < 2:
        return xy, theta
    ds = np.maximum(s_cum[1:] - s_cum[:-1], 0.0)
    k0 = kappa[:-1]
    k1 = kappa[1:]
    dth = 0.5 * (k0 + k1) * ds
    np.cumsum(dth, out=theta[1:])
    theta[1:] += float(theta0)

    # Vectorized 8-point Gauss-Legendre across all (n-1) segments simultaneously
    u = _GL8_U[None, :]                     # (1, 8)
    ds_c = ds[:, None]                      # (n-1, 1)
    th_start = theta[:-1, None]             # (n-1, 1)
    th_q = th_start + k0[:, None] * (ds_c * u) + 0.5 * (k1 - k0)[:, None] * ds_c * (u * u)
    dx = ds * (np.cos(th_q) @ _GL8_W)
    dy = ds * (np.sin(th_q) @ _GL8_W)
    np.cumsum(dx, out=xy[1:, 0])
    np.cumsum(dy, out=xy[1:, 1])
    xy[1:, 0] += float(xy0[0])
    xy[1:, 1] += float(xy0[1])
    return xy, theta


def _discrete_curvature(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(ds (n-1,), s_cum (n,), dtheta (n-2,), kappa (n,))`` for polyline xy."""
    dx = xy[1:, 0] - xy[:-1, 0]
    dy = xy[1:, 1] - xy[:-1, 1]
    ds = np.hypot(dx, dy)
    s_cum = np.empty(len(xy), np.float64)
    s_cum[0] = 0.0
    np.cumsum(ds, out=s_cum[1:])
    n = len(xy)
    if n < 3:
        return ds, s_cum, np.zeros(0, np.float64), np.zeros(n, np.float64)
    seg_th = np.arctan2(dy, dx)
    dth = seg_th[1:] - seg_th[:-1]
    # Wrap to (-pi, pi]
    dth = (dth + math.pi) % (2.0 * math.pi) - math.pi
    ds_mid = np.maximum(0.5 * (ds[:-1] + ds[1:]), 0.25)
    kappa = np.zeros(n, np.float64)
    kappa[1:-1] = dth / ds_mid
    return ds, s_cum, dth, kappa


def _ease_lateral_span(
    seg: np.ndarray,
    *,
    max_kappa: float = CLOTHOID_MAX_KAPPA,
    max_dkappa_ds: float = CLOTHOID_MAX_DKAPPA_DS,
    max_dev_m: float = CLOTHOID_MAX_DEV_M,
    trigger_deflect_deg: float = CLOTHOID_TRIGGER_DEFLECT_DEG,
    smooth_alpha: float = CLOTHOID_SMOOTH_ALPHA,
) -> tuple[np.ndarray, bool, float, float]:
    """Ease a single unpinned polyline span ``seg (m, 2)`` via Fresnel clothoid.

    Endpoints ``seg[0]`` and ``seg[-1]`` are preserved bit-for-bit.
    Returns ``(xy_out, changed, peak_dkappa_before, peak_dkappa_after)``.
    """
    m = len(seg)
    if m < 3:
        return seg, False, 0.0, 0.0
    dx = seg[1:, 0] - seg[:-1, 0]
    dy = seg[1:, 1] - seg[:-1, 1]
    ds = np.hypot(dx, dy)
    if float(ds.min()) < 0.05:
        return seg, False, 0.0, 0.0
    seg_th = np.arctan2(dy, dx)
    dth = (seg_th[1:] - seg_th[:-1] + math.pi) % (2.0 * math.pi) - math.pi
    max_def_deg = float(np.max(np.abs(dth))) * (180.0 / math.pi)
    if max_def_deg > CLOTHOID_MAX_DEFLECT_DEG:
        return seg, False, 0.0, 0.0
    if max_def_deg < 0.35 * float(trigger_deflect_deg):
        return seg, False, 0.0, 0.0
    s_cum = np.empty(m, np.float64)
    s_cum[0] = 0.0
    np.cumsum(ds, out=s_cum[1:])
    ds_mid = np.maximum(0.5 * (ds[:-1] + ds[1:]), 0.25)
    k_raw = np.zeros(m, np.float64)
    k_raw[1:-1] = dth / ds_mid
    dk_raw = np.abs(k_raw[1:] - k_raw[:-1]) / np.maximum(ds, 0.25)
    peak_dk_before = float(np.max(dk_raw)) if len(dk_raw) else 0.0
    peak_k_before = float(np.max(np.abs(k_raw)))
    if (
        max_def_deg < float(trigger_deflect_deg)
        and peak_k_before <= float(max_kappa)
        and peak_dk_before <= 1.25 * float(max_dkappa_ds)
    ):
        return seg, False, peak_dk_before, peak_dk_before

    # Subdivide sharp coarse corners (e.g. 3-point bend or coarse chords > 6 m)
    # so the piecewise-linear clothoid spiral has enough interior samples to curve smoothly.
    work_xy = seg
    work_s = s_cum
    subdivided = False
    if m <= 6 or float(np.max(ds)) > 8.0:
        pts_sub = [seg[0]]
        for i in range(m - 1):
            l_i = float(ds[i])
            n_sub = max(1, min(6, int(math.ceil(l_i / 4.0)))) if (
                (i > 0 and abs(float(dth[i - 1])) * (180.0 / math.pi) >= 0.5 * trigger_deflect_deg)
                or (i < m - 2 and abs(float(dth[i])) * (180.0 / math.pi) >= 0.5 * trigger_deflect_deg)
            ) else 1
            if n_sub > 1:
                subdivided = True
                a_p, b_p = seg[i], seg[i + 1]
                for j in range(1, n_sub):
                    t = j / n_sub
                    pts_sub.append(a_p + t * (b_p - a_p))
            pts_sub.append(seg[i + 1])
        if subdivided:
            work_xy = np.asarray(pts_sub, np.float64)
            ds, work_s, dth, k_raw = _discrete_curvature(work_xy)

    nw = len(work_xy)
    dk_work = np.abs(k_raw[1:] - k_raw[:-1]) / np.maximum(ds, 0.25)
    peak_dk_work = float(np.max(dk_work)) if len(dk_work) else 0.0
    peak_k_work = float(np.max(np.abs(k_raw)))
    # Assemble SPD tridiagonal curvature smoother: min 0.5 * sum w_i (k_i - k_raw_i)^2 + 0.5 * sum a_i (k_{i+1} - k_i)^2
    w_k = np.ones(nw, np.float64)
    w_k[0] = 6.0
    w_k[-1] = 6.0
    a_e = float(smooth_alpha) / np.maximum(ds, 0.5)
    diag = w_k.copy()
    diag[:-1] += a_e
    diag[1:] += a_e
    off = -a_e
    rhs = w_k * k_raw
    k_sol = _solve_tridiag_thomas(diag, off, rhs)
    k_sol = _clamp_rate_1d(k_sol, ds, max_dkappa_ds, max_abs=max_kappa)

    # Preserve total turning angle integral(k ds) == sum(dth) so exit heading matches
    tot_dth = float(np.sum(dth))
    ds_trap = np.zeros(nw, np.float64)
    ds_trap[:-1] += 0.5 * ds
    ds_trap[1:] += 0.5 * ds
    cur_dth = float(np.dot(k_sol, ds_trap))
    L_tot = float(work_s[-1])
    if L_tot > 1.0 and abs(tot_dth - cur_dth) > 1e-6:
        k_shift = (tot_dth - cur_dth) / L_tot
        k_sol = np.clip(k_sol + k_shift, -max_kappa, max_kappa)

    # Integrate exact Fresnel-Euler clothoid and apply exact chord similarity closure
    th0 = math.atan2(float(work_xy[1, 1] - work_xy[0, 1]), float(work_xy[1, 0] - work_xy[0, 0]))
    cand_xy, _cand_th = integrate_clothoid_polyline(work_s, k_sol, work_xy[0], th0)

    # Exact similarity transform locking cand_xy[0] == seg[0] and cand_xy[-1] == seg[-1]
    c_vec = cand_xy[-1] - cand_xy[0]
    t_vec = seg[-1] - seg[0]
    c_len = math.hypot(float(c_vec[0]), float(c_vec[1]))
    t_len = math.hypot(float(t_vec[0]), float(t_vec[1]))
    if c_len > 1e-6 and t_len > 1e-6:
        scale = t_len / c_len
        if 0.65 <= scale <= 1.50:
            ang = math.atan2(float(t_vec[1]), float(t_vec[0])) - math.atan2(float(c_vec[1]), float(c_vec[0]))
            ca, sa = math.cos(ang) * scale, math.sin(ang) * scale
            rel = cand_xy - cand_xy[0]
            rot_x = rel[:, 0] * ca - rel[:, 1] * sa
            rot_y = rel[:, 0] * sa + rel[:, 1] * ca
            cand_xy = np.empty_like(work_xy)
            cand_xy[:, 0] = seg[0, 0] + rot_x
            cand_xy[:, 1] = seg[0, 1] + rot_y
            cand_xy[0] = seg[0]
            cand_xy[-1] = seg[-1]
        else:
            return seg, False, peak_dk_before, peak_dk_before
    else:
        return seg, False, peak_dk_before, peak_dk_before

    # Enforce strict lateral deviation bound <= max_dev_m (convex blend if exceeded)
    dev = np.hypot(cand_xy[:, 0] - work_xy[:, 0], cand_xy[:, 1] - work_xy[:, 1])
    max_d = float(np.max(dev))
    if max_d < 1e-4:
        return seg, False, peak_dk_before, peak_dk_before
    if max_d > float(max_dev_m):
        blend = float(max_dev_m) / max_d
        cand_xy = work_xy + blend * (cand_xy - work_xy)
        cand_xy[0] = seg[0]
        cand_xy[-1] = seg[-1]

    ds_a, _sa, _da, k_after = _discrete_curvature(cand_xy)
    dk_after = np.abs(k_after[1:] - k_after[:-1]) / np.maximum(ds_a, 0.25)
    peak_dk_after = float(np.max(dk_after)) if len(dk_after) else 0.0
    # Only accept when curvature rate or peak curvature strictly improved on the working grid
    if peak_dk_after >= peak_dk_work - 1e-6 and float(np.max(np.abs(k_after))) >= peak_k_work - 1e-6:
        return seg, False, peak_dk_before, peak_dk_before
    return cand_xy, True, peak_dk_work, peak_dk_after


def ease_lateral_clothoid(
    xy: np.ndarray,
    pin_indices: tuple[int, ...] | list[int] = (),
    *,
    max_kappa: float = CLOTHOID_MAX_KAPPA,
    max_dkappa_ds: float = CLOTHOID_MAX_DKAPPA_DS,
    max_dev_m: float = CLOTHOID_MAX_DEV_M,
    trigger_deflect_deg: float = CLOTHOID_TRIGGER_DEFLECT_DEG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Apply piecewise-linear Fresnel clothoid easing to a 2D polyline.

    Endpoints and all interior vertices in ``pin_indices`` are preserved
    bit-for-bit. Returns ``(xy_new, old_s_knots, new_s_knots, stats)``.
    """
    xy_a = xy if (isinstance(xy, np.ndarray) and xy.dtype == np.float64 and xy.shape[1] == 2) else np.asarray(xy, np.float64)[:, :2]
    n = len(xy_a)
    stats = {
        "changed": 0.0,
        "peak_dkappa_before": 0.0,
        "peak_dkappa_after": 0.0,
        "max_dev_m": 0.0,
    }
    if n < 3 or math.hypot(float(xy_a[-1, 0] - xy_a[0, 0]), float(xy_a[-1, 1] - xy_a[0, 1])) <= CLOTHOID_CLOSED_M:
        s0 = np.zeros(n, np.float64)
        if n >= 2:
            np.cumsum(np.hypot(xy_a[1:, 0] - xy_a[:-1, 0], xy_a[1:, 1] - xy_a[:-1, 1]), out=s0[1:])
        return xy_a, s0, s0, stats

    if not pin_indices:
        sub_out, ch, dkb, dka = _ease_lateral_span(
            xy_a,
            max_kappa=max_kappa,
            max_dkappa_ds=max_dkappa_ds,
            max_dev_m=max_dev_m,
            trigger_deflect_deg=trigger_deflect_deg,
        )
        stats["peak_dkappa_before"] = dkb
        stats["peak_dkappa_after"] = dka
        if not ch:
            return xy_a, np.zeros(0, np.float64), np.zeros(0, np.float64), stats
        L_old = float(np.sum(np.hypot(xy_a[1:, 0] - xy_a[:-1, 0], xy_a[1:, 1] - xy_a[:-1, 1])))
        L_new = float(np.sum(np.hypot(sub_out[1:, 0] - sub_out[:-1, 0], sub_out[1:, 1] - sub_out[:-1, 1])))
        stats["changed"] = 1.0
        if len(sub_out) == n:
            stats["max_dev_m"] = float(np.max(np.hypot(sub_out[:, 0] - xy_a[:, 0], sub_out[:, 1] - xy_a[:, 1])))
        return sub_out, np.array([0.0, L_old], np.float64), np.array([0.0, L_new], np.float64), stats

    ds0, s0, _dth0, _k0 = _discrete_curvature(xy_a)
    pins_clean = sorted({int(p) for p in pin_indices if 0 < int(p) < n - 1})
    cuts = [0] + pins_clean + [n - 1]

    pts_parts = []
    old_knots = [0.0]
    new_knots = [0.0]
    any_changed = False
    max_dk_b = 0.0
    max_dk_a = 0.0
    new_off = 0.0

    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        sub = xy_a[c0:c1 + 1]
        sub_out, ch, dkb, dka = _ease_lateral_span(
            sub,
            max_kappa=max_kappa,
            max_dkappa_ds=max_dkappa_ds,
            max_dev_m=max_dev_m,
            trigger_deflect_deg=trigger_deflect_deg,
        )
        max_dk_b = max(max_dk_b, dkb)
        max_dk_a = max(max_dk_a, dka)
        if ch:
            any_changed = True
        first = 0 if not pts_parts else 1
        pts_parts.append(sub_out[first:])
        sub_l_new = float(np.sum(np.hypot(sub_out[1:, 0] - sub_out[:-1, 0], sub_out[1:, 1] - sub_out[:-1, 1])))
        new_off += sub_l_new
        old_knots.append(float(s0[c1]))
        new_knots.append(new_off)

    stats["peak_dkappa_before"] = max_dk_b
    stats["peak_dkappa_after"] = max_dk_a
    if not any_changed:
        return xy_a, s0, s0, stats

    out_xy = np.concatenate(pts_parts, axis=0)
    stats["changed"] = 1.0
    # Compute max vertex displacement at original length if same length
    if len(out_xy) == len(xy_a):
        stats["max_dev_m"] = float(np.max(np.hypot(out_xy[:, 0] - xy_a[:, 0], out_xy[:, 1] - xy_a[:, 1])))
    return out_xy, np.asarray(old_knots, np.float64), np.asarray(new_knots, np.float64), stats


def ease_vertical_profile(
    s_cum: np.ndarray,
    z: np.ndarray,
    *,
    lb: np.ndarray | None = None,
    ub: np.ndarray | None = None,
    pin_mask: np.ndarray | None = None,
    max_grade: float = VERT_MAX_GRADE,
    max_vert_curv: float = VERT_MAX_CURV,
    max_delta_m: float | None = None,
    smooth_beta: float = VERT_SMOOTH_BETA,
    ds_pre: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """C^2 grade-rate bounded vertical clothoid/parabolic spline easing.

    Smooths sharp ramp grade kinks (``|dz/ds| > max_grade`` or
    ``|d^2 z / ds^2| > max_vert_curv``) into C^2 parabolic/clothoid transitions
    while strictly respecting clearance bounds ``lb <= z <= ub`` and preserving
    pinned endpoints/abutments/portals.
    """
    z_a = z if (isinstance(z, np.ndarray) and z.dtype == np.float64) else np.asarray(z, np.float64)
    n = len(z_a)
    stats = {
        "changed": 0.0,
        "peak_grade_before": 0.0,
        "peak_grade_after": 0.0,
        "peak_curv_before": 0.0,
        "peak_curv_after": 0.0,
        "max_delta_m": 0.0,
    }
    if n < 3:
        return z_a, stats
    if ds_pre is not None and len(ds_pre) == n - 1:
        ds = ds_pre
    else:
        s_a = s_cum if (isinstance(s_cum, np.ndarray) and s_cum.dtype == np.float64) else np.asarray(s_cum, np.float64)
        if len(s_a) != n:
            return z_a, stats
        ds = np.maximum(s_a[1:] - s_a[:-1], 0.25)

    g_raw = (z_a[1:] - z_a[:-1]) / ds
    ds_mid = np.maximum(0.5 * (ds[:-1] + ds[1:]), 0.25)
    kv_raw = (g_raw[1:] - g_raw[:-1]) / ds_mid

    peak_g_b = float(np.max(np.abs(g_raw)))
    peak_k_b = float(np.max(np.abs(kv_raw))) if len(kv_raw) else 0.0
    stats["peak_grade_before"] = peak_g_b
    stats["peak_curv_before"] = peak_k_b

    has_bounds = (lb is not None) or (ub is not None)
    if has_bounds:
        lb_a = np.full(n, -np.inf, np.float64) if lb is None else np.asarray(lb, np.float64)
        ub_a = np.full(n, np.inf, np.float64) if ub is None else np.asarray(ub, np.float64)
        inv = lb_a > ub_a
        if inv.any():
            mid = 0.5 * (lb_a[inv] + ub_a[inv])
            lb_a = lb_a.copy()
            ub_a = ub_a.copy()
            lb_a[inv] = mid
            ub_a[inv] = mid
        bound_viol = bool(np.any(z_a > ub_a + 1e-5) or np.any(z_a < lb_a - 1e-5))
    else:
        lb_a = None
        ub_a = None
        bound_viol = False

    # Fast-path skip if profile is already C^2 smooth and feasible
    if (
        not bound_viol
        and peak_g_b <= min(VERT_TRIGGER_GRADE, float(max_grade))
        and peak_k_b <= min(VERT_TRIGGER_CURV, float(max_vert_curv))
    ):
        stats["peak_grade_after"] = peak_g_b
        stats["peak_curv_after"] = peak_k_b
        return z_a, stats

    # Build pin indices (always anchor endpoints so cell/junction heights stay continuous)
    if pin_mask is not None and len(pin_mask) == n:
        pm = np.asarray(pin_mask, dtype=bool).copy()
        pm[0] = True
        pm[-1] = True
        pin_idx = np.flatnonzero(pm).tolist()
    else:
        pin_idx = [0, n - 1]
    z_out = z_a.copy()

    # Solve each span between consecutive pinned vertices in grade space (O(m) Thomas)
    for c0, c1 in zip(pin_idx[:-1], pin_idx[1:]):
        m = c1 - c0 + 1
        if m < 3:
            continue
        ds_s = ds[c0:c1]                        # (m-1,)
        g_s = g_raw[c0:c1]                      # (m-1,)
        ns = m - 1
        dz_tot = float(z_a[c1] - z_a[c0])
        L_span = float(np.sum(ds_s))
        if L_span <= 0.5:
            continue

        dm_s = np.maximum(0.5 * (ds_s[:-1] + ds_s[1:]), 0.5)
        a_g = float(smooth_beta) / dm_s
        diag_g = ds_s.copy()
        diag_g[:-1] += a_g
        diag_g[1:] += a_g
        g_sol = _solve_tridiag_thomas(diag_g, -a_g, ds_s * g_s)
        g_sol = _clamp_rate_1d(g_sol, dm_s, max_vert_curv, max_abs=max_grade)

        # Exact endpoint elevation closure: adjust unconstrained grade capacity to hit z_a[c1]
        for _ in range(4):
            err_z = dz_tot - float(np.dot(g_sol, ds_s))
            if abs(err_z) <= 1e-6:
                break
            if err_z > 0.0:
                slack = np.maximum(float(max_grade) - g_sol, 0.0)
            else:
                slack = np.maximum(g_sol + float(max_grade), 0.0)
            cap = float(np.dot(slack, ds_s))
            if cap <= 1e-9:
                g_sol = np.full(ns, dz_tot / L_span, np.float64)
                break
            frac = min(1.0, abs(err_z) / cap)
            g_sol = g_sol + (frac if err_z > 0.0 else -frac) * slack

        z_span = np.empty(m, np.float64)
        z_span[0] = float(z_a[c0])
        np.cumsum(g_sol * ds_s, out=z_span[1:])
        z_span[1:] += float(z_a[c0])
        z_span[-1] = float(z_a[c1])

        if has_bounds and lb_a is not None and ub_a is not None:
            lb_s = lb_a[c0:c1 + 1]
            ub_s = ub_a[c0:c1 + 1]
            np.clip(z_span, lb_s, ub_s, out=z_span)
            z_span[0] = float(np.clip(z_a[c0], lb_s[0], ub_s[0]))
            z_span[-1] = float(np.clip(z_a[c1], lb_s[-1], ub_s[-1]))
            clipped = (z_span <= lb_s + 1e-6) | (z_span >= ub_s - 1e-6)
            if clipped[1:-1].any() and m >= 4:
                free = ~clipped
                free[0] = False
                free[-1] = False
                if free.any():
                    k_z = float(smooth_beta) / np.maximum(ds_s, 0.5)
                    w_z = np.where(free, 0.15, 1e6)
                    d_z = w_z.copy()
                    d_z[:-1] += k_z
                    d_z[1:] += k_z
                    z_pol = _solve_tridiag_thomas(d_z, -k_z, w_z * z_span)
                    np.clip(z_pol, lb_s, ub_s, out=z_pol)
                    z_pol[0] = z_span[0]
                    z_pol[-1] = z_span[-1]
                    z_span = z_pol

        # Optional convex terrain-drift blend (monotonically preserves smoothness without creating kinks)
        if max_delta_m is not None and float(max_delta_m) > 0.0:
            z_orig_s = z_a[c0:c1 + 1]
            d_max = float(np.max(np.abs(z_span - z_orig_s)))
            if d_max > float(max_delta_m):
                alpha = float(max_delta_m) / d_max
                z_span = z_orig_s + alpha * (z_span - z_orig_s)
                if has_bounds and lb_a is not None and ub_a is not None:
                    np.clip(z_span, lb_a[c0:c1 + 1], ub_a[c0:c1 + 1], out=z_span)

        # Final guard: never accept a span edit that worsens peak grade above max(original, max_grade)
        g_orig_max = float(np.max(np.abs(g_s)))
        g_new_max = float(np.max(np.abs((z_span[1:] - z_span[:-1]) / ds_s)))
        if g_new_max <= max(g_orig_max, float(max_grade)) + 1e-4:
            z_out[c0:c1 + 1] = z_span

    g_after = (z_out[1:] - z_out[:-1]) / ds
    kv_after = (g_after[1:] - g_after[:-1]) / ds_mid
    peak_g_a = float(np.max(np.abs(g_after)))
    peak_k_a = float(np.max(np.abs(kv_after))) if len(kv_after) else 0.0
    max_delta = float(np.max(np.abs(z_out - z_a)))

    stats["peak_grade_after"] = peak_g_a
    stats["peak_curv_after"] = peak_k_a
    stats["max_delta_m"] = max_delta
    if max_delta > 1e-6:
        stats["changed"] = 1.0
    return z_out, stats


def ease_bank_twist(
    s_cum: np.ndarray,
    bank: np.ndarray,
    *,
    pin_mask: np.ndarray | None = None,
    max_twist_deg_m: float = BANK_MAX_TWIST_DEG_M,
    max_step_deg: float = BANK_MAX_STEP_DEG,
    max_bank: float = BANK_MAX_SLOPE,
    smooth_gamma: float = BANK_SMOOTH_GAMMA,
    ds_pre: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Smooth cross-slope banking transitions to eliminate S-curve deck twist kinks."""
    b_a = bank if (isinstance(bank, np.ndarray) and bank.dtype == np.float64) else np.asarray(bank, np.float64)
    n = len(b_a)
    stats = {
        "changed": 0.0,
        "peak_step_deg_before": 0.0,
        "peak_step_deg_after": 0.0,
        "peak_rate_deg_m_before": 0.0,
        "peak_rate_deg_m_after": 0.0,
    }
    if n < 3:
        return b_a, stats
    if ds_pre is not None and len(ds_pre) == n - 1:
        ds = ds_pre
    else:
        s_a = s_cum if (isinstance(s_cum, np.ndarray) and s_cum.dtype == np.float64) else np.asarray(s_cum, np.float64)
        if len(s_a) != n:
            return b_a, stats
        ds = np.maximum(s_a[1:] - s_a[:-1], 0.25)
    roll_deg = np.degrees(np.arctan(b_a))
    droll = np.abs(roll_deg[1:] - roll_deg[:-1])
    peak_step_b = float(np.max(droll))
    peak_rate_b = float(np.max(droll / ds))
    stats["peak_step_deg_before"] = peak_step_b
    stats["peak_rate_deg_m_before"] = peak_rate_b

    if (
        peak_step_b <= float(max_step_deg)
        and peak_rate_b <= float(max_twist_deg_m)
        and float(np.max(np.abs(b_a))) <= float(max_bank)
    ):
        stats["peak_step_deg_after"] = peak_step_b
        stats["peak_rate_deg_m_after"] = peak_rate_b
        return b_a, stats

    max_roll_deg = math.degrees(math.atan(float(max_bank)))
    pm = np.zeros(n, dtype=bool)
    pm[0] = True
    pm[-1] = True
    if pin_mask is not None and len(pin_mask) == n:
        pm |= np.asarray(pin_mask, dtype=bool)

    w_r = np.where(pm, 120.0, 1.0)
    a_r = float(smooth_gamma) / np.maximum(ds, 0.5)
    diag = w_r.copy()
    diag[:-1] += a_r
    diag[1:] += a_r
    roll_s = _solve_tridiag_thomas(diag, -a_r, w_r * roll_deg)
    roll_s = _clamp_rate_1d(
        roll_s, ds, max_twist_deg_m, max_abs=max_roll_deg, max_step=max_step_deg, pin_mask=pm
    )
    b_out = np.clip(np.tan(np.radians(roll_s)), -float(max_bank), float(max_bank))

    roll_a = np.degrees(np.arctan(b_out))
    droll_a = np.abs(roll_a[1:] - roll_a[:-1])
    stats["peak_step_deg_after"] = float(np.max(droll_a))
    stats["peak_rate_deg_m_after"] = float(np.max(droll_a / ds))
    if float(np.max(np.abs(b_out - b_a))) > 1e-6:
        stats["changed"] = 1.0
    return b_out, stats


def ease_cell_plans(
    plans: list[tuple[str, object]],
    *,
    ub_per_plan: list[np.ndarray | None] | None = None,
    lb_per_plan: list[np.ndarray | None] | None = None,
    ub_flat: tuple[np.ndarray, np.ndarray, np.ndarray, list[int]] | None = None,
    clone_modified: bool = True,
    skip_vert_indices: set[int] | None = None,
    already_cloned: set[int] | None = None,
) -> dict[str, float]:
    """Run C^2 vertical & bank clothoid easing across a cell's plans (< 2 ms/cell)."""
    t0 = time.perf_counter()
    stats = {
        "elapsed_ms": 0.0,
        "n_plans": float(len(plans)),
        "n_vert_eased": 0.0,
        "n_bank_eased": 0.0,
        "max_z_delta_m": 0.0,
    }
    if not plans:
        return stats

    flat_lookup: dict[int, tuple[int, int]] | None = None
    ub_all_f = lb_all_f = None
    if ub_flat is not None:
        ub_all_f, lb_all_f, plan_offs_f, valid_idx_f = ub_flat
        flat_lookup = {
            orig_i: (int(plan_offs_f[k]), int(plan_offs_f[k + 1]))
            for k, orig_i in enumerate(valid_idx_f)
        }

    n_vert = 0
    n_bank = 0
    max_dz = 0.0
    for idx, (fid, pl) in enumerate(plans):
        d = getattr(pl, "__dict__", None)
        if d is not None:
            xy = d.get("xy")
            z = d.get("z")
            bank = d.get("bank")
        else:
            xy = getattr(pl, "xy", None)
            z = getattr(pl, "z", None)
            bank = getattr(pl, "bank", None)
        if xy is None or z is None:
            continue
        n_v = len(z)
        if n_v < 3 or len(xy) != n_v:
            continue
        skip_v = (skip_vert_indices is not None) and (idx in skip_vert_indices)
        has_bank = bank is not None and len(bank) == n_v
        if skip_v and not has_bank:
            continue
        xy_a = xy if (isinstance(xy, np.ndarray) and xy.dtype == np.float64) else np.asarray(xy, np.float64)
        z_a = z if (isinstance(z, np.ndarray) and z.dtype == np.float64) else np.asarray(z, np.float64)
        dz_step = None
        has_vert_var = False
        if not skip_v:
            dz_step = z_a[1:] - z_a[:-1]
            has_vert_var = float(np.abs(dz_step).max()) > 0.05
        if not has_vert_var and not has_bank:
            continue
        dx = xy_a[1:, 0] - xy_a[:-1, 0]
        dy = xy_a[1:, 1] - xy_a[:-1, 1]
        ds = np.maximum(np.hypot(dx, dy), 0.25)

        need_v = False
        if has_vert_var:
            g_raw = dz_step / ds
            ds_mid = np.maximum(0.5 * (ds[:-1] + ds[1:]), 0.25)
            kv_raw = (g_raw[1:] - g_raw[:-1]) / ds_mid
            need_v = (
                float(np.abs(g_raw).max()) > VERT_TRIGGER_GRADE
                or (len(kv_raw) > 0 and float(np.abs(kv_raw).max()) > VERT_TRIGGER_CURV)
            )
        need_b = False
        b_a = None
        if has_bank:
            b_a = bank if (isinstance(bank, np.ndarray) and bank.dtype == np.float64) else np.asarray(bank, np.float64)
            r_deg = np.degrees(np.arctan(b_a))
            dr = np.abs(r_deg[1:] - r_deg[:-1])
            need_b = (
                float(dr.max()) > BANK_MAX_STEP_DEG
                or float((dr / ds).max()) > BANK_MAX_TWIST_DEG_M
                or float(np.abs(b_a).max()) > BANK_MAX_SLOPE
            )

        if not need_v and not need_b:
            continue

        new_z = None
        if need_v:
            ub_k = lb_k = None
            if flat_lookup is not None and ub_all_f is not None and lb_all_f is not None:
                rng_k = flat_lookup.get(idx)
                if rng_k is not None:
                    p0, p1 = rng_k
                    u_sl = ub_all_f[p0:p1]
                    l_sl = lb_all_f[p0:p1]
                    if np.isfinite(u_sl).any():
                        ub_k = u_sl
                    if np.isfinite(l_sl).any():
                        lb_k = l_sl
            else:
                ub_k = ub_per_plan[idx] if (ub_per_plan is not None and idx < len(ub_per_plan)) else None
                lb_k = lb_per_plan[idx] if (lb_per_plan is not None and idx < len(lb_per_plan)) else None
            z_eased, vst = ease_vertical_profile(
                z_a, z_a, lb=lb_k, ub=ub_k, max_delta_m=VERT_MAX_DELTA_M, ds_pre=ds,
            )
            if vst["changed"] > 0.0:
                new_z = z_eased
                n_vert += 1
                if vst["max_delta_m"] > max_dz:
                    max_dz = vst["max_delta_m"]

        new_b = None
        if need_b and b_a is not None:
            b_eased, bst = ease_bank_twist(b_a, b_a, ds_pre=ds)
            if bst["changed"] > 0.0:
                new_b = b_eased
                n_bank += 1

        if new_z is not None or new_b is not None:
            if clone_modified and not (already_cloned is not None and idx in already_cloned):
                pl = copy.copy(pl)
                if new_z is not None:
                    pl.z = new_z
                if new_b is not None:
                    pl.bank = new_b
                plans[idx] = (fid, pl)
            else:
                if new_z is not None:
                    pl.z = new_z
                if new_b is not None:
                    pl.bank = new_b

    stats["n_vert_eased"] = float(n_vert)
    stats["n_bank_eased"] = float(n_bank)
    stats["max_z_delta_m"] = max_dz
    stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
    return stats


def ease_road_layer(feats, frame) -> dict[str, float]:
    """Apply lateral Fresnel clothoid easing to sharp road bends in a cell layer.

    Called from ``roadsmooth.smooth(feats, frame)`` only when
    ``BNE_CLOTHOID_EASE=on``. Preserves endpoints and interior connectors
    bit-for-bit, updates ``feats.en`` / ``feats.lonlat`` via
    ``fast._ef.road_smooth_rebuild``, and remaps all rule fractions via
    ``fast._ef.road_smooth_fractions``.
    """
    t0 = time.perf_counter()
    stats = {"elapsed_ms": 0.0, "n_checked": 0.0, "n_eased": 0.0}
    if feats is None or not len(feats) or feats.en is None or not len(feats.en):
        return stats

    import fast
    if not hasattr(fast, "_ef") or fast._ef is None:
        return stats
    po = np.asarray(feats.part_off, np.int64)
    ro = np.asarray(feats.ring_off, np.int64)
    co = np.asarray(feats.coord_off, np.int64)
    n = len(feats)
    if len(ro) < 2:
        return stats

    fp = np.minimum(po[:-1], len(ro) - 2)
    line = (np.diff(po) == 1) & (ro[fp + 1] - ro[fp] == 1)
    ring = ro[fp]
    a_all = co[ring]
    b_all = co[np.minimum(ring + 1, len(co) - 1)]
    sub_col = feats.attrs.get("subtype")
    if sub_col is not None:
        is_road = np.array([str(v) == "road" for v in sub_col], dtype=bool)
    else:
        is_road = np.ones(n, dtype=bool)
    cls_col = feats.attrs.get("class")
    if cls_col is not None:
        import roadsmooth as _rs_mod
        drivable = set(_rs_mod.RADIUS_M) | {"service"}
        is_road &= np.array([str(v) in drivable for v in cls_col], dtype=bool)
    # Never perturb bridge/tunnel structure spans laterally (preserves deck quad triangulation & abutment joints).
    # For elevated/covered non-bridge spans (level != 0 or is_covered), preserve both abutment entry tangents
    # (vertices 1 and n-2 plus vertices within 12 m of either end) so deck skirts stay seated while sharp
    # interior ramp bends still ease cleanly.
    en_all = np.asarray(feats.en, np.float64)
    skip_struct = np.zeros(n, dtype=bool)
    elev_struct = np.zeros(n, dtype=bool)
    fl = feats.rules.get("flags")
    if fl is not None and len(fl.feature):
        for fj, fv in zip(fl.feature.tolist(), fl.value.tolist()):
            sv = str(fv)
            fji = int(fj)
            if 0 <= fji < n:
                if "is_bridge" in sv or "is_tunnel" in sv:
                    skip_struct[fji] = True
                elif "is_covered" in sv:
                    elev_struct[fji] = True
    lv = feats.rules.get("level")
    if lv is not None and len(lv.feature):
        for fj, fv in zip(lv.feature.tolist(), lv.value.tolist()):
            fji = int(fj)
            if 0 <= fji < n and not skip_struct[fji]:
                try:
                    if float(fv) != 0.0:
                        elev_struct[fji] = True
                except (TypeError, ValueError):
                    pass
    is_road &= ~skip_struct
    # Short (<= 4 vertex) elevated/covered ramps have no interior vertex outside abutment tangent segments
    is_road &= ~(elev_struct & ((b_all - a_all) <= 4))
    struct_end_pts = []
    for fj in np.flatnonzero(skip_struct).tolist():
        fa, fb = int(a_all[fj]), int(b_all[fj])
        if fb > fa:
            struct_end_pts.append(en_all[fa, :2])
            if fb - 1 > fa:
                struct_end_pts.append(en_all[fb - 1, :2])
    struct_ends = np.asarray(struct_end_pts, np.float64) if struct_end_pts else np.zeros((0, 2), np.float64)
    if len(struct_ends):
        se_x0, se_y0 = float(struct_ends[:, 0].min()) - 12.0, float(struct_ends[:, 1].min()) - 12.0
        se_x1, se_y1 = float(struct_ends[:, 0].max()) + 12.0, float(struct_ends[:, 1].max()) + 12.0
    cands = np.flatnonzero(line & is_road & ((b_all - a_all) >= 3))
    stats["n_checked"] = float(len(cands))
    if not len(cands):
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return stats

    # Build connector pins per candidate line when connectors rule table exists
    pin_map: dict[int, list[int]] = {}
    con = feats.rules.get("connectors")
    if con is not None and len(con.feature):
        at = np.asarray(con.start, np.float64)
        m = (at > 1e-4) & (at < 1.0 - 1e-4)
        if m.any():
            cf = np.asarray(con.feature, np.int64)[m]
            ca = at[m]
            cand_set = set(cands.tolist())
            for fi, frac in zip(cf.tolist(), ca.tolist()):
                if fi in cand_set:
                    pin_map.setdefault(fi, []).append(frac)

    changed = []
    for fi in cands.tolist():
        a, b = int(a_all[fi]), int(b_all[fi])
        xy = en_all[a:b, :2]
        if len(xy) < 3:
            continue
        # Fast pre-check before computing pins
        dx = xy[1:, 0] - xy[:-1, 0]
        dy = xy[1:, 1] - xy[:-1, 1]
        ds = np.hypot(dx, dy)
        if float(ds.min()) < 0.05:
            continue
        seg_th = np.arctan2(dy, dx)
        dth = (seg_th[1:] - seg_th[:-1] + math.pi) % (2.0 * math.pi) - math.pi
        max_deg = float(np.max(np.abs(dth))) * (180.0 / math.pi)
        if max_deg < CLOTHOID_TRIGGER_DEFLECT_DEG or max_deg > CLOTHOID_MAX_DEFLECT_DEG:
            continue

        pins_set: set[int] = set()
        fracs = pin_map.get(fi)
        s_c: np.ndarray | None = None
        if fracs or elev_struct[fi]:
            s_c = np.empty(len(xy), np.float64)
            s_c[0] = 0.0
            np.cumsum(ds, out=s_c[1:])
        if fracs and s_c is not None:
            L_f = float(s_c[-1])
            if L_f > 1e-6:
                for fr in fracs:
                    target_s = fr * L_f
                    j = int(np.searchsorted(s_c, target_s))
                    if 0 < j < len(xy) - 1 and abs(float(s_c[j]) - target_s) <= 1.0:
                        pins_set.add(j)
                    else:
                        if 0 < j - 1 < len(xy) - 1:
                            pins_set.add(j - 1)
                        if 0 < j < len(xy) - 1:
                            pins_set.add(j)
        if elev_struct[fi] and s_c is not None:
            # Pin both abutment tangent vertices (1, n-2) and any vertex within 12 m of either end
            pins_set.add(1)
            pins_set.add(len(xy) - 2)
            L_e = float(s_c[-1])
            for j in range(1, len(xy) - 1):
                if float(s_c[j]) <= 12.0 or (L_e - float(s_c[j])) <= 12.0:
                    pins_set.add(j)
        if len(struct_ends):
            x0_f, x1_f = float(xy[:, 0].min()), float(xy[:, 0].max())
            y0_f, y1_f = float(xy[:, 1].min()), float(xy[:, 1].max())
            if x1_f >= se_x0 and x0_f <= se_x1 and y1_f >= se_y0 and y0_f <= se_y1:
                near_se = struct_ends[
                    (struct_ends[:, 0] >= x0_f - 12.0)
                    & (struct_ends[:, 0] <= x1_f + 12.0)
                    & (struct_ends[:, 1] >= y0_f - 12.0)
                    & (struct_ends[:, 1] <= y1_f + 12.0)
                ]
                if len(near_se):
                    dx_s = xy[:, 0:1] - near_se[None, :, 0]
                    dy_s = xy[:, 1:2] - near_se[None, :, 1]
                    d2_min = (dx_s * dx_s + dy_s * dy_s).min(axis=1)
                    if float(d2_min[0]) <= 2.25:
                        pins_set.add(1)
                    if float(d2_min[-1]) <= 2.25:
                        pins_set.add(len(xy) - 2)
                    for j in np.flatnonzero(d2_min <= 144.0).tolist():
                        if 0 < j < len(xy) - 1:
                            pins_set.add(j)

        if len(pins_set) >= len(xy) - 2:
            continue
        xy_new, old_s, new_s, est = ease_lateral_clothoid(xy, pin_indices=sorted(pins_set))
        if est["changed"] > 0.0:
            changed.append((fi, xy_new, old_s, new_s))

    if not changed:
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return stats

    feat_ch = np.asarray([c[0] for c in changed], np.int64)
    ch_pts = np.ascontiguousarray(np.concatenate([c[1] for c in changed], axis=0), np.float64)
    ch_old = np.ascontiguousarray(np.concatenate([c[2] for c in changed], axis=0), np.float64)
    ch_new = np.ascontiguousarray(np.concatenate([c[3] for c in changed], axis=0), np.float64)
    p_off = np.r_[0, np.cumsum([len(c[1]) for c in changed])].astype(np.int64)
    k_off = np.r_[0, np.cumsum([len(c[2]) for c in changed])].astype(np.int64)

    new_co, en, lonlat, new_pt = fast._ef.road_smooth_rebuild(
        np.ascontiguousarray(feats.en, np.float64),
        np.ascontiguousarray(feats.lonlat, np.float64),
        co,
        np.ascontiguousarray(ring[feat_ch], np.int64),
        ch_pts,
        p_off,
    )
    if new_pt.any():
        lat, lon, _ = frame.enu_to_geodetic(en[new_pt, 0], en[new_pt, 1], 0.0)
        lonlat[new_pt, 0], lonlat[new_pt, 1] = lon, lat
    for _name, rt in feats.rules.items():
        if not len(rt.feature):
            continue
        rf = np.ascontiguousarray(rt.feature, np.int64)
        start, end = (
            fast._ef.road_smooth_fractions(rf, np.ascontiguousarray(v, np.float64), feat_ch, k_off, ch_old, ch_new)
            for v in (rt.start, rt.end)
        )
        rt.start, rt.end = start.astype(rt.start.dtype, copy=False), end.astype(rt.end.dtype, copy=False)
        rt.__dict__["_rows"] = None
        rt.__dict__["_major"] = None
    feats.coord_off, feats.en, feats.lonlat = new_co, en, lonlat
    for key in ("_xy_in", "_centres", "_boxes", "_boxes_in", "_ll_boxes", "_lonlat_boxes", "_feature_boxes"):
        feats.__dict__.pop(key, None)

    stats["n_eased"] = float(len(changed))
    stats["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
    return stats
