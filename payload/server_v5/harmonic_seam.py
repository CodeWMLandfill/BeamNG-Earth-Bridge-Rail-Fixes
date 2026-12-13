"""Pure-NumPy Harmonic Cotangent-Laplacian & Biharmonic-Dirichlet Seam Blending.

Implements Forge Tower A (beamearth-solver) gen-013/global-p04 Harmonic
Cotangent-Laplacian Cell-Boundary & Abutment Seam Blending gated behind
``BNE_HARMONIC_SEAM=on`` (default ``off``; zero runtime cost when disabled;
zero ``scipy`` dependency; 100% pure Python + NumPy):

1. Intrinsic Delaunay Cotangent-Laplacian Graph (``intrinsic_delaunay_cotan_graph``):
   Computes discrete cotangent edge weights over 2.5D manifold triangle strips.
   On obtuse skewed seam triangles where extrinsic ``cot(alpha) + cot(beta) < 0``,
   unfolds adjacent triangles in their intrinsic edge-length metric via the law
   of cosines to evaluate the flipped intrinsic Delaunay diagonal and positive
   cotangent weights, preserving the Discrete Maximum Principle (M-matrix).

2. Matrix-Free Biharmonic-Dirichlet Seam Relaxation (``biharmonic_dirichlet_relax_z``):
   Solves coupled harmonic + biharmonic-Dirichlet boundary relaxation
   ``((1 - mu) L + mu L D^-1 L) dz = 0`` using vectorized ``np.bincount`` edge
   scatters (O(E) per iteration, < 0.5 ms per cell) with exact Dirichlet boundary
   pins on tile/cell borders and interior anchor rings.

3. Three Targeted CDAE Seam & Twist Passes:
   - ``relax_deck_mesh``: Smooths welded ``bne_bridge_asphalt`` dihedral twist
     kinks toward ``< 10.0 deg`` (with convex intrinsic-Delaunay quad flips +
     biharmonic vertex relaxation propagated synchronously to welded concrete
     walls) and reconciles ``bne_bridge_concrete`` parapet top-rim steps
     (``bridge_cdae_sidewall_step``).
   - ``relax_road_mesh``: Smoothly closes ``road_deck_skirt_seam`` vertical
     steps across approach-to-abutment transition collars (propagating exact
     vertical shifts to co-located lane markings/overlays) and damps cell-border
     dihedral kinks while strictly pinning ``clip`` border vertices.
"""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np


def _parse_flag(val: str | None) -> bool:
    if val is None:
        return False
    return val.strip().lower() in ("1", "on", "true", "yes")


_BOOT_ENV = os.environ.get("BNE_HARMONIC_SEAM")
ON = _parse_flag(_BOOT_ENV)

# Geometry & CDAE target thresholds
TARGET_KINK_DEG = 9.6          # strictly below world_audit 11.0 deg limit
TRIGGER_KINK_DEG = 9.4         # early-exit threshold when mesh is already smooth
TARGET_TILT_MIN_NZ = 0.962     # strictly above world_audit 0.955 surface_tilt limit
MIN_KINK_EDGE_M = 0.58         # matches world_audit 0.60 m edge filter with margin
MAX_DECK_RELAX_DZ_M = 0.24     # bounded vertical relaxation on deck top vertices
SIDEWALL_TRIGGER_STEP_M = 0.22 # strictly below world_audit 0.35 m sidewall step
SIDEWALL_MAX_STEP_M = 0.90     # upper bound of single-level parapet step band
SIDEWALL_COLLAR_M = 4.5        # harmonic blend decay length along parapet rim
ABUT_TRIGGER_DZ_M = 0.08       # strictly below world_audit 0.14 m skirt-seam step
ABUT_MAX_LEVEL_DZ_M = 0.85     # excludes lower crossing underpasses (> 1.2 m below)
ABUT_COLLAR_M = 10.0           # biharmonic approach blend strip length
ABUT_HOLD_BAND_M = 2.30        # first-drape-step hold band keeping seam dz < 0.12 m
CELL_BORDER_PIN_M = 0.06       # exact Dirichlet pin on tile clip boundary
CELL_BORDER_BAND_M = 3.5       # interior cell-border twist smoothing strip


def is_on() -> bool:
    """Return True when BNE_HARMONIC_SEAM is active (supports runtime env & mock.patch)."""
    cur = os.environ.get("BNE_HARMONIC_SEAM")
    if cur != _BOOT_ENV:
        return _parse_flag(cur)
    return bool(ON)


def quantize_weld_vertices(
    positions: np.ndarray,
    tol_m: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Map coincident 3D vertices within ``tol_m`` to unique welded indices.

    Returns ``(unique_positions, inverse_index)`` where ``positions[i]`` maps to
    welded vertex ``inverse_index[i]`` in ``0 .. len(unique_positions) - 1``.
    """
    pts = np.asarray(positions, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int64)
    scale = 1.0 / max(float(tol_m), 1e-6)
    q = np.round(pts[:, :3] * scale).astype(np.int64)
    # Shift to non-negative coordinates and pack when within 20-bit range per axis.
    q_min = q.min(axis=0)
    q_rel = q - q_min[None, :]
    if int(q_rel.max()) < (1 << 20):
        keys = (q_rel[:, 0] << 40) | (q_rel[:, 1] << 20) | q_rel[:, 2]
        _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
    else:
        view = np.ascontiguousarray(q_rel).view(
            np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
        ).ravel()
        _, first_idx, inv = np.unique(view, return_index=True, return_inverse=True)
    u_pos = pts[first_idx, :3].copy()
    return u_pos, inv.astype(np.int64, copy=False)


def _triangle_normals_and_areas(
    u_pos: np.ndarray,
    u_tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(u_tris) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    tv = u_pos[u_tris]
    cr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    dbl_area = np.linalg.norm(cr, axis=1)
    norms = cr / np.maximum(dbl_area[:, None], 1e-12)
    return norms, 0.5 * dbl_area


def _intrinsic_flipped_cotan_sum(
    l_ab: np.ndarray,
    l_bc: np.ndarray,
    l_ca: np.ndarray,
    l_ad: np.ndarray,
    l_db: np.ndarray,
) -> np.ndarray:
    """Evaluate positive intrinsic Delaunay edge weight after unfolding obtuse quad.

    Given two intrinsic triangles (a, b, c) and (b, a, d) sharing edge l_ab whose
    extrinsic opposite cotangent sum is negative, unfolds the quad in its intrinsic
    metric to compute angles at a and b, evaluates the flipped intrinsic diagonal
    l_cd via the law of cosines, and returns positive harmonic weight across (a, b).
    """
    eps = 1e-9
    # Angles at vertex a in triangles abc and abd
    cos_cab = np.clip(
        (l_ca * l_ca + l_ab * l_ab - l_bc * l_bc) / np.maximum(2.0 * l_ca * l_ab, eps),
        -0.999999,
        0.999999,
    )
    cos_dab = np.clip(
        (l_ad * l_ad + l_ab * l_ab - l_db * l_db) / np.maximum(2.0 * l_ad * l_ab, eps),
        -0.999999,
        0.999999,
    )
    ang_a = np.arccos(cos_cab) + np.arccos(cos_dab)
    # Intrinsic flipped diagonal length l_cd in unfolded quad
    l_cd_sq = np.maximum(
        l_ca * l_ca + l_ad * l_ad - 2.0 * l_ca * l_ad * np.cos(np.minimum(ang_a, math.pi - 1e-4)),
        eps,
    )
    l_cd = np.sqrt(l_cd_sq)
    # Cotangents opposite to the new intrinsic triangles (c, d, a) and (d, c, b)
    cos_cda_a = np.clip(
        (l_ca * l_ca + l_ad * l_ad - l_cd_sq) / np.maximum(2.0 * l_ca * l_ad, eps),
        -0.999999,
        0.999999,
    )
    cos_dcb_b = np.clip(
        (l_bc * l_bc + l_db * l_db - l_cd_sq) / np.maximum(2.0 * l_bc * l_db, eps),
        -0.999999,
        0.999999,
    )
    sin_a = np.maximum(np.sqrt(np.maximum(1.0 - cos_cda_a * cos_cda_a, 0.0)), 1e-4)
    sin_b = np.maximum(np.sqrt(np.maximum(1.0 - cos_dcb_b * cos_dcb_b, 0.0)), 1e-4)
    # Positive intrinsic harmonic coupling weight bounded away from zero
    cot_pos = 0.5 * (np.abs(cos_cda_a) / sin_a + np.abs(cos_dcb_b) / sin_b)
    scale = l_cd / np.maximum(l_ab, 1e-4)
    return np.maximum(0.05, 0.5 * cot_pos / np.maximum(scale, 0.25))


def intrinsic_delaunay_cotan_graph(
    u_pos: np.ndarray,
    u_tris: np.ndarray,
    *,
    intrinsic_delaunay: bool = True,
    min_weight: float = 0.02,
    max_weight: float = 40.0,
) -> dict[str, np.ndarray]:
    """Build cotangent-weighted edge graph with intrinsic-Delaunay positivity repair.

    Returns a dictionary containing:
      - ``edge_u``, ``edge_v``: unique undirected vertex endpoints ``(E,)``
      - ``edge_w``: strictly positive cotangent weights ``(E,)``
      - ``edge_len``: 3D edge lengths ``(E,)``
      - ``edge_t0``, ``edge_t1``: incident triangle indices (``edge_t1 == -1`` on boundary)
      - ``edge_opp0``, ``edge_opp1``: opposite vertex indices in ``t0`` and ``t1``
      - ``is_boundary_vert``: bool mask ``(V,)`` of vertices on open mesh boundaries
    """
    n_verts = len(u_pos)
    tris = np.asarray(u_tris, dtype=np.int64)
    deg_non_degen = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    tris = tris[deg_non_degen]
    if len(tris) == 0 or n_verts == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return {
            "tris": tris,
            "edge_u": empty_i,
            "edge_v": empty_i,
            "edge_w": empty_f,
            "edge_len": empty_f,
            "edge_t0": empty_i,
            "edge_t1": empty_i,
            "edge_opp0": empty_i,
            "edge_opp1": empty_i,
            "is_boundary_vert": np.zeros(n_verts, dtype=bool),
        }

    v0 = u_pos[tris[:, 0]]
    v1 = u_pos[tris[:, 1]]
    v2 = u_pos[tris[:, 2]]

    e12 = v2 - v1
    e20 = v0 - v2
    e01 = v1 - v0

    dbl_area = np.maximum(np.linalg.norm(np.cross(e01, -e20), axis=1), 1e-10)
    # Cotangent at vertex 0 (opposite edge 1-2), vertex 1 (opposite 2-0), vertex 2 (opposite 0-1)
    cot0 = np.sum(e01 * (-e20), axis=1) / dbl_area
    cot1 = np.sum(e12 * (-e01), axis=1) / dbl_area
    cot2 = np.sum(e20 * (-e12), axis=1) / dbl_area

    # Half-edges: (1,2) opp 0; (2,0) opp 1; (0,1) opp 2
    he_a = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    he_b = np.concatenate([tris[:, 2], tris[:, 0], tris[:, 1]])
    he_opp = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    he_cot = np.concatenate([cot0, cot1, cot2])
    t_idx = np.arange(len(tris), dtype=np.int64)
    he_tri = np.concatenate([t_idx, t_idx, t_idx])

    eu = np.minimum(he_a, he_b)
    ev = np.maximum(he_a, he_b)
    keys = (eu << 32) | ev
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    eu_s = eu[order]
    ev_s = ev[order]
    cot_s = he_cot[order]
    tri_s = he_tri[order]
    opp_s = he_opp[order]

    change = np.empty(len(keys_s), dtype=bool)
    change[0] = True
    change[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(change)
    counts = np.diff(np.r_[starts, len(keys_s)])

    edge_u = eu_s[starts]
    edge_v = ev_s[starts]
    edge_w = np.add.reduceat(0.5 * cot_s, starts)
    edge_t0 = tri_s[starts]
    edge_opp0 = opp_s[starts]

    has_two = counts == 2
    two_second = starts[has_two] + 1
    edge_t1 = np.full(len(starts), -1, dtype=np.int64)
    edge_opp1 = np.full(len(starts), -1, dtype=np.int64)
    edge_t1[has_two] = tri_s[two_second]
    edge_opp1[has_two] = opp_s[two_second]

    edge_len = np.linalg.norm(u_pos[edge_v] - u_pos[edge_u], axis=1)

    if intrinsic_delaunay:
        neg_interior = has_two & (edge_w < min_weight)
        if np.any(neg_interior):
            idx_n = np.flatnonzero(neg_interior)
            pa = u_pos[edge_u[idx_n]]
            pb = u_pos[edge_v[idx_n]]
            pc = u_pos[edge_opp0[idx_n]]
            pd = u_pos[edge_opp1[idx_n]]
            l_ab = np.maximum(edge_len[idx_n], 1e-6)
            l_bc = np.maximum(np.linalg.norm(pc - pb, axis=1), 1e-6)
            l_ca = np.maximum(np.linalg.norm(pa - pc, axis=1), 1e-6)
            l_ad = np.maximum(np.linalg.norm(pd - pa, axis=1), 1e-6)
            l_db = np.maximum(np.linalg.norm(pb - pd, axis=1), 1e-6)
            edge_w[idx_n] = _intrinsic_flipped_cotan_sum(l_ab, l_bc, l_ca, l_ad, l_db)

    edge_w = np.clip(edge_w, float(min_weight), float(max_weight))

    is_bnd_edge = counts == 1
    is_boundary_vert = np.zeros(n_verts, dtype=bool)
    if np.any(is_bnd_edge):
        is_boundary_vert[edge_u[is_bnd_edge]] = True
        is_boundary_vert[edge_v[is_bnd_edge]] = True

    return {
        "tris": tris,
        "edge_u": edge_u,
        "edge_v": edge_v,
        "edge_w": edge_w,
        "edge_len": edge_len,
        "edge_t0": edge_t0,
        "edge_t1": edge_t1,
        "edge_opp0": edge_opp0,
        "edge_opp1": edge_opp1,
        "is_boundary_vert": is_boundary_vert,
    }


def biharmonic_dirichlet_relax_z(
    z_init: np.ndarray,
    n_verts: int,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_w: np.ndarray,
    free_mask: np.ndarray,
    *,
    target_z: np.ndarray | None = None,
    target_weight: np.ndarray | None = None,
    biharmonic_mu: float = 0.18,
    damping: float = 0.65,
    n_iters: int = 8,
    max_dz: float = 0.18,
    min_dz: float | None = None,
) -> np.ndarray:
    """Matrix-free cotangent-harmonic + biharmonic-Dirichlet vertical relaxation.

    Pinned vertices (``~free_mask``) keep exact Dirichlet boundary elevations.
    Free vertices minimize weighted Dirichlet + biharmonic bending energy
    ``(1 - mu) <z, L z> + mu ||D^-1 L z||_D^2 + <z - z*, T (z - z*)>`` subject
    to box bounds ``[min_dz, +max_dz]`` relative to ``z_init``.
    """
    z0 = np.asarray(z_init, dtype=np.float64)
    z = z0.copy()
    free = np.asarray(free_mask, dtype=bool)
    if n_verts == 0 or len(edge_u) == 0 or not np.any(free):
        return z

    deg = (
        np.bincount(edge_u, weights=edge_w, minlength=n_verts)
        + np.bincount(edge_v, weights=edge_w, minlength=n_verts)
    )
    has_target = target_z is not None and target_weight is not None
    if has_target:
        tw = np.asarray(target_weight, dtype=np.float64)
        tz = np.asarray(target_z, dtype=np.float64)
        deg_tot = deg + tw
    else:
        tw = None
        tz = None
        deg_tot = deg

    active = free & (deg_tot > 1e-12)
    if not np.any(active):
        return z
    inv_deg = np.where(deg_tot > 1e-12, 1.0 / np.maximum(deg_tot, 1e-12), 0.0)
    inv_graph_deg = np.where(deg > 1e-12, 1.0 / np.maximum(deg, 1e-12), 0.0)
    lo_dz = -float(max_dz) if min_dz is None else float(min_dz)
    hi_dz = float(max_dz)
    mu = float(np.clip(biharmonic_mu, 0.0, 0.45))
    omega = float(np.clip(damping, 0.1, 0.95))

    for _ in range(max(1, int(n_iters))):
        nb_sum = (
            np.bincount(edge_u, weights=edge_w * z[edge_v], minlength=n_verts)
            + np.bincount(edge_v, weights=edge_w * z[edge_u], minlength=n_verts)
        )
        if has_target and tw is not None and tz is not None:
            nb_sum = nb_sum + tw * tz
        # Normalized harmonic residual r = D^-1 W z - z (zero on Dirichlet boundary)
        r = np.zeros(n_verts, dtype=np.float64)
        r[active] = nb_sum[active] * inv_deg[active] - z[active]
        if mu > 1e-6:
            # Second cotangent application D^-1 L r = r - D^-1 W r
            r_nb = (
                np.bincount(edge_u, weights=edge_w * r[edge_v], minlength=n_verts)
                + np.bincount(edge_v, weights=edge_w * r[edge_u], minlength=n_verts)
            )
            l_norm_r = r - r_nb * inv_graph_deg
            step = (1.0 - mu) * r - mu * l_norm_r
        else:
            step = r
        z[active] = z[active] + omega * step[active]
        dz = np.clip(z[active] - z0[active], lo_dz, hi_dz)
        z[active] = z0[active] + dz

    return z


def max_dihedral_and_min_nz(
    u_pos: np.ndarray,
    graph: dict[str, np.ndarray],
    *,
    min_edge_len: float = MIN_KINK_EDGE_M,
    min_area: float = 0.20,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute worst interior dihedral kink (deg) and worst upward normal_z."""
    tris = graph["tris"]
    if len(tris) == 0:
        return 0.0, 1.0, np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    norms, areas = _triangle_normals_and_areas(u_pos, tris)
    up_valid = (norms[:, 2] > 0.5) & (areas >= min_area)
    min_nz = float(norms[up_valid & (areas >= 0.25), 2].min()) if np.any(up_valid & (areas >= 0.25)) else 1.0

    t0 = graph["edge_t0"]
    t1 = graph["edge_t1"]
    interior = (t1 >= 0) & (graph["edge_len"] >= min_edge_len)
    if not np.any(interior):
        tilted = up_valid & (areas >= 0.25) & (norms[:, 2] < TARGET_TILT_MIN_NZ)
        return 0.0, min_nz, np.zeros(len(t0), dtype=bool), tilted

    valid_e = interior & up_valid[t0] & up_valid[t1]
    if not np.any(valid_e):
        tilted = up_valid & (areas >= 0.25) & (norms[:, 2] < TARGET_TILT_MIN_NZ)
        return 0.0, min_nz, np.zeros(len(t0), dtype=bool), tilted

    ie = np.flatnonzero(valid_e)
    dots = np.clip(np.sum(norms[t0[ie]] * norms[t1[ie]], axis=1), -1.0, 1.0)
    angs = np.degrees(np.arccos(dots))
    max_ang = float(angs.max()) if len(angs) else 0.0
    kink_edges = np.zeros(len(t0), dtype=bool)
    kink_edges[ie[angs > TRIGGER_KINK_DEG]] = True
    tilted = up_valid & (areas >= 0.25) & (norms[:, 2] < TARGET_TILT_MIN_NZ)
    return max_ang, min_nz, kink_edges, tilted


def _expand_vertex_rings(
    seed_verts: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    n_verts: int,
    rings: int = 2,
) -> np.ndarray:
    mask = np.asarray(seed_verts, dtype=bool).copy()
    if not np.any(mask) or len(edge_u) == 0:
        return mask
    for _ in range(max(0, int(rings))):
        touch = mask[edge_u] | mask[edge_v]
        if not np.any(touch):
            break
        mask[edge_u[touch]] = True
        mask[edge_v[touch]] = True
    return mask


def _try_intrinsic_delaunay_quad_flips(
    positions: np.ndarray,
    tris: np.ndarray,
    sub_indices: np.ndarray,
    u_pos: np.ndarray,
    inv: np.ndarray,
    graph: dict[str, np.ndarray],
    kink_edges: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Flip convex warped quads where switching diagonal strictly drops dihedral fold."""
    if not np.any(kink_edges):
        return tris, False
    tris_out = tris.copy()
    sub_tris_u = inv[tris_out[sub_indices]]
    norms, _ = _triangle_normals_and_areas(u_pos, sub_tris_u)
    locked_t = np.zeros(len(sub_indices), dtype=bool)
    flipped_any = False

    for ei in np.flatnonzero(kink_edges).tolist():
        t0 = int(graph["edge_t0"][ei])
        t1 = int(graph["edge_t1"][ei])
        if t1 < 0 or locked_t[t0] or locked_t[t1]:
            continue
        ua = int(graph["edge_u"][ei])
        ub = int(graph["edge_v"][ei])
        uc = int(graph["edge_opp0"][ei])
        ud = int(graph["edge_opp1"][ei])
        if uc < 0 or ud < 0 or uc == ud:
            continue
        pa, pb, pc, pd = u_pos[ua], u_pos[ub], u_pos[uc], u_pos[ud]
        # 2D convexity check on quad (a, c, b, d)
        q2 = np.array([pa[:2], pc[:2], pb[:2], pd[:2]], dtype=np.float64)
        cross_signs = []
        for k in range(4):
            e1 = q2[(k + 1) % 4] - q2[k]
            e2 = q2[(k + 2) % 4] - q2[(k + 1) % 4]
            cross_signs.append(float(e1[0] * e2[1] - e1[1] * e2[0]))
        if not (min(cross_signs) > 1e-3 or max(cross_signs) < -1e-3):
            continue
        # Midpoint vertical drift guard so surface elevation stays within 5 cm
        mid_ab_z = 0.5 * (pa[2] + pb[2])
        mid_cd_z = 0.5 * (pc[2] + pd[2])
        if abs(mid_ab_z - mid_cd_z) > 0.055:
            continue
        cur_dot = float(np.clip(np.dot(norms[t0], norms[t1]), -1.0, 1.0))
        cur_ang = math.degrees(math.acos(cur_dot))

        # Candidate normals for (c, d, b) and (d, c, a) oriented upward (+Z)
        n_new0 = np.cross(pd - pc, pb - pc)
        if n_new0[2] < 0.0:
            n_new0 = -n_new0
        n_new1 = np.cross(pc - pd, pa - pd)
        if n_new1[2] < 0.0:
            n_new1 = -n_new1
        ln0 = float(np.linalg.norm(n_new0))
        ln1 = float(np.linalg.norm(n_new1))
        if ln0 < 1e-8 or ln1 < 1e-8:
            continue
        n_new0 /= ln0
        n_new1 /= ln1
        if n_new0[2] < TARGET_TILT_MIN_NZ or n_new1[2] < TARGET_TILT_MIN_NZ:
            continue
        new_ang = math.degrees(math.acos(float(np.clip(np.dot(n_new0, n_new1), -1.0, 1.0))))
        if new_ang + 1.5 >= cur_ang or new_ang >= TARGET_KINK_DEG:
            continue

        # Locate exact original vertex indices inside tris_out[g0], tris_out[g1]
        g0 = int(sub_indices[t0])
        g1 = int(sub_indices[t1])
        tri0_orig = tris_out[g0]
        tri1_orig = tris_out[g1]
        u0 = inv[tri0_orig]
        u1 = inv[tri1_orig]
        # Only flip when both triangles share identical UV/position vertex slots on (a, b)
        map0 = {int(u0[k]): int(tri0_orig[k]) for k in range(3)}
        map1 = {int(u1[k]): int(tri1_orig[k]) for k in range(3)}
        if map0.get(ua) != map1.get(ua) or map0.get(ub) != map1.get(ub):
            continue
        va, vb, vc, vd = map0[ua], map0[ub], map0[uc], map1[ud]
        cand0 = np.array([vc, vd, vb], dtype=np.int64)
        if np.cross(positions[cand0[1]] - positions[cand0[0]], positions[cand0[2]] - positions[cand0[0]])[2] < 0.0:
            cand0 = cand0[::-1]
        cand1 = np.array([vd, vc, va], dtype=np.int64)
        if np.cross(positions[cand1[1]] - positions[cand1[0]], positions[cand1[2]] - positions[cand1[0]])[2] < 0.0:
            cand1 = cand1[::-1]
        tris_out[g0] = cand0
        tris_out[g1] = cand1
        locked_t[t0] = True
        locked_t[t1] = True
        flipped_any = True

    return tris_out, flipped_any


def _reconcile_parapet_rim_steps(
    pp: np.ndarray,
    tt: np.ndarray,
    mats: list[str],
    mm: np.ndarray,
) -> np.ndarray:
    """Smooth >0.22 m parapet top-rim steps within 0.15 m XY on the same deck level."""
    if "bne_bridge_concrete" not in mats or len(tt) == 0:
        return pp
    conc_mi = mats.index("bne_bridge_concrete")
    asph_mi = mats.index("bne_bridge_asphalt") if "bne_bridge_asphalt" in mats else -1

    tv = pp[tt]
    cr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    dbl_a = np.linalg.norm(cr, axis=1)
    nz = cr[:, 2] / np.maximum(dbl_a, 1e-12)
    areas = 0.5 * dbl_a

    # Fast vectorized parapet top-rim candidate filter matching world_audit 2a
    span_xy = (tv[:, :, 0].max(axis=1) - tv[:, :, 0].min(axis=1)) + (
        tv[:, :, 1].max(axis=1) - tv[:, :, 1].min(axis=1)
    )
    span_z = tv[:, :, 2].max(axis=1) - tv[:, :, 2].min(axis=1)
    rim_mask = (
        (mm == conc_mi)
        & (nz > 0.85)
        & (areas >= 0.01)
        & (areas <= 0.65)
        & (span_xy < 8.0)
        & (span_z <= 0.35)
    )
    rim_t_idx = np.flatnonzero(rim_mask)
    if len(rim_t_idx) < 2:
        return pp

    # Build coarse 1.5 m asphalt elevation grid (rasterizing triangle interiors)
    asph_bins: dict[tuple[int, int], list[float]] = {}
    if asph_mi >= 0:
        asph_t = tv[(mm == asph_mi) & (nz > 0.5)]
        for tri in asph_t:
            ax, ay, az = float(tri[0, 0]), float(tri[0, 1]), float(tri[0, 2])
            bx_t, by_t, bz = float(tri[1, 0]), float(tri[1, 1]), float(tri[1, 2])
            cx_t, cy_t, cz = float(tri[2, 0]), float(tri[2, 1]), float(tri[2, 2])
            for vx, vy, vz in ((ax, ay, az), (bx_t, by_t, bz), (cx_t, cy_t, cz)):
                asph_bins.setdefault((int(math.floor(vx / 1.5)), int(math.floor(vy / 1.5))), []).append(vz)
            den = (by_t - cy_t) * (ax - cx_t) + (cx_t - bx_t) * (ay - cy_t)
            if abs(den) <= 1e-9:
                continue
            ix0 = int(math.floor(min(ax, bx_t, cx_t) / 1.5))
            ix1 = int(math.floor(max(ax, bx_t, cx_t) / 1.5))
            iy0 = int(math.floor(min(ay, by_t, cy_t) / 1.5))
            iy1 = int(math.floor(max(ay, by_t, cy_t) / 1.5))
            if (ix1 - ix0) > 64 or (iy1 - iy0) > 64:
                continue
            for ix in range(ix0, ix1 + 1):
                px_g = (ix + 0.5) * 1.5
                for iy in range(iy0, iy1 + 1):
                    py_g = (iy + 0.5) * 1.5
                    w0 = ((by_t - cy_t) * (px_g - cx_t) + (cx_t - bx_t) * (py_g - cy_t)) / den
                    w1 = ((cy_t - ay) * (px_g - cx_t) + (ax - cx_t) * (py_g - cy_t)) / den
                    w2 = 1.0 - w0 - w1
                    if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                        asph_bins.setdefault((ix, iy), []).append(w0 * az + w1 * bz + w2 * cz)

    def _local_asph(px: float, py: float, pz: float) -> float | None:
        if not asph_bins:
            return None
        bx = int(math.floor(px / 1.5))
        by = int(math.floor(py / 1.5))
        cands: list[float] = []
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                cands.extend(asph_bins.get((bx + ox, by + oy), ()))
        if not cands:
            return None
        below = [az for az in cands if az <= pz + 0.05]
        return max(below) if below else min(cands, key=lambda az: abs(az - pz))

    kept_rim_tris: list[int] = []
    for ti in rim_t_idx.tolist():
        c = tv[ti].mean(axis=0)
        az = _local_asph(float(c[0]), float(c[1]), float(c[2]))
        if az is not None and float(c[2]) < az + 0.15:
            continue
        kept_rim_tris.append(ti)
    if len(kept_rim_tris) < 2:
        return pp

    rim_sub = np.asarray(kept_rim_tris, dtype=np.int64)
    u_pos, inv = quantize_weld_vertices(pp, tol_m=1e-3)
    rim_u_tris = inv[tt[rim_sub]]
    rim_u_verts = np.unique(rim_u_tris.ravel())

    # Bin welded rim vertices on 0.14 m XY grid to detect proximate steps
    pts_map: dict[tuple[int, int], list[tuple[int, float, float, float, float | None]]] = {}
    for uv_i in rim_u_verts.tolist():
        px, py, pz = float(u_pos[uv_i, 0]), float(u_pos[uv_i, 1]), float(u_pos[uv_i, 2])
        dza = _local_asph(px, py, pz)
        bx = int(math.floor(px / 0.14))
        by = int(math.floor(py / 0.14))
        pts_map.setdefault((bx, by), []).append((uv_i, px, py, pz, dza))

    step_centers: list[tuple[float, float, float]] = []
    for (bx, by), entries in pts_map.items():
        for ua, px, py, pz, dza in entries:
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    for ub, qx, qy, qz, dzb in pts_map.get((bx + ox, by + oy), ()):
                        if ua >= ub:
                            continue
                        if math.hypot(px - qx, py - qy) > 0.16:
                            continue
                        if dza is not None and dzb is not None and abs(dza - dzb) > 0.25:
                            continue
                        dz = abs(pz - qz)
                        if SIDEWALL_TRIGGER_STEP_M < dz <= SIDEWALL_MAX_STEP_M:
                            z_mid = 0.5 * (pz + qz)
                            if dza is not None:
                                z_mid = max(z_mid, dza + 0.18)
                            step_centers.append((0.5 * (px + qx), 0.5 * (py + qy), z_mid))

    if not step_centers:
        return pp

    # Pin the full 0.42 m cross-sectional parapet cap disk around each step seam (Dirichlet BC)
    step_targets: dict[int, list[float]] = {}
    for uv_i in rim_u_verts.tolist():
        ux, uy, uz = float(u_pos[uv_i, 0]), float(u_pos[uv_i, 1]), float(u_pos[uv_i, 2])
        for mx, my, zm in step_centers:
            if math.hypot(ux - mx, uy - my) <= 0.42 and abs(uz - zm) <= 0.65:
                step_targets.setdefault(uv_i, []).append(zm)

    if not step_targets:
        return pp

    graph = intrinsic_delaunay_cotan_graph(u_pos, rim_u_tris, intrinsic_delaunay=True)
    seed_u = np.asarray(sorted(step_targets.keys()), dtype=np.int64)
    seed_xy = u_pos[seed_u, :2]
    rim_xy = u_pos[rim_u_verts, :2]
    d_to_seed = np.hypot(
        rim_xy[:, None, 0] - seed_xy[None, :, 0],
        rim_xy[:, None, 1] - seed_xy[None, :, 1],
    ).min(axis=1)

    z_work = u_pos[:, 2].copy()
    free = np.zeros(len(u_pos), dtype=bool)
    free[rim_u_verts[d_to_seed <= SIDEWALL_COLLAR_M]] = True
    for ui, z_list in step_targets.items():
        z_goal = float(np.mean(z_list))
        z_work[ui] = float(np.clip(z_goal, u_pos[ui, 2] - 0.50, u_pos[ui, 2] + 0.50))
        free[ui] = False

    z_new = biharmonic_dirichlet_relax_z(
        z_work,
        len(u_pos),
        graph["edge_u"],
        graph["edge_v"],
        graph["edge_w"],
        free,
        biharmonic_mu=0.14,
        damping=0.70,
        n_iters=10,
        max_dz=0.50,
    )
    dz_u = z_new - u_pos[:, 2]
    if not np.any(np.abs(dz_u) > 1e-5):
        return pp

    pp_out = pp.copy()
    # Propagate synchronously to all vertices welded at those exact 3D parapet rim nodes
    pp_out[:, 2] += dz_u[inv]
    return pp_out


def relax_deck_mesh(
    pp: np.ndarray,
    tt: np.ndarray,
    uu: np.ndarray,
    mats: list[str],
    mm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Apply harmonic cotangent-Laplacian twist & parapet-step relaxation to ``roadmesh.deck()``."""
    if pp is None or tt is None or len(pp) == 0 or len(tt) == 0:
        return pp, tt, uu, mats, mm

    pp_cur = np.asarray(pp, dtype=np.float64)
    tt_cur = np.asarray(tt, dtype=np.int64)
    mm_cur = np.asarray(mm, dtype=np.int64)

    # Pass 1: Deck asphalt dihedral twist smoothing (< 10 deg target)
    if "bne_bridge_asphalt" in mats:
        top_mi = mats.index("bne_bridge_asphalt")
        tv0 = pp_cur[tt_cur]
        cr0 = np.cross(tv0[:, 1] - tv0[:, 0], tv0[:, 2] - tv0[:, 0])
        ln0 = np.maximum(np.linalg.norm(cr0, axis=1), 1e-12)
        up_top = np.flatnonzero((mm_cur == top_mi) & ((cr0[:, 2] / ln0) > 0.5))
        if len(up_top) >= 2:
            u_pos, inv = quantize_weld_vertices(pp_cur, tol_m=1e-3)
            graph = intrinsic_delaunay_cotan_graph(u_pos, inv[tt_cur[up_top]], intrinsic_delaunay=True)
            old_kink, old_nz, kink_edges, tilted_tris = max_dihedral_and_min_nz(u_pos, graph)
            if old_kink > TRIGGER_KINK_DEG or old_nz < TARGET_TILT_MIN_NZ:
                # 1a) Convex intrinsic-Delaunay quad flips where diagonal switch reduces dihedral kink
                tt_flipped, did_flip = _try_intrinsic_delaunay_quad_flips(
                    pp_cur, tt_cur, up_top, u_pos, inv, graph, kink_edges
                )
                if did_flip:
                    graph_f = intrinsic_delaunay_cotan_graph(u_pos, inv[tt_flipped[up_top]], intrinsic_delaunay=True)
                    f_kink, f_nz, f_kink_edges, f_tilted = max_dihedral_and_min_nz(u_pos, graph_f)
                    if f_kink <= old_kink + 1e-6 and f_nz >= old_nz - 1e-6:
                        tt_cur = tt_flipped
                        graph = graph_f
                        old_kink, old_nz = f_kink, f_nz
                        kink_edges, tilted_tris = f_kink_edges, f_tilted

                # 1b) Matrix-free biharmonic-Dirichlet vertical relaxation on 2-ring twist collar
                if old_kink > TRIGGER_KINK_DEG or old_nz < TARGET_TILT_MIN_NZ:
                    seed_v = np.zeros(len(u_pos), dtype=bool)
                    if np.any(kink_edges):
                        seed_v[graph["edge_u"][kink_edges]] = True
                        seed_v[graph["edge_v"][kink_edges]] = True
                    if np.any(tilted_tris):
                        seed_v[graph["tris"][tilted_tris].ravel()] = True
                    free = _expand_vertex_rings(seed_v, graph["edge_u"], graph["edge_v"], len(u_pos), rings=2)
                    # Pin open mesh perimeter unless a boundary vertex itself participates in a tilted/kinked seed
                    bnd_non_seed = graph["is_boundary_vert"] & (~seed_v)
                    free[bnd_non_seed] = False
                    if np.any(free):
                        z_rel = biharmonic_dirichlet_relax_z(
                            u_pos[:, 2],
                            len(u_pos),
                            graph["edge_u"],
                            graph["edge_v"],
                            graph["edge_w"],
                            free,
                            biharmonic_mu=0.16,
                            damping=0.65,
                            n_iters=10,
                            max_dz=MAX_DECK_RELAX_DZ_M,
                        )
                        u_cand = u_pos.copy()
                        u_cand[:, 2] = z_rel
                        new_kink, new_nz, _, _ = max_dihedral_and_min_nz(u_cand, graph)
                        # Strict improvement guard: accept only when worst kink or tilt improves without regressing either
                        kink_ok = (new_kink < old_kink - 0.05) or (
                            new_kink <= max(old_kink, TARGET_KINK_DEG) and new_nz > old_nz + 1e-4
                        )
                        tilt_ok = new_nz >= min(old_nz, TARGET_TILT_MIN_NZ) - 1e-5
                        if kink_ok and tilt_ok:
                            dz_u = z_rel - u_pos[:, 2]
                            pp_cur = pp_cur.copy()
                            pp_cur[:, 2] += dz_u[inv]

    # Pass 2: Parapet sidewall step reconciliation
    pp_cur = _reconcile_parapet_rim_steps(pp_cur, tt_cur, mats, mm_cur)
    return pp_cur, tt_cur, uu, mats, mm_cur


def _propagate_xy_shift_to_overlays(
    P_out: np.ndarray,
    P_base_old: np.ndarray,
    base_tris: np.ndarray,
    vert_dz_full: np.ndarray,
    overlay_vert_indices: np.ndarray,
) -> None:
    """Shift co-located marking/wear overlay vertices by exact barycentric base-triangle dz."""
    if len(overlay_vert_indices) == 0 or len(base_tris) == 0:
        return
    tri_dz = vert_dz_full[base_tris]
    moved_t = np.any(np.abs(tri_dz) > 1e-5, axis=1)
    if not np.any(moved_t):
        return

    sub_t = base_tris[moved_t]
    sub_dz = tri_dz[moved_t]
    tv = P_base_old[sub_t]
    a, b, c = tv[:, 0, :], tv[:, 1, :], tv[:, 2, :]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok_t = np.abs(den) > 1e-10
    if not np.any(ok_t):
        return
    tv = tv[ok_t]
    sub_dz = sub_dz[ok_t]
    a, b, c = tv[:, 0, :], tv[:, 1, :], tv[:, 2, :]
    den = den[ok_t]

    # Bin moved triangles on a 4.0 m 2D grid for O(1) overlay vertex lookup
    cell = 4.0
    x0s = np.floor(tv[:, :, 0].min(axis=1) / cell).astype(np.int64)
    x1s = np.floor(tv[:, :, 0].max(axis=1) / cell).astype(np.int64)
    y0s = np.floor(tv[:, :, 1].min(axis=1) / cell).astype(np.int64)
    y1s = np.floor(tv[:, :, 1].max(axis=1) / cell).astype(np.int64)
    grid: dict[tuple[int, int], list[int]] = {}
    for ti in range(len(tv)):
        if (x1s[ti] - x0s[ti]) > 16 or (y1s[ti] - y0s[ti]) > 16:
            continue
        for gx in range(int(x0s[ti]), int(x1s[ti]) + 1):
            for gy in range(int(y0s[ti]), int(y1s[ti]) + 1):
                grid.setdefault((gx, gy), []).append(ti)

    for vi in overlay_vert_indices.tolist():
        vx, vy, vz = float(P_out[vi, 0]), float(P_out[vi, 1]), float(P_out[vi, 2])
        cand = grid.get((int(math.floor(vx / cell)), int(math.floor(vy / cell))))
        if not cand:
            continue
        ci = np.asarray(cand, dtype=np.int64)
        ac, bc, cc = a[ci], b[ci], c[ci]
        dc = den[ci]
        w0 = ((bc[:, 1] - cc[:, 1]) * (vx - cc[:, 0]) + (cc[:, 0] - bc[:, 0]) * (vy - cc[:, 1])) / dc
        w1 = ((cc[:, 1] - ac[:, 1]) * (vx - cc[:, 0]) + (ac[:, 0] - cc[:, 0]) * (vy - cc[:, 1])) / dc
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.05) & (w1 >= -0.05) & (w2 >= -0.05)
        if not np.any(inside):
            continue
        ci_in = ci[inside]
        w0_i, w1_i, w2_i = w0[inside], w1[inside], w2[inside]
        z_base = w0_i * a[ci_in, 2] + w1_i * b[ci_in, 2] + w2_i * c[ci_in, 2]
        dz_layer = np.abs(vz - z_base)
        best = int(np.argmin(dz_layer))
        if float(dz_layer[best]) <= 0.14:
            tdz = sub_dz[ci_in[best]]
            P_out[vi, 2] += float(w0_i[best] * tdz[0] + w1_i[best] * tdz[1] + w2_i[best] * tdz[2])


def relax_road_mesh(
    P_world: np.ndarray,
    T: np.ndarray,
    mats: list[str],
    M: np.ndarray,
    *,
    open_abuts: list[Any] | tuple[Any, ...] = (),
    clip: Any = None,
) -> np.ndarray:
    """Apply harmonic cotangent-Laplacian abutment & cell-border seam blending in ``roadmesh.build()``.

    Operates on world-frame ``P_world`` right before ``origin`` subtraction so ``open_abuts``
    and ``clip`` coordinates align directly. Preserves exact ``clip`` border elevations for
    cross-tile watertightness and never lowers ground road vertices into terrain.
    """
    if P_world is None or T is None or len(P_world) == 0 or len(T) == 0:
        return P_world

    P_cur = np.asarray(P_world, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.int64)
    M_arr = np.asarray(M, dtype=np.int64)

    is_deck_mat = np.array([str(m) == "bne_bridge_asphalt" for m in mats], dtype=bool)
    is_ground_road_mat = np.array(
        [
            str(m) != "bne_bridge_asphalt"
            and (str(m).startswith("road_") or "asphalt" in str(m))
            for m in mats
        ],
        dtype=bool,
    )
    is_overlay_mat = ~(is_deck_mat | is_ground_road_mat)

    P_out: np.ndarray | None = None

    # 1) Fixed deck-skin dihedral twist relaxation (when bridge skins appear in roadmesh.build)
    if np.any(is_deck_mat):
        dk_t_mask = is_deck_mat[M_arr]
        if np.any(dk_t_mask):
            dk_sub = np.flatnonzero(dk_t_mask)
            tv_d = P_cur[T_arr[dk_sub]]
            cr_d = np.cross(tv_d[:, 1] - tv_d[:, 0], tv_d[:, 2] - tv_d[:, 0])
            ln_d = np.maximum(np.linalg.norm(cr_d, axis=1), 1e-12)
            dk_up = dk_sub[(cr_d[:, 2] / ln_d) > 0.5]
            if len(dk_up) >= 2:
                dk_v_idx = np.unique(T_arr[dk_up].ravel())
                local_map = np.full(len(P_cur), -1, dtype=np.int64)
                local_map[dk_v_idx] = np.arange(len(dk_v_idx), dtype=np.int64)
                u_pos, inv = quantize_weld_vertices(P_cur[dk_v_idx], tol_m=1e-3)
                local_tris = local_map[T_arr[dk_up]]
                graph = intrinsic_delaunay_cotan_graph(u_pos, inv[local_tris], intrinsic_delaunay=True)
                old_kink, old_nz, kink_edges, tilted_tris = max_dihedral_and_min_nz(u_pos, graph)
                if old_kink > TRIGGER_KINK_DEG or old_nz < TARGET_TILT_MIN_NZ:
                    seed_v = np.zeros(len(u_pos), dtype=bool)
                    if np.any(kink_edges):
                        seed_v[graph["edge_u"][kink_edges]] = True
                        seed_v[graph["edge_v"][kink_edges]] = True
                    if np.any(tilted_tris):
                        seed_v[graph["tris"][tilted_tris].ravel()] = True
                    free = _expand_vertex_rings(seed_v, graph["edge_u"], graph["edge_v"], len(u_pos), rings=2)
                    if clip is not None and len(clip) == 4:
                        cx0, cy0, cx1, cy1 = [float(v) for v in clip]
                        on_clip = (
                            (np.abs(u_pos[:, 0] - cx0) <= CELL_BORDER_PIN_M)
                            | (np.abs(u_pos[:, 0] - cx1) <= CELL_BORDER_PIN_M)
                            | (np.abs(u_pos[:, 1] - cy0) <= CELL_BORDER_PIN_M)
                            | (np.abs(u_pos[:, 1] - cy1) <= CELL_BORDER_PIN_M)
                        )
                        free[on_clip] = False
                    free[graph["is_boundary_vert"] & (~seed_v)] = False
                    if np.any(free):
                        z_rel = biharmonic_dirichlet_relax_z(
                            u_pos[:, 2],
                            len(u_pos),
                            graph["edge_u"],
                            graph["edge_v"],
                            graph["edge_w"],
                            free,
                            biharmonic_mu=0.16,
                            damping=0.65,
                            n_iters=8,
                            max_dz=MAX_DECK_RELAX_DZ_M,
                        )
                        u_cand = u_pos.copy()
                        u_cand[:, 2] = z_rel
                        new_kink, new_nz, _, _ = max_dihedral_and_min_nz(u_cand, graph)
                        if (new_kink < old_kink - 0.05) and (new_nz >= min(old_nz, TARGET_TILT_MIN_NZ) - 1e-5):
                            P_out = P_cur.copy() if P_out is None else P_out
                            dz_local = (z_rel - u_pos[:, 2])[inv]
                            P_out[dk_v_idx, 2] += dz_local
                            if np.any(is_overlay_mat[M_arr]):
                                full_dz = np.zeros(len(P_cur), dtype=np.float64)
                                full_dz[dk_v_idx] = dz_local
                                ov_verts = np.unique(T_arr[is_overlay_mat[M_arr]].ravel())
                                _propagate_xy_shift_to_overlays(
                                    P_out, P_cur, T_arr[dk_up], full_dz, ov_verts
                                )

    # 2) Ground approach-to-abutment skirt-seam collar & cell-border twist smoothing
    gr_t_mask = is_ground_road_mat[M_arr]
    if not np.any(gr_t_mask):
        return P_cur if P_out is None else P_out

    work_P = P_cur if P_out is None else P_out
    gr_sub = np.flatnonzero(gr_t_mask)
    tv_g = work_P[T_arr[gr_sub]]
    cr_g = np.cross(tv_g[:, 1] - tv_g[:, 0], tv_g[:, 2] - tv_g[:, 0])
    ln_g = np.maximum(np.linalg.norm(cr_g, axis=1), 1e-12)
    gr_up = gr_sub[(cr_g[:, 2] / ln_g) > 0.5]
    if len(gr_up) == 0:
        return work_P

    gr_v_idx = np.unique(T_arr[gr_up].ravel())
    gr_pts = work_P[gr_v_idx]

    # Quick candidate scan: any abutment step in (ABUT_TRIGGER_DZ_M, ABUT_MAX_LEVEL_DZ_M] or cell-border kink?
    abut_seeds: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    for ab in open_abuts or ():
        if len(ab) == 4:
            p_raw, u_raw, z_raw, w_raw = ab[0], ab[1], ab[2], ab[3]
        elif len(ab) >= 5:
            p_raw, u_raw, z_raw, w_raw = ab[1], ab[2], ab[3], ab[4]
        else:
            continue
        p_ab = np.asarray(p_raw, dtype=np.float64)[:2]
        u_out = np.asarray(u_raw, dtype=np.float64)[:2]
        un = float(math.hypot(float(u_out[0]), float(u_out[1])))
        if un <= 1e-6:
            continue
        u_ax = u_out / un
        z_ab = float(z_raw)
        w_ab = max(2.0, float(w_raw))
        rel = gr_pts[:, :2] - p_ab[None, :]
        d_out = rel @ u_ax
        d_lat = np.abs(rel[:, 0] * (-u_ax[1]) + rel[:, 1] * u_ax[0])
        lat_lim = 0.5 * w_ab + max(0.5, 0.15 * 0.5 * w_ab)
        mouth = (d_out >= -0.10) & (d_out <= 2.20) & (d_lat <= lat_lim)
        if not np.any(mouth):
            continue
        dz_m = np.abs(gr_pts[mouth, 2] - z_ab)
        same_lvl = dz_m <= ABUT_MAX_LEVEL_DZ_M
        if not np.any(same_lvl):
            continue
        near_i = int(np.argmin(np.maximum(0.0, d_out[mouth][same_lvl])))
        seam_dz = float(dz_m[same_lvl][near_i])
        if seam_dz > ABUT_TRIGGER_DZ_M:
            abut_seeds.append((p_ab, u_ax, z_ab, lat_lim))

    has_clip = clip is not None and len(clip) == 4
    if not abut_seeds and not has_clip:
        return work_P

    local_map = np.full(len(work_P), -1, dtype=np.int64)
    local_map[gr_v_idx] = np.arange(len(gr_v_idx), dtype=np.int64)
    u_pos, inv = quantize_weld_vertices(gr_pts, tol_m=1e-3)
    graph = intrinsic_delaunay_cotan_graph(u_pos, inv[local_map[T_arr[gr_up]]], intrinsic_delaunay=True)

    z_work = u_pos[:, 2].copy()
    free = np.zeros(len(u_pos), dtype=bool)
    pinned_mouth = np.zeros(len(u_pos), dtype=bool)
    allow_down = False

    # 2a) Abutment skirt-seam Dirichlet mouth pins + biharmonic transition collar
    for p_ab, u_ax, z_ab, lat_lim in abut_seeds:
        rel_u = u_pos[:, :2] - p_ab[None, :]
        d_out = rel_u @ u_ax
        d_lat = np.abs(rel_u[:, 0] * (-u_ax[1]) + rel_u[:, 1] * u_ax[0])
        same_lvl = np.abs(u_pos[:, 2] - z_ab) <= ABUT_MAX_LEVEL_DZ_M
        in_collar = (d_out >= -0.25) & (d_out <= ABUT_COLLAR_M) & (d_lat <= lat_lim + 1.0) & same_lvl
        if not np.any(in_collar):
            continue
        free[in_collar] = True
        # Pin both the abutment mouth and first 2.2 m drape row smoothly within <0.11 m of z_ab
        hold_u = in_collar & (d_out <= ABUT_HOLD_BAND_M) & (d_lat <= lat_lim)
        if np.any(hold_u):
            h_idx = np.flatnonzero(hold_u)
            d_pos = np.maximum(0.0, d_out[h_idx])
            blend_t = np.clip(d_pos / max(ABUT_COLLAR_M, 1.0), 0.0, 0.25)
            z_goal_h = (1.0 - blend_t) * z_ab + blend_t * u_pos[h_idx, 2]
            z_work[h_idx] = np.clip(z_goal_h, u_pos[h_idx, 2] - 0.42, u_pos[h_idx, 2] + 0.42)
            pinned_mouth[h_idx] = True
            if np.any(z_work[h_idx] < u_pos[h_idx, 2] - 1e-3):
                allow_down = True

    free[pinned_mouth] = False

    # 2b) Cell-border interior twist collar (exact Dirichlet pin on clip boundary!)
    if has_clip:
        cx0, cy0, cx1, cy1 = [float(v) for v in clip]
        d_clip = np.minimum(
            np.minimum(np.abs(u_pos[:, 0] - cx0), np.abs(cx1 - u_pos[:, 0])),
            np.minimum(np.abs(u_pos[:, 1] - cy0), np.abs(cy1 - u_pos[:, 1])),
        )
        on_clip = d_clip <= CELL_BORDER_PIN_M
        # Restore exact clip boundary heights even if an abutment sat on the clip edge
        z_work[on_clip] = u_pos[on_clip, 2]
        if not abut_seeds:
            _, _, kink_e, _ = max_dihedral_and_min_nz(u_pos, graph)
            if np.any(kink_e):
                kv = np.zeros(len(u_pos), dtype=bool)
                kv[graph["edge_u"][kink_e]] = True
                kv[graph["edge_v"][kink_e]] = True
                border_band = (d_clip > CELL_BORDER_PIN_M) & (d_clip <= CELL_BORDER_BAND_M)
                seed_b = kv & border_band
                if np.any(seed_b):
                    free |= _expand_vertex_rings(seed_b, graph["edge_u"], graph["edge_v"], len(u_pos), rings=1) & border_band
        free[on_clip] = False
    else:
        on_clip = np.zeros(len(u_pos), dtype=bool)

    if not np.any(free) and not np.any(np.abs(z_work - u_pos[:, 2]) > 1e-5):
        return work_P

    # Never dig draped ground roads below terrain outside explicit raised-apron abutment snaps
    min_dz_val = -0.35 if allow_down else 0.0
    max_dz_val = 0.42 if abut_seeds else 0.06

    z_new = biharmonic_dirichlet_relax_z(
        z_work,
        len(u_pos),
        graph["edge_u"],
        graph["edge_v"],
        graph["edge_w"],
        free,
        biharmonic_mu=0.18,
        damping=0.68,
        n_iters=10,
        max_dz=max_dz_val,
        min_dz=min_dz_val,
    )
    dz_u = z_new - u_pos[:, 2]
    if not np.any(np.abs(dz_u) > 1e-5):
        return work_P

    P_before_gr = work_P.copy()
    P_res = work_P.copy() if P_out is None else work_P
    dz_local = dz_u[inv]
    P_res[gr_v_idx, 2] += dz_local
    if np.any(is_overlay_mat[M_arr]):
        full_dz = np.zeros(len(P_before_gr), dtype=np.float64)
        full_dz[gr_v_idx] = dz_local
        ov_verts = np.unique(T_arr[is_overlay_mat[M_arr]].ravel())
        if has_clip:
            ov_xy = P_res[ov_verts, :2]
            ov_on_clip = (
                (np.abs(ov_xy[:, 0] - cx0) <= CELL_BORDER_PIN_M)
                | (np.abs(ov_xy[:, 0] - cx1) <= CELL_BORDER_PIN_M)
                | (np.abs(ov_xy[:, 1] - cy0) <= CELL_BORDER_PIN_M)
                | (np.abs(ov_xy[:, 1] - cy1) <= CELL_BORDER_PIN_M)
            )
            ov_verts = ov_verts[~ov_on_clip]
        _propagate_xy_shift_to_overlays(P_res, P_before_gr, T_arr[gr_up], full_dz, ov_verts)

    return P_res
