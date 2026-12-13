"""Broad-phase 2D spatial sweep and CDAE deck/seam invariant enforcement (pure NumPy, < 3 ms/tile).

Gated behind BNE_CDAE_INVARIANTS=on (default off) so baseline tile output stays 100% unchanged when disabled.
"""

import math
import os
import numpy as np


def is_enabled():
    """Return True when BNE_CDAE_INVARIANTS is explicitly enabled."""
    return os.environ.get("BNE_CDAE_INVARIANTS", "off").strip().lower() in ("1", "on", "true", "yes")


class SpatialGrid2D:
    """Fast pure-NumPy 2D uniform-grid spatial index over upward 3D triangles."""

    __slots__ = (
        "cell_m",
        "inv_cell",
        "g_x0",
        "g_y0",
        "g_x1",
        "g_y1",
        "g_z0",
        "g_z1",
        "cells",
        "bc_y",
        "cb_x",
        "ca_y",
        "ac_x",
        "cx",
        "cy",
        "inv_den",
        "az",
        "bz",
        "cz",
        "n_tris",
    )

    def __init__(self, A, B, C, cell_m=4.0, pad=0.05):
        A = np.asarray(A, dtype=np.float64)
        B = np.asarray(B, dtype=np.float64)
        C = np.asarray(C, dtype=np.float64)
        self.cell_m = float(cell_m)
        self.inv_cell = 1.0 / max(self.cell_m, 1e-6)
        self.cells = {}
        if len(A) == 0:
            self.n_tris = 0
            self.g_x0 = self.g_y0 = self.g_z0 = 1.0
            self.g_x1 = self.g_y1 = self.g_z1 = -1.0
            empty = np.zeros(0, dtype=np.float64)
            self.bc_y = self.cb_x = self.ca_y = self.ac_x = empty
            self.cx = self.cy = self.inv_den = self.az = self.bz = self.cz = empty
            return
        bc_y = B[:, 1] - C[:, 1]
        cb_x = C[:, 0] - B[:, 0]
        ca_y = C[:, 1] - A[:, 1]
        ac_x = A[:, 0] - C[:, 0]
        den = bc_y * ac_x + cb_x * (A[:, 1] - C[:, 1])
        ok = (
            (np.abs(den) > 1e-12)
            & np.isfinite(A).all(axis=1)
            & np.isfinite(B).all(axis=1)
            & np.isfinite(C).all(axis=1)
        )
        if not ok.any():
            self.n_tris = 0
            self.g_x0 = self.g_y0 = self.g_z0 = 1.0
            self.g_x1 = self.g_y1 = self.g_z1 = -1.0
            empty = np.zeros(0, dtype=np.float64)
            self.bc_y = self.cb_x = self.ca_y = self.ac_x = empty
            self.cx = self.cy = self.inv_den = self.az = self.bz = self.cz = empty
            return
        if not ok.all():
            A, B, C = A[ok], B[ok], C[ok]
            bc_y, cb_x, ca_y, ac_x, den = bc_y[ok], cb_x[ok], ca_y[ok], ac_x[ok], den[ok]
        self.n_tris = len(A)
        self.bc_y = bc_y
        self.cb_x = cb_x
        self.ca_y = ca_y
        self.ac_x = ac_x
        self.cx = C[:, 0]
        self.cy = C[:, 1]
        self.inv_den = 1.0 / den
        self.az = A[:, 2]
        self.bz = B[:, 2]
        self.cz = C[:, 2]

        min_x = np.minimum(np.minimum(A[:, 0], B[:, 0]), C[:, 0]) - pad
        max_x = np.maximum(np.maximum(A[:, 0], B[:, 0]), C[:, 0]) + pad
        min_y = np.minimum(np.minimum(A[:, 1], B[:, 1]), C[:, 1]) - pad
        max_y = np.maximum(np.maximum(A[:, 1], B[:, 1]), C[:, 1]) + pad
        self.g_x0 = float(min_x.min())
        self.g_x1 = float(max_x.max())
        self.g_y0 = float(min_y.min())
        self.g_y1 = float(max_y.max())
        self.g_z0 = float(min(self.az.min(), self.bz.min(), self.cz.min()))
        self.g_z1 = float(max(self.az.max(), self.bz.max(), self.cz.max()))

        ix0 = np.floor(min_x * self.inv_cell).astype(np.int64)
        ix1 = np.floor(max_x * self.inv_cell).astype(np.int64)
        iy0 = np.floor(min_y * self.inv_cell).astype(np.int64)
        iy1 = np.floor(max_y * self.inv_cell).astype(np.int64)

        sx = (ix1 - ix0) + 1
        sy = (iy1 - iy0) + 1
        small = (sx <= 48) & (sy <= 48)
        key_parts = []
        tri_parts = []
        if small.any():
            s_idx = np.flatnonzero(small)
            sx_s = sx[s_idx]
            sy_s = sy[s_idx]
            cnt = sx_s * sy_s
            tot = int(cnt.sum())
            starts_c = np.cumsum(cnt) - cnt
            off = np.arange(tot, dtype=np.int64) - np.repeat(starts_c, cnt)
            sy_rep = np.repeat(sy_s, cnt)
            gx = np.repeat(ix0[s_idx], cnt) + (off // sy_rep)
            gy = np.repeat(iy0[s_idx], cnt) + (off % sy_rep)
            key_parts.append((gx << 32) | (gy & 0xFFFFFFFF))
            tri_parts.append(np.repeat(s_idx, cnt))
        if (~small).any():
            b_idx = np.flatnonzero(~small)
            gx = np.floor(((A[b_idx, 0] + B[b_idx, 0] + C[b_idx, 0]) / 3.0) * self.inv_cell).astype(np.int64)
            gy = np.floor(((A[b_idx, 1] + B[b_idx, 1] + C[b_idx, 1]) / 3.0) * self.inv_cell).astype(np.int64)
            key_parts.append((gx << 32) | (gy & 0xFFFFFFFF))
            tri_parts.append(b_idx)
        all_k = key_parts[0] if len(key_parts) == 1 else np.concatenate(key_parts)
        all_t = tri_parts[0] if len(tri_parts) == 1 else np.concatenate(tri_parts)
        order = np.argsort(all_k, kind="mergesort")
        k_s = all_k[order]
        t_s = all_t[order]
        splits = np.flatnonzero(np.diff(k_s)) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(k_s)]
        self.cells = {int(k_s[st]): t_s[st:en] for st, en in zip(starts.tolist(), ends.tolist())}

    def _group_queries(self, xy):
        in_box = (
            (xy[:, 0] >= self.g_x0)
            & (xy[:, 0] <= self.g_x1)
            & (xy[:, 1] >= self.g_y0)
            & (xy[:, 1] <= self.g_y1)
        )
        cand_idx = np.flatnonzero(in_box)
        if not len(cand_idx):
            return None
        gx = np.floor(xy[cand_idx, 0] * self.inv_cell).astype(np.int64)
        gy = np.floor(xy[cand_idx, 1] * self.inv_cell).astype(np.int64)
        keys = (gx << 32) | (gy & 0xFFFFFFFF)
        order = np.argsort(keys, kind="mergesort")
        k_s = keys[order]
        q_s = cand_idx[order]
        splits = np.flatnonzero(np.diff(k_s)) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(k_s)]
        cells = self.cells
        out = []
        for st, en in zip(starts.tolist(), ends.tolist()):
            t_idx = cells.get(int(k_s[st]))
            if t_idx is not None:
                out.append((t_idx, q_s[st:en]))
        return out

    def query_nearest_z(self, xy, z_ref, tol=1e-3):
        """For xy (M, 2) and z_ref (M,), return (hit_mask, z_deck) picking nearest planar Z in each covering deck tri."""
        xy = np.asarray(xy, dtype=np.float64)
        z_ref = np.asarray(z_ref, dtype=np.float64)
        m = len(xy)
        hit = np.zeros(m, dtype=bool)
        z_out = np.full(m, np.nan, dtype=np.float64)
        if m == 0 or self.n_tris == 0:
            return hit, z_out
        groups = self._group_queries(xy)
        if not groups:
            return hit, z_out
        bc_y, cb_x, ca_y, ac_x = self.bc_y, self.cb_x, self.ca_y, self.ac_x
        cx, cy, inv_den = self.cx, self.cy, self.inv_den
        az, bz, cz = self.az, self.bz, self.cz
        for t_idx, q_arr in groups:
            px = xy[q_arr, 0][:, None]
            py = xy[q_arr, 1][:, None]
            dx = px - cx[t_idx][None, :]
            dy = py - cy[t_idx][None, :]
            inv_d = inv_den[t_idx][None, :]
            l1 = (bc_y[t_idx][None, :] * dx + cb_x[t_idx][None, :] * dy) * inv_d
            l2 = (ca_y[t_idx][None, :] * dx + ac_x[t_idx][None, :] * dy) * inv_d
            l3 = 1.0 - l1 - l2
            inside = (l1 >= -tol) & (l2 >= -tol) & (l3 >= -tol)
            any_in = inside.any(axis=1)
            if not any_in.any():
                continue
            row_sel = np.flatnonzero(any_in)
            ins_s = inside[row_sel]
            z_mat = (
                l1[row_sel] * az[t_idx][None, :]
                + l2[row_sel] * bz[t_idx][None, :]
                + l3[row_sel] * cz[t_idx][None, :]
            )
            diff = np.where(ins_s, np.abs(z_mat - z_ref[q_arr[row_sel]][:, None]), np.inf)
            best_j = np.argmin(diff, axis=1)
            best_z = z_mat[np.arange(len(row_sel)), best_j]
            out_i = q_arr[row_sel]
            hit[out_i] = True
            z_out[out_i] = best_z
        return hit, z_out

    def query_z_band(self, xy, z_ref, lo_dz, hi_dz, tol=1e-3):
        """For xy (M, 2) and z_ref (M,), return (hit_mask, z_deck) where lo_dz <= (z_ref - z_deck) <= hi_dz."""
        xy = np.asarray(xy, dtype=np.float64)
        z_ref = np.asarray(z_ref, dtype=np.float64)
        m = len(xy)
        hit = np.zeros(m, dtype=bool)
        z_out = np.full(m, np.nan, dtype=np.float64)
        if m == 0 or self.n_tris == 0:
            return hit, z_out
        groups = self._group_queries(xy)
        if not groups:
            return hit, z_out
        bc_y, cb_x, ca_y, ac_x = self.bc_y, self.cb_x, self.ca_y, self.ac_x
        cx, cy, inv_den = self.cx, self.cy, self.inv_den
        az, bz, cz = self.az, self.bz, self.cz
        for t_idx, q_arr in groups:
            px = xy[q_arr, 0][:, None]
            py = xy[q_arr, 1][:, None]
            dx = px - cx[t_idx][None, :]
            dy = py - cy[t_idx][None, :]
            inv_d = inv_den[t_idx][None, :]
            l1 = (bc_y[t_idx][None, :] * dx + cb_x[t_idx][None, :] * dy) * inv_d
            l2 = (ca_y[t_idx][None, :] * dx + ac_x[t_idx][None, :] * dy) * inv_d
            l3 = 1.0 - l1 - l2
            inside = (l1 >= -tol) & (l2 >= -tol) & (l3 >= -tol)
            if not inside.any():
                continue
            z_mat = l1 * az[t_idx][None, :] + l2 * bz[t_idx][None, :] + l3 * cz[t_idx][None, :]
            dz_mat = z_ref[q_arr][:, None] - z_mat
            ok = inside & (dz_mat >= lo_dz) & (dz_mat <= hi_dz)
            any_ok = ok.any(axis=1)
            if not any_ok.any():
                continue
            row_sel = np.flatnonzero(any_ok)
            diff = np.where(ok[row_sel], np.abs(dz_mat[row_sel]), np.inf)
            best_j = np.argmin(diff, axis=1)
            best_z = z_mat[row_sel, best_j]
            out_i = q_arr[row_sel]
            hit[out_i] = True
            z_out[out_i] = best_z
        return hit, z_out


def _lipschitz_pinned_smooth(z_in, ds_eff, max_grade):
    """Symmetric forward-backward Lipschitz projection keeping endpoints z[0], z[-1] pinned."""
    k = len(z_in)
    tot_ds = float(np.sum(ds_eff))
    eff_g = max(float(max_grade), abs(float(z_in[-1] - z_in[0])) / max(tot_ds, 1e-4) + 1e-4)
    lim = eff_g * np.maximum(ds_eff, 1e-4)
    zf = z_in.copy()
    for i in range(1, k - 1):
        lo, hi = zf[i - 1] - lim[i - 1], zf[i - 1] + lim[i - 1]
        if zf[i] < lo:
            zf[i] = lo
        elif zf[i] > hi:
            zf[i] = hi
    for i in range(k - 2, 0, -1):
        lo, hi = zf[i + 1] - lim[i], zf[i + 1] + lim[i]
        if zf[i] < lo:
            zf[i] = lo
        elif zf[i] > hi:
            zf[i] = hi
    zb = z_in.copy()
    for i in range(k - 2, 0, -1):
        lo, hi = zb[i + 1] - lim[i], zb[i + 1] + lim[i]
        if zb[i] < lo:
            zb[i] = lo
        elif zb[i] > hi:
            zb[i] = hi
    for i in range(1, k - 1):
        lo, hi = zb[i - 1] - lim[i - 1], zb[i - 1] + lim[i - 1]
        if zb[i] < lo:
            zb[i] = lo
        elif zb[i] > hi:
            zb[i] = hi
    return 0.5 * (zf + zb)


def relax_skewed_deck_edges(el, er, zl, zr, max_deg=10.0):
    """Relax interior deck edge z using perpendicular triangle altitude so skewed curved decks stay < max_deg."""
    zl_arr = np.asarray(zl, dtype=np.float64)
    zr_arr = np.asarray(zr, dtype=np.float64)
    k = len(zl_arr)
    if k < 3 or len(zr_arr) != k:
        return zl_arr, zr_arr, False
    # Target ~8.0 deg edge grade (0.14) for max_deg=10.0 so even opposing triangle pairs stay strictly < 10 deg.
    max_grade = min(0.14, math.tan(math.radians(max(2.0, float(max_deg) - 2.0))))
    el2 = np.asarray(el, dtype=np.float64)[:, :2]
    er2 = np.asarray(er, dtype=np.float64)[:, :2]
    changed = False
    out = []
    for xy, oxy, z_in in ((el2, er2, zl_arr), (er2, el2, zr_arr)):
        seg = np.diff(xy, axis=0)
        ds = np.hypot(seg[:, 0], seg[:, 1])
        la = oxy[:-1] - xy[:-1]
        lb = oxy[1:] - xy[1:]
        na = np.maximum(np.hypot(la[:, 0], la[:, 1]), 1e-6)
        nb = np.maximum(np.hypot(lb[:, 0], lb[:, 1]), 1e-6)
        ha = np.abs(seg[:, 0] * la[:, 1] - seg[:, 1] * la[:, 0]) / na
        hb = np.abs(seg[:, 0] * lb[:, 1] - seg[:, 1] * lb[:, 0]) / nb
        ds_eff = np.minimum(ds, np.maximum(np.minimum(ha, hb), 0.15 * ds))
        dz = np.abs(np.diff(z_in))
        if (dz > max_grade * np.maximum(ds_eff, 1e-4) + 1e-6).any():
            out.append(_lipschitz_pinned_smooth(z_in, ds_eff, max_grade))
            changed = True
        else:
            out.append(z_in)
    return out[0], out[1], changed


def project_deck_tops_under_10deg(P_list, T_list, M_list, top_mi, max_deg=10.0):
    """Post-mesh invariant pass projecting offending deck asphalt vertices so tilt and welded dihedral stay < max_deg."""
    if not P_list or not T_list:
        return P_list, T_list, M_list
    P_all = np.concatenate(P_list, axis=0)
    T_all = np.concatenate(T_list, axis=0)
    M_all = np.concatenate(M_list, axis=0)
    top_sel = np.flatnonzero(M_all == int(top_mi))
    if not len(top_sel):
        return P_list, T_list, M_list
    t_top = T_all[top_sel]
    tv = P_all[t_top]
    cr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    ln = np.linalg.norm(cr, axis=1)
    areas = 0.5 * ln
    nz = cr[:, 2] / np.maximum(ln, 1e-12)
    up_mask = (nz > 0.5) & (areas >= 0.20) & np.isfinite(tv).all(axis=(1, 2))
    up_loc = np.flatnonzero(up_mask)
    if not len(up_loc):
        return P_list, T_list, M_list
    norms = cr[up_loc] / np.maximum(ln[up_loc, None], 1e-12)
    cos_lim = math.cos(math.radians(float(max_deg) - 0.45))

    # Vectorized 5 mm quantized vertex + undirected edge matching (zero Python loops on clean tiles).
    tv_u = tv[up_loc]
    q = np.round(tv_u * 200.0).astype(np.int64)
    n_u = len(up_loc)
    bad_tri = norms[:, 2] < cos_lim
    mask21 = np.int64(0x1FFFFF)
    vk = ((q[:, :, 0] & mask21) << 42) | ((q[:, :, 1] & mask21) << 21) | (q[:, :, 2] & mask21)
    # Build 3*n_u undirected edges (min_k, max_k) with owning triangle index.
    e_u = np.concatenate([vk[:, 0], vk[:, 1], vk[:, 2]])
    e_v = np.concatenate([vk[:, 1], vk[:, 2], vk[:, 0]])
    ea = np.minimum(e_u, e_v)
    eb = np.maximum(e_u, e_v)
    et = np.tile(np.arange(n_u, dtype=np.int64), 3)
    order_e = np.lexsort((eb, ea))
    ea_s, eb_s, et_s = ea[order_e], eb[order_e], et[order_e]
    same = (ea_s[:-1] == ea_s[1:]) & (eb_s[:-1] == eb_s[1:])
    if same.any():
        pair_a = et_s[:-1][same]
        pair_b = et_s[1:][same]
        dots = (norms[pair_a] * norms[pair_b]).sum(axis=1)
        bad_ep = dots < cos_lim
        if bad_ep.any():
            bad_tri[pair_a[bad_ep]] = True
            bad_tri[pair_b[bad_ep]] = True
    if not bad_tri.any():
        return P_list, T_list, M_list

    # Slow path (only runs when at least one triangle/edge violates max_deg): build cluster graph & project.
    uniq_vk, inv_vk = np.unique(vk.ravel(), return_inverse=True)
    tri_cids = inv_vk.reshape(n_u, 3)
    n_c = len(uniq_vk)
    edge_pairs = list(zip(pair_a.tolist(), pair_b.tolist())) if same.any() else []
    edge_owner = {}
    for ti in range(n_u):
        c0, c1, c2 = int(tri_cids[ti, 0]), int(tri_cids[ti, 1]), int(tri_cids[ti, 2])
        for a, b in ((c0, c1), (c1, c2), (c2, c0)):
            ek = (a, b) if a < b else (b, a)
            prev = edge_owner.get(ek)
            if prev is None:
                edge_owner[ek] = ti
            elif prev >= 0:
                edge_owner[ek] = -1
    c_xy = np.zeros((n_c, 2), dtype=np.float64)
    c_z = np.zeros(n_c, dtype=np.float64)
    c_cnt = np.zeros(n_c, dtype=np.int64)
    c_verts = [[] for _ in range(n_c)]
    t_u_global = t_top[up_loc]
    for ti in range(n_u):
        for k in range(3):
            cid = int(tri_cids[ti, k])
            gv = int(t_u_global[ti, k])
            c_xy[cid] += P_all[gv, :2]
            c_z[cid] += P_all[gv, 2]
            c_cnt[cid] += 1
            c_verts[cid].append(gv)
    c_xy /= np.maximum(c_cnt[:, None], 1)
    c_z /= np.maximum(c_cnt, 1)

    nbrs = [set() for _ in range(n_c)]
    bnd_deg = np.zeros(n_c, dtype=np.int64)
    for (a, b), owner in edge_owner.items():
        nbrs[a].add(b)
        nbrs[b].add(a)
        if owner >= 0:
            bnd_deg[a] += 1
            bnd_deg[b] += 1
    is_bnd = bnd_deg > 0

    # Collect clusters touching violating triangles; relax interior vertices first, and only allow non-corner
    # boundary vertices to move if a violating triangle has no interior vertices (e.g. single-strip curved ribbon).
    active_c = set()
    for ti in np.flatnonzero(bad_tri).tolist():
        cs = [int(tri_cids[ti, 0]), int(tri_cids[ti, 1]), int(tri_cids[ti, 2])]
        inter = [c for c in cs if not is_bnd[c]]
        if inter:
            active_c.update(inter)
        else:
            # Pin corner/end vertices (degree <= 2 in mesh); allow intermediate side-edge vertices to relax.
            for c in cs:
                if len(nbrs[c]) >= 3:
                    active_c.add(c)
    if not active_c:
        return P_list, T_list, M_list

    active_list = sorted(active_c)
    # Precompute inverse-distance weights for active clusters.
    act_nbrs = []
    for c in active_list:
        ns = np.asarray(sorted(nbrs[c]), dtype=np.int64)
        ds = np.maximum(np.hypot(c_xy[ns, 0] - c_xy[c, 0], c_xy[ns, 1] - c_xy[c, 1]), 0.10)
        w = 1.0 / ds
        w /= float(w.sum())
        act_nbrs.append((c, ns, w))

    # Iterative local Laplacian Z projection until all violating triangles & edges are strictly < max_deg.
    z_cur = c_z.copy()
    affected_tris = np.flatnonzero(
        np.isin(tri_cids[:, 0], active_list)
        | np.isin(tri_cids[:, 1], active_list)
        | np.isin(tri_cids[:, 2], active_list)
    )
    ep_arr = np.asarray(edge_pairs, dtype=np.int64) if edge_pairs else np.zeros((0, 2), dtype=np.int64)
    for _ in range(28):
        for c, ns, w in act_nbrs:
            z_cur[c] = 0.25 * z_cur[c] + 0.75 * float(np.dot(w, z_cur[ns]))
        # Check convergence on affected triangles.
        p0 = np.c_[c_xy[tri_cids[affected_tris, 0]], z_cur[tri_cids[affected_tris, 0]]]
        p1 = np.c_[c_xy[tri_cids[affected_tris, 1]], z_cur[tri_cids[affected_tris, 1]]]
        p2 = np.c_[c_xy[tri_cids[affected_tris, 2]], z_cur[tri_cids[affected_tris, 2]]]
        cr_a = np.cross(p1 - p0, p2 - p0)
        ln_a = np.maximum(np.linalg.norm(cr_a, axis=1), 1e-12)
        n_a = cr_a / ln_a[:, None]
        norms[affected_tris] = n_a
        if float(norms[affected_tris, 2].min()) >= cos_lim:
            if not len(ep_arr) or float((norms[ep_arr[:, 0]] * norms[ep_arr[:, 1]]).sum(axis=1).min()) >= cos_lim:
                break

    # Map updated global vertex indices back to piece arrays without mutating untouched pieces.
    piece_offsets = np.cumsum([0] + [len(p) for p in P_list])
    out_P = list(P_list)
    copied = set()
    for c in active_list:
        if abs(float(z_cur[c] - c_z[c])) <= 1e-6:
            continue
        new_z = float(z_cur[c])
        for gv in set(c_verts[c]):
            pi = int(np.searchsorted(piece_offsets, gv, side="right")) - 1
            if pi not in copied:
                out_P[pi] = np.asarray(out_P[pi], dtype=np.float64).copy()
                copied.add(pi)
            out_P[pi][gv - int(piece_offsets[pi]), 2] = new_z
    return out_P, T_list, M_list


def check_abutment_fill_dash(q4, zq, ez, ep_xy, c0, c1):
    """Return True if a synthetic abutment void-fill dash has no steep embankment plunge or cut-wall drop."""
    zq_arr = np.asarray(zq, dtype=np.float64)
    if float(np.max(zq_arr) - np.min(zq_arr)) > 0.35:
        return False
    mid = 0.5 * (np.asarray(c0, dtype=np.float64) + np.asarray(c1, dtype=np.float64))
    d_ab = float(np.hypot(mid[0] - float(ep_xy[0]), mid[1] - float(ep_xy[1])))
    if d_ab <= 5.0 and (float(ez) - float(np.min(zq_arr))) > 0.55:
        return False
    return True


def sweep_road_deck_overlaps(P, T, M, RI, FX, mats, deck_abc=None, cell_m=6.0):
    """Single broad-phase 2D sweep enforcing zero girder-trapped marks, abutment slivers, and buried road lips."""
    if not len(T) or deck_abc is None or not len(deck_abc[0]):
        return P, T, M, RI
    A_d, B_d, C_d = deck_abc
    grid = SpatialGrid2D(A_d, B_d, C_d, cell_m=cell_m, pad=0.05)
    if grid.n_tris == 0:
        return P, T, M, RI

    m_arr = np.asarray(M, dtype=np.int64)
    fx_arr = np.asarray(FX, dtype=bool)
    is_mark_mat = np.array(
        [(str(m).startswith("line_") or str(m) == "crossing_white") for m in mats], dtype=bool
    )
    is_road_mat = np.array([str(m).startswith("road_") for m in mats], dtype=bool)

    draped = ~fx_arr
    mark_cand = np.flatnonzero(draped & is_mark_mat[m_arr])
    road_cand = np.flatnonzero(draped & is_road_mat[m_arr])
    if not len(mark_cand) and not len(road_cand):
        return P, T, M, RI

    keep = np.ones(len(T), dtype=bool)
    P_out = P
    p_copied = False

    # 1. Sweep draped markings (line_*, crossing_white) against solid deck slab/girder envelope and tiny edge slivers.
    if len(mark_cand):
        tv_m = P[T[mark_cand]]
        # Fast 3D global AABB pre-filter before normal/area computation and spatial lookup.
        in_g = (
            (tv_m[:, :, 0].max(axis=1) >= grid.g_x0)
            & (tv_m[:, :, 0].min(axis=1) <= grid.g_x1)
            & (tv_m[:, :, 1].max(axis=1) >= grid.g_y0)
            & (tv_m[:, :, 1].min(axis=1) <= grid.g_y1)
            & (tv_m[:, :, 2].max(axis=1) >= grid.g_z0 - 2.86)
            & (tv_m[:, :, 2].min(axis=1) <= grid.g_z1 + 0.10)
        )
        sub_m = np.flatnonzero(in_g)
        if len(sub_m):
            ti_m = mark_cand[sub_m]
            tv_s = tv_m[sub_m]
            mc_s = tv_s.mean(axis=1)
            e01 = tv_s[:, 1] - tv_s[:, 0]
            e02 = tv_s[:, 2] - tv_s[:, 0]
            e12 = tv_s[:, 2] - tv_s[:, 1]
            cr_s = np.cross(e01, e02)
            ln_s = np.linalg.norm(cr_s, axis=1)
            nz_s = np.abs(cr_s[:, 2]) / np.maximum(ln_s, 1e-12)
            area_s = 0.5 * ln_s
            max_e = np.maximum(
                np.maximum(np.hypot(e01[:, 0], e01[:, 1]), np.hypot(e02[:, 0], e02[:, 1])),
                np.hypot(e12[:, 0], e12[:, 1]),
            )
            sliver_s = (area_s <= 0.15) | (max_e <= 0.50)

            # Query centroid + 3 vertices in ONE vectorized batch.
            ns = len(sub_m)
            q_xy = np.vstack([mc_s[:, :2], tv_s[:, 0, :2], tv_s[:, 1, :2], tv_s[:, 2, :2]])
            q_z = np.concatenate([mc_s[:, 2], tv_s[:, 0, 2], tv_s[:, 1, 2], tv_s[:, 2, 2]])
            hit_g, z_dk = grid.query_z_band(q_xy, q_z, -2.84, 0.08, tol=2e-3)
            dz_all = np.where(hit_g, q_z - z_dk, np.nan).reshape(4, ns)
            hit_4 = hit_g.reshape(4, ns)
            # Rule 1a: trapped inside solid slab + girder thickness [-2.20, -0.015] m.
            girder_trap = (hit_4 & (dz_all >= -2.20) & (dz_all <= -0.015)).any(axis=0)
            # Rule 1b: steep embankment marking (nz < 0.88) inside [-2.84, -0.015] m.
            steep_trap = (nz_s < 0.88) & (hit_4 & (dz_all >= -2.84) & (dz_all <= -0.015)).any(axis=0)
            # Rule 1c: tiny abutment-edge marking sliver straddling a deck edge with |dz| in (0.015, 0.08].
            sliver_hit = sliver_s & (hit_4 & (np.abs(dz_all) > 0.015) & (np.abs(dz_all) <= 0.08)).any(axis=0)
            drop_m = girder_trap | steep_trap | sliver_hit
            if drop_m.any():
                keep[ti_m[drop_m]] = False

    # 2. Sweep draped ground road triangles (road_*) for 2-35 cm buried-under-slab overlaps and coplanar edge lips.
    if len(road_cand):
        tv_r = P[T[road_cand]]
        in_g = (
            (tv_r[:, :, 0].max(axis=1) >= grid.g_x0)
            & (tv_r[:, :, 0].min(axis=1) <= grid.g_x1)
            & (tv_r[:, :, 1].max(axis=1) >= grid.g_y0)
            & (tv_r[:, :, 1].min(axis=1) <= grid.g_y1)
            & (tv_r[:, :, 2].max(axis=1) >= grid.g_z0 - 0.37)
            & (tv_r[:, :, 2].min(axis=1) <= grid.g_z1 + 0.02)
        )
        sub_r = np.flatnonzero(in_g)
        if len(sub_r):
            ti_r = road_cand[sub_r]
            tv_s = tv_r[sub_r]
            nr = len(sub_r)
            q_xy = np.vstack([tv_s[:, 0, :2], tv_s[:, 1, :2], tv_s[:, 2, :2]])
            q_z = np.concatenate([tv_s[:, 0, 2], tv_s[:, 1, 2], tv_s[:, 2, 2]])
            hit_r, z_dk = grid.query_z_band(q_xy, q_z, -0.35, -0.018, tol=2e-3)
            hit_3 = hit_r.reshape(3, nr)
            z_dk_3 = z_dk.reshape(3, nr)
            dz_3 = np.where(hit_3, q_z.reshape(3, nr) - z_dk_3, np.nan)
            # Completely covered buried road triangles inside [-0.35, -0.018] m under solid deck slab -> DROP.
            all_buried = hit_3.all(axis=0)
            if all_buried.any():
                keep[ti_r[all_buried]] = False
            # Straddling edge-lip triangles with buried vertices in [-0.12, -0.018] m -> SEAT flush to z_deck - 0.012 m.
            partial = hit_3.any(axis=0) & ~all_buried
            if partial.any():
                # Never mutate vertices shared with any fixed deck triangle.
                fx_verts = np.zeros(len(P), dtype=bool)
                if fx_arr.any():
                    fx_verts[T[fx_arr]] = True
                for li in np.flatnonzero(partial).tolist():
                    t_glob = int(ti_r[li])
                    for k in range(3):
                        if hit_3[k, li] and -0.12 <= float(dz_3[k, li]) <= -0.018:
                            vi = int(T[t_glob, k])
                            if not fx_verts[vi]:
                                if not p_copied:
                                    P_out = np.asarray(P, dtype=np.float64).copy()
                                    p_copied = True
                                tgt_z = float(z_dk_3[k, li]) - 0.012
                                if tgt_z > P_out[vi, 2]:
                                    P_out[vi, 2] = tgt_z

    if keep.all():
        return P_out, T, M, RI
    return P_out, T[keep], M[keep], RI[keep]


def enforce_deck_lateral_edge_clearance(el, er, zl, zr, ground_z_fn, min_clear=0.05, max_grade=0.145, max_lift=0.60):
    """Lift interior deck lateral edges gently clear of shallow terrain pokes while keeping abutments pinned."""
    zl_arr = np.asarray(zl, dtype=np.float64)
    zr_arr = np.asarray(zr, dtype=np.float64)
    k = len(zl_arr)
    if k < 3 or len(zr_arr) != k or ground_z_fn is None:
        return zl_arr, zr_arr, False
    el2 = np.asarray(el, dtype=np.float64)[:, :2]
    er2 = np.asarray(er, dtype=np.float64)[:, :2]
    gz = np.asarray(ground_z_fn(np.vstack([el2, er2])), dtype=np.float64)
    if len(gz) != 2 * k:
        return zl_arr, zr_arr, False
    gl, gr = gz[:k], gz[k:]
    changed = False
    out = []
    for xy, z_in, g_e in ((el2, zl_arr, gl), (er2, zr_arr, gr)):
        poke = np.isfinite(g_e[1:-1]) & ((g_e[1:-1] + min_clear) > z_in[1:-1] + 1e-4)
        poke &= ((g_e[1:-1] + min_clear) - z_in[1:-1]) <= float(max_lift)
        if not poke.any():
            out.append(z_in)
            continue
        z_lifted = z_in.copy()
        idx_p = np.flatnonzero(poke) + 1
        z_lifted[idx_p] = np.maximum(z_lifted[idx_p], g_e[idx_p] + float(min_clear))
        ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
        z_sm = _lipschitz_pinned_smooth(z_lifted, ds, float(max_grade))
        # Preserve clearance at poked interior nodes up to pinned end reachability.
        s = np.r_[0.0, np.cumsum(ds)]
        reach = np.minimum(z_in[0] + float(max_grade) * s, z_in[-1] + float(max_grade) * (s[-1] - s))
        z_sm[idx_p] = np.maximum(z_sm[idx_p], np.minimum(g_e[idx_p] + float(min_clear), reach[idx_p]))
        out.append(z_sm)
        changed = True
    return out[0], out[1], changed
