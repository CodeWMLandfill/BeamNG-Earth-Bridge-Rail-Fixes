"""Road plans shared between the server's processes (2026-10-23).

A cell's road plans (grading._Planner._plan_cell: the profiles, the kept carriageways, the tunnels' covers and open
sections) are a pure function of the cell, the map data and elevation, and the grading settings (in the frame of the
cell's planning region, geotiles.PLAN_Z: no anchor in them since 2026-10-29, so every anchor reads them), and
every process that grades needs them: both terrain-block processes (each warmed the cells ahead of the player for
itself) and the road-tile processes. On a Steam Deck a fresh place's teleport spent ~300 CPU-s planning the same
cells up to four times over, of ~1000 CPU-s for its whole world on four cores. Now the first process to plan a cell
writes it here; the others read it, or wait while one is planning it (a lock file) instead of planning it again.

The files: <cache>/plans/<run>/<signature>/<z>_<x>_<y>.npz, the arrays as npz (no pickle) and the
rest as JSON (Spec as its fields). One server run's own (RUN_ENV, set by earthd before its workers start): a plan made
while some elevation was missing stays out of the next run. A stale lock (xproc.STALE_S: a process that died planning)
is taken over; a wait longer than WAIT_S plans the cell here as before; a process waits only for a planner at least as
favoured as itself (xproc.once). Old runs' folders go at server start (prune).
"""
import logging
import json
import hashlib
import io
import os
import shutil
import threading
import time
import zipfile

import numpy as np

import xproc

log = logging.getLogger("earthd.plancache")

WAIT_S = 90.0
LIVE_WAIT_S = 240.0         # s: past WAIT_S a holder still at work is waited for this long by a thread holding no claim
                            # (xproc.once live_s): central London's cells took 2-4 minutes on a busy PC's four server
                            # threads, and each process that stopped waiting at WAIT_S planned them again beside their
                            # planner, slower still for all (a road tile past 300 s, its road processes restarted, 2026-11-13)
LONG_WAIT_S = 20.0          # s: a wait for another process's plans this long is logged (claim)
KEEP_S = 6 * 3600.0         # run folders untouched this long are removed (prune)
VERSIONS_RECHECK_S = 2.0    # s between reads of the map data's versions for the revisit keys (PlanCache.persist)
READS_KEPT = 4096           # cells whose load a thread remembers for is_short / known_complete (PlanCache._note_read)
_UNREAD = object()          # (PlanCache._read: this thread's load did not read the cell)
RUN_ENV = "BNGE_PLAN_RUN"


STAGE_ON = os.environ.get("BNE_STAGE_SHARE", "on") != "off"   # (road stages shared by the run's processes; off: each its own)
STAGE_WAIT_S = 45.0         # s a process waits for another making a cell's road stage before it makes it too
STAGE_SLICE_MS = 200        # ms of that wait between two looks at the waiting job's cancel check


def _stage_ef():
    """The native module's stage functions (earthfast 296), or None when the sharing is off."""
    if not STAGE_ON:
        return None
    import fast
    return fast.native(296, "shared road stages")


def _pack(arrays, g, items):
    """items (arrays of one dtype, shape (n_i, ...)) as one array g (concatenated along the first axis) and g_n
    (the n_i); a dtype per group, as the plans make them (exact round trip)."""
    items = [np.asarray(x) for x in items]
    arrays[g + "_n"] = np.array([len(x) for x in items], np.int64)
    if items:
        if len({(x.dtype.str, x.shape[1:]) for x in items}) != 1:
            raise ValueError(f"plancache: mixed arrays in {g}")
        arrays[g] = np.concatenate(items)


def _split(f, g):
    n = f[g + "_n"]
    if not len(n):
        return []
    return np.split(f[g], np.cumsum(n)[:-1])


def _plans_meta(plans):
    """The JSON fields of plans [(fid, Plan)] (store; _plans_from reads them back)."""
    return [{"fid": fid, "half": p.half, "abut": list(p.abut), "road_half": p.road_half,
             "rid": int(p.rid), "rank": int(getattr(p, "rank", -1)),
             "max_wall": float(p.max_wall), "cut": p.cut is not None,
             "bank": getattr(p, "bank", None) is not None, "steep": bool(getattr(p, "steep", False)),
             "open_tunnel": bool(getattr(p, "open_tunnel", False)),
             **({"surface_width": True} if getattr(p, "surface_width", False) else {}),
             **({"built": True} if getattr(p, "_built", False) else {}),
             "widen": getattr(p, "widen", None) is not None}
            for fid, p in plans]


def _pack_plans(arrays, plans, pre=""):
    """plans' arrays into arrays (groups p, z, c, b, w; pre before each name: a second list of plans in one file)."""
    _pack(arrays, pre + "p", [p.xy for _f, p in plans])
    _pack(arrays, pre + "z", [p.z for _f, p in plans])
    _pack(arrays, pre + "c", [p.cut for _f, p in plans if p.cut is not None])
    _pack(arrays, pre + "b", [p.bank for _f, p in plans if getattr(p, "bank", None) is not None])
    _pack(arrays, pre + "w", [p.widen for _f, p in plans if getattr(p, "widen", None) is not None])


def _plans_from(meta, f, pre=""):
    """[(fid, Plan)] of the JSON fields meta and the npz f's groups (pre before each name): _pack_plans' inverse."""
    from grading import Plan, set_widen
    xys, zs = _split(f, pre + "p"), _split(f, pre + "z")
    cuts, banks = iter(_split(f, pre + "c")), iter(_split(f, pre + "b") if pre + "b_n" in f.files else [])
    widens = iter(_split(f, pre + "w") if pre + "w_n" in f.files else [])
    plans = []
    for m, xy, z in zip(meta, xys, zs):
        pl = Plan(xy, z, m["half"], tuple(m["abut"]), next(cuts) if m["cut"] else None, m["road_half"])
        pl.rid, pl.max_wall = m["rid"], m["max_wall"]
        pl.rank = int(m.get("rank", -1))
        pl.steep = bool(m.get("steep", False))
        pl.surface_width = bool(m.get("surface_width", False))
        pl.open_tunnel = bool(m.get("open_tunnel", False))
        pl._built = bool(m.get("built", False))
        pl.bank = next(banks) if m.get("bank") else None
        if m.get("widen"):
            set_widen(pl, next(widens))
        plans.append((m["fid"], pl))
    return plans


def start_run(cache_dir):
    """earthd, before its worker processes start: this run's id in the environment they inherit; old runs pruned."""
    root = os.path.join(cache_dir, "plans")
    prune(root)
    if os.environ.get("BNGE_PLANCACHE") == "off":       # (debugging: each process plans its own, as before)
        os.environ.pop(RUN_ENV, None)
        return
    os.environ[RUN_ENV] = f"{os.getpid()}_{int(time.time())}"


# The plans' output format: their key in the revisit cache (kept across updates) and in baked packs (bakepack.py), in
# place of the code hash. Bump it whenever a change makes other plans (grading, its inputs' rules), or players keep the
# old ones; tests/test_bake_formats.py fails until it is bumped (its fixture's digest is stored with the number).
PLANS_FORMAT = 9220   # 9220: v0.7.0 w3 underpasses, seams/kinks, cross-cell rail/road, low-arch skirt; 9219: v0.7.0 w2 underpass/widths/seams/shared tunnel chamber & portal re-clip; 9218: v0.6.15 borders/piers, underpasses/stacks, tunnels & rails; 9217: v0.6.14 dev.728 server_v5; 9216: underpass
                      # crossing angle) keeps its own level: the approach fill is not taken down to the road under
                      # the deck and the two sides meet the deck; 27: FACTS_FORMAT 11 (an underpass in a cutting bridged by the roads over it, GitHub #1009); PR #1014's one-way carriageways drawn and graded where OpenStreetMap's placement puts their lanes (PR #1014); 26: CA-1's Tom Lantos tunnels: a bridge starts at a tunnel's portal over a short ground gap (roads._portal_decks, FACTS_FORMAT 10), no portal low arch shorter than SECTION_MIN_M before a full tube (roads.portal_cover), and a tunnel's own sections (a low arch at its portal, the full tube) and a part going on from another's end never twin tunnels (roads.twin_tunnels: grading._twin_trimmed cut them, CA-1's Tom Lantos bore lost its tube); 25: underpasses: no open-road trench through the roads over them, a tunnel's portal kept where its own approach road joins it (roads._tunnel_reach) and a road's bridge over one found in any cell it crosses (roads._gradesep_elsewhere; FACTS_FORMAT 9); 24: a segment's tunnel ranges joined only where one source way spans the gap (PR #927); a rail bed's band past its ballast gives way to an approach's carriageway, no claim past an abutment end (PR #920, #909); bridge pieces keep their mapped local levels across merged interchange roads (PR #873, #866); 23: bridge seams without steps: a deck end meets its road, a street off an abutment held level, a single span shared between its approaches, a stream crossed at the road's level, a track beside a road with room for the ground between (grading._pin_cw_ends, _hold_mouth, _grade_match, railroadseam.py, roads.water_clear); 22: overpasses mapped in parts are one span and road ends within 2 m one dip node (#973, #983; still the same release as 21); 21: one bump for the 2026-11-08 PR batch: abandoned railways not graded (#953, #706), dirt roads on the coarse global elevation smoothed over DIRT_SIGMA_COARSE_M (#951, #835), rail viaduct decks' heights capped (#949), worn railway lines cut at motorways (#946, #918); 18: cutting probes located through grading.enu_to_ll_dense (heights moved < 0.1 mm); 17: PR #843 (restored highway and ramp shoulder widths); 16: walkway bridge spans cap the road under them (PR #842) and OSM busways graded (PR #836); 15: continuous subsea tunnel profiles and their approaches (PR #822, #792); 14: past an abutment end the ground falls away under a still-climbing deck (ABUT_UNDER_GRADE)
                      # 13: centimetre-scale dirt wear and bounded edge displacement from random banking
                      # 12: dirt roads toned down (#783, #784; dev); PR #811's own 12: bounded, local dirt damage, independent of real
                      #     grades and DEM extensions
                      # 11: pass roads with two lanes graded as mountain roads again (the Stelvio); 10: worn dirt roads (PR #677: damage, lean, 2 m vertices, 2.5 m smoothing of minor dirt); 9: roundabout rings level across (RING_LEVEL_ON); 8: PR #753 (a deck end's approaches rise with it, slip roads tied to their overpass road); 7: PR #471 and #686 lanes (wider / narrower roads graded); 6: the dip under a deck takes its ends on their embankments (#684's fill); 5: one half width a bridge (each was appended twice: under-deck ground and carriageways read the wrong bridge's); 4: junction pads, steep side-road ramps, rail bridges the DEM predates (PR #482/#671); 3:
                      # bridge ends on embankments (#694), the ground under decks (#698), junction corridors (#682)


def plans_format():
    """The plans' revisit key format: PLANS_FORMAT and the road facts' (roads.FACTS_FORMAT: the plans are made from
    them), "<plans>.<facts>"."""
    import roads
    import grading
    # (the grade guard, off by default, makes other plans: its own key, so that the two never mix and nobody else's
    # plans are thrown away)
    import revisit
    import structures
    # (the vanilla slopes, off by default, grade other ground from the same plans: their own key too, BATTER_ON; bv2:
    # their corridors loosened behind a plan's open ends, earthfast 522; bv3: an end's continuation from PlanPack's nb,
    # not the pack's next segment, earthfast 531;
    # BNE_DECK_STRUCT=abut, RS S2b part 2a: the plans give a structure's twins one abutment height per end, keyed by
    # the switch's version, so its plans never mix with anyone else's)
    ds = f".ds{revisit.SWITCH_VERSIONS['BNE_DECK_STRUCT']}" if structures.ABUT else ""
    import roadshape
    profile = ".s4v3" if roadshape.SURFACE_PROFILE else ""
    # (BNE_ROADSYS=heights, the road rewrite's M2: the plans' second stage from its terrain targets, the decks from its
    # profiles: keyed by the switch too, its own suffix as the other plan-changing modes have)
    import roadsys
    rs = f".rsh{revisit.SWITCH_VERSIONS['BNE_ROADSYS']}" if roadsys.HEIGHTS else ""
    if roadsys.SURFACE:         # (the mapped ranges, roads.MAPPED_RANGES: other plans than heights' and structures')
        rs += ".rsm"
    import jointsolver
    js = ".js20" if jointsolver.enabled() else ""
    import amg_esdf
    import bsp_prism_gate
    import clothoid_ease
    import harmonic_seam
    import hermite_twist
    import spectral_cert
    import winding_bore
    ae = ".ae1" if amg_esdf.is_on() else ""
    bp = ".bp1" if bsp_prism_gate.is_on() else ""
    ce = ".ce1" if clothoid_ease.is_on() else ""
    hs = ".hs1" if harmonic_seam.is_on() else ""
    ht = ".ht1" if hermite_twist.is_on() else ""
    sc = ".sc1" if spectral_cert.is_on() else ""
    wb = ".wb1" if winding_bore.is_on() else ""
    return f"{PLANS_FORMAT}.{roads.FACTS_FORMAT}" + profile + (".gg1" if grading.GUARD_ON else "") + ds \
        + (".bv3" if grading.BATTER_ON else "") + rs + (".ccs2" if roads.cross_cell_sync_on() else "") + js + wb + hs + ht + sc + bp + ce + ae


FRAMES = "r10"          # the plans' frames: their planning regions' (geotiles.PLAN_Z), not an anchor's


def frames_dir(root):
    """Return a run folder's plans directory under revisit.ISO_TAG when present."""
    import revisit
    iso = getattr(revisit, "ISO_TAG", "")
    return os.path.join(root, FRAMES, iso) if iso else os.path.join(root, FRAMES)


def for_grader(cache_dir, grader, widths, wet):
    """The PlanCache of a grading.Grader (any anchor's: the plans are its store's, in the planning regions' frames;
    settings that change plans in the signature), or None outside a server run. Complete plans are kept in the revisit
    cache too (persist): a place's next visit (a game started where it was left, or anchored anywhere near) reads them
    instead of planning again."""
    md = getattr(grader, "md", None)
    signature = f"w{int(widths is not None)}s{int(wet is not None)}"
    run = os.environ.get(RUN_ENV)
    if not run:
        return None
    versions = md.versions() if md is not None and hasattr(md, "versions") else None
    # (the run's folder of the map data's versions: plans of one build are never read for another's tiles and blocks,
    # whatever a process holds; R1 of ~/bnge-tests/manifestaudit: the weekly builds were switched mid-run and the old
    # build's plans fed the new build's keys, kept across restarts)
    pc = PlanCache(os.path.join(cache_dir, "plans", run), signature, versions=versions)
    pc.persist = (cache_dir, (FRAMES, pc.signature, versions))
    if md is not None and hasattr(md, "versions"):
        # (the versions followed, not taken once: they are the run's (pagesdata's session decides the weekly builds
        # before the workers start), and a plan is kept only under the versions it was planned with (claim / store))
        pc._versions_of = md.versions
    return pc


def versions_tag(versions):
    """A short digest of the map data's versions (a run folder's name part: PlanCache)."""
    return hashlib.sha256(json.dumps(versions, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


class PlanCache:
    def __init__(self, root, signature, versions=None):
        """root: the run's folder; versions: the map data's versions the run's plans are of (None: a folder of the
        signature alone), a digest of them in the folder's name (versions_tag)."""
        self.dir = os.path.join(root, FRAMES, signature if versions is None else
                                f"{signature}.v{versions_tag(versions)}")
        self.signature = signature
        self._planned_with = {}     # cell key -> the versions when this process began planning it (claim; store)
        self._refused = set()       # cell keys whose complete plans store kept as short (refused)
        self._persist = None    # (cache dir, key parts) of the revisit cache's copy (for_grader), or None: persist
        self._versions_of = None    # (for_grader: the map data's versions(), read again at most every VERSIONS_RECHECK_S)
        self._persist_at = time.monotonic()
        self.stats = {"read": 0, "written": 0, "waited": 0, "wait_s": 0.0}
        self._stage_tokens = {}     # cell key -> the owner token of its road stage's claim held here (stage_claim)
        # fresh: a late retry's own cache (blockworker.late_plan): this run's plans and road stages made short of
        # something are not read (they are what is being made again); complete ones are
        self.fresh = False
        self._lock = threading.Lock()

    def _path(self, key):
        return os.path.join(self.dir, f"{int(key[0])}_{int(key[1])}_{int(key[2])}.npz")

    def load(self, key):
        """(plans, keeps, covers, opens, corrected decks or None, road stage or None) of cell key from the cache, or
        None. The road stage: its roads' plans as the road stage made them, kept where the cell's plans replaced some
        (grading._Planner._make_cell)."""
        from roads import spec_from_json
        try:
            src = self._path(key)
            short = None            # (_note_read: the marker as it was BEFORE the file is opened)
            if not os.path.exists(src):
                src = self._kept(key)
                if src is None:
                    src = self._baked(key)
                if src is None:
                    return None
            elif os.path.exists(src + ".short"):
                # (made short in this run, and complete since in the revisit cache (latework.py: planned again once
                # its lidar was in, in a process of the late pool): that copy, read as complete, is_short)
                got = self._kept(key)
                if got is not None:
                    src = got
                elif self.fresh:
                    return None
                else:
                    short = True
            else:
                short = False
            self._note_read(key, short)
            with np.load(src, allow_pickle=False) as f:
                meta = json.loads(bytes(f["meta"]).decode("utf-8"))
                lists = {g: _split(f, g) for g in ("k", "v", "o")}
                plans = _plans_from(meta["plans"], f)
                # (the road stage, where the plans replaced some of its plans: a tunnel's portals are graded by it)
                stage = _plans_from(meta["stage"], f, "s") if "stage" in meta else None
                # (grading.DECK_GROUND_*: the decks over a bridge the elevation holds, their lines and stations)
                lists["g"] = _split(f, "g") if "g_n" in f.files else None
                lists["r"] = _split(f, "r") if "r_n" in f.files else None
            if short is False and os.path.exists(src + ".short"):
                # (the marker after the read too, one more stat per load: a short store between the check above and
                # the open put its marker before its plans; tq431)
                self._note_read(key, True)
        except (OSError, ValueError, KeyError, TypeError, EOFError, StopIteration, zipfile.BadZipFile):
            return None         # (damaged: planned again)
        keeps = list(zip(lists["k"], meta["keeps"]))
        covers = list(zip(lists["v"], meta["covers"]))
        try:
            opens = [(xy, spec_from_json(sp)) for xy, sp in zip(lists["o"], meta["opens"])]
        except (TypeError, ValueError, KeyError):
            return None
        decks = None
        if lists["g"] is not None and lists["r"] is not None and "decks" in meta:
            from grading import deck_key
            decks = [(deck_key(line, half), line, float(half), rows)
                     for line, rows, half in zip(lists["g"], lists["r"], meta["decks"])]
        with self._lock:
            self.stats["read"] += 1
        return plans, keeps, covers, opens, decks, stage

    def known_complete(self, key):
        """Were cell key's plans as load() reads them made complete? This run's file only with its ".complete" marker
        (store: written after the file, and only for complete plans); the revisit cache's and the baked packs' copies
        always (only complete plans are kept there). Unsure: False (grading._PLANS_COMPLETE, the disk block cache)."""
        p = self._path(key)
        got = self._read(key)
        if got is None or got is True:      # (a complete copy read; this run's file read with its marker)
            return got is None
        if got is False or os.path.exists(p):
            return os.path.exists(p + ".complete")
        return True

    def _note_read(self, key, short):
        """load read cell key's run file with (short True) or without (False) its ".short" marker, as it was before the
        file was opened, or a complete copy (None: the revisit cache's, also in place of the run's short file, or a baked
        pack's): what is_short / known_complete answer for it in this thread (the one that read it: a store after the
        marker's check, a later stat, another thread's read change nothing; tq431)."""
        tl = self.__dict__.get("_tl")
        if tl is None:
            with self._lock:
                tl = self.__dict__.setdefault("_tl", threading.local())
        got = getattr(tl, "reads", None)
        if got is None:
            got = tl.reads = {}
        k = (int(key[0]), int(key[1]), int(key[2]))
        got.pop(k, None)
        got[k] = short
        if len(got) > READS_KEPT:
            del got[next(iter(got))]

    def _read(self, key):
        """This thread's _note_read of cell key (True, False, None), or _UNREAD."""
        tl = self.__dict__.get("_tl")
        got = getattr(tl, "reads", None) if tl is not None else None
        return _UNREAD if got is None else got.get((int(key[0]), int(key[1]), int(key[2])), _UNREAD)

    def _revisit_key(self, key):
        import revisit
        import roadz
        # (by PLANS_FORMAT, not the code: kept across updates, the user, 2026-11-02; a cell with Hong Kong's measured
        # heights or terrain its own: the plans made there before, or with BNE_ROADZ_HK / BNE_HKDTM off, are not those)
        import roadsurf
        return revisit.format_key("plans", plans_format(), *self.persist[1],
                                  (int(key[0]), int(key[1]), int(key[2])), *roadz.hk_tags(key), *roadz.tlm_tags(key),
                                  *roadsurf.cell_tags(key))     # (the photo's road surfaces round it: other kinds)

    def _where(self, key):
        """revisit.where of cell key's plans (the map's cache view), or None."""
        import mapcells
        import revisit
        try:
            w, s, e, n = mapcells.CellKey(int(key[0]), int(key[1]), int(key[2])).bounds()
            _frames, sig, versions = self.persist[1]
            # (the sidecar's place: the cell's own centre, no anchor)
            return revisit.where((s + n) / 2, (w + e) / 2, s, w, n, e, revisit.sig(plans=sig, md=versions))
        except Exception:
            return None

    @property
    def persist(self):
        """(cache dir, (frames, signature, the map data's versions now)) or None: the revisit cache's key parts."""
        p = self._persist
        if p is None or self._versions_of is None:
            return p
        now = time.monotonic()
        if now - self._persist_at >= VERSIONS_RECHECK_S:
            self._persist_at = now
            try:
                v = self._versions_of()
            except Exception:
                v = None
            if v is not None and v != p[1][2]:
                p = self._persist = (p[0], (p[1][0], p[1][1], v))
        return p

    @persist.setter
    def persist(self, value):
        self._persist = value
        self._versions_of = None

    def _versions_now(self):
        """The map data's versions now (read now, not VERSIONS_RECHECK_S old), taken into persist; None without."""
        p = self._persist
        if p is None:
            return None
        if self._versions_of is None:
            return p[1][2]
        try:
            v = self._versions_of()
        except Exception:
            v = None
        if v is None:
            return p[1][2]
        if v != p[1][2]:
            self._persist = (p[0], (p[1][0], p[1][1], v))
        self._persist_at = time.monotonic()
        return v

    def _note_planning(self, key):
        """This process begins planning cell key: the versions it is planned with (store keeps it under them only)."""
        k = (int(key[0]), int(key[1]), int(key[2]))
        v = self._versions_now()
        with self._lock:
            self._planned_with[k] = v

    def has(self, key):
        """Are cell key's plans on disk (this run's, or the revisit cache's copy)? A stat or two, nothing read."""
        if os.path.exists(self._path(key)):
            return True
        if self.persist is None:
            return False
        import revisit
        if revisit.has(self.persist[0], "plans", self._revisit_key(key)):
            return True
        import bakepack
        import roadsurf
        if roadsurf.cell_tags(key):
            return False
        import roadz
        if roadz.hk_cell(key) or roadz.tlm_tags(key):     # (Switzerland's heights: no pack or archive has them)
            return False
        k = bakepack.plans_key(self.signature, key)
        if any(k in p.items and bakepack._matches(p, self._bake_expect()) for p in bakepack.packs(self.persist[0])):
            return True
        import decisions        # (a shared archive's block already downloaded: nothing fetched or unpacked here)
        return decisions.enabled() and decisions.has_plans(self.persist[0], self.signature, key, self.persist[1][2])

    def _bake_expect(self):
        import bakepack
        import roads            # (plans are made from the road facts: a pack of other facts is other plans)
        return {"bake_format": bakepack.BAKE_FORMAT, "plans_format": PLANS_FORMAT, "facts_format": roads.FACTS_FORMAT,
                "frames": FRAMES,
                "signature": self.signature, "switches": bakepack.switches(),
                "versions": json.loads(json.dumps(self.persist[1][2], sort_keys=True))}

    def _baked(self, key):
        """A baked pack's plans of cell key (bakepack.py: made offline for this map data and signature), or None."""
        import roadsurf
        import roadz
        if self.persist is None or roadz.hk_cell(key) or roadsurf.cell_tags(key) or roadz.tlm_tags(key):
            return None             # (packs are made without Hong Kong's data, the photo's road surfaces and the Swiss
                                    # measured heights)
        import io
        import bakepack
        got = bakepack.find(self.persist[0], bakepack.plans_key(self.signature, key), self._bake_expect())
        if got is None:
            got = self._decided(key)
            if got is None:
                return None
        with self._lock:
            self.stats["baked"] = self.stats.get("baked", 0) + 1
        return io.BytesIO(got)

    def _decided(self, key):
        """The shared decision archives' plans of cell key for this version (decisions.py: built by the project's
        builder, signed, checked when downloaded), kept in the revisit cache under this server's own key; or None."""
        import decisions
        if not decisions.enabled():
            return None
        got = decisions.plans(self.persist[0], self.signature, key, self.persist[1][2])
        if got is not None:
            import revisit
            revisit.store(self.persist[0], "plans", self._revisit_key(key), {"plans.npz": got},
                          where=self._where(key), code=revisit.format_marker("plans", plans_format()))
            with self._lock:
                self.stats["decided"] = self.stats.get("decided", 0) + 1
        return got

    def _kept(self, key):
        """The revisit cache's copy of cell key's plans (a file-like npz), or None."""
        if self.persist is None:
            return None
        import io
        import revisit
        got = revisit.load(self.persist[0], "plans", self._revisit_key(key))
        if got is None or "plans.npz" not in got[0]:
            return None
        return io.BytesIO(got[0]["plans.npz"])

    def store(self, key, plans, keeps, covers, opens, decks=None, persist=False, stage=None):
        """Write cell key's plans for the run's other processes; persist: also into the revisit cache (complete plans:
        nothing they read failed or was missing, Grader._plan_cell). stage: the cell's road stage's plans where its
        plans replaced some of them (grading._Planner._make_cell), kept beside them in the same file (its groups
        s*): never one without the other."""
        from roads import _spec_json

        meta = {"plans": _plans_meta(plans),
                "keeps": [float(hw) for _xy, hw in keeps], "covers": [float(w) for _xy, w in covers],
                "opens": [_spec_json(sp) for _xy, sp in opens],
                "decks": [float(half) for _k, _line, half, _rows in (decks or ())]}
        if stage is not None:
            meta["stage"] = _plans_meta(stage)
        arrays = {"meta": np.frombuffer(json.dumps(meta).encode("utf-8"), np.uint8)}
        try:
            _pack_plans(arrays, plans)
            if stage is not None:
                _pack_plans(arrays, stage, "s")
            _pack(arrays, "k", [xy for xy, _hw in keeps])
            _pack(arrays, "v", [xy for xy, _w in covers])
            _pack(arrays, "o", [xy for xy, _sp in opens])
            _pack(arrays, "g", [np.asarray(line, np.float64) for _k, line, _h, _r in (decks or ())])
            _pack(arrays, "r", [np.asarray(rows, np.float64) for _k, _l, _h, rows in (decks or ())])
            p = self._path(key)
            os.makedirs(self.dir, exist_ok=True)
            tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
            buf = io.BytesIO()          # (the bytes kept in hand: hashed and put in the revisit cache, not read back)
            np.savez(buf, **arrays)
            data = buf.getvalue()
            with open(tmp, "wb") as fh:
                fh.write(data)
            provenance = None
            import roadz
            # (Hong Kong's heights and Switzerland's cut cells stay on this computer: mpshare.local_only)
            shared = not (roadz.hk_cell(key) or roadz.tlm_tags(key))
            if persist:
                with self._lock:
                    v0 = self._planned_with.pop((int(key[0]), int(key[1]), int(key[2])), None)
                v1 = self._versions_now()
                if v0 is not None and v1 is not None and v0 != v1:
                    # (planned with other map data versions than the ones now: kept under neither, short for the run's
                    # other processes; R2: a plan begun on one weekly build was filed under the next one's key)
                    what = (", ".join(sorted(str(k) for k in set(v0) | set(v1) if v0.get(k) != v1.get(k)))
                            if isinstance(v0, dict) and isinstance(v1, dict) else "?")
                    log.warning("cell %s's plans: the map data's versions changed while they were made (%s); not kept",
                                key, what)
                    persist = False
                    with self._lock:
                        self._refused.add((int(key[0]), int(key[1]), int(key[2])))
            if persist and shared:      # (the marker of complete plans: the plans' own digest, cell and signature)
                provenance = json.dumps({"schema": 3, "sha256": hashlib.sha256(data).hexdigest(),
                                         "key": [int(key[0]), int(key[1]), int(key[2])], "frames": FRAMES,
                                         "signature": self.signature}, sort_keys=True,
                                        separators=(",", ":")).encode("ascii")
            # (made short of something, this run's other processes read it so: is_short. Short plans' marker comes
            # before them, complete plans remove it only after their replace: a reader between the two, or a replace
            # that failed, reads the old short plans short, never complete; tq431)
            if not persist:
                with open(p + ".short", "wb"):
                    pass
            os.replace(tmp, p)
            if persist:
                try:
                    os.remove(p + ".short")
                except FileNotFoundError:
                    pass
            # (known_complete: only plans whose complete inputs the grader saw; the digest binds the marker to this
            # file, and an interrupted replacement leaves none)
            marker = p + ".complete"
            if provenance is not None:
                with open(tmp, "wb") as fh:
                    fh.write(provenance)
                os.replace(tmp, marker)
            else:
                try:
                    os.remove(marker)
                except FileNotFoundError:
                    pass
            if persist and self.persist is not None:
                import revisit
                revisit.store(self.persist[0], "plans", self._revisit_key(key), {"plans.npz": data},
                              where=self._where(key), code=revisit.format_marker("plans", plans_format()))
                if shared:
                    import mpshare      # (a BeamMP session shares them: the hub sends them to the server)
                    mpshare.note_built(self.persist[0], self.signature, key)
        except (OSError, ValueError, TypeError):
            return False
        with self._lock:
            self.stats["written"] += 1
        return True

    def refused(self, key):
        """Did store keep cell key's complete plans as short (the map data's versions changed while they were made)?
        Asked once: the grader's own copy is short then too."""
        k = (int(key[0]), int(key[1]), int(key[2]))
        with self._lock:
            if k in self._refused:
                self._refused.discard(k)
                return True
        return False

    def is_short(self, key):
        """Were cell key's plans in this run's folder made short of something (store's persist false)? Read so, the
        reader's builds are not kept either (grading.Grader._plan_cell). The revisit cache's and baked packs' never are:
        nor the run's short plans once load read their complete copy instead (latework.py). Read by this thread's
        load: its marker as load saw it (_note_read); else the marker now."""
        got = self._read(key)
        if got is not _UNREAD:
            return bool(got)
        return os.path.exists(self._path(key) + ".short")

    def claim(self, key):
        """Before planning cell key: (state, False) when it is in the cache (or another process planned it while we
        waited); (None, True) when this process plans it (call release after store); (None, False) when it plans it
        without the lock (xproc.once)."""
        t0 = time.monotonic()
        if self.persist is not None:
            import mpshare      # (a BeamMP session: the server is sending this cell's plans; waited for a little)
            if mpshare.coming(self.persist[0], self.signature, key):
                while time.monotonic() - t0 < mpshare.COMING_WAIT_S:
                    if self.has(key):
                        got = self.load(key)
                        if got is not None:
                            with self._lock:
                                self.stats["shared"] = self.stats.get("shared", 0) + 1
                            return got, False
                    if not mpshare.coming(self.persist[0], self.signature, key):
                        break   # (missed: planned here)
                    time.sleep(0.1)

        holder = []

        def waiting():
            with self._lock:
                self.stats["waited"] += 1
            h = xproc._holder(self._path(key) + ".lock")
            holder.append(h[2] if h else None)
        got, mine = xproc.once(self._path(key) + ".lock", lambda: self.load(key), WAIT_S, on_wait=waiting,
                               live_s=LIVE_WAIT_S, live_note=f"cell {key}'s plans", trace="plan")
        if got is None:                     # (planned here: with the versions now, store's check)
            self._note_planning(key)
        waited = time.monotonic() - t0
        if got is not None and waited > xproc.POLL_S:
            with self._lock:
                self.stats["wait_s"] += waited
        if waited > LONG_WAIT_S:            # (a road tile "may be stuck": whose plan it waited for)
            log.warning("cell %s's plans: waited %.0f s for process %s making them (%s)", key, waited,
                        holder[0] if holder else "?", "they came" if got is not None else "made here after all")
        return got, mine

    def release(self, key):
        xproc.release(self._path(key) + ".lock")

    def busy(self, key):
        """Is a process planning cell key now (its claim's lock is there)? A stat, nothing opened (a lock open for
        reading cannot be released on Windows: xproc.once)."""
        return os.path.exists(self._path(key) + ".lock")


    # ---- road stages (grading._Planner._road_stage): made by one process of the run, read by the others ----
    # A cell's road stage (its roads' plans and kept strips, before its tunnels) is what the tunnels of the cells round
    # it are graded by, so every process that planned a cell made its neighbours' stages too: four processes planning a
    # first block's four cells each made all four stages (13.5 CPU-s a cell where 6.5 were its own, Fells Point,
    # 2026-11-13). The files, the claims and the wait are earthfast's (stageshare.rs): this is the plans' form of them.

    def _stage_path(self, key):
        return os.path.join(self.dir, "stage", f"{int(key[0])}_{int(key[1])}_{int(key[2])}.stage")

    def stage_claim(self, key, wait_s=None, hold=True):
        """Before making cell key's road stage: ((plans, keeps, short), False) when a process of this run made it (now,
        or while we waited for it); (None, True) when this process makes it (stage_store, then stage_release);
        (None, False) when it makes it without the claim (a less urgent holder, a wait past wait_s, a damaged file).
        hold false: the claim is never taken (the caller makes several stages at once on one interpreter lock: a
        process waiting for one of them would wait several times as long as making it itself); another process's
        stage is still read, and waited for while it is being made."""
        ef = _stage_ef()
        if ef is None:
            return None, False
        if self.fresh:  # (a late retry: a short stage of the run is not read, nor one kept over it here; a complete
            got = self.stage_load(key)      # one is read)
            return (got if got is not None and not got[2] else None), False
        path = self._stage_path(key)
        if not hold:
            got = self.stage_load(key)
            if got is not None or not ef.stage_busy(path):
                return got, False
        rank, prio = xproc._rank("demand")
        pid = os.getpid()
        t0 = time.monotonic()
        waited = False
        # (a result that does not read, damaged or cut short, is asked for once more with repair: checked under the
        # folder's lock it counts as none, so one process takes the claim and writes it again, the others wait for
        # that; before, it stayed "ready" for the run and every process made the stage without keeping it)
        for repair in (False, True):
            st, token = ef.stage_claim(path, rank, prio, pid, repair)
            while st == ef.STAGE_HELD:
                if time.monotonic() - t0 > (STAGE_WAIT_S if wait_s is None else wait_s):
                    return None, False
                if not waited:
                    waited = True
                    with self._lock:
                        self.stats["stage_waited"] = self.stats.get("stage_waited", 0) + 1
                xproc.check_cancel()        # (a block / road tile of a place a teleport left)
                st, token = ef.stage_wait(path, rank, prio, pid, STAGE_SLICE_MS, repair)
            if st != ef.STAGE_READY:
                break
            got = self.stage_load(key)
            if got is not None:
                break
            with self._lock:
                self.stats["stage_damaged"] = self.stats.get("stage_damaged", 0) + 1
        if waited:
            with self._lock:
                self.stats["stage_wait_s"] = self.stats.get("stage_wait_s", 0.0) + time.monotonic() - t0
        if st == ef.STAGE_READY:
            return got, False
        if st == ef.STAGE_MINE and not hold:
            ef.stage_release(path, token)
            return None, False
        if st == ef.STAGE_MINE:
            with self._lock:            # (the claim's owner token: stage_store and stage_release act only as its owner)
                self._stage_tokens[tuple(int(v) for v in key)] = token
        return None, st == ef.STAGE_MINE

    def stage_release(self, key):
        ef = _stage_ef()
        with self._lock:
            token = self._stage_tokens.pop(tuple(int(v) for v in key), 0)
        if ef is not None and token:
            ef.stage_release(self._stage_path(key), token)

    def stage_store(self, key, plans, keeps, short, decks=None):
        """Cell key's road stage for the run's other processes (short: made short of something, read so; decks: the
        identity of the corrected decks it was made under, grading.deck_patches_id). False when it could not be
        written, or the claim is no longer this process's (they make it themselves)."""
        ef = _stage_ef()
        if ef is None:
            return False
        with self._lock:
            token = self._stage_tokens.get(tuple(int(v) for v in key), 0)
        if not token:
            return False
        meta = {"plans": [{"fid": fid, "half": p.half, "abut": list(p.abut), "road_half": p.road_half,
                           "rid": int(p.rid), "rank": int(getattr(p, "rank", -1)),
                           "max_wall": float(p.max_wall), "cut": p.cut is not None,
                           "bank": getattr(p, "bank", None) is not None, "steep": bool(getattr(p, "steep", False)),
                           **({"surface_width": True} if getattr(p, "surface_width", False) else {}),
                           **({"built": True} if getattr(p, "_built", False) else {}),
                           "widen": getattr(p, "widen", None) is not None}
                          for fid, p in plans],
                "keeps": [float(hw) for _xy, hw in keeps], "short": bool(short), "decks": decks}
        arrays = {}
        try:
            _pack(arrays, "p", [p.xy for _f, p in plans])
            _pack(arrays, "z", [p.z for _f, p in plans])
            _pack(arrays, "c", [p.cut for _f, p in plans if p.cut is not None])
            _pack(arrays, "b", [p.bank for _f, p in plans if getattr(p, "bank", None) is not None])
            _pack(arrays, "w", [p.widen for _f, p in plans if getattr(p, "widen", None) is not None])
            _pack(arrays, "k", [xy for xy, _hw in keeps])
            rows = [(n, a.dtype.str, [int(d) for d in a.shape], np.ascontiguousarray(a).tobytes())
                    for n, a in arrays.items()]
            ok = bool(ef.stage_put(self._stage_path(key), json.dumps(meta).encode("utf-8"), rows, os.getpid(),
                                   token))
        except (OSError, ValueError, TypeError):    # (plans of mixed arrays, a full disk: each process makes its own)
            return False
        if ok:
            with self._lock:
                self.stats["stage_written"] = self.stats.get("stage_written", 0) + 1
        return ok

    def stage_load(self, key):
        """(plans, keeps, short, the identity of the corrected decks it was made under) of cell key's road stage as
        a process of this run made it, or None."""
        from grading import Plan, set_widen
        ef = _stage_ef()
        if ef is None:
            return None
        try:
            got = ef.stage_get(self._stage_path(key))
            if got is None:
                return None
            meta = json.loads(bytes(got[0]).decode("utf-8"))
            f = {n: np.frombuffer(data, np.dtype(dt)).reshape([int(d) for d in shape])
                 for n, dt, shape, data in got[1]}
            lists = {g: (_split(f, g) if g + "_n" in f else []) for g in ("p", "z", "c", "b", "w", "k")}
            plans, cuts, banks, widens = [], iter(lists["c"]), iter(lists["b"]), iter(lists["w"])
            for m, xy, z in zip(meta["plans"], lists["p"], lists["z"]):
                pl = Plan(xy, z, m["half"], tuple(m["abut"]), next(cuts) if m["cut"] else None, m["road_half"])
                pl.rid, pl.max_wall = m["rid"], m["max_wall"]
                pl.rank = int(m.get("rank", -1))
                pl.steep = bool(m.get("steep", False))
                pl.surface_width = bool(m.get("surface_width", False))
                pl._built = bool(m.get("built", False))
                pl.bank = next(banks) if m.get("bank") else None
                if m.get("widen"):
                    set_widen(pl, next(widens))
                plans.append((m["fid"], pl))
            if len(plans) != len(meta["plans"]) or len(lists["k"]) != len(meta["keeps"]):
                return None
            keeps = list(zip(lists["k"], meta["keeps"]))
        except (OSError, ValueError, KeyError, TypeError, StopIteration):   # (damaged: made here)
            return None
        with self._lock:
            self.stats["stage_read"] = self.stats.get("stage_read", 0) + 1
        return plans, keeps, bool(meta.get("short")), meta.get("decks")


    # ---- carriageway regions (grading._Planner._cw_region): solved once a run, read by every process ----

    def _region_path(self, tag, home):
        return os.path.join(self.dir, "cw", tag, f"{int(home[0])}_{int(home[1])}_{int(home[2])}.npz")

    def region_load(self, tag, home):
        """Return the region's parts and profiles, its failed marker, or None on a cache miss."""
        try:
            with np.load(self._region_path(tag, home), allow_pickle=False) as f:
                meta = json.loads(bytes(f["meta"]).decode("utf-8"))
                if meta.get("failed"):
                    return {"parts": [], "prof": {}, "failed": True}
                lines, cx, cz = _split(f, "l"), _split(f, "x"), _split(f, "q")
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):   # (damaged: planned again)
            return None
        parts, prof = [], {}
        for m, ln in zip(meta["parts"], lines):
            key = tuple([m["key"][0]] + [float(v) for v in m["key"][1:]])
            parts.append((key, ln, bool(m["br"]), m["cls"], m["fid"], float(m.get("lv", 1.0 if m["br"] else 0.0)),
                          float(m.get("half", 5.0))))
            if m["chain"] >= 0:
                prof[key] = (cx[m["chain"]], cz[m["chain"]])
        return {"parts": parts, "prof": prof}

    def region_store(self, tag, home, got):
        chains, idx = [], {}
        for key, (xy, z) in got["prof"].items():
            if id(xy) not in idx:
                idx[id(xy)] = len(chains)
                chains.append((xy, z))
        meta = {"parts": [{"key": list(q[0]), "br": bool(q[2]), "cls": q[3],
                           "fid": q[4] if isinstance(q[4], (str, int, type(None))) else str(q[4]),
                           "lv": float(q[5]) if len(q) > 5 else (1.0 if q[2] else 0.0),
                           "half": float(q[6]) if len(q) > 6 else 5.0,
                           "chain": idx[id(got["prof"][q[0]][0])] if q[0] in got["prof"] else -1}
                          for q in got["parts"]]}
        if got.get("failed"):
            meta["failed"] = True
        arrays = {"meta": np.frombuffer(json.dumps(meta).encode("utf-8"), np.uint8)}
        try:
            _pack(arrays, "l", [np.asarray(q[1], np.float64) for q in got["parts"]])
            _pack(arrays, "x", [np.asarray(xy, np.float64) for xy, _z in chains])
            _pack(arrays, "q", [np.asarray(z, np.float64) for _xy, z in chains])
            p = self._region_path(tag, home)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as fh:
                np.savez(fh, **arrays)
            os.replace(tmp, p)
        except (OSError, ValueError, TypeError):
            return False
        return True

    def region_claim(self, tag, home):
        """As claim, for a carriageway region."""
        return xproc.once(self._region_path(tag, home) + ".lock", lambda: self.region_load(tag, home), WAIT_S)

    def region_release(self, tag, home):
        xproc.release(self._region_path(tag, home) + ".lock")


def _newest(d, depth=2):
    """The newest mtime of folder d and the folders up to depth levels below it (a run's anchor and signature
    folders: new cells change only their own folder's time)."""
    t = os.path.getmtime(d)
    if depth:
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        t = max(t, _newest(e.path, depth - 1))
        except OSError:
            pass
    return t


def prune(root, keep_s=KEEP_S, now=None):
    """Remove the run folders under root not written to for keep_s (server start)."""
    now = time.time() if now is None else now
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    n = 0
    for name in names:
        d = os.path.join(root, name)
        try:
            if now - _newest(d) > keep_s:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        except OSError:
            continue
    return n
