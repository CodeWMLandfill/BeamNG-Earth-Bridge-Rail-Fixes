# Changelog

## v0.7.4

### Wave 22-29 Stacked Interchanges, Tunnel Headroom, Seam Fill, BVH Culling & Pier Reconciliation
- **Multi-cell railway span & crossing caches (`railways.py`):** Adds GC-safe `WeakKeyDictionary` caches for `_cell_bridge_spans` and `_ROAD_CROSSINGS_MEMOS` to eliminate repeated `level_ranges` / `specs_fn` / `enu_xy` work across overlapping elevated rail windows.
- **Twin soffit cap, graph-distance abutment lifts & braided-ramp stacking (`roads.py`, `grading.py`):** Caps lateral `_interior_soffit_reqs` boosts by reachable parallel-twin elevation; replaces 2D Euclidean `hypot` with bridge-chain graph distance in `grading.bridge_lifts`; prevents false vertical stacking on transitioning/side-by-side merge ramps, steep end-on snaps (`END_ON_MAX_GRADE = 0.22`), and colliding stacked-deck measurements in `BridgeProfiles._observed`.
- **Portal clearance & raised-arch surface clamping (`portals.py`):** Preserves `>= 3.65 m` sloped portal box floors when overhead clearance permits, clamps raised non-concrete arches against covered interior ground clearance, and caps steep narrow ramp twin-boosted roofs below overhead crossing roads.
- **Abutment continuous C1 ribbon stripe, buried tunnel-crown preservation & relaxed-tail filtering (`roadmesh.py`):** Falls back to standard `0.22..0.42 m` edge stripes on unmarked abutment ends when no narrow (`< 0.22 m`) collinear line covers the end within `15.0 m`, widens abutment mark corridor matching to `0.90 * (half_w + PARAPET_W)` so narrow parapet-offset bridges see outer-edge approach lines, replaces stub dashes with continuous C1 arc-length ribbon stripes strictly along paved deck/approach asphalt using an endpoint-clamped `0.25 m`-binned median local deck-Z profile (checking unmerged constituent deck components so wider neighbors cannot mask narrow deck voids, and guarding against under-curb fascia overlaps), preserves buried tunnel crowns (checking centroid clearance outside ramp shoulders) from lateral `cr_pos_r` culling beside adjacent sub-grade ramp shoulders, and filters `_relaxed_deck_top_tris` to emit only actually shifted segments so unrelaxed flat tails do not bury overlapping upper-deck markings.
- **Open-tunnel underpasses, portal depth, halo protection, twin-interior lift caps & wide/short-deck soffit carving (`grading.py`):** Dips `:tun` open-tunnel sections (including parallel/grazing under-deck runs) under crossing bridges, protects built open-tunnel carriageways and unreliable interior bridge slabs (`_unreliable_interior_deck_mask`) inside exterior `TUNNEL_KEEP_M` halos, avoids rail-chord over-inflation in `_get_deck_ceil_cache`, preserves at-grade open-tunnel endpoint T-junctions in `_crosses_higher_built_plan`, excludes ground roads crossing parallel twin-deck interiors from `_end_lift_raw_calc` approach lift caps when `sol is None` and `TWIN_ON`, handles interior T-junction, lateral near-portal, and skewed-overhang bridge approaches with `|dz| <= 1.5 m` BFS hop guards, accounts for arch crown cover and trimmed portal gaps, caps long-span interior crossing checks at `AT_GRADE_REACH_M`, adds wide/short-deck near-abutment soffit carving past the `1.65 m` abutment seat pad, and clamps parallel higher-road outer edges overlapping lower bridge transitions.
- **OBB prism pair-pruning, Space-Claim BVH culling, coupled PGS clearance lift, Minkowski pier exclusion, stale-pier reconciliation, tunnel-store pier lookup & shallow tunnel-ramp starts (`grading.py`, `roads.py`):** Adds sound cosine-gated ENU OBB prism broadphase/SAT pruning and layer-aware bottom-up ENU `_SpaceClaimBVH` culling + `64 m` spatial tiling in `grading.py` (with hot-loop vectorization in `_built_road_footprint_mask`, `_seat_joined_abut_approaches`, `_clamp_open_tunnels`, `_guard_cw_fast`, and `_guard_burial_fast`), adds pure-NumPy `roads._pgs_coupled_clearance` (including same-level flush T-junction branch weld capping and propagation) to close marginal overhanging soffit clearance deficits while keeping pinned abutments and grade caps intact, adds pre-placement rotation-invariant Minkowski exclusion and batched prechecks in `roads.pier_sites`, reconciles stale cross-component bridge piers after publish in `BridgeProfiles._reconcile_stale_piers` (versioning `_piers_ver` for `ChainView._mapped_piers`), reuses region-matched graded `TunnelProfiles` stores in `BridgeProfiles._tunnel_profiles` so piers do not land in active tunnel bores, keeps degenerate shallow open tunnel starts open in `_build_tunnel_secs`, and avoids unnecessary roof capping on short low-arch tunnels in `_low_arch_cover_base`.

## v0.7.3

### Upstream `v1.11.4-beta` & `v1.11.5-beta` (`fast_min=702/703`) `full_solver` Compatibility
- **Restores `full_solver` (`server_v5`) routing on `BeamNG.Earth v1.11.4-beta` (`fast_min=702`) and `v1.11.5-beta` / `dev.765..766` (`fast_min=703`):** Bumps `MAX_V5_SOLVER_FAST_VERSION` in `resources/patch_server.py` from `700` to `703`.
- **Forward-compat shims in `payload/server_v5/`:** Adds `AIRPORTS_POINTER`, `_no_airports`, `airports_of(holder)`, `airport_free(elev)`, `far_policy_r`, `far_global_tag`, and `far_tag` in `blockworker.py`; `frames_dir(root)` in `plancache.py`; `_MirrorTmp` and `start_pruner(cache_dir)` in `mapdata.py`; `MAX_GRADED_LEVEL`, `MIN_GRADED_ZOOM`, `graded_level`, and `graded_zoom` in `airportgrade.py`; and `message_materials(layers)` in `surface.py`.

## v0.7.2

### Upstream `v1.11.4-beta` & `v1.11.5-beta.dev.765` Compatibility + Wave 13-24 Archetype Fixes
- **Upstream `v1.11.4-beta` & `v1.11.5-beta.dev.765` `roads.lua` compatibility (`resources/patch_server.py`):** Updates `nextWalk_viewAt` section detection for the hoisted `local walkEntryKey` layout above `M.nextWalk`, and adds `update_defer_deck_col` unpatch support for byte-exact restore roundtrips.
- **Wave 13-24 bridge, tunnel, railway & solver fixes (`v3=92 / v4=91 / v5=100` modules):**
  - *Bridges, Decks & Seams (`roads.py`, `roadmesh.py`):* Adds 2-hop cross-cell dual spec sync, sparse `edge_floors` masking, `<= 6.0 m` coplanar fork-stub dedup, pinched dual-motorway width capping, staggered abutment centerline ground snapping, soffit/underpass headroom floor protection during deck smoothing, arch-preserving kink relaxation, curved `_rp_orig` arc-length projection, and off-road NaN mark fill & abutment lip feathering.
  - *Underpasses & Grading (`grading.py`):* Extends `sag_extra` soffit carving to `20..30 m` spans, clamps raised-approach apron pokes via `_deck_surface_ceil`, keeps short open-abutment spans unburied under `1.5..4.5 m` ridges, and adds junction-pinned continuous-run steep underpass fallback.
  - *Tunnels & Solvers (`portals.py`, `amg_esdf.py`, `hermite_twist.py`, `clothoid_ease.py`, `spectral_cert.py`):* Adds centerline-split flat cut-and-cover box roofs, low-tube flare-joint lift caps, low-cover portal lip retraction, `O(m)` Toeplitz biharmonic solver, and Eikonal/Hodge-Helmholtz clearance cuts.
  - *DEM-Void & Mesh Hardening (`19` server modules):* Hardens `railstationmesh`, `railunderpass`, `railbridges`, `railcrossings`, `railprofile`, `busstationmesh`, `plazas`, `carriageways`, `medians`, `islands`, `riverlines`, `sidewalks`, `fences`, `bridgetypes`, `surface`, `tunnellids`, `roadcorners`, `roundabouts`, `roadlanes`, `roadsmooth`, and `streetfront` against non-finite DEM/geometry edge cases.

## v0.7.1

### Upstream `v1.11.3-beta` & `dev.741` Compatibility Hotfix
- **Fixed `BeamNG.Earth v1.11.3-beta` road-corner & vegetation crash:** Updated `server_v4` (`roads.road_specs` `passages` keyword argument called by `roadcorners.py`, and `vegetation` cache/verdict helpers called by `blockworker.py`) alongside `server_v3`/`server_v5` `road_specs(..., passages=True)` signatures.
- **Added `dev.741` `picnic` compatibility:** Added `osm_fn` and `pending_fault` helpers in `server_v5/picnic.py`.

## v0.7.0

### `v1.11.3-beta` Compatibility Fix, Wave 4-12 Global Archetype Fixes & Full Lua/Solver Hardening
- **`v1.11.3-beta` (`earthfast` `700`) capability routing & `dev.728` added-module support (`resources/patch_server.py`):** Fixes the issue on `BeamNG.Earth v1.11.3-beta` where `fast.MIN_VERSION = 700` routed to `server_v5` (`dev.728`) and crashed `revisit.scope(local=True)` (`TypeError`) during secondary loading passes, causing initially fixed bridges to revert and persist broken in cache. Capability-detects `admit` + `revisit.scope(local=...)` to route `v1.11.3-beta` cleanly to `server_v4` (`86` modules) while adding `V5_ADDED_OVERLAY_MODULES` install/restore support for `dev.728` (`96` modules). Invalidates prior cached tile plans (`PLANS_FORMAT = 9103` on `v3`, `9121` on `v4`, `9221` on `v5`).
- **Wave 4-12 Stratified Archetype Fixes (`905 / 2,615` archetypes cleared covering `6,582,120 / 8,949,780 = 73.55%` worldwide structures; Top-50 Global Bridges `49 / 50 = 98.0%`):**
  - *Bridges, Decks & Overpasses (`roads.py`, `roadmesh.py`, `cdae.py`):* Fixes `n == 3` and penultimate-vertex crest dihedral tent folds, symmetric staggered twin leveling with `2..6 m` soffit fade protection, row-aligned `_rp_orig` deck-skin reach parity, perpendicular rib-separation dihedral easing, uppermost overlapping deck mark snapping, and `_smooth_trimmed_abut_notch` chamfer parity across deck skins.
  - *Stacked Viaducts, Underpasses & Solvers (`grading.py`, `gradesep.py`, `amg_esdf.py`, `clothoid_ease.py`, `spectral_cert.py`, `hermite_twist.py`, `jointsolver.py`, `harmonic_seam.py`):* Protects sibling underpass troughs during peel checks, pins grade-separated dipped underpasses/abutments against two-hop snap domino lifts, splits diamond/dumbbell mid-polyline T-junctions on choked steep fallbacks, and adds exact upper-envelope grade-cap projection, 3-tier stacked middle-deck equilibrium, and Tarjan-SPFA cycle detection.
  - *Tunnels & Railways (`portals.py`, `tunnellids.py`, `railways.py`, `railprofile.py`, `winding_bore.py`):* Adds split-lift clear stacked sub-run headroom preservation, `th >= 3.95 m` vault crown lateral cull parity, and multi-bore/railway crossing clearance hardening.
- **Client Lua `NaN`/`inf`/`nil` Hardening (`mod/beamng_earth/lua/`):** Guards streaming terrain, governor token bucket, wet/aquaplane tire physics, winter AI floors, road geometry, and rebase paths against non-finite inputs across `189 / 189` Lua test checks.

## v0.6.17

### Wave 3 Archetype Fixes: Underpass Prisms, Skewed Decks, Cross-Cell Railways & Low-Arch Skirts
- **Underpass centerline membership & ramp_envelope guard:** Separates true centerline crossings from 4 m shoulder overlap in `grading._lower_solved_underpasses`, adds a lazy `5%` peak joined-ramp retry and drop slack when ground sits above non-raised decks, and prevents mid-road T-junction clustering in `grading.ramp_envelope` from yanking dipped underpasses back to elevated abutments (`PLANS_FORMAT = 9102` on `v3`, `9120` on `v4`, `9220` on `v5`).
- **Cliffed multi-span joints, skewed deck relaxation & girder-trapped fill marks:** Relaxes `> 17.5%` multi-span chord joints and bounds twin-deck leveling (`roads._relax_multi_span_joints`, `_level_twins`), weights curved sloped deck relaxation by perpendicular triangle altitude (`roadmesh._relax_pinched_edge_z`), and rejects plunging synthetic abutment fill dashes while widening girder-depth road exclusions (`roadmesh._pts_conflict_with_decks`, `_fill_post_clean_abutment_mark_voids`).
- **Cross-cell linear-reference & railway demotion guards:** Prevents un-rebased clipped multi-cell range copies, multi-part fallback unions, and opposite-kind bridge/tunnel overlaps in `roads._overlap_ranges` / `_cross_level_ranges`.
- **Low-arch tunnel skirt clearance:** Excludes exterior `ARCH_SIDE_M` skirts and floor-level vault shoulders from burying parallel cut/frontage roads in `roads._block_arch_raise` while preserving crossing-road vault cover (`roads._arch_part_hits_lower_other_road`).

## v0.6.16

### Wave 2 Archetype Fixes: Underpasses, Approach Widths, Deck Seams & Parallel Tunnels
- **Underpass lift caps & wide-motorway clearance:** Excludes junction arms already rising with parallel twin abutments in `grading._end_lift_calc`, honors `span_interior_crossing` for short raisable overpasses in `grading.bridge_lifts`, and aligns `roads.BridgeProfiles._solve` `near_x` skip radius to `DECK_ROAD_HALF` so outer lanes of wide motorways keep full headroom (`PLANS_FORMAT = 9101` on `v3`, `9119` on `v4`, `9219` on `v5`).
- **Approach width preservation & lateral deck edge clearance:** Prevents bridge-only dual-carriageway pairing from shrinking one-way ground dual specs in `roads._bridge_specs_local` (`FACTS_FORMAT = 9040` on `v3`/`v4`, `9041` on `v5`), recognizes partial-range ground complements in `roads._widen_unmapped_minor_bridges`, and samples lateral deck edges in `roads._clear_deck_edge_ground` / `_deck_profile`.
- **Deck twist kinks, collinear bridge sub-spans & wide-deck markings:** Caps chain-skip branch approach lifts (`grading._Planner._chain_skip_lift_cap`), relaxes tight curved sloped deck edges (`roadmesh._relax_pinched_edge_z`), deduplicates collinear cell-clipped bridge sub-spans (`roads._bridge_part_dup`), and fills wide oblique deck skin abutment marking voids (`roadmesh._fill_post_clean_abutment_mark_voids`).
- **Parallel tunnel bore merging & trimmed portal re-clipping:** Widens parallel bore merge overlap to `0.85 m` and clamps outer walls away from third parallel bores (`roads._make_part_jobs`), and re-clips trimmed portal headwalls outside sibling bore clearance prisms (`roadmesh.tunnel`).

## v0.6.15

### Global Archetype Fixes: Cell Borders, Piers, Underpasses, Tunnels & Railways
- **Cross-cell dual specs, rail approach cliffs & pier grounding:** Prevents mismatched-lane copies from shrinking cross-cell dual carriageway widths (`roads._sync_cross_cell_dual_specs`, `FACTS_FORMAT = 9039` on `v3`/`v4`, `9040` on `v5`), includes railway crossings and endpoint dedup keys in short-stub junction raises (`grading._end_lift_raw_calc`, `_ground_table`), and anchors bridge-span terrain queries in `roads.pier_sites` so region-split grading preserves consistent under-deck pier footing bounds.
- **Underpass clearance, stacked decks & sloped soffits:** Preserves span identity in `grading.bridge_chain`, skips mid-viaduct mainline obstacle pinning on short joining gore stubs, keeps non-crossing wide parallel twins co-level in `roads._deck_stacks`, and scales unprofiled downhill bridge soffit sag allowance in `grading._apply_under_deck_bounds` (`PLANS_FORMAT = 9100` on `v3`, `9118` on `v4`, `9218` on `v5`).
- **Tunnel portals, headroom & bore clearance:** Skips overhead `arch_raise` soil quads lying strictly above tunnel roofs (`cdae.inspect_portal_terrain_clearance`), preserves full-height and steep-ramp bore clearance prisms while safely capping intersecting portal overhead roads (`portals._cap_chunk_th_under_surface`), and keeps vertical portal cliff holes punched (`roads.spare_carriageways`).
- **Railway classification, motorway masking & curvature headroom:** Restores `railways.wear` parity with `raildrawn`, keeps maximum motorway half-width across duplicate multi-cell copies (`railways`, `rails.tile_chunks`), makes multi-cell rail bridge retention symmetric (`railways._merge_multicell_bridges`), and evaluates geodetic elevation samples in frame ENU for long-span curvature headroom (`railways.flat_rail_crossing`, `_coarse_underpasses_single`).

## v0.6.14

### `server_v5` Upstream Compatibility, Divided Overpass Alignment, Underpass & Seam Fixes
- Adds `server_v5` 31-module `full_solver` overlay for `BeamNG.Earth` `v1.11.3-beta` / `dev.728` (`earthfast` `700`), narrowing `server_v4` to `earthfast` `698..699` while keeping automatic client and reporter fallback for newer builds.
- Aligns opposing one-way divided-highway twin abutments up to `28 m` with hillside edge clearance (`roads._align_staggered_bridge_abutments`) paired with an unconditional valley/underpass soffit-burial guard past `8.5 m`, seals deck gores (`roadmesh._apply_stepped_median_reach`, `_median_gaps`), prevents abutment-tip parapet flare (`roadmesh.deck`), fixes tapered abutment lift (`roadmesh._ramp_to_open_abuts`), drops bogus median-side sidewalks on opposing twin decks (`roads.deck_walks`), and trims joined-approach walk cuts (`roads._trim_deck_walk_cut_for_approach`).
- Adds post-dip signed underpass re-solve (`grading`), elevated index-dash guard, monotonic upper-deck trim, pointwise abutment seating (`grading._joined_abuts_cache_get`, `_seat_joined_abut_approaches`), open tunnel mouth cliff hole preservation (`roads.spare_carriageways`), co-level parallel embanked ramp underpass guard (`grading._lower_solved_underpasses`), and `roadmesh.build(..., ground=...)` skin trim parity with edge-stripe clearance (`PLANS_FORMAT = 9099` on `v3`, `9117` on `v4`, `9217` on `v5`).

## v0.6.13

### Critical Rail Profiling Hotfix, Upstream `roads.lua` Compatibility & Safety Hardening
- Fixes `AttributeError: roads.CHAIN_SNAP_M` in `railprofile._propagate_switch_lifts` across all four payload tiers (`server`, `server_v2`, `server_v3`, `server_v4`) when profiling rail regions containing both a bridge join lift and a tunnel end.
- Adds `nextWalk_viewAt` fallback support in `resources/patch_server.py` for upstream `roads.lua` refactors (`4f148c1d1`, per-tile walk-cost cache) with byte-exact roundtrip unpatching across `v1.10.1-beta` through `origin/dev`.
- Fixes convex embankment abutment apron culling in `roadmesh._abut_embt_wing_mask` (using local 1 m terrain rather than the 2 m step envelope for burial checks), requires bridge proximity (`<= 18 m`) in `buildings._is_bridge_tend_pillar` before dropping named bridge houses, and namespaces add-on `PLANS_FORMAT` / `FACTS_FORMAT` keys into the `9000+` range to prevent upstream revisit/bakepack cache collisions.
- Adds bidirectional (reverse overlay -> upstream) export validation in `resources/patch_server.py` and switches Linux onedir patch/unpatch writes to `_atomic_write_bytes`.

## v0.6.12

### Bridge Abutments, Divided Overpasses, Rail Tracks, River Seams & Packaging Hardening
- Aligns staggered twin bridge abutments, equalizes C-D and divided overpass abutments, matches wider multi-lane ground approach ends on partial bridges, and filters spurious deck joint shifts (`roads`, `grading`, `roadmesh`, `PLANS_FORMAT = 96` on `v3` / `114` on `v4`).
- Rejects stale pre-bridge LiDAR elevations, preserves elevated LiDAR dips and soffit floors, clears crossing cores on long/sunken spans and lateral viaduct overlaps, and clamps core fill (`roads`, `grading`, `roadmesh`).
- Trims parallel upper decks over lower decks, feathers deck trims, tapers deferred noise walls and unparapeted ledges, blends at-grade curb islands, shields ground aprons, and fixes sidewalk walks, river seams, median seating, retaining wall materials, footbridge deduplication, and surface quay filtering (`roads`, `grading`, `roadmesh`, `fences`, `guardrails`, `islands`, `medians`, `riverlines`, `roadsurf3`, `roadsurf3_decks`, `seatiles`, `buildings`, `surface`).
- Preserves physical abandoned, disused, and historic railway tracks when physical rail attributes remain present (`railways`).
- Expands `server_v3` (32 modules) and `server_v4` (31 modules) overlays, adds PEP 562 `__getattr__` export inspection in `resources/patch_server.py`, and adds strict AST PyInstaller PYZ import allowlist auditing in `.github/workflows/upstream-compat.yml`.

## v0.6.11

### BeamNG.Earth 1.11.0-beta / 1.11.1-beta / dev.685+ Compatibility & CI Hardening
- Adds full `BeamNG.Earth` `1.11.0-beta`, `1.11.1-beta`, and `1.11.1-beta.dev.685+` compatibility with a dual `1.10.x` + `1.11.x` client `roads.lua` patcher supporting the upstream `geoRenderOnly` refactor, `deckCol1` / `leanDeck` streaming, and `trackInstalledDeck` while preserving byte-exact roundtrip unpatching across both generations.
- Adds the `server_v4` 17-module `full_solver` overlay (`fast.MIN_VERSION` `698..720`) forward-ported cleanly onto `v1.11.1-beta.dev.685+` while keeping `server_v2` and `server_v3` (`1.10.1-beta`) untouched.
- Hardens `roads.lua` `hasRailCol` unpatching for upstream post-PR rail-collider refactors and clarifies the `enableOneHotkeyReport` Controls -> Bindings description in `beamngEarth_addon.json`.
- Adds automated `.github/workflows/upstream-compat.yml` CI validating latest upstream beta and `dev.*` releases with CArchive, PYZ, LuaJIT 2.1 syntax, and byte-exact SHA-256 restore checks.

## v0.6.10

### Active Shoulder Guards, Inland Water Clearance, Gore Aprons & Rail Speedup
- Vectorizes large-component harmonic relaxation in `railprofile._propagate_switch_lifts` to eliminate dense urban rail-yard stalls (`railprofile`).
- Separates active vs demoted owner ceilings in `_guard_lower_built_road_burial` and `_guard_built_carriageways_and_shoulders`, expands direction-aligned cover matching in `_open_abuts_cache_get._match_ab`, adds a `12 m` outer cut batter plus `4.5 m` lateral skirt taper in `_apply_under_deck_bounds`, copies water surfaces into approach evaluation with `WATER_MAX_LIFT = 4.0` and `_water_kept_others` stub exclusion (`grading`, `PLANS_FORMAT = 94`).
- Clips roadside gutters cleanly to surviving sidewalk runs (`_clip_gutter_to_walks`), uses water surface height and `WATER_SURFACE_CLEAR_M = 1.0` for unnavigable river spans in `BridgeProfiles._water`, preserves bank-to-bank crossings across carved channels via `_steep_bank_top`, and isolates foreign tunnel approaches cleanly in `_other_ground_roads` (`roads`).
- Excludes transition aprons from `_trim_parallel_deck_over_ground` and clamps ground-to-apron trims tightly to `deck_outer` (`roadmesh`).

## v0.6.9

### Shoulder Raster Guards, Gore Seals, Profile Smoothing & Cache Pruning
- Guards built road carriageways and outer shoulder bands against rasterized heightfield triangle encroachment (`_guard_built_carriageways_and_shoulders`), tightens spatial grid indexing in `_get_deck_ceil_cache` and `_joined_abuts_cache_get` (`grading`, `PLANS_FORMAT = 93`).
- Avoids pulling ground-joined approach ends onto adjacent parallel decks in `_tie_beside`, smooths steep end-segment bridge profile cliffs in `_clamp_deck_segment_cliffs` and bounded `_lift_smooth`, uses `_concave_majorant` for steep-chord `curve_profile` fallbacks, and repairs acute shared-endpoint fork reaches in `_fix_shared_and_outer_deck_reach` (`roads`).
- Seals V-gore voids beside adjoining same-level ground carriageways (`_seal_deck_gore_to_ground`), prevents wrong-way opposite median false hits across acute forks (`_median_gaps`), keeps `parapet_runs` aligned on stepped medians without floating overhangs or ground-crossing barrier stubs, trims overlapping ground markings beside elevated decks, closes sloped seam caps in `_tie_parallel_stepped_decks`, extrapolates cut deck slopes safely in `_reach_past`, and applies narrow-shoulder endcap clipping tolerances in `_trim_nose_parapet_runs` (`roadmesh`).

## v0.6.8

### Underpass Clearance, Deck Gore Trimming, Tunnel Portals & Pier Cap Fixes
- Protects dipped underpasses in `share_corridors`, aligns shared side-road abutment fills, avoids shielding interior bridge soffits behind adjacent parallel ground abutments, ramps unjoined dead-end minor roads under short low spans (`_resolve_dead_ends`), preserves `xs_floor` end propagation into junction roads, and carves soffit clearance beneath open-abutment short spans (`grading`, `PLANS_FORMAT = 92`).
- Uses bounded multi-slot LRU caches for `Plan._deck_ceil_cache` and joined abutment lookups (`grading`), and samples cross-width plus staged ground in tunnel/portal fitting while culling lower-bore crowns overlapping sibling bores (`roads`, `portals`).
- Caps deck-easing steps across Y-forks, skips diverging/vertical ramps in `_level_twins`, handles twin deck stacking after Y-forks, and trims overhanging bridge sidewalks above parallel ground carriageways (`roads`).
- Trims narrow stepped parallel decks over ground carriageways, performs symmetric gore trimming against raw context ribbons, clips fixed deck markings cleanly to slab wings and against conflicting decks in multi-interval abutment void healing, adds concrete-surface abutment ground aprons under terrain paint, and omits buried column tops in `_pier` (`roadmesh`).

## v0.6.7

### Gradesep, Steep Overpasses, Cross-Cell Dual Sync & Skewed Markings
- Preserves sea-level road tunnels beneath unraisable trunk/motorway crossings when ground geometry cannot reach full headroom above sea floor, and suppresses spurious collinear portal-continuation bridge spans (`gradesep`).
- Adds steep-chord vertical profile handling and single-peak short-span steep clearance envelopes (`curve_profile`), avoids false at-grade junction capping below abutment ground height (`_path_curve`), widens unmapped minor bridges bounded by side streets (`_widen_unmapped_minor_bridges`), samples off-centerline skewed underpass corridors in `BridgeProfiles`, unifies cross-cell dual carriageway `Spec` synchronization across cell boundaries (`_sync_cross_cell_dual_specs`, `FACTS_FORMAT = 37`), and keeps skewed tile-clipped deck markings inside deck end rows (`_deck_chunks`, `roads`).
- Adds bounded `_steep_climb_cap` for low approaches on steep bridges, hillside/short-stub guards in `fill_abutment`, downward `_grade_match_calc` clamping, off-centerline overhang dipping in `_lower_solved_underpasses` with ground-fork abutment pinning (`_ground_pins`), unprofiled chord soffit guards, and joined-abutment clamping safety (`grading`, `PLANS_FORMAT = 91`), plus upward-facing coplanar parapet cap deduplication (`roadmesh`).

## v0.6.6

### Twin Ramp Continuity, Underpass Burial Guard & Deck Subdivision Fixes
- Bounds `_level_twins` floor-restoration lifts to `z_orig + floor_lift` so negative twin deltas never push uncoupled ramp vertices above existing terrain clearance, and keeps `lim_thresh` strictly above `base_cap` so repeat passes after `_observed` do not cascade borderline end grades (`roads`).
- Preserves raw `under_br_raw` across core protection in `_guard_lower_built_road_burial` so `_built=True` lower carriageways retain headroom even when `_dip` demoted their grading rank (`grading`, `PLANS_FORMAT = 88`).
- Subdivides wide bridge deck slabs into shared-vertex transverse strips (`<= 4.5 m` wide) while keeping watertight perimeter edges intact so skewed abutments do not inflate triangle AABBs outside the physical deck footprint (`roadmesh`).

## v0.6.5

### Tunnel Portal, Ramp Headroom & Interchange Seam Fixes
- Preserves open-mouth holes across short low-arch tunnel hoods (`tunnel_hole_mask`), equalizes lower twin motorway/trunk tunnel portals with parallel ground/bridge twins (`_twin_portal_floor`), and avoids sampling uncut hillside terrain over twin tunnel centerlines (`roads`).
- Prevents steep lower-batter steps on tapered jersey ends (`jersey_section`), preserves inner bore linings at staggered tunnel portals across chunk borders (`_precompute_lane_envs`, `_filter_intruding_sidewall_tris`), and constrains `_ramp_to_open_abuts` within each bridge corridor (`roadmesh`).
- Strips internal ground-connected service-bridge false flags (`_drop_internal_ground_service_bridges`, `FACTS_FORMAT = 35`, `PLANS_FORMAT = 87`), clamps measured `BridgeProfiles._observed` interior floors, inherits divided median separation into `deck_walks`, clips `par_deck_cuts` across low parallel/ramp headroom, protects joined abutment inner cores (`grading`), evaluates `_hold_upper_steps` against local terrain centroids, and clips junction pad marks inside `parapet_runs` (`roads`, `roadmesh`).

## v0.6.4

### Cross-Cell Sync, Underpass, Ramp & Abutment Fixes
- Merges cross-cell bridge and tunnel level ranges, `~lanes` offsets, and `lanesections.replaced_roads` exclusions consistently across neighbouring cells (`roads`, `FACTS_FORMAT = 34`, `PLANS_FORMAT = 86`).
- Preserves tighter dual-carriageway `median` and `dual_cap` attributes across `home_copy` synchronization (`roads`) and equalizes tight-median cross-slope twin highway abutments cleanly across longer corridors (`grading`).
- Prevents unanchored bridge-to-bridge joints from falling back to valley ground in `_get_deck_ceil_cache`, adds terrain-aware climb checks to eliminate hillside canyon trenches, trims longitudinal `po.half` overhang beyond open twin abutments, passes abutment marks through `_stronger_z` connector pins, and triggers `ramp_envelope` when non-freeway bridge approaches lift non-abutment junctions (`grading`).
- Propagates edge `rch` bounds through `_reach_past` + `_trim_decks_by_rch` / `_clip_marks_to_decks` (`roadmesh`) and shrinks sagging ground-fork junction pads over lower ground roads (`roads`).

## v0.6.3

### Solver & Abutment Fixes
- Strips residual fill cover margin from joined abutment envelopes, tightens abutment approach seating and minimum down-slope bounds, and equalizes short flared twin-bridge V-forks (`grading`).
- Adds reach fallback around steep junction pad fans so acute bridge forks do not crease into triangular road-skin folds when exit ramps part at unequal grades (`roads`).
- Smooths bridge decks crossing ground ridges above abutment reach by taking a taut linear profile capped at safe climbing grade without inducing deck twist kinks (`roads`).

## v0.6.2

### Solver & Deck Surface Fixes
- Refines grading and road-mesh transitions around low bridge abutments and approach slabs (`grading`, `roadmesh`).

## v0.6.1

### Solver, Twin-Bridge, Portal & Deck Fixes
- Separates opposing median nose parapet edges in `roadmesh` so adjacent concrete top caps sit cleanly side-by-side without coplanar z-fighting.
- Dips tunnel portal approaches and open/covered bore sections below low crossing bridges (`grading`, `roads`) while keeping tunnel `Plan.road_half` strictly to carriageway width so nearby overhead abutments retain full height.
- Equalizes height steps between banked parallel twin carriageway bridge abutments (`grading`) and clamps coarse-DEM earthen median fins down to adjacent bridge soffits across narrow medians (`grading`).
- Clips overhanging parallel same-level ground lane markings and gravel edge decals outside adjacent bridge deck footprints across staggered twin abutments (`roads`).

## v0.6.0

### Highlights
- Adds **`server_v3` `full_solver`** support for **BeamNG.Earth v1.10.1-beta.dev.661** (`earthfast` `670..685`, `PLANS_FORMAT = 83`) across `16` deterministic overlay modules (`bridgetypes`, `buildings`, `carriageways`, `fences`, `furniture`, `gradesep`, `grading`, `guardrails`, `plancache`, `portals`, `railprofile`, `rails`, `railways`, `roadmesh`, `roads`, `tunnellids`), while handling upstream retirement of legacy `photosurface` cleanly.
- Keeps **`server_v2` `full_solver`** compatibility across **v1.10.1-beta.dev.574** through **v1.10.1-beta.dev.617** (`earthfast` `621..640`) refreshed with the latest Batch 5 solver improvements, alongside **`direct` `full_solver`** mode on **v1.9.1-beta.dev.424..v1.10.1-beta** and safe **`client_and_reporter`** fallback for intermediate and newer `dev.*` builds.

### Solver, Underpass, Deck & Tunnel Fixes
- Keeps `BNE_UNDERPASS=on` opt-in headroom solving cleanly separated from default grading while routing underpass-solved spans through thread-local `_chain_solve` sibling state so custom subclasses and callers remain compatible (`grading`, `roads`).
- Adds arc-length overlap smoothing across deck profiles and transitions, pairs diverging subsea twin-tunnel boxes via `TWIN_SHARE`, isolates `_twin_beside` cleanly when structure shadows are active, and prevents fallback road layers from polluting `_FACTS_MEM` (`roads`, `portals`, `tunnellids`, `roadmesh`, `buildings`).

## v0.5.0

### Highlights
- Extends `server_v2` `full_solver` compatibility across **BeamNG.Earth v1.10.1-beta.dev.574** through **v1.10.1-beta.dev.617** (`earthfast` `621..640`, `PLANS_FORMAT = 80`), expanding the overlay to `17` deterministic solver modules (`buildings`, `gradesep`, and `l0roads` included, plus `roads.clear_placements` and `railprofile.clear_memory` budget-shed support) while preserving `direct` `full_solver` mode on **v1.9.1-beta.dev.424..v1.10.1-beta** and automatic `client_and_reporter` fallback on intermediate (`dev.567`) and future builds.
- Enforces strict cross-platform floating-point determinism across all solver modules (`dnp` / `dmath`, zero platform BLAS operators) and strict Worker repo-isolation routing so sibling add-on reports never misroute.

### Bridges, Ramps, Barriers, Markings & Streetscape
- Tightens dense twin-carriageway elevation coupling, enforces underpass headroom and under-span soffit-to-ground clearance clamps, pins bridge deck ends abutting mountain tunnel portals to solved portal elevations, and trims false at-grade cross-street constraints near ground-pinned abutments (`grading`, `gradesep`, `roads`).
- Uses actual widened and walked deck half-widths for merge pad rims, masks pad-rim jersey barriers and gore parapets covered by adjacent decks, sidewalks, or ground carriageways, adds `8.0 m` feathered abutment approach aprons, carries cumulative lane-dash phase across ground-to-bridge transitions, meshes continuous `0.5 m` grade-following concrete noise barriers, drapes roadside furniture cleanly, and omits house stoops or porches that intrude into road clearance (`buildings`, `fences`, `furniture`, `roadmesh`, `roads`).

### Tunnels & Multi-Bore Portals
- Eliminates curved and short-bore portal cap self-intersections, clamps steep-grade hillside scree back-curtains out of climbing bores, trims underground L-joint and Y-fork tube overlaps, clips parallel/subsea cover walls and retaining walls cleanly to effective `wall_lr` spans, shares ceiling headroom across adjacent walkway and host bores, removes duplicate inverted ceiling faces on low linings, and preserves outer cliff terrain holes (`portals`, `roadmesh`, `roads`, `tunnellids`).

## v0.4.2

### Highlights
- Keeps the companion runner resident in a low-CPU parent-watch loop when started from **BeamNG.Earth**'s **Add-ons** menu (`BNGEARTH_PARENT`) so the add-on card stays **`running`** across sessions instead of flipping to `not running` after setup completes, while unpacking into version-isolated `_patch_<version>` work folders and suppressing modal popup dialogs during `--run-addon` autostart.
- Syncs patched client files (`roads.lua`, `bugreport.lua`, `beamngEarth.json`, `keyboard_beamngEarth.json`, `modScript.lua`) directly into `<user_dir>/mods/unpacked/beamng_earth/` (and `<user_dir>/mods/beamng_earth.zip` when present) on **Add-ons -> Start** with per-folder reversible backups and sibling-addon preservation, so fixes take effect immediately on **BeamNG.Earth v1.10.1-beta.dev.595** (`fast.MIN_VERSION = 627`) and newer `dev.*` builds.
- Adds cross-addon patch and swap locks, content-based installed detection, receiptless in-memory PYZ/CArchive self-healing (`_brf_orig_<mod>` TOC preservation), and cooperative single-close deferred restaging (`restage_on_current.py`) so **Bridge, Rail & Tunnel Fixes** and **Traffic and AutoDrive fixes** install, update, and uninstall cleanly in a single close cycle with zero receipt or SHA-256 conflicts.

## v0.4.1

### Highlights
- Adds native **Linux (`x86_64`)** support alongside **Windows 10 & 11 (`64-bit`)**: works inside **BeamNG.Earth**'s Add-ons menu (`--run-addon`) and standalone CLI setup across packaged `BeamNG.Earth-*-x86_64.AppImage` builds (via `mksquashfs` repack or zero-dependency extracted AppDir launcher), extracted Linux AppDir/onedir folders, dedicated Linux host client mod archives (`Resources/Client/beamng_earth.zip`), and source checkouts, with automatic native Linux **BeamNG.drive** user-folder discovery (`~/.local/share/BeamNG/BeamNG.drive/current`) and byte-for-byte SHA-256 restoration on uninstall.
- Salts packaged `CODE_ID` and `REVISIT_ID` cache markers deterministically on install (and restores stock values on uninstall) so patched `.exe` and `.AppImage` builds generate fresh terrain grading and revisit packs on previously visited map areas without manual cache clearing.
- Fixes a standalone `--self-exe` fallback setup bug where closing open **BeamNG.Earth** instances could terminate the installer's own PyInstaller bootloader parent process before background staging completed, and fixes **Add-ons -> Options** Start validation when `Spot report category` is set to `tunnel`.
- Verifies automatic forward-compatible `client_and_reporter` (`client_only`) tier routing on **BeamNG.Earth v1.10.1-beta.dev.591**.

## v0.4.0

### Highlights
- Officially expands add-on scope to **BeamNG.Earth - Bridge, Rail & Tunnel Fixes** (`v0.4.0`) and adds **`tunnel`** to the **`Ctrl+Shift+B`** spot-report categories (`bridge`, `rail`, `tunnel`, `road`, `other`).
- Adds full support for **BeamNG.Earth v1.10.1-beta.dev.574** alongside **v1.9.1-beta.dev.424** through **v1.10.1-beta**, with safe automatic compatibility fallback on intermediate or newer `dev.*` builds.
- Works side-by-side with **BeamNG.Earth - Traffic and AutoDrive fixes** (`Ctrl+Shift+T`) so both add-ons can be installed, updated, or uninstalled in any order without conflicts.

### Bridges, Ramps & Divided Highways
- Keeps overpass support piers and columns out of active highway lanes across wide bridges, divided medians, and straddle portals.
- Smooths steep bridge approach ramps, aligns parallel highway and ramp decks, clears ground poking through low spans, and keeps lane counts consistent across map tile borders.

### Railways & Crossings
- Enforces safe vertical clearance under railway overpasses and prevents railway ties from intruding onto motorways.
- Removes leftover rails on old railway beds converted into bike paths or trails while keeping heritage, electrified, and active railway tracks intact.

### Tunnels & Portals
- Opens blocked mountain and hillside tunnel entrances, prevents nearby terrain tiles from poking into tunnel mouths from a distance, and stops side-by-side twin tunnel walls from clipping into neighboring lanes.

## v0.3.1

### Highlights
- Support **BeamNG.Earth v1.9.1-beta.dev.424** through **v1.10.1-beta** in full solver mode (`full_solver`, `21` patched server modules + `roads.lua` + `Ctrl+Shift+B` reporter), and add automatic forward-compatible `client_and_reporter` mode (`patchTier`) for newer dev builds (`v1.10.1-beta.dev.491+` / `dev.567+`).
- Update surgical `roads.lua` patching (`reset_viewAt`) so both `v1.9.1-beta.dev.424..v1.10.1-beta` and `v1.10.1-beta.dev.567+` (`M._dropRetiring()`) layouts patch cleanly and idempotently.
- Capture active `BeamNG.Earth` experimental switch IDs (`experimentalFlags`) in `bridge_rail_report.py` via guarded `experimental` inspection (`read_settings` / `chosen`) while preserving strict path redaction and Worker backward compatibility.

## v0.3.0

### Highlights
- Support **BeamNG.Earth v1.9.1-beta.dev.424** through **v1.10.0-beta.dev.456** on 64-bit Windows 10 and 11 (`21` patched server modules including `fences`, `vegetation`, and `delineators`, with `PLANS_FORMAT = 54` and automatic add-on revision cache invalidation).
- Add a quiet one-time launch corner notice when a newer release of **Bridge & Rail Fixes** is available (`notifyAddonUpdates`), alongside an optional launch notice for previously reported spots (`notifyFixedReports`).
- Verify `1,269,747 / 8,949,779` structures clean (`14.19%`, `11 / 234` structural archetypes cleared) across `128 / 128` global Overture Maps shards.

### Bridges, Ramps, Piers & Guardrails
- Couple opposite-direction divided carriageways and twin overpass bridges across corridors to preserve full approach widths and prevent twin-slab elevation splits.
- Smooth curved ramp diverge approaches, behind-abutment head-slopes, and bridge-end apron transitions while preventing elevated spans from raising embankment fill underneath decks.
- Propagate cross-cell lane counts on full-bridge ways, enforce multi-tier stacked viaduct clearance, and suppress pier columns or portal caps over active lower lanes and markings.
- Render continuous 0.5 m sloped concrete highway noise barriers (`fences.noise_walls`), smooth non-parapet retaining wall faces, and clear utility poles and delineator posts from paved travel lanes and gores (`furniture`, `delineators`, `vegetation`).

### Railways, Tunnels & Streaming
- Align elevated light-rail and railway viaduct deck clearances over multi-level roadways (`railways`, `railprofile`).
- Gate pedestrian walkway bores, step parallel motorway tunnel mouths cleanly, and keep open-cut tunnel portal lids aligned (`tunnellids`).
- Stamp `_BRF_ADDON_REV` into `earthd`, `blockworker`, `plancache`, and `roads` so add-on updates automatically invalidate stale local plan and revisit caches without manual cache clearing.

### Installer & Add-on UX (`Ctrl+Shift+B`)
- Add `notifyAddonUpdates` (`Notify when an add-on update is available`, enabled by default) and `notifyFixedReports` (`Notify when my reported spots are fixed`, enabled by default) toggles in **Add-ons -> Options**, displaying non-focus-stealing corner notices only after world load settles.

## v0.2.0

### Highlights
- Support **BeamNG.Earth v1.9.1-beta.dev.424** through **v1.9.1-beta.dev.445** on 64-bit Windows 10 and 11.
- Ship as a single 1-click installer script (`beamng_earth_bridge_rail_fixes.py`) or direct GitHub add-on (`CodeWMLandfill/BeamNG-Earth-Bridge-Rail-Fixes`).
- Verify `240,613 / 8,949,779` structures clean (`2.69%`) across `128 / 128` global Overture Maps shards (`126,578` bridges, `58,295` railways, `55,740` tunnels).

### Bridges, Ramps & Abutments
- Fix abrupt approach cliffs and sunken deck profiles where bridges meet graded highway embankments.
- Propagate lane counts and deck widths across collinear ground-to-bridge ramp continuations so two-lane approaches do not narrow into single-lane bridge decks.
- Prevent dead-end viaduct stubs from sloping down onto active lower roadways.
- Stop elevated bridge spans and promoted viaduct stubs from raising graded terrain mounds underneath the bridge deck.
- Smooth secondary and diverging ramp bridge profiles at highway split gores instead of leaving steep humps or vertical steps.
- Skew bridge abutments cleanly across open-cut tunnel portals and underpasses.
- Weld collinear 1-to-1 free bridge deck ends and keep cross-cell motorway lane counts consistent across multi-hop cell borders.

### Piers, Trusses & Clearances
- Keep overpass pier columns and portal bents strictly outside lower travel lanes, ramps, and shoulders, omitting piers where a clean compact straddle is not possible.
- Eliminate oversized diagonal portal crossbeams across skewed multi-deck highway interchanges.
- Separate stacked multi-level bridge decks and break elevation solver stack cycles on complex interchanges.
- Align bascule, truss, arch, and footbridge vertical clearances so overhead steelwork and walkways clear active roadways.

### Divided Highways, Medians & Guardrails
- Tie parallel twin-carriageway bridge elevations across shared medians (`<= 6.0 m`) to eliminate vertical slab steps between adjacent decks.
- Extend shared concrete median barriers continuously across divided twin-carriageway bridges without mid-span gaps.
- Smooth opposite parapet height steps and protruding concrete wedges at highway diverge gores.
- Subdivide tapered barrier ends and suppress lane-penetrating or buried guardrails across splits, merges, and cross-corridors.
- Smooth tile-border retaining wall faces and cap heights along steep highway embankments.

### Railways, Tunnels & Utility Poles
- Keep physical meter-scale railway bridge spans, motorway crossing cuts, and underpass headroom aligned across tile boundaries.
- Isolate tunnel and bridge profile solvers onto raw ungraded terrain DEM to prevent recursive cell-plan deadlocks during world streaming.
- Clamp open-cut underpasses, isolate raw tunnel floor profiles from overhead bridge decks, and merge interior cover seams to eliminate tunnel portal terrain steps.
- Add `tunnellids` and `railprofile` server modules to patch coverage for consistent tunnel portal lids and railway grade transitions.
- Exclude paved highway gores and overhead bridge deck footprints from utility and powerline pole placement so poles do not stand in gores or pierce viaduct slabs.

### Streaming, Installer & Spot Reporter (`Ctrl+Shift+B`)
- Patch `roads.lua` surgically on install so bridge deck and rail collision fixes preserve newer upstream `BeamNG.Earth` client functions.
- Evict cached cross-cell road lane specs on `roadlanes.invalidate` so updated bridge widths apply across cell boundaries.
- Block `Ctrl+Shift+B` spot reports while the world is mid-teleport, hidden, or still streaming initial terrain and road meshes to prevent black-frame captures.
- Add backward-compatible `loading_incomplete` telemetry fallback in `bridge_rail_report.py` and `worker.js` while preserving path, EXIF, and metadata stripping.

## v0.1.0
- Separate collapsed multi-level highway bridge decks and restore 3D diagonal steel truss bracing.
- Move highway overpass piers out of active travel lanes onto medians and clear zones.
- Keep divided highway overpass decks and lane markings continuous across cross-streets and ramp forks.
- Add 1-click Windows install/uninstall scripts (`1_Click_Install.bat`, `1_Click_Uninstall.bat`, `beamng_earth_bridge_rail_fixes.py`) and zero-PII `Ctrl+Shift+B` spot reporting.
