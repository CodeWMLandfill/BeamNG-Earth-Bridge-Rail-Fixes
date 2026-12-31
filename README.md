# BeamNG.Earth - Bridge, Rail & Tunnel Fixes (Retired / Archived)

> **Project Retired -- Please Use Stock BeamNG.Earth (`v1.11.6-beta.dev.809+` / Next Beta):**
> Huge thanks to **TecnaGamer** and the **BeamNG.Earth** community contributors for an incredible December engineering push! Upstream `BeamNG.Earth` (`v1.11.6-beta.dev.809+` and newer) has natively absorbed the vast majority of the bridge, pier, ramp, railway, tunnel, and building fixes this add-on originally addressed -- alongside our own merged upstream pull requests ([`#1660`](https://github.com/TecnaGamer/BeamNG.Earth/pull/1660), [`#1661`](https://github.com/TecnaGamer/BeamNG.Earth/pull/1661), [`#1662`](https://github.com/TecnaGamer/BeamNG.Earth/pull/1662), [`#2196`](https://github.com/TecnaGamer/BeamNG.Earth/pull/2196), [`#2197`](https://github.com/TecnaGamer/BeamNG.Earth/pull/2197), [`#2198`](https://github.com/TecnaGamer/BeamNG.Earth/pull/2198)) and our final upstream PR for detached-house front-porch road clearance ([`#2493`](https://github.com/TecnaGamer/BeamNG.Earth/pull/2493)).
>
> - **Do NOT install this add-on on `BeamNG.Earth v1.11.6-beta.dev.809+` or newer (`earthfast` native ABI `> 703`):** Its solver overlay is intentionally disabled past native ABI `703`, and upstream's native Rust road/bridge/tunnel pipelines supersede it.
> - **Already installed?** Use the **Uninstall / Restore Original App** steps right below before updating to the latest **BeamNG.Earth**.

## Uninstall / Restore Original App (Recommended Before Updating)

- **Inside BeamNG.Earth:** Open **Add-ons** -> **Options**, choose **`Restore original app`**, click **Save**, click **Start**, and restart **BeamNG.Earth**.
- **Standalone:** Double-click **`1_Click_Uninstall.bat`** on Windows, or run **`./1_Click_Uninstall.sh`** (`python3 beamng_earth_bridge_rail_fixes.py uninstall`) on Linux, to restore the original **BeamNG.Earth** byte-for-byte (SHA-256 verified).

---

*Historical archive documentation below (for legacy `v1.9.1-beta.dev.424` through `v1.11.6-beta` / `dev.776` installs only).*

Fixes broken bridges, ramps, piers, divided highways, railway crossings, tunnel portals, multi-bore tunnel clearance, and lane transitions in legacy **BeamNG.Earth** builds, and included an optional **`Ctrl+Shift+B`** hotkey to flag bad spots while driving without pausing.

## Global Feature & Archetype Completion Metrics

Global census snapshot and structural archetype verification across worldwide Overture Maps shards (`128 / 128` shards categorized, `100.0%`, snapshot at `2026-12-13T20:20:00Z`):

- **Global Shard Coverage:** `128 / 128` shards (`100.0%`) - **8,949,780** structures categorized worldwide
- **Archetype Elimination Progress:** `905 / 2,615` structural archetypes cleared (`5,040,500` structures eliminated by archetype, `1,541,620` directly verified clean)
- **Overall Feature Completion:** `6,582,120 / 8,949,780` (`73.55%`)

| Category | Categorized | Directly Verified | Cleared by Archetype | Archetypes Cleared | Completion % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bridges | 5,838,328 | 516,232 | 3,311,653 | 261 / 1,244 | 65.56% |
| Railways | 1,934,028 | 708,351 | 1,196,357 | 345 / 392 | 98.48% |
| Tunnels | 1,177,424 | 317,037 | 532,490 | 299 / 979 | 72.15% |
| **Combined Total** | **8,949,780** | **1,541,620** | **5,040,500** | **905 / 2,615** | **73.55%** |

## Before & After

### Multi-Level & Truss Bridges
Separates stacked upper and lower highway decks instead of collapsing them together, and restores full 3D diagonal steel truss bracing.

![Before and after comparison of a double-decker steel truss bridge](docs/images/comparison_1_bridge_deck.png)

### Highway Overpass Piers
Moves bridge columns onto central median barriers and clear zones instead of blocking active highway lanes.

![Before and after comparison of highway overpass pier placement](docs/images/comparison_2_highway_piers.png)

### Divided Highway Overpasses & Ramps
Keeps elevated bridge decks and lane markings continuous across cross-streets and ramp forks without ground-road slabs cutting through the highway.

![Before and after comparison of twin highway overpass decks and lane markings](docs/images/comparison_3_overpass_grade.png)

### Railways, Tunnel Portals & Multi-Bore Clearance
Preserves physically present heritage, electrified, and active railway tracks while suppressing converted collinear rail-trails across highways; seals open-mouth tunnel portal hoods, caps scree skirts below natural hillside lines, punches deep multi-bore portal throats cleanly, and prevents staggered or curved neighboring bores from clipping into adjacent driving lanes.

## Install - Option 1 (Inside BeamNG.Earth - Windows & Linux)

1. Open **BeamNG.Earth** -> **Add-ons** -> **Add from GitHub**.
2. Enter `CodeWMLandfill/BeamNG-Earth-Bridge-Rail-Fixes` and click **Install**.
3. Click **Start** on the add-on card, then close and restart **BeamNG.Earth**.

## Install - Option 2 (1-Click Setup - Windows & Linux)

- **Windows:** Download the [repository ZIP](https://github.com/CodeWMLandfill/BeamNG-Earth-Bridge-Rail-Fixes/archive/refs/heads/main.zip), right-click -> **Extract All...**, and double-click **`1_Click_Install.bat`** (or download `beamng_earth_bridge_rail_fixes.py` from [Releases](https://github.com/CodeWMLandfill/BeamNG-Earth-Bridge-Rail-Fixes/releases) and double-click it).
- **Linux (`x86_64`):** Download the [repository ZIP](https://github.com/CodeWMLandfill/BeamNG-Earth-Bridge-Rail-Fixes/archive/refs/heads/main.zip), extract it, and run **`./1_Click_Install.sh`** (or download `beamng_earth_bridge_rail_fixes.py` from [Releases](https://github.com/CodeWMLandfill/BeamNG-Earth-Bridge-Rail-Fixes/releases) and run `python3 beamng_earth_bridge_rail_fixes.py install`).
- Setup automatically finds **BeamNG.Earth** and your native **BeamNG.drive** user folder, backs up originals with SHA-256 verification, and offers to close and restart **BeamNG.Earth** if it is open.

## Uninstall

- **Inside BeamNG.Earth:** Open **Add-ons** -> **Options**, choose **`Restore original app`**, click **Save**, click **Start**, and restart **BeamNG.Earth**.
- **Standalone:** Double-click **`1_Click_Uninstall.bat`** on Windows, or run **`./1_Click_Uninstall.sh`** (`python3 beamng_earth_bridge_rail_fixes.py uninstall`) on Linux, to restore the original **BeamNG.Earth** byte-for-byte.

## Report a Bad Spot (`Ctrl+Shift+B`)

Press **`Ctrl+Shift+B`** anytime while driving to silently send a quick screenshot and map location without pausing the game. When a spot you reported is fixed in a later update, a quiet one-time corner notice lets you open the report or teleport straight there. You can change the default category (`bridge`, `rail`, `tunnel`, `road`, `other`), turn fix notices off, or disable the hotkey in **Add-ons -> Options**.

## Privacy

- No login, name, account, or personal info is collected.
- No PC usernames, folder paths, or IP addresses are stored.
- Hidden photo details (EXIF/metadata) are stripped before upload.

## Requirements

- **Windows 10 or 11** (`64-bit`) or **Linux** (`x86_64`, native **BeamNG.Earth** `AppImage` / source + native Linux **BeamNG.drive**).
- **Legacy compatibility ceiling:** **BeamNG.Earth v1.9.1-beta.dev.424** through **v1.11.6-beta** / **dev.776** (`earthfast` native ABI `<= 703`). **Do NOT install on `v1.11.6-beta.dev.809+` or newer** -- use stock **BeamNG.Earth** instead.
