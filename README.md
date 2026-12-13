# BeamNG.Earth - Bridge, Rail & Tunnel Fixes

Fixes broken bridges, ramps, piers, divided highways, railway crossings, tunnel portals, multi-bore tunnel clearance, and lane transitions in **BeamNG.Earth**, and includes an optional **`Ctrl+Shift+B`** hotkey to flag bad spots while driving without pausing.

> **Work in Progress - Accelerated by Community Reports:** This add-on **does not fix every bridge, railway, and tunnel in the game**. Because **BeamNG.Earth** generates roads, bridges, railways, and tunnels across the entire world, this project is an active work in progress that is **accelerated by community bug reporting**. When you run into a broken bridge, overpass, railway crossing, or tunnel portal, press **`Ctrl+Shift+B`** while driving to report it so that structural pattern can be fixed in future updates.

## Global Feature & Archetype Completion Metrics

Global census snapshot and structural archetype verification across worldwide Overture Maps shards (`128 / 128` shards categorized, `100.0%`, snapshot at `2026-12-13T20:20:00Z`, census DB + Waves 1-12):

- **Global Shard Coverage:** `128 / 128` shards (`100.0%`) - **8,949,780** structures categorized worldwide
- **Archetype Elimination Progress:** `905 / 2,615` structural archetypes cleared (`34.61%`: `580` census-eliminated + `325` verified clean across Stratified Waves 1-12; `5,040,500` queued structures covered by cleared archetypes + `1,541,620` directly cell-verified clean)
- **Representative Benchmarks:** Top-50 Global Bridges `49 / 50` (`98.0%`) clean | Top-30 Scoreboard `28 / 30` (`93.3%`) clean
- **Overall Feature Completion:** `6,582,120 / 8,949,780` (`73.55%`)

| Category | Categorized | Direct Verified Clean | Archetype-Cleared | Archetypes Cleared | Completion % |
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
- **BeamNG.Earth v1.9.1-beta.dev.424** through **v1.10.1-beta** (`direct` full solver mode), **v1.10.1-beta.dev.574** through **v1.10.1-beta.dev.617** (`server_v2` full solver mode across 17 deterministic solver modules), **v1.10.1-beta.dev.661** (`earthfast` `670..685`, `server_v3` full solver mode across 87 deterministic overlay modules), **v1.11.0-beta** through **v1.11.3-beta** (`earthfast` `698..700`, capability-routed `server_v4` full solver mode across 86 deterministic overlay modules), and **dev.728+** (`earthfast` `700` with `admit` + `revisit.scope(local=...)`, `server_v5` full solver mode across 96 deterministic overlay modules), with automatic forward-compatible client & reporter fallback for intermediate (`dev.567`, `dev.650`) and newer `dev.*` builds (older pre-`dev.424` builds are skipped safely with a clear notice).
