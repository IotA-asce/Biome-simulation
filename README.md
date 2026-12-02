<div align="center">

# 🌿 Biome Simulation

**Watch an interconnected 3D island ecosystem unfold on a procedurally generated archipelago.**

Seeded Perlin noise carves islands, mountain rivers, braided deltas, lowland rain basins, and coastal reefs — from which **8 interdependent animal species**, wildflowers, berry bushes, conifers, and broadleaf forests forage, bond, migrate, evolve across **70+ generations**, and chronicle their own emergent history.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](#-run-locally)
[![OpenGL 3.3 Core](https://img.shields.io/badge/OpenGL-3.3%20Core-5586A4?logo=opengl&logoColor=white)](#-interactive-hud--story-director)
[![Tests 173 Passing](https://img.shields.io/badge/pytest-173%20passing-2ea44f)](#-architecture--development)
[![2h Coexistence 12/16 Seeds](https://img.shields.io/badge/2h%20All--8%20Coexistence-12%2F16%20seeds-0e8a16)](#-multi-seed-audits--2-hour-endurance)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[**▶ Watch 720p HD Video**](https://github.com/IotA-asce/Biome-simulation/blob/main/docs/assets/showcase.mp4) ·
[**🎬 Story Director & HUD**](#-interactive-hud--story-director) ·
[**🗺 Habitats Gallery**](#-habitats-at-a-glance) ·
[**🌦 Seasons & Sky**](#-seasons-sky-spectacles--weather) ·
[**🚀 Run Locally**](#-run-locally) ·
[**📊 2-Hour Audits**](#-multi-seed-audits--2-hour-endurance)

<br/>

![In-engine animated tour of Biome Simulation across the summer archipelago delta, Story Director wolf tracking, lily-pad frog wetlands, and underwater fish boids](docs/assets/ecosystem-tour.gif)

</div>

---

## 🎥 720p Live OpenGL Video Showcase

Click the poster below to play the **25-second 720p H.264 showcase** directly on GitHub, or open [`docs/assets/showcase.mp4`](docs/assets/showcase.mp4):

<div align="center">

[![Watch 720p HD Showcase (OpenGL 3.3 Live Capture)](docs/assets/video-poster.jpg)](https://github.com/IotA-asce/Biome-simulation/blob/main/docs/assets/showcase.mp4)

<sub>Orbits across the braided river delta, tracks named bonded wolves with the Story Director, dives into wetland pools and reef boids, and sweeps a full year into Winter Night Aurora.</sub>

</div>

---

## 🎬 Interactive HUD & Story Director

Every rabbit, fox, and wolf receives a deterministic personal name and compound clan surname, tracks a living biography, forms pair bonds and generational lineages, and uses landmark detection (**Windwatch Tor**, **Clearbrook**, **Sunvale Flats**, **Foambreach Cove**) for automatic cinematic coverage.

<div align="center">

![Story Director tracking bonded wolves while toggling Full Stats HUD, Compact Ambient Pill (I), and Zero-HUD Cinema Mode (E)](docs/assets/story-director.gif)

![Comparison of Full Stats HUD with 8/8 species coexistence indicator, Compact Ambient Pill (I), and Zero-HUD Cinema Mode (E)](docs/assets/hud-modes.jpg)

</div>

- **`T` · Story Director**: Curates protagonists by drama score (`PACK_HUNT`, `TERRITORY_CLASH`, strait crossings, mates, elders), holds for `3 s` passing tributes, and hands off to heirs.
- **`O` · Clickable Chronicle Feed**: Live bottom-left headline ticker — click any row to jump the camera straight to that character.
- **`I` · Stats ↔ Compact Ambient Pill**: Switches cleanly between the full ecological telemetry table (with live **`Ecosystem 8/8 species active`** indicator) and a sleek single-line seasonal pill (`Time · Season · Daylight · Weather · Speed · X/8 species · Seed`).
- **`Q` / `F9` · Landmark Tour & Chronicle Export**: Cycle camera presets across the island's named landmarks (`Q`), export live Markdown chronicles to `chronicles/` (`F9`), hide all UI in **Cinema Mode** (`E`), or snap lossless PNGs to `screenshots/` (`F12`).

---

## 🗺 Habitats at a Glance

<table>
  <tr>
    <th align="center">Summer Archipelago & Interactive Minimap (<code>M</code>)</th>
    <th align="center">Story Director, Bonded Wolves & Chronicle Feed (<code>T</code> / <code>O</code>)</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/assets/archipelago.jpg" alt="Sunlit summer archipelago overview with braided river delta, full 8/8 stats HUD, toolbar, and interactive landmark minimap" width="100%"/></td>
    <td align="center"><img src="docs/assets/3d-wildlife.jpg" alt="Arctic-white and grey wolves with gold family selection ring, Story Director Biography Card, and live Island Chronicle feed" width="100%"/></td>
  </tr>
  <tr>
    <th align="center">Spring Blossom Meadow & Pollinating Hives (<code>B</code>)</th>
    <th align="center">Wetland Lily Pads, Frogs & Landing Ripples (<code>L</code>)</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/assets/meadow-hives.jpg" alt="Peak-spring hillside meadow with wildflowers, active beehive, foxes, and compact Ambient Pill" width="100%"/></td>
    <td align="center"><img src="docs/assets/wetland.jpg" alt="Filled rain pool with emerald floating water-lily pads, hopping frogs, water ripples, cattails, and berry bush" width="100%"/></td>
  </tr>
  <tr>
    <th align="center">Underwater Boids, Sunbeams & Voronoi Caustics (<code>J</code>)</th>
    <th align="center">Coastal Seabird Colonies & Dual-Crest Surf (<code>K</code>)</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/assets/coastal-school.jpg" alt="Submerged dive camera following a 3D coastal fish school with shoreline shelf visible through clear shallows" width="100%"/></td>
    <td align="center"><img src="docs/assets/coastal-birds.jpg" alt="Roosting coastal seabird colony along sandy shore with dual-crest ocean surf foam" width="100%"/></td>
  </tr>
</table>

---

## 🌦 Seasons, Sky Spectacles & Weather

A synchronized `180 s` four-season cycle drives broadleaf color & leaf fall, highland frost, snow tracks, winter Arctic pelage molt, spring/autumn salmon runs, seasonal bird migrations, sun-shower double rainbows, Milky Way shooting stars, lightning/thunder storms, wildfires, and Winter Night Aurora Borealis.

<div align="center">

![Four-season island timelapse from Spring leaves through rain, Golden Autumn, Winter snow frost, and starry Winter Night](docs/assets/seasons-timelapse.gif)

</div>

| Golden Autumn Rapids & Cascade Mist | Winter Frost, Molt & 5-Tab History (`H`) |
| :---: | :---: |
| ![Golden autumn broadleaf trees flanking a rocky highland creek with whitewater foam and rising mist spray](docs/assets/autumn.jpg) | ![Winter frost ridges, bare deciduous trunks, Arctic-white coats, and 5-tab History chart with wolf overlay](docs/assets/winter-history.jpg) |

| Sun-Shower Rainbows & Night Shooting Star Aurora | Rainstorm Lightning Flash & Wildfire Embers |
| :---: | :---: |
| ![Side-by-side comparison of antisolar primary/secondary sun-shower rainbow and Winter Night Aurora Borealis with diagonal shooting star](docs/assets/sky-aurora-rainbow.jpg) | ![Side-by-side comparison of double-pulse heavy rainstorm lightning flash and dusk wildfire flames with rising ember sparks](docs/assets/storms-and-embers.jpg) |

---

## 🔗 Emergent Food Web & Hydrology

```mermaid
flowchart LR
    Rain["Weather & Rainstorms"] --> Basins["Lowland Pools & Streams"]
    Rain --> Soil["Soil Moisture & Carrots / Wildflowers / Berries"]
    Basins --> Wetlands["Frogs, Eggs & Tadpoles"]
    Soil --> Rabbits["Rabbits (Warrens & Sentinel Thumps)"]
    Soil --> Bees["Beehives & Butterflies"]
    Bees -.->|Pollination boost| Berries["Berry Bushes & Blooms"]
    Rabbits --> Foxes["Foxes (Dens & Scavenging)"]
    Rabbits --> Wolves["Wolf Packs (Pack Hunts & Territory Clashes)"]
    Rabbits --> Hawks["Soaring Hawks"]
    Wetlands -.->|Above conservation floor| Hawks
    Berries -.-> Foxes
    Foxes -.->|Rare high-hunger balance| Wolves
    Fish["Coastal Reef Fish (3D Boids)"] --> Birds["Coastal Birds (Migrations)"]
    Fish --> Carrion["Beached Carrion & Nutrients"]
    Salmon["Seasonal River Salmon"] --> Wolves
    Salmon --> Foxes
    Carrion --> Soil
```

---

## 🚀 Run Locally

Requires **Python 3.12+** and a graphics driver supporting **OpenGL 3.3 Core**.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --seed 2026
```

> [!TIP]
> Press **`T`** right at launch to hand the camera to the **Story Director**, **`I`** to switch to the minimal **Ambient Pill**, **`Q`** to tour named landmarks, or **`E`** for pure **Cinema Mode**. Omit `--seed` to generate a brand-new archipelago.

<details>
<summary><strong>🎮 Interactive Controls & Hotkeys (Full Observer Reference)</strong></summary>

| Control | Action |
| --- | --- |
| Left drag / arrow keys | Orbit the terrain |
| `W` `A` `S` `D` (`Shift`) | Pan camera smoothly (hold `Shift` for faster pan) |
| Mouse wheel / `Home` | Zoom in or out / reset to archipelago overview |
| Click animal or `Tab` | Inspect traits, biography, family, hunger/thirst, and intent |
| `F` | Follow the selected animal (or return to overview) |
| `T` / `Y` / `O` | Toggle Story Director / cycle protagonist cast / toggle Chronicle feed |
| Click Chronicle row | Jump camera directly to the named event protagonist |
| `Q` / `F9` | Tour the island's named landmarks / save Markdown chronicle to `chronicles/` |
| `I` / `?` | Toggle Full Stats ↔ Compact Ambient Pill / show on-screen control guide |
| `E` / `F12` | Toggle Zero-HUD Cinema Mode / save PNG screenshot to `screenshots/` |
| `Space` / `.` / `1` `2` `3` | Play or pause / advance 1 fixed tick (`0.125s`) / set 1×, 4×, or 12× speed |
| `B` / `L` / `J` / `K` | Cycle beehives (`B`), rain pools (`L`), underwater schools (`J`), seabird colonies (`K`) |
| `X` / `C` / `Z` | Cycle territorial wolves (`X`), soaring hawks (`C`), or top lineage hero (`Z`) |
| `M` / `H` / `Shift+H` | Toggle clickable landmark/family minimap / toggle & cycle 5-tab History charts |
| `N` / `F5` / `R` | Mute procedural soundscape / save replay bookmark / generate new seeded world |
| `V` / `U` / `G` / `P` | Toggle vegetation / translucent ocean / wireframe / render resolution scale |

</details>

<details>
<summary><strong>🖥 Headless CLI Cookbook & Sample Generated Story Output</strong></summary>

Deterministic ticks let you jump straight to any second, dump JSON snapshots, print emergent biographies/lineages, export Markdown reports, or run A/B ecological comparisons:

```bash
.venv/bin/python main.py --seed 2026 --at 240
.venv/bin/python main.py --seed 2026 --at 1800 --report
.venv/bin/python main.py --seed 2026 --at 1800 --chronicle
.venv/bin/python main.py --seed 2026 --at 600 --story
.venv/bin/python main.py --seed 2026 --at 600 --family
.venv/bin/python main.py --seed 2026 --at 600 --export-chronicle chronicle_2026.md
.venv/bin/python main.py --seed 2026 --at 600 --compare no-wolves
.venv/bin/python main.py --open-replay replays/<bookmark>.json
```

**Sample live output excerpt (`--seed 2026 --at 600 --export-chronicle`):**

```text
Clan Family Tree · Willowmoss (Clan #18, rabbit) · Seed 2026 · 600.0s (Summer)

Sprout #374 · Gen 4 · Meadow Brown · Elder
Brook #382 · Gen 4 · Sandy Dune · Elder [5y]
  |- Sorrel #424 · Gen 5 · Meadow Brown · Elder
  |- Birch #425 · Gen 5 · Meadow Brown · Adult [2y]
    |- Thistle #470 · Gen 6 · Meadow Brown · Adult
    |- Dew #471 · Gen 6 · Meadow Brown · Adult
  |- Moss #426 · Gen 5 · Meadow Brown · Elder
  |- Moss #457 · Gen 6 · Meadow Brown · Adult
  |- Cotton #458 · Gen 6 · Meadow Brown · Adult
Summary: 17 living · 27 total clan births · 1 island settled

Top Dramatic Moments:
- [593s · Summer] Astrid of Pinecrest passed from old age at age 628s with 4 offspring (near Clearbrook)
- [591s · Summer] Meadow of Willowmoss passed from old age at age 228s with 4 offspring (below Windwatch Tor)
```

</details>

<details>
<summary><strong>📊 Multi-Seed Audits & 2-Hour Endurance Verification (Seeds 1–16)</strong></summary>

Every ecological milestone was benchmarked across all **16 canonical archipelago seeds (`1..16`, `Scenario.NATURAL`)** up to **two full simulated hours (`t = 7,200 s`, `57,600` fixed ticks)**:

#### 30-Minute Endurance Progression (`t = 1,800 s`, Seeds 1–16)

| Species / Metric | Ch4 Baseline | Ch5 Wetland Fix | Ch8 Final (Mean) |
| --- | :---: | :---: | :---: |
| **Rabbits** | `16 / 16` (`307.7`) | `16 / 16` (`327.6`) | **`16 / 16`** (`312.4`) |
| **Foxes** | `14 / 16` (`27.0`) | `14 / 16` (`30.1`) | **`14 / 16`** (`29.9`) |
| **Wolves** | `16 / 16` (`16.0`) | `15 / 16` (`17.3`) | **`16 / 16`** (`17.9`) |
| **Hawks / Bees** | `16 / 16` each | `16 / 16` each | **`16 / 16` each** (`4.7` / `66.6`) |
| **Frogs** | `10 / 16` (`7.4`) | `16 / 16` (`27.8`) | **`16 / 16`** (`27.7`) |
| **Coastal Fish** | `16 / 16` (`77.4`) | `16 / 16` (`77.4`) | **`16 / 16`** (`112.0`) |
| **Coastal Birds** | `16 / 16` (`47.4`) | `16 / 16` (`47.4`) | **`16 / 16`** (`49.1`) |
| **All 8 Species Alive** | `9 / 16` | **`14 / 16`** | **`14 / 16`** |

#### 2-Hour (`57,600`-Tick) Grand Endurance Progression (`t = 7,200 s`, Seeds 1–16)

| Species / Metric | Ch6 Baseline | Ch7 Coastal Resilience | Ch8 Final (Mean) |
| --- | :---: | :---: | :---: |
| **Rabbits** | `16 / 16` (`342.8`) | `15 / 16` (`322.9`) | **`16 / 16`** (`346.2`) |
| **Hawks / Bees** | `16 / 16` each | `16 / 16` each | **`16 / 16` each** (`4.7` / `68.6`) |
| **Frogs** | `15 / 16` (`26.7`) | `16 / 16` (`29.2`) | **`16 / 16`** (`31.1`) |
| **Coastal Fish** | `13 / 16` (`24.9`) | `16 / 16` (`139.6`) | **`16 / 16`** (`139.6`) |
| **Coastal Birds** | `12 / 16` (`26.0`) | `16 / 16` (`50.4`) | **`16 / 16`** (`50.4`) |
| **Wolves / Foxes** | `13 / 16` / `13 / 16` | `13 / 16` / `12 / 16` | `13 / 16` (`15.5`) / `12 / 16` (`25.9`) |
| **All 8 Species Alive at 2h** | `8 / 16` | `11 / 16` | **`12 / 16`** *(peak gen `79`, mean `71.6`)* |

#### Controlled Ecological Comparison (`t = 3,600 s`, Seeds 1–16)

| Scenario | Fish | Birds | Rabbits | Foxes | Wolves | Hawks | Mean Strait Crossings |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `natural` | `15/16` (`40.1`) | `14/16` (`16.0`) | `12/16` (`99.6`) | `8/16` (`6.4`) | `7/16` (`3.2`) | `16/16` (`2.0`) | `4.7` |
| `no-wolves` | `15/16` (`40.1`) | `14/16` (`16.0`) | `16/16` (`135.7`) | `13/16` (`10.5`) | `0/16` (`0.0`) | `16/16` (`2.0`) | `121.5` |
| `no-hawks` | `15/16` (`40.1`) | `14/16` (`16.0`) | `13/16` (`110.0`) | `9/16` (`7.2`) | `7/16` (`3.5`) | `0/16` (`0.0`) | `0.7` |
| `no-foxes` | `15/16` (`40.1`) | `14/16` (`16.0`) | `16/16` (`138.1`) | `0/16` (`0.0`) | `10/16` (`4.9`) | `16/16` (`2.0`) | `48.4` |

</details>

<details>
<summary><strong>📖 Chapters 1–8 Milestone Highlights & Procedural Audio</strong></summary>

- **Chapters 1–3 (Core Web, Genetics & Multi-Ecosystems)**: Fixed-step (`0.125s`) land web, warren thump sentinels, winter sea-ice strait crossings, bounded dry-spell wildfires, heritable genetics & compound founding clans, wolves, hawks, berry bushes, beehive pollination, rain basins, wetland frogs, 3D fish & coastal bird boids, river salmon runs, articulated meshes & locomotion gait blending.
- **Chapter 4 (Story Engine, Social Bonds & Living Rivers)**: Deterministic names, clans, landmarks, `--story`, `--family`, mate bonds, juvenile mother-following, elder silvering, wolf `PACK_HUNT`, `TERRITORY_CLASH`, `StoryDirector` (`T`/`Y`/`O`), mitered braided rivers & rapids foam, coastal bird migrations, alpine/log/reed props, minimap family links, river & territorial wolf call audio.
- **Chapter 5 (Wetland Resilience, Winter Night Aurora & Cinema UX)**: Lowland hollow basin fallbacks (`16/16` frogs), Winter Night Aurora Borealis & golden-hour horizon glow, camera-centered atmospherics, clickable Chronicle feed rows, Cinema mode (`E`), PNG screenshots (`F12`), wolf overlays on `Land` charts.
- **Chapter 6 (Winter Pelage Molt, Storms, Embers & Markdown Export)**: Arctic winter fur bleaching, larger juvenile head/ear ratios, daytime wolf howl & courting poses, glowing wildfire embers, double-pulse lightning sky/terrain glow with rolling thunder audio, and `--export-chronicle FILE`.
- **Chapter 7 (Coastal Resilience, Rainbows, Meteors & Surf/Cricket Audio)**: Reef-to-reef school dispersal, `8.2 m` graze alignment, `>= 4`-fish sustainable bird fishing floor (`fish=16/16`, `birds=16/16` at 2h), sun-shower double rainbows, Milky Way band & periodic shooting stars, underwater sunbeams, dual-crest surf foam, spring petals, highland cascade mist, procedural surf swells, night crickets, morning songbird calls, `Q` landmark tour & `F9` live export.
- **Chapter 8 (Wetland Lotus Pools, Ambient HUD & Apex Coexistence)**: Floating emerald lily pads, warm-season lotus blossoms, frog landing water ripples, `Ecosystem 8/8 species active` indicator, sleek single-line Ambient Pill (`I`), full-world rabbit refuge protection (`<= 12`), raised wolf-on-fox floor (`20–26`), and rare-fox mating priority (`6/8` species at `16/16` survival & `12/16` all-8 coexistence after 2 hours).

</details>

---

## 🏗 Architecture & Development

The simulation steps at a fixed `0.125 s` timestep decoupled from rendering so headless audits, Chronicles, and tests run cleanly without OpenGL windows:

```text
biome_sim/
├── app.py              # Main Pygame + ModernGL observer loop, Q tour, F9 export & E Cinema mode
├── director.py         # Story Director camera curator, drama cuts & heir handoff
├── life.py             # Fixed-step land web, social bonds, genetics, wolves, clans & coexistence guards
├── story.py            # Character/clan naming, landmarks, Chronicles, --story, --family & Markdown export
├── berries.py          # Sunny wild berry bushes boosted by bee pollination
├── raptors.py          # Soaring & stooping island hawks
├── wildfire.py         # Bounded dry-spell wildfires & fertile ash succession
├── salmon.py           # Seasonal spring & autumn river spawning runs
├── habitat.py          # Walkable land routing, island IDs, strait links & freshwater
├── weather.py          # Deterministic day/night, 4-season cycle & storm lightning intensity
├── rainwater.py        # Lowland rain basins, hollow fallbacks, seepage & drying
├── pollination.py      # Wildflower blooms & beehive worker foraging
├── wetlands.py         # Pool insects, frogs, eggs & Fisherian tadpole metamorphosis
├── aquatic.py          # 3D spatial-hash Reynolds fish boids, dive scatter & reef dispersal
├── birds.py            # 3D coastal bird flocking boids, splashes, colony dispersal & migrations
├── nutrients.py        # Carrion decay & temporary soil enrichment
├── shore.py            # Beached fish scavenging routes
├── soundscape.py       # Procedural wind, rain, surf, crickets, songbirds, hives, river, frogs, hawks, wolves & thunder
├── replay.py           # Exact-tick reconstruction, chronicles & JSON reporting
├── audit.py            # Multi-seed comparison runner
├── bookmarks.py        # F5 replay bookmark serialization
├── scenario.py         # Controlled ecological experiment presets
├── terrain/ & noise/   # Seeded Perlin archipelago & hydrology generation
├── vegetation/         # Elevation/slope/moisture-constrained flora placement
└── render/             # ModernGL shaders, instanced models, lotus wetlands, camera & HUD overlays
```

Run the full test suite (**173 tests passing** across deterministic replay, Story Engine, social bonds, Story Director UI, braided rivers, seasonal migrations, wetland lily pads/lotus blossoms, compact Ambient HUD & `8/8` coexistence counter, apex conservation guards, coastal reef dispersal, Winter Aurora/rainbows/shooting stars/petals/cascade mist, procedural audio, headless scenarios, and CLI exports):

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

See [GOALS.md](GOALS.md) for the complete chapter roadmap and [MIT License](LICENSE).
