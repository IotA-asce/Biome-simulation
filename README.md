# Biome Simulation

Watch an interconnected 3D island ecosystem unfold on a procedurally generated archipelago. Seeded Perlin noise builds the islands, rivers, basins, and reefs; from that terrain, carrots, rabbits, foxes, wildflowers, bees, wetland frogs, coastal fish, and diving seabirds live, forage, breed, and adapt across changing weather and seasons.

![In-engine animated tour of Biome Simulation across the archipelago, hunting fox, underwater fish school, and seasonal transition](docs/assets/ecosystem-tour.gif)

> **Full 720p showcase video (29s, 30 fps):** [Watch `docs/assets/showcase.mp4`](docs/assets/showcase.mp4) — live OpenGL 3.3 capture covering the archipelago orbit, fox stalking and gait transitions, active beehives, wetland pools, underwater dive with a plunging seabird, coastal bird colonies, and a full seasonal timelapse.

---

## Habitats at a Glance

| Archipelago Overview & Interactive Minimap | Land Food Web: Fox Stalking Rabbits |
| :---: | :---: |
| ![Sunlit summer archipelago overview with native observer HUD, toolbar, and clickable minimap](docs/assets/archipelago.jpg) | ![Fox stalking rabbits among rooted carrots and trees with live animal inspector](docs/assets/3d-wildlife.jpg) |
| **Pollinating Meadow: Beehives & Wildflowers (`B`)** | **Rain-Fed Wetlands: Frogs & Tadpoles (`L`)** |
| ![Flowering meadow with beehive, flying worker bees, and wildflowers](docs/assets/meadow-hives.jpg) | ![Rain-fed lowland pool with frogs, tadpoles, cattails, and rooted carrots](docs/assets/wetland.jpg) |
| **Below the Surface: Fish School & Diving Bird (`J`)** | **Coastal Bird Colonies (`K`)** |
| ![Underwater dive view following a coastal fish school as a seabird dives from above](docs/assets/coastal-school.jpg) | ![Coastal bird gliding over a shoreline cliff near its nest under sunny skies](docs/assets/coastal-birds.jpg) |

---

## Seasons, Weather & Population History

Broadleaf trees turn gold in autumn, shed their leaves in winter, and leaf back out in spring while frost coats higher ridges during the coldest part of the cycle. Rainstorms darken the ground, fill lowland basins, and appear as blue bands on the 4-tab population history charts (`H`).

![Timelapse from summer through rain, golden autumn, winter frost, and spring with live population history](docs/assets/seasons-timelapse.gif)

| Golden Autumn Canopy | Winter Frost & 4-Tab History Charts (`H`) |
| :---: | :---: |
| ![Sunlit golden autumn broadleaf crowns contrasted against conifers across the island](docs/assets/autumn.jpg) | ![Winter island with bare deciduous trees, highland frost, and Land/Meadow/Wetlands/Coast history chart](docs/assets/winter-history.jpg) |

---

## Run Locally

Requires **Python 3.12+** and a graphics driver supporting **OpenGL 3.3 Core**.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --seed 2026
```

Omit `--seed` to generate a fresh world at launch. Any seed deterministically reproduces the terrain, starting populations, weather, and tick-by-tick simulation.

### Observer Controls

Use the bottom native toolbar (`Play/Pause`, `1×`, `4×`, `12×`, `Follow`, `Map`, `History`, `Hives`, `Dive`, `Birds`, `Pools`, `Stats`, `?`) or keyboard shortcuts:

| Control | Action |
| --- | --- |
| Left drag or arrow keys | Orbit the terrain |
| `W` / `A` / `S` / `D` | Pan the camera (hold `Shift` to move faster) |
| Mouse wheel | Zoom in or out |
| `Home` | Return to the habitat overview |
| Click an animal or `Tab` | Inspect needs, traits, age, and current behavior |
| `F` | Follow the selected animal (or return to overview if none selected) |
| `Space` / `.` | Pause or resume / advance one fixed tick while paused |
| `1` / `2` / `3` | Set simulation speed to 1×, 4×, or 12× |
| `B` | Focus the camera on the next beehive |
| `L` | Visit the next rain-fed pool and inspect its wetland life |
| `J` | Dive below the surface and follow the next coastal fish school |
| `K` | Visit the next coastal bird colony and follow a bird |
| `X` | Follow the next territorial island wolf |
| `C` | Track the next soaring island hawk |
| `Z` | Follow the most notable living lineage hero |
| `M` | Toggle the clickable overview minimap |
| `H` / `Shift+H` | Toggle population & weather history / cycle Land, Meadow, Wetlands, Coast, and Genetics tabs |
| `I` / `?` | Toggle global stats HUD / show the on-screen control guide |
| `N` | Mute or resume the procedural soundscape |
| `F5` | Save the current seed, tick, scenario, and camera view as a replay bookmark |
| `R` | Generate a new seeded ecosystem (keeping the active scenario) |
| `V` / `U` / `G` | Toggle vegetation / translucent underwater view / terrain wireframe |
| `P` | Cycle 3D render scale (`1.0×`, `0.75×`, `0.5×`) while keeping HUD sharp |
| `Esc` | Quit |

---

## Ecosystem Design

Starting populations settle across connected archipelagos linked by seasonal shallow/frost straits using compressed simulation time (population caps: 140 rabbits, 14 foxes, 8 wolves). Every subsystem runs on its own seeded PRNG stream so ecological experiments remain reproducible, and species thrive, adapt, or go extinct depending on the seed.

### Land Food Web & Evolution
- **Carrots & Wild Berries**: Carrots germinate in fertile soil patches shaped by elevation, slope, seasonal warmth, and soil moisture, rotting after 34 simulated seconds before regrowing. Wild berry bushes bloom along sunny clearings and gain extra yield when nearby worker bees pollinate wildflowers, giving foxes an omnivorous buffer during lean periods.
- **Rabbits**: Hop across connected land, forage ripe carrots, graze loosely around island warren burrows, and raise upright sentinel alarms with expanding ground-thump ripple rings that warn nearby rabbits to flee or duck into burrows (which shelter up to three independent rabbits and serve as kit nurseries).
- **Heritable Variants & Coat Camouflage**: Offspring inherit quantitative `coat`, `size`, `vision`, `speed`, `stamina`, `metabolism`, `boldness`, and `sociability` traits (with occasional rare mutations). Four named coat morphs emerge per land species (`Dusky Slate`, `Meadow Brown`, `Sandy Dune`, `Pale Frost` rabbits; `Silver Fox`, `Amber Russet`, `Classic Red`, `Pale Cross` foxes; `Black Timber`, `Grey Pack`, `Arctic White` wolves), creating real seasonal camouflage tradeoffs between winter frost and warm meadows.
- **Foxes**: Stalk before short chases, forage ripe berries, drink at rivers, springs, or rain-fed pools, scavenge natural rabbit or washed-up fish remains, and seek dens for newborn pups.
- **Soaring Island Hawks**: Patrol ridge thermals and stoop onto exposed rabbits and wetland frogs (respecting rabbit coat camouflage against ground frost).
- **Territorial Wolves & Trophic Cascade**: Pack-hunting apex predators that displace foxes from shared hunting grounds, leave scavengable carrion behind, switch prey conservatively when rabbit populations dip (`<= 22`), and use Fisherian negative frequency-dependent sex allocation to resist single-sex extinction bottlenecks in small island packs.
- **Archipelago Strait Crossings & Lineages**: Narrow shallow or frosted straits (`strait_links`) allow bold explorers to colonize neighboring islands while `LifeBiography` records crossings, escapes, hunts, offspring, and survival milestones.
- **Decay & Nutrients**: Return uneaten carrion to the soil, briefly boosting nearby carrot growth.

### Meadow, Wetlands & Coast
- **Wildflowers & Bees**: Reinforce each other in warm daylight; worker bees transfer pollen, boost nearby berry yields, and return nectar to hives to hatch new workers.
- **Rain-Fed Pools & Frogs**: Fill lowland basins during rain, seep moisture into surrounding carrot patches, and support eggs and tadpoles until metamorphosis.
- **Coastal Fish Boids**: Swim in true 3D Reynolds boids (separation, alignment, cohesion, speed clamping, and predictive reef avoidance) around renewable algae beds and kelp, scatter sharply from plunging birds near the surface, and occasionally wash ashore after natural deaths.
- **Coastal Bird Flocking**: Colony seabirds nest along cliffs overlooking fish schools, fly and bank smoothly with aerodynamic roll and flapping/gliding cadences, recruit flockmates toward rich dives, generate surface splash rings on plunge, and disperse across colonies to rescue single-sex bottlenecks.

### Climate & Day/Night Cycle
- **Weather & Seasonal Atmospherics**: Cycles through clear skies, rainstorms, and dry spells across four visible seasons (`Spring`, `Summer`, `Autumn`, `Winter`) with autumn leaf fall, highland winter snow flurries, and warm twilight/night fireflies.

---

## Replay, Bookmarks & Controlled Scenarios

Jump straight to any simulated second (paused in the 3D viewer, as headless JSON via `--report`, or as a readable Island Chronicle via `--chronicle`):

```bash
.venv/bin/python main.py --seed 2026 --at 240
.venv/bin/python main.py --seed 2026 --at 1800 --report
.venv/bin/python main.py --seed 2026 --at 1800 --chronicle
```

Press `F5` inside the viewer to save a bookmark under `replays/` (capturing seed, tick, scenario, camera pose, and selected animal) and reopen or inspect it later:

```bash
.venv/bin/python main.py --open-replay replays/<bookmark>.json
.venv/bin/python main.py --open-replay replays/<bookmark>.json --report
```

Compare multiple seeds side by side in the terminal (samples every 2 simulated seconds; defaults to 600s; add `--report` for full JSON metrics):

```bash
.venv/bin/python main.py --compare 2026,7,42,8080 --at 600
```

Example output:

```text
Natural · Populations after 600 simulated seconds

Seed  Rabbits  Foxes  Bees  Fish  Birds  Frogs  Hunts  Scavenged
2026      140      1    33    45      8     27     25         16
   7      137     13    29    44      8     26     79         47
  42      135     11    36    38     14     19     41         58
8080      140      7    35    32     14     33     53         23

Rabbits and foxes present in 4 of 4 runs.
```

Isolate specific ecological dependencies with `--scenario`:

| Scenario | Effect |
| --- | --- |
| `natural` | Default full ecosystem |
| `drought` | Starts with 105s of dry weather and low rain pools |
| `no-foxes` | Removes founding foxes |
| `no-hawks` | Removes soaring island hawks |
| `no-wolves` | Removes founding apex wolves |
| `wildfire` | Starts an early dry-spell wildfire with fertile ash succession |
| `no-bees` | Leaves wildflowers without pollinators |
| `no-birds` | Starts with empty coastal bird nests |
| `permanent-water` | Keeps rain pools dry so foxes rely strictly on rivers and springs |

```bash
.venv/bin/python main.py --compare 2026,7 --scenario no-foxes --at 600
```

### 2-Hour Multi-Seed Capstone Audits (`57,600` ticks / `7,200`s across Seeds 1–16)

| Scenario | Fish | Birds | Rabbits | Foxes | Wolves | Hawks | Mean Strait Crossings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `natural` | `15/16` (40.1) | `14/16` (16.0) | `12/16` (99.6) | `8/16` (6.4) | `7/16` (3.2) | `16/16` (2.0) | `4.7` |
| `no-wolves` | `15/16` (40.1) | `14/16` (16.0) | `16/16` (135.7) | `13/16` (10.5) | `0/16` (0.0) | `16/16` (2.0) | `121.5` |
| `no-hawks` | `15/16` (40.1) | `14/16` (16.0) | `13/16` (110.0) | `9/16` (7.2) | `7/16` (3.5) | `0/16` (0.0) | `0.7` |
| `no-foxes` | `15/16` (40.1) | `14/16` (16.0) | `16/16` (138.1) | `0/16` (0.0) | `10/16` (4.9) | `16/16` (2.0) | `48.4` |

Final pre-Episode-2 60-minute regression (`28,800` ticks across Seeds 1–16, `natural`): `fish=16/16` (46.9), `birds=15/16` (16.9), `rabbits=14/16` (112.9), `foxes=9/16` (6.8), `wolves=11/16` (4.5), `hawks=16/16` (2.0), `frogs=16/16`, `bees=16/16`, `salmon_caught=174`.

---

## 3D Renderer & Procedural Soundscape

- **Depth-Tested OpenGL 3.3 Engine (`biome_sim/render/`)**: Instanced meshes share a single depth buffer across terrain, vegetation, shelters, and wildlife, paired with a 3072×3072 dynamic sun shadow map, drifting cloud shadows & golden-hour tinting, warped Voronoi underwater caustics, winter strait ice floes, snow tracks, surface plunge splashes, ground thump rings, wildfire flames & ash, seasonal atmospherics, FXAA-style edge filtering, and native HUD/minimap overlays (`Land`, `Meadow`, `Wetlands`, `Coast`, and `Genetics` tabs, plus dashed archipelago straits, wolf pack halos, hawk rings, and ember markers on `M`).
- **Articulated Motion & Wildlife Cycles**: Rabbits raise upright sentinel posture after thumps; foxes and wolves blend walk, stalk, and trot/chase (with dusk wolf howls); meadow butterflies orbit blooms by day; spring and autumn salmon leap up coastal river streams; coastal birds and hawks bank into turns and dives.
- **Procedural Audio (`biome_sim/soundscape.py`)**: Synthesizes local wind and rain ambience, beehive buzz, wetland frog croaks, rabbit alarm thumps, predator footfalls, stooping hawk cries, coastal seabird calls, and distant dusk/hunting wolf howls.

---

## Architecture & Development

The simulation steps at a fixed `0.125 s` timestep decoupled from rendering so headless audits and tests run without Pygame windows.

```text
biome_sim/
├── app.py              # Main Pygame + ModernGL observer loop & camera presets
├── life.py             # Fixed-step land food web, genetics, wolves, clans & dispersal
├── berries.py          # Sunny wild berry bushes boosted by bee pollination
├── raptors.py          # Soaring & stooping island hawks
├── wildfire.py         # Bounded dry-spell wildfires & fertile ash succession
├── salmon.py           # Seasonal spring & autumn river spawning runs
├── habitat.py          # Walkable land routing, island IDs, strait links & freshwater
├── weather.py          # Deterministic day/night, 4-season cycle & weather states
├── rainwater.py        # Lowland rain basins, seepage & drying
├── pollination.py      # Wildflower blooms & beehive worker foraging
├── wetlands.py         # Pool insects, frogs, eggs & tadpole metamorphosis
├── aquatic.py          # 3D spatial-hash Reynolds fish boids & dive scatter
├── birds.py            # 3D coastal bird flocking boids, splashes & colony dispersal
├── nutrients.py        # Carrion decay & temporary soil enrichment
├── shore.py            # Beached fish scavenging routes
├── soundscape.py       # Local procedural audio synthesis
├── replay.py           # Exact-tick reconstruction, chronicles & JSON reporting
├── audit.py            # Multi-seed comparison runner
├── bookmarks.py        # F5 replay bookmark serialization
├── scenario.py         # Controlled ecological experiment presets
├── terrain/ & noise/   # Seeded Perlin archipelago & hydrology generation
├── vegetation/         # Elevation/slope/moisture-constrained flora placement
└── render/             # ModernGL shaders, instanced models, camera & HUD overlays
```

Run the test suite (115 tests covering deterministic replay, 3D boids, heritable genetics, hawks, wolves, warren sentinels, ice straits, wildfires, salmon runs, founding clans, atmospherics, soundscape, CLI chronicles, and scenarios):

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

See [GOALS.md](GOALS.md) for the episode roadmap. Local planning and narration drafts stay in the git-ignored `plans/` and `content/` directories.

[MIT License](LICENSE)
