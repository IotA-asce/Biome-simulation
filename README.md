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

Use the bottom native toolbar (`Play/Pause`, `1×`, `4×`, `12×`, `Follow`, `Story`, `Map`, `History`, `Hives`, `Dive`, `Birds`, `Pools`, `Stats`, `?`) or keyboard shortcuts:

| Control | Action |
| --- | --- |
| Left drag or arrow keys | Orbit the terrain |
| `W` / `A` / `S` / `D` | Pan the camera (hold `Shift` to move faster) |
| Mouse wheel | Zoom in or out |
| `Home` | Return to the habitat overview |
| Click an animal or `Tab` | Inspect needs, traits, age, and current behavior |
| `F` | Follow the selected animal (or return to overview if none selected) |
| `T` | Toggle Story Director auto-protagonist camera with passing hold and heir handoff |
| `Y` | Cycle story cast to the next highest-scoring protagonist |
| `O` | Toggle the live bottom-left Island Chronicle event feed |
| Click Chronicle row | Jump camera to the named event protagonist |
| `E` / `F12` | Toggle Cinema mode (hide HUD) / save PNG screenshot to `screenshots/` |
| `Q` / `F9` | Tour the island's named landmarks / export live Markdown chronicle to `chronicles/` |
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
| `I` / `?` | Toggle full stats (switches to compact seasonal Ambient Pill) / show the control guide |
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

## Chapter 4: Emergent Storytelling, Social Bonds & World Fidelity

- **Story Engine & Named Geography (`biome_sim/story.py`)**: Deterministic 32-entry character name pools per land species, deduplicated compound clan names, procedurally named peaks, rivers, meadows, coasts, and outer islands (`LandmarkMap`), and typed `StoryEvent` logs feeding `--story` sagas and `--family` generational trees.
- **Social Bonds, Elder Silvering & Pack Territory Dynamics (`biome_sim/life.py`, `biome_sim/render/models.py`)**: Foxes and wolves form persistent mate bonds (`bond_partner_id`) and reunite while calm roaming; juveniles follow living mothers; elder coats gradually silver (`age >= 0.68 * lifespan`); wolf packmates coordinate hunts (`PACK_HUNT`) and share kills; rival packs contest territory (`TERRITORY_CLASH`); selected protagonists display warm-gold (`10`-dot) and soft-teal (`6`-dot) family rings.
- **Story Director Camera & HUD (`biome_sim/director.py`, `biome_sim/render/story_ui.py`)**: Automatic cast scoring, anti-thrash dwell, drama-triggered cuts (`PACK_HUNT`, `TERRITORY_CLASH`, `STRAIT_CROSSING`, `WILDFIRE_FLIGHT`, `APEX_HUNT`, `BIRTH`), `3s` passing tribute followed by heir handoff to living offspring/mates/clanmates, Biography Card with live narrative intent and family roster, and live Chronicle feed (`T` / `Y` / `O`).
- **Living Rivers, Migrations & World Props (`biome_sim/render/mesh.py`, `shaders.py`, `birds.py`, `models.py`, `overview.py`)**: Mitered continuous river ribbons flaring into braided lowland floodplain deltas with scrolling current shimmer and highland whitewater rapid foam; seasonal southward/northward coastal bird migrations (`Flight.MIGRATE`); static alpine boulders, mossy fallen logs, and riverbank reeds; minimap topographic landmark pins and family bond connectors; and looping river rapids audio plus daytime territorial wolf howls and migrating seabird calls (`soundscape.py`).

---

## Chapter 5: Wetland Resilience, Winter Aurora Sky & Cinema Mode

- **Wetland Resilience & All-8 Coexistence (`rainwater.py`, `wetlands.py`, `raptors.py`)**: Concave lowland hollow fallback ensures every generated world (`Seeds 1–16`) starts with rain pools and breeding wetlands; gentler dry-spell estivation hunger, Fisherian wetland sex-ratio balancing, and a conservation floor (`wetlands.living >= 6`) raise 30-minute frog persistence to `16/16` and full 8-species coexistence to `14/16`.
- **Dynamic Sky, Winter Night Aurora & Camera-Centered Atmospherics (`render/shaders.py`, `scene.py`, `models.py`)**: Adds warm golden-hour horizon scatter, shimmering green-to-violet Winter Night Aurora Borealis curtains (`frost > 0.15`), and camera-centered snow/autumn leaf/firefly effects (`focus_xz`).
- **Interactive Feed, Cinema Mode & Chart Polish (`render/story_ui.py`, `history.py`, `app.py`)**: Click any Chronicle feed row to follow its character, press `E` for unobstructed Cinema mode or `F12` to export PNG screenshots into `screenshots/`, and view both foxes and wolves on the `Land` chart alongside named `Genetics` Legends and active clan counts.

## Chapter 6: Seasonal Pelage Molt, Storm Lightning/Thunder & Chronicle Export

- **Seasonal Pelage Molt, Juvenile Proportions & Expressive Poses (`render/models.py`)**: Winter fur coats bleach toward Arctic-white winter plumage across rabbits, foxes, and wolves as frost settles; juveniles render with larger proportional heads and ears (`1 + 0.16*youth` / `1 + 0.20*youth`), howling wolves lift their snouts skyward during daytime `Action.CALL`, courting adults wag tails, and burning wildfires throw glowing golden-orange ember sparks above the smoke plumes.
- **Lightning Sky Flashes & Procedural Thunder (`weather.py`, `render/shaders.py`, `scene.py`, `soundscape.py`)**: Adds double-pulse `lightning_intensity` storm flashes illuminating both the OpenGL terrain shader and sky dome, paired with procedural rolling low-frequency thunder bursts in `soundscape.py`.
- **Markdown Chronicle Export (`story.py`, `main.py`)**: Export any simulation run's Ecological Snapshot, Named Landmarks, Protagonist Saga, and Dominant Clan Family Tree directly to Markdown with `--export-chronicle FILE`.

## Chapter 7: Coastal Fishery Resilience, Dynamic Sky & Living Soundscape

- **Coastal Fishery & Shorebird 2-Hour Resilience (`aquatic.py`, `birds.py`)**: Adds reef-to-reef school dispersal from thriving donor reefs (`>= 13` fish) to depleted reefs (`<= 1` fish), widens algae grazing radius (`8.2 m`) to match orbital patrol paths on `>= 300 m` worlds, sets a sustainable shorebird fishing floor (`>= 4` fish/school), and introduces Fisherian shorebird colony sex-ratio balancing (`fish=16/16` and `birds=16/16` after two full simulated hours).
- **Dynamic Sky, Surf Crest, Spring Petals & Cascade Mist (`render/shaders.py`, `render/models.py`)**: Renders antisolar primary and secondary sun-shower rainbow arcs during sunny rain, a night Milky Way band and periodic shooting stars, submerged underwater god-rays, dual-crest coastal surf foam, peak-spring blossom petals, and rising highland river cascade spray mist.
- **Multi-Biome Audio & Observer Shortcuts (`soundscape.py`, `app.py`, `render/observer.py`)**: Adds procedural coastal surf swells, warm-night meadow crickets, and morning woodland songbirds alongside `Q` to tour named topographic landmarks and `F9` to export live Markdown chronicles into `chronicles/`.

## Chapter 8: Living Wetland Flora, Ambient HUD & Apex Coexistence

- **Wetland Lily Pads, Seasonal Lotus Blossoms & Frog Ripples (`render/frogs.py`)**: Filled rain-fed basins float gently bobbing emerald water-lily pads crowned with pink and cream lotus blossoms during spring and summer, while landing frogs kick out expanding water-ring ripple beads.
- **Ecosystem Coexistence Indicator & Compact Ambient HUD Pill (`render/life.py`)**: Adds a live `Ecosystem X/8 species active` health indicator to the stats overview and automatically switches to a crisp single-line seasonal Ambient Pill (`Time · Season · Daylight · Weather · Speed · X/8 species · Seed`) when full stats are toggled off via `I` (with `E` preserving pure HUD-free Cinema mode).
- **Apex Coexistence Conservation Guards (`life.py`)**: Adds a full-world critical rabbit refuge threshold (`<= 12`), raises the wolf-on-fox predation floor (`20–26`), and prioritizes mating over passive wolf flight for scarce foxes — preserving Seed 5 through bottleneck dips and achieving `16/16` 2-hour survival across 6 of 8 species with **all 8 species alive on `12/16` seeds after two full simulated hours**.

---

## Replay, Bookmarks & Controlled Scenarios

Jump straight to any simulated second (paused in the 3D viewer, as headless JSON via `--report`, as an Island Chronicle via `--chronicle`, as a protagonist narrative via `--story`, or as an indented clan lineage via `--family`):

```bash
.venv/bin/python main.py --seed 2026 --at 240
.venv/bin/python main.py --seed 2026 --at 1800 --report
.venv/bin/python main.py --seed 2026 --at 1800 --chronicle
.venv/bin/python main.py --seed 2026 --at 600 --story
.venv/bin/python main.py --seed 2026 --at 600 --family
.venv/bin/python main.py --seed 2026 --at 600 --export-chronicle chronicle_2026.md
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

### Chapter 4–8 Multi-Seed Story & Endurance Audits (`natural`)

- **Chapter 4 · 16-Seed 30-Minute Audit (`t=1,800s`, Seeds 1–16)**: `rabbits=16/16` (mean `307.7`), `foxes=14/16` (mean `27.0`), `wolves=16/16` (mean `16.0`), `hawks=16/16` (mean `4.7`), `bees=16/16` (mean `66.8`), `frogs=10/16` (mean `7.4`), `fish=16/16` (mean `77.4`), `birds=16/16` (mean `47.4`), all 8 species alive on `9/16` seeds. Mean emergent story activity per run: `12.4` wolf pack hunts, `30.2` territory clashes, `217.7` mate bonds, `201.5` births, `201.4` elder milestones, `1,375.0` coastal bird migrations, mean `max_gen=19.4`, `8.4` active clans. Serial 30m seed `2026` runtime: `63.37s`.
- **Chapter 5 · 16-Seed 30-Minute Wetland & Coexistence Audit (`t=1,800s`, Seeds 1–16)**: `rabbits=16/16` (mean `327.6`), `foxes=14/16` (mean `30.1`), `wolves=15/16` (mean `17.3`), `hawks=16/16` (mean `4.7`), `bees=16/16` (mean `66.6`), `frogs=16/16` (mean `27.8`), `fish=16/16` (mean `77.4`), `birds=16/16` (mean `47.4`), with **all 8 species alive on `14/16` seeds**.
- **Chapter 5 · 4-Seed 60-Minute Audit (`t=3,600s`, Seeds 1, 7, 42, 2026)**: Frogs survive on `4/4` seeds (`33, 21, 19, 29`), lineages reach generation `35–37`, and Seeds `1` & `42` sustain all 8 species simultaneously after one full simulated hour. Serial 30m seed `2026` runtime: `54.40s`.
- **Chapter 6 · 16-Seed 2-Hour Endurance Audit (`t=7,200s`, `57,600` ticks, Seeds 1–16)**: `rabbits=16/16` (mean `342.8`), `foxes=13/16` (mean `28.6`), `wolves=13/16` (mean `16.2`), `hawks=16/16` (mean `4.7`), `bees=16/16` (mean `68.6`), `frogs=15/16` (mean `26.7`), `fish=13/16` (mean `24.9`), `birds=12/16` (mean `26.0`), with **all 8 species alive on `8/16` seeds** (`Seeds 1, 2, 4, 6, 11, 12, 15, 16`) after two full simulated hours, mean `max_gen=71.5` (peaking at generation `76`), mean `4.1` surviving clans, `13.4` island crossings, and `6,649.0` coastal bird migrations.
- **Chapter 7 · 16-Seed 2-Hour Coastal Endurance Re-Audit (`t=7,200s`, `57,600` ticks, Seeds 1–16)**: `fish` jumped from `13/16` (`24.9`) to **`16/16`** (mean `139.6`), `birds` jumped from `12/16` (`26.0`) to **`16/16`** (mean `50.4`), `frogs` reached **`16/16`** (mean `29.2`), `hawks=16/16` (`4.7`), `bees=16/16` (`68.6`), `rabbits=15/16` (`322.9`), `foxes=12/16` (`26.1`), `wolves=13/16` (`15.6`), raising **all 8 species simultaneously alive at 2 hours from `8/16` to `11/16` seeds** (`Seeds 1, 2, 3, 4, 6, 8, 10, 12, 13, 14, 16`), with mean `max_gen=67.2` (peak `77`), `3.9` surviving clans, `17.7` island crossings, and `4,412.6` coastal bird migrations.
- **Chapter 8 · 16-Seed 30-Minute Audit (`t=1,800s`, Seeds 1–16)**: `rabbits=16/16` (mean `312.4`), `foxes=14/16` (mean `29.9`), `wolves=16/16` (mean `17.9`), `hawks=16/16` (mean `4.7`), `bees=16/16` (mean `66.6`), `frogs=16/16` (mean `27.7`), `fish=16/16` (mean `112.0`), `birds=16/16` (mean `49.1`), with **all 8 species alive on `14/16` seeds**.
- **Chapter 8 · 16-Seed 2-Hour Endurance Audit (`t=7,200s`, `57,600` ticks, Seeds 1–16)**: **Six of eight species hit `16/16` (`100%`) survival** after two full simulated hours — `rabbits=16/16` (`346.2`), `hawks=16/16` (`4.7`), `bees=16/16` (`68.6`), `frogs=16/16` (`31.1`), `fish=16/16` (`139.6`), `birds=16/16` (`50.4`), alongside `foxes=12/16` (`25.9`) and `wolves=13/16` (`15.5`), lifting **all-8 2-hour coexistence to `12/16` seeds** (`Seeds 1, 2, 3, 4, 6, 8, 10, 11, 12, 13, 14, 16`), with mean `max_gen=71.6` (peak `79`), `4.0` surviving clans, `17.1` island crossings, and `4,412.6` coastal bird migrations.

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
├── director.py         # Story Director camera curator, drama cuts & heir handoff
├── life.py             # Fixed-step land food web, social bonds, genetics, wolves & clans
├── story.py            # Character/clan naming, topographic landmarks, chronicles & --family tree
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

Run the test suite (173 tests covering deterministic replay, Story Engine, social bonds, Story Director UI, braided rivers, seasonal migrations, static world props, wetland resilience & floating lily pads/lotus blossoms, compact Ambient HUD pill & 8-species coexistence counter, apex conservation guards, coastal reef dispersal & sustainable fishing floor, Winter Night Aurora, sun-shower rainbows, shooting stars, petals, cascade mist, surf/crickets/songbirds soundscape, `Q`/`F9` tour & live chronicle export, Cinema/screenshot/feed interactions, seasonal winter pelage molt, storm lightning/thunder, Markdown chronicle export, 3D boids, heritable genetics, hawks, wolves, warren sentinels, ice straits, wildfires, salmon runs, founding clans, atmospherics, soundscape, CLI chronicles/stories/family trees, and scenarios):

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

See [GOALS.md](GOALS.md) for the episode roadmap. Local planning and narration drafts stay in the git-ignored `plans/` and `content/` directories.

[MIT License](LICENSE)
