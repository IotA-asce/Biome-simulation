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
| `M` | Toggle the clickable overview minimap |
| `H` / `Shift+H` | Toggle population & weather history / cycle Land, Meadow, Wetlands, Coast tabs |
| `I` / `?` | Toggle global stats HUD / show the on-screen control guide |
| `N` | Mute or resume the procedural soundscape |
| `F5` | Save the current seed, tick, scenario, and camera view as a replay bookmark |
| `R` | Generate a new seeded ecosystem (keeping the active scenario) |
| `V` / `U` / `G` | Toggle vegetation / translucent underwater view / terrain wireframe |
| `P` | Cycle 3D render scale (`1.0×`, `0.75×`, `0.5×`) while keeping HUD sharp |
| `Esc` | Quit |

---

## Ecosystem Design

The first populations start on one connected island using compressed simulation time (population caps: 140 rabbits, 14 foxes). Every subsystem runs on its own seeded PRNG stream so ecological experiments remain reproducible, and species can thrive or go extinct depending on the seed.

### Land Food Web
- **Carrots** germinate in fertile patches shaped by elevation, slope, seasonal warmth, and soil moisture. Green shoots mature into orange crowns that stay edible for 34 simulated seconds before rotting, then regrow from seed banks.
- **Rabbits** hop across connected land, forage ripe carrots, inherit speed/endurance/metabolism/boldness/sociability traits, and thump predator alarm calls that warn nearby rabbits to flee or duck into burrows. Burrows shelter up to three independent rabbits (though hunger keeps rising underground) and serve as kit nurseries.
- **Foxes** stalk before short chases, drink at rivers, springs, or rain-fed pools, scavenge natural rabbit or washed-up fish remains, and seek dens for newborn pups. Meals add body weight (excess weight slows travel), and breeding requires sufficient body reserves and receptive partners.
- **Decay & Nutrients** return uneaten carrion to the soil, briefly boosting nearby carrot growth.

### Meadow, Wetlands & Coast
- **Wildflowers & Bees** reinforce each other: in warm daylight, worker bees transfer pollen between blooms (seeding nearby soil) and return nectar to hives to hatch new workers, retreating inside during rain or darkness.
- **Rain-Fed Pools & Frogs** fill lowland basins during rain, seep moisture into surrounding carrot patches, and provide temporary drinking water for foxes. Frogs feed on pool insects and require standing water for eggs and tadpoles until metamorphosis; adults shelter when pools dry and migrate over land during rain.
- **Coastal Fish Schools** swim in 3D around renewable algae beds and kelp using alignment, cohesion, separation, and depth limits, spawning when feeding grounds hold reserves. Some natural fish deaths drift onto beaches for foxes to scavenge.
- **Coastal Birds** nest on shores overlooking fish schools, patrol, dive underwater to capture live fish, and carry catches back to feed nest chicks.

### Climate & Day/Night Cycle
- **Weather** cycles through clear skies, rainstorms, and dry spells. Soil retains moisture after rain; dry spells shrink rain pools, restrict carrot growth, and increase fox thirst.
- **Day & Year** animate sun angle, cast shadows, clouds, twilight, starry night skies with a moon, and four visible seasons (`Spring`, `Summer`, `Autumn`, `Winter`).

---

## Replay, Bookmarks & Controlled Scenarios

Jump straight to any simulated second (paused in the 3D viewer, or as headless JSON via `--report`):

```bash
.venv/bin/python main.py --seed 2026 --at 240
.venv/bin/python main.py --seed 2026 --at 1800 --report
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
| `no-bees` | Leaves wildflowers without pollinators |
| `no-birds` | Starts with empty coastal bird nests |
| `permanent-water` | Keeps rain pools dry so foxes rely strictly on rivers and springs |

```bash
.venv/bin/python main.py --compare 2026,7 --scenario no-foxes --at 600
```

---

## 3D Renderer & Procedural Soundscape

- **Depth-Tested OpenGL 3.3 Engine (`biome_sim/render/`)**: Instanced meshes share a single depth buffer across terrain, vegetation, shelters, and wildlife, paired with a 3072×3072 dynamic sun shadow map, FXAA-style edge filtering, and a crisp native HUD composite pass.
- **Articulated Motion & Camera Clearance**: Rabbits push off and land across uneven slopes, foxes blend smoothly between a four-beat walk, low stalk, and diagonal trot/chase with planted-paw leg bends, and the observation camera automatically clears intervening hills and retracts near shallow seabeds.
- **Procedural Audio (`biome_sim/soundscape.py`)**: Synthesizes local wind and rain ambience, buzzing near active beehives, frog croaks near wet pools in rain or low light, and animal footfalls while following at 1× or 4× speed.

---

## Architecture & Development

The simulation steps at a fixed `0.125 s` timestep decoupled from rendering so headless audits and tests run without Pygame windows.

```text
biome_sim/
├── app.py              # Main Pygame + ModernGL observer loop
├── life.py             # Fixed-step land food web, genetics, shelters & alarm calls
├── habitat.py          # Walkable land routing, soil fertility, rivers & springs
├── weather.py          # Deterministic day/night, 4-season cycle & weather states
├── rainwater.py        # Lowland rain basins, seepage & drying
├── pollination.py      # Wildflower blooms & beehive worker foraging
├── wetlands.py         # Pool insects, frogs, eggs & tadpole metamorphosis
├── aquatic.py          # 3D coastal fish schooling & renewable algae beds
├── birds.py            # Shoreline colonies, patrolling, diving & chick feeding
├── nutrients.py        # Carrion decay & temporary soil enrichment
├── shore.py            # Beached fish scavenging routes
├── soundscape.py       # Local procedural audio synthesis
├── replay.py           # Exact-tick reconstruction & JSON reporting
├── audit.py            # Multi-seed comparison runner
├── bookmarks.py        # F5 replay bookmark serialization
├── scenario.py         # Controlled ecological experiment presets
├── terrain/ & noise/   # Seeded Perlin archipelago & hydrology generation
├── vegetation/         # Elevation/slope/moisture-constrained flora placement
└── render/             # ModernGL shaders, instanced models, camera & HUD overlays
```

Run the test suite (82 tests covering deterministic replay, habitats, weather, seasons, articulated motion, camera clearance, and scenarios):

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

See [GOALS.md](GOALS.md) for the episode roadmap. Local planning and narration drafts stay in the git-ignored `plans/` and `content/` directories.

[MIT License](LICENSE)
