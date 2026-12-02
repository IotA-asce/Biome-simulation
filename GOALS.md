# Project Goals

This repo builds a 3D biome simulation in iterative episodes (YouTube-friendly), starting from terrain generation and scaling up to vegetation, wildlife, and ecosystem dynamics.

Implementation stack: Python, pygame-ce and OpenGL (ModernGL).

## Core Goals

- Generate 3D terrain from Perlin noise (seeded, reproducible)
- Populate vegetation procedurally (noise + terrain constraints: elevation, slope, moisture)
- Simulate wildlife agents with traits (speed, vision, metabolism, temperament)
- Model basic needs and habits (hunger, thirst, rest, roaming, nesting)
- Implement food chains and predation (plants -> herbivores -> carnivores)
- Add herd / flock behavior (cohesion, separation, alignment) and threat response
- Make agents interact with terrain (navigation, slope limits, water avoidance/usage)
- Keep simulation performant (chunked rendering, spatial partitioning, fixed timestep)

## Episode Milestones (High Level)

1. Python/pygame scaffold + basic 3D renderer + reproducible seeded terrain
2. Terrain layers: waterline + temperature/moisture maps + biome classification
3. Vegetation pass 1: sprite/billboard placement via density maps + LOD by distance
4. Wildlife pass 1: agent loop (fixed timestep), needs, simple sensing + steering
5. Food chains: grazing + predation + energy budgets + stability controls
6. Herd behavior: cohesion/alignment/separation + threat response
7. Persistence: save/load seed + sim state + replay hooks
8. Tooling: debug overlays, time controls, population graphs

## First ecosystem iteration

Carrots, rabbits, and foxes now share a seeded habitat. The model covers plant growth and rot, individual traits and lifespans, hunting, freshwater, and reproduction. The HUD exposes populations and individual needs, and the camera can follow an animal while the user adjusts simulation speed. Burrows offer temporary refuge and expectant foxes can seek dens. Seeded weather affects plant growth and fox thirst. Rain-fed pools provide temporary drinking water and keep nearby soil moist. The pools support a frog lifecycle that depends on persistent water. A separate flower and bee lifecycle adds time-sensitive foraging and pollination. Coastal fish school, feed on algae, and spawn below the surface. Coastal birds connect the islands to the sea by diving for fish and bringing them back to shoreline nests.

## Chapter 2 & 3 Expansion (Boids, Evolution, Extended Food Web & Lineages)

Carrots, rabbits, and foxes now share a multi-island seeded ecosystem with wild berries, bees, wetland frogs, soaring island hawks, and apex wolves alongside underwater fish boids and coastal seabird flocks. Key systems added:

- **True 3D Reynolds Boids**: Spatial-hash fish schooling with predictive reef avoidance and surface plunge flash-scatter; airborne coastal bird flocking with aerodynamic banking, flapping/gliding transitions, social dive recruitment, plunge splash rings, and single-sex colony dispersal rescue.
- **Heritable Variants & Natural Selection**: Quantitative traits (`coat`, `size`, `vision`, `speed`, `stamina`, `metabolism`) pass from parents with rare jumps, expressed as distinct 3D coat morphs with winter frost vs. warm meadow camouflage tradeoffs and tracked live in the `Genetics` history tab.
- **Extended Trophic Web**: Pollination-boosted wild berries, ridge-soaring island hawks (`Scenario.NO_HAWKS`), and territorial pack wolves (`Scenario.NO_WOLVES`) with prey-switching conservation and Fisherian sex-ratio stabilization verified across 2-hour (`57,600`-tick) 16-seed audits.
- **Archipelago Dispersal & Biography Foundations**: Narrow strait links (`Habitat.strait_links`) enable cross-island colonization, paired with lightweight `LifeBiography` milestones (`--chronicle`, `Z` camera target) paving the way for Chapter 4 character storytelling.

## Chapter 4 Expansion (Emergent Storytelling, Social Bonds & World Fidelity)

- **Story Engine & Family Chronicles (`story.py`)**: Deterministic character and clan naming, topographic landmarks (`LandmarkMap`), typed `StoryEvent` logs (`StoryLog`), `--story` narrative sagas, and indented `--family` clan lineage trees.
- **Social Bonds, Elder Silvering & Territories (`life.py`, `render/models.py`)**: Mate pair bonding and calm reunions, juvenile mother-following, elder silvering (`age >= 0.68 * lifespan`), coordinated wolf `PACK_HUNT` sharing, rival wolf `TERRITORY_CLASH` encounters, and protagonist/family ground selection rings.
- **Story Director & Narrative UI (`director.py`, `render/story_ui.py`, `render/life.py`, `app.py`)**: Automated Story Director (`T`) with drama-aware cuts, passing tributes, heir handoffs, cast cycling (`Y`), live Chronicle ticker (`O`), and rich character Biography Cards.
- **Living Rivers, Migrations & Audio Polish (`render/mesh.py`, `shaders.py`, `birds.py`, `overview.py`, `soundscape.py`)**: Continuous mitered braided river deltas with flowing current shimmer and highland rapids foam, seasonal coastal bird migrations (`Flight.MIGRATE`), static alpine/forest/riverbank props, minimap landmark & family bond overlays, and procedural river rapids + daytime wolf/migration calls.

## Chapter 5 Expansion (Wetland Resilience, Dynamic Sky & Cinema Mode)

- **Wetland Resilience & 8-Species Stability (`rainwater.py`, `wetlands.py`, `raptors.py`)**: Hollow fallback basins across every seed, gentle estivation drain, Fisherian wetland sex balance, and hawk conservation threshold raising 30m frogs to `16/16` (`4/4` at 60m) and all-8 coexistence to `14/16`.
- **Aurora Sky, Focus Atmospherics & Cinema Experience (`shaders.py`, `scene.py`, `models.py`, `story_ui.py`, `history.py`, `app.py`)**: Golden-hour horizon glow, Winter Night Aurora Borealis curtains, camera-centered atmospherics, clickable Chronicle feed rows, Cinema mode (`E`), PNG screenshots (`F12`), wolf overlays on `Land` history charts, and named `Genetics` Legends.

## Chapter 6 Expansion (Seasonal Molt, Storms, Embers & 2-Hour Endurance)

- **Seasonal Pelage Molt, Juvenile Proportions & Storm Atmosphere (`models.py`, `weather.py`, `shaders.py`, `scene.py`, `soundscape.py`)**: Frost-driven winter coat bleaching, larger juvenile head/ear ratios, howling wolf poses, courting tail wags, glowing wildfire ember sparks, double-pulse storm lightning sky/terrain flashes, and rolling thunder audio.
- **Markdown Chronicle Export & 2-Hour Endurance (`story.py`, `main.py`)**: `--export-chronicle FILE` Markdown lineage/landmark/snapshot export and 16-seed 2-hour (`57,600`-tick) endurance validation (`15/16` frogs, `8/16` all-8 coexistence, `max_gen=71.5`).

## Chapter 7 Expansion (Coastal Endurance, Living Sky & Multi-Biome Soundscape)

- **Coastal Fishery & Shorebird Endurance (`aquatic.py`, `birds.py`)**: Reef-to-reef school dispersal, `8.2 m` grazing radius alignment, sustainable `>= 4`-fish fishing floor, and Fisherian shorebird colony sex balancing — lifting 2-hour (`57,600`-tick) fish & bird persistence from `13/16` & `12/16` to **`16/16` each** alongside **`16/16` frogs** and raising 2-hour all-8 coexistence from `8/16` to **`11/16` seeds**.
- **Living Sky, Spring Petals, Cascade Mist & Soundscape (`shaders.py`, `models.py`, `soundscape.py`, `app.py`, `observer.py`)**: Sun-shower primary/secondary rainbows, Milky Way & shooting stars, underwater sunbeams, dual-crest surf foam, spring petals, highland river cascade mist, coastal surf/night crickets/morning songbird soundscape, plus `Q` landmark tour and `F9` live Markdown chronicle export.

## Chapter 8 Expansion (Living Wetlands, Ambient HUD & Apex Coexistence)

- **Wetland Lily Pads, Lotus Blossoms & Compact Ambient HUD (`render/frogs.py`, `render/life.py`)**: Bobbing emerald lily pads with spring/summer lotus blossoms and frog landing ripples on rain-fed pools, plus the `Ecosystem X/8 species active` health indicator and compact single-line Ambient Pill when full stats are toggled off (`I`).
- **Apex Coexistence Conservation Guards (`life.py`)**: Full-world rabbit refuge protection (`<= 12`), raised wolf-on-fox predation floor (`20–26`), and rare-fox mating priority vs passive wolves — achieving `16/16` 2-hour survival across 6 of 8 species (`rabbits`, `hawks`, `bees`, `frogs`, `fish`, `birds`) and **`12/16` all-8 coexistence after two full simulated hours (`57,600` ticks)**.

## Definition of “Done” (v1)

- Given a seed, the same terrain/vegetation layout is reproduced
- At least 3 species exist (plant, herbivore, carnivore)
- Food chain is functional and populations remain bounded for extended runs
- Herding is visible and meaningfully affects survival
- App runs smoothly at real-time speeds on a typical laptop
