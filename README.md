# Biome Simulation

Watch carrots, rabbits, and foxes live on a procedurally generated archipelago. The islands come from seeded Perlin noise and the ecosystem changes as plants grow, animals search for resources and mates, and generations turn over.

![In-engine 3D view of a fox, rabbits, and carrot patches in a rainy forest](docs/assets/3d-wildlife.jpg)

## Run locally

Use Python 3.12 or later and a graphics driver that supports OpenGL 3.3.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --seed 2026
```

Omit `--seed` to generate a new world at launch. A seed reproduces the terrain, starting population, and simulation at each tick. Use the toolbar to control time, switch habitats, and open overlays. Select `?` to see the keyboard shortcuts.

| Control | Action |
| --- | --- |
| Left drag or arrow keys | Orbit the terrain |
| `W` / `A` / `S` / `D` | Pan the camera. Hold `Shift` to move faster |
| `Home` | Return to the habitat overview |
| `I` / `?` | Toggle population stats / show the control guide |
| `M` | Open the map. Click a point to move the camera there |
| `N` | Mute or resume the soundscape |
| `F5` | Save the current seed, tick and view as a replay bookmark |
| Mouse wheel | Zoom |
| Click an animal or press `Tab` | Inspect needs, traits, age, and current behavior |
| `F` | Follow the selected animal or return to the habitat if none is selected |
| `Space` / `.` | Pause or resume / advance one tick while paused |
| `1` / `2` / `3` | Run at 1×, 4×, or 12× speed |
| `B` | Focus the camera on the next beehive |
| `H` | Show or hide recent population and weather history |
| `R` | Generate a new seeded ecosystem |
| `V` / `G` | Toggle decorative vegetation / wireframe |
| `U` | Toggle the translucent underwater view |
| `J` | Dive to and follow the next coastal fish school |
| `K` | Visit the next coastal bird colony and follow one of its birds |
| `L` | Visit the next rain-fed pool and inspect its wetland life |
| `P` | Cycle render scale |
| `Esc` | Quit |

## Replay a moment

Open the viewer paused at a precise point in a seeded run, or report the same state as JSON without opening a window. Times are in simulated seconds and round down to the nearest tick. Press `Space` to resume the replay in the viewer.

```bash
.venv/bin/python main.py --seed 2026 --at 240
.venv/bin/python main.py --seed 2026 --at 1800 --report
```

In the viewer, `F5` saves a new file under `replays/` and prints its path. Open it with `--open-replay FILE` to reconstruct that point in the same simulation version and restore the camera and selected animal. Add `--report` to read the bookmarked world's results without a window.

Compare several seeds at the same simulated time in a terminal table. Add `--report` to include the initial counts, observed peaks, first sampled disappearances, and full final metrics as JSON. The comparison samples every two simulated seconds and defaults to ten simulated minutes.

```bash
.venv/bin/python main.py --compare 2026,7,42,8080 --at 600
```

Use `--scenario` to change one starting condition while keeping the rest of the seeded setup comparable. `natural` is the default. `drought` starts with 105 seconds of dry weather and low rain pools, `no-foxes` removes the founding foxes, `no-bees` leaves the wildflowers without pollinators, `no-birds` starts with empty coastal nests, and `permanent-water` keeps rain pools dry so foxes drink only from rivers or springs. The selected scenario stays active when regenerating.

```bash
.venv/bin/python main.py --compare 2026,7 --scenario no-foxes --at 600
```

## 3D view

The 3D renderer uses shared depth for terrain, plants, and wildlife. The camera clears hillsides when following an animal and retracts near the seabed when diving. The sky and water move with simulated time, and the sun casts shadows across the island. Clouds move with the weather, conifer boughs, broadleaf crowns, and grass sway in gusts, and rain darkens the ground. Sand, upland rock, wet soil, and the seabed have distinct surface colors. Growing carrots put out fronds, and ripe and rotten crowns are visible above the soil. The night sky has stars and a moon. Broadleaf trees turn gold in autumn, shed their leaves in winter, and green up in spring. Frost appears on higher ground during the coldest part of the cycle. The 3D image uses anti-aliasing while HUD text stays sharp. Wind and rain have a soundscape, active hives buzz nearby, and animal footfalls are audible when following at 1× or 4× speed. Use `Tab` and `F` to watch a rabbit push off and land on uneven ground, or follow a fox as its legs bend around planted paws and transition from a four-beat walk to a low stalk or a diagonal trot. `P` adjusts the 3D scene resolution while keeping the inspector sharp.

![In-engine rain pool with frogs at the shore, tadpoles, and rooted carrots](docs/assets/wetland.jpg)

![In-engine autumn canopy on a coastal island](docs/assets/autumn.jpg)

## Ecosystem

Press `H` to open the last twelve simulated minutes of population history. Click **Land**, **Meadow**, **Wetlands**, or **Coast**, or press `Shift+H` to cycle tabs. Each chart marks rainy periods and adds one sample every two simulated seconds.

- **Coastal birds** nest on the shore above nearby schools, patrol, then dive when hungry. A successful dive takes one live fish. Birds bring their catch back to feed and build up the nest's food for chicks.
- **Coastal fish** school in three dimensions around renewable algae beds. Nearby fish align, stay together, and keep some space between them. Depth limits keep them between the surface and seabed. Adults can spawn when the feeding ground has reserves.
- **Wildflowers and bees** support each other. In warm, bright weather, workers carry pollen between flowers and bring nectar home. Pollinated blooms can seed nearby soil, and stocked hives can hatch workers. Bees return to shelter in rain or darkness.
- **Rain-fed pools** fill in natural lowland basins. The water seeps into nearby carrot patches. Foxes route to the nearest available freshwater source as the pools fill, get used, or dry out. Rivers and springs supply water throughout.
- **Wetland frogs** eat insects near rain pools. Eggs and tadpoles need water until metamorphosis. Adults shelter when a pool dries and can follow a land route to another site during rain. Listen for croaks near active pools in rain or low light.
- **Weather** alternates between clear periods, rain, and dry spells. Soil stays wetter for a time after rain ends. Wet and dry periods change which carrot patches can grow, and dry spells make foxes thirstier.
- **Carrots** grow in fertile patches where elevation, slope, and soil moisture are suitable. Seasonal warmth and moisture control germination and growth. Green shoots mature into orange carrots, which stay edible for 34 simulated seconds before turning brown and rotting. Harvested and rotted patches can grow again from their seed banks.
- **Rabbits** hop across connected land, seek ripe carrots when hungry, and flee nearby foxes. Boldness affects when they flee. A rabbit that detects a fox can thump to warn others nearby, who can flee or seek cover. Speed, endurance, and metabolism shape their movement and feeding.
- **Burrows and dens** give animals places to go. Threatened rabbits can take cover in nearby burrows with room for three independent rabbits. Hunger keeps rising underground and the rabbit eventually emerges. Expectant rabbits can choose a burrow nursery, where their kits spend their first few simulated seconds. Expectant foxes can seek a den, where newborn pups spend their first few simulated seconds.
- **Decay** returns nutrients to the soil. Exposed remains from naturally dead rabbits offer foxes a smaller meal than a fresh catch. Some fish that die naturally drift to an accessible beach and offer a smaller meal. Uneaten remains decompose and briefly improve growth at nearby carrot patches.
- **Foxes** hunt rabbits and drink at freshwater riverbanks or blue spring markers. Meals add weight, and enough excess weight slows travel. Boldness affects how far they search for prey. Foxes stalk before a short chase, and a receptive female will wait when a prospective mate is nearby. Females need sufficient body reserves to breed.
- **Both species** have male and female animals with overlapping personality ranges and different mating thresholds. Well-fed, mature, receptive partners can mate. Gestation produces litters with a mix of parental traits. Each animal has a seeded individual lifespan, and starvation, dehydration, or predation can end a life earlier.

The first populations start on one connected island. Lifetimes and seasons use compressed simulation time, with population caps of 140 rabbits and 14 foxes. A species can die out on a given seed.

### Look below the surface

![In-engine dive view following a fish school above the seabed](docs/assets/coastal-school.jpg)

Press `J` to follow a school below the surface. The submerged view shows fish, algae, kelp, and moving light on the seabed.

![In-engine view of coastal birds circling a nest](docs/assets/coastal-birds.jpg)

Press `K` to cycle through the coastal colonies. The inspector shows the followed bird's hunger, flight state, and whether it is carrying fish.

## Development

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

The simulation advances in fixed 0.125-second ticks independently of rendering. `biome_sim/habitat.py` builds land routes and soil from the terrain. `biome_sim/life.py` runs the lifecycle and agent logic and can be exercised without Pygame. Tests cover deterministic replay, plant stages, drinking, predation, gestation, and mortality. See the [project goals](GOALS.md) for the roadmap. Planning and narration drafts stay in the ignored `plans/` and `content/` directories.

[MIT license](LICENSE)
